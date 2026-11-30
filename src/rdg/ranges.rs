//! Subdivide buffers and images with explicitly declared partial accesses or subresource views.
use super::*;
use std::{collections::BTreeMap, ops::Range};

type Slices = Vec<(Range<usize>, Access)>;
type ImageSlices = Vec<(ImageRange, Access)>;

#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct Declarations {
    passes: BTreeMap<(usize, Resource), Slices>,
    images: BTreeMap<(usize, Resource), ImageSlices>,
    pub(super) split: BTreeSet<Resource>,
}
impl Declarations {
    pub(super) fn slice_count(&self) -> usize {
        self.passes.values().map(Vec::len).sum::<usize>()
            + self.images.values().map(Vec::len).sum::<usize>()
    }

    pub(super) fn remap_passes(&mut self, live: &[bool], remap: &[usize]) {
        self.passes = std::mem::take(&mut self.passes)
            .into_iter()
            .filter(|((p, _), _)| live[*p])
            .map(|((p, r), v)| ((remap[p], r), v))
            .collect();
        self.images = std::mem::take(&mut self.images)
            .into_iter()
            .filter(|((p, _), _)| live[*p])
            .map(|((p, r), v)| ((remap[p], r), v))
            .collect();
    }
}
impl Graph {
    // Split buffers and split images use their bounds to determine dependency interval boundaries.
    pub(super) fn range_sizes(&self) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.subranges
            .split
            .iter()
            .map(|r| match self.resources[r.0].1 {
                Storage::Buffer { bytes, .. } => [bytes, 0],
                ref s => s
                    .image(self.extent)
                    .map_or([0, 0], |d| [d.mip_levels as usize, d.array_layers as usize]),
            })
    }

    /// Narrow one image pass binding to disjoint `(mip, layer)` subresource rectangles.
    pub fn image_ranges(
        &mut self,
        pass: usize,
        image: Resource,
        slices: Vec<(ImageRange, Access)>,
    ) -> Result<()> {
        ensure!(
            !matches!(
                self.resources.get(image.0),
                Some((_, Storage::ImageView { .. }))
            ),
            "image_ranges requires a root image resource"
        );
        let desc = self
            .image_desc(image)
            .context("image_ranges requires an image resource")?;
        let op = &self.passes.get(pass).context("unknown range pass")?.op;
        let binding = op
            .uses()
            .into_iter()
            .find(|(r, _)| *r == image)
            .context("undeclared image range binding")?
            .1;
        ensure!(!slices.is_empty(), "empty image range declaration");
        for (idx, (range, a)) in slices.iter().enumerate() {
            ensure!(
                range.in_bounds(desc),
                "image subresource range out of bounds"
            );
            ensure!(
                slices[..idx]
                    .iter()
                    .all(|(prior, _)| !prior.overlaps(*range)),
                "overlapping image subresource ranges"
            );
            ensure!(
                *a == binding
                    || binding == Access::ImageReadWrite
                        && matches!(a, Access::ImageRead | Access::ImageWrite),
                "incompatible image range access"
            );
        }
        ensure!(
            !self.subranges.images.contains_key(&(pass, image)),
            "duplicate image range declaration"
        );
        self.subranges.images.insert((pass, image), slices);
        self.subranges.split.insert(image);
        Ok(())
    }

    /// Narrow one compute buffer binding to disjoint byte intervals with its actual read/write modes.
    pub fn buffer_ranges(
        &mut self,
        pass: usize,
        buffer: Resource,
        mut slices: Vec<(Range<usize>, Access)>,
    ) -> Result<()> {
        let bytes = match self.resources.get(buffer.0) {
            Some((_, Storage::Buffer { bytes, .. })) => *bytes,
            _ => anyhow::bail!("range declaration requires a buffer"),
        };
        let op = &self.passes.get(pass).context("unknown range pass")?.op;
        ensure!(
            matches!(op, Op::Compute { .. } | Op::ComputeIndirect { .. }),
            "range declaration requires compute"
        );
        let binding = op
            .program()
            .and_then(|p| p.bindings.iter().find(|(r, _)| *r == buffer))
            .context("undeclared range binding")?
            .1;
        ensure!(
            matches!(
                binding,
                Access::ComputeRead | Access::ComputeWrite | Access::ComputeReadWrite
            ),
            "unsupported range binding"
        );
        slices.sort_by_key(|(r, _)| r.start);
        let mut end = 0;
        ensure!(!slices.is_empty(), "empty range declaration");
        for (r, a) in &slices {
            ensure!(
                r.start >= end && r.start < r.end && r.end <= bytes,
                "overlapping or invalid byte range"
            );
            ensure!(
                *a == binding
                    || binding == Access::ComputeReadWrite
                        && matches!(a, Access::ComputeRead | Access::ComputeWrite),
                "incompatible range access"
            );
            end = r.end;
        }
        ensure!(
            !self.subranges.passes.contains_key(&(pass, buffer)),
            "duplicate range declaration"
        );
        self.subranges.passes.insert((pass, buffer), slices);
        self.subranges.split.insert(buffer);
        Ok(())
    }

    pub(crate) fn split_buffer(&self, r: Resource) -> bool {
        matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. })))
            && self.subranges.split.contains(&r)
    }

    pub(crate) fn split_image(&self, r: Resource) -> bool {
        self.resources
            .get(r.0)
            .is_some_and(|(_, s)| s.image(self.extent).is_some())
            && self.subranges.split.contains(&r)
    }
}

struct ImageGrid {
    cells: Vec<(ImageRange, Resource)>,
}

pub(super) struct Tracks {
    // Each interval begins at this byte and has an independent hazard tracker.
    intervals: BTreeMap<Resource, Vec<(usize, Resource)>>,
    image_grids: BTreeMap<Resource, ImageGrid>,
    pub physical: Vec<Resource>,
    pub track_ranges: Vec<Option<ImageRange>>,
}
impl Tracks {
    pub fn new(g: &Graph) -> Self {
        let mut cuts = BTreeMap::<Resource, BTreeSet<usize>>::new();
        for ((_, r), slices) in &g.subranges.passes {
            let Storage::Buffer { bytes, .. } = g.resources[r.0].1 else {
                unreachable!()
            };
            let bounds = cuts.entry(*r).or_default();
            bounds.insert(0);
            for (s, _) in slices {
                bounds.insert(s.start);
                if s.end < bytes {
                    bounds.insert(s.end);
                }
            }
        }
        let mut image_cuts = BTreeMap::<Resource, (BTreeSet<u32>, BTreeSet<u32>)>::new();
        for &r in &g.subranges.split {
            if let Some(desc) = g.resources[r.0].1.image(g.extent) {
                let (mips, layers) = image_cuts.entry(r).or_default();
                mips.insert(0);
                layers.insert(0);
                let _ = desc;
            }
        }
        for (_, s) in &g.resources {
            if let Storage::ImageView { parent, range } = s
                && let Some(desc) = g.resources[parent.0].1.image(g.extent)
            {
                let (mips, layers) = image_cuts.entry(*parent).or_default();
                mips.insert(0);
                layers.insert(0);
                mips.insert(range.base_mip);
                let mip_end = range.base_mip.saturating_add(range.mip_count);
                if mip_end < desc.mip_levels {
                    mips.insert(mip_end);
                }
                layers.insert(range.base_layer);
                let layer_end = range.base_layer.saturating_add(range.layer_count);
                if layer_end < desc.array_layers {
                    layers.insert(layer_end);
                }
            }
        }
        for ((_, r), slices) in &g.subranges.images {
            let desc = g.resources[r.0].1.image(g.extent).unwrap();
            let (mips, layers) = image_cuts.entry(*r).or_default();
            mips.insert(0);
            layers.insert(0);
            for (range, _) in slices {
                mips.insert(range.base_mip);
                let mip_end = range.base_mip + range.mip_count;
                if mip_end < desc.mip_levels {
                    mips.insert(mip_end);
                }
                layers.insert(range.base_layer);
                let layer_end = range.base_layer + range.layer_count;
                if layer_end < desc.array_layers {
                    layers.insert(layer_end);
                }
            }
        }

        let mut physical: Vec<_> = (0..g.resources.len())
            .map(|idx| g.root_resource(Resource(idx)))
            .collect();
        let mut track_ranges = vec![None; g.resources.len()];

        let intervals = cuts
            .into_iter()
            .map(|(r, cuts)| {
                let parts = cuts
                    .into_iter()
                    .map(|begin| {
                        let track = if begin == 0 {
                            r
                        } else {
                            let t = Resource(physical.len());
                            physical.push(r);
                            track_ranges.push(None);
                            t
                        };
                        (begin, track)
                    })
                    .collect();
                (r, parts)
            })
            .collect();

        let image_grids = image_cuts
            .into_iter()
            .map(|(r, (mip_set, layer_set))| {
                let desc = g.resources[r.0].1.image(g.extent).unwrap();
                let mips: Vec<u32> = mip_set.into_iter().collect();
                let layers: Vec<u32> = layer_set.into_iter().collect();
                let single_cell = mips.len() == 1 && layers.len() == 1;
                let mut cells = Vec::with_capacity(mips.len() * layers.len());
                for (mi, &bm) in mips.iter().enumerate() {
                    let next_m = mips.get(mi + 1).copied().unwrap_or(desc.mip_levels);
                    for (li, &bl) in layers.iter().enumerate() {
                        let next_l = layers.get(li + 1).copied().unwrap_or(desc.array_layers);
                        let cell_range = ImageRange {
                            base_mip: bm,
                            mip_count: next_m - bm,
                            base_layer: bl,
                            layer_count: next_l - bl,
                        };
                        let track = if mi == 0 && li == 0 {
                            track_ranges[r.0] = (!single_cell).then_some(cell_range);
                            r
                        } else {
                            let t = Resource(physical.len());
                            physical.push(r);
                            track_ranges.push(Some(cell_range));
                            t
                        };
                        cells.push((cell_range, track));
                    }
                }
                (r, ImageGrid { cells })
            })
            .collect();

        Self {
            intervals,
            image_grids,
            physical,
            track_ranges,
        }
    }

    pub fn uses(
        &self,
        g: &Graph,
        pass: usize,
        inputs: &[(Resource, Access)],
    ) -> Vec<(Resource, Access)> {
        let mut out = Vec::with_capacity(inputs.len());
        for &(r, access) in inputs {
            if let Storage::ImageView { parent, range } = g.resources[r.0].1 {
                let grid = &self.image_grids[&parent];
                for &(cell, track) in &grid.cells {
                    if cell.overlaps(range) {
                        out.push((track, access));
                    }
                }
            } else if let Some(grid) = self.image_grids.get(&r) {
                if let Some(slices) = g.subranges.images.get(&(pass, r)) {
                    for &(range, a) in slices {
                        for &(cell, track) in &grid.cells {
                            if cell.overlaps(range) {
                                out.push((track, a));
                            }
                        }
                    }
                } else {
                    out.extend(grid.cells.iter().map(|&(_, track)| (track, access)));
                }
            } else if let Some(parts) = self.intervals.get(&r) {
                if let Some(slices) = g.subranges.passes.get(&(pass, r)) {
                    for (range, a) in slices {
                        let first = parts.partition_point(|(start, _)| *start < range.start);
                        let end = parts.partition_point(|(start, _)| *start < range.end);
                        out.extend(parts[first..end].iter().map(|(_, track)| (*track, *a)));
                    }
                } else {
                    out.extend(parts.iter().map(|(_, track)| (*track, access)));
                }
            } else {
                out.push((r, access));
            }
        }
        out
    }
}

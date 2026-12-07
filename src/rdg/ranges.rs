//! Subdivide buffers and images with explicitly declared partial accesses or subresource views.
use super::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

type Slices = Vec<(Range<usize>, Access)>;

#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct Declarations {
    passes: BTreeMap<(usize, Resource), Slices>,
    image_passes: BTreeMap<(usize, Resource), ImageSubresource>,
    pub(super) split: BTreeSet<Resource>,
}
impl Declarations {
    pub(super) fn slice_count(&self) -> usize {
        self.passes.values().map(Vec::len).sum::<usize>() + self.image_passes.len()
    }

    pub(super) fn remap_passes(&mut self, live: &[bool], remap: &[usize]) {
        self.passes = std::mem::take(&mut self.passes)
            .into_iter()
            .filter(|((p, _), _)| live[*p])
            .map(|((p, r), v)| ((remap[p], r), v))
            .collect();
        self.image_passes = std::mem::take(&mut self.image_passes)
            .into_iter()
            .filter(|((p, _), _)| live[*p])
            .map(|((p, r), v)| ((remap[p], r), v))
            .collect();
    }
}
/// Topology-only signature of all declared buffer subranges and image subresources: maps each
/// split buffer's byte cut points to dense elementary interval indices `0..track_count` so
/// shifting byte offsets that preserve exact disjointness, overlaps, and full-buffer coverage
/// hit the RDG cache.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub(super) struct NormalizedRanges {
    tracks: Vec<(Resource, usize)>,
    passes: Vec<((usize, Resource), Slices)>,
    image_passes: Vec<((usize, Resource), ImageSubresource)>,
}

impl NormalizedRanges {
    pub(super) fn from_graph(g: &Graph) -> Self {
        if g.subranges.split.is_empty() {
            return Self::default();
        }
        let mut cuts = BTreeMap::<Resource, Vec<usize>>::new();
        for &r in &g.subranges.split {
            if let Storage::Buffer { bytes, .. } = g.resources[r.0].1 {
                cuts.insert(r, vec![0, bytes]);
            }
        }
        for ((_, r), slices) in &g.subranges.passes {
            let bounds = cuts.get_mut(r).unwrap();
            for (s, _) in slices {
                bounds.push(s.start);
                bounds.push(s.end);
            }
        }
        let mut tracks = Vec::with_capacity(cuts.len());
        for (&r, bounds) in &mut cuts {
            bounds.sort_unstable();
            bounds.dedup();
            tracks.push((r, bounds.len().saturating_sub(1)));
        }
        let mut passes = Vec::with_capacity(g.subranges.passes.len());
        for (&(pass, r), slices) in &g.subranges.passes {
            let bounds = &cuts[&r];
            let normalized = slices
                .iter()
                .map(|(s, a)| {
                    let start = bounds.binary_search(&s.start).unwrap();
                    let end = bounds.binary_search(&s.end).unwrap();
                    (start..end, *a)
                })
                .collect();
            passes.push(((pass, r), normalized));
        }
        let image_passes = g
            .subranges
            .image_passes
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        Self {
            tracks,
            passes,
            image_passes,
        }
    }
}

impl Graph {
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
                Access::ComputeRead
                    | Access::ComputeWrite
                    | Access::ComputeWriteThenRead
                    | Access::ComputeReadWrite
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
                    || binding == Access::ComputeWriteThenRead && *a == Access::ComputeWrite
                    || binding == Access::ComputeReadWrite
                        && matches!(
                            a,
                            Access::ComputeRead
                                | Access::ComputeWrite
                                | Access::ComputeWriteThenRead
                        ),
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

    /// Narrow one pass's image access to a specific mip/array-layer subresource range so
    /// mipmap generation chains and per-layer rendering track independent layout transitions.
    pub fn image_subresource(
        &mut self,
        pass: usize,
        image: Resource,
        subresource: ImageSubresource,
    ) -> Result<()> {
        let desc = self
            .image_desc(image)
            .context("subresource declaration requires an image resource")?;
        let resolved = subresource.resolve(desc);
        ensure!(
            resolved.mip_count > 0
                && resolved.layer_count > 0
                && resolved
                    .base_mip
                    .checked_add(resolved.mip_count)
                    .is_some_and(|end| end <= desc.mip_levels)
                && resolved
                    .base_layer
                    .checked_add(resolved.layer_count)
                    .is_some_and(|end| end <= desc.array_layers),
            "invalid image subresource range"
        );
        let op = &self
            .passes
            .get(pass)
            .context("unknown image subresource pass")?
            .op;
        let mut found = false;
        op.for_each_use(|r, _| {
            if r == image {
                found = true;
            }
        });
        ensure!(found, "undeclared image subresource binding");
        ensure!(
            !self.subranges.image_passes.contains_key(&(pass, image)),
            "duplicate image subresource declaration"
        );
        self.subranges.image_passes.insert((pass, image), resolved);
        self.subranges.split.insert(image);
        Ok(())
    }

    pub(crate) fn split_buffer(&self, r: Resource) -> bool {
        matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. })))
            && self.subranges.split.contains(&r)
    }

    #[cfg(test)]
    pub(crate) fn subrange_slice_count(&self) -> usize {
        self.subranges.slice_count()
    }
}

pub(super) struct Tracks {
    // Each interval begins at this byte and has an independent hazard tracker.
    intervals: BTreeMap<Resource, Vec<(usize, Resource)>>,
    // Each split image is tracked per (mip, layer) elementary tile.
    image_tiles: BTreeMap<Resource, (u32, u32, Vec<Resource>)>,
    pub physical: Vec<Resource>,
    pub subresources: Vec<ImageSubresource>,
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
        let mut physical: Vec<_> = (0..g.resources.len()).map(Resource).collect();
        let mut subresources: Vec<_> = vec![ImageSubresource::ALL; g.resources.len()];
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
                            subresources.push(ImageSubresource::ALL);
                            t
                        };
                        (begin, track)
                    })
                    .collect();
                (r, parts)
            })
            .collect();

        let mut split_images = BTreeSet::new();
        for &(_, r) in g.subranges.image_passes.keys() {
            split_images.insert(r);
        }
        let mut image_tiles = BTreeMap::new();
        for r in split_images {
            let desc = g.image_desc(r).expect("split image desc");
            let mips = desc.mip_levels;
            let layers = desc.array_layers;
            let mut tiles = Vec::with_capacity((mips * layers) as usize);
            for mip in 0..mips {
                for layer in 0..layers {
                    let sub = ImageSubresource::mip_layer(mip, layer);
                    let track = if mip == 0 && layer == 0 {
                        subresources[r.0] = sub;
                        r
                    } else {
                        let t = Resource(physical.len());
                        physical.push(r);
                        subresources.push(sub);
                        t
                    };
                    tiles.push(track);
                }
            }
            image_tiles.insert(r, (mips, layers, tiles));
        }

        Self {
            intervals,
            image_tiles,
            physical,
            subresources,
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
            if let Some(parts) = self.intervals.get(&r) {
                if let Some(slices) = g.subranges.passes.get(&(pass, r)) {
                    for (range, a) in slices {
                        let first = parts.partition_point(|(start, _)| *start < range.start);
                        let end = parts.partition_point(|(start, _)| *start < range.end);
                        out.extend(parts[first..end].iter().map(|(_, track)| (*track, *a)));
                    }
                } else {
                    out.extend(parts.iter().map(|(_, track)| (*track, access)));
                }
            } else if let Some((mips, layers, tiles)) = self.image_tiles.get(&r) {
                if let Some(&sub) = g.subranges.image_passes.get(&(pass, r)) {
                    for mip in sub.base_mip..sub.base_mip + sub.mip_count {
                        for layer in sub.base_layer..sub.base_layer + sub.layer_count {
                            out.push((tiles[(mip * *layers + layer) as usize], access));
                        }
                    }
                } else {
                    for mip in 0..*mips {
                        for layer in 0..*layers {
                            out.push((tiles[(mip * *layers + layer) as usize], access));
                        }
                    }
                }
            } else {
                out.push((r, access));
            }
        }
        out
    }
}

type Bindings = Vec<(Resource, Access)>;

pub(super) struct Expansion {
    pub physical: Vec<Resource>,
    pub subresources: Vec<ImageSubresource>,
    pub uses: Vec<Bindings>,
}

impl Expansion {
    pub(super) fn build(graph: &Graph, raw: &[Bindings]) -> Self {
        let tracks = ranges::Tracks::new(graph);
        let uses = raw
            .iter()
            .enumerate()
            .map(|(pass, bindings)| tracks.uses(graph, pass, bindings))
            .collect();
        Self {
            physical: tracks.physical,
            subresources: tracks.subresources,
            uses,
        }
    }
}

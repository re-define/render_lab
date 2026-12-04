//! Immutable regional model records. Views select ranges; only changed proxy pages repack models.
use super::*;
use crate::rdg::rows::Rows;
use crate::scene::regions::{CELL, ProxyBlock, ProxySet, cell_offset};
use std::{
    collections::{BTreeSet, HashMap},
    ops::Range,
    sync::Weak,
};

pub(super) fn model_record(model: Mat4) -> [u32; 24] {
    let mut row = [0; 24];
    row[..16].copy_from_slice(&model.to_cols_array().map(f32::to_bits));
    row[16] =
        cl::cut::max_scale(glam::Mat3::from_mat4(model).transpose().to_cols_array_2d()).to_bits();
    row
}

#[derive(Clone, Copy)]
struct ModelBounds {
    min: Vec3,
    max: Vec3,
    stretch: f32,
}

impl ModelBounds {
    fn in_view(&self, planes: &[glam::Vec4; 4], offset: Vec3, reach: f32) -> bool {
        let center = (self.min + self.max) * 0.5 + offset;
        let half = (self.max - self.min) * 0.5;
        let radius = reach * self.stretch;
        planes.iter().all(|plane| {
            let normal = plane.truncate();
            let extent = normal.abs().dot(half) + radius;
            let tolerance =
                8. * f32::EPSILON * (normal.abs().dot(center.abs()) + plane.w.abs() + extent);
            normal.dot(center) + plane.w + extent >= -tolerance
        })
    }
}

struct Group {
    tag: Id,
    rows: Range<usize>,
    min: glam::Vec2,
    max: glam::Vec2,
    shared_cell: bool,
    bounds: ModelBounds,
}
struct Page {
    owner: Arc<ProxyBlock>,
    start: usize,
    order: Vec<usize>,
    groups: Vec<Group>,
}
impl Page {
    fn pack(owner: &Arc<ProxyBlock>, start: usize, models: &mut Rows) -> Self {
        let mut order: Vec<_> = (0..owner.len()).collect();
        order.sort_by_key(|&i| owner[i].mesh);
        let mut groups = Vec::new();
        let mut first = 0;
        for group in order.chunk_by(|&a, &b| owner[a].mesh == owner[b].mesh) {
            let lead = &owner[group[0]];
            let mut min = glam::Vec2::splat(f32::INFINITY);
            let mut max = -min;
            let center = lead.model.w_axis.truncate();
            let mut bounds = ModelBounds {
                min: center,
                max: center,
                stretch: 0.,
            };
            let mut shared_cell = lead.interest_cell.is_some();
            for (offset, &row) in group.iter().enumerate() {
                let proxy = &owner[row];
                let pos = proxy.model.w_axis;
                bounds.min = bounds.min.min(pos.truncate());
                bounds.max = bounds.max.max(pos.truncate());
                let (lo, hi) = proxy.interest_cell.map_or_else(
                    || {
                        let p = glam::Vec2::new(pos.x, pos.z);
                        (p, p)
                    },
                    |cell| {
                        let p = glam::Vec2::from_array(cell);
                        (p, p + CELL)
                    },
                );
                min = min.min(lo);
                max = max.max(hi);
                shared_cell &= proxy.interest_cell == lead.interest_cell;
                let mut record = model_record(proxy.model);
                bounds.stretch = bounds.stretch.max(f32::from_bits(record[16]));
                record[17] = row as u32;
                record[18..20].copy_from_slice(
                    &proxy
                        .interest_cell
                        .unwrap_or([f32::NAN; 2])
                        .map(f32::to_bits),
                );
                record[20..].copy_from_slice(&proxy.appearance.gpu(proxy.id));
                models.set(start + first + offset, &record);
            }
            let end = first + group.len();
            groups.push(Group {
                tag: lead.mesh,
                rows: first..end,
                min,
                max,
                shared_cell,
                bounds,
            });
            first = end;
        }
        Self {
            owner: owner.clone(),
            start,
            order,
            groups,
        }
    }
}

pub(in crate::render::geometry::clusters) struct RegionTables {
    owners: Weak<Vec<Arc<ProxyBlock>>>,
    pages: HashMap<usize, Page>,
    models: Rows,
}
impl Default for RegionTables {
    fn default() -> Self {
        Self {
            owners: Default::default(),
            pages: Default::default(),
            models: Rows::new::<[u32; 24]>(&[]),
        }
    }
}
fn key(page: &Arc<ProxyBlock>) -> usize {
    Arc::as_ptr(page) as usize
}

impl RegionTables {
    pub(super) fn sync(&mut self, owners: &ProxySet) -> Result<usize> {
        let owner_key = Arc::downgrade(owners);
        if self.owners.ptr_eq(&owner_key) {
            return Ok(0);
        }
        let total = owners.iter().map(|p| p.len()).sum::<usize>();
        // Reserve enough room for both temporal tokens and 32-bit shader indices.
        crate::render::motion::token(total)?;
        let retained: BTreeSet<_> = owners.iter().map(key).collect();
        self.pages.retain(|id, _| retained.contains(id));
        let mut occupied: Vec<_> = self
            .pages
            .values()
            .map(|p| p.start..p.start + p.owner.len())
            .collect();
        occupied.sort_unstable_by_key(|r| r.start);
        let mut holes = BTreeSet::new();
        let mut end = 0;
        for r in occupied {
            if end < r.start {
                holes.insert((r.start - end, end));
            }
            end = r.end;
        }
        let mut pending = Vec::new();
        for page in owners
            .iter()
            .filter(|p| !p.is_empty() && !self.pages.contains_key(&key(p)))
        {
            let n = page.len();
            let start = if let Some(&(len, base)) = holes.range((n, 0)..).next() {
                holes.remove(&(len, base));
                if len > n {
                    holes.insert((len - n, base + n));
                }
                base
            } else {
                let base = end;
                end += n;
                base
            };
            pending.push((page, start));
        }
        // Reclaim fragmented backing after a long trip or a large residency contraction.
        if end > total.saturating_mul(2).max(64) {
            self.pages.clear();
            pending.clear();
            end = 0;
            for p in owners.iter().filter(|p| !p.is_empty()) {
                pending.push((p, end));
                end += p.len();
            }
        }
        self.models.resize_records(end);
        let mut packed = 0;
        for (p, start) in pending {
            packed += p.len();
            self.pages
                .insert(key(p), Page::pack(p, start, &mut self.models));
        }
        self.owners = owner_key;
        Ok(packed)
    }

    pub(super) fn visible<'a>(
        &'a self,
        s: &Snapshot,
        visits: &mut usize,
    ) -> BTreeMap<MeshId, VisibleGroup<'a>> {
        let mut groups = BTreeMap::<MeshId, VisibleGroup>::new();
        let camera = s.camera.eye();
        for (page_index, owner) in s
            .region_proxies
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.is_empty())
        {
            let offset = cell_offset(owner.cell, s.region_origin);
            let camera = camera - offset;
            let eye = glam::Vec2::new(camera.x, camera.z);
            let page = &self.pages[&key(owner)];
            for batch in &page.groups {
                let Some(&(mesh, material)) = s.scene.routes.region_assets.get(&batch.tag) else {
                    continue;
                };
                let mut emit = |rows: Range<usize>| {
                    let group = groups.entry(mesh).or_default();
                    group.count += rows.len();
                    group.spans.push(Span {
                        page,
                        page_index,
                        bounds: batch.bounds,
                        offset,
                        material,
                        tag: batch.tag,
                        rows,
                    });
                };
                if let Some(radius) = s.region_visual_radius {
                    if eye.distance_squared(eye.clamp(batch.min, batch.max)) > radius * radius {
                        continue;
                    }
                    if !batch.shared_cell
                        && (batch.min - eye)
                            .abs()
                            .max((batch.max - eye).abs())
                            .length_squared()
                            > radius * radius
                    {
                        *visits += batch.rows.len();
                        let mut begin = batch.rows.start;
                        for i in batch.rows.clone() {
                            if !owner[page.order[i]].visible_from(camera, radius) {
                                if begin < i {
                                    emit(begin..i)
                                }
                                begin = i + 1;
                            }
                        }
                        if begin < batch.rows.end {
                            emit(begin..batch.rows.end)
                        }
                        continue;
                    }
                }
                emit(batch.rows.clone());
            }
        }
        groups
    }
}

struct Span<'a> {
    page: &'a Page,
    page_index: usize,
    bounds: ModelBounds,
    offset: Vec3,
    material: MaterialId,
    tag: Id,
    rows: Range<usize>,
}
#[derive(Default)]
pub(super) struct VisibleGroup<'a> {
    pub(super) count: usize,
    spans: Vec<Span<'a>>,
}

impl VisibleGroup<'_> {
    pub(super) fn add_work(
        &self,
        total: &mut GroupWork,
        resident: &paging::ResidentGroups,
        eye: Vec3,
        error_per_meter: f32,
    ) -> Result<()> {
        for span in &self.spans {
            let work = span.work(resident, eye, error_per_meter);
            total.add_instances(work, span.rows.len().try_into()?)?;
        }
        Ok(())
    }
}

impl Span<'_> {
    fn work(
        &self,
        resident: &paging::ResidentGroups,
        eye: Vec3,
        error_per_meter: f32,
    ) -> GroupWork {
        let b = &self.bounds;
        let local_eye = eye - self.offset;
        let delta = local_eye - local_eye.clamp(b.min, b.max);
        // Lower bound on the camera distance to ANY group's projection sphere
        // in the span. Include roundoff in both origin translation and shader
        // transforms, and retain every group in uncertain/degenerate cases.
        let radius = resident.projection_reach * b.stretch;
        let magnitude = eye.abs() + self.offset.abs() + b.min.abs().max(b.max.abs());
        let margin = 32. * f32::EPSILON * (magnitude.element_sum() + radius + 1.);
        let distance = delta.length() - radius - margin;
        let threshold = distance * error_per_meter / b.stretch;
        if threshold.is_finite() {
            resident.work_above(threshold * (1. - 8. * f32::EPSILON))
        } else {
            resident.work
        }
    }
}

/// Reject only complete offscreen batches, before reserving worst-case traversal and raster lists.
/// Actual mesh and voxel selection stays on the GPU.
pub(super) fn cull_to_view(
    groups: &mut BTreeMap<MeshId, VisibleGroup<'_>>,
    assets: &BTreeMap<MeshId, Arc<bvh::Packed>>,
    frame: &paging::FramePaging,
    view: &Snapshot,
    error_per_meter: f32,
) -> u64 {
    let rows = view.view_projection().transpose();
    let planes = [
        rows.w_axis + rows.x_axis,
        rows.w_axis - rows.x_axis,
        rows.w_axis + rows.y_axis,
        rows.w_axis - rows.y_axis,
    ]
    .map(|p| p / p.truncate().length());
    let mut offscreen = 0u64;
    groups.retain(|id, group| {
        let reach = assets[id].streams.root_reach();
        let resident = assets[id]
            .paging
            .as_deref()
            .and_then(|p| frame.asset_binding(p));
        group.spans.retain(|s| {
            let visible = s.bounds.in_view(&planes, s.offset, reach);
            if !visible {
                let per = resident.map_or(assets[id].streams.count, |(_, groups)| {
                    s.work(groups, view.camera.eye(), error_per_meter).clusters
                });
                offscreen =
                    offscreen.saturating_add(u64::from(per).saturating_mul(s.rows.len() as u64));
            }
            visible
        });
        group.count = group.spans.iter().map(|s| s.rows.len()).sum();
        group.count != 0
    });
    offscreen
}

pub(super) struct Draws {
    first_draw: u32,
    first_bone: u32,
    // RegionSpan in cluster_tables.comp: source/destination/count/asset, material/bone base/
    // bone stride/token base, then previous token base/history exception offset and page XZ offset.
    blocks: Vec<[[u32; 4]; 3]>,
    previous: Vec<[u32; 24]>,
}
impl Draws {
    pub(super) fn new(first_draw: u32, first_bone: u32) -> Self {
        Self {
            first_draw,
            first_bone,
            blocks: Vec::new(),
            previous: Vec::new(),
        }
    }
    pub(super) fn append(
        &mut self,
        s: &Snapshot,
        group: &VisibleGroup,
        asset: u32,
        bones: u32,
        census: &mut Option<super::super::count_visible::CountedSurfaces>,
    ) -> Result<usize> {
        let previous_rows = self.previous.len();
        for span in &group.spans {
            let page = span.page;
            let (token, prior) = s
                .temporal
                .as_ref()
                .map(|f| f.region_page_tokens(span.page_index, span.tag))
                .transpose()?
                .unwrap_or((0, Some(0)));
            let material = u32::try_from(s.scene.routes.material_slots[&span.material])?;
            let n = u32::try_from(span.rows.len())?;
            if let Some(census) = census {
                census.register_range(span.tag, self.first_draw, n);
            }
            for i in (span.rows.start..span.rows.end).step_by(64) {
                let len = (span.rows.end - i).min(64);
                let old = if prior.is_none() {
                    let start = u32::try_from(self.previous.len())?;
                    let frame = s.temporal.as_ref().unwrap();
                    for &row in &page.order[i..i + len] {
                        let history = frame.region_history_at([span.page_index, row])?;
                        let mut data = [0; 24];
                        if let Some(model) = history.previous_model {
                            data[..16].copy_from_slice(&model.to_cols_array().map(f32::to_bits));
                        }
                        data[19] = history.tokens[1];
                        self.previous.push(data);
                    }
                    start
                } else {
                    u32::MAX
                };
                self.blocks.push([
                    [
                        u32::try_from(page.start + i)?,
                        self.first_draw,
                        len as u32,
                        asset,
                    ],
                    [material, self.first_bone, bones, token],
                    [
                        prior.unwrap_or(0),
                        old,
                        span.offset.x.to_bits(),
                        span.offset.z.to_bits(),
                    ],
                ]);
                self.first_draw += len as u32;
                self.first_bone += len as u32 * bones;
            }
        }
        Ok(self.previous.len() - previous_rows)
    }
    pub(super) fn inputs(&self, g: &mut FrameGraph, tables: &RegionTables) -> [Resource; 3] {
        [
            g.input(
                "Regional draw ranges",
                bytemuck::cast_slice(&self.blocks).to_vec(),
            ),
            g.table("Resident regional models", &tables.models),
            g.input(
                "Regional history exceptions",
                bytemuck::cast_slice(&self.previous).to_vec(),
            ),
        ]
    }
    pub(super) fn groups_count(&self) -> u32 {
        self.blocks.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::post::{Mode, Sequence, Settings};
    use crate::scene::regions::Proxy;

    fn proxy(id: Id, x: f32) -> Proxy {
        Proxy {
            appearance: Default::default(),
            id,
            mesh: 7,
            model: Mat4::from_translation(Vec3::X * x),
            interest_cell: None,
        }
    }
    #[test]
    fn regional_bounds_keep_crossing_crowns_and_follow_the_frame_origin() {
        let planes = [glam::Vec4::new(1., 0., 0., 0.); 4];
        let b = ModelBounds {
            min: Vec3::new(-16., 0., 0.),
            max: Vec3::new(-10., 3., 2.),
            stretch: 2.,
        };
        assert!(b.in_view(&planes, Vec3::ZERO, 5.));
        assert!(!b.in_view(&planes, Vec3::ZERO, 4.));
        assert!(b.in_view(&planes, Vec3::X * 32., 4.));
    }

    #[test]
    fn replacing_one_page_keeps_other_rows_and_in_flight_versions() -> Result<()> {
        let fixed: Arc<ProxyBlock> = ProxyBlock::new([0; 2], [proxy(1, 1.)]);
        let first = Arc::new(vec![fixed.clone(), ProxyBlock::new([0; 2], [proxy(2, 2.)])]);
        let mut tables = RegionTables::default();
        assert_eq!(tables.sync(&first)?, 2);
        let previous = tables.models.clone();
        let slot = tables.pages[&key(&fixed)].start;
        let moving = Arc::new(vec![ProxyBlock::new([0; 2], [proxy(2, 9.)]), fixed.clone()]);
        assert_eq!(tables.sync(&moving)?, 1);
        assert_eq!(tables.pages[&key(&fixed)].start, slot);
        assert_eq!(tables.sync(&moving)?, 0);
        let mut before = vec![0; previous.bytes()];
        previous.upload(None, &mut before);
        assert_eq!(tables.models.upload(Some(&previous), &mut before), 96);
        assert_eq!(tables.sync(&Arc::new(vec![]))?, 0);
        assert_eq!(tables.models.bytes(), 0);
        assert_eq!(previous.bytes(), 192);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn selected_cluster_placement_survives_proxy_promotion_and_removal() -> Result<()> {
        let mut world = World::demo();
        crate::render::clusters::prepare(&mut world)?;
        let inst = world
            .entities
            .values()
            .filter_map(|e| e.instance.clone())
            .find(|i| !i.outline)
            .unwrap();
        let live = world
            .entities
            .iter()
            .filter(|(_, e)| e.instance.is_some())
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        for id in live {
            world.entities.remove(&id);
        }
        let mat = inst.material.unwrap();
        set_region_bindings(&mut world, &[RegionClusterBinding::new(7, inst.mesh, mat)])?;
        let actor = 1001;
        let camera = Camera {
            distance: 4.,
            yaw: 0.,
            pitch: 0.,
            ..Default::default()
        };
        let mut view = Snapshot::new(&world, camera, [128, 96], Default::default())?;
        let mut proxy = proxy(actor, 0.);
        proxy.appearance.tint = [80, 255, 120];
        view.region_proxies = Arc::new(vec![ProxyBlock::new([0; 2], [proxy])]);
        let technique = ClusterLod::default();
        let mut gpu = crate::rhi::Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut ink = |view: &mut Snapshot| -> Result<Vec<bool>> {
            view.selected = None;
            let a = gpu
                .execute(technique.build(view)?.compile()?, &pool)?
                .pixels;
            view.selected = Some(actor);
            let b = gpu
                .execute(technique.build(view)?.compile()?, &pool)?
                .pixels;
            Ok(a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .map(|(x, y)| x != y)
                .collect())
        };
        let distant = ink(&mut view)?;
        assert!(distant.iter().filter(|&&v| v).count() > 5);
        let mut promoted = inst;
        promoted.appearance = proxy.appearance;
        world.entities.insert(
            actor,
            crate::scene::Entity {
                local: proxy.model,
                instance: Some(promoted),
                ..Default::default()
            },
        );
        let mut view = Snapshot::new(&world, camera, [128, 96], Default::default())?;
        assert_eq!(ink(&mut view)?, distant);
        world.entities.remove(&actor);
        let mut view = Snapshot::new(&world, camera, [128, 96], Default::default())?;
        assert!(!ink(&mut view)?.into_iter().any(|v| v));
        Ok(())
    }
    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn gpu_region_history_survives_page_reorder_and_reads_only_valid_predecessors() -> Result<()> {
        let mut world = World::demo();
        crate::render::clusters::prepare(&mut world)?;
        let instance = world
            .entities
            .values()
            .filter_map(|e| e.instance.as_ref())
            .find(|i| !i.outline)
            .unwrap();
        let (mesh, material) = (instance.mesh, instance.material.unwrap());
        set_region_bindings(&mut world, &[RegionClusterBinding::new(7, mesh, material)])?;
        // The readback below checks every placement, including the separate
        // two-row page. Keep the entire 65 m row inside the view on both origins.
        let camera = Camera {
            target: Vec3::X * 32.,
            distance: 100.,
            yaw: 0.,
            ..Camera::default()
        };
        let mut view = Snapshot::new(&world, camera, [96, 96], Default::default())?;
        let base = view.scene.instances.len();
        let count = view
            .scene
            .routes
            .groups
            .values()
            .map(Vec::len)
            .sum::<usize>();
        let technique: Arc<dyn Technique> = Arc::new(ClusterLod::default());
        let mut seq = Sequence::default();
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let fixed = ProxyBlock::new(
            [0; 2],
            (0..66)
                .map(|i| proxy(1000 + i, i as f32))
                .collect::<Vec<_>>(),
        );
        view.region_proxies = Arc::new(vec![
            fixed.clone(),
            ProxyBlock::new([0; 2], [proxy(2000, 3.)]),
        ]);
        seq.assign(settings, &technique, &mut view);
        technique.build(&view)?;
        view.region_proxies = Arc::new(vec![
            ProxyBlock::new([0; 2], [proxy(2000, 8.), proxy(2001, 7.)]),
            fixed,
        ]);
        seq.assign(settings, &technique, &mut view);
        let mut g = technique.build(&view)?;
        assert_eq!(g.geometry.region_model_rows, 2);
        let out = g
            .resources
            .iter()
            .position(|(name, _)| name == "Cluster and ordinary motion")
            .unwrap();
        g.display_extent = Some([20, (count + 68) as u32]);
        g.set_output(Resource(out));
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let bytes = crate::rhi::Backend::open()?
            .execute(g.compile()?, &workers)?
            .pixels;
        let record = |i: usize| {
            bytemuck::pod_read_unaligned::<[u32; 20]>(
                &bytes[(count + i) * 80..(count + i + 1) * 80],
            )
        };
        let moved = record(0);
        assert_eq!(moved[16], crate::render::motion::token(base)?);
        assert_eq!(moved[17], crate::render::motion::token(base + 66)?);
        assert_eq!(moved[18], 1);
        assert_eq!(f32::from_bits(moved[12]), -5.);
        assert_eq!(record(1)[17], 0);
        for i in 0..66 {
            let v = record(2 + i);
            assert_eq!(
                &v[16..19],
                &[
                    crate::render::motion::token(base + 2 + i)?,
                    crate::render::motion::token(base + i)?,
                    0
                ]
            );
        }
        // Freeze the placement set and change only the camera-relative origin.
        let next_origin = [32, -16];
        let shift = cell_offset(next_origin, view.region_origin);
        seq.rebase(shift);
        view.camera.target -= shift;
        view.region_origin = next_origin;
        seq.assign(settings, &technique, &mut view);
        let mut g = technique.build(&view)?;
        assert_eq!(g.geometry.region_model_rows, 0);
        let output = g
            .resources
            .iter()
            .position(|(n, _)| n == "Cluster and ordinary motion")
            .unwrap();
        g.display_extent = Some([20, (count + 68) as u32]);
        g.set_output(Resource(output));
        let bytes = crate::rhi::Backend::open()?
            .execute(g.compile()?, &workers)?
            .pixels;
        for i in 0..68 {
            let row = bytemuck::pod_read_unaligned::<[u32; 20]>(
                &bytes[(count + i) * 80..(count + i + 1) * 80],
            );
            let token = crate::render::motion::token(base + i)?;
            assert_eq!(&row[16..19], &[token, token, 0]);
        }
        let mut g = technique.build(&view)?;
        let output = g
            .resources
            .iter()
            .position(|(n, _)| n == "Cluster instances")
            .unwrap();
        let stride = size_of::<SurfaceInstance>();
        g.display_extent = Some([(stride / 4) as u32, (count + 68) as u32]);
        g.set_output(Resource(output));
        let bytes = crate::rhi::Backend::open()?
            .execute(g.compile()?, &workers)?
            .pixels;
        for (i, x) in [8., 7.]
            .into_iter()
            .chain((0..66).map(|j| j as f32))
            .enumerate()
        {
            let at = (count + i) * stride;
            let model =
                bytemuck::pod_read_unaligned::<SurfaceInstance>(&bytes[at..at + stride]).model;
            assert_eq!([model[12], model[14]], [x - shift.x, -shift.z]);
        }
        Ok(())
    }
}

use super::plant::{self, BrickRaster, FoliageMode, PLANT_SETTING, PlantSettings};
use super::*;
use crate::rdg::PassPhase;
use crate::render::{Atlas, Geometry, SurfaceInstance, Targets, build_frame_with_post};
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W, Mesh as M};
use anyhow::Context;
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
mod bricks;
mod hiz;
mod mega;
pub(super) mod proxy;
mod tables;
use hiz::Pyramid;
const LABELS: &[&str] = &[
    "Frustum instances",
    "BVH visits",
    "Cluster tests",
    "Main clusters",
    "Deferred clusters",
    "Recovered clusters",
    "L0",
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
    "L6",
    "L7",
    "L8",
    "L9+",
    "Potential clusters",
    "Peak BVH frontier",
];
const PLANT_LABELS: &[&str] = &[
    "Triangle plant clusters",
    "Voxel plant clusters",
    "Plant clusters in transition",
    "DAG voxel replacements",
    "Detailed shadow instances",
    "Detailed shadow triangles",
    "Coarse shadow instances",
    "Coarse shadow triangles",
    "Visible voxel bricks",
];
const WIND_LABELS: &[&str] = &["Wind-animated plant parts", "Active wind bones"];
const PLANT: u32 = 64;
const HAS_VOXEL: u32 = 256;
const GEOMETRY_VIEW: u32 = 512;
const WIND_DEFORM: u32 = 4096;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    vp: [f32; 16],
    eye: [f32; 4],
    screen: [u32; 4],
    settings: [f32; 4],
    foliage: [f32; 4],
    caster_rays: [[f32; 4]; 2],
    inverse_vp: [f32; 16],
}
#[derive(Clone, Copy)]
struct Work {
    items: Resource,
    args: Resource,
}
// Keep each mesh indirect command within the legacy batch size. All pages
// index the same scene-wide visible list, including the final partial page.
const DRAW_PAGE_SIZE: u32 = 1 << 20;
fn arguments(g: &mut FrameGraph, name: &str, commands: u32) -> Resource {
    let r = g.input(
        name,
        bytemuck::cast_slice(&vec![[0u32, 1, 1, 0]; commands as usize]).to_vec(),
    );
    g.prefer_local_buffer(r);
    r
}
impl Work {
    fn new(g: &mut FrameGraph, name: &str, capacity: u32, commands: u32) -> Self {
        let items = g.append_list(name, 8 * capacity as usize);
        g.prefer_local_buffer(items);
        Self {
            items,
            args: arguments(g, &format!("{name} indirect arguments"), commands),
        }
    }

    fn with_retained_capacity(
        g: &mut FrameGraph,
        name: &str,
        capacity: u32,
        commands: u32,
    ) -> Self {
        let work = Self::new(g, name, capacity, commands);
        g.retain_buffer_capacity(work.items);
        work
    }
}
fn compute(shader: &'static [u8], bindings: &[(Resource, Access)], push: Vec<u8>) -> Dispatch {
    Dispatch {
        shader: Shader::Compute(shader),
        bindings: bindings.to_vec(),
        push,
    }
}
struct ClusterView {
    uniform: Resource,
    visualize_lod: bool,
    plants: Option<PlantSettings>,
    previous_wind: Option<Resource>,
    skip_proxies: bool,
    mega: bool,
}
struct ClusterScene {
    assets: Resource,
    instances: Resource,
    view: Resource,
    stats: Resource,
    instance_count: u32,
    persistent_count: u32,
    capacity: u32,
    voxel_capacity: u32,
    brick_draw_capacity: u32,
    voxel_hit_ranges: Option<Resource>,
    shadow_capacity: u32,
    shadow_elements: [u64; 2],
    shadow_ranges: Vec<[u32; 4]>,
    shadow_roots: mega::Roots,
    shadow_sources: Vec<Arc<[u8]>>,
    level_widths: Vec<u32>,
    palette: Option<Resource>,
}

fn upload_streams(
    g: &mut FrameGraph,
    streams: &bvh::Streams,
    groups_override: Option<Arc<[u8]>>,
    page_table: Option<Resource>,
    placeholder: Resource,
    bones: Option<Resource>,
    addresses: &mut Vec<Resource>,
) -> Geometry {
    let tree = g.resident_input("Spatial BVH", streams.tree.clone());
    let groups = g.resident_input(
        "LOD groups",
        groups_override.unwrap_or_else(|| streams.groups.clone()),
    );
    let clusters = g.resident_input("Meshlets", streams.clusters.clone());
    let vertices = g.resident_input("Resident vertices", streams.vertices.clone());
    let indices = g.resident_input("Meshlet index stream", streams.indices.clone());
    addresses.extend([
        tree,
        groups,
        clusters,
        vertices,
        indices,
        bones.unwrap_or(vertices),
        page_table.unwrap_or(placeholder),
    ]);
    Geometry {
        vertices: vertices.into(),
        indices,
        clusters: Some(clusters),
        pages: page_table,
    }
}

struct Placement<'a> {
    proxy: &'a crate::scene::regions::Proxy,
    material: MaterialId,
    scale: f32,
    location: [usize; 2],
}
type RegionGroupMap<'a> = BTreeMap<MeshId, Vec<Placement<'a>>>;
type ProxyPage = std::sync::Weak<[crate::scene::regions::Proxy]>;

fn lod_scale(model: Mat4) -> f32 {
    cl::cut::max_scale(glam::Mat3::from_mat4(model).transpose().to_cols_array_2d())
}

/// Keep a placement's source row when other cells enter or leave. The dense view order is
/// separate because cluster traversal still groups instances by mesh.
#[derive(Default)]
pub(super) struct RegionTables {
    scales: std::collections::HashMap<usize, (ProxyPage, Vec<f32>)>,
    ids: Vec<Id>,
    order: Arc<[u32]>,
    order_rows: Option<crate::rdg::rows::Rows>,
    slots: crate::scene::IdMap<usize>,
    rows: Option<crate::rdg::rows::Rows>,
    wind: Option<crate::rdg::rows::Rows>,
}
impl RegionTables {
    fn assign(&mut self, ids: &[Id]) -> Result<Arc<[u32]>> {
        if self.ids == ids {
            return Ok(self.order.clone());
        }
        // Keep the slots of surviving placements, then fill holes in draw order.
        let bound = ids.len().saturating_mul(2).max(64);
        let mut occupied = vec![false; bound];
        let mut next_slots = crate::scene::IdMap::default();
        next_slots.reserve(ids.len());
        for id in ids {
            if let Some(&slot) = self.slots.get(id)
                && slot < bound
            {
                occupied[slot] = true;
                next_slots.insert(*id, slot);
            }
        }
        let mut free = occupied
            .iter()
            .enumerate()
            .filter_map(|(i, &used)| (!used).then_some(i));
        self.order = ids
            .iter()
            .map(|id| {
                let slot = next_slots
                    .entry(*id)
                    .or_insert_with(|| free.next().expect("at most one slot per placement"));
                u32::try_from(*slot)
            })
            .collect::<Result<Vec<_>, _>>()?
            .into();
        self.slots = next_slots;
        self.ids.clear();
        self.ids.extend_from_slice(ids);
        self.order_rows = Some(crate::rdg::rows::Rows::new(&self.order));
        Ok(self.order.clone())
    }
    fn update<T: Pod>(
        cache: &mut Option<crate::rdg::rows::Rows>,
        slots: &[u32],
        values: &[T],
    ) -> crate::rdg::rows::Rows {
        let rows = cache.get_or_insert_with(|| crate::rdg::rows::Rows::new::<T>(&[]));
        rows.resize_records(slots.iter().max().map_or(0, |n| *n as usize + 1));
        for (&slot, value) in slots.iter().zip(values) {
            rows.set(slot as usize, value);
        }
        rows.clone()
    }
}

fn collect_region_objects<'a>(s: &'a Snapshot, cache: &mut RegionTables) -> RegionGroupMap<'a> {
    let mut out = RegionGroupMap::new();
    let by_tag = &s.scene.routes.region_assets;
    cache.scales.retain(|_, (page, _)| page.strong_count() > 0);
    if s.region_proxies.is_empty() || by_tag.is_empty() {
        return out;
    }
    let eye = s.camera.eye();
    for (page_index, page) in s.region_proxies.iter().enumerate() {
        // Immutable page identity also covers changes to the linear transform. A weak
        // reference prevents address reuse while resident without keeping a sector loaded.
        let key = page.as_ptr() as usize;
        let (_, scales) = cache.scales.entry(key).or_insert_with(|| {
            (
                Arc::downgrade(page),
                page.iter().map(|p| lod_scale(p.model)).collect(),
            )
        });
        for (row, (proxy, &scale)) in page.iter().zip(scales.iter()).enumerate() {
            if let Some(&(mesh_id, mat_id)) = by_tag.get(&proxy.mesh)
                && s.region_visual_radius
                    .is_none_or(|radius| proxy.visible_from(eye, radius))
            {
                out.entry(mesh_id).or_default().push(Placement {
                    proxy,
                    material: mat_id,
                    scale,
                    location: [page_index, row],
                });
            }
        }
    }
    out
}

impl ClusterScene {
    #[allow(clippy::too_many_arguments)]
    fn upload(
        g: &mut FrameGraph,
        t: &mut Targets,
        s: &Snapshot,
        view: ClusterView,
        objects: &BTreeMap<MeshId, Vec<usize>>,
        region_objects: &RegionGroupMap,
        history_layout: &tables::ClusterHistory,
        cache: &mut BTreeMap<MeshId, Arc<bvh::Packed>>,
        pager: &mut super::paging::ScenePagePool,
        regional: &mut RegionTables,
    ) -> Result<(Self, super::paging::FramePaging)> {
        let resident_slots = !matches!(history_layout, tables::ClusterHistory::Promoted);
        let mut addresses = Vec::new();
        let mut instances = Vec::<SurfaceInstance>::new();
        let mut level_widths = Vec::<u32>::new();
        let mut capacity = 0u32;
        let mut voxel_capacity = 0u32;
        let mut brick_draw_capacity = 0u32;
        let mut hit_ranges = Vec::<[u32; 4]>::new();
        let mut hit_slots = 0u64;
        let mut raster_instance = 0u32;
        let mut shadow_capacity = 0u32;
        let mut shadow_ranges = Vec::new();
        let mut shadow_roots = mega::Roots::default();
        let mut shadow_sources = Vec::new();
        let mut shadow_first = 0u32;
        if view.mega {
            shadow_sources.push(s.scene.routes.bindings.clone());
        }
        let mut shadow_elements = [1u64; 2];
        let settings = view.plants.unwrap_or_default();
        let mut voxel_replacements = 0u32;

        // Ensure all scene ClusterLod prototypes (including sparse regional landmarks that may
        // temporarily leave `region_visual_radius`) stay acquired in `cache` and keep a stable
        // `shadow_sources` layout so GPU CLAS pools never flush on camera movement.
        let all_cluster_ids: std::collections::BTreeSet<MeshId> = objects
            .keys()
            .chain(region_objects.keys())
            .copied()
            .chain(
                s.scene
                    .routes
                    .region_assets
                    .values()
                    .map(|&(m, _)| m)
                    .filter(|id| {
                        s.scene
                            .meshes
                            .get(id)
                            .is_some_and(|e| e.hierarchy.is_some())
                    }),
            )
            .collect();
        cache.retain(|id, _| s.scene.meshes.contains_key(id));
        let mut paged_assets = Vec::new();
        for id in &all_cluster_ids {
            let e = &s.scene.meshes[id];
            let mixed = !matches!(settings.mode, FoliageMode::Triangles)
                && e.plant
                    .as_ref()
                    .is_some_and(|p| p.voxel_cell_size.is_some());
            if !cache.get(id).is_some_and(|p| p.matches(e, mixed)) {
                cache.insert(*id, bvh::Packed::acquire(e, mixed)?);
            }
            if let Some(vp) = &cache[id].paging {
                paged_assets.push(vp.clone());
            }
            if view.mega {
                mega::append_sources(&cache[id], &mut shadow_sources)?;
            }
        }
        let frame_paging = pager.begin_frame(g, s, &paged_assets)?;

        fn count_palettes(
            s: &Snapshot,
            counts: impl IntoIterator<Item = (MeshId, usize)>,
        ) -> Result<u32> {
            counts.into_iter().try_fold(0u32, |total, (id, n)| {
                let bones = s.scene.meshes[&id]
                    .plant
                    .as_ref()
                    .map_or(0, |p| p.bones.len());
                let added = bones
                    .checked_mul(n)
                    .context("plant palette capacity overflow")?;
                total
                    .checked_add(added.try_into()?)
                    .context("plant palette capacity overflow")
            })
        }
        let persistent_palette_matrices =
            count_palettes(s, objects.iter().map(|(&id, v)| (id, v.len())))?;
        let region_palette_matrices =
            count_palettes(s, region_objects.iter().map(|(&id, v)| (id, v.len())))?;
        let palette_matrices = persistent_palette_matrices
            .checked_add(region_palette_matrices)
            .context("plant palette capacity overflow")?;
        let create_palette = |g: &mut FrameGraph, name| {
            let buffer = g.local_buffer(name, 64 * palette_matrices as usize);
            // Cluster residency changes the joint count every frame. The compute pass rewrites the
            // live prefix, so each retired frame slot can reuse its allocation as the count shrinks.
            g.retain_buffer_capacity(buffer);
            buffer
        };
        let palette = (palette_matrices != 0).then(|| {
            if settings.wind > 0. {
                create_palette(g, "Wind joint palettes")
            } else {
                g.input(
                    "Rest-pose identity",
                    bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()).to_vec(),
                )
            }
        });
        let previous_palette = view
            .previous_wind
            .zip(palette)
            .map(|(camera, _)| (camera, create_palette(g, "Previous wind joint palettes")));
        #[derive(Clone, Copy, Pod, Zeroable)]
        #[repr(C)]
        struct PreviousPlant {
            model: [f32; 16],
            scale: [f32; 4],
        }
        let mut previous_models = Vec::new();
        let palette_address = palette.map(|r| t.address(r)).transpose()?;
        let mut resolve_assets = Vec::new();
        let mut proxies = Vec::new();
        let mut first_instance = 0u32;
        let mut first_bone = 0u32;
        for (id, objects) in objects {
            let e = &s.scene.meshes[id];
            let packed = &cache[id];
            let streams = if view.mega {
                shadow_roots.add(packed)?
            } else {
                &packed.streams
            };
            voxel_replacements = voxel_replacements
                .checked_add(packed.voxel_replacements)
                .context("DAG replacement counter overflow")?;
            let asset_index = (addresses.len() / 7).try_into()?;
            let bones = packed
                .bones
                .as_ref()
                .map(|data| g.resident_input("Plant rest skeleton", data.clone()));
            let (page_table, groups_override) = packed
                .paging
                .as_deref()
                .and_then(|vp| frame_paging.asset_binding(vp))
                .map_or((None, None), |(pt, gb)| (Some(pt), Some(gb)));
            let geometry = upload_streams(
                g,
                streams,
                groups_override,
                page_table,
                frame_paging.placeholder,
                bones,
                &mut addresses,
            );
            let n: u32 = objects.len().try_into()?;
            // A winning pixel carries one compact handle. Each prototype owns a
            // contiguous interval of instances and only its physical voxel pages
            // consume handle space. The table has one entry per asset, not per tree.
            if s.buffer_atomic64 && settings.raster != BrickRaster::Mesh {
                let stride = (packed.streams.shadow_count - packed.streams.count) * 64;
                hit_ranges.push([
                    raster_instance,
                    hit_slots as u32,
                    stride,
                    packed.streams.count,
                ]);
                hit_slots += u64::from(stride) * u64::from(n);
                raster_instance = raster_instance
                    .checked_add(n)
                    .context("cluster instance overflow")?;
            }
            if g.products.request_ray_proxies && !view.skip_proxies {
                let data = packed.proxy.get_or_init(|| proxy::prototype(e)).clone();
                if e.plant.is_some() && !settings.coarse_shadows {
                    let detail = packed
                        .shadow_detail
                        .get_or_init(|| proxy::Detail::new(e, packed.paging.is_some()));
                    let verts_res = detail.vertices_resource(g, geometry.vertices.resource);
                    let batches = detail.batches(g, s, objects, first_instance, verts_res, data);
                    proxies.extend(batches.into_iter().map(|batch| (*id, batch)));
                } else {
                    proxies.push((*id, proxy::Batch::coarse(data, first_instance, n)));
                }
                first_instance = first_instance
                    .checked_add(n)
                    .context("ray instance overflow")?;
            }
            for (total, per) in shadow_elements.iter_mut().zip(streams.shadow_elements) {
                *total = total.saturating_add(per.saturating_mul(u64::from(n)));
            }
            if view.mega {
                shadow_ranges.push([
                    shadow_first,
                    shadow_capacity,
                    streams.shadow_count,
                    (id.0 as u32).wrapping_mul(0x9e37_79b9) | 1,
                ]);
                shadow_capacity =
                    shadow_capacity.saturating_add(streams.shadow_count.saturating_mul(n));
                shadow_first = shadow_first
                    .checked_add(n)
                    .context("shadow instance overflow")?;
            }
            capacity = packed
                .streams
                .count
                .checked_mul(n)
                .and_then(|v| capacity.checked_add(v))
                .context("global cluster list exceeds 32-bit indexing")?;
            // A visible cluster enters exactly one of the triangle and brick lists.
            // Their combined upper bound has already been checked above.
            voxel_capacity += packed.streams.voxel_count * n;
            brick_draw_capacity = packed
                .streams
                .brick_draws
                .checked_mul(n)
                .and_then(|v| brick_draw_capacity.checked_add(v))
                .context("brick draw list exceeds 32-bit indexing")?;
            // Every node on a level has at least one distinct descendant cluster.
            let widths = &packed.streams.level_widths;
            if level_widths.len() < widths.len() {
                level_widths.resize(widths.len(), 0);
            }
            for (width, &asset_width) in level_widths.iter_mut().zip(widths) {
                *width = n
                    .checked_mul(asset_width)
                    .and_then(|v| width.checked_add(v))
                    .context("global BVH frontier exceeds 32-bit indexing")?;
            }
            if resident_slots {
                let mut flags = u32::from(view.visualize_lod) << 5;
                if let Some(plant) = &e.plant {
                    flags |= PLANT;
                    if settings.wind > 0. {
                        flags |= WIND_DEFORM;
                    }
                    if settings.visualize {
                        flags |= GEOMETRY_VIEW;
                    }
                    if plant.voxel_cell_size.is_some() {
                        flags |= HAS_VOXEL;
                    }
                    if s.temporal.is_some() && settings.wind > 0. && plant.displacement_bound > 0. {
                        flags |= SurfaceInstance::TEMPORAL_REACTIVE;
                    }
                }
                let cluster_word = match geometry.pages {
                    None => 1,
                    Some(pages) => 2u32
                        .checked_add(t.address(pages)?)
                        .context("page table address slot overflow")?,
                };
                resolve_assets.push([
                    t.address(geometry.vertices)?,
                    t.address(geometry.indices)?,
                    t.address(geometry.clusters.unwrap())?,
                    cluster_word,
                    flags,
                    palette_address.unwrap_or(0),
                    0,
                    0,
                ]);
                continue;
            }
            g.products.instance_visits += objects.len();
            for &slot in objects {
                let i = &s.scene.instances[slot];
                let model = i.model;
                let mut obj = t.material(s, i, model)?;
                obj.params[2] =
                    cl::cut::max_scale(glam::Mat3::from_mat4(model).transpose().to_cols_array_2d());
                obj.tex[3] |= u32::from(view.visualize_lod) << 5;
                obj.routing[2] = asset_index;
                if let Some(plant) = &e.plant {
                    apply_plant_flags(
                        &mut obj,
                        plant,
                        &settings,
                        view.plants.is_some_and(|s| s.visualize),
                        s.temporal.is_some(),
                        &mut first_bone,
                    );
                }
                let history = s.surface_history(i)?;
                let prior_model = history.as_ref().and_then(|h| h.previous_model);
                if previous_palette.is_some() {
                    let old = prior_model.unwrap_or(model);
                    let scale = if old == model {
                        obj.params[2]
                    } else {
                        cl::cut::max_scale(
                            glam::Mat3::from_mat4(old).transpose().to_cols_array_2d(),
                        )
                    };
                    previous_models.push(PreviousPlant {
                        model: old.to_cols_array(),
                        scale: [scale, 0., 0., 0.],
                    });
                }
                let motion = history.map(|history| {
                    let source = match (prior_model, previous_palette) {
                        (Some(previous_model), Some((_, palette))) if e.plant.is_some() => {
                            MotionSource::Wind {
                                previous_model,
                                palette,
                            }
                        }
                        (Some(previous_model), _) => MotionSource::rigid(model, previous_model),
                        (None, _) => MotionSource::Unavailable,
                    };
                    (history, source)
                });
                let mut resolve = obj;
                if obj.tex[3] & PLANT != 0 {
                    resolve.routing[2] = palette_address.unwrap();
                }
                obj.routing[1] = t.register(resolve, geometry, motion)?;
                instances.push(obj);
            }
        }

        let persistent_count: u32 = objects.values().map(Vec::len).sum::<usize>().try_into()?;
        let region_count: u32 = region_objects
            .values()
            .map(Vec::len)
            .sum::<usize>()
            .try_into()?;
        let instance_count = persistent_count
            .checked_add(region_count)
            .context("cluster instance count overflow")?;

        let (mut instances_res, gpu_previous) = if resident_slots {
            let (cull, prev_plants) = tables::prepare(
                g,
                t,
                s,
                &resolve_assets,
                persistent_count,
                region_count,
                previous_palette.map(|(_, p)| p),
                history_layout,
            )?;
            (Some(cull), prev_plants)
        } else {
            (None, None)
        };

        // Append CPU-streamed `WorldIndex` regional placements directly into the unified `ClusterScene`.
        let mut region_instances = Vec::<SurfaceInstance>::with_capacity(region_count as usize);
        let mut region_prev_models = Vec::<PreviousPlant>::new();
        if resident_slots {
            first_bone = persistent_palette_matrices;
        }
        for (id, placements) in region_objects {
            let e = &s.scene.meshes[id];
            let packed = &cache[id];
            let asset_index = (addresses.len() / 7).try_into()?;
            let streams = if view.mega {
                shadow_roots.add(packed)?
            } else {
                &packed.streams
            };
            let bones = packed
                .bones
                .as_ref()
                .map(|data| g.resident_input("Plant rest skeleton", data.clone()));
            let (page_table, groups_override) = packed
                .paging
                .as_deref()
                .and_then(|vp| frame_paging.asset_binding(vp))
                .map_or((None, None), |(pt, gb)| (Some(pt), Some(gb)));
            let geometry = upload_streams(
                g,
                streams,
                groups_override,
                page_table,
                frame_paging.placeholder,
                bones,
                &mut addresses,
            );
            let n: u32 = placements.len().try_into()?;
            if s.buffer_atomic64 && settings.raster != BrickRaster::Mesh {
                let stride = (packed.streams.shadow_count - packed.streams.count) * 64;
                hit_ranges.push([
                    raster_instance,
                    hit_slots as u32,
                    stride,
                    packed.streams.count,
                ]);
                hit_slots += u64::from(stride) * u64::from(n);
                raster_instance = raster_instance
                    .checked_add(n)
                    .context("cluster instance overflow")?;
            }
            for (total, per) in shadow_elements.iter_mut().zip(streams.shadow_elements) {
                *total = total.saturating_add(per.saturating_mul(u64::from(n)));
            }
            if view.mega {
                shadow_ranges.push([
                    shadow_first,
                    shadow_capacity,
                    streams.shadow_count,
                    (id.0 as u32).wrapping_mul(0x9e37_79b9) | 1,
                ]);
                shadow_capacity =
                    shadow_capacity.saturating_add(streams.shadow_count.saturating_mul(n));
                shadow_first = shadow_first
                    .checked_add(n)
                    .context("shadow instance overflow")?;
            }
            capacity = packed
                .streams
                .count
                .checked_mul(n)
                .and_then(|v| capacity.checked_add(v))
                .context("global cluster list exceeds 32-bit indexing")?;
            voxel_capacity += packed.streams.voxel_count * n;
            brick_draw_capacity = packed
                .streams
                .brick_draws
                .checked_mul(n)
                .and_then(|v| brick_draw_capacity.checked_add(v))
                .context("brick draw list exceeds 32-bit indexing")?;
            let widths = &packed.streams.level_widths;
            if level_widths.len() < widths.len() {
                level_widths.resize(widths.len(), 0);
            }
            for (width, &asset_width) in level_widths.iter_mut().zip(widths) {
                *width = n
                    .checked_mul(asset_width)
                    .and_then(|v| width.checked_add(v))
                    .context("global BVH frontier exceeds 32-bit indexing")?;
            }
            g.products.instance_visits += placements.len();
            let geometry_refs = t.geometry_addresses(geometry)?;
            let mut last_material = None;
            for &Placement {
                proxy,
                material: mat_id,
                scale,
                location,
            } in placements
            {
                let model = proxy.model;
                let history = s
                    .temporal
                    .as_ref()
                    .map(|frame| frame.region_history_at(location))
                    .transpose()?;
                let previous_model = history.as_ref().and_then(|(_, m)| *m).unwrap_or(model);
                let (material_slot, mut obj) = match last_material {
                    Some((id, slot, template)) if id == mat_id => (slot, template),
                    _ => {
                        let slot = s.scene.routes.material_slots[&mat_id];
                        let template = t.material_value(s, &s.scene.materials[&mat_id], slot)?;
                        last_material = Some((mat_id, slot, template));
                        (slot, template)
                    }
                };
                obj.model = model.to_cols_array();
                obj.params[2] = scale;
                obj.tex[3] |= u32::from(view.visualize_lod) << 5;
                obj.routing[2] = asset_index;
                if let Some(plant) = &e.plant {
                    apply_plant_flags(
                        &mut obj,
                        plant,
                        &settings,
                        view.plants.is_some_and(|s| s.visualize),
                        s.temporal.is_some(),
                        &mut first_bone,
                    );
                }
                if previous_palette.is_some() {
                    let record = PreviousPlant {
                        model: previous_model.to_cols_array(),
                        scale: [
                            if model.x_axis == previous_model.x_axis
                                && model.y_axis == previous_model.y_axis
                                && model.z_axis == previous_model.z_axis
                            {
                                scale
                            } else {
                                lod_scale(previous_model)
                            },
                            0.,
                            0.,
                            0.,
                        ],
                    };
                    if resident_slots {
                        region_prev_models.push(record);
                    } else {
                        previous_models.push(record);
                    }
                }
                let motion = history.map(|(h, _)| {
                    let source = match previous_palette {
                        Some((_, palette)) if e.plant.is_some() => MotionSource::Wind {
                            previous_model,
                            palette,
                        },
                        _ => MotionSource::rigid(model, previous_model),
                    };
                    (h, source)
                });
                let mut resolve = obj;
                if obj.tex[3] & PLANT != 0 {
                    resolve.routing[2] = palette_address.unwrap();
                }
                obj.routing[1] =
                    t.register_region(s, material_slot, resolve, geometry_refs, motion)?;
                if let Some(counted) = &mut g.products.counted_region_surfaces {
                    counted.register(proxy.mesh, obj.routing[1]);
                }
                if resident_slots {
                    region_instances.push(obj);
                } else {
                    instances.push(obj);
                }
            }
        }

        if resident_slots && !region_instances.is_empty() {
            let cull = instances_res.unwrap();
            let words_per_inst = (size_of::<SurfaceInstance>() / 4) as u32;
            let ids: Vec<_> = region_objects
                .values()
                .flatten()
                .map(|p| p.proxy.id)
                .collect();
            let slots = regional.assign(&ids)?;
            let order = g.table(
                "Regional placement slots",
                regional.order_rows.as_ref().unwrap(),
            );
            let rows = RegionTables::update(&mut regional.rows, &slots, &region_instances);
            let source = g.table("Regional cluster instances", &rows);
            append_surface_tail(
                g,
                "Append regional cluster instances",
                source,
                order,
                cull,
                [persistent_count, region_count, words_per_inst],
            );
            if let Some(old_plants_buf) = gpu_previous
                && !region_prev_models.is_empty()
            {
                let rows = RegionTables::update(&mut regional.wind, &slots, &region_prev_models);
                let source = g.table("Regional previous plant transforms", &rows);
                append_surface_tail(
                    g,
                    "Append regional previous plant transforms",
                    source,
                    order,
                    old_plants_buf,
                    [persistent_count, region_count, 20],
                );
            }
        }

        let mut counts = [0u32; 27];
        for (_, batch) in &proxies {
            let (index, instances, triangles) = batch.stats()?;
            counts[22 + index] += instances;
            counts[23 + index] = counts[23 + index]
                .checked_add(triangles)
                .context("scene shadow triangle count overflow")?;
        }
        counts[16] = capacity;
        counts[21] = voxel_replacements;
        let stats = g.input("Cluster counters", bytemuck::bytes_of(&counts).to_vec());
        g.prefer_local_buffer(stats);
        let assets = g.address_table(addresses);
        let instances = match instances_res.take() {
            Some(cull) => cull,
            None => g.input(
                "Cluster instances",
                bytemuck::cast_slice(&instances).to_vec(),
            ),
        };
        if let Some(palette) = palette {
            let wind_stats = g.input("Vegetation wind counters", vec![0; 8]);
            if settings.wind > 0. {
                let groups = instance_count.div_ceil(64);
                let animate_shadows = u32::from(g.products.request_ray_proxies);
                g.pass_in(
                    PassPhase::Animation,
                    "Vegetation wind palettes",
                    Op::Compute {
                        program: compute(
                            spirv!("plants.comp"),
                            &[
                                (assets, R),
                                (instances, R),
                                (view.uniform, R),
                                (palette, Access::ComputeWriteThenRead),
                                (wind_stats, RW),
                            ],
                            bytemuck::bytes_of(&[instance_count, animate_shadows]).to_vec(),
                        ),
                        groups: [groups.min(32768), groups.div_ceil(32768), 1],
                    },
                );
            }
            g.pass(
                "Vegetation wind statistics",
                Op::Counters {
                    buffer: wind_stats,
                    first: 0,
                    labels: WIND_LABELS.to_vec(),
                },
            );
        }
        if !proxies.is_empty() {
            let layout =
                g.resident_input("Cluster material bindings", s.scene.routes.bindings.clone());
            for (mesh, batch) in proxies {
                batch.publish(g, mesh, instances, layout, palette)?;
            }
        }
        if let Some((camera, palette)) = previous_palette {
            let models = gpu_previous.unwrap_or_else(|| {
                g.input(
                    "Previous plant transforms",
                    bytemuck::cast_slice(&previous_models).to_vec(),
                )
            });
            let groups = instance_count.div_ceil(64);
            g.pass_in(
                PassPhase::Animation,
                "Previous vegetation wind palettes",
                Op::Compute {
                    program: compute(
                        spirv!("plants_previous.comp"),
                        &[
                            (assets, R),
                            (instances, R),
                            (camera, R),
                            (palette, Access::ComputeWriteThenRead),
                            (models, R),
                        ],
                        instance_count.to_ne_bytes().to_vec(),
                    ),
                    groups: [groups.min(32768), groups.div_ceil(32768), 1],
                },
            );
        }
        let voxel_hit_ranges =
            (!hit_ranges.is_empty() && (1..u64::from(u32::MAX)).contains(&hit_slots)).then(|| {
                g.input(
                    "Voxel hit ID ranges",
                    bytemuck::cast_slice(&hit_ranges).to_vec(),
                )
            });
        if brick_draw_capacity != 0
            && matches!(settings.raster, BrickRaster::Compute | BrickRaster::Compare)
        {
            ensure!(
                s.buffer_atomic64,
                "compute voxel raster requires shaderBufferInt64Atomics and shaderInt64"
            );
            ensure!(
                voxel_hit_ranges.is_some(),
                "scene exceeds the 32-bit voxel hit ID range"
            );
        }
        Ok((
            Self {
                assets,
                instance_count,
                persistent_count,
                instances,
                stats,
                capacity,
                voxel_capacity,
                brick_draw_capacity,
                voxel_hit_ranges,
                shadow_capacity,
                shadow_elements,
                shadow_ranges,
                shadow_roots,
                shadow_sources,
                level_widths,
                view: view.uniform,
                palette,
            },
            frame_paging,
        ))
    }

    fn cull(&self, g: &mut FrameGraph, feedback: Resource) -> Result<Work> {
        // Two disjoint ranges in one global node list alternate as source and
        // destination. Each depth has its own zeroed count and dispatch record.
        let mut widths = [0u32; 2];
        for (level, &width) in self.level_widths.iter().enumerate() {
            widths[level % 2] = widths[level % 2].max(width);
        }
        let slots = widths[0]
            .checked_add(widths[1])
            .ok_or_else(|| anyhow::anyhow!("global BVH node list exceeds 32-bit indexing"))?;
        let nodes = g.local_buffer("Global BVH node list", 8 * slots as usize);
        let levels = self.level_widths.len();
        let counts = g.input("BVH frontier counts", vec![0; 4 * levels]);
        g.prefer_local_buffer(counts);
        let dispatches = (0..levels)
            .map(|level| arguments(g, &format!("BVH level {level} dispatch"), 1))
            .collect::<Vec<_>>();
        let root_groups = self.instance_count.div_ceil(64);
        g.pass_in(
            PassPhase::Culling,
            "GPU instance frustum",
            Op::Compute {
                program: compute(
                    spirv!("instances.comp"),
                    &[
                        (self.assets, R),
                        (self.instances, R),
                        (self.view, R),
                        (nodes, W),
                        (dispatches[0], RW),
                        (self.stats, RW),
                        (counts, RW),
                    ],
                    self.instance_count.to_ne_bytes().to_vec(),
                ),
                groups: [root_groups.min(32768), root_groups.div_ceil(32768), 1],
            },
        );
        let clusters =
            Work::with_retained_capacity(g, "Global cluster candidates", self.capacity, 1);
        let bases = [0, widths[0]];
        for (level, &args) in dispatches.iter().enumerate() {
            let next = dispatches.get(level + 1);
            let mut bindings = vec![
                (self.assets, R),
                (self.instances, R),
                (self.view, R),
                (nodes, if next.is_some() { RW } else { R }),
                (clusters.items, RW),
                (clusters.args, RW),
                (self.stats, RW),
                (counts, if next.is_some() { RW } else { R }),
            ];
            let shader: &'static [u8] = if let Some(&next) = next {
                bindings.push((next, RW));
                bindings.push((feedback, RW));
                spirv!("bvh.comp")
            } else {
                bindings.push((feedback, RW));
                spirv!("bvh_last.comp")
            };
            let push = [level as u32, bases[level % 2], bases[(level + 1) % 2]];
            g.pass_in(
                PassPhase::Culling,
                &format!("GPU BVH level {level}"),
                Op::ComputeIndirect {
                    program: compute(shader, &bindings, bytemuck::bytes_of(&push).to_vec()),
                    args,
                    offset: 0,
                },
            );
        }
        let selected = Work::with_retained_capacity(g, "LOD selected clusters", self.capacity, 1);
        g.pass_in(
            PassPhase::Culling,
            "GPU cluster cull",
            Op::ComputeIndirect {
                program: compute(
                    spirv!("cluster_cull.comp"),
                    &[
                        (self.assets, R),
                        (self.instances, R),
                        (self.view, R),
                        (clusters.items, R),
                        (selected.items, RW),
                        (selected.args, RW),
                        (self.stats, RW),
                        (feedback, RW),
                    ],
                    vec![],
                ),
                args: clusters.args,
                offset: 0,
            },
        );
        Ok(selected)
    }

    #[allow(clippy::too_many_arguments)]
    fn visibility(
        &self,
        g: &mut FrameGraph,
        history: Resource,
        input: Work,
        out: Work,
        deferred: Option<Work>,
        bricks: Option<&bricks::BrickJobs>,
        hiz_shift: Vec3,
    ) {
        let mut bindings = vec![
            (self.assets, R),
            (self.instances, R),
            (input.items, R),
            (history, R),
            (self.view, R),
            (out.items, RW),
            (out.args, RW),
            (self.stats, RW),
        ];
        let variants: (&'static [u8], &'static [u8]) = match bricks {
            None => (spirv!("occlusion.comp"), spirv!("occlusion_post.comp")),
            Some(_) => (
                spirv!("occlusion_bricks.comp"),
                spirv!("occlusion_bricks_post.comp"),
            ),
        };
        let (name, shader, push) = if let Some(defer) = deferred {
            bindings.extend([(defer.items, RW), (defer.args, RW)]);
            (
                "Main Hi-Z cull",
                variants.0,
                bytemuck::bytes_of(&hiz_shift.to_array()).to_vec(),
            )
        } else {
            ("Post Hi-Z retest", variants.1, vec![])
        };
        if let Some(jobs) = bricks {
            bindings.extend(jobs.outputs());
        }
        g.pass_in(
            PassPhase::Culling,
            name,
            Op::ComputeIndirect {
                program: compute(shader, &bindings, push),
                args: input.args,
                offset: 0,
            },
        );
    }

    fn draw(&self, g: &mut FrameGraph, t: &mut Targets, out: Work, name: &str) {
        for page in 0..(self.capacity - self.voxel_capacity).div_ceil(DRAW_PAGE_SIZE) {
            let mut bindings = vec![
                (self.assets, M),
                (self.instances, M),
                (self.view, M),
                (out.items, M),
            ];
            let (mesh, fragment): (&'static [u8], &'static [u8]) =
                if let Some(palette) = self.palette {
                    bindings.push((palette, M));
                    (
                        spirv!("cluster_plant.mesh"),
                        spirv!("visibility_plant.frag"),
                    )
                } else {
                    (spirv!("cluster.mesh"), spirv!("visibility.frag"))
                };
            let program = Dispatch {
                shader: Shader::Mesh(mesh, fragment),
                bindings,
                push: (page * DRAW_PAGE_SIZE).to_ne_bytes().to_vec(),
            };
            g.pass(
                name,
                Op::Draw {
                    program,
                    color: t.visibility,
                    depth: t.depth,
                    clear: t.clear,
                    count: DrawCount::MeshIndirect {
                        args: out.args,
                        offset: 16 * u64::from(page),
                    },
                },
            );
            t.clear = false;
        }
    }
}
fn apply_plant_flags(
    obj: &mut SurfaceInstance,
    plant: &crate::scene::PlantGeometry,
    settings: &PlantSettings,
    visualize_plant: bool,
    has_temporal: bool,
    first_bone: &mut u32,
) {
    obj.tex[3] |= PLANT;
    if settings.wind > 0. {
        obj.tex[3] |= WIND_DEFORM;
    }
    if visualize_plant {
        obj.tex[3] |= GEOMETRY_VIEW;
    }
    obj.routing[3] = *first_bone;
    *first_bone += plant.bones.len() as u32;
    if plant.voxel_cell_size.is_some() {
        obj.tex[3] |= HAS_VOXEL;
    }
    if has_temporal && settings.wind > 0. && plant.displacement_bound > 0. {
        obj.tex[3] |= SurfaceInstance::TEMPORAL_REACTIVE;
    }
}

fn append_surface_tail(
    g: &mut FrameGraph,
    pass_name: &str,
    src: Resource,
    order: Resource,
    dst: Resource,
    [base, count, stride]: [u32; 3],
) {
    let count_words = count * stride;
    let groups = count_words.div_ceil(64);
    g.pass_in(
        PassPhase::Raster,
        pass_name,
        Op::Compute {
            program: compute(
                spirv!("regional_surface_tail.comp"),
                &[(src, R), (dst, RW), (order, R)],
                bytemuck::bytes_of(&[base * stride, count_words, stride]).to_vec(),
            ),
            groups: [groups.min(32768), groups.div_ceil(32768), 1],
        },
    );
}

impl ClusterLod {
    pub(crate) fn draw_with(
        &self,
        g: &mut FrameGraph,
        t: &mut Targets,
        s: &Snapshot,
        ordinary: impl FnOnce(&mut FrameGraph, &mut Targets) -> Result<()>,
    ) -> Result<()> {
        g.products.counted_region_surfaces = s
            .scene
            .setting(super::COUNTED_REGION_TAGS)
            .map(super::count_visible::CountedSurfaces::decode)
            .transpose()?;
        let debug = s
            .scene
            .setting(VISUALIZE)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let plants = s
            .scene
            .setting(PLANT_SETTING)
            .map(PlantSettings::decode)
            .transpose()?;
        let pixel_error = self.pixel_error(s)?;
        let history_layout = tables::ClusterHistory::for_view(s)?;
        let fast = !matches!(history_layout, tables::ClusterHistory::Promoted);
        t.full_upload = !fast;
        let mut full = BTreeMap::new();
        let groups = if fast {
            s.scene.routes.groups.as_ref()
        } else {
            g.products.instance_visits += s.scene.instances.len();
            for (idx, i) in s.scene.instances.iter().enumerate() {
                if Self::owns(s, i) {
                    full.entry(i.mesh).or_insert_with(Vec::new).push(idx);
                }
            }
            &full
        };
        let mut regional = self.region_tables[usize::from(s.secondary_view)]
            .lock()
            .unwrap();
        let region_objects = collect_region_objects(s, &mut regional);
        if groups.is_empty() && region_objects.is_empty() {
            self.pager.lock().unwrap().idle(s.secondary_view);
            return ordinary(g, t);
        }
        let pyramid = Pyramid::new(s.extent)?;
        let history = g.history_buffer(
            "Temporal Hi-Z and camera",
            self.history,
            (pyramid.header as usize + 17) * 4,
        );
        g.prefer_local_buffer(history);
        let hints = g.products.ray_shadow_hints;
        let want_mega =
            plants.is_none_or(|v| v.mega_shadows || (v.prefer_mega_shadows && !v.coarse_shadows));
        let mega = want_mega
            && s.ray_caps.clusters
            && s.ray_caps.pipeline
            && g.products.request_ray_proxies
            && crate::render::rays::view(s).is_none()
            && hints.is_some_and(|h| h.pipeline_rays);
        let indirect = hints.is_some_and(|cfg| cfg.indirect);
        let (caster_rays, light_count) =
            if mega && !indirect && hints.is_some_and(|cfg| cfg.scene_lights) {
                mega::caster_directions(s)
            } else {
                ([[0.; 4]; 2], -1.)
            };
        let origin_wind_phase = ((s.region_origin[0] as f64 * 32.0 * 0.27
            + s.region_origin[1] as f64 * 32.0 * 0.34)
            .rem_euclid(20.0 * std::f64::consts::TAU)) as f32;
        let hiz_shift = {
            let mut slot = self.hiz_origin[usize::from(s.secondary_view)]
                .lock()
                .unwrap();
            slot.replace(s.region_origin).map_or(Vec3::ZERO, |old| {
                crate::scene::regions::cell_offset(s.region_origin, old)
            })
        };
        let camera = View {
            caster_rays,
            vp: s.view_projection().to_cols_array(),
            inverse_vp: s.view_projection().inverse().to_cols_array(),
            eye: s
                .camera
                .eye()
                .extend(s.extent[1] as f32 * 0.5 / 25f32.to_radians().tan())
                .into(),
            screen: [s.extent[0], s.extent[1], pyramid.header, DRAW_PAGE_SIZE],
            settings: [
                pixel_error,
                s.camera.near_plane(),
                plants.map_or(0., |s| s.time),
                plants.map_or(0., |s| s.wind),
            ],
            foliage: [
                plants.map_or(pixel_error, |plant| match plant.mode {
                    FoliageMode::Auto => plant.pixels,
                    FoliageMode::Triangles => pixel_error.min(0.55),
                    FoliageMode::Voxels => (4. * plant.pixels).max(2.),
                }),
                u32::from(mega) as f32,
                light_count,
                origin_wind_phase,
            ],
        };
        let view = g.input("Cluster camera", bytemuck::bytes_of(&camera).to_vec());
        let previous_wind = s.temporal.as_ref().and_then(|frame| {
            let previous = frame.previous_scene.as_ref()?.setting(PLANT_SETTING)?;
            PlantSettings::decode(previous)
                .ok()
                .filter(|old| old.wind > 0. || plants.is_some_and(|now| now.wind > 0.))
                .map(|old| {
                    let mut wind_view = camera;
                    wind_view.eye = frame.previous_camera.eye().extend(camera.eye[3]).into();
                    wind_view.settings[1] = frame.previous_camera.near_plane();
                    wind_view.settings[2] = old.time;
                    wind_view.settings[3] = old.wind;
                    g.input(
                        "Previous wind settings",
                        bytemuck::bytes_of(&wind_view).to_vec(),
                    )
                })
        });
        let proxy_start = g.products.ray_surfaces.len();
        let mut pager = self.pager.lock().unwrap();
        let (scene, frame_paging) = ClusterScene::upload(
            g,
            t,
            s,
            ClusterView {
                uniform: view,
                visualize_lod: debug,
                plants,
                previous_wind,
                skip_proxies: mega,
                mega,
            },
            groups,
            &region_objects,
            &history_layout,
            &mut self.cache.lock().unwrap(),
            &mut pager,
            &mut regional,
        )?;
        let selected = scene.cull(g, frame_paging.feedback)?;
        frame_paging.finish(&mut pager, g, s.secondary_view);
        drop(pager);
        if mega {
            let (models, _) = t.scene_tables(g, s)?;
            let layout =
                g.resident_input("Shadow instance layout", s.scene.routes.bindings.clone());
            mega::publish(
                g,
                &scene,
                selected,
                proxy_start,
                [layout, models],
                plants.is_some_and(|v| v.rebuild_clusters),
                self.shadow_budget.pages(&s.scene)?,
            )?;
        }
        let triangle_capacity = scene.capacity - scene.voxel_capacity;
        let pages = triangle_capacity.div_ceil(DRAW_PAGE_SIZE);
        let main =
            Work::with_retained_capacity(g, "Main visible clusters", triangle_capacity, pages);
        let deferred = Work::with_retained_capacity(g, "Deferred clusters", scene.capacity, 1);
        let post = Work::with_retained_capacity(g, "Recovered clusters", triangle_capacity, pages);
        let compare = plants.is_some_and(|p| p.raster == BrickRaster::Compare);
        let bricks = bricks::BrickJobs::new(g, scene.brick_draw_capacity);
        scene.visibility(
            g,
            history,
            selected,
            main,
            Some(deferred),
            bricks.as_ref(),
            hiz_shift,
        );
        scene.draw(g, t, main, "Main mesh visibility");
        ordinary(g, t)?;

        // A triangle-only intermediate pyramid is conservative. Main and
        // recovered brick jobs wait for the final opaque triangle depth.
        pyramid.build(g, t.depth, history, view, "Current Hi-Z")?;
        scene.visibility(
            g,
            history,
            deferred,
            post,
            None,
            bricks.as_ref(),
            Vec3::ZERO,
        );
        scene.draw(g, t, post, "Post mesh visibility");
        if let Some(jobs) = &bricks {
            if let Some(ranges) = scene.voxel_hit_ranges {
                let raster = bricks::SoftwareRaster::new(g, t, ranges, compare);
                raster.trace(g, &scene, jobs);
                raster.finish(g, t, &scene, jobs);
            } else {
                jobs.draw_mesh(g, t, &scene);
            }
        }
        g.pass(
            "Cluster statistics",
            Op::Counters {
                buffer: scene.stats,
                first: 0,
                labels: if scene.palette.is_some() {
                    [LABELS, PLANT_LABELS].concat()
                } else {
                    LABELS.to_vec()
                },
            },
        );
        pyramid.build(g, t.depth, history, view, "History Hi-Z")?;
        Ok(())
    }
    pub(crate) fn owns(s: &Snapshot, i: &RenderInstance) -> bool {
        !i.requires_alpha_coverage(&s.scene.materials)
            && i.geometry_path(&s.scene.meshes[&i.mesh], true) == GeometryPath::ClusterLod
    }
    pub(crate) fn atmosphere(
        g: &mut FrameGraph,
        s: &Snapshot,
        inputs: crate::render::SceneLayers,
    ) -> Result<()> {
        let debug = s
            .scene
            .setting(VISUALIZE)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let plants = s
            .scene
            .setting(PLANT_SETTING)
            .map(PlantSettings::decode)
            .transpose()?;
        if let Some(plants) = plants {
            plant::render_atmosphere(g, s, inputs, debug || plants.visualize, plants);
        }
        Ok(())
    }
}
impl Technique for ClusterLod {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Forward::prewarm_visibility_shaders(shaders);
        shaders.extend([
            Shader::Compute(spirv!("bvh.comp")),
            Shader::Compute(spirv!("bvh_last.comp")),
            Shader::Compute(spirv!("cluster_cull.comp")),
            Shader::Compute(spirv!("cluster_tables.comp")),
            Shader::Compute(spirv!("instances.comp")),
            Shader::Compute(spirv!("occlusion.comp")),
            Shader::Compute(spirv!("occlusion_post.comp")),
            Shader::Compute(spirv!("occlusion_bricks.comp")),
            Shader::Compute(spirv!("occlusion_bricks_post.comp")),
            Shader::Compute(spirv!("hiz_depth.comp")),
            Shader::Compute(spirv!("hiz.comp")),
            Shader::Mesh(spirv!("cluster.mesh"), spirv!("visibility.frag")),
            Shader::Mesh(
                spirv!("cluster_plant.mesh"),
                spirv!("visibility_plant.frag"),
            ),
            Shader::Mesh(spirv!("brick.mesh"), spirv!("brick.frag")),
            Shader::Compute(spirv!("brick_seed.comp")),
            Shader::Compute(spirv!("brick_raster.comp")),
            Shader::Compute(spirv!("brick_raster_measure.comp")),
            Shader::Compute(spirv!("brick_resolve.comp")),
            Shader::Compute(spirv!("brick_compare.comp")),
            Shader::Compute(spirv!("plants.comp")),
            Shader::Compute(spirv!("plants_previous.comp")),
            Shader::Compute(spirv!("vegetation_sky.comp")),
            Shader::Compute(spirv!("vegetation_sky_hdr.comp")),
            Shader::Compute(spirv!("shadow_cut_cost.comp")),
            Shader::Compute(spirv!("shadow_cut_priority.comp")),
            Shader::Compute(spirv!("shadow_cut_admit.comp")),
            Shader::Compute(spirv!("shadow_cut_roots.comp")),
            Shader::Compute(spirv!("brick_clas.comp")),
            Shader::Compute(spirv!("mega_clusters.comp")),
            Shader::Compute(spirv!("mega_finalize.comp")),
        ]);
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        build_frame_with_post(
            s,
            Atlas::cached(&s.scene)?,
            |g, t| {
                self.draw_with(g, t, s, |g, t| {
                    let front = Forward::default();
                    let slots = &s.scene.routes.ordinary;
                    g.products.instance_visits += slots.len();
                    let mut draws = crate::render::OrdinaryDrawList::default();
                    for surface in front.prepare_surfaces(
                        s,
                        slots.iter().map(|&i| &s.scene.instances[i]).collect(),
                    )? {
                        let material = t.material(s, surface.instance, Mat4::IDENTITY)?;
                        surface.draw(g, t, s, material, &mut draws)?;
                    }
                    draws.emit(g, t, s)
                })
            },
            |g, inputs| Self::atmosphere(g, s, inputs),
            |_, _| Ok(()),
        )
    }
}

#[cfg(test)]
mod region_tests {
    use super::*;
    use crate::scene::regions::{Proxy, WorldIndex};

    #[test]
    fn remapped_cluster_history_uses_previous_tokens_and_rejects_new_occupants() -> Result<()> {
        use crate::render::post::{Mode, Sequence, Settings};
        let mut world = World::demo();
        crate::render::clusters::prepare(&mut world)?;
        // The other demo specimen uses an outline and takes the ordinary path.
        let clustered = world
            .entities
            .values()
            .find(|e| e.instance.as_ref().is_some_and(|i| !i.outline))
            .unwrap()
            .clone();
        world.spawn(clustered);
        let technique: Arc<dyn Technique> = Arc::new(ClusterLod::default());
        let snapshot =
            |world: &World| Snapshot::new(world, Camera::default(), [96, 96], Default::default());
        let mut previous = snapshot(&world)?;
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let mut sequence = Sequence::default();
        sequence.assign(settings, &technique, &mut previous);
        let first = previous.scene.instances[0].id;
        let mut replacement = world.entities[&first].clone();
        replacement.local = Mat4::from_translation(Vec3::Y);
        world.entities.remove(&first);
        let new = world.spawn(replacement);
        let mut next = snapshot(&world)?;
        sequence.assign(settings, &technique, &mut next);
        let tables::ClusterHistory::Remapped(rows) = tables::ClusterHistory::for_view(&next)?
        else {
            anyhow::bail!("expected remapped history");
        };
        let mut shifted = false;
        let mut inserted = false;
        for (draw, &index) in next.scene.routes.groups.values().flatten().enumerate() {
            let id = next.scene.instances[index].id;
            let old = previous.scene.instances.binary_search_by_key(&id, |r| r.id);
            let row: [u32; 20] = bytemuck::pod_read_unaligned(rows.record(draw));
            if let Ok(old_index) = old {
                shifted |= old_index != index;
                assert_eq!(row[19], crate::render::motion::token(old_index)?);
                assert_eq!(
                    row[..16],
                    previous.scene.instances[old_index]
                        .model
                        .to_cols_array()
                        .map(f32::to_bits)
                );
            } else {
                assert_eq!(id, new);
                assert_eq!(row[19], 0);
                inserted = true;
            }
        }
        assert!(shifted && inserted);
        Ok(())
    }

    #[test]
    fn only_visibility_work_lists_request_retained_capacity() -> Result<()> {
        let mut world = World::demo();
        crate::render::clusters::prepare(&mut world)?;
        let s = Snapshot::new(&world, Camera::default(), [96, 96], Default::default())?;
        let mut frame = ClusterLod::default().build(&s)?;
        let other = Work::new(&mut frame, "other cluster work", 4, 1);
        assert!(!frame.retained_capacity.contains(&other.items));
        assert!(!frame.retained_capacity.contains(&other.args));
        let plan = frame.compile()?;
        let graph = plan.graph();
        let mut retained = Vec::new();
        for &resource in &graph.retained_capacity {
            assert!(graph.append_lists.contains(&resource));
            assert!(graph.local_buffers.contains(&resource));
            let (name, storage) = &graph.resources[resource.0];
            assert!(
                matches!(storage, Storage::Buffer { initial: Some(header), .. } if header.as_ref() == [0; 16])
            );
            retained.push(name.as_str());
        }
        retained.sort_unstable();
        assert_eq!(
            retained,
            [
                "Deferred clusters",
                "Global cluster candidates",
                "LOD selected clusters",
                "Main visible clusters",
                "Recovered clusters"
            ]
        );
        Ok(())
    }

    #[test]
    fn region_draws_obey_the_world_radius_for_each_camera() -> Result<()> {
        let mut world = World::demo();
        let temp = tempfile::tempdir()?;
        let mut index = WorldIndex::cook(temp.path(), vec![], [])?;
        index.visual_radius = 250.;
        index.prefetch_margin = 80.;
        world.regions = Some(Arc::new(index));
        let inst = world
            .entities
            .values()
            .find_map(|e| e.instance.as_ref())
            .unwrap();
        let mesh = inst.mesh;
        let material = inst.material.unwrap();
        let instance_ids: Vec<_> = world
            .entities
            .iter()
            .filter_map(|(&id, e)| e.instance.as_ref().map(|_| id))
            .collect();
        for id in instance_ids {
            world.entities.get_mut(&id).unwrap().instance = None;
        }
        set_region_bindings(&mut world, &[RegionClusterBinding::new(4, mesh, material)])?;
        let camera = Camera::default();
        let mut snap = Snapshot::new(&world, camera, [96, 96], Default::default())?;
        assert_eq!(snap.scene.instances.len(), 0);
        assert_eq!(
            snap.scene.routes.materials[snap.scene.routes.material_slots[&MaterialId(material)]],
            Some(MaterialId(material))
        );
        let proxy = |x| Proxy {
            interest_cell: None,
            id: 1,
            mesh: 4,
            model: Mat4::from_translation(camera.eye() + Vec3::X * x),
        };
        snap.region_proxies = Arc::new(vec![Arc::from([proxy(220.), proxy(290.)])]);
        let primary = collect_region_objects(&snap, &mut RegionTables::default());
        assert_eq!(primary[&MeshId(mesh)].len(), 1);
        assert_eq!(primary[&MeshId(mesh)][0].proxy.model, proxy(220.).model);
        let secondary = snap.for_camera(
            Camera {
                target: camera.target + Vec3::X * 50.,
                ..camera
            },
            snap.extent,
        );
        assert_eq!(
            collect_region_objects(&secondary, &mut RegionTables::default())[&MeshId(mesh)].len(),
            2
        );
        Ok(())
    }

    #[test]
    fn regional_rows_reuse_shared_placements_and_keep_old_frames_immutable() -> Result<()> {
        let mut tables = RegionTables::default();
        let first = tables.assign(&[1, 2, 3])?;
        let previous = RegionTables::update(&mut tables.rows, &first, &[10u32, 20, 30]);
        let next = tables.assign(&[3, 2, 4])?;
        assert_eq!([next[0], next[1]], [first[2], first[1]]);
        let current = RegionTables::update(&mut tables.rows, &next, &[30u32, 20, 40]);
        let mut bytes = vec![0; previous.bytes()];
        previous.upload(None, &mut bytes);
        assert_eq!(current.upload(Some(&previous), &mut bytes), 4);
        assert_eq!(previous.record(first[0] as usize), &10u32.to_ne_bytes());
        Ok(())
    }
}

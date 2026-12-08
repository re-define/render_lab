use super::paging::GroupWork;
use super::plant::{self, BrickRaster, FoliageMode, PLANT_SETTING, PlantSettings};
use super::*;
use crate::rdg::PassPhase;
use crate::render::{Atlas, DrawContext, Geometry, SurfaceInstance, build_frame_with_post};
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W, Mesh as M};
use anyhow::Context;
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::hash::Hasher;
mod bricks;
mod hiz;
mod mega;
pub(super) mod proxy;
mod regions;
mod skeleton;
mod tables;
use hiz::Pyramid;
pub(super) use regions::RegionTables;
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
    "Hi-Z rejected voxel clusters",
];
const WIND_LABELS: &[&str] = &["Wind-animated plant parts", "Active wind bones"];
const PLANT: u32 = 64;
const HAS_VOXEL: u32 = 256;
const GEOMETRY_VIEW: u32 = 512;
const WEIGHTED_VERTICES: u32 = 1 << 14;
const SKELETAL_POSE: u32 = 1 << 15;
const WIND_BANK_PHASES: u32 = 32;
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
    jitter: [f32; 4],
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
        bytemuck::cast_slice(&vec![[0u32, 1, 1, 0]; commands.max(1) as usize]).to_vec(),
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
    min_error_per_meter: f32,
    visualize_lod: bool,
    plants: Option<PlantSettings>,
    origin_wind_phase: f32,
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
    shadow_ranges: Vec<[[u32; 4]; 2]>,
    shadow_roots: mega::Roots,
    shadow_sources: Vec<Arc<[u8]>>,
    shadow_templates: mega::TemplateLayout,
    level_widths: Vec<u32>,
    palette: Option<Resource>,
    mesh_wind_bank: Resource,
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

impl ClusterScene {
    #[allow(clippy::too_many_arguments)]
    fn upload(
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        view: ClusterView,
        objects: &BTreeMap<MeshId, Vec<usize>>,
        region_objects: &mut BTreeMap<MeshId, regions::VisibleGroup>,
        history_layout: &tables::ClusterHistory,
        cache: &mut BTreeMap<MeshId, Arc<bvh::Packed>>,
        pager: &mut super::paging::ScenePagePool,
        regional: &RegionTables,
        wind_bank_state: &WindBankHistory,
        history_id: u64,
    ) -> Result<(Self, super::paging::FramePaging)> {
        let mut addresses = Vec::new();
        let mut level_widths = Vec::<u32>::new();
        let mut work = GroupWork::default();
        let mut hit_ranges = Vec::<[u32; 4]>::new();
        let mut hit_slots = 0u64;
        let mut raster_instance = 0u32;
        let mut shadow_capacity = 0u32;
        let mut shadow_ranges = Vec::new();
        let mut shadow_roots = mega::Roots::default();
        let mut shadow_sources = Vec::new();
        let mut shadow_templates = mega::TemplateLayout::default();
        let mut template_bases = BTreeMap::<MeshId, u32>::new();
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
                if e.plant.is_some() || !e.mesh.weights.is_empty() {
                    let base = shadow_templates.add(&cache[id])?;
                    template_bases.insert(*id, base);
                }
            }
        }
        let stage = FrameGraph::profile_start();
        let frame_paging = pager.begin_frame(g, s, &paged_assets)?;

        g.profile_end("cluster_page_bindings", stage);

        if !g.accel.request_ray_proxies && !view.mega {
            regions::cull_to_view(region_objects, cache, s);
        }

        // UE5-style Shared Species Cyclic Wind Pose Bank (compact 48 B/bone BonePose).
        // Deduplicates plant bone rigs across all prototypes so trunk & canopy assemblies
        // share 1 cyclic pose bank slice and memory scales O(species) instead of O(instances).
        struct WindSpeciesRig {
            bones: Resource,
            bank_base: u32,
            bone_count: u32,
        }
        let mut rig_by_bytes: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
        let mut species_rigs: Vec<WindSpeciesRig> = Vec::new();
        let mut asset_rig_map: BTreeMap<MeshId, (u32, u32)> = BTreeMap::new();
        let mut bank_bones = 0u32;
        let mut bank_hasher = std::hash::DefaultHasher::new();
        for id in &all_cluster_ids {
            let e = &s.scene.meshes[id];
            let Some(plant) = &e.plant else {
                continue;
            };
            let Some(bones_bytes) = &cache[id].bones else {
                continue;
            };
            let bone_count = u32::try_from(plant.bones.len())?;
            if bone_count == 0 {
                continue;
            }
            let rig_idx = if let Some(&existing) = rig_by_bytes.get(bones_bytes.as_ref()) {
                existing
            } else {
                let idx = species_rigs.len();
                let bank_base = bank_bones;
                let slice_bones = bone_count
                    .checked_mul(WIND_BANK_PHASES)
                    .context("wind pose bank capacity overflow")?;
                bank_bones = bank_bones
                    .checked_add(slice_bones)
                    .context("wind pose bank capacity overflow")?;
                let bones_res = g.resident_input("Plant rest skeleton", bones_bytes.clone());
                species_rigs.push(WindSpeciesRig {
                    bones: bones_res,
                    bank_base,
                    bone_count,
                });
                rig_by_bytes.insert(bones_bytes.to_vec(), idx);
                std::hash::Hash::hash(bones_bytes.as_ref(), &mut bank_hasher);
                idx
            };
            let rig = &species_rigs[rig_idx];
            asset_rig_map.insert(*id, (rig.bank_base, rig.bone_count));
        }

        let (palette, prev_palette) = if bank_bones != 0 {
            if settings.wind > 0. {
                let mut key_hasher = std::hash::DefaultHasher::new();
                std::hash::Hash::hash(
                    &(history_id, s.view_id, bank_hasher.finish(), bank_bones),
                    &mut key_hasher,
                );
                let bank_key = key_hasher.finish();
                let temporal = s.temporal.as_ref();
                let gen_key = temporal.map_or(0, |f| f.generation_key());
                let has_prior_scene = temporal.and_then(|f| f.previous_scene.as_ref()).is_some();
                let mut state_map = wind_bank_state.lock().unwrap();
                let prev_entry = state_map.get(&s.view_id).copied();
                let (curr_parity, prev_valid) = if has_prior_scene
                    && let Some((last_key, last_gen, last_parity)) = prev_entry
                    && last_key == bank_key
                    && last_gen == gen_key
                {
                    (last_parity ^ 1, true)
                } else {
                    (0u8, false)
                };
                state_map.insert(s.view_id, (bank_key, gen_key, curr_parity));
                drop(state_map);

                let bank_bytes = bank_bones as usize * 48;
                let slot_key = |slot: u8| {
                    let mut h = std::hash::DefaultHasher::new();
                    std::hash::Hash::hash(&(bank_key, slot), &mut h);
                    h.finish()
                };
                let curr_bank = g.history_buffer(
                    if curr_parity == 0 {
                        "Wind pose bank A"
                    } else {
                        "Wind pose bank B"
                    },
                    slot_key(curr_parity),
                    bank_bytes,
                );
                let prev_bank = prev_valid.then(|| {
                    g.history_buffer(
                        if curr_parity == 0 {
                            "Wind pose bank B"
                        } else {
                            "Wind pose bank A"
                        },
                        slot_key(curr_parity ^ 1),
                        bank_bytes,
                    )
                });
                (Some(curr_bank), prev_bank)
            } else {
                wind_bank_state.lock().unwrap().remove(&s.view_id);
                (
                    Some(g.input(
                        "Rest-pose identity",
                        bytemuck::bytes_of(&skeleton::IDENTITY_BONE_POSE).to_vec(),
                    )),
                    None,
                )
            }
        } else {
            wind_bank_state.lock().unwrap().remove(&s.view_id);
            (None, None)
        };
        let mesh_wind_bank = palette.unwrap_or_else(|| {
            g.input(
                "Empty wind pose bank",
                bytemuck::bytes_of(&skeleton::IDENTITY_BONE_POSE).to_vec(),
            )
        });
        let palette_address = palette.map(|r| t.records.address(r)).transpose()?;
        let prev_palette_address = prev_palette
            .map(|r| t.records.motion_address(r))
            .transpose()?;
        let mut resolve_assets = Vec::new();
        let mut proxies = Vec::new();
        let persistent_count: u32 = objects.values().map(Vec::len).sum::<usize>().try_into()?;
        let region_count: u32 = region_objects
            .values()
            .map(|group| group.count)
            .sum::<usize>()
            .try_into()?;
        let instance_count = persistent_count
            .checked_add(region_count)
            .context("cluster instance count overflow")?;

        let mut first_instance = 0u32;
        enum Placements<'a> {
            Scene(&'a [usize]),
            Regional(&'a regions::VisibleGroup<'a>),
        }
        let groups = objects
            .iter()
            .map(|(id, rows)| (id, Placements::Scene(rows)))
            .chain(
                region_objects
                    .iter()
                    .map(|(id, rows)| (id, Placements::Regional(rows))),
            );
        let stage = FrameGraph::profile_start();
        let mut draws = regions::Draws::new(persistent_count, 0);
        for (id, group) in groups {
            let e = &s.scene.meshes[id];
            let packed = &cache[id];
            let streams = if view.mega {
                shadow_roots.add(packed)?
            } else {
                &packed.streams
            };
            let bones = packed
                .bones
                .as_ref()
                .map(|data| g.resident_input("Plant rest skeleton", data.clone()));
            let paged = packed
                .paging
                .as_deref()
                .and_then(|vp| frame_paging.asset_binding(vp));
            let (page_table, groups_override) = paged.map_or((None, None), |(pt, groups)| {
                (Some(*pt), Some(groups.bytes.clone()))
            });
            let skeleton = if e.plant.is_none()
                && !e.mesh.weights.is_empty()
                && let Placements::Scene(slots) = &group
                && slots
                    .iter()
                    .any(|&i| s.scene.instances[i].palette.is_some())
            {
                Some(skeleton::upload(g, s, e, slots)?)
            } else {
                None
            };
            let geometry = upload_streams(
                g,
                streams,
                groups_override,
                page_table,
                frame_paging.placeholder,
                skeleton.as_ref().map(|p| p.current).or(bones),
                &mut addresses,
            );
            let n: u32 = match group {
                Placements::Scene(slots) => slots.len(),
                Placements::Regional(g) => g.count,
            }
            .try_into()?;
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
            for (total, per) in shadow_elements.iter_mut().zip(streams.shadow_elements) {
                *total = total.saturating_add(per.saturating_mul(u64::from(n)));
            }
            if view.mega {
                let tpl_base = template_bases.get(id).copied().unwrap_or(u32::MAX);
                shadow_ranges.push([
                    [
                        shadow_first,
                        shadow_capacity,
                        streams.shadow_count,
                        (id.0 as u32).wrapping_mul(0x9e37_79b9) | 1,
                    ],
                    [tpl_base, 0, 0, 0],
                ]);
                shadow_capacity =
                    shadow_capacity.saturating_add(streams.shadow_count.saturating_mul(n));
                shadow_first = shadow_first
                    .checked_add(n)
                    .context("shadow instance overflow")?;
            }
            if let (Some((_, resident)), Placements::Regional(placements)) = (paged, &group) {
                placements.add_work(
                    &mut work,
                    resident,
                    s.camera.eye(),
                    view.min_error_per_meter,
                )?;
            } else {
                let per_instance = paged.map_or(
                    GroupWork {
                        clusters: packed.streams.count,
                        voxels: packed.streams.voxel_count,
                        brick_jobs: packed.streams.brick_draws,
                    },
                    |(_, resident)| resident.work,
                );
                work.add_instances(per_instance, n)?;
            }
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
            let asset_index = u32::try_from(resolve_assets.len())?;
            let mut binding = view.asset(
                t,
                s,
                e,
                geometry,
                palette_address,
                prev_palette_address,
                asset_rig_map.get(id).copied(),
            )?;
            if e.plant.is_none() && !e.mesh.weights.is_empty() {
                binding[4] |= WEIGHTED_VERTICES;
                if let Some(pose) = &skeleton {
                    binding[4] |= SKELETAL_POSE;
                    binding[5] = t.records.address(pose.current)?;
                    binding[6] = pose
                        .previous
                        .map(|p| t.records.motion_address(p))
                        .transpose()?
                        .unwrap_or(u32::MAX);
                    binding[8] = pose.stride;
                }
            }
            resolve_assets.push(binding);
            match group {
                Placements::Scene(objects) => {
                    voxel_replacements = voxel_replacements
                        .checked_add(packed.voxel_replacements)
                        .context("DAG replacement counter overflow")?;
                    if g.accel.request_ray_proxies && !view.skip_proxies {
                        let data = packed.proxy.get_or_init(|| proxy::prototype(e)).clone();
                        if e.plant.is_some() && !settings.coarse_shadows {
                            let detail = packed
                                .shadow_detail
                                .get_or_init(|| proxy::Detail::new(e, packed.paging.is_some()));
                            let verts_res = detail.vertices_resource(g, geometry.vertices.resource);
                            let batches =
                                detail.batches(g, s, objects, first_instance, verts_res, data);
                            proxies.extend(batches.into_iter().map(|batch| (*id, batch)));
                        } else {
                            let mut batch = proxy::Batch::coarse(data, first_instance, n);
                            if e.plant.is_none() && !e.mesh.weights.is_empty() {
                                batch = batch.with_skin(skeleton.as_ref().map(|p| p.current));
                            }
                            proxies.push((*id, batch));
                        }
                        first_instance = first_instance
                            .checked_add(n)
                            .context("ray instance overflow")?;
                    }
                }
                Placements::Regional(placements) => {
                    let bones = e.plant.as_ref().map_or(0, |p| p.bones.len()) as u32;
                    g.geometry.instance_visits += draws.append(
                        s,
                        placements,
                        asset_index,
                        bones,
                        &mut g.geometry.counted_region_surfaces,
                    )?;
                }
            }
        }
        let GroupWork {
            clusters: capacity,
            voxels: voxel_capacity,
            brick_jobs: brick_draw_capacity,
        } = work;
        g.profile_end("cluster_draw_bindings", stage);
        let instances = tables::prepare(
            g,
            t,
            s,
            &resolve_assets,
            persistent_count,
            region_count,
            prev_palette.is_some(),
            view.origin_wind_phase,
            history_layout,
            &draws,
            regional,
        )?;

        let mut counts = [0u32; LABELS.len() + PLANT_LABELS.len()];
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
        if let Some(palette) = palette {
            let wind_stats = g.input("Vegetation wind counters", vec![0; 8]);
            g.prefer_local_buffer(wind_stats);
            if settings.wind > 0. && !species_rigs.is_empty() {
                let rig_addrs = g.address_table(species_rigs.iter().map(|r| r.bones).collect());
                let rig_desc_rows: Vec<[u32; 4]> = species_rigs
                    .iter()
                    .map(|r| [r.bank_base, r.bone_count, 0, 0])
                    .collect();
                let rig_descs = g.input(
                    "Wind species rig descriptors",
                    bytemuck::cast_slice(&rig_desc_rows).to_vec(),
                );
                let rig_count = u32::try_from(species_rigs.len())?;
                let total_slices = rig_count
                    .checked_mul(WIND_BANK_PHASES)
                    .context("wind pose bank dispatch overflow")?;
                let groups = total_slices.div_ceil(64);
                g.pass_in(
                    PassPhase::Animation,
                    "Vegetation wind palettes",
                    Op::Compute {
                        program: compute(
                            spirv!("plants.comp"),
                            &[
                                (rig_addrs, R),
                                (rig_descs, R),
                                (view.uniform, R),
                                (palette, Access::ComputeWriteThenRead),
                                (wind_stats, RW),
                            ],
                            rig_count.to_ne_bytes().to_vec(),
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
                voxel_hit_ranges.is_some() || brick_draw_capacity <= u32::MAX / 8,
                "visible brick job capacity exceeds the 32-bit voxel hit ID range"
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
                shadow_templates,
                level_widths,
                view: view.uniform,
                palette,
                mesh_wind_bank,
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
        let clusters = Work::new(g, "Global cluster candidates", self.capacity, 1);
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
        let selected = Work::new(g, "LOD selected clusters", self.capacity, 1);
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

    fn draw(
        &self,
        g: &mut FrameGraph,
        t: &mut crate::render::visibility::VisibilityTargets,
        out: Work,
        name: &str,
    ) {
        for page in 0..(self.capacity - self.voxel_capacity).div_ceil(DRAW_PAGE_SIZE) {
            let bindings = vec![
                (self.assets, M),
                (self.instances, M),
                (self.view, M),
                (out.items, M),
                (self.mesh_wind_bank, M),
            ];
            let program = Dispatch {
                shader: Shader::Mesh(spirv!("cluster.mesh"), spirv!("visibility_plant.frag")),
                bindings,
                push: (page * DRAW_PAGE_SIZE).to_ne_bytes().to_vec(),
            };
            g.pass(
                name,
                Op::Draw {
                    program,
                    color: t.ids,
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
impl ClusterView {
    #[allow(clippy::too_many_arguments)]
    fn asset(
        &self,
        t: &mut DrawContext,
        s: &Snapshot,
        e: &MeshAsset,
        geometry: Geometry,
        palette: Option<u32>,
        prev_palette: Option<u32>,
        rig: Option<(u32, u32)>,
    ) -> Result<[u32; 12]> {
        let mut flags = u32::from(self.visualize_lod) << 5;
        let mut curr_addr = 0u32;
        let mut prev_addr = u32::MAX;
        let mut bone_count = 0u32;
        let mut bank_base = 0u32;
        if let Some(plant) = &e.plant {
            flags |= PLANT | WEIGHTED_VERTICES;
            let wind = self.plants.unwrap_or_default().wind;
            if wind > 0.
                && let Some((base, count)) = rig
            {
                flags |= SKELETAL_POSE;
                curr_addr = palette.unwrap_or(0);
                prev_addr = prev_palette.unwrap_or(u32::MAX);
                bone_count = count;
                bank_base = base;
            }
            if self.plants.is_some_and(|p| p.visualize) {
                flags |= GEOMETRY_VIEW;
            }
            if plant.voxel_cell_size.is_some() {
                flags |= HAS_VOXEL;
            }
            if s.temporal.is_some() && wind > 0. && plant.displacement_bound > 0. {
                flags |= SurfaceInstance::TEMPORAL_REACTIVE;
            }
        }

        let [v, i, c, p] = t.records.geometry_addresses(geometry)?;
        Ok([
            v, i, c, p, flags, curr_addr, prev_addr, 0, bone_count, bank_base, 0, 0,
        ])
    }
}
impl ClusterLod {
    pub(crate) fn draw_with(
        &self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        ordinary: impl FnOnce(&mut FrameGraph, &mut DrawContext) -> Result<()>,
    ) -> Result<()> {
        g.geometry.counted_region_surfaces = s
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
        let groups = s.scene.routes.groups.as_ref();
        let region_stage = FrameGraph::profile_start();
        let mut region_tables = self.region_tables.lock().unwrap();
        let regional = region_tables.entry(s.view_id).or_default();
        g.geometry.region_model_rows = regional.sync(&s.region_proxies)?;
        g.geometry.instance_visits += g.geometry.region_model_rows;
        let mut region_objects = regional.visible(s, &mut g.geometry.instance_visits);
        g.profile_end("region_draw_selection", region_stage);
        if groups.is_empty() && region_objects.is_empty() {
            self.pager.lock().unwrap().idle(s.view_id);
            return ordinary(g, t);
        }
        let pyramid = Pyramid::new(s.extent)?;
        let history = g.history_buffer(
            "Temporal Hi-Z and camera",
            self.history,
            (pyramid.header as usize + 17) * 4,
        );
        let hints = g.accel.ray_shadow_hints;
        let want_mega =
            plants.is_none_or(|v| v.mega_shadows || (v.prefer_mega_shadows && !v.coarse_shadows));
        let mega = want_mega
            && s.ray_caps.clusters
            && s.ray_caps.pipeline
            && g.accel.request_ray_proxies
            && crate::render::accel::view(s).is_none()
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
            let mut origins = self.hiz_origin.lock().unwrap();
            origins
                .insert(s.view_id, s.region_origin)
                .map_or(Vec3::ZERO, |old| {
                    crate::scene::regions::cell_offset(s.region_origin, old)
                })
        };
        let jitter = s.temporal.as_ref().map_or([0.; 2], |f| f.jitter);
        let camera = View {
            caster_rays,
            vp: s.view_projection().to_cols_array(),
            inverse_vp: s.view_projection().inverse().to_cols_array(),
            jitter: [jitter[0], jitter[1], 0., 0.],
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
        let proxy_start = g.ray_surfaces().len();
        let mut pager = self.pager.lock().unwrap();
        let (scene, frame_paging) = ClusterScene::upload(
            g,
            t,
            s,
            ClusterView {
                uniform: view,
                // The smaller of the ordinary and foliage shader thresholds also
                // covers batches whose material enables foliage refinement.
                min_error_per_meter: camera.settings[0].min(0.82 * camera.foliage[0])
                    / camera.eye[3],
                visualize_lod: debug,
                plants,
                origin_wind_phase,
                skip_proxies: mega,
                mega,
            },
            groups,
            &mut region_objects,
            &history_layout,
            &mut self.cache.lock().unwrap(),
            &mut pager,
            regional,
            &self.wind_bank_state,
            self.history,
        )?;
        let selected = scene.cull(g, frame_paging.feedback)?;
        frame_paging.finish(&mut pager, g, s.view_id);
        drop(pager);
        if mega {
            let (models, _) = t.materials.scene_tables(g, s)?;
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
        let main = Work::new(g, "Main visible clusters", triangle_capacity, pages);
        let deferred = Work::new(g, "Deferred clusters", scene.capacity, 1);
        let post = Work::new(g, "Recovered clusters", triangle_capacity, pages);
        let compare = plants.is_some_and(|p| p.raster == BrickRaster::Compare);
        let bricks = bricks::BrickJobs::new(g, scene.brick_draw_capacity);
        scene.visibility(
            g,
            history,
            selected,
            main,
            Some(deferred),
            bricks.as_ref().map(|pair| &pair[0]),
            hiz_shift,
        );
        scene.draw(g, &mut t.targets, main, "Main mesh visibility");
        ordinary(g, t)?;

        let compute_hits = s.buffer_atomic64
            && plants.unwrap_or_default().raster != BrickRaster::Mesh
            && (scene.voxel_hit_ranges.is_some() || scene.brick_draw_capacity <= u32::MAX / 8);
        let software = bricks
            .as_ref()
            .filter(|_| compute_hits)
            .map(|_| bricks::SoftwareRaster::new(g, &t.targets, scene.voxel_hit_ranges, compare));
        if let Some([main, _]) = &bricks {
            main.order(g);
            if let Some(raster) = &software {
                raster.trace(g, &scene, main);
            } else {
                main.draw_mesh(g, &t.targets, &scene);
            }
        }
        pyramid.build(
            g,
            t.targets.depth,
            software.as_ref().map(|r| r.winners),
            history,
            view,
            "Current Hi-Z",
        )?;
        scene.visibility(
            g,
            history,
            deferred,
            post,
            None,
            bricks.as_ref().map(|pair| &pair[1]),
            Vec3::ZERO,
        );
        scene.draw(g, &mut t.targets, post, "Post mesh visibility");
        if let Some(pair) = &bricks {
            let post = &pair[1];
            post.order(g);
            if let Some(raster) = software {
                raster.merge_post_depth(g, &t.targets);
                raster.trace(g, &scene, post);
                raster.finish(g, &t.targets, &scene, pair);
            } else {
                post.draw_mesh(g, &t.targets, &scene);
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
        pyramid.build(g, t.targets.depth, None, history, view, "History Hi-Z")?;
        Ok(())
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
    fn convergence_counters(&self) -> &'static [&'static str] {
        &[
            "Virtual cluster deferred units",
            "Virtual cluster page uploads",
        ]
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Forward::prewarm_visibility_shaders(shaders);
        shaders.extend([
            Shader::Compute(spirv!("bvh.comp")),
            Shader::Compute(spirv!("bvh_last.comp")),
            Shader::Compute(spirv!("cluster_cull.comp")),
            Shader::Compute(spirv!("cluster_tables.comp")),
            Shader::Compute(spirv!("regional_cluster_tables.comp")),
            Shader::Compute(spirv!("instances.comp")),
            Shader::Compute(spirv!("occlusion.comp")),
            Shader::Compute(spirv!("occlusion_post.comp")),
            Shader::Compute(spirv!("occlusion_bricks.comp")),
            Shader::Compute(spirv!("occlusion_bricks_post.comp")),
            Shader::Compute(spirv!("hiz_depth.comp")),
            Shader::Compute(spirv!("hiz_winners.comp")),
            Shader::Compute(spirv!("brick_bin_prefix.comp")),
            Shader::Compute(spirv!("brick_bin_scatter.comp")),
            Shader::Compute(spirv!("hiz.comp")),
            Shader::Mesh(spirv!("cluster.mesh"), spirv!("visibility_plant.frag")),
            Shader::Mesh(spirv!("brick.mesh"), spirv!("brick.frag")),
            Shader::Compute(spirv!("brick_seed.comp")),
            Shader::Compute(spirv!("brick_seed_merge.comp")),
            Shader::Compute(spirv!("brick_raster.comp")),
            Shader::Compute(spirv!("brick_raster_measure.comp")),
            Shader::Compute(spirv!("brick_resolve.comp")),
            Shader::Compute(spirv!("brick_resolve_direct.comp")),
            Shader::Compute(spirv!("brick_resolve_job.comp")),
            Shader::Compute(spirv!("brick_resolve_job_direct.comp")),
            Shader::Compute(spirv!("brick_compare.comp")),
            Shader::Compute(spirv!("plants.comp")),
            Shader::Compute(spirv!("vegetation_sky.comp")),
            Shader::Compute(spirv!("shadow_cut_cost.comp")),
            Shader::Compute(spirv!("shadow_cut_priority.comp")),
            Shader::Compute(spirv!("shadow_cut_admit.comp")),
            Shader::Compute(spirv!("shadow_cut_roots.comp")),
            Shader::Compute(spirv!("brick_clas.comp")),
            Shader::Compute(spirv!("mega_clusters.comp")),
            Shader::Compute(spirv!("mega_clusters_tpl.comp")),
            Shader::Compute(spirv!("mega_finalize.comp")),
            Shader::Compute(spirv!("mega_finalize_tpl.comp")),
            Shader::Compute(spirv!("mega_scatter.comp")),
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
                    g.geometry.instance_visits += slots.len();
                    let mut prepared = front.prepare_surfaces(
                        s,
                        slots.iter().map(|&i| &s.scene.instances[i]).collect(),
                    )?;
                    crate::render::geometry::reserve_skinned_batches(g, s, &mut prepared)?;
                    let mut draws = crate::render::OrdinaryDrawList::default();
                    for surface in prepared {
                        let material = t.materials.material(s, surface.instance, Mat4::IDENTITY)?;
                        surface.draw(g, t, s, material, &mut draws)?;
                    }
                    draws.emit(g, &mut t.targets, s)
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
            let row: [u32; 24] = bytemuck::pod_read_unaligned(rows.record(draw));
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
            appearance: Default::default(),
            interest_cell: None,
            id: 1,
            mesh: 4,
            model: Mat4::from_translation(camera.eye() + Vec3::X * x),
        };
        snap.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
            [0; 2],
            [proxy(220.), proxy(290.)],
        )]);
        let mut tables = RegionTables::default();
        assert_eq!(tables.sync(&snap.region_proxies)?, 2);
        let mut visited = 0;
        let primary = tables.visible(&snap, &mut visited);
        assert_eq!(visited, 2);
        assert_eq!(primary[&MeshId(mesh)].count, 1);
        assert_eq!(tables.sync(&snap.region_proxies)?, 0);
        let secondary = snap.for_camera(
            Camera {
                target: camera.target + Vec3::X * 50.,
                ..camera
            },
            snap.extent,
        );
        assert_eq!(
            tables.visible(&secondary, &mut visited)[&MeshId(mesh)].count,
            2
        );
        Ok(())
    }
}

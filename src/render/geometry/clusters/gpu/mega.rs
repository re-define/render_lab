use super::*;
use crate::{
    rdg::AccelerationShape,
    render::accel::{self, ClusterShadow},
    scene::LightKind,
};

pub(super) const CACHE_WAYS_SLOTS: u32 = 131_072;
const OVERFLOW_SLOTS: u32 = 32_768;
const POOLED_TOTAL_SLOTS: u32 = 1 + CACHE_WAYS_SLOTS + OVERFLOW_SLOTS;
const MAX_BUILD_ELEMENTS: u64 = 5_242_880;

#[derive(Default)]
pub(super) struct Roots {
    ranges: Vec<[[u32; 4]; 4]>,
    ids: Vec<u32>,
}
impl Roots {
    fn append(&mut self, roots: &bvh::ShadowRoots) -> Result<[[u32; 4]; 2]> {
        let [pages, vertices, triangles] = roots.cost;
        let entry = [
            [
                self.ids.len().try_into()?,
                roots.ids.len().try_into()?,
                0,
                0,
            ],
            [pages, vertices, triangles, 0],
        ];
        self.ids.extend_from_slice(&roots.ids);
        Ok(entry)
    }

    pub(super) fn add<'a>(&mut self, asset: &'a bvh::Packed) -> Result<&'a bvh::Streams> {
        let native = asset.native_shadow_roots()?;
        let (streams, source) = asset.mega_geometry()?;
        let n = self.append(native)?;
        let s = if source.ids == native.ids {
            n
        } else {
            self.append(source)?
        };
        self.ranges.push([n[0], n[1], s[0], s[1]]);
        Ok(streams)
    }
}

#[derive(Default)]
pub(super) struct TemplateLayout {
    pub slots: u32,
    pub elements: [u64; 2],
    pub sources: Vec<Arc<[u8]>>,
}

impl TemplateLayout {
    pub(super) fn add(&mut self, asset: &bvh::Packed) -> Result<u32> {
        let (streams, _) = asset.mega_geometry()?;
        let base = self.slots;
        self.slots = self
            .slots
            .checked_add(streams.shadow_count)
            .context("shadow cluster template table exceeds 32 bits")?;
        for (total, per) in self.elements.iter_mut().zip(streams.shadow_elements) {
            *total = total.saturating_add(per);
        }
        append_sources(asset, &mut self.sources)?;
        Ok(base)
    }
}

pub(super) fn append_sources(asset: &bvh::Packed, sources: &mut Vec<Arc<[u8]>>) -> Result<()> {
    let (streams, _) = asset.mega_geometry()?;
    sources.extend([
        streams.tree.clone(),
        streams.clusters.clone(),
        streams.vertices.clone(),
        streams.indices.clone(),
    ]);
    sources.extend(asset.bones.iter().cloned());
    Ok(())
}

fn budget_cut(
    g: &mut FrameGraph,
    s: &ClusterScene,
    desired: Work,
    counters: Resource,
    budget: [u32; 3],
) -> Result<Work> {
    let n = s.instance_count;
    let tiles = n.div_ceil(64);
    let instance_groups = [tiles.min(32768), tiles.div_ceil(32768), 1];
    let roots = g.input(
        "Shadow root cut ranges",
        bytemuck::cast_slice(&s.shadow_roots.ranges).to_vec(),
    );
    g.prefer_local_buffer(roots);
    let root_ids = g.input(
        "Shadow root cut clusters",
        bytemuck::cast_slice(&s.shadow_roots.ids).to_vec(),
    );
    g.prefer_local_buffer(root_ids);
    let costs = g.input("Shadow target cut costs", vec![0; (n as usize + 2) * 16]);
    g.prefer_local_buffer(costs);
    let masks = g.local_buffer("Shadow instance priority masks", tiles as usize * 64 * 8);
    let modes = g.local_buffer("Shadow instance cut choices", n as usize * 4);
    let pages = Work::new(g, "Selected triangle CLAS pages", budget[0].max(1), 1);
    g.pass_in(
        PassPhase::Culling,
        "Measure complete shadow cuts",
        Op::ComputeIndirect {
            program: compute(
                spirv!("shadow_cut_cost.comp"),
                &[
                    (s.assets, R),
                    (s.instances, R),
                    (desired.items, R),
                    (costs, RW),
                    (counters, RW),
                ],
                vec![],
            ),
            args: desired.args,
            offset: 0,
        },
    );
    g.pass_in(
        PassPhase::Culling,
        "Prioritize shadow casters",
        Op::Compute {
            program: compute(
                spirv!("shadow_cut_priority.comp"),
                &[
                    (s.assets, R),
                    (s.instances, R),
                    (s.view, R),
                    (costs, RW),
                    (masks, W),
                    (modes, W),
                    (roots, R),
                ],
                n.to_ne_bytes().to_vec(),
            ),
            groups: instance_groups,
        },
    );
    g.pass_in(
        PassPhase::Culling,
        "Admit complete shadow cuts",
        Op::Compute {
            program: compute(
                spirv!("shadow_cut_admit.comp"),
                &[
                    (s.assets, R),
                    (s.instances, R),
                    (roots, R),
                    (costs, R),
                    (masks, R),
                    (modes, RW),
                    (counters, RW),
                ],
                bytemuck::bytes_of(&[budget[0], budget[1], budget[2], tiles]).to_vec(),
            ),
            groups: [1, 1, 1],
        },
    );
    for (is_root, label) in [
        (false, "Expand selected voxel clusters into CLAS pages"),
        (true, "Emit complete shadow root cuts"),
    ] {
        let shader: &'static [u8] = if is_root {
            spirv!("shadow_cut_roots.comp")
        } else {
            spirv!("brick_clas.comp")
        };
        let program = compute(
            shader,
            &[
                (s.assets, R),
                (s.instances, R),
                (desired.items, R),
                (pages.items, RW),
                (pages.args, RW),
                (modes, R),
                (roots, R),
                (root_ids, R),
            ],
            n.to_ne_bytes().to_vec(),
        );
        let op = if is_root {
            Op::Compute {
                program,
                groups: instance_groups,
            }
        } else {
            Op::ComputeIndirect {
                program,
                args: desired.args,
                offset: 0,
            }
        };
        g.pass_in(PassPhase::Culling, label, op);
    }
    Ok(pages)
}

pub(super) fn caster_directions(s: &Snapshot) -> ([[f32; 4]; 2], f32) {
    let mut rays = [[0.; 4]; 2];
    let lights = s.scene.lights();
    if lights.len() > 2 || lights.iter().any(|l| l.kind != LightKind::Directional) {
        return (rays, -1.);
    }
    for (dst, light) in rays.iter_mut().zip(lights) {
        *dst = light
            .direction
            .extend(light.angular_radius_degrees.to_radians().sin())
            .to_array();
    }
    (rays, lights.len() as f32)
}
pub(super) fn publish(
    g: &mut FrameGraph,
    s: &ClusterScene,
    cut: Work,
    proxy_start: usize,
    [layout, models]: [Resource; 2],
    force_rebuild: bool,
    page_budget: u32,
) -> Result<()> {
    let pooled = s.shadow_capacity >= CACHE_WAYS_SLOTS || s.instance_count > s.persistent_count;
    let max_clusters = if pooled {
        POOLED_TOTAL_SLOTS - 1
    } else {
        s.shadow_capacity
    };
    let count = max_clusters
        .checked_add(1)
        .context("shadow list exceeds 32 bits")?;
    // The cache retains stable destination addresses. The per-frame build streams
    // only need the sentinel and 64 vertices/triangles per admitted physical CLAS page.
    let page_limit = page_budget.min(max_clusters);
    let build_limit = MAX_BUILD_ELEMENTS.min(1 + 64 * u64::from(page_limit));
    let [vertices, triangles] = s
        .shadow_elements
        .map(|n| u32::try_from(n.clamp(1, build_limit)));
    let (vertices, triangles) = (vertices?, triangles?);
    ensure!(
        u64::from(vertices) * 12 <= u64::from(u32::MAX)
            && u64::from(triangles) * 4 <= u64::from(u32::MAX),
        "cluster vertex or index stream exceeds shader address-offset range"
    );
    let use_templates =
        s.shadow_templates.slots > 0 && s.shadow_templates.elements[1] <= MAX_BUILD_ELEMENTS;
    let inst_cap = page_limit.max(1);
    let meta_count = if use_templates {
        count
            .checked_add(inst_cap)
            .context("shadow metadata table exceeds 32 bits")?
    } else {
        count
    };
    let tpl_slots = s.shadow_templates.slots;
    let tpl_verts = s.shadow_templates.elements[0].clamp(1, MAX_BUILD_ELEMENTS) as u32;
    let tpl_tris = s.shadow_templates.elements[1].clamp(1, MAX_BUILD_ELEMENTS) as u32;

    let clusters = g.resource(
        "Triangle CLAS",
        Storage::Acceleration(AccelerationShape::TriangleClusters {
            count,
            vertices,
            triangles,
            options: crate::rdg::ClusterBuildOptions {
                position_truncate_bits: 0,
                implicit: false,
                fast_build: false,
            },
        }),
    );
    let versions = accel::buffer(g, "CLAS cache versions", count as usize * 32);
    let parameters = g.input("CLAS cache parameters", vec![0; 32]);
    g.prefer_local_buffer(parameters);
    g.set_cluster_cache(
        versions,
        crate::rdg::ClusterCache {
            output: clusters,
            parameters,
            sources: s.shadow_sources.clone(),
            force_rebuild,
        },
    );
    let ranges = g.input(
        "CLAS per-prototype ranges",
        bytemuck::cast_slice(&s.shadow_ranges).to_vec(),
    );
    g.prefer_local_buffer(ranges);
    let points = accel::buffer(g, "Posed CLAS vertices", vertices as usize * 12);
    let faces = accel::buffer(g, "Selected cluster faces", triangles as usize * 4);
    let records = accel::buffer(g, "Triangle cluster build records", count as usize * 64);
    let coverage = accel::buffer(g, "Cluster transition intervals", meta_count as usize * 16);
    let addresses = accel::buffer(g, "Built CLAS addresses", count as usize * 8);
    let destinations = accel::buffer(g, "Changed CLAS destinations", count as usize * 8);
    let changes = g.input(
        "Changed CLAS count and geometry offsets",
        bytemuck::cast_slice(&[1u32, 1, 1, 0, 0, 0, 0, tpl_tris, inst_cap, tpl_slots]).to_vec(),
    );
    g.prefer_local_buffer(changes);
    let bottom_record = accel::buffer(g, "Cluster BLAS build record", 16);
    let mut initial_counts = [0u32; 26];
    initial_counts[1..=2].fill(1); // The empty sentinel uses one vertex and one triangle.
    let counters = g.input(
        "Mega Geometry counters",
        bytemuck::cast_slice(&initial_counts).to_vec(),
    );
    g.prefer_local_buffer(counters);
    let cut = budget_cut(
        g,
        s,
        cut,
        counters,
        [max_clusters.min(page_budget), vertices - 1, triangles - 1],
    )?;
    let palette = s.palette.unwrap_or_else(|| {
        g.input(
            "Static CLAS identity palette",
            bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()).to_vec(),
        )
    });
    let pose_push = [
        s.persistent_count,
        u32::from(pooled),
        max_clusters,
        vertices,
        triangles,
    ];

    let extra_clusters = if use_templates {
        let tpl_pool = g.resource(
            "Shadow cluster templates",
            Storage::Acceleration(AccelerationShape::TriangleClusterTemplates {
                count: tpl_slots,
                vertices: tpl_verts,
                triangles: tpl_tris,
                position_truncate_bits: 0,
                implicit: false,
            }),
        );
        let tpl_versions =
            accel::buffer(g, "Shadow template cache versions", tpl_slots as usize * 4);
        let tpl_parameters = g.input("Shadow template cache parameters", vec![0; 32]);
        g.prefer_local_buffer(tpl_parameters);
        g.set_cluster_cache(
            tpl_versions,
            crate::rdg::ClusterCache {
                output: tpl_pool,
                parameters: tpl_parameters,
                sources: s.shadow_templates.sources.clone(),
                force_rebuild,
            },
        );
        let tpl_faces = accel::buffer(g, "Shadow template faces", tpl_tris as usize * 4);
        let tpl_records =
            accel::buffer(g, "Shadow template build records", tpl_slots as usize * 72);
        let tpl_destinations =
            accel::buffer(g, "Shadow template destinations", tpl_slots as usize * 8);
        let tpl_count = accel::buffer(g, "Shadow template build count", 16);
        let inst_records = accel::buffer(
            g,
            "Shadow cluster instantiate records",
            inst_cap as usize * 32,
        );
        let inst_addresses = accel::buffer(
            g,
            "Instantiated shadow CLAS addresses",
            inst_cap as usize * 8,
        );
        let inst_targets =
            accel::buffer(g, "Instantiated shadow CLAS targets", inst_cap as usize * 4);
        let inst_count = accel::buffer(g, "Shadow cluster instantiate count", 16);
        let inst_scatter_args = arguments(g, "Shadow CLAS scatter arguments", 1);
        let pointers = g.build_addresses(vec![points, faces, addresses, tpl_faces]);

        let pose_bindings = vec![
            (s.assets, R),
            (s.instances, R),
            (s.view, R),
            (cut.items, R),
            (palette, R),
            (points, W),
            (faces, W),
            (records, W),
            (coverage, W),
            (counters, RW),
            (pointers, R),
            (ranges, R),
            (layout, R),
            (models, R),
            (versions, RW),
            (parameters, R),
            (destinations, W),
            (addresses, W),
            (changes, RW),
            (tpl_versions, RW),
            (tpl_parameters, R),
            (tpl_faces, W),
            (tpl_records, W),
            (tpl_destinations, W),
            (inst_records, W),
            (inst_targets, W),
        ];
        g.pass_in(
            PassPhase::Lighting,
            "Pose selected shadow clusters",
            Op::ComputeIndirect {
                program: compute(
                    spirv!("mega_clusters_tpl.comp"),
                    &pose_bindings,
                    bytemuck::bytes_of(&pose_push).to_vec(),
                ),
                args: cut.args,
                offset: 0,
            },
        );
        let finalize_bindings = vec![
            (cut.items, R),
            (points, RW),
            (faces, RW),
            (records, RW),
            (coverage, RW),
            (counters, RW),
            (pointers, R),
            (parameters, R),
            (destinations, RW),
            (addresses, RW),
            (changes, R),
            (bottom_record, W),
            (tpl_count, W),
            (inst_count, W),
            (inst_scatter_args, W),
        ];
        g.pass_in(
            PassPhase::Lighting,
            "Finalize cluster build records",
            Op::Compute {
                program: compute(
                    spirv!("mega_finalize_tpl.comp"),
                    &finalize_bindings,
                    max_clusters.to_ne_bytes().to_vec(),
                ),
                groups: [1, 1, 1],
            },
        );
        g.pass(
            "Build shadow cluster templates",
            Op::BuildClusters {
                records: tpl_records,
                count: tpl_count,
                vertices: points,
                indices: tpl_faces,
                addresses: tpl_destinations,
                output: tpl_pool,
                implicit: false,
            },
        );
        g.pass(
            "Build selected triangle CLAS",
            Op::BuildClusters {
                records,
                count: changes,
                vertices: points,
                indices: faces,
                addresses: destinations,
                output: clusters,
                implicit: false,
            },
        );
        let instantiated = g.resource(
            "Instantiated shadow CLAS",
            Storage::Acceleration(AccelerationShape::InstantiatedClusters {
                count: inst_cap,
                vertices,
                triangles,
                options: crate::rdg::ClusterBuildOptions {
                    position_truncate_bits: 0,
                    implicit: true,
                    fast_build: true,
                },
            }),
        );
        g.pass(
            "Instantiate shadow triangle CLAS",
            Op::InstantiateClusters {
                records: inst_records,
                count: inst_count,
                vertices: points,
                templates: tpl_pool,
                addresses: inst_addresses,
                output: instantiated,
                implicit: true,
            },
        );
        g.pass_in(
            PassPhase::Lighting,
            "Scatter instantiated CLAS addresses",
            Op::ComputeIndirect {
                program: compute(
                    spirv!("mega_scatter.comp"),
                    &[
                        (inst_addresses, R),
                        (inst_targets, R),
                        (inst_count, R),
                        (addresses, RW),
                    ],
                    vec![],
                ),
                args: inst_scatter_args,
                offset: 0,
            },
        );
        Some(instantiated)
    } else {
        let pointers = g.build_addresses(vec![points, faces, addresses]);
        let pose_bindings = vec![
            (s.assets, R),
            (s.instances, R),
            (s.view, R),
            (cut.items, R),
            (palette, R),
            (points, W),
            (faces, W),
            (records, W),
            (coverage, W),
            (counters, RW),
            (pointers, R),
            (ranges, R),
            (layout, R),
            (models, R),
            (versions, RW),
            (parameters, R),
            (destinations, W),
            (addresses, W),
            (changes, RW),
        ];
        g.pass_in(
            PassPhase::Lighting,
            "Pose selected shadow clusters",
            Op::ComputeIndirect {
                program: compute(
                    spirv!("mega_clusters.comp"),
                    &pose_bindings,
                    bytemuck::bytes_of(&pose_push).to_vec(),
                ),
                args: cut.args,
                offset: 0,
            },
        );
        let finalize_bindings = vec![
            (cut.items, R),
            (points, RW),
            (faces, RW),
            (records, RW),
            (coverage, RW),
            (counters, RW),
            (pointers, R),
            (parameters, R),
            (destinations, RW),
            (addresses, RW),
            (changes, R),
            (bottom_record, W),
        ];
        g.pass_in(
            PassPhase::Lighting,
            "Finalize cluster build records",
            Op::Compute {
                program: compute(
                    spirv!("mega_finalize.comp"),
                    &finalize_bindings,
                    max_clusters.to_ne_bytes().to_vec(),
                ),
                groups: [1, 1, 1],
            },
        );
        g.pass(
            "Build selected triangle CLAS",
            Op::BuildClusters {
                records,
                count: changes,
                vertices: points,
                indices: faces,
                addresses: destinations,
                output: clusters,
                implicit: false,
            },
        );
        None
    };
    let blas = g.resource(
        "Forest cluster BLAS",
        Storage::Acceleration(AccelerationShape::cluster_bottom(count, false)),
    );
    g.pass(
        "Build forest cluster BLAS",
        Op::BuildClusterBottom {
            record: bottom_record,
            count: None,
            addresses,
            clusters,
            extra_clusters,
            output: blas,
        },
    );
    g.pass(
        "Shadow cut statistics",
        Op::Counters {
            buffer: counters,
            first: 0,
            labels: vec![
                "CLAS including empty sentinel",
                "CLAS vertices including sentinel",
                "CLAS triangles including sentinel",
                "Offscreen shadow clusters",
                "Transition shadow clusters",
                "Voxel shadow clusters",
                "Reused CLAS",
                "New CLAS",
                "Transform invalidated CLAS",
                "Pose invalidated CLAS",
                "Requested CLAS jobs",
                "Submitted CLAS builds excluding sentinel",
                "CLAS overflow slot misses",
                "Requested CLAS build vertices",
                "Requested CLAS build triangles",
                "Logical triangle shadow clusters",
                "Logical voxel shadow clusters",
                "Requested voxel CLAS pages",
                "Retained voxel CLAS pages",
                "Shadow root instances omitted",
                "Shadow coarse instances",
                "Shadow full detail instances",
                "Shadow admitted CLAS pages",
                "Shadow source triangle fallback instances",
                "Shadow templates built",
                "Instantiated shadow CLAS",
            ],
        },
    );
    g.accel.cluster_shadow = Some(ClusterShadow {
        blas,
        metadata: coverage,
        view: s.view,
        proxy_start,
        proxy_end: g.ray_surfaces().len(),
    });
    Ok(())
}

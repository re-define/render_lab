use super::*;
use crate::render::{clusters, rays};
use crate::scene::{ClusterNode, Entity, Instance, Material, Mesh, Meshlet};

// First four faces tile the last face without overlap. Each fine meshlet owns one
// tile. Four interior rays distinguish every possible missing or partially admitted tile.
const POSITIONS: [[f32; 3]; 6] = [
    [-0.8, -0.6, 0.],
    [0.8, -0.6, 0.],
    [0., 0.8, 0.],
    [0., -0.6, 0.],
    [0.4, 0.1, 0.],
    [-0.4, 0.1, 0.],
];
const FACES: [[u32; 3]; 5] = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5], [0, 1, 2]];
const CENTERS: [Vec3; 2] = [Vec3::new(1.2, 0., -9.), Vec3::new(-1.2, 0., 0.)];
const HIT_LABELS: [&str; 8] = [
    "far tile 0",
    "far tile 1",
    "far tile 2",
    "far tile 3",
    "near tile 0",
    "near tile 1",
    "near tile 2",
    "near tile 3",
];
const FINE: [u64; 4] = [2, 3, 4, 5];
const ROOT: [u64; 4] = [6; 4];
const MISS: [u64; 4] = [1; 4];

fn split_triangles() -> Result<(Engine, crate::scene::Id, crate::scene::Id)> {
    let mut world = World::default();
    let mesh = world.spawn(Entity {
        name: "Four tiles with a coarse parent".into(),
        mesh: Some(Arc::new(Mesh {
            positions: POSITIONS.to_vec(),
            indices: FACES.concat(),
            normals: vec![[0., 0., 1.]; 6],
            uv: vec![],
            joints: vec![],
            weights: vec![],
        })),
        meshlets: Some(Arc::new(
            (0..5u32)
                .map(|face| Meshlet {
                    triangles: vec![face],
                    refined_group: (face == 4).then_some(0),
                })
                .collect(),
        )),
        hierarchy: Some(Arc::new(vec![
            ClusterNode {
                meshlets: vec![0, 1, 2, 3],
                center: [0.; 3],
                radius: 1.5,
                error: 1.,
            },
            ClusterNode {
                meshlets: vec![4],
                center: [0.; 3],
                radius: 1.5,
                error: f32::MAX,
            },
        ])),
        ..Default::default()
    });
    let paint = world.spawn(Entity {
        material: Some(Material::default()),
        ..Default::default()
    });
    // Deliberately register the less important object first.
    let objects = CENTERS.map(|center| {
        world.spawn(Entity {
            local: Mat4::from_translation(center),
            instance: Some(Instance::new(mesh, Some(paint))),
            ..Default::default()
        })
    });
    let policy = world.spawn(Entity {
        name: "Shadow budget".into(),
        components: [
            (clusters::SETTING.into(), 0.into()),
            (clusters::SHADOW_PAGE_BUDGET.into(), 8.into()),
        ]
        .into(),
        ..Default::default()
    });
    enable(&mut world, RayBackend::Hardware)?;
    let mut engine = crate::experiments::open(world)?;
    engine.camera = Camera {
        target: Vec3::ZERO,
        distance: 7.,
        yaw: 0.,
        pitch: 0.,
        near_floor: 0.,
    };
    Ok((engine, policy, objects[0]))
}

fn probe_tiles(
    engine: &Engine,
    extractor: &mut SceneExtractor,
    gpu: &mut Backend,
    scratch_limits: Option<[u32; 2]>,
) -> Result<crate::rhi::Frame> {
    let mut view = extractor.snapshot(
        &engine.world,
        engine.camera,
        [96, 64],
        engine.materials.clone(),
    )?;
    view.ray_caps = gpu.ray_capabilities();
    view.buffer_atomic64 = gpu.buffer_atomic64();
    let mut g = engine.technique.build(&view)?;
    if let Some(limits) = scratch_limits {
        // Simulate vertex and triangle ceilings independently on a five-triangle
        // asset, keeping the real admission, CLAS build and ray trace intact.
        let admit = g
            .passes
            .iter_mut()
            .find(|pass| pass.name == "Admit complete shadow cuts")
            .unwrap();
        let Op::Compute { program, .. } = &mut admit.op else {
            unreachable!()
        };
        program.push[4..12].copy_from_slice(bytemuck::bytes_of(&limits));
    }
    let origins: Vec<_> = CENTERS
        .into_iter()
        .flat_map(|center| {
            FACES[..4].iter().map(move |face| {
                let p = face
                    .iter()
                    .map(|&i| Vec3::from_array(POSITIONS[i as usize]))
                    .sum::<Vec3>()
                    / 3.
                    + center;
                [[p.x, p.y, 8., 0.001], [0., 0., -1., 32.]]
            })
        })
        .collect();
    add_rays(&mut g, &origins, HIT_LABELS.to_vec(), false)?;
    gpu.execute(g.compile()?, &engine.tasks)
}

fn add_rays(
    g: &mut crate::render::FrameGraph,
    queries: &[[[f32; 4]; 2]],
    labels: Vec<&'static str>,
    count_hits: bool,
) -> Result<()> {
    let cut = g
        .products
        .cluster_shadow
        .expect("fixture uses native cluster rays");
    let (tlas, blases, _) =
        rays::native_scene(g, &[], Some(cut.blas), rays::RayHits::InstanceGeometry)?;
    let origins = g.input(
        "Source triangle probe rays",
        bytemuck::cast_slice(queries).to_vec(),
    );
    let hits = g.local_buffer("Native selected triangle IDs", (queries.len() * 4).max(16));
    g.pass(
        "Trace budgeted shadow coverage",
        Op::TraceRays {
            extent: [queries.len() as u32, 1],
            tlas,
            blases,
            program: Dispatch {
                shader: Shader::ClusterShadows(
                    include_bytes!(concat!(env!("OUT_DIR"), "/mega_budget_probe.rgen.spv")),
                    include_bytes!(concat!(env!("OUT_DIR"), "/mega_shadow.rmiss.spv")),
                    include_bytes!(concat!(env!("OUT_DIR"), "/mega_budget_probe.rahit.spv")),
                ),
                bindings: vec![
                    (origins, Access::RayRead),
                    (hits, Access::RayWrite),
                    (cut.metadata, Access::RayRead),
                    (cut.view, Access::RayRead),
                ],
                push: u32::from(count_hits).to_ne_bytes().to_vec(),
            },
        },
    );
    g.pass(
        "Read native cluster hits",
        Op::Counters {
            buffer: hits,
            first: 0,
            labels,
        },
    );
    Ok(())
}

#[test]
#[ignore = "requires VK_NV_cluster_acceleration_structure"]
fn shadow_budget_preserves_complete_cuts_and_retries_nearer_instances_first() -> Result<()> {
    let (mut engine, policy, far_id) = split_triangles()?;
    let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
    let mut gpu = Backend::open()?;
    for (budget, far, near) in [
        (8, FINE, FINE),
        (5, ROOT, FINE),
        (5, ROOT, FINE),
        (4, ROOT, ROOT),
        (2, ROOT, ROOT),
        (1, MISS, ROOT),
        (5, ROOT, FINE),
        (8, FINE, FINE),
    ] {
        Arc::make_mut(&mut engine.world).set_setting(
            policy,
            clusters::SHADOW_PAGE_BUDGET,
            budget.into(),
        );
        let frame = probe_tiles(&engine, &mut extractor, &mut gpu, None)?;
        let observed = HIT_LABELS.map(|label| frame.counters[label]);
        assert_eq!(observed[..4], far, "far coverage at budget {budget}");
        assert_eq!(observed[4..], near, "near coverage at budget {budget}");
        let stats = &frame.counters;
        let omitted = u64::from(far == MISS) + u64::from(near == MISS);
        let full = u64::from(far == FINE) + u64::from(near == FINE);
        let coarse = 2 - omitted - full;
        assert_eq!(stats["Shadow root instances omitted"], omitted);
        assert_eq!(stats["Shadow full detail instances"], full);
        assert_eq!(stats["Shadow coarse instances"], coarse);
        assert_eq!(stats["Requested CLAS jobs"], 8);
        let pages = stats["Shadow admitted CLAS pages"];
        assert_eq!(pages, 4 * full + coarse);
        assert!(pages <= budget as u64);
        assert_eq!(stats["CLAS including empty sentinel"], pages + 1);
        assert_eq!(
            stats["Reused CLAS"] + stats["Submitted CLAS builds excluding sentinel"],
            pages
        );
        assert_eq!(stats["CLAS overflow slot misses"], 0);
        for name in [
            "Trace Mega Geometry shadow rays",
            "GI-1.2 trace hardware cluster probe paths",
        ] {
            assert!(frame.passes.iter().any(|pass| pass.name == name), "{name}");
        }
    }
    // Each fine instance uses 12 vertices and four triangles, each root uses 3/1.
    for limits in [[15, 8], [24, 5]] {
        let constrained = probe_tiles(&engine, &mut extractor, &mut gpu, Some(limits))?;
        let hits = HIT_LABELS.map(|label| constrained.counters[label]);
        assert_eq!(hits[..4], ROOT, "scratch limits {limits:?}");
        assert_eq!(hits[4..], FINE, "scratch limits {limits:?}");
        assert_eq!(constrained.counters["Shadow admitted CLAS pages"], 5);
    }
    // Reuse the same native slot after both instances held coarse cuts. The
    // culled instance must not retain its old admission mode or emit uncharged pages.
    Arc::make_mut(&mut engine.world).set_setting(policy, clusters::SHADOW_PAGE_BUDGET, 2.into());
    let before = probe_tiles(&engine, &mut extractor, &mut gpu, None)?;
    assert_eq!(before.counters["Shadow coarse instances"], 2);
    Arc::make_mut(&mut engine.world).set_local(far_id, Mat4::from_translation(Vec3::X * 400.))?;
    let hidden = probe_tiles(&engine, &mut extractor, &mut gpu, None)?;
    assert_eq!(hidden.counters["Requested CLAS jobs"], 4);
    assert_eq!(hidden.counters["Shadow admitted CLAS pages"], 1);
    assert_eq!(hidden.counters["CLAS including empty sentinel"], 2);
    let hits = HIT_LABELS.map(|label| hidden.counters[label]);
    assert_eq!(hits[..4], MISS);
    assert_eq!(hits[4..], ROOT);
    Ok(())
}

#[test]
#[ignore = "requires VK_NV_cluster_acceleration_structure"]
fn voxel_shadow_budget_charges_all_native_pages_before_admitting_a_cut() -> Result<()> {
    let mut world = forest_study()?;
    let canopy = world
        .entities
        .iter()
        .find_map(|(&id, e)| {
            let mesh = e.instance.as_ref()?.mesh;
            (e.name == "Forest tree"
                && world.entities[&mesh]
                    .plant
                    .as_ref()?
                    .voxel_cell_size
                    .is_some())
            .then_some(id)
        })
        .expect("forest canopy");
    world
        .entities
        .retain(|id, e| e.instance.is_none() || *id == canopy);
    world.set_local(canopy, Mat4::IDENTITY)?;
    let mesh_id = world.entities[&canopy].instance.as_ref().unwrap().mesh;
    let source_queries = source_root_rays(&world.entities[&mesh_id]);
    assert!(!source_queries.is_empty());
    let policy = world.first_raw_component(clusters::SETTING).unwrap().0;
    let mut engine = crate::experiments::open(world)?;
    engine.camera = Camera {
        target: Vec3::Y * 3.,
        distance: 24.,
        yaw: 0.,
        pitch: 0.1,
        near_floor: 0.,
    };
    let mut console = Console::default();
    for cmd in [
        "vegetation shadows mega",
        "vegetation wind 0",
        "vegetation voxels",
        "restir gi multi",
    ] {
        console.execute(&mut engine, &[], cmd)?;
    }
    let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
    let mut gpu = Backend::open()?;
    let mut run = |budget: u32| -> Result<(crate::rhi::Frame, [u32; 2])> {
        Arc::make_mut(&mut engine.world).set_setting(
            policy,
            clusters::SHADOW_PAGE_BUDGET,
            budget.into(),
        );
        let mut view = extractor.snapshot(
            &engine.world,
            engine.camera,
            [320, 200],
            engine.materials.clone(),
        )?;
        view.ray_caps = gpu.ray_capabilities();
        view.buffer_atomic64 = gpu.buffer_atomic64();
        let mut g = engine.technique.build(&view)?;
        let root = g
            .resources
            .iter()
            .find(|(name, _)| name == "Shadow root cut ranges")
            .unwrap();
        let Storage::Buffer {
            initial: Some(cost),
            ..
        } = &root.1
        else {
            unreachable!()
        };
        let range = bytemuck::pod_read_unaligned::<[[u32; 4]; 4]>(cost);
        add_rays(
            &mut g,
            &source_queries,
            vec!["Original root faces hit"; source_queries.len()],
            true,
        )?;
        Ok((
            gpu.execute(g.compile()?, &engine.tasks)?,
            [range[1][0], range[3][0]],
        ))
    };
    let (full, [root, source_pages]) = run(163840)?;
    let expected = full.counters["Requested CLAS jobs"] as u32;
    assert_eq!(full.counters["Shadow full detail instances"], 1);
    assert!(full.counters["Logical voxel shadow clusters"] > 0);
    assert!(
        full.counters["Requested voxel CLAS pages"]
            > full.counters["Logical voxel shadow clusters"]
    );
    assert!(
        root.min(expected) > 1,
        "the fixture needs a multi-page root and a multi-page target"
    );
    assert_eq!(
        source_pages, 1,
        "Spruce has a one-page source triangle root"
    );
    // A single page must cover the whole original coarsest representation, even
    // when neither the voxel root nor the desired cut fits. Probe source-mesh
    // triangles directly so a single sentinel or a truncated voxel page cannot pass.
    let (short, _) = run(1)?;
    assert_eq!(short.counters["Shadow root instances omitted"], 0);
    assert_eq!(
        short.counters["Shadow source triangle fallback instances"],
        1
    );
    assert_eq!(short.counters["Shadow admitted CLAS pages"], 1);
    assert_eq!(short.counters["CLAS including empty sentinel"], 2);
    assert_eq!(short.counters["Retained voxel CLAS pages"], 0);
    assert_eq!(
        short.counters["CLAS triangles including sentinel"],
        source_queries.len() as u64 + 1
    );
    assert_eq!(
        short.counters["Original root faces hit"],
        source_queries.len() as u64
    );
    assert!(
        short
            .passes
            .iter()
            .any(|p| p.name == "GI-1.2 trace hardware cluster probe paths")
    );
    eprintln!(
        "Spruce requested {expected} CLAS pages; native root {root}, source root {source_pages}; {} of {} original root triangle centers hit with one page",
        short.counters["Original root faces hit"],
        source_queries.len()
    );
    if root < expected {
        let (fallback, _) = run(root)?;
        assert_eq!(fallback.counters["Shadow coarse instances"], 1);
        assert_eq!(
            fallback.counters["Shadow admitted CLAS pages"],
            u64::from(root)
        );
        assert_eq!(
            fallback.counters["CLAS including empty sentinel"],
            u64::from(root) + 1
        );
    }
    let (recovered, _) = run(expected)?;
    assert_eq!(recovered.counters["Shadow full detail instances"], 1);
    assert_eq!(
        recovered.counters["CLAS including empty sentinel"],
        u64::from(expected) + 1
    );
    assert_eq!(
        recovered.counters["Retained voxel CLAS pages"],
        full.counters["Requested voxel CLAS pages"]
    );
    Ok(())
}

/// Short normal rays through the interior of each original coarsest triangle.
/// The source mesh and authored DAG provide an oracle independent of emitted GPU metadata.
fn source_root_rays(prototype: &Entity) -> Vec<[[f32; 4]; 2]> {
    let mesh = prototype.mesh.as_ref().unwrap();
    let groups = prototype.hierarchy.as_ref().unwrap();
    let meshlets = prototype.meshlets.as_ref().unwrap();
    let refined: std::collections::BTreeSet<_> =
        meshlets.iter().filter_map(|m| m.refined_group).collect();
    let mut queries = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        if refined.contains(&(i as u32)) {
            continue;
        }
        for &cluster in &group.meshlets {
            for &face in &meshlets[cluster as usize].triangles {
                let p: [Vec3; 3] = std::array::from_fn(|corner| {
                    Vec3::from_array(
                        mesh.positions[mesh.indices[3 * face as usize + corner] as usize],
                    )
                });
                let Some(normal) = (p[1] - p[0]).cross(p[2] - p[0]).try_normalize() else {
                    continue;
                };
                let center = (p[0] + p[1] + p[2]) / 3.;
                queries.push([
                    (center + normal * 0.002).extend(0.0001).to_array(),
                    (-normal).extend(0.004).to_array(),
                ]);
            }
        }
    }
    queries
}

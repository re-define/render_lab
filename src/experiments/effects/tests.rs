use super::*;
use crate::{experiments, rhi::Backend};

#[test]
#[ignore = "requires Vulkan compute"]
fn water_parcels_cross_every_riser_and_reproject_the_same_stream() -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut gpu = Backend::open()?;
    let (lanes, rows) = (water::LANES, water::ROWS);
    let mut read = |rewind: f32| -> Result<Vec<[f32; 4]>> {
        let mut g = FrameGraph::new([lanes * 4, rows]);
        let parcels = water::parcels(
            &mut g,
            1.17,
            rewind,
            (rewind > 0.).then_some(Mat4::IDENTITY),
        );
        g.set_output(parcels);
        let frame = gpu.execute(g.compile()?, &pool)?;
        Ok(frame
            .pixels
            .chunks_exact(16)
            .map(bytemuck::pod_read_unaligned)
            .collect())
    };
    let points = read(0.)?;
    let previous = read(1. / 30.)?;
    let mid: Vec<_> = points
        .chunks_exact(lanes as usize)
        .map(|row| row[lanes as usize / 2])
        .collect();
    assert!(mid.first().unwrap()[1] > 2.65 && mid.last().unwrap()[1] < 0.26);
    assert!(points.iter().flatten().all(|x| x.is_finite()));
    for r in 0..5 {
        let lip = -4. + (r + 1) as f32 * 1.38;
        let landing = mid
            .iter()
            .find(|p| p[2] > lip + 0.62 && p[3] > 0.12)
            .unwrap();
        assert!(landing[2] < lip + 1.05, "missing impact below lip {r}");
    }
    let i = (lanes * (rows / 2) + lanes / 2) as usize;
    assert!((0.055..0.08).contains(&(points[i][2] - previous[i][2])));
    assert_eq!(points, read(0.)?);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing"]
fn translated_water_reaches_both_ray_backends_at_each_simulation_time() -> Result<()> {
    let mut world = water()?;
    let id = *world
        .entities
        .iter()
        .find(|(_, e)| e.name == "Cascade")
        .unwrap()
        .0;
    let model = Mat4::from_translation(Vec3::new(0.45, 0.20, -0.12));
    world.set_local(id, model)?;
    let mut engine = experiments::open(world)?;
    let mut extractor =
        crate::render::SceneExtractor::from_registry(crate::experiments::snapshot_registry());
    let mut console = experiments::console();
    let mut gpu = Backend::open()?;
    let mut images = vec![];
    for time in ["0", "1.32"] {
        console.execute(&mut engine, &[], &format!("effect time {time}"))?;
        for mode in ["hardware", "software"] {
            console.execute(&mut engine, &[], &format!("rays {mode}"))?;
            let view = extractor.snapshot(
                &engine.world,
                engine.camera,
                [288, 180],
                engine.materials.clone(),
            )?;
            let graph = engine.technique.build(&view)?;
            let surface = graph
                .ray_surfaces()
                .iter()
                .find(|s| s.dynamic)
                .context("missing water")?
                .geometry;
            assert_eq!(
                graph.resources[surface.vertices.0].0,
                "Cascade surface vertices"
            );
            assert_eq!(surface.model, model);
            images.push(gpu.execute(graph.compile()?, &engine.tasks)?.pixels);
        }
    }
    let different = |i: usize, j: usize| {
        images[i]
            .chunks_exact(4)
            .zip(images[j].chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    };
    assert!(
        different(0, 1) < 52 && different(2, 3) < 52,
        "ray backends disagree on the cascade"
    );
    assert!(
        different(0, 2) > 35,
        "advancing the water simulation left ray hits unchanged"
    );
    Ok(())
}

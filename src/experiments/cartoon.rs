//! Silver Wolf scene builder, demo camera, and console controls.
//!
//! The core character cel shading, face SDF, and silhouette outline runtime lives in
//! [`crate::render::features::cartoon`].
use crate::experiments::assembly::Registration as SceneModule;
#[cfg(test)]
use crate::render::features::cartoon::legacy_outline_depth;
pub use crate::render::features::cartoon::{
    Cartoon, Outline, PROGRAM, SETTING, Settings, default_style, disable_image_outline, face_sdf,
    silhouette_edges,
};
use crate::{engine::Engine, import, render::Camera, scene::*};
use anyhow::{Context, Result, bail};
use glam::Vec3;
use std::{path::Path, sync::Arc};

pub(super) const MODULE: SceneModule = SceneModule {
    root_writers: &[],
    key: SETTING,
    restore: None,
    install: |world, a| {
        a.camera = Some(camera(world, "face")?);
        Ok(())
    },
};

pub fn scene() -> Result<World> {
    from_gltf(crate::assets::library::SILVER_WOLF.path())
}
fn from_gltf(path: &Path) -> Result<World> {
    let mut w = World::default();
    import::import(&mut w, path)?;
    let head = w
        .entities
        .iter()
        .find(|(_, e)| e.name == "Head_08")
        .context("missing Silver Wolf head joint")?
        .0
        .to_owned();
    let face_material = w
        .entities
        .iter()
        .find(|(_, e)| e.material.is_some() && e.name == "material_5")
        .context("missing Silver Wolf face material")?
        .0
        .to_owned();
    for e in w.entities.values_mut() {
        if let Some(m) = &mut e.material {
            m.shading = Shading::Custom(PROGRAM.into());
            m.ink = true;
        }
        if let Some(mesh) = &e.mesh {
            e.topology = Some(Arc::new(silhouette_edges(mesh)));
        }
    }
    let sdf = w.spawn(Entity {
        name: "Silver Wolf face shadow distance fields".into(),
        texture: Some(Arc::new(face_sdf())),
        ..Default::default()
    });
    let settings = Settings {
        style: default_style()?,
        head,
        face_material,
        sdf,
    };
    settings.validate()?;
    w.spawn(Entity {
        name: "Cartoon experiment".into(),
        components: [(SETTING.into(), serde_json::to_value(settings)?)].into(),
        ..Default::default()
    });
    w.validate()?;
    Ok(w)
}

pub fn camera(world: &World, view: &str) -> Result<Camera> {
    match view {
        "full" => {
            let mut c = Camera::fit(world)?;
            c.distance *= 0.74;
            Ok(Camera {
                yaw: 0.04,
                pitch: 0.01,
                ..c
            })
        }
        "face" => {
            let (_, settings) = Settings::read(world)?;
            let transforms = world.transforms()?;
            let head = transforms
                .get(&settings.head)
                .context("missing head joint")?;
            Ok(Camera {
                target: head.transform_point3(Vec3::new(0., 0.065, 0.025)),
                distance: 0.56 * head.transform_vector3(Vec3::Y).length(),
                yaw: 0.04,
                pitch: 0.015,
                near_floor: 0.,
            })
        }
        _ => bail!("toon view face|full"),
    }
}

pub fn command(engine: &mut Engine, arg: &str) -> Result<String> {
    let (id, mut settings) = Settings::read(&engine.world)?;
    let words: Vec<_> = arg.split_whitespace().collect();
    match words.as_slice() {
        ["outline", mode] => {
            settings.style.outline = match *mode {
                "off" => Outline::Off,
                "image" => Outline::Image,
                "hull" => Outline::Hull,
                "quad" => Outline::Quad,
                _ => bail!("toon outline off|image|hull|quad"),
            }
        }
        ["width", n] => settings.style.width = n.parse()?,
        ["light", n] => settings.style.azimuth = n.parse::<f32>()? % 360.,
        ["threshold", n] => settings.style.threshold = n.parse()?,
        ["sdf", "on"] => settings.style.face_shadow = true,
        ["sdf", "off"] => settings.style.face_shadow = false,
        ["view", view] => {
            engine.camera = camera(&engine.world, view)?;
            return Ok(format!("toon view {view}"));
        }
        _ => bail!(
            "toon outline off|image|hull|quad · width PX · light DEGREES · threshold [-1,1] · sdf on|off · view face|full"
        ),
    }
    settings.validate()?;
    Arc::make_mut(&mut engine.world).set_setting(id, SETTING, serde_json::to_value(settings)?);
    Ok(format!("toon {arg}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_scenes_keep_their_outline_and_gain_depth_defaults() -> Result<()> {
        let raw = serde_json::json!({
            "outline": "quad", "width": 3.0, "azimuth": 17.0, "threshold": 0.25,
            "face_shadow": false, "head": 1, "face_material": 2, "sdf": 3
        });
        let decoded = Settings::decode(&raw)?;
        let saved = serde_json::to_value(decoded)?;
        assert_eq!(
            saved["outline_depth"],
            serde_json::to_value(legacy_outline_depth())?
        );
        for (name, value) in raw.as_object().unwrap() {
            assert_eq!(&saved[name], value);
        }
        Ok(())
    }

    #[test]
    fn silhouette_adjacency_welds_uv_seams_but_respects_skinning() {
        let mut mesh = Mesh {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
            ],
            indices: vec![0, 1, 2, 3, 4, 5],
            uv: vec![],
            normals: vec![],
            joints: vec![[0; 4]; 6],
            weights: vec![[1., 0., 0., 0.]; 6],
        };
        let edges = silhouette_edges(&mesh);
        assert_eq!(edges.len(), 5);
        assert_eq!(
            edges.iter().find(|e| e.faces.len() == 2).unwrap().faces,
            [0, 1]
        );
        mesh.joints[3][0] = 1;
        assert!(silhouette_edges(&mesh).iter().all(|e| e.faces.len() == 1));
    }

    #[test]
    #[ignore = "requires the Silver Wolf glTF and Vulkan mesh shaders"]
    fn compact_skinned_lods_preserve_distant_character_coverage() -> Result<()> {
        use crate::render::{MaterialPrograms, SceneExtractor, Technique};
        let mut world = scene()?;
        disable_image_outline(&mut world)?;
        let mut programs = MaterialPrograms::default();
        Cartoon::register(&mut programs)?;
        let programs = Arc::new(programs);
        let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let renderer = Cartoon::default();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut gpu = crate::rhi::Backend::open()?;
        let mut camera = camera(&world, "full")?;
        camera.distance *= 3.;
        let owner = world.spawn(Entity::default());
        let mut render = |reference: bool| -> Result<_> {
            world.set_setting(
                owner,
                crate::render::SkinnedLodSettings::KEY,
                serde_json::json!({"enabled": !reference}),
            );
            let view = extractor.snapshot(&world, camera, [384, 256], programs.clone())?;
            let graph = renderer.build(&view)?;
            let vertices: u32 = graph
                .geometry
                .skinned_surfaces
                .values()
                .map(|s| s.vertex_count)
                .sum();
            let triangles: u32 = graph
                .geometry
                .skinned_surfaces
                .values()
                .map(|s| s.count)
                .sum();
            let image = gpu.execute(graph.compile()?, &pool)?;
            Ok((vertices, triangles, image))
        };
        let (base_vertices, base_faces, reference) = render(true)?;
        let (vertices, faces, reduced) = render(false)?;
        let base = &reference.pixels[..4];
        let (mut overlap, mut union) = (0, 0);
        for (a, b) in reference
            .pixels
            .chunks_exact(4)
            .zip(reduced.pixels.chunks_exact(4))
        {
            overlap += usize::from(a != base && b != base);
            union += usize::from(a != base || b != base);
        }
        eprintln!(
            "Silver Wolf LOD: {vertices}/{base_vertices} vertices, {faces}/{base_faces} faces, {overlap}/{union} foreground intersection/union"
        );
        assert!(vertices * 4 < base_vertices * 3 && faces * 4 < base_faces * 3);
        assert!(union > 100 && overlap * 100 >= union * 90);
        Ok(())
    }

    #[test]
    #[ignore = "requires the Silver Wolf glTF and Vulkan mesh shaders"]
    fn character_techniques_render_distinct_outlines_and_local_face_shadows() -> Result<()> {
        use crate::{
            render::{MaterialPrograms, SceneExtractor, Technique},
            rhi::Backend,
        };
        let mut world = scene()?;
        let (settings_id, mut settings) = Settings::read(&world)?;
        let mut registry = MaterialPrograms::default();
        Cartoon::register(&mut registry)?;
        let camera = camera(&world, "face")?;
        let materials = Arc::new(registry);
        let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let renderer = Cartoon::default();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
        let mut gpu = Backend::open()?;
        let mut draw = |cfg: &Settings| -> Result<_> {
            world
                .entities
                .get_mut(&settings_id)
                .unwrap()
                .components
                .insert(SETTING.into(), serde_json::to_value(cfg)?);
            let shot = extractor.snapshot(&world, camera, [384, 256], materials.clone())?;
            gpu.execute(renderer.build(&shot)?.compile()?, &pool)
        };
        let changed = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(x, y)| x != y)
                .count()
        };
        settings.style.outline = Outline::Off;
        let base = draw(&settings)?;
        assert!(base.counters[PROGRAM] > 1000);
        let mut images = vec![base.pixels.clone()];
        for (mode, pass) in [
            (Outline::Image, "Image-space outlines"),
            (Outline::Hull, "Normal-extruded backfaces"),
            (Outline::Quad, "Degenerate edge quads"),
        ] {
            settings.style.outline = mode;
            let frame = draw(&settings)?;
            assert!(frame.passes.iter().any(|p| p.name == pass));
            assert!(
                images
                    .iter()
                    .all(|other| changed(other, &frame.pixels) > 100),
                "{pass}"
            );
            images.push(frame.pixels);
        }
        settings.style.outline = Outline::Off;
        settings.style.face_shadow = false;
        let ordinary = draw(&settings)?;
        let diff = changed(&base.pixels, &ordinary.pixels);
        assert!(
            (100..base.counters[PROGRAM] as usize / 3).contains(&diff),
            "face region changed {diff} pixels"
        );
        settings.style.face_shadow = true;
        settings.style.azimuth = -settings.style.azimuth;
        let opposite = draw(&settings)?;
        assert!(changed(&base.pixels, &opposite.pixels) > diff);
        settings.style.threshold = -1.;
        assert!(changed(&draw(&settings)?.pixels, &opposite.pixels) > 100);
        Ok(())
    }
}

use super::*;

/// Built-in preset values retained for existing callers; new launchers should use `woodland_defaults`.
pub use crate::config::builtin_presets::{
    FOREST_NPCS as DEFAULT_NPCS, FOREST_PIXEL_ERROR as DEFAULT_PIXEL_ERROR,
};
pub const MAX_NPCS: usize = 128;
/// Resolved (pixel error, NPC count) for UI and headless launchers.
pub fn woodland_defaults() -> Result<(f32, usize)> {
    let forest = crate::streaming::settings::Settings::load()?.woodland;
    Ok((forest.pixel_error, forest.default_npcs))
}

pub fn woodland() -> Result<World> {
    let (pixels, npcs) = woodland_defaults()?;
    woodland_population(pixels, npcs)
}

pub fn woodland_population(pixel_error: f32, npcs: usize) -> Result<World> {
    ensure!(
        pixel_error.is_finite() && pixel_error > 0.,
        "forest pixel_error must be positive"
    );
    ensure!(npcs <= MAX_NPCS, "forest supports up to {MAX_NPCS} NPCs");
    let mut world = if npcs == 0 {
        World::default()
    } else {
        crate::experiments::motion::silver::contact::patrol_world(npcs, patrol_frame)?
    };
    super::super::karst::add_limestone(&mut world)?;
    build_woodland(world, pixel_error)
}

// Place the first four patrols on the trail. Larger cohorts occupy adjacent groves.
fn patrol_frame(i: usize) -> Mat4 {
    let z = [14., 35., -4., 55.][i % 4] - 73. * (i / 32) as f32;
    let col = (i / 4) % 8;
    let offset = if !col.is_multiple_of(2) { 1. } else { -1. } * (col.div_ceil(2) as f32) * 6.4;
    let angle = (trail(z + 1.) - trail(z - 1.)).atan2(2.);
    Mat4::from_rotation_translation(
        glam::Quat::from_rotation_y(angle),
        Vec3::new(trail(z) + offset, 0., z),
    )
}

fn build_woodland(mut w: World, pixel_error: f32) -> Result<World> {
    let policy = crate::streaming::settings::Settings::load()?.woodland;
    let oak = 1;
    w.spawn(Entity {
        name: "Forest residency".into(),
        components: [(
            KEY.into(),
            serde_json::json!({
                "prototype": oak,
                "cache_frames": policy.cache_frames,
                "woodland": true,
                "pixel_error": pixel_error,
            }),
        )]
        .into(),
        ..Default::default()
    });
    let dir = crate::assets::cache_dir().join("region-woodland-v2");
    w.regions = Some(Arc::new(WorldIndex::open_or_cook_with_interest(
        &dir,
        policy.visual_radius,
        policy.prefetch_margin,
        |dir| cook_placements(dir, oak),
    )?));
    if w.first_raw_component(crate::experiments::motion::silver::contact::SETTING)
        .is_some()
    {
        Arc::make_mut(w.regions.as_mut().unwrap())
            .contact_clocks
            .push(
                crate::experiments::motion::silver::contact::character_clock()
                    .name
                    .into(),
            );
    }
    Ok(w)
}

fn cook_placements(dir: &std::path::Path, oak: u64) -> Result<WorldIndex> {
    let mut tree = Entity {
        name: "Oak collision".into(),
        ..Default::default()
    };
    tree.components.insert(
        crate::physics::COLLIDER.into(),
        serde_json::to_value(crate::physics::BoxCollider {
            center: Vec3::Y * 2.,
            half_extents: Vec3::new(0.35, 2., 0.35),
            ..Default::default()
        })?,
    );
    let prototypes = vec![
        Prototype {
            entity: tree,
            interactive: true,
            mesh: oak,
        },
        Prototype {
            entity: Entity::default(),
            interactive: false,
            mesh: GRASS,
        },
    ];
    WorldIndex::cook(dir, prototypes, woodland_placements())
}

// A clear sight line follows the trail. Jitter is stratified per cell, so groves do not repeat.
fn trail(z: f32) -> f32 {
    6. + 4.8 * (z * 0.064).sin()
}

fn woodland_placements() -> Vec<Placement> {
    use super::super::generate::Random;
    let mut rng = Random::new(0x3ab7_4d21);
    let mut rows = Vec::with_capacity(2048 * 144);
    for row in -16..16 {
        for col in -32..32 {
            let base = Vec3::new(col as f32 * 32., 0., row as f32 * 32.);
            for i in 0..144 {
                let grass = i >= 16;
                let (cell, cols, pitch) = if grass {
                    (i - 16, 16, [2., 4.])
                } else {
                    (i, 4, [8., 8.])
                };
                let mut p = base
                    + Vec3::new(
                        ((cell % cols) as f32 + rng.next()) * pitch[0],
                        0.,
                        ((cell / cols) as f32 + rng.next()) * pitch[1],
                    );
                let trail_x = trail(p.z);
                let clearance = if grass { 1.1 } else { 4.2 };
                if (p.x - trail_x).abs() < clearance {
                    p.x = trail_x
                        + if p.x < trail_x { -1. } else { 1. } * (clearance + 2. * rng.next());
                }
                let scale = if grass {
                    0.7 + 1.2 * rng.next()
                } else {
                    0.68 + 0.62 * rng.next() + 0.13 * (0.05 * p.x + 0.08 * p.z).sin()
                };
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::splat(scale),
                    glam::Quat::from_rotation_y(std::f32::consts::TAU * rng.next()),
                    p,
                );
                let key = (((row + 16) * 64 + col + 32) * 144 + i) as u64;
                rows.push(Placement::identified(key, u32::from(grass), m));
            }
        }
    }
    rows
}

/// A distant approach transitions continuously into a winding trail-level tracking shot.
pub fn woodland_camera(progress: f32) -> Camera {
    let t = progress.clamp(0., 1.);
    let near = (t / 0.48).clamp(0., 1.);
    let descend = (1. - near * near * (3. - 2. * near)).powi(2);
    let z = 104. - 113. * t;
    let x = trail(z) + 24. * descend + 1.45 * (z * 0.165).sin();
    let eye = Vec3::new(x, 2.15 + 35. * descend + 0.18 * (0.15 * z).sin(), z);
    let look_z = z - (7.8 + 33. * descend);
    let target = Vec3::new(
        trail(look_z) + 1.1 * (look_z * 0.165).sin(),
        1.35 + 4. * descend,
        look_z,
    );
    let arm = eye - target;
    Camera {
        near_floor: 0.,
        target,
        distance: arm.length(),
        pitch: (arm.y / arm.length()).asin(),
        yaw: arm.x.atan2(arm.z),
    }
}

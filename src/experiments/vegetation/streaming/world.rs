use super::*;
pub fn scene() -> Result<World> {
    build_world(World::default(), Layout::Small, DEFAULT_PIXEL_ERROR)
}
pub fn silver() -> Result<World> {
    build_world(
        crate::experiments::motion::silver::contact::scene()?,
        Layout::Small,
        DEFAULT_PIXEL_ERROR,
    )
}
pub fn large() -> Result<World> {
    build_world(World::default(), Layout::Grid, DEFAULT_PIXEL_ERROR)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Small,
    Grid,
    Woodland,
}

pub const DEFAULT_PIXEL_ERROR: f32 = 1.25;
pub const DEFAULT_NPCS: usize = 8;
pub const MAX_NPCS: usize = 128;
pub(super) const TREE_DISTANCE: f32 = 160.;
pub fn woodland() -> Result<World> {
    woodland_with_error(DEFAULT_PIXEL_ERROR)
}
/// Open the standard patrol population with an explicit geometry error budget.
pub fn woodland_with_error(pixel_error: f32) -> Result<World> {
    woodland_population(pixel_error, DEFAULT_NPCS)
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
    build_world(world, Layout::Woodland, pixel_error)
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
fn build_world(mut w: World, layout: Layout, pixel_error: f32) -> Result<World> {
    let oak = 1;
    w.spawn(Entity {
        name: "Forest residency".into(),
        components: [(
            KEY.into(),
            serde_json::json!({
                "prototype": oak,
                "cache_frames": 75,
                "woodland": layout == Layout::Woodland,
                "pixel_error": pixel_error,
            }),
        )]
        .into(),
        ..Default::default()
    });
    let dir = crate::assets::cache_dir().join(match layout {
        Layout::Small => "region-forest-small-v1",
        Layout::Grid => "region-forest-large-v1",
        Layout::Woodland => "region-woodland-v1",
    });
    w.regions = Some(Arc::new(WorldIndex::open_or_cook(&dir, |dir| {
        cook_placements(dir, oak, layout)
    })?));
    if layout == Layout::Woodland {
        let index = Arc::make_mut(w.regions.as_mut().unwrap());
        index.visual_radius = 192.;
        index.prefetch_margin = 32.;
    }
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
fn cook_placements(dir: &std::path::Path, oak: u64, layout: Layout) -> Result<WorldIndex> {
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
    if layout == Layout::Woodland {
        return WorldIndex::cook(dir, prototypes, woodland_placements());
    }
    let large = layout == Layout::Grid;
    let mut rows = Vec::new();
    let clusters = if large { 2048 } else { 2 };
    for block in 0..clusters {
        let center = if large {
            Vec3::new(
                ((block % 64) as f32 - 32.) * 32.,
                0.,
                ((block / 64) as f32 - 16.) * 32.,
            )
        } else {
            Vec3::X * block as f32 * 22.
        };
        for i in 0..if large { 16 } else { 12 } {
            let pos = center
                + Vec3::new(
                    ((i % 4) as f32 - 1.5) * 4.5,
                    0.,
                    ((i / 4) as f32 - 1.) * 4.5,
                );
            let m = Mat4::from_translation(pos)
                * Mat4::from_rotation_y(i as f32 * 1.91)
                * Mat4::from_scale(Vec3::splat(0.82 + 0.06 * (i % 5) as f32));
            rows.push(Placement::new(0, m));
        }
        for i in 0..128 {
            let seed = (i + block * 128) as f32;
            let pos = center
                + Vec3::new(
                    (i % 16) as f32 * 1.5 - 12. + (seed * 1.73).sin(),
                    0.,
                    (i / 16) as f32 * 3. - 12. + (seed * 2.37).cos(),
                );
            rows.push(Placement::new(
                1,
                Mat4::from_translation(pos) * Mat4::from_rotation_y(seed * 2.41),
            ));
        }
    }
    WorldIndex::cook(dir, prototypes, rows)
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
                rows.push(Placement::new(u32::from(grass), m));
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

//! Shared harbor prototypes, cell placement and the coastal horizon.
use super::*;

mod buildings;

fn hash(x: u32, z: i64, n: u32) -> u32 {
    let mut h = x.wrapping_mul(0x7feb352d)
        ^ (z as u32).wrapping_mul(0x846ca68b)
        ^ n.wrapping_mul(0x9e3779b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb352d);
    h ^ (h >> 15)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.
}

pub(super) fn heath(u: f32, v: f32) -> [u8; 3] {
    // Periodic noise keeps both triangles and neighboring cells on the same texture seam.
    let noise = |scale: i32| {
        let (x, y) = (u * scale as f32, v * scale as f32);
        let t = |p: f32| {
            let t = p.fract();
            t * t * (3. - 2. * t)
        };
        let sample = |dx: i32, dy: i32| {
            unit(hash(
                (x.floor() as i32 + dx).rem_euclid(scale) as u32,
                (y.floor() as i32 + dy).rem_euclid(scale) as i64,
                51,
            ))
        };
        let low = sample(0, 0) + (sample(1, 0) - sample(0, 0)) * t(x);
        let high = sample(0, 1) + (sample(1, 1) - sample(0, 1)) * t(x);
        low + (high - low) * t(y)
    };
    let n = noise(3) * 0.45 + noise(9) * 0.31 + noise(25) * 0.17 + noise(91) * 0.07;
    let rock = ((n - 0.54) * 8.).clamp(0., 1.);
    let grass = Vec3::new(65., 87., 43.) + n * Vec3::new(68., 58., 37.);
    let stone = Vec3::new(148., 139., 115.) + (noise(42) - 0.5) * 47.;
    grass.lerp(stone, rock).to_array().map(|v| v as u8)
}

// Both the skyline and cell pages sample the very same shared corner elevations. Each of the
// two triangles is an affine placement, so switching the page never changes the ground normal.
fn elevation(x: f32, z: f32) -> f32 {
    let inland = if z >= 32. { z - 64. } else { -32. - z };
    if inland <= 0. {
        return -1.57;
    }
    let bank = (inland / 38.).clamp(0., 1.);
    let slope = (inland - 22.).max(0.);
    let folds = 0.57
        + 0.18 * (x * 0.008 + z * 0.019).sin()
        + 0.14 * (x * 0.017 - z * 0.007).cos()
        + 0.08 * (x * 0.039 + z * 0.034).sin();
    let valley = 0.57 + 0.43 * (x * 0.0037 + z * 0.002).sin().abs();
    -1.57 + bank * 3.7 + slope * folds * valley * 0.58
}

fn ground(x: u32, z: i64) -> [[Vec3; 3]; 2] {
    let corner =
        |u: f32, v: f32| Vec3::new(u, elevation(x as f32 * 32. + u, z as f32 * 32. + v), v);
    let [a, b, c, d] = [
        corner(0., 0.),
        corner(0., 32.),
        corner(32., 0.),
        corner(32., 32.),
    ];
    [[a, b, c], [d, c, b]]
}

fn ground_height(tris: &[[Vec3; 3]; 2], x: f32, z: f32) -> f32 {
    let (i, u, v) = if x + z <= 32. {
        (0, x / 32., z / 32.)
    } else {
        (1, 1. - x / 32., 1. - z / 32.)
    };
    let [a, b, c] = tris[i];
    a.y + (c.y - a.y) * u + (b.y - a.y) * v
}

pub(super) fn tour_ground(x: f32, z: f32) -> f32 {
    let cell = ((x / 32.).floor() as u32, (z / 32.).floor() as i64);
    if cell.1.abs() < 2 {
        return -1.57;
    }
    ground_height(
        &ground(cell.0, cell.1),
        x.rem_euclid(32.),
        z.rem_euclid(32.),
    )
}

fn triangle_frame([a, b, c]: [Vec3; 3]) -> Mat4 {
    let (x, z) = (c - a, b - a);
    Mat4::from_cols(
        x.extend(0.),
        Vec3::Y.extend(0.),
        z.extend(0.),
        (a + 0.5 * (x + z)).extend(1.),
    )
}

fn cell_mesh() -> Mesh {
    Mesh {
        positions: vec![[-0.5, 0., -0.5], [-0.5, 0., 0.5], [0.5, 0., -0.5]],
        normals: vec![[0., 1., 0.]; 3],
        indices: vec![0, 1, 2],
        uv: vec![[0., 0.], [0., 1.], [1., 0.]],
        joints: vec![],
        weights: vec![],
    }
}

pub(super) fn inland(tile: &mut CoastCell<'_>, x: u32, z: i64) {
    let tris = ground(x, z);
    for tri in tris {
        tile.landmark(Form::Shore, triangle_frame(tri));
    }
    let seed = hash(x, z, 0);
    let settlement = (x / 5 + if z < 0 { 3 } else { 0 }) % 9;
    let village = z.abs() <= 4 && settlement < 6;
    let plant = |p: f32, q: f32| Vec3::new(p, ground_height(&tris, p, q), q);
    if village {
        let lane = 14. + 3. * ((x as f32 + 0.5) * 0.47 + z as f32 * 0.61).sin();
        let along = plant(16., lane);
        let dx = (ground_height(&tris, 17., lane) - ground_height(&tris, 15., lane)) * 0.5;
        let dz =
            (ground_height(&tris, 16., lane + 1.) - ground_height(&tris, 16., lane - 1.)) * 0.5;
        tile.landmark(
            Form::Courtyard,
            Mat4::from_cols(
                Vec3::new(1., dx, 0.).extend(0.),
                Vec3::Y.extend(0.),
                Vec3::new(0., dz, 1.).extend(0.),
                (along + Vec3::Y * 0.12).extend(1.),
            ),
        );
        let houses = if (x + z.unsigned_abs() as u32) % 4 == 1 {
            2
        } else {
            4
        };
        let locations = [
            (6.4, lane - 6.6),
            (16.1, lane - 6.3),
            (25.4, lane - 6.7),
            (9. + 13. * unit(seed.rotate_left(15)), lane + 7.2),
        ];
        for (i, (u, v)) in locations.into_iter().take(houses).enumerate() {
            let h = hash(x, z, 1 + i as u32);
            let center = plant(
                u + 1.1 * (unit(h) - 0.5),
                v + 1.65 * (unit(h.rotate_left(14)) - 0.5),
            );
            let kind = if (x + i as u32).is_multiple_of(11) && z.abs() == 3 {
                Form::BellTower
            } else if h.is_multiple_of(3) {
                Form::NetLoft
            } else {
                Form::FisherHouse
            };
            let angle = (0.46 * (unit(h.rotate_left(9)) - 0.5))
                + if h & 1 == 0 { 0. } else { std::f32::consts::PI };
            tile.landmark(
                kind,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.83 + 0.29 * unit(h.rotate_left(19))),
                    Quat::from_rotation_y(angle),
                    center,
                ),
            );
        }
    }
    if z.abs() <= 6 {
        let p = plant(
            4. + 22. * unit(seed.rotate_left(5)),
            if village {
                27.
            } else {
                7. + 19. * unit(seed.rotate_left(14))
            },
        );
        tile.landmark(
            Form::Scrub,
            Mat4::from_scale_rotation_translation(
                Vec3::splat(if village { 0.85 } else { 1.45 }),
                Quat::from_rotation_y(unit(seed) * std::f32::consts::TAU),
                p,
            ),
        );
    }
    let trees = if village {
        1
    } else if z.abs() <= 4 {
        4
    } else {
        2
    };
    for n in 0..trees {
        let h = hash(x, z, n + 10);
        let (u, v) = if village {
            (5., 25.)
        } else {
            (2.5 + 27. * unit(h), 2.5 + 27. * unit(h.rotate_left(15)))
        };
        tile.tree(
            !h.is_multiple_of(4),
            plant(u, v),
            0.70 + 0.49 * unit(h.rotate_left(5)),
            unit(h.rotate_left(18)) * std::f32::consts::TAU,
        );
    }
    if !village && z.abs() <= 4 && seed.is_multiple_of(3) {
        let p = plant(11., 16.);
        tile.landmark(Form::Ridge, model(p, Vec3::new(14., 4., 11.)));
    }
}

pub(super) fn harbor(tile: &mut CoastCell<'_>, x: u32, z: i64) {
    let h = hash(x, z, 41);
    let inner = if z > 0 { 7. } else { 25. };
    let outer = if z > 0 { 20. } else { 12. };
    let yaw = if z > 0 { 0. } else { std::f32::consts::PI };
    if (x / 4 + u32::from(z < 0)) % 5 < 3 && x % 12 != 9 {
        tile.landmark(
            Form::Jetty,
            Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), Vec3::new(8., -0.1, inner)),
        );
        if !h.is_multiple_of(3) {
            tile.landmark(
                Form::Sloop,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.8 + 0.25 * unit(h)),
                    Quat::from_rotation_y(yaw + 0.16 * (unit(h) - 0.5)),
                    Vec3::new(20., -1.43, outer),
                ),
            );
        }
        if x % 4 == 1 {
            tile.landmark(
                Form::Crane,
                Mat4::from_rotation_translation(
                    Quat::from_rotation_y(yaw),
                    Vec3::new(8., 0.1, inner),
                ),
            );
        }
    }
}

pub(super) fn assets(w: &mut World, ground_material: Id) -> Vec<(Id, Id)> {
    let palette = buildings::palette(w);
    let mat = w.spawn(Entity {
        name: "Harbor carpentry, canvas and masonry".into(),
        material: Some(Material {
            pbr_map: Some(crate::scene::PbrMap::SurfacePalette(palette)),
            base_color: [1.; 4],
            ..Default::default()
        }),
        ..Default::default()
    });
    [
        ("Fisherman's limewashed house", buildings::house(false), mat),
        ("Timber net loft", buildings::house(true), mat),
        (
            "Piled landing and mooring bollards",
            buildings::jetty(),
            mat,
        ),
        ("Gaff cutter with reefed canvas", buildings::sloop(), mat),
        ("Dockside timber derrick", buildings::crane(), mat),
        (
            "Striped fish market and produce crates",
            buildings::market(),
            mat,
        ),
        ("Triangulated tidal hillside", cell_mesh(), ground_material),
        ("Harbor clock and bell tower", buildings::bell_tower(), mat),
        (
            "Quayside cargo, straps and pennants",
            buildings::goods(),
            mat,
        ),
        (
            "Cottage street with retaining walls",
            buildings::courtyard(),
            mat,
        ),
        (
            "Sea thrift, low heath and limestone",
            buildings::scrub(),
            mat,
        ),
    ]
    .into_iter()
    .map(|(name, source, material)| (mesh(w, name, source), material))
    .collect()
}

/// A district has a small persistent silhouette: the deck, sea and two triangles per land cell,
/// plus a shared heightfield collider whose triangles match the streamed `Shore` surface.
pub(super) fn horizon(
    w: &mut World,
    cfg: Settings,
    cube: Id,
    road: Id,
    sea: Id,
    earth: Id,
    bindings: &[(Id, Id)],
) -> Result<()> {
    let district_cells = u32::from(cfg.sector_cells);
    let nz = (2 * cfg.half_width_cells + 1) as u32;
    let silhouettes = buildings::distant_assets(w, bindings);
    let distant_material = w.spawn(Entity {
        name: "Highland and harbor silhouettes".into(),
        material: w.entities[&bindings[Form::FisherHouse as usize].1]
            .material
            .clone(),
        ..Default::default()
    });
    w.spawn(Entity {name:"Harbor far-field visibility".into(),components:[(FAR_DISTRICTS.into(),
        serde_json::json!({"material":distant_material,"radius":cfg.visual_radius,"length":district_cells as f32*32.,
                "horizon":cfg.haze.end_m * 3.}))].into(),..Default::default()});
    for start in (0..cfg.length_cells).step_by(district_cells as usize) {
        let end = (start + district_cells).min(cfg.length_cells);
        let nx = end - start;
        let length = nx as f32 * 32.;
        let west = start as f32 * 32.;
        let mut heights = Vec::with_capacity(((nz + 1) * (nx + 1)) as usize);
        for iz in 0..=nx {
            let wx = (end - iz) as f32 * 32.;
            for ix in 0..=nz {
                let wz = (-cfg.half_width_cells + i64::from(ix)) as f32 * 32.;
                heights.push(elevation(wx, wz));
            }
        }
        let terrain_id = w.spawn(Entity {
            name: "Coast district terrain".into(),
            local: Mat4::from_rotation_translation(
                Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
                Vec3::new(end as f32 * 32., 0., -cfg.half_width_cells as f32 * 32.),
            ),
            ..Default::default()
        });
        w.set_motion_policy(terrain_id, MotionPolicy::FIXED_COLLIDER)?;
        w.set_heightfield(
            terrain_id,
            crate::physics::HeightField {
                size: [nz + 1, nx + 1],
                spacing: glam::Vec2::splat(32.),
                heights: heights.into(),
                layers: u32::MAX,
            },
        )?;
        let mut surface = cell_mesh();
        surface.positions.clear();
        surface.normals.clear();
        surface.uv.clear();
        surface.indices.clear();
        let mut scenery = buildings::Builder::new().0;
        let mut placements = Vec::new();
        for x in start..end {
            for z in -cfg.half_width_cells..=cfg.half_width_cells {
                placements.clear();
                let mut tile = CoastCell {
                    cell: [0, 0],
                    next: 0,
                    rows: &mut placements,
                    proxy: vec![],
                };
                tile.populate(x, z);
                let cell = v_origin(x - start, z);
                for &(tag, xf, _) in &tile.proxy {
                    if let Some(asset) = &silhouettes[tag as usize - 1] {
                        let first = scenery.positions.len() as u32;
                        let normal = glam::Mat3::from_mat4(xf).inverse().transpose();
                        let key = ((x - start) * 65 + (z + 32) as u32) as f32;
                        for ((p, n), uv) in
                            asset.positions.iter().zip(&asset.normals).zip(&asset.uv)
                        {
                            scenery
                                .positions
                                .push((cell + xf.transform_point3((*p).into())).into());
                            scenery
                                .normals
                                .push((normal * Vec3::from(*n)).normalize_or_zero().into());
                            scenery.uv.push([uv[0], key]);
                        }
                        scenery
                            .indices
                            .extend(asset.indices.iter().map(|&i| i + first));
                    }
                }
                if z.abs() < 2 {
                    continue;
                }
                for [a, b, c] in ground(x, z) {
                    let n = (b - a).cross(c - a).normalize().to_array();
                    let i = surface.positions.len() as u32;
                    for (p, uv) in [a, b, c].into_iter().zip([[0., 0.], [0., 1.], [1., 0.]]) {
                        let v = p + Vec3::new((x - start) as f32 * 32., -0.13, z as f32 * 32.);
                        surface.positions.push(v.into());
                        surface.normals.push(n);
                        surface.uv.push(uv);
                    }
                    surface.indices.extend([i, i + 1, i + 2]);
                }
            }
        }
        let heightfield = mesh(w, "Coast horizon land", surface);
        let distant_props = mesh(w, "Coast horizon silhouette geometry", scenery);
        for (name, m, material, transform) in [
            (
                "Coast horizon hills",
                heightfield,
                earth,
                Mat4::from_translation(Vec3::X * west),
            ),
            (
                "Coast horizon settlement and woodland",
                distant_props,
                distant_material,
                Mat4::from_translation(Vec3::X * west),
            ),
            (
                "Coast horizon water",
                cube,
                sea,
                model(
                    Vec3::new(west + length / 2., -1.80, 16.),
                    Vec3::new(length, 0.1, (2 * cfg.half_width_cells + 1) as f32 * 32.),
                ),
            ),
            (
                "Coast horizon quay",
                cube,
                road,
                model(
                    Vec3::new(west + length / 2., -0.90, 16.),
                    Vec3::new(length, 1.4, 32.),
                ),
            ),
        ] {
            w.spawn(Entity {
                name: name.into(),
                local: transform,
                instance: Some(Instance::new(m, Some(material))),
                components: [(crate::render::vsm::RECEIVER_ONLY.into(), true.into())].into(),
                ..Default::default()
            });
        }
    }
    Ok(())
}

fn v_origin(x: u32, z: i64) -> Vec3 {
    Vec3::new(x as f32 * 32., 0., z as f32 * 32.)
}

#[cfg(test)]
pub(super) fn check_tour_clearance(world: &World) -> Result<()> {
    use std::collections::BTreeMap;
    let bindings: Vec<RegionClusterBinding> = serde_json::from_value(
        world
            .first_raw_component(clusters::REGION_BINDINGS_SETTING)
            .unwrap()
            .1
            .clone(),
    )?;
    let mut bounds = BTreeMap::new();
    for b in bindings {
        if terrain_tag(b.tag) {
            continue;
        }
        let mesh = &world.entities[&b.mesh].mesh.as_ref().unwrap();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &p in &mesh.positions {
            lo = lo.min(Vec3::from(p));
            hi = hi.max(Vec3::from(p));
        }
        bounds.insert(b.tag, (lo, hi));
    }
    let mut tiles = BTreeMap::new();
    let mut nearest = f32::INFINITY;
    for frame in 0..=1440 {
        let eye = camera(frame as f32 / 1440.).eye();
        let (cx, cz) = ((eye.x / 32.).floor() as u32, (eye.z / 32.).floor() as i64);
        let floor = if cz == 0 {
            0.
        } else {
            tour_ground(eye.x, eye.z)
        };
        nearest = nearest.min(eye.y - floor);
        for x in cx.saturating_sub(1)..=cx + 1 {
            for z in cz - 1..=cz + 1 {
                let parts = tiles.entry((x, z)).or_insert_with(|| {
                    let mut rows = Vec::new();
                    let mut t = CoastCell {
                        cell: [0, 0],
                        next: 0,
                        rows: &mut rows,
                        proxy: vec![],
                    };
                    t.populate(x, z);
                    t.proxy
                });
                for &(tag, model, _) in parts.iter() {
                    let Some(&(lo, hi)) = bounds.get(&tag) else {
                        continue;
                    };
                    let eye_local = model.inverse().transform_point3(eye - v_origin(x, z));
                    let distance = model
                        .transform_vector3(eye_local - eye_local.clamp(lo, hi))
                        .length();
                    ensure!(
                        distance >= 0.38,
                        "camera {} touches coastal prototype {} at {eye:?}, d={distance}",
                        frame,
                        tag
                    );
                    nearest = nearest.min(distance);
                }
            }
        }
    }
    ensure!(nearest >= 0.38, "camera intersects shore");
    eprintln!("Windward route closest static mesh bound/terrain: {nearest:.3} m");
    Ok(())
}

pub(super) fn install(a: &mut super::super::assembly::Assembly) {
    use super::super::composition::SurfaceRoute;
    use crate::rdg::Shader;
    use crate::render::{self, Forward, Geometry, MotionSource, SurfaceBuffers};
    a.visibility.route(
        Arc::new(Forward::default()),
        SurfaceRoute {
            name: "Coastal district silhouettes",
            owns: |s, i| {
                i.material.is_some_and(|m| {
                    s.scene
                        .setting(FAR_DISTRICTS)
                        .and_then(|v| v["material"].as_u64())
                        == Some(m.0)
                })
            },
            draw: |g, t, s, i, _| {
                let cfg = s
                    .scene
                    .setting(FAR_DISTRICTS)
                    .context("missing far district setting")?;
                let eye = i.model.inverse().transform_point3(s.camera.eye());
                let length = cfg["length"].as_f64().context("missing district length")? as f32;
                let horizon = cfg["horizon"]
                    .as_f64()
                    .context("missing horizon distance")? as f32;
                if eye.x < -horizon || eye.x > length + horizon {
                    return Ok(());
                }
                let radius = cfg["radius"].as_f64().context("missing district radius")? as f32;
                let source = &s.scene.meshes[&i.mesh].mesh;
                let (vertices, faces) = s.scene.mesh_cache.rigid_streams(i.mesh, source, g);
                let surface = SurfaceBuffers::new(
                    vertices,
                    faces,
                    (source.indices.len() / 3).try_into()?,
                    i.model,
                );
                let material = t.material(s, i, i.model)?;
                let history = s.surface_history(i)?;
                let motion = history
                    .as_ref()
                    .and_then(|h| h.previous_model)
                    .map_or(MotionSource::Unavailable, |prev| {
                        MotionSource::rigid(i.model, prev)
                    });
                let item = t.register_scene(
                    s,
                    i,
                    material,
                    Geometry {
                        vertices: surface.vertex_address(),
                        indices: faces,
                        clusters: None,
                        pages: None,
                    },
                    history.map(|h| (h, motion)),
                )?;
                render::raster_surface(
                    g,
                    t,
                    s,
                    &surface,
                    item,
                    Shader::Mesh(
                        render::spirv!("district.mesh"),
                        render::spirv!("visibility.frag"),
                    ),
                    bytemuck::cast_slice(&[eye.x, eye.z, radius]),
                );
                Ok(())
            },
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizon_pages_share_the_same_coastal_surface() {
        let unit = cell_mesh();
        for (x, z) in [(0, -16), (18, 2), (200, -4), (383, 16)] {
            let tris = ground(x, z);
            for tri in tris {
                let m = triangle_frame(tri);
                for (p, target) in unit.positions.iter().zip(tri) {
                    assert!(m.transform_point3((*p).into()).abs_diff_eq(target, 0.0001));
                }
                let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
                let local_normal = glam::Mat3::from_mat4(m).inverse().transpose() * Vec3::Y;
                assert!(local_normal.normalize().abs_diff_eq(n, 0.0001));
            }
            let east = ground(x + 1, z);
            assert_eq!(tris[0][2].y, east[0][0].y);
            assert_eq!(tris[1][0].y, east[0][1].y);
        }
    }

    #[test]
    fn harbor_landmarks_have_detailed_pages_and_stable_cell_proxies() -> Result<()> {
        let cfg: Settings =
            serde_json::from_str(include_str!("../../../config/windward-reach.json"))?;
        let mut counts = [0usize; Form::Scrub as usize + 1];
        let mut placements = Vec::new();
        let mut coarse = 0;
        let mut total_rows = 0;
        for x in 0..cfg.length_cells {
            for z in -cfg.half_width_cells..=cfg.half_width_cells {
                placements.clear();
                let cell = [cfg.origin[0] + i64::from(x), cfg.origin[1] + z];
                let mut tile = CoastCell {
                    cell,
                    next: 0,
                    rows: &mut placements,
                    proxy: vec![],
                };
                tile.populate(x, z);
                for (tag, xf, key) in tile.proxy {
                    let key = key.expect("static landmark needs a persistent identity");
                    let row = &placements[key as usize];
                    let expected = Placement::in_cell(key, (tag - 1) as u32, cell, xf);
                    assert_eq!(bytemuck::bytes_of(row), bytemuck::bytes_of(&expected));
                    coarse += 1;
                    counts[(tag - 1) as usize] += 1;
                }
                assert!(placements.len() < 128);
                total_rows += placements.len();
            }
        }
        assert!(counts[Form::FisherHouse as usize] > 400);
        assert!(counts[Form::PineWood as usize] + counts[Form::BanyanWood as usize] > 10_000);
        assert!(counts[Form::Sloop as usize] > 100);
        eprintln!(
            "Windward static census: cells={} rows={} coarse={} form_counts={counts:?}",
            u64::from(cfg.length_cells) * (2 * cfg.half_width_cells + 1) as u64,
            total_rows,
            coarse
        );
        Ok(())
    }
}

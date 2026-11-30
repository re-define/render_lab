use super::planting::Planting;
use super::{BLOCK, architecture::Building};
use crate::{assets::primitives, scene::Mesh};
use glam::Vec3;

// Per-vertex surface tags consumed by city.comp. The second UV component is a stable palette seed.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Surface {
    Road,
    Walk,
    Glass,
    Brick,
    Stone,
    Roof,
    Metal,
    Turf,
    Awning = 10,
    Wood,
    Lamp,
    Sky,
    Trim,
    Hills,
    Reveal,
    Brass,
    Pane,
    Enamel,
}

pub(super) struct Primitives {
    cube: Mesh,
}
impl Primitives {
    pub fn new() -> Self {
        Self {
            cube: primitives::cube(),
        }
    }
}

pub(super) struct Builder<'a> {
    pub(super) mesh: Mesh,
    buildings: Vec<Building>,
    parts: &'a Primitives,
}
impl<'a> Builder<'a> {
    pub(super) fn new(parts: &'a Primitives) -> Self {
        Self {
            parts,
            buildings: vec![],
            mesh: Mesh {
                positions: vec![],
                indices: vec![],
                normals: vec![],
                uv: vec![],
                joints: vec![],
                weights: vec![],
            },
        }
    }
    pub(super) fn slab(&mut self, at: Vec3, size: [f32; 3], kind: Surface, seed: f32) {
        let base = self.mesh.positions.len() as u32;
        let src = &self.parts.cube;
        for (&p, &n) in src.positions.iter().zip(&src.normals) {
            self.mesh
                .positions
                .push((at + Vec3::from(p) * Vec3::from(size)).to_array());
            self.mesh.normals.push(n);
            self.mesh.uv.push([kind as u8 as f32, seed]);
        }
        self.mesh
            .indices
            .extend(src.indices.iter().map(|i| base + i));
    }
    fn bench(&mut self, at: Vec3) {
        for z in [-0.21, -0.07, 0.07, 0.21] {
            self.slab(
                at + Vec3::new(0., 0.50, z),
                [2.18, 0.085, 0.115],
                Surface::Wood,
                0.4,
            );
        }
        for y in [0.73, 0.89] {
            self.slab(
                at + Vec3::new(0., y, 0.25),
                [2.18, 0.13, 0.068],
                Surface::Wood,
                0.4,
            );
        }
        for x in [-0.82, 0.82] {
            let p = at + Vec3::X * x;
            self.tube(
                p + Vec3::new(0., 0.04, -0.19),
                p + Vec3::new(0., 0.52, -0.16),
                0.045,
                0.032,
                8,
                Surface::Metal,
            );
            self.tube(
                p + Vec3::new(0., 0.04, 0.17),
                p + Vec3::new(0., 0.97, 0.28),
                0.045,
                0.035,
                8,
                Surface::Metal,
            );
            self.tube(
                p + Vec3::new(0., 0.67, -0.19),
                p + Vec3::new(0., 0.73, 0.23),
                0.023,
                0.023,
                8,
                Surface::Brass,
            );
        }
    }
    fn lantern(&mut self, at: Vec3) {
        let p = |x, y| at + Vec3::new(x, y, 0.);
        for (a, b, ra, rb) in [
            (0., 0.18, 0.25, 0.25),
            (0.18, 0.56, 0.19, 0.115),
            (0.56, 4.92, 0.097, 0.062),
            (4.92, 5.16, 0.087, 0.064),
        ] {
            self.tube(p(0., a), p(0., b), ra, rb, 12, Surface::Metal);
        }
        for (a, b) in [
            (p(0., 4.89), p(-0.27, 5.18)),
            (p(-0.27, 5.18), p(-0.77, 5.37)),
            (p(-0.77, 5.37), p(-1.10, 5.32)),
        ] {
            self.tube(a, b, 0.046, 0.04, 10, Surface::Metal);
        }
        self.tube(
            p(-1.10, 5.17),
            p(-1.10, 5.31),
            0.29,
            0.09,
            16,
            Surface::Metal,
        );
        self.tube(
            p(-1.10, 5.07),
            p(-1.10, 5.17),
            0.19,
            0.27,
            16,
            Surface::Lamp,
        );
    }
    fn building(&mut self, p: Vec3, width: f32, depth: f32, h: f32, kind: Surface, seed: f32) {
        self.buildings.push(Building {
            base: p.to_array(),
            width,
            depth,
            height: h,
            kind: kind as u8,
        });
        self.envelope(p, width, depth, h, kind, seed);
        let body_lo = 0.21;
        let body_hi = (h - 0.08).max(body_lo + 0.2);
        self.slab(
            p + Vec3::Y * ((body_lo + body_hi) * 0.5),
            [width, body_hi - body_lo, depth],
            kind,
            seed,
        );
        if h > 34. {
            let crown_lo = h + 0.19;
            let crown = 0.19 * h + 1.81;
            self.slab(
                p + Vec3::Y * (crown_lo + crown * 0.5),
                [width * 0.76, crown, depth * 0.78],
                kind,
                seed,
            );
            self.slab(
                p + Vec3::Y * (crown_lo + crown + 0.17),
                [width * 0.79, 0.34, depth * 0.81],
                Surface::Trim,
                seed,
            );
        } else {
            self.slab(
                p + Vec3::new(width * 0.22, h + 0.94, -depth * 0.12),
                [width * 0.24, 1.5, depth * 0.22],
                Surface::Roof,
                seed,
            );
            if matches!(kind, Surface::Brick) {
                for storey in 1..(h as i32 / 6) {
                    let ledge_y = 3.62 + (storey * 2) as f32 * 2.95 + 1.35;
                    if ledge_y < h - 0.8 {
                        self.slab(
                            p + Vec3::new(0., ledge_y, depth * 0.5),
                            [width * 0.62, 0.24, 1.32],
                            Surface::Trim,
                            seed,
                        );
                    }
                }
            }
        }
        // Projecting shop canopies along two sides, kept clear of corners and stringcourses.
        for (offset, size) in [
            (Vec3::new(0., 3.24, depth * 0.5), [width * 0.76, 0.24, 1.75]),
            (
                Vec3::new(-width * 0.5, 3.24, 0.),
                [1.55, 0.24, depth * 0.76],
            ),
        ] {
            self.slab(p + offset, size, Surface::Awning, seed);
        }
    }
}
fn hash(col: i32, row: i32, salt: u32) -> f32 {
    let mut n = (col as u32).wrapping_mul(0x8da6b343)
        ^ (row as u32).wrapping_mul(0xd8163841)
        ^ salt.wrapping_mul(0xcb1ab31f);
    n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
    n ^= n >> 15;
    (n >> 8) as f32 / 16777216.
}
fn green(col: i32, row: i32) -> bool {
    matches!((col, row), (1, 1) | (-1, -2) | (0, -1) | (-3, 2) | (2, -4))
        || hash(col, row, 711) < 0.055
}
pub(super) fn build(
    parts: &Primitives,
    col: i32,
    row: i32,
    planting: &mut Planting,
) -> (Mesh, Vec<Building>) {
    let mut b = Builder::new(parts);
    let c = Vec3::new((col as f32 + 0.5) * BLOCK, 0., (row as f32 + 0.5) * BLOCK);
    let rand = |n| hash(col, row, n);
    b.slab(
        c + Vec3::Y * 0.10,
        [37.6, 0.20, 37.6],
        Surface::Walk,
        rand(12),
    );
    for n in 0..4 {
        let side = if n < 2 { -1. } else { 1. };
        for j in 0..16 {
            let along = (j as f32 - 7.5) * 2.32;
            let (offset, size) = if n % 2 == 0 {
                ([18.71 * side, 0.138, along], [0.23, 0.25, 2.302])
            } else {
                ([along, 0.138, 18.71 * side], [2.302, 0.25, 0.23])
            };
            b.slab(c + Vec3::from(offset), size, Surface::Trim, rand(j + 80));
        }
    }
    // Keep the walking lane between verge and shop frontage clear.
    for (i, (x, z, long)) in [
        (-17.1, 0., true),
        (0., -17.1, false),
        (17.1, 0., true),
        (0., 17.1, false),
    ]
    .into_iter()
    .enumerate()
    {
        let bed = c + Vec3::new(x, 0.265, z);
        b.slab(
            bed,
            if long {
                [1.9, 0.12, 25.]
            } else {
                [25., 0.12, 1.9]
            },
            Surface::Turf,
            rand(i as u32),
        );
        planting.verge(bed, long, rand(631 + i as u32));
        for (j, d) in [-8.8, 8.8].into_iter().enumerate() {
            let seed = rand(31 + i as u32 * 2 + j as u32);
            planting.tree(
                bed + if long { Vec3::Z * d } else { Vec3::X * d },
                4.7 + 1.8 * seed,
                seed,
            );
        }
    }
    b.bench(c + Vec3::new(0., 0.2, 15.7));
    b.lantern(c + Vec3::new(-17.65, 0.2, -15.));
    if green(col, row) {
        for n in 0..4 {
            let at = c + Vec3::new(
                if n % 2 == 0 { -7. } else { 7. },
                0.25,
                if n < 2 { -7. } else { 7. },
            );
            b.slab(at, [11.3, 0.16, 11.3], Surface::Turf, rand(60 + n));
            planting.lawn(at, rand(96 + n));
            planting.tree(at, 7. + 2.2 * rand(12 + n), rand(77 + n));
            b.bench(at + Vec3::new(0., 0., 5.9));
        }
    } else {
        let core =
            ((c.x + 67.).powi(2) / 125f32.powi(2) + (c.z + 47.).powi(2) / 110f32.powi(2)).min(16.);
        let height_factor = (-core * 0.95).exp();
        if (col, row) == (-2, -2) {
            b.building(c, 21., 21., 48., Surface::Stone, 0.87);
        } else if height_factor > 0.26 && rand(92) > 0.41 {
            let h = 24. + height_factor * (48. + 64. * rand(110));
            let w = if rand(58) > 0.65 { 27. } else { 21. };
            let d = if rand(59) > 0.65 { 27. } else { 21. };
            b.building(c, w, d, h, Surface::Glass, rand(66));
        } else {
            for n in 0..4 {
                let seed = rand(140 + n);
                let kind = if height_factor + seed * 0.48 > 0.71 {
                    Surface::Glass
                } else if (col >= 0 && row >= 0) || seed < 0.48 {
                    Surface::Brick
                } else {
                    Surface::Stone
                };
                let at = c + Vec3::new(
                    if n % 2 == 0 { -7.5 } else { 7.5 },
                    0.,
                    if n < 2 { -7.5 } else { 7.5 },
                );
                let h =
                    6.8 + (seed * 5.).floor() * 2.95 + height_factor * (9. + 38. * rand(n + 10));
                b.building(at, 12., 12., h, kind, seed);
            }
        }
    }
    if (col, row) == (-2, -2) {
        // A stepped limestone lantern and copper spire give the business district a distinct skyline.
        b.slab(c + Vec3::Y * 57., [16., 114., 16.], Surface::Stone, 0.87);
        for tier in 0..4 {
            let width = 14. - tier as f32 * 2.7;
            b.slab(
                c + Vec3::Y * (117. + tier as f32 * 6.),
                [width, 6., width],
                Surface::Trim,
                0.9,
            );
        }
        b.slab(c + Vec3::Y * 142., [0.56, 13., 0.56], Surface::Metal, 0.);
    }
    if (col, row) == (-1, -2) || (col, row) == (1, 1) {
        // An open market pavilion straddles the central path between the planted quadrants.
        for x in [-4.8, 4.8] {
            for z in [-2.5, 2.5] {
                b.slab(
                    c + Vec3::new(x, 1.8, z),
                    [0.22, 3.4, 0.22],
                    Surface::Wood,
                    0.,
                );
            }
        }
        for i in 0..12 {
            b.slab(
                c + Vec3::new(i as f32 * 0.92 - 5., 3.55, 0.),
                [0.23, 0.23, 6.2],
                Surface::Wood,
                0.,
            );
        }
        for z in [-2.55, 2.55] {
            b.slab(
                c + Vec3::new(0., 3.37, z),
                [11., 0.27, 0.18],
                Surface::Wood,
                0.,
            );
        }
    }
    (b.mesh, b.buildings)
}
pub(super) fn surroundings(parts: &Primitives) -> [Mesh; 2] {
    let mut b = Builder::new(parts);
    b.slab(
        Vec3::new(0., -0.17, 0.),
        [2500., 0.30, 2500.],
        Surface::Road,
        0.,
    );
    let mut sky = Builder::new(parts);
    sky.slab(Vec3::ZERO, [3600., 3600., 3600.], Surface::Sky, 0.);
    [b.mesh, sky.mesh]
}

// All tiles sample the same continuous height field, including samples just outside their border.
fn terrain_height(x: f32, z: f32) -> f32 {
    let e = ((x.abs().max(z.abs()) - 335.) / 390.).clamp(0., 1.);
    let rise = e * e * (3. - 2. * e);
    let ridge = |v: f32| 1. - v.sin().abs();
    let warp = 44. * (z * 0.007 + x * 0.0028).sin() + 31. * (x * 0.0063 - z * 0.0032).cos();
    let a = x + warp;
    let b = z + warp * 0.62;
    let mass = 57. + 47. * (a * 0.0059 + b * 0.0067).sin() + 31. * (b * 0.0097 - a * 0.0046).cos();
    let outcrop = 36. * ridge(a * 0.0087 - b * 0.013).powi(2)
        + 12. * ridge(a * 0.029 + b * 0.021)
        + 4. * (a * 0.076 - b * 0.038).sin()
        + 2.6 * (a * 0.084 + b * 0.091).cos();
    -3. + rise * (mass + outcrop)
}
pub(super) fn terrain(parts: &Primitives, col: i32, row: i32) -> Mesh {
    const STEPS: u32 = 48;
    let mut b = Builder::new(parts);
    let step = 400. / STEPS as f32;
    for j in 0..=STEPS {
        for i in 0..=STEPS {
            let x = (col * STEPS as i32 + i as i32) as f32 * step;
            let z = (row * STEPS as i32 + j as i32) as f32 * step;
            let y = terrain_height(x, z);
            let n = Vec3::new(
                terrain_height(x - 1., z) - terrain_height(x + 1., z),
                2.,
                terrain_height(x, z - 1.) - terrain_height(x, z + 1.),
            )
            .normalize();
            b.mesh.positions.push([x, y, z]);
            b.mesh.normals.push(n.to_array());
            b.mesh.uv.push([Surface::Hills as u8 as f32, 0.]);
            if i < STEPS && j < STEPS {
                let a = j * (STEPS + 1) + i;
                b.mesh.indices.extend([
                    a,
                    a + STEPS + 1,
                    a + 1,
                    a + 1,
                    a + STEPS + 1,
                    a + STEPS + 2,
                ]);
            }
        }
    }
    // Skirts close the space between adjacent tiles when they choose different cuts.
    for i in 0..STEPS {
        for (a, c) in [
            (i + 1, i),
            (STEPS * (STEPS + 1) + i, STEPS * (STEPS + 1) + i + 1),
            ((STEPS + 1) * i, (STEPS + 1) * (i + 1)),
            ((STEPS + 1) * (i + 1) + STEPS, (STEPS + 1) * i + STEPS),
        ] {
            let a = Vec3::from(b.mesh.positions[a as usize]);
            let c = Vec3::from(b.mesh.positions[c as usize]);
            b.quad(
                [a, c, c - Vec3::Y * 10., a - Vec3::Y * 10.],
                Surface::Hills,
                0.,
            );
        }
    }
    b.mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adjacent_terrain_tiles_share_their_border_geometry_and_normals() {
        let parts = Primitives::new();
        let a = terrain(&parts, 1, 2);
        let b = terrain(&parts, 2, 2);
        for j in 0..=48 {
            let last = j * 49 + 48;
            let first = j * 49;
            assert_eq!(a.positions[last], b.positions[first]);
            assert_eq!(a.normals[last], b.normals[first]);
        }
    }

    #[test]
    fn city_blocks_keep_facades_clear_of_the_pedestrian_lanes() {
        let parts = Primitives::new();
        let half = super::super::BLOCKS_PER_SIDE / 2;
        let mut planting = Planting::default();
        let mut parks = 0;
        for row in -half..half {
            for col in -half..half {
                let (mesh, _) = build(&parts, col, row, &mut planting);
                let cx = (col as f32 + 0.5) * BLOCK;
                let cz = (row as f32 + 0.5) * BLOCK;
                parks += usize::from(green(col, row));
                for (p, uv) in mesh.positions.iter().zip(mesh.uv.iter()) {
                    let tag = uv[0] as u8;

                    if [Surface::Stone, Surface::Glass, Surface::Brick]
                        .iter()
                        .any(|k| *k as u8 == tag)
                    {
                        assert!((p[0] - cx).abs() <= 13.5 && (p[2] - cz).abs() <= 13.5);
                    }
                }
            }
        }
        assert_eq!(
            planting.trees.len(),
            (half * 2).pow(2) as usize * 8 + 4 * parks
        );
    }

    #[test]
    fn building_bays_align_with_three_metre_procedural_facade_grid() {
        let parts = Primitives::new();
        let half = super::super::BLOCKS_PER_SIDE / 2;
        let mut planting = Planting::default();
        let mut bays = Vec::new();
        for row in -half..half {
            for col in -half..half {
                let (_, buildings) = build(&parts, col, row, &mut planting);
                for building in &buildings {
                    bays.clear();
                    building.bays(&mut bays);
                    for bay in &bays {
                        let pitch = bay.model.x_axis.truncate().length();
                        assert!((pitch - 3.).abs() < 1e-4);
                        let n = bay.model.z_axis.truncate();
                        let p = bay.model.w_axis.truncate();
                        let u = if n.x.abs() > 0.5 {
                            -n.x.signum() * p.z
                        } else {
                            n.z.signum() * p.x
                        };
                        let phase = ((u + 1.5) / 3.).rem_euclid(1.);
                        assert!((phase - 0.5).abs() < 1e-4);
                    }
                }
            }
        }
    }
}

use super::*;

// UV.x selects a physical paint/wood/stone entry, so each landmark is a single cluster instance.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Finish {
    Plaster,
    Timber,
    Tile,
    Slate,
    SeaGreen,
    Glass,
    Canvas,
    Ochre,
    Brick,
    Iron,
    Fish,
    Pine,
}
use Finish::*;
const COLORS: [[f32; 3]; 12] = [
    [0.83, 0.74, 0.54],
    [0.21, 0.105, 0.056],
    [0.53, 0.155, 0.071],
    [0.105, 0.145, 0.18],
    [0.15, 0.37, 0.33],
    [0.045, 0.12, 0.17],
    [0.93, 0.82, 0.57],
    [0.87, 0.44, 0.12],
    [0.51, 0.245, 0.14],
    [0.10, 0.12, 0.125],
    [0.45, 0.63, 0.69],
    [0.11, 0.22, 0.13],
];
pub(crate) fn palette(w: &mut World) -> Id {
    let entries = COLORS
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            (
                i,
                c,
                if i == Glass as usize { 0.2 } else { 0.72 },
                if i == Iron as usize { 0.55 } else { 0. },
            )
        })
        .collect::<Vec<_>>();
    primitives::spawn_surface_palette(w, "Windward harbor surfaces", COLORS.len(), &entries)
}
pub(crate) struct Builder(pub Mesh);
impl Builder {
    pub fn new() -> Self {
        Self(Mesh {
            positions: vec![],
            normals: vec![],
            indices: vec![],
            uv: vec![],
            joints: vec![],
            weights: vec![],
        })
    }
    pub(crate) fn polygon(&mut self, p: &[Vec3], f: Finish) {
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let first = self.0.positions.len() as u32;
        for &v in p {
            self.0.positions.push(v.into());
            self.0.normals.push(normal.into());
            self.0.uv.push([f as usize as f32, 0.]);
        }
        for i in 1..p.len() - 1 {
            self.0
                .indices
                .extend([first, first + i as u32, first + i as u32 + 1]);
        }
    }
    pub(crate) fn block(&mut self, at: Vec3, size: Vec3, f: Finish) {
        self.oriented(at, size, Quat::IDENTITY, f);
    }
    pub(crate) fn oriented(&mut self, at: Vec3, size: Vec3, r: Quat, f: Finish) {
        for (n, a, b) in [
            (Vec3::X, Vec3::Y, Vec3::Z),
            (-Vec3::X, Vec3::Y, -Vec3::Z),
            (Vec3::Y, Vec3::Z, Vec3::X),
            (-Vec3::Y, Vec3::Z, -Vec3::X),
            (Vec3::Z, Vec3::X, Vec3::Y),
            (-Vec3::Z, -Vec3::X, Vec3::Y),
        ] {
            self.polygon(
                &[n - a - b, n + a - b, n + a + b, n - a + b].map(|p| at + r * (size * 0.5 * p)),
                f,
            );
        }
    }
    pub(crate) fn beam(&mut self, a: Vec3, b: Vec3, w: f32, f: Finish) {
        self.oriented(
            (a + b) * 0.5,
            Vec3::new(w, (b - a).length(), w),
            Quat::from_rotation_arc(Vec3::Y, (b - a).normalize()),
            f,
        );
    }
    pub(crate) fn roof(&mut self, x: f32, z: f32, y: f32, h: f32, f: Finish) {
        for s in [-1., 1.] {
            let pts = [
                Vec3::new(-x, y, s * z),
                Vec3::new(x, y, s * z),
                Vec3::new(x, y + h, 0.),
                Vec3::new(-x, y + h, 0.),
            ];
            if s > 0. {
                self.polygon(&pts, f)
            } else {
                self.polygon(&[pts[3], pts[2], pts[1], pts[0]], f)
            };
            self.beam(pts[0], pts[1], 0.18, Timber);
        }
        for s in [-1., 1.] {
            let pts = [
                Vec3::new(x * s, y, -z),
                Vec3::new(x * s, y + h, 0.),
                Vec3::new(x * s, y, z),
            ];
            if s > 0. {
                self.polygon(&pts, Plaster)
            } else {
                self.polygon(&[pts[2], pts[1], pts[0]], Plaster)
            };
        }
    }
}
fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}
pub(crate) fn house(loft: bool) -> Mesh {
    let mut b = Builder::new();
    let (x, z, y) = if loft {
        (5.6, 3.5, 5.0)
    } else {
        (3.9, 3.1, 3.8)
    };
    // Anchor the walls in the sloped shore even on the downhill side of a terrace.
    b.block(
        v(0., -2.55, 0.),
        v(x * 2. + 0.36, 6.65, z * 2. + 0.36),
        Slate,
    );
    b.block(
        v(0., (y + 0.65) / 2., 0.),
        v(2. * x, y - 0.65, z * 2.),
        if loft { Brick } else { Plaster },
    );
    b.roof(x + 0.49, z + 0.43, y, 2.5, if loft { Slate } else { Tile });
    for k in 0..=5 {
        let t = k as f32 / 6.;
        for sign in [-1., 1.] {
            b.block(
                v(0., y + 0.08 + 2.5 * t, (z + 0.43) * (1. - t) * sign),
                v(2. * x + 0.98, 0.09, 0.12),
                if loft { SeaGreen } else { Brick },
            );
        }
    }
    b.block(v(x * 0.53, y + 2.0, -0.55), v(0.9, 2.0, 0.84), Brick);
    b.block(v(x * 0.53, y + 3.04, -0.55), v(1.15, 0.22, 1.05), Plaster);
    for sign in [-1., 1.] {
        for k in [-1., 0., 1.] {
            let pos = k * x * 0.65;
            let yy = if loft { 3.48 } else { 2.33 };
            b.block(v(pos, yy, sign * (z + 0.035)), v(1.14, 1.4, 0.12), Glass);
            b.block(v(pos, yy, sign * (z + 0.12)), v(0.09, 1.45, 0.1), Canvas);
            b.block(v(pos, yy, sign * (z + 0.12)), v(1.24, 0.10, 0.1), Canvas);
            for i in [-1., 1.] {
                b.block(
                    v(pos + i * 0.78, yy, sign * (z + 0.095)),
                    v(0.37, 1.53, 0.14),
                    SeaGreen,
                );
            }
            b.block(
                v(pos, yy - 0.77, sign * (z + 0.16)),
                v(1.55, 0.14, 0.35),
                Timber,
            );
        }
        for i in [-1., 1.] {
            b.block(v(x * i, y / 2., sign * z), v(0.21, y, 0.22), Timber);
        }
        b.block(
            v(0., y - 0.25, sign * z),
            v(2. * x + 0.1, 0.22, 0.22),
            Timber,
        );
    }
    b.block(v(-x - 0.065, 1.18, 0.), v(0.15, 2.36, 1.34), SeaGreen);
    if loft {
        b.block(v(0., 1.8, z + 0.7), v(8.2, 0.20, 1.5), Timber);
        for i in -3..=3 {
            b.block(
                v(i as f32 * 1.28, 2.2, z + 1.42),
                v(0.11, 0.87, 0.11),
                Timber,
            );
        }
        b.block(v(0., 2.63, z + 1.42), v(8.2, 0.14, 0.14), Timber);
    }
    b.0
}
pub(crate) fn jetty() -> Mesh {
    let mut b = Builder::new();
    for i in -8..=8 {
        b.block(v(0., 0., i as f32 * 0.74), v(4.4, 0.25, 0.73), Timber);
    }
    for x in [-1.85, 1.85] {
        for z in [-5.9, 0., 5.9] {
            b.block(v(x, -1.25, z), v(0.35, 4.9, 0.35), Timber);
            b.block(v(x, 1.22, z), v(0.39, 0.14, 0.39), Canvas);
        }
    }
    b.block(v(0.56, 0.66, -3.1), v(1.5, 1.05, 1.2), Ochre);
    b.block(v(-0.6, 0.53, -1.9), v(1.1, 0.8, 1.14), SeaGreen);
    b.0
}
pub(crate) fn sloop() -> Mesh {
    let mut b = Builder::new();
    let stations = [
        (-4.9, 0.12, 0.24),
        (-3.15, 1.13, 0.10),
        (0., 1.5, 0.02),
        (3.25, 1.23, 0.1),
        (4.9, 0.68, 0.20),
    ];
    for pair in stations.windows(2) {
        let [(x, a, y), (u, c, h)] = [pair[0], pair[1]];
        for s in [-1., 1.] {
            let q = [
                v(x, y - 0.43, s * a * 0.55),
                v(u, h - 0.43, s * c * 0.55),
                v(u, h + 0.75, s * c),
                v(x, y + 0.75, s * a),
            ];
            if s > 0. {
                b.polygon(&q, SeaGreen)
            } else {
                b.polygon(&[q[3], q[2], q[1], q[0]], SeaGreen)
            };
            b.beam(q[2], q[3], 0.14, Canvas);
        }
        b.polygon(
            &[
                v(x, y + 0.72, -a),
                v(x, y + 0.72, a),
                v(u, h + 0.72, c),
                v(u, h + 0.72, -c),
            ],
            Timber,
        );
    }
    let mast = v(-1., 8.6, 0.);
    b.beam(v(-1., 0.5, 0.), mast, 0.15, Timber);
    for (sail, finish) in [
        (
            [v(-0.84, 8.0, 0.), v(-0.84, 1.65, 0.), v(3.75, 2.35, 0.65)],
            Canvas,
        ),
        (
            [v(-1.26, 6.8, 0.), v(-4.5, 1.30, 0.), v(-1.53, 1.8, 0.34)],
            Ochre,
        ),
    ] {
        b.polygon(&sail, finish);
        b.polygon(&[sail[2], sail[1], sail[0]], finish);
    }
    for p in [v(-4.8, 1.0, 0.), v(3.6, 0.92, 1.2), v(3.6, 0.92, -1.2)] {
        b.beam(p, mast, 0.045, Timber);
    }
    b.block(v(1.9, 1.07, 0.), v(1.95, 0.48, 1.65), Plaster);
    b.0
}
pub(crate) fn crane() -> Mesh {
    let mut b = Builder::new();
    b.block(v(0., 0.2, 0.), v(2.6, 0.4, 2.5), Slate);
    for x in [-0.74, 0.74] {
        b.beam(v(x, 0.3, 0.), v(x, 6.8, 0.), 0.34, Timber);
        b.beam(v(x, 2.0, 0.), v(x, 6.3, 4.2), 0.26, Timber);
        b.beam(v(x, 6.8, 0.), v(x, 6.45, 4.8), 0.30, Timber);
    }
    b.beam(v(0., 6.48, 4.4), v(0., 2.4, 4.4), 0.08, Iron);
    b.block(v(0., 1.86, 4.4), v(1.6, 1.1, 1.4), Ochre);
    b.0
}
pub(crate) fn market() -> Mesh {
    let mut b = Builder::new();
    for x in [-2.4, 2.4] {
        for z in [-1.15, 1.15] {
            b.block(v(x, 1.35, z), v(0.14, 2.7, 0.14), Timber);
        }
    }
    b.block(v(0., 1.05, 0.), v(4.9, 0.24, 2.15), Timber);
    for i in 0..10 {
        let x = -2.6 + i as f32 * 0.56;
        let color = if i % 2 == 0 { Canvas } else { Tile };
        for z in [-1., 1.] {
            b.oriented(
                v(x, 2.85, 0.8 * z),
                v(0.561, 0.12, 1.71),
                Quat::from_rotation_x(z * 0.21),
                color,
            );
            b.block(v(x, 2.53, 1.6 * z), v(0.56, 0.35, 0.07), color);
        }
    }
    for i in -2..=2 {
        b.block(
            v(i as f32 * 0.91, 1.29, -0.45),
            v(0.79, 0.33, 0.72),
            if i % 2 == 0 { Ochre } else { SeaGreen },
        );
        b.block(
            v(i as f32 * 0.91, 1.36, 0.42),
            v(0.82, 0.38, 0.56),
            if i % 2 == 0 { Fish } else { Brick },
        );
    }
    b.0
}
pub(crate) fn bell_tower() -> Mesh {
    let mut b = Builder::new();
    b.block(v(0., -0.2, 0.), v(4.6, 2., 4.6), Slate);
    b.block(v(0., 5.15, 0.), v(3.8, 9.9, 3.8), Plaster);
    for i in [-1., 1.] {
        for j in [-1., 1.] {
            b.block(v(1.64 * i, 11.12, 1.64 * j), v(0.48, 2.5, 0.48), Brick);
        }
    }
    b.block(v(0., 9.92, 0.), v(4.3, 0.38, 4.3), Timber);
    b.block(v(0., 11.40, 0.), v(1.48, 1.52, 1.48), Ochre);
    for r in 0..4 {
        let a = std::f32::consts::FRAC_PI_2 * r as f32;
        let rotation = Quat::from_rotation_y(a);
        b.polygon(
            &[
                rotation * v(-2.45, 12.32, 2.45),
                rotation * v(2.45, 12.32, 2.45),
                v(0., 16.5, 0.),
            ],
            Slate,
        );
    }
    b.0
}

/// A narrow row of piled shipping cases, fish racks, rope drums and a pennant pole.
pub(crate) fn goods() -> Mesh {
    let mut b = Builder::new();
    for i in 0..5 {
        let x = i as f32 * 1.41 - 2.6;
        let h = 0.72 + 0.21 * (i % 2) as f32;
        let layers = if i == 2 {
            3
        } else if i % 2 == 0 {
            2
        } else {
            1
        };
        for j in 0..layers {
            let y = (j as f32 + 0.5) * h;
            b.block(
                v(x, y, 0.),
                v(1.32, h, 1.14),
                if (i + j) % 3 == 0 { SeaGreen } else { Timber },
            );
            for d in [-0.45, 0.45] {
                b.block(v(x + d, y, 0.), v(0.10, h + 0.045, 1.18), Ochre);
            }
        }
    }
    b.block(v(4.7, 1.9, 0.), v(0.14, 3.8, 0.14), Timber);
    for sign in [-1., 1.] {
        let tri = [v(4.7, 3.70, 0.), v(4.7, 3.08, 0.), v(6.45, 3.43, 0.13)];
        if sign > 0. {
            b.polygon(&tri, Ochre)
        } else {
            b.polygon(&[tri[2], tri[1], tri[0]], Ochre)
        };
    }
    b.0
}

/// Quarry-stone lane with retaining walls and planted gaps between cottages.
pub(crate) fn courtyard() -> Mesh {
    let mut b = Builder::new();
    b.block(v(0., -0.17, 0.), v(31.92, 0.64, 4.8), Brick);
    for i in 0..=15 {
        b.block(
            v(i as f32 * 2.0 - 15.0, 0.14, 0.),
            v(1.965, 0.12, 4.55),
            if i % 4 == 0 { Brick } else { Timber },
        );
    }
    for i in 0..5 {
        let x = i as f32 * 6.5 - 13.;
        b.block(v(x, 0.39, 2.34), v(3.3, 0.49, 0.48), Slate);
        b.block(v(x, 0.68, 2.34), v(3.52, 0.12, 0.61), Plaster);
    }
    b.0
}
pub(crate) fn scrub() -> Mesh {
    let mut b = Builder::new();
    for i in 0..24u32 {
        let h = hash(i, 3, 27);
        let x = (unit(h) - 0.5) * 8.;
        let z = (unit(h.rotate_left(13)) - 0.5) * 5.;
        let s = 0.22 + unit(h.rotate_left(8)) * 0.65;
        let c = v(x, 0.38 * s, z);
        let ring = [
            c + v(s, 0., 0.),
            c + v(0., 0., -s * 0.75),
            c - v(s, 0., 0.),
            c + v(0., 0., s * 0.75),
        ];
        let f = if i % 6 == 0 {
            Slate
        } else if i % 5 == 0 {
            Ochre
        } else {
            Pine
        };
        for j in 0..4 {
            b.polygon(
                &[ring[j], ring[(j + 1) % 4], c + v(-0.1 * s, s * 0.77, 0.)],
                f,
            );
            b.polygon(&[ring[(j + 1) % 4], ring[j], c - v(0., s * 0.43, 0.)], f);
        }
    }
    b.0
}

/// Each distant landmark uses the origin and measured extents of the detailed prototype.
/// Two low crowns / trunk preserve the stepped silhouettes and open space below wind-bent trees.
pub(crate) fn distant_assets(w: &World, bindings: &[(Id, Id)]) -> Vec<Option<Mesh>> {
    bindings
        .iter()
        .enumerate()
        .map(|(i, &(id, _))| {
            let geo = w.entities[&id].mesh.as_ref()?;
            let mut bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for &p in &geo.positions {
                let p = Vec3::from(p);
                bounds = (bounds.0.min(p), bounds.1.max(p));
            }
            let (lo, hi) = bounds;
            let (c, s) = ((lo + hi) / 2., hi - lo);
            let mut b = Builder::new();
            let is = |f: Form| i == f as usize;
            if is(Form::PineLeaves) || is(Form::BanyanLeaves) {
                for (offset, k) in [(v(-0.15, -0.20, 0.14), 0.72), (v(0.12, 0.19, -0.10), 0.76)] {
                    let center = c + offset * s;
                    let r = s * k * 0.49;
                    let ring = [
                        center + v(r.x, 0., 0.),
                        center + v(0., 0., -r.z),
                        center - v(r.x, 0., 0.),
                        center + v(0., 0., r.z),
                    ];
                    for j in 0..4 {
                        let a = ring[j];
                        let d = ring[(j + 1) % 4];
                        b.polygon(&[a, d, center + Vec3::Y * r.y], Pine);
                        b.polygon(&[d, a, center - Vec3::Y * r.y * 0.37], Pine);
                    }
                }
            } else if is(Form::PineWood) || is(Form::BanyanWood) {
                let base = v(0., lo.y, 0.);
                let radius = (s.x.min(s.z) * 0.07).clamp(0.12, 0.7);
                for j in 0..3 {
                    let p = |k: usize| {
                        let a = k as f32 * std::f32::consts::TAU / 3.;
                        base + radius * v(a.cos(), 0., a.sin())
                    };
                    b.polygon(&[p(j), p((j + 1) % 3), v(c.x, hi.y, c.z)], Timber);
                }
            } else if is(Form::FisherHouse) || is(Form::NetLoft) {
                let tall = is(Form::NetLoft);
                let y = if tall { 5.0 } else { 3.8 };
                let x = if tall { 5.6 } else { 3.9 };
                let z = if tall { 3.5 } else { 3.1 };
                b.block(
                    v(0., y / 2. - 0.4, 0.),
                    v(x * 2., y + 0.8, z * 2.),
                    if tall { Brick } else { Plaster },
                );
                b.roof(x + 0.49, z + 0.43, y, 2.5, if tall { Slate } else { Tile });
            } else if is(Form::BellTower) {
                b.block(v(0., 5.9, 0.), v(3.8, 12., 3.8), Plaster);
                b.roof(2.3, 2.3, 12., 4., Slate);
            } else if is(Form::Sloop) {
                b.polygon(
                    &[v(-0.84, 8., 0.), v(-0.84, 1.65, 0.), v(3.75, 2.35, 0.65)],
                    Canvas,
                );
                b.polygon(
                    &[v(3.75, 2.35, 0.65), v(-0.84, 1.65, 0.), v(-0.84, 8., 0.)],
                    Canvas,
                );
                b.block(v(0., 0.35, 0.), v(8., 0.8, 2.3), SeaGreen);
            } else if is(Form::Market) {
                b.block(v(0., 2.7, 0.), v(5.6, 0.45, 3.2), Tile);
                b.block(v(0., 1.0, 0.), v(4.9, 1.1, 2.15), Timber);
            } else if is(Form::Arch) {
                b.block(c + v(0., s.y * 0.37, 0.), v(s.x, s.y * 0.26, s.z), Plaster);
                let wide_x = s.x > s.z;
                let stride = if wide_x {
                    v(s.x * 0.39, 0., 0.)
                } else {
                    v(0., 0., s.z * 0.39)
                };
                let col = if wide_x {
                    v(s.x * 0.19, s.y * 0.8, s.z)
                } else {
                    v(s.x, s.y * 0.8, s.z * 0.19)
                };
                for p in [stride, -stride] {
                    b.block(c + p - v(0., 0.1 * s.y, 0.), col, Plaster);
                }
            } else if is(Form::Crane) {
                b.beam(v(0., 0., 0.), v(0., 6.8, 0.), 0.75, Timber);
                b.beam(v(0., 6.8, 0.), v(0., 6.5, 4.8), 0.65, Timber);
            } else if is(Form::WhiteTower)
                || is(Form::RedTower)
                || is(Form::Roof)
                || is(Form::Shrine)
            {
                b.block(
                    c,
                    s,
                    if is(Form::RedTower) || is(Form::Roof) {
                        Tile
                    } else {
                        Plaster
                    },
                );
            } else {
                return None;
            }
            Some(b.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn house_roof_and_windows_select_distinct_integer_palette_slots() {
        let house = house(false);
        for slot in [Plaster, Tile, Glass, SeaGreen, Slate] {
            assert!(house.uv.iter().any(|uv| uv[0] == slot as usize as f32));
        }
        let roof: Vec<_> = house
            .normals
            .iter()
            .zip(&house.uv)
            .filter(|(_, uv)| uv[0] == Tile as usize as f32)
            .collect();
        assert!(roof.iter().all(|(normal, _)| normal[1] > 0.5));
        assert!(house.positions.iter().any(|p| p[1] < -5.));
    }
}

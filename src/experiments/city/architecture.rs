//! Metric facade bays and repeatable high-detail assets. Every bevel, rail and louvre is geometry.
use super::blocks::{Builder, Primitives, Surface};
use crate::scene::Mesh;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub(super) const PARCELS: &str = "lab.city.facades";
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Building {
    pub base: [f32; 3],
    pub width: f32,
    pub depth: f32,
    pub height: f32,
    pub kind: u8,
}

impl Builder<'_> {
    pub fn quad(&mut self, p: [Vec3; 4], kind: Surface, seed: f32) {
        let base = self.mesh.positions.len() as u32;
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        self.mesh.positions.extend(p.map(|v| v.to_array()));
        self.mesh.normals.extend([n.to_array(); 4]);
        self.mesh.uv.extend([[kind as u8 as f32, seed]; 4]);
        self.mesh
            .indices
            .extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    // Capped, tapered turned sections for posts, luminaires, roof vents and handrails.
    pub fn tube(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, sides: usize, kind: Surface) {
        let dir = (b - a).normalize();
        let tangent = dir
            .cross(if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y })
            .normalize();
        let bitangent = dir.cross(tangent);
        let ring = |i: usize| {
            let (s, c) = (TAU * i as f32 / sides as f32).sin_cos();
            tangent * c + bitangent * s
        };
        for i in 0..sides {
            let u = ring(i);
            let v = ring(i + 1);
            self.quad([a + ra * u, a + ra * v, b + rb * v, b + rb * u], kind, 0.4);
            for (points, normal) in [
                ([b, b + rb * u, b + rb * v], dir),
                ([a, a + ra * v, a + ra * u], -dir),
            ] {
                let first = self.mesh.positions.len() as u32;
                self.mesh.positions.extend(points.map(|p| p.to_array()));
                self.mesh.normals.extend([normal.to_array(); 3]);
                self.mesh.uv.extend([[kind as u8 as f32, 0.4]; 3]);
                self.mesh.indices.extend([first, first + 1, first + 2]);
            }
        }
    }
    pub fn envelope(&mut self, p: Vec3, w: f32, d: f32, h: f32, kind: Surface, seed: f32) {
        let floor_h = if matches!(kind, Surface::Glass) {
            3.18
        } else {
            2.95
        };
        for side in 0..4 {
            let (n, across, span, reach) = wall(side, w, d);
            let center = p + n * reach;
            let slab = |mesh: &mut Self, at: Vec3, width: f32, height: f32, depth: f32, mat| {
                mesh.slab(
                    at,
                    if side.is_multiple_of(2) {
                        [width, height, depth]
                    } else {
                        [depth, height, width]
                    },
                    mat,
                    seed,
                )
            };
            let bays = (span / 3.).round().max(2.) as usize;
            let pitch = span / bays as f32;
            // Columns and recessed glazing are separated by a real reveal even on the resident mesh.
            for i in 0..=bays {
                let base = center + across * (i as f32 * pitch - span * 0.5);
                slab(
                    self,
                    base + n * 0.12 + Vec3::Y * (h * 0.5),
                    if matches!(kind, Surface::Glass) {
                        0.16
                    } else {
                        0.29
                    },
                    h,
                    0.34,
                    Surface::Trim,
                );
            }
            let mut y = 3.62;
            while y < h - 0.25 {
                slab(
                    self,
                    center + Vec3::Y * y + n * 0.19,
                    span + 0.27,
                    if matches!(kind, Surface::Glass) {
                        0.19
                    } else {
                        0.32
                    },
                    0.50,
                    Surface::Trim,
                );
                y += floor_h;
            }
            // Paired pilasters, a recessed shopfront sill and a bevelled cornice.
            slab(
                self,
                center + Vec3::Y * 0.29 + n * 0.18,
                span,
                0.45,
                0.50,
                Surface::Reveal,
            );
            for (y, ext) in [(h - 0.34, 0.18), (h - 0.14, 0.33), (h + 0.17, 0.44)] {
                slab(
                    self,
                    center + Vec3::Y * y + n * 0.10,
                    span + ext,
                    0.14,
                    ext + 0.24,
                    Surface::Trim,
                );
            }
        }
        let roof = h + if h > 34. { 0.19 * h + 2. } else { 0. };
        let vent = p + Vec3::new(-w * 0.21, roof, d * 0.17);
        self.tube(vent, vent + Vec3::Y * 0.98, 0.36, 0.28, 12, Surface::Metal);
        self.tube(
            vent + Vec3::Y * 0.92,
            vent + Vec3::Y * 1.04,
            0.44,
            0.39,
            12,
            Surface::Trim,
        );
    }
}
fn wall(side: usize, w: f32, d: f32) -> (Vec3, Vec3, f32, f32) {
    match side {
        0 => (Vec3::Z, Vec3::X, w, d * 0.5),
        1 => (Vec3::X, -Vec3::Z, d, w * 0.5),
        2 => (-Vec3::Z, -Vec3::X, w, d * 0.5),
        _ => (-Vec3::X, Vec3::Z, d, w * 0.5),
    }
}
#[derive(Clone, Copy)]
pub(super) struct Bay {
    pub model: Mat4,
    pub style: usize,
}
impl Building {
    pub fn bays(&self, out: &mut Vec<Bay>) {
        let p = Vec3::from(self.base);
        let glass = self.kind == Surface::Glass as u8;
        let interval = if glass { 3.18 } else { 2.95 };
        for side in 0..4 {
            let (n, a, span, reach) = wall(side, self.width, self.depth);
            let count = (span / 3.).round().max(2.) as usize;
            let pitch = span / count as f32;
            for i in 0..count {
                let center = p + n * (reach + 0.07) + a * ((i as f32 + 0.5) * pitch - span * 0.5);
                let mut place = |y: f32, h: f32, style| {
                    out.push(Bay {
                        style,
                        model: Mat4::from_scale_rotation_translation(
                            Vec3::new(pitch, h, 1.),
                            Quat::from_rotation_y(side as f32 * FRAC_PI_2),
                            center + Vec3::Y * y,
                        ),
                    })
                };
                place(0.24, 3.04, if i == count / 2 { 3 } else { 4 });
                let mut y = 3.72;
                let mut floor = 0;
                while y + interval < self.height + 0.2 {
                    let style = if glass {
                        0
                    } else if self.kind == Surface::Brick as u8 && (i + floor).is_multiple_of(3) {
                        2
                    } else {
                        1
                    };
                    place(y, interval - 0.31, style);
                    y += interval;
                    floor += 1;
                }
            }
        }
    }
}
pub(super) const STYLES: usize = 5;
pub(super) fn ornament(style: usize, parts: &Primitives) -> Mesh {
    let mut b = Builder::new(parts);
    let glass = Surface::Pane;
    let metal = Surface::Metal;
    let trim = Surface::Trim;
    let span = if style == 0 || style >= 3 { 0.91 } else { 0.73 };
    // Components occupy a facade bay one metre wide/tall before instance scaling.
    let lo = if style >= 3 { 0.035 } else { 0.12 };
    let hi = if style == 2 { 0.75 } else { 0.89 };
    let mut piece = |x: f32, y: f32, z: f32, w: f32, h: f32, d: f32, k| {
        b.slab(Vec3::new(x, y, z), [w, h, d], k, 0.46 + 0.08 * style as f32)
    };
    piece(0., (lo + hi) * 0.5, 0.026, span, hi - lo, 0.035, glass);
    for side in [-1., 1.] {
        piece(
            side * (span * 0.5 + 0.020),
            (lo + hi) * 0.5,
            0.10,
            0.047,
            hi - lo + 0.09,
            0.20,
            trim,
        );
        piece(
            side * (span * 0.5 - 0.007),
            (lo + hi) * 0.5,
            0.063,
            0.018,
            hi - lo,
            0.085,
            metal,
        );
    }
    for y in [lo, hi] {
        piece(0., y, 0.12, span + 0.086, 0.042, 0.25, trim);
        piece(0., y + 0.026, 0.069, span, 0.016, 0.098, metal);
    }
    piece(0., (lo + hi) * 0.5, 0.086, 0.022, hi - lo, 0.10, metal);
    piece(0., hi - 0.17, 0.075, span, 0.022, 0.099, metal);
    match style {
        0 => {
            // Brise-soleil with angled blades and bracket returns.
            for i in 0..5 {
                let z = 0.15 + i as f32 * 0.074;
                b.quad(
                    [
                        Vec3::new(-0.48, 0.87, z),
                        Vec3::new(0.48, 0.87, z),
                        Vec3::new(0.48, 0.89, z + 0.044),
                        Vec3::new(-0.48, 0.89, z + 0.044),
                    ],
                    trim,
                    0.7,
                );
            }
            for x in [-0.39, 0.39] {
                b.slab(Vec3::new(x, 0.865, 0.28), [0.018, 0.025, 0.51], metal, 0.4);
            }
        }
        1 => {
            // Carved stone arch and alternating voussoirs.
            for i in 0..16 {
                let pt = |j: usize, r: f32, z: f32| {
                    let a = j as f32 * PI / 16.;
                    Vec3::new(r * a.cos(), 0.79 + 0.17 * a.sin() * (r / 0.39), z)
                };
                let mat = if i % 3 == 0 { Surface::Reveal } else { trim };
                b.quad(
                    [
                        pt(i, 0.43, 0.23),
                        pt(i + 1, 0.43, 0.23),
                        pt(i + 1, 0.35, 0.23),
                        pt(i, 0.35, 0.23),
                    ],
                    mat,
                    0.8,
                );
                b.quad(
                    [
                        pt(i, 0.35, 0.05),
                        pt(i, 0.35, 0.23),
                        pt(i + 1, 0.35, 0.23),
                        pt(i + 1, 0.35, 0.05),
                    ],
                    mat,
                    0.65,
                );
            }
        }
        2 => {
            // Projecting balcony, separate vertical balusters and tubular return rails.
            b.slab(
                Vec3::new(0., lo - 0.04, 0.42),
                [0.87, 0.055, 0.94],
                trim,
                0.4,
            );
            for i in 0..12 {
                b.slab(
                    Vec3::new((i as f32 / 11. - 0.5) * 0.81, 0.27, 0.83),
                    [0.010, 0.35, 0.028],
                    metal,
                    0.5,
                );
            }
            for z in [0.18, 0.83] {
                b.tube(
                    Vec3::new(-0.43, 0.45, z),
                    Vec3::new(0.43, 0.45, z),
                    0.014,
                    0.014,
                    8,
                    metal,
                );
            }
            for x in [-0.413, 0.413] {
                b.slab(Vec3::new(x, 0.45, 0.51), [0.019, 0.021, 0.69], metal, 0.4);
            }
        }
        3 => {
            // Recessed double doors with paired brass pulls and step noses.
            for x in [-0.085, 0.085] {
                b.tube(
                    Vec3::new(x, 0.31, 0.17),
                    Vec3::new(x, 0.51, 0.17),
                    0.014,
                    0.014,
                    10,
                    Surface::Brass,
                );
                for y in [0.315, 0.506] {
                    b.slab(
                        Vec3::new(x, y, 0.13),
                        [0.028, 0.018, 0.09],
                        Surface::Brass,
                        0.6,
                    );
                }
            }
            b.slab(Vec3::new(0., 0.03, 0.20), [0.93, 0.045, 0.44], trim, 0.4);
        }
        _ => {
            // Display ledges, enamel kickplate and store lighting track.
            for x in [-0.26, 0.26] {
                b.slab(
                    Vec3::new(x, 0.24, 0.068),
                    [0.39, 0.038, 0.095],
                    Surface::Wood,
                    0.3,
                );
                b.slab(
                    Vec3::new(x, 0.54, 0.065),
                    [0.35, 0.022, 0.08],
                    Surface::Brass,
                    0.43,
                );
            }
            b.slab(
                Vec3::new(0., 0.10, 0.07),
                [span, 0.16, 0.13],
                Surface::Enamel,
                0.4,
            );
        }
    }
    b.mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn facade_detail_has_real_depth_and_fits_each_atomic_vertex_index_pair() {
        let parts = Primitives::new();
        for style in 0..STYLES {
            let mesh = ornament(style, &parts);
            let (v, f) = crate::render::visibility_mesh(&mesh);
            assert!(
                v.len() * 32 <= crate::streaming::PAGE_BYTES
                    && f.len() * 16 <= crate::streaming::PAGE_BYTES
            );
            assert!(f.len() > 100 && mesh.positions.iter().any(|p| p[2] > 0.15));
            for tri in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(mesh.positions[tri[i] as usize]));
                assert!(
                    (b - a).cross(c - a).length_squared() > 0.,
                    "degenerate facade triangle in style {style}"
                );
            }
        }
    }
}

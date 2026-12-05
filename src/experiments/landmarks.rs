//! Mesh authoring shared by the coastal and highland scenery cooks.
use crate::scene::Mesh;
use glam::{Mat3, Mat4, Quat, Vec3};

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
    /// Append one copy of a silhouette using the cell key consumed by the HLOD shader.
    pub fn instance(&mut self, mesh: &Mesh, xf: Mat4, cell: Vec3, key: f32) {
        let first = self.0.positions.len() as u32;
        let normal = Mat3::from_mat4(xf).inverse().transpose();
        for ((p, n), uv) in mesh.positions.iter().zip(&mesh.normals).zip(&mesh.uv) {
            self.0
                .positions
                .push((cell + xf.transform_point3((*p).into())).into());
            self.0
                .normals
                .push((normal * Vec3::from(*n)).normalize_or_zero().into());
            self.0.uv.push([uv[0], key]);
        }
        self.0
            .indices
            .extend(mesh.indices.iter().map(|&i| i + first));
    }

    pub fn crown(&mut self, center: Vec3, r: Vec3, bottom: f32) {
        let ring = [
            center + Vec3::X * r.x,
            center - Vec3::Z * r.z,
            center - Vec3::X * r.x,
            center + Vec3::Z * r.z,
        ];
        for j in 0..4 {
            let (a, b) = (ring[j], ring[(j + 1) % 4]);
            self.polygon(&[a, b, center + Vec3::Y * r.y], Pine);
            self.polygon(&[b, a, center - Vec3::Y * r.y * bottom], Pine);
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

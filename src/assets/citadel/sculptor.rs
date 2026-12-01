//! Parametric hard-surface mesh sculptor (`lathe_fluted`, `torus_engraved`, `tessellated_box`, `helix_tube`).
use super::CitadelSurface;
use crate::scene::Mesh;
use glam::{Mat3, Mat4, Vec3};
use std::f32::consts::TAU;

pub(super) struct Sculptor {
    pub(super) mesh: Mesh,
}

impl Sculptor {
    pub(super) fn with_capacity(verts: usize, tris: usize) -> Self {
        Self {
            mesh: Mesh {
                positions: Vec::with_capacity(verts),
                normals: Vec::with_capacity(verts),
                uv: Vec::with_capacity(verts),
                indices: Vec::with_capacity(tris * 3),
                joints: Vec::new(),
                weights: Vec::new(),
            },
        }
    }

    pub(super) fn push_vertex(&mut self, p: Vec3, n: Vec3, tag: CitadelSurface, v: f32) -> u32 {
        let idx = self.mesh.positions.len() as u32;
        self.mesh.positions.push(p.into());
        self.mesh
            .normals
            .push(n.try_normalize().unwrap_or(Vec3::Y).into());
        self.mesh.uv.push([tag as u8 as f32, v]);
        idx
    }

    fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        let pa = Vec3::from(self.mesh.positions[a as usize]);
        let pb = Vec3::from(self.mesh.positions[b as usize]);
        let pc = Vec3::from(self.mesh.positions[c as usize]);
        if (pb - pa).cross(pc - pa).length_squared() > 1.0e-14 {
            self.mesh.indices.extend_from_slice(&[a, b, c]);
        }
    }

    pub(super) fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    /// Revolved surface around +Y with optional concave flutes and helical twist, closed with end caps.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lathe_fluted(
        &mut self,
        transform: Mat4,
        profile: &[(f32, f32)],
        radial_segs: u32,
        flutes: u32,
        flute_depth: f32,
        twist_turns: f32,
        tag: CitadelSurface,
    ) {
        let normal_mat = Mat3::from_mat4(transform).inverse().transpose();
        let rows = profile.len() as u32;
        let base = self.mesh.positions.len() as u32;
        for (ri, &(r_base, y)) in profile.iter().enumerate() {
            let v_frac = ri as f32 / (profile.len().saturating_sub(1).max(1)) as f32;
            let prev = profile[ri.saturating_sub(1)];
            let next = profile[(ri + 1).min(profile.len() - 1)];
            let dy = (next.1 - prev.1).max(1e-4);
            let dr = next.0 - prev.0;
            let slope_n = Vec3::new(dy, -dr, 0.0).normalize_or_zero();
            let end_mask = (v_frac * std::f32::consts::PI).sin().powi(2);
            for ci in 0..radial_segs {
                let u = ci as f32 / radial_segs as f32;
                let theta = TAU * u;
                let flute_phase = TAU * (flutes as f32 * u + twist_turns * v_frac);
                let groove = if flutes > 0 && flute_depth != 0.0 {
                    -flute_depth * end_mask * (0.5 + 0.5 * flute_phase.cos())
                } else {
                    0.0
                };
                let d_groove = if flutes > 0 && flute_depth != 0.0 {
                    0.5 * flute_depth * end_mask * flutes as f32 * flute_phase.sin()
                } else {
                    0.0
                };
                let r = (r_base + groove).max(0.015);
                let (s, c) = theta.sin_cos();
                let local_p = Vec3::new(c * r, y, s * r);
                let radial_dir = Vec3::new(c, 0.0, s);
                let tang_dir = Vec3::new(-s, 0.0, c);
                let local_n = (radial_dir * slope_n.x + Vec3::Y * slope_n.y
                    - tang_dir * (d_groove / r))
                    .try_normalize()
                    .unwrap_or(radial_dir);
                self.push_vertex(
                    transform.transform_point3(local_p),
                    normal_mat * local_n,
                    tag,
                    y,
                );
            }
        }
        for ri in 0..(rows - 1) {
            for ci in 0..radial_segs {
                let next_c = (ci + 1) % radial_segs;
                let a = base + ri * radial_segs + ci;
                let b = base + ri * radial_segs + next_c;
                let c = base + (ri + 1) * radial_segs + next_c;
                let d = base + (ri + 1) * radial_segs + ci;
                self.push_quad(a, d, c, b);
            }
        }
        for (end_row, normal_y, flip) in [(0u32, -1.0f32, false), (rows - 1, 1.0f32, true)] {
            let y = profile[end_row as usize].1;
            let r_end = profile[end_row as usize].0;
            if r_end <= 0.001 {
                continue;
            }
            let center = self.push_vertex(
                transform.transform_point3(Vec3::new(0.0, y, 0.0)),
                normal_mat * Vec3::new(0.0, normal_y, 0.0),
                tag,
                y,
            );
            let ring_start = self.mesh.positions.len() as u32;
            for ci in 0..radial_segs {
                let src_idx = (base + end_row * radial_segs + ci) as usize;
                let p = Vec3::from(self.mesh.positions[src_idx]);
                self.push_vertex(p, normal_mat * Vec3::new(0.0, normal_y, 0.0), tag, y);
            }
            for ci in 0..radial_segs {
                let next_c = (ci + 1) % radial_segs;
                if flip {
                    self.push_tri(center, ring_start + next_c, ring_start + ci);
                } else {
                    self.push_tri(center, ring_start + ci, ring_start + next_c);
                }
            }
        }
    }

    /// Engraved torus ring with optional outer gear teeth and trim bands.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn torus_engraved(
        &mut self,
        transform: Mat4,
        major_r: f32,
        minor_r: f32,
        major_segs: u32,
        minor_segs: u32,
        teeth: u32,
        tooth_amp: f32,
        main_tag: CitadelSurface,
        trim_tag: CitadelSurface,
    ) {
        let normal_mat = Mat3::from_mat4(transform).inverse().transpose();
        let base = self.mesh.positions.len() as u32;
        for i in 0..major_segs {
            let u = i as f32 / major_segs as f32;
            let phi = TAU * u;
            let (sp, cp) = phi.sin_cos();
            let ring_dir = Vec3::new(cp, 0.0, sp);
            let tooth = if teeth > 0 {
                tooth_amp * (TAU * teeth as f32 * u).cos().max(0.0)
            } else {
                0.0
            };
            for j in 0..minor_segs {
                let v = j as f32 / minor_segs as f32;
                let psi = TAU * v;
                let (sq, cq) = psi.sin_cos();
                let bump = if cq > 0.45 { tooth * cq } else { 0.0 };
                let r = minor_r + bump;
                let local_n = (ring_dir * cq + Vec3::Y * sq).normalize();
                let local_p = ring_dir * (major_r + r * cq) + Vec3::Y * (r * sq);
                let tag = if sq.abs() > 0.82 { trim_tag } else { main_tag };
                self.push_vertex(
                    transform.transform_point3(local_p),
                    normal_mat * local_n,
                    tag,
                    u * 8.0,
                );
            }
        }
        for i in 0..major_segs {
            let ni = (i + 1) % major_segs;
            for j in 0..minor_segs {
                let nj = (j + 1) % minor_segs;
                let a = base + i * minor_segs + j;
                let b = base + ni * minor_segs + j;
                let c = base + ni * minor_segs + nj;
                let d = base + i * minor_segs + nj;
                self.push_quad(a, b, c, d);
            }
        }
    }

    /// Subdivided box with crisp per-face normals so `meshoptimizer` can partition dense surfaces cleanly.
    pub(super) fn tessellated_box(
        &mut self,
        transform: Mat4,
        half: Vec3,
        subdiv: [u32; 3],
        tag: CitadelSurface,
    ) {
        let normal_mat = Mat3::from_mat4(transform).inverse().transpose();
        let faces = [
            (Vec3::X, Vec3::Y, Vec3::Z, subdiv[1], subdiv[2]),
            (-Vec3::X, Vec3::Y, -Vec3::Z, subdiv[1], subdiv[2]),
            (Vec3::Y, Vec3::Z, Vec3::X, subdiv[2], subdiv[0]),
            (-Vec3::Y, Vec3::Z, -Vec3::X, subdiv[2], subdiv[0]),
            (Vec3::Z, Vec3::X, Vec3::Y, subdiv[0], subdiv[1]),
            (-Vec3::Z, Vec3::X, -Vec3::Y, subdiv[0], subdiv[1]),
        ];
        for (n, u_axis, v_axis, nu, nv) in faces {
            let base = self.mesh.positions.len() as u32;
            let wn = normal_mat * n;
            for iv in 0..=nv {
                let fv = iv as f32 / nv as f32 * 2.0 - 1.0;
                for iu in 0..=nu {
                    let fu = iu as f32 / nu as f32 * 2.0 - 1.0;
                    let local = (n + u_axis * fu + v_axis * fv) * half;
                    self.push_vertex(transform.transform_point3(local), wn, tag, fv * 0.5 + 0.5);
                }
            }
            let stride = nu + 1;
            for iv in 0..nv {
                for iu in 0..nu {
                    let a = base + iv * stride + iu;
                    let b = a + 1;
                    let c = a + stride + 1;
                    let d = a + stride;
                    self.push_quad(a, b, c, d);
                }
            }
        }
    }

    /// Helical ribbon tube spiraling around +Y.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn helix_tube(
        &mut self,
        y_range: [f32; 2],
        r_range: [f32; 2],
        tube_r: f32,
        turns: f32,
        phase_offset: f32,
        spine_segs: u32,
        ring_segs: u32,
        tag: CitadelSurface,
    ) {
        let base = self.mesh.positions.len() as u32;
        let sample = |t: f32| -> Vec3 {
            let y = y_range[0] + (y_range[1] - y_range[0]) * t;
            let r = r_range[0] + (r_range[1] - r_range[0]) * t;
            let a = phase_offset + TAU * turns * t;
            Vec3::new(a.cos() * r, y, a.sin() * r)
        };
        for i in 0..=spine_segs {
            let t = i as f32 / spine_segs as f32;
            let p = sample(t);
            let tangent = (sample((t + 0.002).min(1.0)) - sample((t - 0.002).max(0.0)))
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let radial = Vec3::new(p.x, 0.0, p.z).try_normalize().unwrap_or(Vec3::X);
            let binormal = tangent.cross(radial).try_normalize().unwrap_or(Vec3::Z);
            let normal = binormal.cross(tangent).normalize();
            let taper = (1.0 - 0.45 * t).max(0.35);
            for j in 0..ring_segs {
                let a = TAU * j as f32 / ring_segs as f32;
                let (s, c) = a.sin_cos();
                let dir = normal * c + binormal * s;
                self.push_vertex(p + dir * (tube_r * taper), dir, tag, t * 6.0);
            }
        }
        for i in 0..spine_segs {
            for j in 0..ring_segs {
                let nj = (j + 1) % ring_segs;
                let a = base + i * ring_segs + j;
                let b = base + i * ring_segs + nj;
                let c = base + (i + 1) * ring_segs + nj;
                let d = base + (i + 1) * ring_segs + j;
                self.push_quad(a, c, b, d);
            }
        }
    }
}

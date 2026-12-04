//! Fit low-cost distant branch clusters to the real distribution of each species' leaf vertices.
use crate::scene::{Id, Mesh, World};
use anyhow::{Context, Result};
use glam::{Quat, Vec3};
#[derive(Clone, Copy)]
struct Lobe {
    center: Vec3,
    radii: Vec3,
    tone: usize,
}
pub(super) struct Crown {
    lobes: Vec<Lobe>,
    height: f32,
}
impl Crown {
    pub(super) fn from_asset(w: &World, mesh: Id) -> Result<Self> {
        let asset = w.entities[&mesh]
            .mesh
            .as_ref()
            .context("missing canopy mesh")?;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for &p in &asset.positions {
            lo = lo.min(p.into());
            hi = hi.max(p.into());
        }
        let mid = (lo + hi) * 0.5;
        let span = (hi - lo).max(Vec3::splat(0.01));
        let mut bins = [(Vec3::ZERO, Vec3::ZERO, 0u32); 16];
        for &pos in &asset.positions {
            let p = Vec3::from(pos);
            let row = (4. * (p.y - lo.y) / span.y).clamp(0., 3.) as usize;
            let angle = ((p.z - mid.z).atan2(p.x - mid.x) + row as f32 * 0.63)
                .rem_euclid(std::f32::consts::TAU);
            let bin = (angle / std::f32::consts::FRAC_PI_2) as usize % 4;
            let (sum, sq, n) = &mut bins[row * 4 + bin];
            *sum += p;
            *sq += p * p;
            *n += 1;
        }
        let mut lobes = Vec::new();
        for (i, (sum, sq, n)) in bins.into_iter().enumerate() {
            if (n as usize) * 250 < asset.positions.len() {
                continue;
            }
            let c = sum / n as f32;
            let v = (sq / n as f32 - c * c).max(Vec3::ZERO);
            let radius = Vec3::new(v.x.sqrt(), v.y.sqrt(), v.z.sqrt()) * 2.2;
            lobes.push(Lobe {
                center: c,
                radii: radius.max(span * 0.026),
                tone: (i / 4 + i % 3).min(4) / 2,
            });
        }
        Ok(Self {
            lobes,
            height: hi.y,
        })
    }
    pub(super) fn append(
        &self,
        m: &mut Mesh,
        base: Vec3,
        scale: f32,
        yaw: f32,
        key: f32,
        species: usize,
    ) {
        let rot = Quat::from_rotation_y(yaw);
        // An octahedron per branch cluster keep air between boughs at the hand-off.
        for (i, lobe) in self.lobes.iter().enumerate() {
            let first = m.positions.len() as u32;
            let tilt = i as f32 * 2.39996;
            for n in [
                Vec3::Y,
                Vec3::NEG_Y,
                Vec3::X,
                Vec3::Z,
                Vec3::NEG_X,
                Vec3::NEG_Z,
            ] {
                let n = Quat::from_rotation_y(tilt) * n;
                m.positions
                    .push((base + rot * ((lobe.center + lobe.radii * n) * scale)).into());
                m.normals.push((rot * n).into());
                m.uv.push([(species * 3 + lobe.tone) as f32, key]);
            }
            for k in 0..4 {
                let a = first + 2 + k;
                let b = first + 2 + (k + 1) % 4;
                m.indices.extend([first, b, a, first + 1, a, b]);
            }
        }
        let first = m.positions.len() as u32;
        for v in [
            Vec3::new(-0.15, 0., -0.10),
            Vec3::new(0.15, 0., -0.10),
            Vec3::new(0., 0., 0.17),
            Vec3::Y * (self.height * 0.81),
        ] {
            m.positions.push((base + rot * v * scale).into());
            m.normals.push((rot * Vec3::Z).into());
            m.uv.push([9., key]);
        }
        m.indices.extend([
            first,
            first + 1,
            first + 3,
            first + 1,
            first + 2,
            first + 3,
            first + 2,
            first,
            first + 3,
        ]);
    }
}

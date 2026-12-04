use crate::experiments::effects::river as channel;
use crate::{assets::foliage, physics::HeightField, scene::Mesh};
use glam::{Vec2, Vec3};

pub(super) const DISTRICT: i32 = 256;
const GRID: i32 = 4;

pub(super) fn river(z: f32) -> f32 {
    channel::center(z)
}
pub(super) fn trail(z: f32) -> f32 {
    river(z) + 28. + 7. * (z / 87.).cos()
}
fn surface(x: f32, z: f32) -> f32 {
    let d = (x - river(z)).abs();
    let ridge = (1. - (-((d - 55.).max(0.) / 265.).powi(2)).exp())
        * (63. + 32. * (z / 168. + x / 241.).sin() + 17. * (x / 58. - z / 93.).cos());
    channel::ground(x, z) + ridge
}
// Sample the same four-metre triangles that are rendered and queried by physics.
pub(super) fn height(x: f32, z: f32) -> f32 {
    let g = GRID as f32;
    let p = Vec2::new(x, z) / g;
    let base = p.floor();
    let t = p - base;
    let [x, z] = (base * g).to_array();
    let a = surface(x, z);
    let b = surface(x + g, z);
    let c = surface(x, z + g);
    let d = surface(x + g, z + g);
    if t.x >= t.y {
        a + (b - a) * t.x + (d - b) * t.y
    } else {
        a + (d - c) * t.x + (c - a) * t.y
    }
}
pub(super) fn ground(x: i32, z: i32) -> (Mesh, HeightField) {
    let n = (DISTRICT / GRID + 1) as u32;
    let mut m = foliage::empty();
    let mut heights = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        for i in 0..n {
            let dx = i as i32 * GRID;
            let dz = j as i32 * GRID;
            let (wx, wz) = ((x + dx) as f32, (z + dz) as f32);
            let y = surface(wx, wz);
            heights.push(y);
            m.positions.push([dx as f32, y, dz as f32]);
            m.normals.push(
                Vec3::new(
                    surface(wx - 1., wz) - surface(wx + 1., wz),
                    2.,
                    surface(wx, wz - 1.) - surface(wx, wz + 1.),
                )
                .normalize()
                .into(),
            );
            m.uv.push([wx / 4., wz / 4.]);
            if i + 1 < n && j + 1 < n {
                let a = j * n + i;
                m.indices.extend([a, a + n + 1, a + 1, a, a + n, a + n + 1]);
            }
        }
    }
    (
        m,
        HeightField {
            size: [n, n],
            spacing: Vec2::splat(GRID as f32),
            layers: u32::MAX,
            heights: heights.into(),
        },
    )
}
pub(super) fn water(x: i32, z: i32) -> Option<Mesh> {
    let mut mesh = foliage::empty();
    let mut cuts: Vec<_> = (0..=DISTRICT / GRID)
        .map(|i| (z + i * GRID) as f32)
        .collect();
    cuts.extend(
        [channel::START, channel::END]
            .into_iter()
            .filter(|&wz| wz > z as f32 && wz < (z + DISTRICT) as f32),
    );
    cuts.sort_by(f32::total_cmp);
    cuts.dedup();
    for (row, &wz) in cuts.iter().enumerate() {
        let dz = wz - z as f32;
        let center = river(wz);
        // Clip the ribbon to its owning tile. Dry bank geometry hides the extra width.
        let edge = |v: f32| (v - x as f32).clamp(0., DISTRICT as f32);
        let left = edge(center - channel::width(wz) - 0.95);
        let right = edge(center + channel::width(wz) + 0.95);
        for dx in [left, right] {
            mesh.positions.push([dx, channel::level(wz), dz]);
            mesh.normals.push([0., 1., 0.]);
            mesh.uv.push([(x as f32 + dx) / 8., wz / 8.]);
        }
        if row > 0
            && !(channel::START..channel::END).contains(&((cuts[row - 1] + wz) * 0.5))
            && (right > left
                || mesh.positions[mesh.positions.len() - 4][0]
                    != mesh.positions[mesh.positions.len() - 3][0])
        {
            let a = (row as u32 - 1) * 2;
            mesh.indices.extend([a, a + 2, a + 3, a, a + 3, a + 1]);
        }
    }
    (!mesh.indices.is_empty()).then_some(mesh)
}

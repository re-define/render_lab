//! River demo cameras and regression tests. Core river channel & GPU advection live in
//! `crate::render::features::effects::river`.
pub use crate::render::features::effects::river::{
    END, START, center, ground, install, level, shore, width,
};
#[cfg(test)]
use crate::render::features::effects::river::{LANES, ROWS};
use glam::Vec3;

pub(in crate::experiments) fn camera(name: &str) -> crate::render::Camera {
    let point = |z: f32, offset: f32, lift: f32| {
        let x = center(z) + width(z) * offset;
        Vec3::new(x, level(z).max(ground(x, z)) + lift, z)
    };
    let meadow_point = |z: f32, dx: f32, lift: f32| {
        let x = center(z) + width(z) + dx;
        Vec3::new(x, ground(x, z) + lift, z)
    };
    let (eye, target) = match name {
        "glade" => (
            meadow_point(-59., 10.5, 1.28),
            meadow_point(-68., 8.6, 0.50),
        ),
        "basin" => (point(-47., 1.7, 117.), point(-225., 0., 1.)),
        "grass" => (point(-14., 0.95, 1.05), point(-19.6, 1.37, 0.36)),
        _ => (point(-13., 0.28, 4.7), point(-45., 0., 1.2)),
    };
    let delta = eye - target;
    crate::render::Camera {
        target,
        distance: delta.length(),
        yaw: delta.x.atan2(delta.z),
        pitch: (delta.y / delta.length()).asin(),
        near_floor: 0.,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render::{FrameGraph, features::effects::river::surface},
        scene::World,
    };
    use anyhow::Result;
    use glam::Mat4;

    #[test]
    #[ignore = "requires Vulkan compute"]
    fn river_moves_downstream_and_backtraces_to_the_previous_bend() -> Result<()> {
        let mut world = World::default();
        install(&mut world);
        let grid = world
            .entities
            .values()
            .find_map(|e| e.mesh.as_ref())
            .unwrap();
        let packed: Vec<[f32; 8]> = grid
            .positions
            .iter()
            .zip(&grid.uv)
            .map(|(p, uv)| [p[0], p[1], p[2], uv[0], 0., 1., 0., uv[1]])
            .collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut gpu = crate::rhi::Backend::open()?;
        let mut read_surface =
            |time: f64, previous: Option<(f64, Mat4)>| -> Result<Vec<[f32; 4]>> {
                let mut g = FrameGraph::new([LANES * if previous.is_some() { 4 } else { 8 }, ROWS]);
                let rest = g.input("Rest river", bytemuck::cast_slice(&packed).to_vec());
                let data = surface(&mut g, rest, time, previous);
                g.set_output(data);
                Ok(gpu
                    .execute(g.compile()?, &pool)?
                    .pixels
                    .chunks_exact(16)
                    .map(bytemuck::pod_read_unaligned)
                    .collect())
            };
        let start = read_surface(0., None)?;
        let end = read_surface(0.25, None)?;
        let offset = Vec3::new(2., 1., -3.);
        let prior = read_surface(0.25, Some((0., Mat4::from_translation(offset))))?;
        let mid = ((ROWS / 2) * LANES + LANES / 2) as usize;
        let p0 = Vec3::from_slice(&start[2 * mid][..3]);
        let p1 = Vec3::from_slice(&end[2 * mid][..3]);
        let traced = Vec3::from_slice(&prior[mid][..3]) - offset;
        assert!((p1 - p0).length() < 0.08, "surface should stay on the bed");
        assert!(traced.z < p1.z - 0.25, "history should trace upstream");
        assert!(
            (traced.x - center(traced.z)).abs() < width(traced.z) + 1.1,
            "traced water should remain inside the channel"
        );
        Ok(())
    }
}

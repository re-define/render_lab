use crate::scene::Mesh;
use glam::Vec3;

pub(crate) fn cube() -> Mesh {
    let mut mesh = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for (n, a, b) in [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, Vec3::Y, -Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (-Vec3::Y, Vec3::Z, -Vec3::X),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::X, -Vec3::Y),
    ] {
        let start = mesh.positions.len() as u32;
        for point in [n - a - b, n + a - b, n + a + b, n - a + b] {
            mesh.positions.push((point * 0.5).to_array());
            mesh.normals.push(n.to_array());
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
    }
    mesh
}

pub(crate) fn sphere(sides: u32, rings: u32) -> Mesh {
    let mut mesh = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for row in 0..=rings {
        let (radius, y) = (std::f32::consts::PI * row as f32 / rings as f32).sin_cos();
        for col in 0..sides {
            let (z, x) = (std::f32::consts::TAU * col as f32 / sides as f32).sin_cos();
            let n = Vec3::new(x * radius, y, z * radius);
            mesh.positions.push((n * 0.5).to_array());
            mesh.normals.push(n.to_array());
            if row < rings {
                let a = row * sides + col;
                let b = row * sides + (col + 1) % sides;
                if row > 0 {
                    mesh.indices.extend([a, b, a + sides]);
                }
                if row + 1 < rings {
                    mesh.indices.extend([b, b + sides, a + sides]);
                }
            }
        }
    }
    mesh
}

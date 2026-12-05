//! Painted freight slats, iron strapping and the dock's arrow stencil.
use crate::{
    assets::primitives,
    scene::{Entity, Id, Material, Texture, World},
};
use std::sync::Arc;

pub(crate) fn build(world: &mut World) -> (Id, Id) {
    let mut mesh = primitives::cube();
    for _ in 0..6 {
        mesh.uv.extend([[0., 1.], [1., 1.], [1., 0.], [0., 0.]]);
    }
    let mesh = world.spawn(Entity {
        name: "Freight crate panels".into(),
        mesh: Some(Arc::new(mesh)),
        ..Default::default()
    });
    const SIDE: u32 = 256;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let row = y / 42;
            let xf = x as f32;
            let yf = y as f32;
            let noise = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663)).rotate_left(11);
            let grain =
                (0.12 * xf + 0.8 * (0.035 * yf).sin() + 0.7 * (0.07 * xf + 0.4 * yf).sin()).sin();
            let light = grain * 8. + ((noise % 11) as f32) - 5. + (row % 3) as f32 * 5.;
            let mut c = [
                (127. + light) as u8,
                (84. + 0.7 * light) as u8,
                (47. + 0.5 * light) as u8,
            ];
            if y % 42 < 3 {
                c = [56, 41, 33];
            }
            for strip in [40, 211] {
                if x.abs_diff(strip) < 7 {
                    let shade = if x.abs_diff(strip) > 4 {
                        29
                    } else {
                        (noise % 9) as u8
                    };
                    c = [59 + shade, 68 + shade, 66 + shade];
                    if [12, 39, 83, 127, 171, 215, 245]
                        .iter()
                        .any(|&r| (x.abs_diff(strip)).pow(2) + y.abs_diff(r).pow(2) < 10)
                    {
                        c = [161, 155, 124];
                    }
                }
            }
            if (83..174).contains(&x) && (85..169).contains(&y) {
                c = if !(87..=169).contains(&x) || !(89..=164).contains(&y) {
                    [185, 164, 120]
                } else {
                    [218, 202, 158]
                };
                for stem in [112, 146] {
                    let dx = x.abs_diff(stem);
                    if (dx < 4 && (111..147).contains(&y))
                        || ((100..117).contains(&y) && dx < y - 99)
                    {
                        c = [50, 67, 70];
                    }
                }
                if (148..153).contains(&y) && (100..159).contains(&x) {
                    c = [50, 67, 70];
                }
            }
            rgba.extend([c[0], c[1], c[2], 255]);
        }
    }
    let texture = world.spawn(Entity {
        name: "Crate planking and handling stencil".into(),
        texture: Some(Arc::new(Texture {
            width: SIDE,
            height: SIDE,
            rgba,
        })),
        ..Default::default()
    });
    let material = world.spawn(Entity {
        name: "Oiled harbour timber and banding".into(),
        material: Some(Box::new(Material {
            texture: Some(texture),
            base_color: [1.; 4],
            metallic: 0.06,
            roughness: 0.75,
            ..Default::default()
        })),
        ..Default::default()
    });
    (mesh, material)
}

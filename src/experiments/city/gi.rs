//! Physical inputs for rays that hit the procedural city surfaces. UV.x identifies the surface.
use super::*;
use crate::{
    experiments::{restir, vegetation},
    scene::{Light, Texture},
};

pub(super) fn palette(w: &mut World) -> u64 {
    use super::blocks::Surface::*;
    // Average linear reflectance, roughness and metallic fraction across each procedural surface.
    let surfaces = [
        (Road, [0.12, 0.13, 0.13], 0.94, 0.),
        (Walk, [0.44, 0.43, 0.38], 0.87, 0.),
        (Glass, [0.17, 0.27, 0.31], 0.48, 0.12),
        (Brick, [0.37, 0.22, 0.15], 0.8, 0.),
        (Stone, [0.52, 0.50, 0.42], 0.76, 0.),
        (Roof, [0.225, 0.244, 0.241], 0.66, 0.),
        (Metal, [0.064, 0.091, 0.09], 0.58, 0.36),
        (Turf, [0.14, 0.24, 0.08], 0.96, 0.),
        (Awning, [0.30, 0.26, 0.15], 0.67, 0.),
        (Wood, [0.33, 0.18, 0.08], 0.74, 0.),
        (Lamp, [0.88, 0.80, 0.51], 0.64, 0.),
        (Sky, [0., 0., 0.], 1., 0.),
        (Trim, [0.53, 0.51, 0.44], 0.76, 0.),
        (Hills, [0.13, 0.18, 0.12], 0.96, 0.),
        (Reveal, [0.31, 0.29, 0.26], 0.83, 0.),
        (Brass, [0.40, 0.26, 0.10], 0.3, 0.90),
        (Pane, [0.10, 0.15, 0.17], 0.12, 0.),
        (Enamel, [0.30, 0.26, 0.15], 0.61, 0.),
    ];
    let width = Enamel as usize + 1;
    let mut rgba = vec![0; 8 * width];
    let (base, params) = rgba.split_at_mut(4 * width);
    let unorm = |v: f32| (255. * v).round() as u8;
    for (tag, rgb, r, m) in surfaces {
        let i = 4 * tag as usize;
        let [r8, g8, b8] = rgb.map(|c: f32| {
            unorm(if c <= 0.0031308 {
                12.92 * c
            } else {
                1.055 * c.powf(1. / 2.4) - 0.055
            })
        });
        base[i..i + 4].copy_from_slice(&[r8, g8, b8, 255]);
        params[i..i + 4].copy_from_slice(&[0, unorm(r), unorm(m), 255]);
    }
    w.spawn(Entity {
        name: "Urban physical surface palette".into(),
        texture: Some(Arc::new(Texture {
            width: width as u32,
            height: 2,
            rgba,
        })),
        ..Default::default()
    })
}
pub fn scene() -> Result<World> {
    let mut w = super::scene()?;
    for e in w.entities.values_mut() {
        if e.name == "Late afternoon sun" {
            e.local = Light::aiming(Vec3::new(0.68, -1., -0.41))?;
        }
        let Some(m) = &mut e.material else { continue };
        let Shading::Custom(program) = &mut m.shading else {
            continue;
        };
        match program.as_str() {
            "Vegetation pixels" => *program = "GI foliage".into(),
            "Tree bark" => *program = "GI bark".into(),
            _ => {}
        }
    }
    if let Some((id, raw)) = w.first_raw_component(vegetation::SETTING) {
        let mut cfg = vegetation::Settings::decode(raw)?;
        cfg.coarse_shadows = true;
        w.set_setting(id, vegetation::SETTING, serde_json::to_value(cfg)?);
    }
    restir::studies::enable_city(&mut w)?;
    Ok(w)
}

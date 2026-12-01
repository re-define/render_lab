//! Physical inputs for rays that hit the procedural city surfaces. UV.x identifies the surface.
use super::*;
use crate::{
    experiments::{restir, vegetation},
    scene::Light,
};

pub(super) fn palette(w: &mut World) -> u64 {
    use super::blocks::Surface::*;
    // Average linear reflectance, roughness and metallic fraction across each procedural surface.
    let surfaces: Vec<_> = [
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
    ]
    .into_iter()
    .map(|(tag, rgb, r, m)| (tag as usize, rgb, r, m))
    .collect();
    crate::assets::primitives::spawn_surface_palette(
        w,
        "Urban physical surface palette",
        Enamel as usize + 1,
        &surfaces,
    )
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

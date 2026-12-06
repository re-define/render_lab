//! Console commands for baked HDR IBL lighting settings.
use crate::{
    engine::Engine,
    render::ibl::{self, SETTING, View},
};
use anyhow::{Result, bail, ensure};
use std::sync::Arc;

pub(super) fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut cfg) = ibl::read(&engine.world)?;
    let args: Vec<_> = args.split_whitespace().collect();
    match args.as_slice() {
        ["ev", ev] => {
            cfg.exposure = ev.parse()?;
            ensure!(
                (-8. ..=8.).contains(&cfg.exposure),
                "ibl ev expects [-8, 8]"
            );
        }
        ["yaw", yaw] => {
            let degrees: f32 = yaw.parse()?;
            ensure!(degrees.is_finite(), "ibl yaw expects finite degrees");
            cfg.yaw = degrees.rem_euclid(360.).to_radians();
        }
        ["view", mode] => {
            cfg.view = match *mode {
                "combined" => View::Combined,
                "diffuse" => View::Diffuse,
                "specular" => View::Specular,
                _ => bail!("ibl view combined/diffuse/specular"),
            }
        }
        ["sky", "on"] => cfg.sky = true,
        ["sky", "off"] => cfg.sky = false,
        _ => bail!(
            "ibl ev EV · ibl yaw DEGREES · ibl view combined/diffuse/specular · ibl sky on/off"
        ),
    }
    let encoded = serde_json::to_value(cfg)?;
    // Use `set_setting` rather than `entities.get_mut` to preserve TypedPool and incremental journal.
    Arc::make_mut(&mut engine.world).set_setting(id, SETTING, encoded);
    Ok(format!("ibl {}", args.join(" ")))
}

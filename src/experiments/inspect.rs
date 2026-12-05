//! The desktop window and recording host consume scene-provided controls and observations.
use super::{cartoon, motion::silver, windward};
use crate::{
    engine::Engine,
    scene::{Id, World},
};
use anyhow::Result;

pub struct ControlGroup {
    pub label: String,
    pub buttons: Vec<(&'static str, String, bool)>,
}
pub fn controls(world: &World) -> Vec<ControlGroup> {
    let Some((_, settings)) = world.first_raw_component(cartoon::SETTING) else {
        return Vec::new();
    };
    let mode = settings["outline"].as_str().unwrap_or("off");
    let angle = settings["azimuth"].as_f64().unwrap_or_default();
    let sdf = settings["face_shadow"].as_bool() == Some(true);
    vec![
        ControlGroup {
            label: "Outline".into(),
            buttons: [
                ("Off", "off"),
                ("Image", "image"),
                ("Hull", "hull"),
                ("Edge quads", "quad"),
            ]
            .map(|(label, choice)| (label, format!("toon outline {choice}"), mode == choice))
            .into(),
        },
        ControlGroup {
            label: format!("Light {angle:.0}°"),
            buttons: vec![
                ("−15°", format!("toon light {}", angle - 15.), false),
                ("+15°", format!("toon light {}", angle + 15.), false),
                (
                    "Face SDF",
                    format!("toon sdf {}", if sdf { "off" } else { "on" }),
                    sdf,
                ),
            ],
        },
    ]
}
pub fn details(world: &World, target: Option<Id>) -> Result<Vec<String>> {
    Ok(
        silver::status_for(world, target)?.map_or_else(Vec::new, |p| {
            vec![
                format!(
                    "Motion · {} · sample {} · cost {:.3}",
                    p.clip, p.sample, p.cost
                ),
                format!("{} · {} poses scored", p.search, p.evaluated),
            ]
        }),
    )
}
pub fn activity(world: &World) -> Result<Option<(String, String)>> {
    Ok(silver::status(world)?.map(|s| {
        let text = format!("matched {} at sample {}", s.clip, s.sample);
        (s.clip, text)
    }))
}
pub fn population(engine: &Engine, extent: [u32; 2]) -> Option<serde_json::Value> {
    let world = &engine.world;
    let r = engine.residency.as_ref()?;
    (world.first_raw_component("lab.windward_reach").is_some()
        || world.first_raw_component("lab.highlands").is_some())
    .then(|| serde_json::json!(windward::residents::census(world, r, engine.camera, extent)))
}

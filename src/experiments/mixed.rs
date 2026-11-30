//! The scene selects its independent light producers through ECS settings.
use super::{ibl, restir};
use crate::scene::{Entity, Shading, World};
use anyhow::Result;

pub fn scene() -> Result<World> {
    let mut world = restir::scene::scene()?;
    for entity in world.entities.values_mut() {
        if let Some(material) = &mut entity.material {
            match entity.name.as_str() {
                "Blue ceramic" | "Iron oxide" => material.shading = Shading::Toon,
                "Ivory" => {
                    material.shading = Shading::Pbr;
                    material.roughness = 0.22;
                    material.metallic = 0.0;
                }
                "Teal ceramic" => {
                    material.shading = Shading::Pbr;
                    material.roughness = 0.14;
                    material.metallic = 1.0;
                }
                _ => material.shading = Shading::Pbr,
            }
        }
    }
    world.spawn(Entity {
        name: "Environment light settings".into(),
        components: [(
            ibl::SETTING.into(),
            serde_json::json!({
                "exposure": -4., "yaw": 0., "sky": false, "view": "combined",
            }),
        )]
        .into(),
        ..Default::default()
    });
    world.validate()?;
    Ok(world)
}

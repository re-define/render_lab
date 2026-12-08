//! Core vegetation material programs, GPU wind clock system, and aerial perspective feature.
use super::{RenderFeature, RenderFeatureContext};
use crate::{
    render::{
        MaterialCode, MaterialPrograms, SnapshotComponent,
        clusters::plant::{AtmospherePreset, PLANT_SETTING, PlantSettings, WindSystem},
        lighting, material_code,
        pipeline::composition::AerialPerspectiveEffect,
    },
    scene::{Shading, World},
};
use anyhow::Result;
use std::sync::Arc;

pub const SETTING: &str = PLANT_SETTING;
pub const SNAPSHOT: SnapshotComponent = SnapshotComponent::setting(SETTING);
pub const PROGRAM: &str = "Vegetation pixels";
pub const BARK: &str = "Tree bark";
pub const GROUND: &str = "Meadow ground";
pub const RIVER_GROUND: &str = "Riverbank soil";
pub const GI_PROGRAMS: [(&str, MaterialCode); 4] = [
    ("GI woodland soil", material_code!("gi_woodland_soil.comp")),
    ("GI limestone", material_code!("gi_limestone.comp")),
    ("GI foliage", material_code!("vegetation_material.comp")),
    ("GI bark", material_code!("vegetation_bark.comp")),
];

/// Register all vegetation & botanical GI shading programs referenced by `world` (idempotent).
pub fn register_materials(world: &World, registry: &mut MaterialPrograms) -> Result<()> {
    for (name, code) in GI_PROGRAMS {
        if world.entities.values().any(|e| {
            e.material
                .as_ref()
                .is_some_and(|m| matches!(&m.shading, Shading::Custom(k) if k == name))
        }) {
            registry.register_if_absent(name, code)?;
        }
    }
    registry.register_if_absent(PROGRAM, material_code!("vegetation_material.comp"))?;
    registry.register_if_absent(BARK, material_code!("vegetation_bark.comp"))?;
    if matches!(
        PlantSettings::read(world)?.1.preset,
        AtmospherePreset::River
    ) {
        registry.register_if_absent(RIVER_GROUND, material_code!("river_ground.comp"))?;
    } else {
        registry.register_if_absent(GROUND, material_code!("vegetation_ground.comp"))?;
    }
    Ok(())
}

/// Core [`RenderFeature`] providing vegetation shading programs, Cluster LOD + aerial perspective,
/// and the GPU wind simulation clock for any world declaring `lab.vegetation`.
pub struct VegetationFeature;

impl RenderFeature for VegetationFeature {
    fn id(&self) -> &'static str {
        "feature.vegetation"
    }

    fn snapshot_components(&self) -> &'static [SnapshotComponent] {
        const COMPONENTS: &[SnapshotComponent] = &[SNAPSHOT];
        COMPONENTS
    }

    fn register_materials(&self, world: &World, materials: &mut MaterialPrograms) -> Result<()> {
        if world.first_raw_component(SETTING).is_some() {
            register_materials(world, materials)?;
        }
        Ok(())
    }

    fn install(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        if world.first_raw_component(SETTING).is_none() {
            return Ok(());
        }
        if lighting::enabled_in_world(world, "forest") {
            ctx.geometry.clustered()?;
            ctx.geometry
                .install_effect(Arc::new(AerialPerspectiveEffect));
            ctx.schedule
                .add_frame_system("wind", Arc::new(WindSystem))?;
        }
        Ok(())
    }
}

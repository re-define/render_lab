use super::{clusters, terrain_tag};
use crate::{
    experiments::{assembly::Assembly, composition::SceneStage},
    render::{
        MeshId,
        vsm::{RECEIVER_ONLY, RegionalCasters, VsmConfig},
    },
    scene::{Entity, LightKind, World},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    finest_page_metres: f32,
    silhouette_triangles: usize,
}

fn receiver_only(entity: &Entity) -> bool {
    entity
        .components
        .get(RECEIVER_ONLY)
        .and_then(|v| v.as_bool())
        == Some(true)
}

pub(super) fn install(w: &World, a: &mut Assembly) -> Result<()> {
    let settings: Settings = crate::config::module(
        "windward-shadows.json",
        include_str!("../../../config/windward-shadows.json"),
    )?;
    ensure!(
        settings.finest_page_metres.is_finite()
            && settings.finest_page_metres > 0.
            && (8..=4096).contains(&settings.silhouette_triangles),
        "invalid regional shadow resolution"
    );
    let (&id, sun) = w
        .entities
        .iter()
        .find(|(_, e)| e.light.is_some_and(|l| l.kind == LightKind::Directional))
        .context("missing causeway sun")?;
    let world = if sun.parent.is_some() {
        w.transforms()?[&id]
    } else {
        sun.local
    };
    let sun = world.transform_vector3(glam::Vec3::Z).normalize();
    let cfg = VsmConfig {
        sun_direction: sun,
        base_metres: settings.finest_page_metres,
        history_seed: 0x5749_4e44_5653_4d00,
        max_updates: crate::streaming::settings::Settings::load()?.vsm_updates,
    };
    let bindings: Vec<clusters::RegionClusterBinding> = serde_json::from_value(
        w.first_raw_component(clusters::REGION_BINDINGS_SETTING)
            .context("missing regional shadow bindings")?
            .1
            .clone(),
    )?;

    let tags = bindings
        .iter()
        .filter(|b| {
            !terrain_tag(b.tag)
                && w.entities[&b.material]
                    .material
                    .as_ref()
                    .is_none_or(|m| m.solid_caster())
        })
        .map(|b| (b.tag, MeshId(b.mesh)))
        .collect::<BTreeMap<_, _>>();
    let mut meshes = tags.values().copied().collect::<BTreeSet<_>>();
    for e in w.entities.values().filter(|e| !receiver_only(e)).chain(
        w.regions
            .iter()
            .flat_map(|i| i.prototypes.iter().map(|p| &p.entity)),
    ) {
        if let Some(instance) = &e.instance {
            meshes.insert(MeshId(instance.mesh));
        }
    }
    let meshes = meshes
        .into_iter()
        .map(|id| {
            Ok((
                id,
                w.entities[&id.0]
                    .mesh
                    .clone()
                    .context("missing regional shadow mesh")?,
            ))
        })
        .collect::<Result<_>>()?;
    // The resident backdrop has its own terrain coverage. Its water/quay also reuse a cube
    // from interactive props, so filtering only by the mesh would admit kilometre-wide slabs.
    let backdrop = w
        .entities
        .iter()
        .filter_map(|(&id, e)| (e.instance.is_some() && receiver_only(e)).then_some(id))
        .collect();
    let map = RegionalCasters::new(cfg, tags, backdrop, meshes, settings.silhouette_triangles)?;
    a.visibility.layers.scene.push((
        SceneStage::Shadows,
        Box::new(move |g, s, layers, _| map.draw(g, s, layers)),
    ));
    Ok(())
}

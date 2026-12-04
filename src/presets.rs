//! Named experiments and file-backed scenes accepted by the executable and runtime map transitions.
use crate::{
    experiments::{
        citadel, city, effects, gaussian, hair, highlands, melbourne, mistwood, motion, texture,
        vegetation, windward,
    },
    import,
    render::clusters,
    scene::World,
};
use anyhow::{Result, bail, ensure};
use std::path::Path;

pub type SceneBuilder = fn() -> Result<World>;

pub const PRESETS: &[(&str, SceneBuilder)] = &[
    ("citadel", citadel::scene),
    ("highlands", highlands::scene),
    ("windward-reach", windward::scene),
    ("city", city::scene),
    ("city-gi", city::gi_scene),
    ("forest-library", vegetation::streaming::woodland),
    ("mistwood", mistwood::scene),
    ("silver-contact-duo", motion::silver::contact::duo_scene),
    ("hair", hair::scene),
    ("destruction", effects::destruction),
    ("texture", texture::scene),
    ("gaussian", || gaussian::scene(None)),
];

pub fn load_target(target: &str) -> Result<World> {
    let target = target.trim();
    ensure!(!target.is_empty(), "missing map name or scene file path");
    if target == "demo" {
        return Ok(World::demo());
    }
    if let Some((_, build)) = PRESETS.iter().find(|(key, _)| *key == target) {
        return build();
    }
    let path = Path::new(target);
    ensure!(
        path.exists(),
        "unknown preset or missing scene file {target:?}"
    );
    load("", Some(path), None)
}

pub fn load(name: &str, path: Option<&Path>, npcs: Option<usize>) -> Result<World> {
    if let Some(npcs) = npcs {
        ensure!(
            path.is_none() && matches!(name, "citadel" | "forest-library" | "mistwood"),
            "--npcs applies to a new citadel, forest-library or mistwood world"
        );
        return match name {
            "citadel" => citadel::scene_with_npcs(npcs),
            "mistwood" => mistwood::scene_with_population(Some(npcs)),
            "forest-library" => vegetation::streaming::woodland_population(
                vegetation::streaming::woodland_defaults()?.0,
                npcs,
            ),
            _ => unreachable!(),
        };
    }
    let Some(path) = path else {
        if name.is_empty() {
            return Ok(World::demo());
        }
        if let Some((_, build)) = PRESETS.iter().find(|(key, _)| *key == name) {
            return build();
        }
        if name == "melbourne" {
            bail!("melbourne requires --scene pointing to its cooked survey directory");
        }
        bail!("unknown experiment {name:?}; use --list-experiments");
    };
    let saved = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    match name {
        "gaussian" => gaussian::scene(Some(path)),
        "melbourne" => Ok(melbourne::world(path, false)?.0),
        "" | "clusters" => {
            let mut world = if saved {
                World::load(path)?
            } else {
                let mut world = World::default();
                import::import(&mut world, path)?;
                world
            };
            if name == "clusters" {
                clusters::prepare(&mut world)?;
            }
            Ok(world)
        }
        _ => bail!("--scene supports the default, clusters, melbourne and gaussian loaders"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn npc_override_requires_a_supported_world() {
        assert!(load("hair", None, Some(0)).is_err());
        assert!(load("forest-library", Some(Path::new("world.json")), Some(8)).is_err());
        assert!(load("citadel", Some(Path::new("world.json")), Some(8)).is_err());
        assert!(
            load(
                "forest-library",
                None,
                Some(vegetation::streaming::MAX_NPCS + 1)
            )
            .is_err()
        );
        assert!(load("citadel", None, Some(citadel::MAX_NPCS + 1)).is_err());
    }

    #[test]
    fn published_experiments_are_unique_and_documented() {
        let catalog = include_str!("../docs/experiment-catalog.md");
        let mut names = BTreeSet::new();
        for (name, _) in PRESETS {
            assert!(names.insert(*name), "duplicate experiment {name}");
            assert!(
                catalog.contains(&format!("`{name}`")),
                "missing experiment {name}"
            );
        }
    }
}

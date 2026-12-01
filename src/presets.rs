//! Named experiments and file-backed scenes accepted by the executable.
use anyhow::{Result, bail, ensure};
use render_lab::{
    experiments::{citadel, city, effects, gaussian, hair, motion, texture, vegetation},
    import,
    render::clusters,
    scene::World,
};
use std::path::Path;

type SceneBuilder = fn() -> Result<World>;

pub(super) const PRESETS: &[(&str, SceneBuilder)] = &[
    ("citadel", citadel::scene),
    ("city", city::scene),
    ("city-gi", city::gi_scene),
    ("forest-library", vegetation::streaming::woodland),
    ("river-forest", vegetation::river_forest),
    ("silver-contact-duo", motion::silver::contact::duo_scene),
    ("hair", hair::scene),
    ("destruction", effects::destruction),
    ("texture", texture::scene),
    ("gaussian", || gaussian::scene(None)),
];

pub(super) fn load(name: &str, path: Option<&Path>, npcs: Option<usize>) -> Result<World> {
    if let Some(npcs) = npcs {
        ensure!(
            path.is_none() && matches!(name, "citadel" | "forest-library"),
            "--npcs applies to a new citadel or forest-library world"
        );
        return match name {
            "citadel" => citadel::scene_with_npcs(npcs),
            "forest-library" => vegetation::streaming::woodland_population(
                vegetation::streaming::DEFAULT_PIXEL_ERROR,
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
        bail!("unknown experiment {name:?}; use --list-experiments");
    };
    let saved = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    match name {
        "gaussian" => gaussian::scene(Some(path)),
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
        _ => bail!("--scene supports the default, clusters and gaussian loaders"),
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

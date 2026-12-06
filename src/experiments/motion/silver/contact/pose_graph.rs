//! Bind shared UAF `PoseGraph` assets to Silver Wolf's motion bank, delegating caching and
//! validation to [`crate::animation::runtime::pose_graph`].
use super::*;
pub(super) use crate::animation::runtime::pose_graph::{
    EvalScratch as Scratch, POSE_GRAPH_ASSET as ASSET, PoseGraphCache, find_or_spawn_asset,
    validate_operators,
};
use crate::animation::{PoseGraph, PoseProgram};
use std::sync::LazyLock;

static DEFAULT: LazyLock<PoseGraph> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../../assets/motion/pose-graphs/default.json"
    ))
    .expect("bundled default pose graph")
});
static UPPER: LazyLock<PoseGraph> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../../assets/motion/pose-graphs/upper-body.json"
    ))
    .expect("bundled upper-body pose graph")
});

pub(super) fn spawn_upper_body_asset(w: &mut World) -> Id {
    let asset = w.spawn(crate::scene::Entity {
        name: "Upper-body overlay pose graph".into(),
        ..Default::default()
    });
    w.set_typed_component(asset, ASSET, UPPER.clone());
    asset
}

pub(super) fn at_start(t: &f64) -> bool {
    *t == 0.
}

pub(super) struct Programs(PoseGraphCache);

impl Programs {
    pub fn new(bank: &SilverMatcher) -> Result<Self> {
        Ok(Self(PoseGraphCache::new(
            &DEFAULT,
            &bank.channels,
            &bank.clips,
        )?))
    }

    pub fn refresh(&mut self, w: &World) {
        self.0.refresh(w);
    }

    pub fn resolve(
        &mut self,
        w: &World,
        id: Option<Id>,
        bank: &SilverMatcher,
    ) -> Result<Arc<PoseProgram>> {
        self.0.resolve(w, id, &bank.channels, &bank.clips)
    }
}

pub(super) fn command(w: &mut World, id: Id, arg: &str) -> Result<String> {
    let mut c = w
        .typed_component::<Contact>(id, SETTING)?
        .context("missing contact controller")?
        .into_owned();
    if arg.is_empty() {
        let graph = c
            .graph
            .map(|asset| {
                w.typed_component::<PoseGraph>(asset, ASSET)?
                    .context("missing pose graph asset")
                    .map(|g| g.into_owned())
            })
            .transpose()?;
        let graph = graph.as_ref().unwrap_or(&DEFAULT);
        return Ok(format!(
            "Actor {id} · graph {} · {} traits · {:.3} s · params {} · injections {}",
            c.graph
                .map_or_else(|| "default".into(), |id| id.to_string()),
            graph.traits.len(),
            c.graph_seconds,
            c.parameters.values.len(),
            c.injections.len()
        ));
    }
    let next = match arg {
        "default" => None,
        other => {
            let graph = if other == "upper" {
                UPPER.clone()
            } else {
                let file = other
                    .strip_prefix("load ")
                    .context("contact graph default | upper | load FILE.json")?
                    .trim()
                    .trim_matches('"');
                serde_json::from_slice(
                    &std::fs::read(file).with_context(|| format!("read pose graph {file}"))?,
                )?
            };
            let index: Index = serde_json::from_str(INDEX)?;
            validate_operators(w, &graph.compile(&index.bones, &index.clip_ranges()?)?)?;
            if graph == *DEFAULT {
                None
            } else {
                Some(find_or_spawn_asset(w, "Character pose graph", graph)?)
            }
        }
    };
    if c.graph != next {
        c.graph = next;
        c.graph_seconds = 0.;
        c.graph_phases.clear();
        w.set_typed_component(id, SETTING, c);
    }
    Ok(format!(
        "Actor {id} · pose graph {}",
        next.map_or_else(|| "default".into(), |id| id.to_string())
    ))
}

#[cfg(test)]
mod tests;

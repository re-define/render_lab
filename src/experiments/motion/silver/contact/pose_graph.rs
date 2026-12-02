//! Bind shared UAF `PoseGraph` (`TraitStack`) assets to Silver Wolf's motion bank.
use super::*;
use crate::animation::{EvaluationPlan, PoseGraph, PoseProgram, SampleCache, SyncGroupTable};
use std::sync::LazyLock;

pub(super) const ASSET: &str = "lab.animation.pose_graph.asset";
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

pub(super) struct Programs {
    default: Arc<PoseProgram>,
    assets: BTreeMap<Id, Arc<PoseProgram>>,
    version: Option<(Arc<()>, u64, u64)>,
}

fn validate_operators(w: &World, program: &PoseProgram) -> Result<()> {
    use crate::animation::{
        FOOT_PLACEMENT, HAND_IK, PHYSICAL_LIMBS, PROCEDURAL_REGISTRY, ProceduralRegistry,
    };
    let registry = w
        .simulation_resources
        .get(PROCEDURAL_REGISTRY)
        .and_then(|r| r.downcast_ref::<ProceduralRegistry>());
    program.validate_procedural(|name| {
        matches!(name, FOOT_PLACEMENT | HAND_IK | PHYSICAL_LIMBS)
            || registry.is_some_and(|r| r.get(name).is_some())
    })
}

impl Programs {
    pub fn new(bank: &SilverMatcher) -> Result<Self> {
        Ok(Self {
            default: Arc::new(DEFAULT.compile(&bank.channels, &bank.clips)?),
            assets: Default::default(),
            version: None,
        })
    }

    pub fn refresh(&mut self, w: &World) {
        let generation = w.binding_version(ASSET);
        let topology = w.entities.hierarchy_revision();
        if self.version.as_ref().is_none_or(|(src, v, h)| {
            *v != generation || *h != topology || !Arc::ptr_eq(src, w.entities.hierarchy_source())
        }) {
            self.assets.clear();
            self.version = Some((w.entities.hierarchy_source().clone(), generation, topology));
        }
    }

    pub fn resolve(
        &mut self,
        w: &World,
        id: Option<Id>,
        bank: &SilverMatcher,
    ) -> Result<Arc<PoseProgram>> {
        let Some(id) = id else {
            return Ok(self.default.clone());
        };
        if let Some(p) = self.assets.get(&id) {
            return Ok(p.clone());
        }
        let graph = w
            .typed_component::<PoseGraph>(id, ASSET)?
            .with_context(|| format!("missing pose graph asset {id}"))?;
        let p = Arc::new(
            graph
                .compile(&bank.channels, &bank.clips)
                .with_context(|| format!("bind pose graph asset {id}"))?,
        );
        validate_operators(w, &p)?;
        self.assets.insert(id, p.clone());
        Ok(p)
    }
}

#[derive(Default)]
pub(super) struct Scratch {
    pub pose: PoseScratch,
    pub clips: SampleCache,
    pub plan: EvaluationPlan,
    pub sync: SyncGroupTable,
    pub solid_boxes: Vec<Mat4>,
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
                let mut found = None;
                for &asset in w.entities.component_owners(ASSET) {
                    if w.typed_component::<PoseGraph>(asset, ASSET)?
                        .is_some_and(|g| *g == graph)
                    {
                        found = Some(asset);
                        break;
                    }
                }
                Some(found.unwrap_or_else(|| {
                    let asset = w.spawn(crate::scene::Entity {
                        name: "Character pose graph".into(),
                        ..Default::default()
                    });
                    w.set_typed_component(asset, ASSET, graph);
                    asset
                }))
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

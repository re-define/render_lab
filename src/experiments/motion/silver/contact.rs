//! Silver Wolf traverses a maintenance course and operates a contact station,
//! driven by the UAF (`PoseProgram` + `EvaluationPlan`) animation architecture.
#[cfg(test)]
mod bench;
#[cfg(test)]
mod collision;
mod commands;
mod course;
mod display_pose;
mod fixture;
mod ik;
mod modes;
pub mod patrol;
mod physical_pose;
mod population;
mod pose_graph;
mod rig;
mod setup;
mod stage;
#[cfg(test)]
mod tests;
mod traversal;

pub use commands::command;
pub(crate) use population::patrol_world;
pub(in crate::experiments) use population::{CitadelRole, citadel_population};
pub use setup::{duo_scene, scene};

use super::*;
use crate::{
    animation::{
        FingerOverride, FootAnchor as Foot, HumanoidRig, InertialState, InjectedPose, LayerPhases,
        ParameterBag, PhysicalLimbs, PoseScratch, RigMap, RigPose, SimLod, TransformTRS,
        children_map,
    },
    engine::Schedule,
    movement::character::{
        CHARACTER_BODY, CharacterBody, GripSupport, Launch, PROPOSED, ProposedMotion, RESOLVED,
        ResolvedMotion,
    },
    physics::{SPRING, Spring, TURNTABLE},
    render::Camera,
};
#[cfg(test)]
use rig::FINGERTIP;
#[cfg(test)]
use setup::bind_actor;
use setup::{bind_program, camera, target_point};
use std::{collections::BTreeMap, time::Duration};

pub const SETTING: &str = "lab.silver_wolf.contact";
pub(in crate::experiments) const MODULE: SceneModule = SceneModule {
    root_writers: &[
        crate::scene::RootWriter::new(SETTING, MotionPolicy::DYNAMIC),
        crate::scene::RootWriter::new(SPRING, MotionPolicy::DYNAMIC),
        crate::scene::RootWriter::new(TURNTABLE, MotionPolicy::MOVING_COLLIDER),
    ],
    key: SETTING,
    primary: Primary::Simulation,
    restore: Some(hydrate_contact),
    install: |w, a| {
        let players = w.entities.component_owners(PLAYER);
        for id in w.entities.component_owners(SETTING) {
            ensure!(
                players.binary_search(id).is_ok(),
                "contact entity {id} needs a Silver Wolf motion player"
            );
        }
        let (id, _) = w
            .first_raw_component(SETTING)
            .context("missing contact rig")?;
        let c = w
            .typed_component::<Contact>(id, SETTING)?
            .context("missing contact state")?;
        a.camera = if c.course.is_some() {
            course::camera("wide")
        } else {
            Some(camera(None))
        };
        Ok(())
    },
};

fn rebase_contact(w: &mut World, id: Id, shift: Vec3) -> Result<()> {
    let Some(contact) = w.typed_component::<Contact>(id, SETTING)? else {
        return Ok(());
    };
    if contact.play.is_none() && contact.patrol_points.is_none() {
        return Ok(());
    }
    let mut contact = contact.into_owned();
    if let Some(play) = &mut contact.play {
        play.rebase(shift);
    }
    if let Some(points) = &mut contact.patrol_points {
        for p in points {
            *p -= shift;
        }
    }
    w.set_typed_component(id, SETTING, contact);
    Ok(())
}

fn hydrate_contact(w: &mut World) -> Result<()> {
    w.register_region_rebase(rebase_contact);
    w.hydrate_components::<crate::physics::BoxCollider>(crate::physics::COLLIDER)?;
    w.hydrate_components::<crate::animation::PoseGraph>(pose_graph::ASSET)?;
    w.hydrate_components::<Contact>(SETTING)?;
    w.hydrate_components::<CharacterBody>(CHARACTER_BODY)?;
    w.hydrate_components::<Spring>(SPRING)?;
    w.hydrate_components::<f32>(TURNTABLE)?;
    for actor in w.entities.component_owners(SETTING).to_vec() {
        let c = w
            .typed_component::<Contact>(actor, SETTING)?
            .context("missing saved rig")?;
        c.parameters.validate()?;
        if let Some(plate) = c.plate {
            ensure!(w.entities.contains_key(&plate), "missing contact plate");
            ensure!(
                w.entities.has_component(plate, SPRING),
                "missing contact plate spring"
            );
        }
        ensure!(
            w.entities.has_component(actor, CHARACTER_BODY),
            "missing character body"
        );
    }
    Ok(())
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct PoseBinding {
    bones: Vec<Id>,
    hip_origin: Vec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rig: Option<Arc<RigMap>>,
    hierarchy: Vec<(Id, Option<Id>)>,
    finger: Option<FingerOverride>,
    floor: Id,
    plate: Option<Id>,
    target: Id,
    course: Option<course::Fixtures>,
}

impl PoseBinding {
    fn matches(&self, player: &State, contact: &Contact) -> bool {
        self.bones == player.bones
            && self.rig == player.rig
            && self.hip_origin == player.hip_origin
            && self.finger == contact.finger
            && self.floor == contact.floor
            && self.plate == contact.plate
            && self.target == contact.target
            && self.course == contact.course
    }
}

fn empty_params(bag: &ParameterBag) -> bool {
    bag.values.is_empty()
}

fn is_full_lod(lod: &SimLod) -> bool {
    *lod == SimLod::Full
}

#[derive(Clone, Serialize, Deserialize)]
struct Contact {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    graph: Option<Id>,
    #[serde(default, skip_serializing_if = "pose_graph::at_start")]
    graph_seconds: f64,
    #[serde(default, skip_serializing_if = "LayerPhases::is_empty")]
    graph_phases: LayerPhases,
    #[serde(default, skip_serializing_if = "empty_params")]
    parameters: ParameterBag,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    injections: BTreeMap<String, InjectedPose>,
    #[serde(default, skip_serializing_if = "is_full_lod")]
    active_lod: SimLod,
    #[serde(skip)]
    lod_transition: Option<InertialState>,
    #[serde(skip)]
    prev_lod_pose: Option<(f32, Arc<[TransformTRS]>)>,
    #[serde(skip)]
    coarse_parity: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_binding: Option<Arc<PoseBinding>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finger: Option<FingerOverride>,
    #[serde(default)]
    course: Option<course::Fixtures>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    actions: Option<Arc<profile::Actions>>,
    #[serde(default)]
    section: traversal::Section,
    #[serde(default)]
    play: Option<traversal::Playback>,
    floor: Id,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    plate: Option<Id>,
    target: Id,
    rest_y: f32,
    feet: [Foot; 2],
    #[serde(default)]
    palm_load: f32,
    /// Fraction of body weight supported by the rail at full physical contact.
    #[serde(default = "default_grip_fraction")]
    grip_fraction: f32,
    pelvis: f32,
    reach: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    patrol_waypoint: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    patrol_points: Option<[Vec3; 4]>,
    #[serde(skip)]
    foot_residual: patrol::FootResidual,
    auto_walk: bool,
    foot_ik: bool,
    hand_ik: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    physical_pose: Option<Arc<PhysicalLimbs>>,
    source: Arc<Vec<TransformTRS>>,
    error_m: f32,
}

fn default_grip_fraction() -> f32 {
    0.35
}

struct Stage {
    blend_joints: Vec<Box<[usize]>>,
    program: Arc<crate::animation::PoseProgram>,
    binding: Arc<PoseBinding>,
    actor: Id,
    ancestors: Vec<Id>,
    rig: HumanoidRig,
    action_rig: Option<traversal::ActionRig>,
    target: fixture::Fixture,
    rail: Option<fixture::Fixture>,
}

/// Character motion, contacts and pose feedback advance on this clock. Additional
/// gameplay systems can order themselves relative to these producers by system key.
pub fn character_clock() -> crate::engine::FixedDomain {
    crate::engine::FixedDomain {
        name: "character",
        step: Duration::from_secs_f64(1. / 60.),
        max_steps: 8,
    }
}

type Actors = BTreeMap<Id, Arc<Stage>>;
type CharacterSystems = crate::engine::BoundSystems<Actors>;

pub(super) fn register(w: &World, schedule: &mut Schedule, bank: Arc<SilverMatcher>) -> Result<()> {
    let mut systems = CharacterSystems::default();
    stage::register_motion(&mut systems, bank.clone());
    crate::movement::character::install(
        w,
        schedule,
        crate::movement::character::CharacterPhysics::new(character_clock(), &[PLAYER])
            .with_actor_component(SETTING),
    )?;
    display_pose::register(&mut systems, bank.clone());
    struct Bindings {
        topology: Option<(Arc<()>, u64)>,
        actors: Actors,
        programs: pose_graph::Programs,
    }
    let cached = std::sync::Mutex::new(Bindings {
        topology: None,
        actors: Actors::new(),
        programs: pose_graph::Programs::new(&bank)?,
    });
    systems.install(schedule, character_clock(), w, SETTING, move |w| {
        let topology = w.entities.hierarchy_revision();
        let mut prior = cached.lock().expect("character binding cache");
        prior.programs.refresh(w);
        let mut actors = Actors::new();
        let children = std::cell::OnceCell::new();
        for &actor in w.entities.component_owners(SETTING) {
            let contact = w
                .typed_component::<Contact>(actor, SETTING)?
                .context("missing contact")?;
            let program = prior.programs.resolve(w, contact.graph, &bank)?;
            if prior.topology.as_ref().is_some_and(|(source, rev)| {
                *rev == topology && Arc::ptr_eq(source, w.entities.hierarchy_source())
            }) && let Some(stage) = prior.actors.get(&actor)
                && Arc::ptr_eq(&program, &stage.program)
                && stage
                    .binding
                    .matches(player(w, actor)?.as_ref(), contact.as_ref())
            {
                traversal::validate_actions(
                    contact
                        .actions
                        .as_deref()
                        .unwrap_or(&profile::DEFAULT.actions),
                )?;
                actors.insert(actor, stage.clone());
                continue;
            }
            actors.insert(
                actor,
                Arc::new(bind_program(
                    program,
                    w,
                    actor,
                    children.get_or_init(|| children_map(&w.entities)),
                )?),
            );
        }
        prior.topology = Some((w.entities.hierarchy_source().clone(), topology));
        prior.actors = actors.clone();
        let versions = [
            w.binding_version(PLAYER),
            w.binding_version(SETTING),
            w.binding_version(pose_graph::ASSET),
            w.binding_version(SPRING),
        ];
        let current = move |w: &World| {
            Ok(versions
                == [
                    w.binding_version(PLAYER),
                    w.binding_version(SETTING),
                    w.binding_version(pose_graph::ASSET),
                    w.binding_version(SPRING),
                ])
        };
        Ok((actors, Box::new(current)))
    })
}

//! Scene construction, course collider wiring, and stage binding for `silver-contact`.
use super::*;
use crate::physics::{BoxCollider, BoxSurface, COLLIDER};

pub(super) fn camera(contact: Option<Vec3>) -> Camera {
    if let Some(point) = contact {
        Camera {
            target: point + Vec3::new(0.15, -0.02, -0.17),
            distance: 0.91,
            yaw: -1.80,
            pitch: 0.10,
            near_floor: 0.,
        }
    } else {
        Camera {
            target: Vec3::new(0., 0.78, -0.09),
            distance: 2.52,
            yaw: -1.08,
            pitch: 0.12,
            near_floor: 0.,
        }
    }
}

pub(super) fn target_point(model: Mat4) -> Vec3 {
    model.transform_point3(Vec3::NEG_Z * 0.5)
}

#[cfg(test)]
pub(super) fn bind_actor(w: &World, actor: Id, children: &BTreeMap<Id, Vec<Id>>) -> Result<Stage> {
    let bank = SilverMatcher::load()?;
    let graph = w
        .typed_component::<Contact>(actor, SETTING)?
        .context("missing contact")?
        .graph;
    let program = pose_graph::Programs::new(&bank)?.resolve(w, graph, &bank)?;
    bind_program(program, w, actor, children)
}

pub(super) fn bind_program(
    program: Arc<crate::animation::PoseProgram>,
    w: &World,
    actor: Id,
    children: &BTreeMap<Id, Vec<Id>>,
) -> Result<Stage> {
    let c = w
        .typed_component::<Contact>(actor, SETTING)?
        .context("missing contact state")?;
    c.parameters.validate()?;
    ensure!(
        c.play
            .is_none_or(|p| c.course.is_some() && p.valid(c.section)),
        "invalid saved traversal playback"
    );
    w.typed_component::<CharacterBody>(actor, CHARACTER_BODY)?
        .context("missing character body")?
        .validate()?;
    ensure!(
        c.graph_seconds.is_finite() && c.graph_seconds >= 0.,
        "invalid saved pose graph time"
    );
    if let Some(layer) = &c.physical_pose {
        layer.validate()?;
    }
    ensure!(
        (0.0..=1.0).contains(&c.grip_fraction),
        "invalid grip weight fraction"
    );
    if let Some(plate) = c.plate {
        ensure!(
            w.entities
                .get(&plate)
                .is_some_and(|p| p.parent == w.entities[&actor].parent),
            "reactive spring plate and character need a common parent frame"
        );
    }
    let mut ancestors = Vec::new();
    let mut cursor = w.entities[&actor].parent;
    while let Some(p) = cursor {
        ancestors.push(p);
        cursor = w.entities.get(&p).and_then(|e| e.parent);
    }
    let target = fixture::Fixture::bind(w, actor, c.target)?;
    let rail = c
        .course
        .map(|f| fixture::Fixture::bind(w, actor, f.rail))
        .transpose()?;
    traversal::validate_actions(c.actions.as_deref().unwrap_or(&profile::DEFAULT.actions))?;
    let rig = rig::bind(w, actor, children)?;
    let action_rig = c
        .course
        .map(|_| traversal::ActionRig::bind(w, actor, &rig))
        .transpose()?;
    ensure!(
        c.source.is_empty() || c.source.len() == rig.corrected.len(),
        "invalid saved contact pose"
    );
    let state = player(w, actor)?;
    let binding = Arc::new(PoseBinding {
        bones: state.bones.clone(),
        hip_origin: state.hip_origin,
        rig: state.rig.clone(),
        hierarchy: rig
            .ids
            .iter()
            .map(|&id| (id, w.entities[&id].parent))
            .collect(),
        finger: c.finger.clone(),
        floor: c.floor,
        plate: c.plate,
        target: c.target,
        course: c.course,
    });
    let blend_joints = program
        .operations()
        .iter()
        .filter_map(|op| {
            if let crate::animation::Operation::Blend(layers) = op {
                Some(
                    rig.affected(
                        layers
                            .iter()
                            .flat_map(|l| l.channels.iter().map(|&(channel, _)| channel)),
                    ),
                )
            } else {
                None
            }
        })
        .collect();
    Ok(Stage {
        blend_joints,
        program,
        binding,
        actor,
        ancestors,
        rig,
        action_rig,
        target,
        rail,
    })
}

/// Both lanes use Silver Wolf geometry. The second rig has a longer wrist chain and explicit fingertip.
#[cfg(test)]
pub fn duo_scene() -> Result<World> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut world = population::populated_world(2, &pool, true)?;
    world.register_region_rebase(super::rebase_contact);
    let second = world.entities.component_owners(PLAYER)[1];
    population::alternate_rig(&mut world, second)?;
    world.validate()?;
    Ok(world)
}

pub fn scene() -> Result<World> {
    crate::movement::validate_configuration()?;
    let mut w = super::super::scene()?;
    w.register_region_rebase(super::rebase_contact);
    let actor = actor(&w).context("missing Silver Wolf")?;
    w.entities.get_mut(&actor).unwrap().local = Mat4::from_translation(Vec3::new(0., 0., -3.89));
    w.set_typed_component(
        actor,
        CHARACTER_BODY,
        CharacterBody::new(w.entities[&actor].local.w_axis.truncate()),
    );
    let (floor, plate, target, fixtures) = course::build(&mut w);
    install_course_shapes(&mut w, floor, plate, Some(fixtures))?;
    w.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    w.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
    w.set_motion_policy(floor, MotionPolicy::MOVING_COLLIDER)?;
    for id in [fixtures.landing, fixtures.station, fixtures.ramp]
        .into_iter()
        .chain(fixtures.service)
    {
        w.set_motion_policy(id, MotionPolicy::FIXED_COLLIDER)?;
    }
    w.set_spring(plate, Spring::new(0.10))?;
    w.set_typed_component(
        actor,
        SETTING,
        Contact {
            graph: None,
            graph_seconds: 0.,
            graph_phases: Default::default(),
            parameters: Default::default(),
            injections: Default::default(),
            active_lod: SimLod::Full,
            lod_transition: None,
            prev_lod_pose: None,
            last_eval_step: 0,
            source_binding: None,
            finger: None,
            floor,
            plate: Some(plate),
            target,
            course: Some(fixtures),
            actions: Some(Arc::new(profile::DEFAULT.actions.clone())),
            section: Default::default(),
            play: None,
            rest_y: 0.10,
            feet: Default::default(),
            palm_load: 0.,
            grip_fraction: default_grip_fraction(),
            pelvis: 0.,
            reach: 0.,
            patrol_waypoint: None,
            patrol_points: None,
            foot_residual: Default::default(),
            auto_walk: true,
            foot_ik: true,
            hand_ik: true,
            physical_pose: None,
            source: Default::default(),
            error_m: 0.,
        },
    );
    w.validate()?;
    Ok(w)
}

fn install_course_shapes(
    w: &mut World,
    floor: Id,
    plate: Id,
    course: Option<course::Fixtures>,
) -> Result<()> {
    let mut set = |id, surface| -> Result<()> {
        ensure!(w.entities.contains_key(&id), "missing course collider");
        if !w.entities.has_component(id, COLLIDER) {
            w.set_box_collider(
                id,
                BoxCollider {
                    surface,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    };
    for id in [floor, plate] {
        set(id, BoxSurface::Platform)?;
    }
    if let Some(f) = course {
        for id in [f.landing, f.station, f.ramp].into_iter().chain(f.service) {
            set(id, BoxSurface::Platform)?;
        }
        set(f.rail, BoxSurface::Anchor)?;
    }
    Ok(())
}

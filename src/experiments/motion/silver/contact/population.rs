//! Populate separate simulation lanes while sharing meshes, materials and animation data.
use super::*;
use std::collections::BTreeSet;

pub(super) fn populated_world(
    n: usize,
    pool: &rayon::ThreadPool,
    show_lanes: bool,
) -> Result<World> {
    populate(n, pool, show_lanes, None)
}

pub(crate) fn patrol_world(n: usize, place: fn(usize) -> Mat4) -> Result<World> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    populate(n, &pool, false, Some(place))
}

#[derive(Clone, Copy)]
pub(in crate::experiments) enum CitadelRole {
    /// Full obstacle course (`jump.bin`, palm-braced `vault.bin`, `duck.bin`, Hand-IK console + `Spring` plate).
    Parkour { lane: Mat4 },
    /// 4-waypoint patrol crossing a visible yielding `Spring` footbridge over water channels.
    SpringBridge { lane: Mat4 },
    /// Stadium-loop sidewalk promenade (`reach` >= 7.0 m) with RVO avoidance + optional UAF upper-body overlay & heterogeneous rig.
    Promenade {
        lane: Mat4,
        reach: f32,
        upper_body_overlay: bool,
        heterogeneous_rig: bool,
    },
}

/// Spawn a multi-cohort population sharing one set of Silver Wolf meshes, textures, face SDF, and motion bank.
pub(in crate::experiments) fn citadel_population(roles: &[CitadelRole]) -> Result<World> {
    let n = roles.len();
    ensure!(n > 0, "citadel_population requires at least one role");
    ensure!(
        matches!(roles[0], CitadelRole::Parkour { .. }),
        "roles[0] must be a Parkour lane so seed 0 reuses prototype course fixtures cleanly"
    );
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut initial = Arc::new(scene()?);
    let mut schedule = Schedule::default();
    install(&initial, &mut schedule)?;
    let actor = super::actor(&initial).unwrap();
    let prototype = initial
        .typed_component::<Contact>(actor, SETTING)?
        .unwrap()
        .into_owned();

    let mut full_supports = vec![prototype.floor, prototype.target];
    if let Some(plate) = prototype.plate {
        full_supports.push(plate);
    }
    if let Some(f) = prototype.course {
        full_supports.extend([f.landing, f.station, f.ramp, f.rail, f.gate]);
        full_supports.extend(f.service);
    }
    let course_meshes: Vec<_> = [prototype.floor, prototype.target]
        .into_iter()
        .filter_map(|id| initial.entities[&id].instance.as_ref().map(|p| p.mesh))
        .collect();

    let mut actor_nodes = BTreeSet::new();
    let mut full_nodes = BTreeSet::new();
    for (&id, ent) in &initial.entities {
        let mut at = Some(id);
        let mut in_actor = false;
        while let Some(k) = at {
            if k == actor {
                in_actor = true;
                break;
            }
            at = initial.entities[&k].parent;
        }
        if in_actor || ent.skin.is_some() || ent.skin_binding.is_some() {
            actor_nodes.insert(id);
            full_nodes.insert(id);
        } else if ent
            .instance
            .as_ref()
            .is_some_and(|part| course_meshes.contains(&part.mesh))
        {
            full_nodes.insert(id);
        }
    }
    full_nodes.extend(&full_supports);

    let prototype_parts = initial
        .entities
        .values()
        .filter(|e| e.instance.is_some() && e.skin_binding.is_some())
        .count();

    let parkour_count = roles
        .iter()
        .filter(|r| matches!(r, CitadelRole::Parkour { .. }))
        .count();
    let phases = parkour_count.clamp(1, 20);
    let mut seeds = vec![initial.clone()];
    for _ in 1..phases {
        for _ in 0..24 {
            schedule.tick(&mut initial, 1. / 60., &pool)?;
        }
        seeds.push(initial.clone());
    }

    let mut w = (*seeds[0]).clone();
    let needs_upper = roles.iter().any(|r| {
        matches!(
            r,
            CitadelRole::Promenade {
                upper_body_overlay: true,
                ..
            }
        )
    });
    let upper_graph = needs_upper.then(|| pose_graph::spawn_upper_body_asset(&mut w));

    for (i, &role) in roles.iter().enumerate() {
        let is_parkour = matches!(role, CitadelRole::Parkour { .. });
        let is_bridge = matches!(role, CitadelRole::SpringBridge { .. });
        let seed = &seeds[i % phases];

        let mut active_nodes = if is_parkour {
            full_nodes.clone()
        } else {
            let mut sub = actor_nodes.clone();
            sub.insert(prototype.floor);
            sub.insert(prototype.target);
            if is_bridge && let Some(plate) = prototype.plate {
                sub.insert(plate);
            }
            sub
        };
        if i == 0 {
            active_nodes = full_nodes.clone();
        }

        let mut ids = BTreeMap::new();
        for &k in &active_nodes {
            let dst = if i == 0 {
                k
            } else {
                w.spawn(Entity::default())
            };
            ids.insert(k, dst);
        }
        let map = |id| ids[&id];
        let lane_xf = match role {
            CitadelRole::Parkour { lane }
            | CitadelRole::SpringBridge { lane }
            | CitadelRole::Promenade { lane, .. } => lane,
        };
        let lane = w.spawn(Entity {
            local: lane_xf,
            ..Default::default()
        });

        for &k in &active_nodes {
            let mut row = seed.entities[&k].clone();
            row.parent = Some(
                row.parent
                    .map_or(lane, |v| ids.get(&v).copied().unwrap_or(v)),
            );
            if let Some(s) = &mut row.skin {
                for j in &mut s.joints {
                    *j = map(*j);
                }
            }
            row.skin_binding = row.skin_binding.map(map);
            let policy = seed
                .entities
                .has_component(k, MOTION_POLICY)
                .then(|| seed.motion_policy(k, MotionPolicy::STATIC))
                .transpose()?;
            let collider = seed
                .typed_component::<crate::physics::BoxCollider>(k, crate::physics::COLLIDER)?
                .map(|c| *c);
            row.components.remove(MOTION_POLICY);
            row.components.remove(crate::physics::COLLIDER);
            w.entities.insert(map(k), row);
            if let Some(policy) = policy {
                w.set_motion_policy(map(k), policy)?;
            }
            if let Some(collider) = collider {
                w.set_box_collider(map(k), collider)?;
            }
        }

        let actor_id = map(actor);
        let mut p = player(seed, actor)?.into_owned();
        p.bones.iter_mut().for_each(|b| *b = map(*b));
        let mut c = seed
            .typed_component::<Contact>(actor, SETTING)?
            .unwrap()
            .into_owned();
        let mut b = seed
            .typed_component::<CharacterBody>(actor, CHARACTER_BODY)?
            .unwrap()
            .into_owned();

        match role {
            CitadelRole::Parkour { .. } => {
                b.remap_supports(map);
                if let Some(old) = seed.typed_component::<ResolvedMotion>(actor, RESOLVED)? {
                    let mut resolved = old.into_owned();
                    resolved.support = resolved.support.map(map);
                    resolved.surfaces = Arc::default();
                    w.set_typed_component(actor_id, RESOLVED, resolved);
                }
                if let Some(old) = seed.typed_component::<ProposedMotion>(actor, PROPOSED)? {
                    let mut proposed = *old;
                    if let Some(grip) = &mut proposed.grip {
                        grip.support = map(grip.support);
                    }
                    w.set_typed_component(actor_id, PROPOSED, proposed);
                }
                c.finger.iter_mut().for_each(|m| m.joint = map(m.joint));
                if let Some(plate) = prototype.plate {
                    let spring = seed
                        .typed_component::<Spring>(plate, SPRING)?
                        .unwrap()
                        .into_owned();
                    w.set_typed_component(map(plate), SPRING, spring);
                }
                for foot in &mut c.feet {
                    foot.anchor = foot.anchor.map(|(k, pt)| (map(k), pt));
                }
                c.floor = map(c.floor);
                c.plate = c.plate.map(map);
                c.target = map(c.target);
                c.course = c.course.map(|f| course::Fixtures {
                    landing: map(f.landing),
                    station: map(f.station),
                    ramp: map(f.ramp),
                    service: f.service.map(map),
                    rail: map(f.rail),
                    gate: map(f.gate),
                });
                if let Some(service_id) = c.course.and_then(|f| f.service)
                    && let Some(ent) = w.entities.get_mut(&service_id)
                {
                    // Fit within the 3.85 m Citadel Parkour lane pitch so adjacent pit floors never overlap.
                    ent.local = Mat4::from_scale_rotation_translation(
                        Vec3::new(3.55, 0.12, 9.2),
                        Quat::IDENTITY,
                        Vec3::new(0.45, -0.91, 0.10),
                    );
                }
                if let Some(binding) = &mut c.source_binding {
                    let binding = Arc::make_mut(binding);
                    binding.bones.clone_from(&p.bones);
                    for (joint, parent) in &mut binding.hierarchy {
                        *joint = map(*joint);
                        *parent = w.entities[joint].parent;
                    }
                    binding.finger.clone_from(&c.finger);
                    (binding.floor, binding.plate, binding.target, binding.course) =
                        (c.floor, c.plate, c.target, c.course);
                }
                w.set_typed_component(actor_id, PLAYER, p);
                w.set_typed_component(actor_id, SETTING, c);
                w.set_typed_component(actor_id, CHARACTER_BODY, b);
            }
            CitadelRole::SpringBridge { .. } => {
                let floor_id = map(prototype.floor);
                let target_id = map(prototype.target);
                let plate_id = map(prototype.plate.expect("spring bridge plate"));
                {
                    let floor_ent = w.entities.get_mut(&floor_id).unwrap();
                    floor_ent.instance = None;
                    floor_ent.local = Mat4::from_scale_rotation_translation(
                        Vec3::new(6.4, 0.4, 12.5),
                        Quat::IDENTITY,
                        Vec3::new(0., -0.2, 0.),
                    );
                }
                w.entities.get_mut(&target_id).unwrap().instance = None;
                {
                    let plank = w.entities.get_mut(&plate_id).unwrap();
                    plank.name = "Citadel spring footbridge".into();
                    plank.local = Mat4::from_scale_rotation_translation(
                        Vec3::new(2.6, 0.11, 1.85),
                        Quat::from_rotation_z(0.032),
                        Vec3::new(0., 0.10, 0.),
                    );
                }
                w.set_typed_component(
                    plate_id,
                    SPRING,
                    Spring {
                        stiffness: 11_500.0,
                        damping: 880.0,
                        min_travel: -0.065,
                        ..Spring::new(0.10)
                    },
                );

                let loop_pts = [
                    Vec3::new(0.72, 0., 3.8),
                    Vec3::new(-0.85, 0., 4.0),
                    Vec3::new(-0.72, 0., -3.8),
                    Vec3::new(0.85, 0., -4.0),
                ];
                let seg = i % 4;
                let next_wp = (seg + 1) % 4;
                let frac = 0.18 + 0.64 * (((i * 5 + 3) % 11) as f32 / 11.0);
                let mut start_pos = loop_pts[seg].lerp(loop_pts[next_wp], frac);
                if start_pos.z.abs() < 1.15 {
                    start_pos.y = 0.16;
                }
                let yaw =
                    (loop_pts[next_wp].x - start_pos.x).atan2(loop_pts[next_wp].z - start_pos.z);

                w.entities.get_mut(&actor_id).unwrap().local =
                    Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), start_pos);
                w.entities
                    .get_mut(&actor_id)
                    .unwrap()
                    .components
                    .remove(RESOLVED);
                w.entities
                    .get_mut(&actor_id)
                    .unwrap()
                    .components
                    .remove(PROPOSED);

                p.yaw = yaw;
                p.turn = 0.;
                p.yaw_rate = 0.;
                p.speed = 1.25;
                p.side = 0.;
                p.velocity = Vec2::new(0., 1.25);
                p.standalone_velocity = None;
                p.world_drive = None;
                p.observed = None;
                p.transition = None;
                p.search_in = (i % 4) as u32;

                c.finger.iter_mut().for_each(|m| m.joint = map(m.joint));
                c.course = None;
                c.play = None;
                c.section = traversal::Section::Gap;
                c.hand_ik = false;
                c.palm_load = 0.;
                c.floor = floor_id;
                c.plate = Some(plate_id);
                c.target = target_id;
                c.patrol_waypoint = Some(next_wp);
                c.patrol_points = None;
                c.feet = Default::default();
                c.source_binding = None;
                c.reach = 0.;
                c.pelvis = 0.;

                b.reset_motion(start_pos);
                w.set_typed_component(actor_id, PLAYER, p);
                w.set_typed_component(actor_id, SETTING, c);
                w.set_typed_component(actor_id, CHARACTER_BODY, b);
            }
            CitadelRole::Promenade {
                reach,
                upper_body_overlay,
                heterogeneous_rig,
                ..
            } => {
                let reach = reach.max(7.5);
                let floor_id = map(prototype.floor);
                let target_id = map(prototype.target);
                {
                    let floor_ent = w.entities.get_mut(&floor_id).unwrap();
                    floor_ent.instance = None;
                    floor_ent.local = Mat4::from_scale_rotation_translation(
                        Vec3::new(8.0, 0.4, 2.0 * (reach + 4.0)),
                        Quat::IDENTITY,
                        Vec3::new(0., -0.2, 0.),
                    );
                }
                w.entities.get_mut(&target_id).unwrap().instance = None;

                let pts = [
                    Vec3::new(0.95, 0., reach - 1.0),
                    Vec3::new(-0.95, 0., reach - 1.0),
                    Vec3::new(-0.95, 0., -reach + 1.0),
                    Vec3::new(0.95, 0., -reach + 1.0),
                ];
                let forward_lane = i.is_multiple_of(2);
                let span = 2.0 * (reach - 2.2);
                let u = ((i * 37 + 11) % 97) as f32 / 97.0;
                let z = -reach + 2.2 + span * u;
                let (x, yaw, next_wp) = if forward_lane {
                    (0.95, 0.0f32, 0usize)
                } else {
                    (-0.95, std::f32::consts::PI, 2usize)
                };
                let start_pos = Vec3::new(x, 0.0, z);

                w.entities.get_mut(&actor_id).unwrap().local =
                    Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), start_pos);
                w.entities
                    .get_mut(&actor_id)
                    .unwrap()
                    .components
                    .remove(RESOLVED);
                w.entities
                    .get_mut(&actor_id)
                    .unwrap()
                    .components
                    .remove(PROPOSED);

                p.yaw = yaw;
                p.turn = 0.;
                p.yaw_rate = 0.;
                p.speed = 1.35;
                p.side = 0.;
                p.velocity = Vec2::new(0., 1.35);
                p.standalone_velocity = None;
                p.world_drive = None;
                p.observed = None;
                p.transition = None;
                p.search_in = (i % 4) as u32;

                c.finger.iter_mut().for_each(|m| m.joint = map(m.joint));
                c.course = None;
                c.play = None;
                c.section = traversal::Section::Gap;
                c.hand_ik = false;
                c.palm_load = 0.;
                c.floor = floor_id;
                c.plate = None;
                c.target = target_id;
                c.patrol_waypoint = Some(next_wp);
                c.patrol_points = Some(pts);
                c.feet = Default::default();
                c.source_binding = None;
                c.reach = 0.;
                c.pelvis = 0.;
                if upper_body_overlay {
                    c.graph = upper_graph;
                    c.graph_seconds = (i as f64) * 0.43;
                }

                b.reset_motion(start_pos);
                w.set_typed_component(actor_id, PLAYER, p);
                w.set_typed_component(actor_id, SETTING, c);
                w.set_typed_component(actor_id, CHARACTER_BODY, b);

                if heterogeneous_rig {
                    alternate_rig(&mut w, actor_id)?;
                }
            }
        }
    }

    w.validate()?;
    let skinned = w
        .entities
        .values()
        .filter(|e| e.instance.is_some() && e.skin_binding.is_some())
        .count();
    anyhow::ensure!(
        prototype_parts > 0
            && skinned == prototype_parts * n
            && w.entities.component_owners(PLAYER).len() == n
            && w.entities.component_owners(CHARACTER_BODY).len() == n
    );
    Ok(w)
}
fn populate(
    n: usize,
    pool: &rayon::ThreadPool,
    show_lanes: bool,
    patrol: Option<fn(usize) -> Mat4>,
) -> Result<World> {
    ensure!(n > 0, "population must have at least one actor");
    let mut source = scene()?;
    if patrol.is_some() {
        super::patrol::prepare(&mut source)?;
    }
    let mut initial = Arc::new(source);
    let mut schedule = Schedule::default();
    install(&initial, &mut schedule)?;
    let actor = super::actor(&initial).unwrap();
    let prototype = initial
        .typed_component::<Contact>(actor, SETTING)?
        .unwrap()
        .into_owned();
    let mut supports = vec![prototype.floor, prototype.target];
    if let Some(plate) = prototype.plate {
        supports.push(plate);
    }
    if let Some(f) = prototype.course {
        supports.extend([f.landing, f.station, f.ramp, f.rail, f.gate]);
        supports.extend(f.service);
    }
    let course_meshes: Vec<_> = [prototype.floor, prototype.target]
        .into_iter()
        .filter_map(|id| initial.entities[&id].instance.as_ref().map(|p| p.mesh))
        .collect();
    let mut nodes = BTreeSet::new();
    for (&id, ent) in &initial.entities {
        let mut at = Some(id);
        while let Some(k) = at {
            if k == actor {
                nodes.insert(id);
                break;
            }
            at = initial.entities[&k].parent;
        }
        if ent.skin.is_some()
            || ent.skin_binding.is_some()
            || show_lanes
                && ent
                    .instance
                    .as_ref()
                    .is_some_and(|part| course_meshes.contains(&part.mesh))
        {
            nodes.insert(id);
        }
    }
    nodes.extend(&supports);
    // Stagger up to twenty states sampled from the real course, including vault and duck.
    let prototype_parts = initial
        .entities
        .values()
        .filter(|e| e.instance.is_some() && e.skin_binding.is_some())
        .count();
    let phases = n.min(if patrol.is_some() { 8 } else { 20 });
    let mut seeds = vec![initial.clone()];
    for _ in 1..phases {
        for _ in 0..24 {
            schedule.tick(&mut initial, 1. / 60., pool)?;
        }
        seeds.push(initial.clone());
    }
    let mut w = (*seeds[0]).clone();
    // Offset the rendered lanes in world space. Each collider and actor simulate in the same lane-local frame.
    let cols = (n as f32 * 1.8).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);
    for i in 0..n {
        let seed = &seeds[i % phases];
        let mut ids = BTreeMap::new();
        for &k in &nodes {
            let dst = if i == 0 {
                k
            } else {
                w.spawn(Entity::default())
            };
            ids.insert(k, dst);
        }
        let map = |id| ids[&id];
        let shift = Vec3::new(
            (if show_lanes { 4.6 } else { 2.7 }) * ((i % cols) as f32 - (cols - 1) as f32 * 0.5),
            0.,
            9.8 * ((i / cols) as f32 - (rows - 1) as f32 * 0.5),
        );
        let lane = w.spawn(Entity {
            local: patrol.map_or_else(|| Mat4::from_translation(shift), |place| place(i)),
            ..Default::default()
        });
        for &k in &nodes {
            let mut row = seed.entities[&k].clone();
            row.parent = Some(
                row.parent
                    .map_or(lane, |v| ids.get(&v).copied().unwrap_or(v)),
            );
            if let Some(s) = &mut row.skin {
                for j in &mut s.joints {
                    *j = map(*j);
                }
            }
            row.skin_binding = row.skin_binding.map(map);
            // Other lanes share asset data and carry independent, invisible collision fixtures.
            if !show_lanes && i != 0 && patrol.is_none() && supports.contains(&k) {
                row.instance = None;
            }
            let policy = seed
                .entities
                .has_component(k, MOTION_POLICY)
                .then(|| seed.motion_policy(k, MotionPolicy::STATIC))
                .transpose()?;
            let collider = seed
                .typed_component::<crate::physics::BoxCollider>(k, crate::physics::COLLIDER)?
                .map(|c| *c);
            row.components.remove(MOTION_POLICY);
            row.components.remove(crate::physics::COLLIDER);
            w.entities.insert(map(k), row);
            if let Some(policy) = policy {
                w.set_motion_policy(map(k), policy)?;
            }
            if let Some(collider) = collider {
                w.set_box_collider(map(k), collider)?;
            }
        }
        let mut p = player(seed, actor)?.into_owned();
        p.bones.iter_mut().for_each(|b| *b = map(*b));
        let mut c = seed
            .typed_component::<Contact>(actor, SETTING)?
            .unwrap()
            .into_owned();
        let mut b = seed
            .typed_component::<CharacterBody>(actor, CHARACTER_BODY)?
            .unwrap()
            .into_owned();
        b.remap_supports(map);
        if let Some(old) = seed.typed_component::<ResolvedMotion>(actor, RESOLVED)? {
            let mut resolved = old.into_owned();
            resolved.support = resolved.support.map(map);
            resolved.surfaces = Arc::default();
            w.set_typed_component(map(actor), RESOLVED, resolved);
        }
        if let Some(old) = seed.typed_component::<ProposedMotion>(actor, PROPOSED)? {
            let mut proposed = *old;
            if let Some(grip) = &mut proposed.grip {
                grip.support = map(grip.support);
            }
            w.set_typed_component(map(actor), PROPOSED, proposed);
        }
        c.finger.iter_mut().for_each(|m| m.joint = map(m.joint));
        if let Some(plate) = prototype.plate {
            let spring = seed
                .typed_component::<Spring>(plate, SPRING)?
                .unwrap()
                .into_owned();
            w.set_typed_component(map(plate), SPRING, spring);
        }
        for foot in &mut c.feet {
            foot.anchor = foot.anchor.map(|(k, p)| (map(k), p));
        }
        c.floor = map(c.floor);
        c.plate = c.plate.map(map);
        c.target = map(c.target);
        c.course = c.course.map(|f| course::Fixtures {
            landing: map(f.landing),
            station: map(f.station),
            ramp: map(f.ramp),
            service: f.service.map(map),
            rail: map(f.rail),
            gate: map(f.gate),
        });
        if let Some(binding) = &mut c.source_binding {
            let binding = Arc::make_mut(binding);
            binding.bones.clone_from(&p.bones);
            for (joint, parent) in &mut binding.hierarchy {
                *joint = map(*joint);
                *parent = w.entities[joint].parent;
            }
            binding.finger.clone_from(&c.finger);
            (binding.floor, binding.plate, binding.target, binding.course) =
                (c.floor, c.plate, c.target, c.course);
        }
        w.set_typed_component(map(actor), PLAYER, p);
        w.set_typed_component(map(actor), SETTING, c);
        w.set_typed_component(map(actor), CHARACTER_BODY, b);
    }
    w.validate()?;
    let skinned = w
        .entities
        .values()
        .filter(|e| e.instance.is_some() && e.skin_binding.is_some())
        .count();
    eprintln!(
        "population={n}, skinned instances={skinned}, entities={}, players={}",
        w.entities.len(),
        w.entities.component_owners(PLAYER).len()
    );
    anyhow::ensure!(
        prototype_parts > 0
            && skinned == prototype_parts * n
            && w.entities.component_owners(PLAYER).len() == n
            && w.entities.component_owners(CHARACTER_BODY).len() == n
    );
    Ok(w)
}

pub(super) fn alternate_rig(w: &mut World, id: Id) -> Result<(Id, FingerOverride)> {
    let children = children_map(&w.entities);
    let alternate = rig::bind(w, id, &children)?;
    let fingertip = alternate.ids[alternate.finger];
    // A second skeleton keeps the bank's semantic joints, with an extra spacer between
    // forearm and wrist and a different arm length. Exercise traversal by ID, not by name.
    let wrist = alternate.ids[alternate.arm[2]];
    let parent = w.entities[&wrist].parent.unwrap();
    let correction = Quat::from_rotation_y(0.43);
    let spacer = w.spawn(Entity {
        name: "Wrist adapter".into(),
        parent: Some(parent),
        local: Mat4::from_rotation_translation(correction, Vec3::new(0.01, 0., 0.)),
        ..Default::default()
    });
    let entity = w.entities.get_mut(&wrist).unwrap();
    entity.parent = Some(spacer);
    entity.local = Mat4::from_quat(correction.conjugate()) * entity.local;
    let mut player = player(w, id)?.into_owned();
    let mut semantics = player
        .rig
        .as_deref()
        .unwrap_or(&profile::DEFAULT.rig)
        .clone();
    semantics
        .basis
        .resize(player.bones.len(), Default::default());
    semantics.basis[semantics.reach_arm[2]].parent = correction.conjugate();
    player.rig = Some(Arc::new(semantics));
    player.transition = None;
    w.set_typed_component(id, PLAYER, player);
    for &joint in &alternate.ids {
        w.entities.get_mut(&joint).unwrap().name = format!("alternative rig joint {joint}");
    }
    let marker = FingerOverride {
        joint: fingertip,
        offset: profile::DEFAULT.rig.fingertip_offset,
    };
    let mut contact = w
        .typed_component::<Contact>(id, SETTING)?
        .context("missing contact actor")?
        .into_owned();
    contact.finger = Some(marker.clone());
    w.set_typed_component(id, SETTING, contact);
    Ok((spacer, marker))
}

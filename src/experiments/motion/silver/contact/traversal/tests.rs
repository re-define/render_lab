use super::{rail::palm_goal, *};

#[test]
fn edited_action_asset_is_validated_with_a_cached_rig() -> Result<()> {
    let world = super::super::scene()?;
    let id = actor(&world).unwrap();
    let mut schedule = Schedule::default();
    super::super::install(&world, &mut schedule)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let dt = 1. / 60.;
    let mut world = Arc::new(world);
    schedule.tick(&mut world, dt, &pool)?;
    let mut c = world
        .typed_component::<Contact>(id, SETTING)?
        .unwrap()
        .into_owned();
    let mut actions = profile::DEFAULT.actions.clone();
    actions.vault.palm = Some([4., 2., 6., 7.]);
    c.actions = Some(Arc::new(actions));
    Arc::make_mut(&mut world).set_typed_component(id, SETTING, c);
    assert!(schedule.tick(&mut world, dt, &pool).is_err());
    Ok(())
}

#[test]
fn palm_frame_tracks_the_transformed_surface_normal() -> Result<()> {
    let w = super::super::scene()?;
    let r = rig::bind(&w, actor(&w).unwrap(), &children_map(&w.entities))?;
    let rail = Mat4::from_scale(Vec3::new(0.5, 2., 1.)) * Mat4::from_rotation_z(0.6);
    let (_, orientation) = palm_goal(&r, rail).unwrap();
    let top_normal = rail
        .inverse()
        .transpose()
        .transform_vector3(Vec3::Y)
        .normalize();
    assert!((orientation * r.palm_frame.z_axis).dot(-top_normal) > 0.99999);
    assert!(palm_goal(&r, Mat4::ZERO).is_none());
    Ok(())
}

#[test]
fn saved_takeoff_windows_and_rotated_reference_drive_the_root_curve() -> Result<()> {
    let world = super::super::scene()?;
    let id = actor(&world).unwrap();
    let mut contact = world
        .typed_component::<Contact>(id, SETTING)?
        .unwrap()
        .into_owned();
    let mut actions = profile::DEFAULT.actions.clone();
    let flight = actions.jump.flight.as_mut().unwrap();
    flight.takeoff = 13.;
    flight.landing = 27.;
    flight.impulse_scale = 0.8;
    actions.vault.palm = Some([2., 3., 5., 6.]);
    validate_actions(&actions)?;
    contact.actions = Some(Arc::new(actions));
    let yaw = std::f32::consts::FRAC_PI_2;
    let rotate = Quat::from_rotation_y(yaw);
    let rail = Mat4::from_rotation_translation(
        rotate,
        Vec3::new(0., course::RAIL_TOP - 0.035, 0.) + rotate * (Vec3::Z * course::RAIL_Z),
    );
    let reference = CourseFrame::new(Some(rail));
    let section = Section::Gap;
    let clip = section.clip().unwrap();
    let mut play = reference.start(&clip, section, &contact, reference.point(clip.entry));
    play.frame = 11.;
    assert!(section.launch(play).is_none());
    play.previous_frame = 11.;
    play.frame = 14.;
    let loaded: Playback = serde_json::from_slice(&serde_json::to_vec(&play)?)?;
    assert!(
        section
            .launch(Playback {
                launched: true,
                ..loaded
            })
            .is_none()
    );
    assert!(
        section
            .launch(Playback {
                previous_frame: loaded.frame,
                ..loaded
            })
            .is_none()
    );
    let (speed, k) = section.launch(loaded).unwrap();
    assert!(speed > 0. && k == 0.8 && loaded.forward().abs_diff_eq(Vec3::X, 1e-6));
    let destination = Vec3::Z * (clip.entry.z + clip.span());
    let at = section.ground_goal(Playback {
        frame: clip.end(),
        ..loaded
    });
    assert!(at.abs_diff_eq(rotate * destination, 1e-5));
    assert_eq!(contact.actions.as_ref().unwrap().vault.palm_weight(4.), 1.);
    assert_eq!(profile::DEFAULT.actions.vault.palm_weight(4.), 0.);
    Ok(())
}

struct Sample {
    root: Mat4,
    palm_impulse: f32,
    wrist: Mat4,
}

fn vault(visual: bool, grip: f32) -> Result<Vec<Sample>> {
    let mut w = scene()?;
    let id = actor(&w).unwrap();
    let mut contact = w
        .typed_component::<Contact>(id, SETTING)?
        .unwrap()
        .into_owned();
    Section::Rail.practice(&mut w, id, &mut contact)?;
    contact.hand_ik = visual;
    contact.grip_fraction = grip;
    w.set_typed_component(id, SETTING, contact);
    let stage = bind_actor(&w, id, &children_map(&w.entities))?;
    let wrist = stage.rig.ids[stage.rig.arm[2]];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut schedule = Schedule::default();
    install(&w, &mut schedule)?;
    let mut w = Arc::new(w);
    let mut samples = Vec::new();
    for step in 1..=110 {
        schedule.tick(&mut w, 1. / 60., &pool)?;
        let proposal = w.typed_component::<ProposedMotion>(id, PROPOSED)?.unwrap();
        let resolved = w.typed_component::<ResolvedMotion>(id, RESOLVED)?.unwrap();
        let body = w
            .typed_component::<dynamics::Body>(id, dynamics::BODY)?
            .unwrap();
        assert_eq!((proposal.step, resolved.step), (step, step));
        assert_eq!(resolved.root_local, w.entities[&id].local);
        samples.push(Sample {
            root: resolved.root_local,
            palm_impulse: body.palm_impulse,
            wrist: w.entities[&wrist].local,
        });
    }
    Ok(samples)
}

#[test]
fn vault_hand_alignment_and_mechanical_support_are_independent() -> Result<()> {
    let both = vault(true, default_grip_fraction())?;
    let physical_only = vault(false, default_grip_fraction())?;
    let visual_only = vault(true, 0.)?;
    assert!(
        both.iter()
            .zip(&physical_only)
            .all(|(a, b)| a.root.abs_diff_eq(b.root, 1e-6)
                && (a.palm_impulse - b.palm_impulse).abs() < 1e-6)
    );
    assert!(
        both.iter()
            .zip(&physical_only)
            .any(|(a, b)| !a.wrist.abs_diff_eq(b.wrist, 1e-3))
    );
    assert!(both.iter().any(|a| a.palm_impulse > 1.));
    assert!(visual_only.iter().all(|a| a.palm_impulse == 0.));
    assert!(
        both.iter()
            .zip(&visual_only)
            .any(|(a, b)| (a.root.w_axis.y - b.root.w_axis.y).abs() > 0.001)
    );
    Ok(())
}

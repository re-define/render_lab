use super::*;
use crate::animation::{BaseTrait, Operation, StackedTrait};

#[test]
fn missing_host_operator_is_rejected_at_bind_unless_authored_optional() -> Result<()> {
    let bank = SilverMatcher::load()?;
    let mut graph = DEFAULT.clone();
    graph.traits.push(StackedTrait::Procedural {
        node: "custom_gear".into(),
        max_lod: Default::default(),
    });
    let w = World::default();
    let check = |g: &PoseGraph| validate_operators(&w, &g.compile(&bank.channels, &bank.clips)?);
    assert!(
        check(&graph)
            .unwrap_err()
            .to_string()
            .contains("custom_gear")
    );
    graph.traits.pop();
    graph.traits.push(StackedTrait::OptionalProcedural {
        node: "custom_gear".into(),
        max_lod: Default::default(),
    });
    check(&graph)
}

#[test]
fn graph_links_validate_types_masks_and_state_ownership() -> Result<()> {
    let bank = SilverMatcher::load()?;
    let compile = |g: &PoseGraph| g.compile(&bank.channels, &bank.clips);
    let mut graph = UPPER.clone();
    let compiled_upper = compile(&graph)?;
    assert!(matches!(
        compiled_upper.operations(),
        [
            Operation::Blend(_),
            Operation::Procedural { node: 0, .. },
            Operation::Procedural { node: 1, .. },
            Operation::Procedural { node: 2, .. }
        ]
    ));
    assert_eq!(
        compiled_upper.procedural_nodes(),
        &[
            crate::animation::PHYSICAL_LIMBS,
            crate::animation::FOOT_PLACEMENT,
            crate::animation::HAND_IK
        ]
    );
    let mut timed = graph.clone();
    if let StackedTrait::MaskedOverlay { window, .. } = &mut timed.traits[0] {
        *window = Some([0.5, 1., 2., 2.5]);
    }
    let compiled = compile(&timed)?;
    let Operation::Blend(layer) = &compiled.operations()[0] else {
        unreachable!()
    };
    for (t, expected) in [(0., 0.), (0.75, 0.5), (1.5, 1.), (2.25, 0.5), (2.5, 0.)] {
        assert_eq!(layer[0].envelope(t), expected);
    }
    if let StackedTrait::MaskedOverlay { window, .. } = &mut timed.traits[0] {
        *window = Some([1., 0., 2., 2.5]);
    }
    assert!(compile(&timed).is_err());

    let mut zero = graph.clone();
    if let StackedTrait::MaskedOverlay { weight, .. } = &mut zero.traits[0] {
        *weight = 0.;
    }
    let compiled_zero = compile(&zero)?;
    assert!(matches!(
        compiled_zero.operations(),
        [
            Operation::Procedural { node: 0, .. },
            Operation::Procedural { node: 1, .. },
            Operation::Procedural { node: 2, .. }
        ]
    ));
    assert_eq!(
        compiled_zero.procedural_nodes(),
        &[
            crate::animation::PHYSICAL_LIMBS,
            crate::animation::FOOT_PLACEMENT,
            crate::animation::HAND_IK
        ]
    );

    // Unknown base clip, duplicate writer traits, and empty slot are rejected.
    let mut bad_base = graph.clone();
    bad_base.base = BaseTrait::ClipPlayer {
        clip: "unknown".into(),
        speed: 1.,
        sync_group: None,
    };
    assert!(compile(&bad_base).is_err());

    for dup in [
        StackedTrait::PhysicalLimbs,
        StackedTrait::FootPlacement,
        StackedTrait::HandIk,
        StackedTrait::InjectionSite {
            slot: String::new(),
        },
    ] {
        let mut wrong = graph.clone();
        wrong.traits.push(dup);
        assert!(compile(&wrong).is_err());
    }

    let StackedTrait::MaskedOverlay { mask, .. } = &mut graph.traits[0] else {
        unreachable!()
    };
    mask.insert("nonexistent".into(), 1.);
    assert!(compile(&graph).is_err());
    Ok(())
}

#[test]
fn masked_display_preserves_root_and_legs_and_resumes_after_reload() -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let w = scene()?;
    let id = actor(&w).unwrap();
    let bones = player(&w, id)?.bones.clone();
    let make = |mut w: World, upper: bool| -> Result<_> {
        let mut c = w
            .typed_component::<Contact>(id, SETTING)?
            .unwrap()
            .into_owned();
        traversal::Section::Rail.practice(&mut w, id, &mut c)?;
        w.set_typed_component(id, SETTING, c);
        if upper {
            command(&mut w, id, "upper")?;
        }
        let mut schedule = Schedule::default();
        install(&w, &mut schedule)?;
        Ok((Arc::new(w), schedule))
    };
    let (mut authored, mut a) = make(w.clone(), false)?;
    let (mut layered, mut b) = make(w, true)?;
    let dt = 1. / 60.;
    let mut different = false;
    for _ in 0..90 {
        a.tick(&mut authored, dt, &one)?;
        b.tick(&mut layered, dt, &pool)?;
        assert_eq!(authored.entities[&id].local, layered.entities[&id].local);
        for i in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
            assert_eq!(
                authored.entities[&bones[i]].local,
                layered.entities[&bones[i]].local
            );
        }
        assert_eq!(
            authored
                .typed_component::<Contact>(id, SETTING)?
                .unwrap()
                .palm_load,
            layered
                .typed_component::<Contact>(id, SETTING)?
                .unwrap()
                .palm_load
        );
        different |= !authored.entities[&bones[11]]
            .local
            .abs_diff_eq(layered.entities[&bones[11]].local, 0.02);
    }
    assert!(
        different,
        "upper-body blend never reached the published skeleton"
    );
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("graph-scene.json");
    Arc::make_mut(&mut layered).clocks = b.checkpoints(&layered);
    layered.save(&file)?;
    let mut reload = World::load(&file)?;
    crate::experiments::SceneConfiguration::restore(&mut reload)?;
    let mut replay = Schedule::default();
    install(&reload, &mut replay)?;
    replay.restore_clocks(&reload)?;
    let mut reload = Arc::new(reload);
    for _ in 0..12 {
        b.tick(&mut layered, dt, &pool)?;
        replay.tick(&mut reload, dt, &one)?;
        for &joint in &bones {
            assert!(
                layered.entities[&joint]
                    .local
                    .abs_diff_eq(reload.entities[&joint].local, 1e-4)
            );
        }
    }
    command(Arc::make_mut(&mut layered), id, "default")?;
    b.tick(&mut layered, dt, &pool)?;
    let c = layered.typed_component::<Contact>(id, SETTING)?.unwrap();
    assert!(c.graph.is_none());
    assert_eq!(c.graph_seconds, 0.);
    Ok(())
}

#[test]
fn one_asset_has_private_playback_and_invalid_load_is_atomic() -> Result<()> {
    let mut w = duo_scene()?;
    let ids = w.entities.component_owners(SETTING).to_vec();
    command(&mut w, ids[0], "upper")?;
    let mut schedule = Schedule::default();
    install(&w, &mut schedule)?;
    let mut w = Arc::new(w);
    let threads = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    schedule.tick(&mut w, 1. / 30., &threads)?;
    let dir = tempfile::tempdir()?;
    let custom = dir.path().join("saved upper graph.json");
    std::fs::write(&custom, serde_json::to_vec(&*UPPER)?)?;
    command(
        Arc::make_mut(&mut w),
        ids[1],
        &format!("load {}", custom.display()),
    )?;
    assert_eq!(w.entities.component_owners(ASSET).len(), 1);
    schedule.tick(&mut w, 1. / 60., &threads)?;
    let a = w
        .typed_component::<Contact>(ids[0], SETTING)?
        .unwrap()
        .into_owned();
    let b = w
        .typed_component::<Contact>(ids[1], SETTING)?
        .unwrap()
        .into_owned();
    assert_eq!(a.graph, b.graph);
    assert!(a.graph_seconds > b.graph_seconds && b.graph_seconds > 0.);
    let bank = SilverMatcher::load()?;
    let mut compiled = Programs::new(&bank)?;
    assert!(Arc::ptr_eq(
        &compiled.resolve(&w, a.graph, &bank)?,
        &compiled.resolve(&w, b.graph, &bank)?
    ));
    std::fs::write(&custom, r#"{"base":{"trait":"unknown"}}"#)?;
    let n = w.entities.len();
    assert!(
        command(
            Arc::make_mut(&mut w),
            ids[1],
            &format!("load {}", custom.display())
        )
        .is_err()
    );
    assert_eq!(w.entities.len(), n);
    let unchanged = w.typed_component::<Contact>(ids[1], SETTING)?.unwrap();
    assert_eq!(
        (unchanged.graph, unchanged.graph_seconds),
        (b.graph, b.graph_seconds)
    );
    Ok(())
}

#[test]
fn changing_trait_order_in_place_changes_the_final_ik_pose() -> Result<()> {
    let mut w = scene()?;
    let id = actor(&w).unwrap();
    let mut state = w
        .typed_component::<Contact>(id, SETTING)?
        .unwrap()
        .into_owned();
    traversal::Section::Rail.practice(&mut w, id, &mut state)?;
    w.set_typed_component(id, SETTING, state);
    command(&mut w, id, "upper")?;
    let asset = w
        .typed_component::<Contact>(id, SETTING)?
        .unwrap()
        .graph
        .unwrap();
    let arm = rig::bind(&w, id, &children_map(&w.entities))?;
    let wrist = arm.ids[arm.arm[2]];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut schedule = Schedule::default();
    install(&w, &mut schedule)?;
    let mut w = Arc::new(w);
    schedule.tick(&mut w, 1. / 60., &pool)?;
    let mut control = w.clone();
    let mut reference = Schedule::default();
    install(&control, &mut reference)?;

    // Move `MaskedOverlay` after `HandIk` so the upper-body overlay overrides the rail brace IK!
    let mut changed = UPPER.clone();
    let overlay = changed.traits.remove(0);
    changed.traits.push(overlay);
    Arc::make_mut(&mut w).set_typed_component(asset, ASSET, changed);

    let mut diverged = false;
    for _ in 0..75 {
        schedule.tick(&mut w, 1. / 60., &pool)?;
        reference.tick(&mut control, 1. / 60., &pool)?;
        assert_eq!(w.entities[&id].local, control.entities[&id].local);
        diverged |= !w.entities[&wrist]
            .local
            .abs_diff_eq(control.entities[&wrist].local, 0.01);
    }
    assert!(
        diverged,
        "editing the shared TraitStack did not change the final wrist pose"
    );
    Ok(())
}

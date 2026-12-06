use super::*;

fn world(dir: &Path) -> Result<World> {
    let mut entity = Entity::default();
    entity.components.insert(
        crate::physics::COLLIDER.into(),
        serde_json::to_value(crate::physics::BoxCollider::default())?,
    );
    let prototypes = vec![
        Prototype {
            mesh: 1,
            interactive: true,
            entity,
        },
        Prototype {
            mesh: 2,
            interactive: false,
            entity: Entity::default(),
        },
    ];
    let regions = WorldIndex::cook(
        dir,
        prototypes,
        [
            Placement::identified(0, 0, Mat4::IDENTITY),
            Placement::identified(1, 1, Mat4::IDENTITY),
            Placement::identified(2, 0, Mat4::from_translation(Vec3::X * 90.)),
        ],
    )?;
    Ok(World {
        regions: Some(Arc::new(regions)),
        ..Default::default()
    })
}
fn settle(rt: &mut Residency, w: &mut World, views: &[Vec3], actors: &[Vec3]) -> Result<()> {
    settle_at(rt, w, views, actors, Instant::now())
}

#[test]
fn invalid_actor_batch_preserves_cells_and_last_successful_prediction() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    rt.advance_actors(&mut w, &[], &[(7, Vec3::ZERO)], 1.)?;
    for invalid in [
        vec![(7, Vec3::X * CELL), (7, Vec3::X * CELL * 2.)],
        vec![(7, Vec3::X * CELL), (8, Vec3::NAN)],
    ] {
        assert!(rt.advance_actors(&mut w, &[Vec3::X], &invalid, 1.).is_err());
        assert_eq!(w.region_actor_cell(7), Some([0, 0]));
        assert_eq!(w.region_actor_cell(8), None);
        assert!(rt.previous_views.is_empty());
    }
    rt.advance_actors(&mut w, &[], &[(7, Vec3::X)], 1.)?;
    assert_eq!(rt.previous_actors.points, [Vec3::X, Vec3::X * 2.]);

    let shift = w.rebase_regions([1, 0])?;
    rt.advance_actors(&mut w, &[], &[(7, Vec3::X - shift)], 1.)?;
    assert_eq!(rt.previous_actors.points, [Vec3::X - shift]);
    assert!(rt.predicted_contacts.is_empty());

    rt.advance(&mut w, &[], &[])?;
    rt.advance_actors(&mut w, &[], &[(7, Vec3::X * 2. - shift)], 1.)?;
    assert_eq!(rt.previous_actors.points, [Vec3::X * 2. - shift]);
    assert!(rt.predicted_contacts.is_empty());
    Ok(())
}

#[test]
fn removed_actors_can_wait_for_the_hibernation_budget() -> Result<()> {
    use crate::movement::character::{CHARACTER_BODY, CharacterBody};
    let dir = tempfile::tempdir()?;
    let mut entity = Entity::default();
    entity.components.insert(
        CHARACTER_BODY.into(),
        serde_json::to_value(CharacterBody::new(Vec3::ZERO))?,
    );
    let index = WorldIndex::cook(
        dir.path(),
        vec![Prototype {
            mesh: 1,
            interactive: true,
            entity,
        }],
        (0..2).map(|i| Placement::identified(i, 0, Mat4::IDENTITY)),
    )?;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    for id in [FIRST, FIRST + 1] {
        assert!(w.entities.remove(&id).is_some());
    }
    rt.policy.rows_per_tick = 1;
    rt.advance(&mut w, &[], &[])?;
    assert_eq!(rt.counts.hibernated, 1);
    assert_eq!(rt.counts.deferred_rows, 1);
    rt.advance(&mut w, &[], &[])?;
    for id in [FIRST, FIRST + 1] {
        assert_eq!(w.placement_state(id)?, Some(PlacementState::Destroyed));
    }
    Ok(())
}

#[test]
fn stationary_visual_pages_survive_an_origin_change() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    let before = rt.proxies();
    assert!(before.iter().any(|b| b.iter().any(|p| p.mesh == 2)));
    let new = [14, -7];
    let shift = w.rebase_regions(new)?;
    rt.rebase(new);
    settle(&mut rt, &mut w, &[-shift], &[])?;
    let after = rt.proxies();
    for page in before.iter().filter(|b| b.iter().any(|p| p.mesh == 2)) {
        assert!(after.iter().any(|b| Arc::ptr_eq(b, page)));
        for (old, new_row) in page.in_frame([0, 0]).zip(page.in_frame(new)) {
            assert_eq!(new_row.model.w_axis, old.model.w_axis - shift.extend(0.));
        }
    }
    Ok(())
}
#[test]
fn proxy_membership_tracks_raw_edits_and_branches_without_scanning_live_rows() {
    let mut world = World::default();
    world.entities.insert(FIRST, Entity::default());
    let (baseline, _, _) = ProxyMembership::default().changes(&world);
    let mut branch = world.clone();
    world
        .set_local(FIRST, Mat4::from_translation(Vec3::X))
        .unwrap();
    let (_, full, ids) = baseline.changes(&world);
    assert!(!full && ids.is_empty());
    world.entities.get_mut(&FIRST).unwrap().instance = Some(super::super::Instance::new(1, None));
    let (advanced, full, ids) = baseline.changes(&world);
    assert!(!full && ids == [FIRST]);
    branch.entities.remove(&FIRST);
    assert!(advanced.changes(&branch).1);
    let _ = world.entities.values_mut();
    assert!(advanced.changes(&world).1);
}

#[test]
fn simulation_binding_finds_components_on_cold_prefab_members() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut world = world(dir.path())?;
    let member = Entity {
        components: [("game.child_only".into(), true.into())].into(),
        ..Default::default()
    };
    Arc::make_mut(world.regions.as_mut().unwrap()).set_owned_members(0, vec![member])?;
    assert!(
        world
            .entities
            .component_owners("game.child_only")
            .is_empty()
    );
    assert!(world.can_spawn_component("game.child_only"));
    assert!(!world.can_spawn_component("game.absent"));
    Ok(())
}

#[test]
fn cached_visual_pages_observe_dormant_tombstones_and_restore() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut world = world(directory.path())?;
    let mut stream = Residency::open(&world)?.unwrap();
    let views = [Vec3::ZERO];
    settle(&mut stream, &mut world, &views, &[])?;
    stream.advance(&mut world, &views, &[])?;
    assert_eq!(stream.counts().proxy_pages_checked, 0);
    let id = stream
        .proxies()
        .iter()
        .flat_map(|page| page.iter())
        .next()
        .unwrap()
        .id;
    let prior = world.clone();
    world.destroy_placement(id)?;
    stream.advance(&mut world, &views, &[])?;
    let visible = |s: &Residency| {
        s.proxies()
            .iter()
            .any(|page| page.iter().any(|p| p.id == id))
    };
    assert!(!visible(&stream));
    world = prior;
    stream.advance(&mut world, &views, &[])?;
    assert!(visible(&stream));
    Ok(())
}

#[test]
fn old_directories_resolve_missing_interest_fields_and_preserve_authored_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let w = world(dir.path())?;
    let mut file = serde_json::to_value(w.regions.as_ref().unwrap())?;
    file.as_object_mut().unwrap().remove("visual_radius");
    file["prefetch_margin"] = 17.0.into();
    let index: WorldIndex = serde_json::from_value(file)?;
    assert_eq!(
        index.visual_radius,
        settings::Settings::load()?.regions.visual_radius
    );
    assert_eq!(index.prefetch_margin, 17.);
    Ok(())
}

#[test]
fn custom_sector_width_packs_neighbors_without_loading_the_whole_sector() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cells = [[-33, 0], [-32, 0], [-17, 0], [-1, 0], [0, 0]];
    let rows = cells
        .into_iter()
        .enumerate()
        .map(|(i, cell)| Placement::in_cell(i as u64, 0, cell, Mat4::IDENTITY));
    let prototype = Prototype {
        entity: Entity::default(),
        interactive: false,
        mesh: 3,
    };
    let index = WorldIndex::cook_with_sector_size(dir.path(), vec![prototype], rows, 32)?;
    let mut json = serde_json::to_value(&index)?;
    assert_eq!(json["sectors"].as_array().unwrap().len(), 3);
    let restored: WorldIndex = serde_json::from_value(json.clone())?;
    assert_eq!(restored.sector_cells(), 32);
    assert_eq!(
        restored.regions.iter().map(|r| r.tile).collect::<Vec<_>>(),
        cells
    );
    assert_eq!(restored.regions[1].pack, restored.regions[3].pack);
    assert_ne!(restored.regions[0].pack, restored.regions[1].pack);
    assert_ne!(restored.regions[1].offset, restored.regions[3].offset);
    let (tx, rx) = mpsc::channel();
    index.read_batch(vec![(2, Arc::new(index.regions[2].clone()))], &tx);
    drop(tx);
    let mut pages = rx.into_iter();
    let (page, payload) = pages.next().unwrap();
    assert_eq!(page, 2);
    assert_eq!(payload?[0].cell, [-17, 0]);
    assert!(pages.next().is_none());
    json["sector_cells"] = 0.into();
    assert!(serde_json::from_value::<WorldIndex>(json).is_err());
    Ok(())
}

#[test]
fn moving_camera_prefetches_ahead_without_enlarging_its_visible_set() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut index = WorldIndex::cook(
        dir.path(),
        vec![Prototype {
            entity: Entity::default(),
            interactive: false,
            mesh: 3,
        }],
        [Placement::in_cell(1, 0, [5, 0], Mat4::IDENTITY)],
    )?;
    index.visual_radius = 32.;
    index.prefetch_margin = 64.;
    let mut world = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    let mut rt = Residency::open(&world)?.unwrap();
    rt.advance_actors(&mut world, &[Vec3::ZERO], &[], 0.)?;
    assert_eq!(rt.counts().pages_dispatched, 0);
    rt.advance_actors(&mut world, &[Vec3::new(32., 0., 0.)], &[], 1. / 30.)?;
    assert_eq!(rt.counts().pages_dispatched, 1);
    assert!(rt.visible_cells().is_empty());
    Ok(())
}

#[test]
fn scene_interest_is_published_with_new_layouts_and_applied_to_cached_ones() -> Result<()> {
    let dir = tempfile::tempdir()?;
    WorldIndex::open_or_cook_with_interest(dir.path(), 140., 30., |p| {
        Ok((*world(p)?.regions.unwrap()).clone())
    })?;
    let from_disk = WorldIndex::open_or_cook(dir.path(), |_| unreachable!())?;
    assert_eq!(
        (from_disk.visual_radius, from_disk.prefetch_margin),
        (140., 30.)
    );
    let cached = WorldIndex::open_or_cook_with_interest(dir.path(), 220., 15., |_| unreachable!())?;
    assert_eq!((cached.visual_radius, cached.prefetch_margin), (220., 15.));
    assert_eq!(cached.placements(), from_disk.placements());
    Ok(())
}
fn settle_at(
    rt: &mut Residency,
    w: &mut World,
    views: &[Vec3],
    actors: &[Vec3],
    now: Instant,
) -> Result<()> {
    let until = Instant::now() + Duration::from_secs(3);
    loop {
        rt.advance_at(w, views, actors, now)?;
        if rt.counts().pending == 0 && rt.counts().deferred_rows == 0 {
            return Ok(());
        }
        ensure!(Instant::now() < until, "world worker timeout");
        std::thread::yield_now();
    }
}
#[test]
fn separate_visibility_collision_and_delta_restore() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let saved = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    assert_eq!(rt.counts().proxies, 2);
    assert!(w.entities.is_empty());
    let old_view = rt.proxies();
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO])?;
    assert_eq!(rt.counts().proxies, 0);
    assert_eq!(rt.counts().active, 1);
    let id = FIRST;
    assert!(
        w.entities[&id]
            .components
            .contains_key(crate::physics::COLLIDER)
    );
    let new = Vec3::X * 190.;
    let e = w.entities.get_mut(&id).unwrap();
    e.local = Mat4::from_translation(new);
    e.components.insert(
        "test.motion".into(),
        serde_json::json!({"velocity":[2,0,1],"phase":0.45}),
    );
    settle(&mut rt, &mut w, &[], &[])?;
    assert!(w.entities.is_empty());
    assert_eq!(rt.counts().payload_bytes, 0);
    w.destroy_placement(FIRST + 1)?;
    let path = saved.path().join("world.json");
    w.save(&path)?;
    drop(rt);
    drop(w);
    drop(dir);
    let mut w = World::load(&path)?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[new, Vec3::ZERO], &[new])?;
    assert_eq!(rt.counts().proxies, 1);
    assert_eq!(rt.counts().active, 1);
    assert_eq!(w.entities[&id].local.w_axis.truncate(), new);
    assert_eq!(
        w.entities[&id].components.get("test.motion").unwrap()["phase"],
        0.45
    );
    assert_eq!(old_view.iter().map(|v| v.len()).sum::<usize>(), 2);
    let saved_again = saved.path().join("active.json");
    w.save(&saved_again)?;
    let json: serde_json::Value = serde_json::from_reader(fs::File::open(saved_again)?)?;
    assert!(json["entities"].as_object().unwrap().is_empty());
    assert_eq!(json["region_changes"].as_object().unwrap().len(), 2);
    Ok(())
}
#[test]
fn teleport_drops_late_directory_reads_and_detects_corruption() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    rt.advance(&mut w, &[Vec3::ZERO], &[])?;
    settle(&mut rt, &mut w, &[], &[])?;
    assert_eq!(rt.counts().pages, 0);
    let r = w
        .regions
        .as_ref()
        .unwrap()
        .regions
        .iter()
        .find(|r| r.contact && r.tile == [0, 0])
        .unwrap();
    let mut f = fs::OpenOptions::new()
        .write(true)
        .open(dir.path().join(&r.pack))?;
    f.seek(SeekFrom::Start(r.offset))?;
    f.write_all(&[0xff; 8])?;
    drop(f);
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert_eq!(rt.counts().failed_pages, 1);
    assert!(w.partition.waiting);
    assert!(w.entities.is_empty());
    rt.advance(&mut w, &[], &[])?;
    assert_eq!(rt.counts().failed_pages, 0);
    assert!(!w.partition.waiting);
    Ok(())
}

#[test]
fn failed_prefetch_and_visual_pages_retry_without_stalling_healthy_contacts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let index = Arc::make_mut(w.regions.as_mut().unwrap());
    index.visual_radius = 32.;
    index.prefetch_margin = 64.;
    let r = index.regions.iter().find(|r| r.tile == [2, 0]).unwrap();
    let digest = r.digest.clone();
    let path = dir.path().join(&r.pack);
    let payload = fs::read(&path)?;
    let mut bad = payload.clone();
    bad[r.offset as usize] ^= 0xff;
    fs::write(&path, bad)?;
    let mut rt = Residency::open(&w)?.unwrap();
    let now = Instant::now();
    settle_at(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO], now)?;
    assert_eq!(rt.counts().failed_pages, 1);
    assert_eq!(rt.page_errors().next().unwrap().0, digest);
    assert_eq!(rt.counts().missing_visual, 0);
    assert_eq!(rt.counts().active, 1);
    assert_eq!(rt.counts().proxies, 2);
    assert!(!w.partition.waiting);

    let far = Vec3::X * 90.;
    let views = [Vec3::ZERO, far];
    rt.advance_at(&mut w, &views, &[Vec3::ZERO], now)?;
    assert_eq!(rt.counts().missing_visual, 1);
    assert_eq!(rt.coverage_holes().as_ref(), &[[2, 0]]);
    assert!(!w.partition.waiting);

    fs::write(&path, payload)?;
    let actors = [Vec3::ZERO, far];
    let retry = now + Duration::from_millis(rt.policy.retry_ms);
    rt.advance_at(&mut w, &views, &actors, retry - Duration::from_nanos(1))?;
    assert_eq!(rt.counts().pending, 0);
    assert!(w.partition.waiting);
    settle_at(&mut rt, &mut w, &views, &actors, retry)?;
    assert_eq!(rt.counts().failed_pages, 0);
    assert_eq!(rt.counts().missing_visual, 0);
    assert_eq!(rt.counts().active, 2);
    assert!(rt.coverage_holes().is_empty());
    assert_eq!(rt.counts().proxies, 3);
    assert!(!w.partition.waiting);
    Ok(())
}

#[test]
fn prefetched_region_enters_the_visible_set_without_another_read() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let index = Arc::make_mut(w.regions.as_mut().unwrap());
    index.visual_radius = 32.;
    index.prefetch_margin = 64.;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    let initial = rt.counts();
    assert_eq!(initial.missing_visual, 0);
    assert_eq!(initial.proxies, 2);
    assert_eq!(initial.active, 0);
    rt.advance(&mut w, &[Vec3::X * 65.], &[])?;
    assert_eq!(rt.counts().pending, 0);
    assert_eq!(rt.counts().missing_visual, 0);
    assert!(
        rt.proxies()
            .iter()
            .flat_map(|p| p.in_frame(w.region_origin))
            .any(|p| p.model.w_axis.x == 90.)
    );
    Ok(())
}

#[test]
fn packed_pages_keep_authored_identity_across_recook_and_large_coordinates() -> Result<()> {
    let first = tempfile::tempdir()?;
    let second = tempfile::tempdir()?;
    let prototype = Prototype {
        mesh: 12,
        interactive: true,
        entity: Entity::default(),
    };
    let origin = [7_000_000_000, -9_000_000_000];
    let object = |key, x| {
        Placement::in_cell(
            key,
            0,
            origin,
            Mat4::from_translation(Vec3::new(x, 0., 2.25)),
        )
    };
    for (dir, rows, expected) in [
        (first.path(), vec![object(42, 1.125)], 1.125),
        (
            second.path(),
            vec![object(43, 3.), object(42, 4.375)],
            4.375,
        ),
    ] {
        let index = WorldIndex::cook(dir, vec![prototype.clone()], rows)?;
        assert!(index.object_cell(FIRST + 42)?.is_some());
        assert!(index.object_cell(FIRST + 44)?.is_none());
        let mut w = World {
            region_origin: origin,
            regions: Some(Arc::new(index)),
            ..Default::default()
        };
        let mut rt = Residency::open(&w)?.unwrap();
        settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
        assert_eq!(w.entities[&(FIRST + 42)].local.w_axis.x, expected);
        w.destroy_placement(FIRST + 42)?;
        assert!(w.destroy_placement(FIRST + 44).is_err());
    }
    assert!(
        WorldIndex::cook(
            second.path(),
            vec![prototype],
            [object(1, 2.), object(1, 4.)]
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn coarse_cell_is_continuous_and_cross_cell_contacts_are_actor_local() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut entity = Entity::default();
    entity.components.insert(
        crate::physics::COLLIDER.into(),
        serde_json::to_value(crate::physics::BoxCollider {
            half_extents: Vec3::new(24., 1., 1.),
            ..Default::default()
        })?,
    );
    let prototypes = vec![
        Prototype {
            entity,
            interactive: true,
            mesh: 4,
        },
        Prototype {
            entity: Entity::default(),
            interactive: false,
            mesh: 5,
        },
    ];
    let rows = [
        Placement::identified(0, 0, Mat4::from_translation(Vec3::X * 31.)),
        Placement::identified(1, 1, Mat4::from_translation(Vec3::X * 30.)),
        Placement::identified(2, 0, Mat4::from_translation(Vec3::X * 200.)),
    ];
    let mut index = WorldIndex::cook(dir.path(), prototypes, rows)?;
    index.set_cell_proxy([0, 0], 150, Mat4::from_translation(Vec3::X * 16.))?;
    index.visual_radius = 100.;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    let actors = [(7, Vec3::X * 52.), (8, Vec3::X * 120.)];
    rt.advance_actors(&mut w, &[Vec3::ZERO], &actors, 0.016)?;
    assert!(!w.region_contact_ready(7));
    assert!(w.region_contact_ready(8));
    assert!(!w.partition.waiting);
    assert_eq!(rt.counts.coarse_cells, 1);
    assert_eq!(rt.proxies.iter().map(|p| p.len()).sum::<usize>(), 1);
    let deadline = Instant::now() + Duration::from_secs(3);
    while !w.region_contact_ready(7) || rt.counts.pending > 0 {
        ensure!(Instant::now() < deadline, "contact timeout");
        rt.advance_actors(&mut w, &[Vec3::ZERO], &actors, 0.016)?;
        std::thread::yield_now();
    }
    assert!(w.entities.contains_key(&FIRST));
    assert_eq!(rt.counts.coarse_cells, 0);
    assert_eq!(rt.counts.proxies, 2);
    rt.advance_actors(&mut w, &[Vec3::X * -75.], &actors, 0.016)?;
    assert_eq!(rt.counts.coarse_cells, 1);
    assert_eq!(rt.counts.proxies, 1);
    Ok(())
}

#[test]
fn identified_coarse_part_keeps_one_id_through_fine_pages_and_actor_migration() -> Result<()> {
    use crate::movement::character::{CHARACTER_BODY, CharacterBody};
    let dir = tempfile::tempdir()?;
    let pos = Mat4::from_translation(Vec3::new(30., 0., 4.));
    let proto = Prototype {
        mesh: 11,
        interactive: true,
        entity: Entity {
            components: [
                (
                    CHARACTER_BODY.into(),
                    serde_json::to_value(CharacterBody::new(Vec3::ZERO))?,
                ),
                (PROXY_MESH.into(), 11.into()),
            ]
            .into(),
            ..Default::default()
        },
    };
    let mut index = WorldIndex::cook(dir.path(), vec![proto], [Placement::identified(18, 0, pos)])?;
    index.visual_radius = 200.;
    index.set_cell_proxies_identified([0, 0], vec![(11, pos, Some(18))])?;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    let id = FIRST + 18;
    let draws = |rt: &Residency| {
        rt.proxies
            .iter()
            .flat_map(|v| v.iter())
            .filter(|p| p.id == id)
            .copied()
            .collect::<Vec<_>>()
    };
    let far = [Vec3::new(171., 0., 4.)];
    rt.advance(&mut w, &far, &[])?;
    assert_eq!(draws(&rt).len(), 1);
    assert_eq!(draws(&rt)[0].model, pos);
    let close = [pos.w_axis.truncate()];
    settle(&mut rt, &mut w, &close, &close)?;
    assert!(w.entities.contains_key(&id));
    assert_eq!(draws(&rt).len(), 1);
    let moved = Mat4::from_translation(Vec3::new(34., 0., 4.));
    w.entities.get_mut(&id).unwrap().local = moved;
    w.set_typed_component(id, PROXY_MESH, 13u64);
    rt.complete_actor_step(&mut w);
    settle(&mut rt, &mut w, &far, &[])?;
    assert!(!w.entities.contains_key(&id));
    let after = draws(&rt);
    assert_eq!(after.len(), 1);
    assert_eq!((after[0].mesh, after[0].model), (13, moved));
    Ok(())
}

#[test]
fn missing_decorative_range_does_not_block_nearby_actor() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let index = w.regions.as_ref().unwrap();
    let r = index.regions.iter().find(|r| !r.contact).unwrap();
    let mut f = fs::OpenOptions::new()
        .write(true)
        .open(dir.path().join(&r.pack))?;
    f.seek(SeekFrom::Start(r.offset))?;
    f.write_all(&[255; 8])?;
    drop(f);
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert_eq!(rt.counts.failed_pages, 1);
    assert_eq!(rt.counts.active, 1);
    assert!(w.region_contact_ready(1));
    Ok(())
}

#[test]
fn rebasing_preserves_actor_interpolation_contacts_and_dormant_save_overlays() -> Result<()> {
    use crate::movement::character::CharacterBody;
    let assets = tempfile::tempdir()?;
    let saved = tempfile::tempdir()?;
    let mut w = world(assets.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO])?;
    w.set_local(FIRST, Mat4::from_translation(Vec3::X * 96.125))?;
    settle(&mut rt, &mut w, &[], &[])?;
    let start = Vec3::new(96.25, 0., 1.);
    let id = w.spawn(Entity {
        local: Mat4::from_translation(start),
        ..Default::default()
    });
    w.set_character_body(id, CharacterBody::new(start))?;
    let child = w.spawn(Entity {
        parent: Some(id),
        local: Mat4::from_translation(Vec3::Y),
        ..Default::default()
    });
    Arc::make_mut(&mut w.substep_history)
        .insert(id, ("walking", Mat4::from_translation(start - Vec3::X)));
    w.clock_alpha.insert("walking", 0.3);
    let interpolated = w.interpolated_local(id, true).w_axis.truncate();
    let child_local = w.entities[&child].local;
    let ballistic_before = w.character_body(id)?.unwrap().particle;
    let eye = crate::render::Camera {
        target: start,
        ..Default::default()
    };
    let shift = w.rebase_regions([3, 0])?;
    assert_eq!(shift, Vec3::X * 96.);
    let projected = eye.view_projection([512, 512]).project_point3(start);
    let new_eye = crate::render::Camera {
        target: eye.target - shift,
        ..eye
    };
    assert!(
        (new_eye
            .view_projection([512, 512])
            .project_point3(start - shift)
            - projected)
            .length()
            < 1e-5
    );
    assert!(
        (w.interpolated_local(id, true).w_axis.truncate() - (interpolated - shift)).length() < 1e-5
    );
    assert_eq!(w.entities[&child].local, child_local);
    let ballistic_after = w.character_body(id)?.unwrap().particle;
    assert_eq!(ballistic_after.position, ballistic_before.position - shift);
    assert_eq!(ballistic_after.momentum, ballistic_before.momentum);
    let path = saved.path().join("crossing.json");
    w.save(&path)?;
    let mut loaded = World::load(&path)?;
    assert_eq!(loaded.region_origin, [3, 0]);
    let mut loaded_rt = Residency::open(&loaded)?.unwrap();
    settle(&mut loaded_rt, &mut loaded, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert_eq!(loaded.entities[&FIRST].local.w_axis.x, 0.125);
    assert!(
        loaded
            .entities
            .has_component(FIRST, crate::physics::COLLIDER)
    );
    assert!(loaded.region_contact_ready(id));
    Ok(())
}
#[test]
fn plugin_rebase_failure_restores_original_world() -> Result<()> {
    let assets = tempfile::tempdir()?;
    let mut w = world(assets.path())?;
    let id = w.spawn(Entity::default());
    w.register_region_rebase(|_, _, _| anyhow::bail!("test hook rejected"));
    assert!(w.rebase_regions([1, 0]).is_err());
    assert_eq!(w.region_origin, [0, 0]);
    assert_eq!(w.entities[&id].local, Mat4::IDENTITY);
    Ok(())
}

#[test]
fn deleting_a_cold_placement_invalidates_its_baked_aggregate() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let index = Arc::make_mut(w.regions.as_mut().unwrap());
    index.visual_radius = 100.;
    index.set_cell_proxy([0, 0], 159, Mat4::IDENTITY)?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[-Vec3::X * 74.], &[])?;
    assert_eq!(rt.counts.coarse_cells, 1);
    w.destroy_placement(FIRST)?;
    settle(&mut rt, &mut w, &[-Vec3::X * 74.], &[])?;
    assert_eq!(rt.counts.coarse_cells, 0);
    assert_eq!(rt.counts.proxies, 1);
    assert_eq!(
        rt.proxies.iter().flat_map(|p| p.iter()).next().unwrap().id,
        FIRST + 1
    );
    Ok(())
}

#[test]
fn regional_actor_migrates_then_restores_by_destination_with_same_authored_id() -> Result<()> {
    use crate::movement::character::{CHARACTER_BODY, CharacterBody};
    let dir = tempfile::tempdir()?;
    let save = tempfile::tempdir()?;
    let mut actor = Entity::default();
    actor.components.insert(
        CHARACTER_BODY.into(),
        serde_json::to_value(CharacterBody::new(Vec3::ZERO))?,
    );
    let start = Vec3::new(250., 0., 1.);
    let dst = Vec3::new(600.25, 0., 1.);
    let index = WorldIndex::cook(
        dir.path(),
        vec![Prototype {
            entity: actor,
            interactive: true,
            mesh: 12,
        }],
        [Placement::identified(405, 0, Mat4::from_translation(start))],
    )?;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    let id = FIRST + 405;
    settle(&mut rt, &mut w, &[start], &[])?;
    assert_eq!(w.character_body(id)?.unwrap().particle.position, start);
    assert_eq!(w.region_actor_cell(id), Some([7, 0]));
    let mut body = w.character_body(id)?.unwrap();
    body.particle.position = dst;
    body.particle.momentum = Vec3::X * 3.;
    w.set_character_body(id, body)?;
    w.set_local(id, Mat4::from_translation(dst))?;
    rt.complete_actor_step(&mut w);
    assert_eq!(rt.counts.actor_migrations, 1);
    assert_eq!(w.region_actor_cell(id), Some([18, 0]));
    assert!(w.live_actors_in_cell([7, 0]).next().is_none());
    assert_eq!(w.live_actors_in_cell([18, 0]).collect::<Vec<_>>(), [id]);
    rt.advance_actors(&mut w, &[Vec3::ZERO], &[(id, dst)], 1. / 60.)?;
    assert!(
        !w.entities.contains_key(&id),
        "NPC kept its own cell resident"
    );
    assert_eq!(w.region_actor_cell(id), Some([18, 0]));
    let path = save.path().join("actor.json");
    w.save(&path)?;
    let mut loaded = World::load(&path)?;
    let mut rt = Residency::open(&loaded)?.unwrap();
    settle(&mut rt, &mut loaded, &[start], &[])?;
    assert!(
        !loaded.entities.contains_key(&id),
        "actor respawned at authored source"
    );
    settle(&mut rt, &mut loaded, &[dst], &[])?;
    let body = loaded.character_body(id)?.unwrap();
    assert_eq!(body.particle.position, dst);
    assert_eq!(body.particle.momentum, Vec3::X * 3.);
    assert_eq!(
        loaded.live_actors_in_cell([18, 0]).collect::<Vec<_>>(),
        [id]
    );
    Ok(())
}

#[cfg(windows)]
#[test]
fn publishes_reopens_and_exports_beyond_windows_max_path() -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let root = tempfile::tempdir_in("target")?;
    let mut dir = root.path().to_owned();
    while dir.as_os_str().encode_wide().count() < 340 {
        dir.push("mapped-sector-catalog-for-large-worlds");
    }
    let packed = WorldIndex::open_or_cook(&dir, |p| Ok((*world(p)?.regions.unwrap()).clone()))?;
    assert!(dir.join("directory-v4.json").is_file());
    assert!(dir.join(&packed.objects).is_file());
    // A second publisher validates the immutable pack and table already at their final names.
    world(&dir)?;
    let reopened =
        WorldIndex::open_or_cook(&dir, |_| anyhow::bail!("manifest unexpectedly missing"))?;
    assert_eq!(reopened.placements(), 3);
    let export = dir.join("export");
    reopened.export(&export)?;
    let mut relocated = reopened.clone();
    relocated.relocate(&export)?;
    let mut w = World {
        regions: Some(Arc::new(relocated)),
        ..Default::default()
    };
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert!(w.entities.contains_key(&FIRST));
    assert_eq!(rt.counts.failed_pages, 0);
    Ok(())
}

#[test]
fn contact_tiles_export_join_retry_and_evict_without_creating_visual_proxies() -> Result<()> {
    use crate::physics::{HEIGHTFIELD, HeightField};
    let cook = tempfile::tempdir()?;
    let archive = tempfile::tempdir()?;
    let mut prototypes = Vec::new();
    let mut rows = Vec::new();
    for z in 0..2 {
        for x in 0..2 {
            // z+x evaluated in the same frame on either side of every edge.
            let h = (x + z) as f32;
            let field = HeightField {
                size: [2, 2],
                spacing: glam::Vec2::splat(CELL),
                layers: u32::MAX,
                heights: [h, h + 1., h + 1., h + 2.].into(),
            };
            let n = prototypes.len() as u32;
            prototypes.push(Prototype::heightfield(
                cook.path(),
                format!("ground {n}"),
                &field,
            )?);
            rows.push(Placement::in_cell(u64::from(n), n, [x, z], Mat4::IDENTITY));
        }
    }
    let digest = terrain::source(&prototypes[0])?.unwrap().digest;
    let path = archive.path().join("land.json");
    World {
        regions: Some(Arc::new(WorldIndex::cook(cook.path(), prototypes, rows)?)),
        ..Default::default()
    }
    .save(&path)?;
    drop(cook);
    let mut w = World::load(&path)?;
    let payload = archive.path().join("regions").join(digest);
    let bytes = fs::read(&payload)?;
    fs::write(&payload, &bytes[..bytes.len() - 1])?;
    let joint = Vec3::new(CELL, 2., CELL);
    let mut rt = Residency::open(&w)?.unwrap();
    let now = Instant::now();
    settle_at(&mut rt, &mut w, &[joint], &[joint], now)?;
    assert!(w.partition.waiting);
    assert_eq!(rt.counts().failed_pages, 1);
    assert_eq!(rt.counts().active, 3);
    assert!(!w.entities.contains_key(&FIRST));
    fs::write(payload, bytes)?;
    let retry = now + Duration::from_millis(rt.policy.retry_ms + 1);
    settle_at(&mut rt, &mut w, &[joint], &[joint], retry)?;
    assert!(rt.spawn_ready(&w, None));
    assert_eq!(rt.counts().active, 4);
    assert_eq!(rt.counts().proxies, 0);
    for (i, vertex) in [3, 2, 1, 0].into_iter().enumerate() {
        assert_eq!(
            w.typed_component::<HeightField>(FIRST + i as u64, HEIGHTFIELD)?
                .unwrap()
                .heights[vertex],
            2.
        );
    }
    settle(&mut rt, &mut w, &[joint], &[])?;
    assert_eq!(rt.counts().active, 0);
    assert_eq!(rt.counts().payload_bytes, 0);
    assert!(w.saved_region_changes()?.is_empty());
    Ok(())
}

#[test]
fn hibernation_keeps_a_live_incarnation_on_failure_and_drops_transient_state_on_success()
-> Result<()> {
    #[derive(Clone)]
    struct Unsaveable;
    impl Serialize for Unsaveable {
        fn serialize<S: serde::Serializer>(&self, _: S) -> std::result::Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("component checkpoint failed"))
        }
    }
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    assert_eq!(w.placement_state(FIRST)?, Some(PlacementState::Authored));
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO])?;
    w.set_typed_component(FIRST, "test.checkpoint", Unsaveable);
    Arc::make_mut(&mut w.substep_history)
        .insert(FIRST, ("walking", Mat4::from_translation(Vec3::X)));
    assert!(rt.advance(&mut w, &[], &[]).is_err());
    assert!(matches!(
        w.placement_state(FIRST)?,
        Some(PlacementState::Active { .. })
    ));
    assert!(w.substep_history.contains_key(&FIRST));
    w.set_typed_component(FIRST, "test.checkpoint", 7u32);
    let first_incarnation = w.entities.incarnation(FIRST);
    settle(&mut rt, &mut w, &[], &[])?;
    assert_eq!(
        w.placement_state(FIRST)?,
        Some(PlacementState::Dormant { cell: [0, 0] })
    );
    assert!(!w.substep_history.contains_key(&FIRST));
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO])?;
    let incarnation = w.entities.incarnation(FIRST);
    assert_ne!(incarnation, first_incarnation);
    w.entities.get_mut(&FIRST).unwrap().name = "awake".into();
    assert_eq!(w.entities.incarnation(FIRST), incarnation);
    assert_eq!(
        w.typed_component::<u32>(FIRST, "test.checkpoint")?
            .as_deref(),
        Some(&7)
    );
    w.destroy_placement(FIRST)?;
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert_eq!(w.placement_state(FIRST)?, Some(PlacementState::Destroyed));
    assert!(!w.entities.contains_key(&FIRST));
    Ok(())
}

#[test]
fn clean_roots_retire_together_and_publish_individual_structure_edits() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let entity = Entity {
        instance: Some(crate::scene::Instance::new(1, None)),
        ..Default::default()
    };
    let index = WorldIndex::cook(
        directory.path(),
        vec![Prototype {
            mesh: 1,
            interactive: true,
            entity,
        }],
        (0..4).map(|id| Placement::identified(id, 0, Mat4::IDENTITY)),
    )?;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO])?;
    let roots = [FIRST, FIRST + 1, FIRST + 2, FIRST + 3];
    assert_eq!(w.partition.live.len(), roots.len());
    let weak = w.weak_placement(FIRST).unwrap();
    w.set_actor_cell(FIRST, Some([0, 0]));
    w.partition.blocked.insert(FIRST);
    Arc::make_mut(&mut w.substep_history).insert(FIRST, ("resting", Mat4::IDENTITY));
    let snapshot = w.clone();
    let cursor = w.entities.cursor();
    assert_eq!(
        w.hibernate_placements(&roots, Instant::now(), Duration::MAX)?,
        roots.len()
    );
    let edits: BTreeSet<_> = w.entities.changes(&cursor).unwrap().writes().collect();
    for id in roots {
        assert!(edits.contains(&(id, crate::scene::changes::Write::Structure)));
        assert!(snapshot.entities.contains_key(&id));
        assert!(!w.entities.contains_key(&id));
    }
    assert_eq!(weak.resolve(&snapshot), Some(FIRST));
    assert_eq!(weak.resolve(&w), None);
    assert_eq!(w.region_actor_cell(FIRST), None);
    assert!(!w.partition.blocked.contains(&FIRST) && !w.substep_history.contains_key(&FIRST));
    assert!(w.region_changes.is_empty());
    Ok(())
}

#[test]
fn mixed_hibernation_batch_retries_without_losing_a_neighbor_or_old_snapshot() -> Result<()> {
    #[derive(Clone)]
    struct Broken;
    impl Serialize for Broken {
        fn serialize<S: serde::Serializer>(&self, _: S) -> std::result::Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("failed batch checkpoint"))
        }
    }
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO, Vec3::X * 90.])?;
    let ids = [FIRST, FIRST + 2];
    let weak = w.weak_placement(FIRST).unwrap();
    let snapshot = w.clone();
    w.set_typed_component(FIRST, "test.saved", 9u32);
    w.set_typed_component(FIRST + 2, "test.bad", Broken);
    assert!(
        w.hibernate_placements(&ids, Instant::now(), Duration::MAX)
            .is_err()
    );
    assert!(w.region_changes.is_empty());
    assert!(ids.iter().all(|id| w.entities.contains_key(id)));
    w.set_typed_component(FIRST + 2, "test.bad", 3u32);
    assert_eq!(
        w.hibernate_placements(&ids, Instant::now(), Duration::MAX)?,
        2
    );
    assert!(ids.iter().all(|id| !w.entities.contains_key(id)));
    assert_eq!(weak.resolve(&w), None);
    assert_eq!(weak.resolve(&snapshot), Some(FIRST));
    settle(&mut rt, &mut w, &[], &[Vec3::ZERO, Vec3::X * 90.])?;
    assert_eq!(*w.typed_component::<u32>(FIRST, "test.saved")?.unwrap(), 9);
    assert_eq!(
        *w.typed_component::<u32>(FIRST + 2, "test.bad")?.unwrap(),
        3
    );
    assert_eq!(weak.resolve(&w), None);
    Ok(())
}

#[test]
fn destruction_while_request_is_in_flight_survives_reopening_the_world() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let save = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    rt.advance(&mut w, &[], &[Vec3::ZERO])?;
    assert!(rt.counts().pending > 0);
    w.destroy_placement(FIRST)?;
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    let path = save.path().join("destroyed.json");
    w.save(&path)?;
    let mut w = World::load(&path)?;
    assert_eq!(w.placement_state(FIRST)?, Some(PlacementState::Destroyed));
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert!(!w.entities.contains_key(&FIRST));
    assert_eq!(w.placement_state(FIRST + 100)?, None);
    Ok(())
}

#[test]
fn custom_actor_checkpoints_animation_and_changes_ownership_without_a_builtin_mover() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let save = tempfile::tempdir()?;
    let entity = Entity {
        components: [(REGIONAL_ACTOR.into(), true.into())].into(),
        ..Default::default()
    };
    let index = WorldIndex::cook(
        dir.path(),
        vec![Prototype {
            entity,
            interactive: true,
            mesh: 19,
        }],
        [Placement::identified(8, 0, Mat4::IDENTITY)],
    )?;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    let actor = FIRST + 8;
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    assert_eq!(w.active_region_actors().collect::<Vec<_>>(), [actor]);
    w.set_typed_component(actor, "game.animation.phase", 0.375f32);
    let dst = Vec3::new(-135., 0., 133.);
    w.set_local(actor, Mat4::from_translation(dst))?;
    rt.complete_actor_step(&mut w);
    assert_eq!(w.region_actor_cell(actor), Some([-5, 4]));
    settle(&mut rt, &mut w, &[], &[])?;
    assert_eq!(
        w.placement_state(actor)?,
        Some(PlacementState::Dormant { cell: [-5, 4] })
    );
    let path = save.path().join("agent.json");
    w.save(&path)?;
    let mut w = World::load(&path)?;
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO, dst], &[])?;
    assert_eq!(w.active_region_actors().collect::<Vec<_>>(), [actor]);
    assert_eq!(
        w.typed_component::<f32>(actor, "game.animation.phase")?
            .as_deref(),
        Some(&0.375)
    );
    assert_eq!(w.entities[&actor].local.w_axis.truncate(), dst);
    Ok(())
}

#[test]
fn failed_activation_releases_bindings_and_retries_the_same_placement() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let mut rt = Residency::open(&w)?.unwrap();
    let id = FIRST + 2;
    let at = Vec3::X * 90.;
    w.register_region_rebase(|world, id, _| {
        world.set_typed_component(id, "test.activation", 1u32);
        anyhow::bail!("init failed")
    });
    assert!(settle(&mut rt, &mut w, &[], &[at]).is_err());
    assert!(!w.entities.contains_key(&id));
    assert!(!w.entities.pool.has_any_for_entity(id));
    assert_eq!(w.placement_state(id)?, Some(PlacementState::Authored));
    assert!(w.saved_region_changes()?.is_empty());
    w.partition.rebase_hooks.clear();
    settle(&mut rt, &mut w, &[], &[at])?;
    assert!(matches!(
        w.placement_state(id)?,
        Some(PlacementState::Active { .. })
    ));
    assert!(!w.entities.has_component(id, "test.activation"));
    Ok(())
}

#[test]
fn actor_at_simulation_boundary_does_not_wait_on_a_neighbour_outside_its_window() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let actor = Entity {
        components: [(REGIONAL_ACTOR.into(), true.into())].into(),
        ..Default::default()
    };
    let index = WorldIndex::cook(
        dir.path(),
        vec![Prototype {
            entity: actor,
            interactive: true,
            mesh: 42,
        }],
        [
            Placement::identified(0, 0, Mat4::from_translation(Vec3::X * 79.)),
            Placement::identified(1, 0, Mat4::from_translation(Vec3::X * 85.)),
        ],
    )?;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    rt.policy.actor_radius = 80.;
    rt.policy.activate_radius = 7.;
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    rt.advance_drivers(
        &mut w,
        &[Vec3::ZERO],
        &crate::movement::MovementControls::default(),
        0.,
    )?;
    assert!(w.entities.contains_key(&FIRST));
    assert!(!w.entities.contains_key(&(FIRST + 1)));
    assert!(w.region_contact_ready(FIRST));
    settle(&mut rt, &mut w, &[Vec3::X * 85.], &[])?;
    w.set_typed_component(FIRST + 1, "game.animation.phase", 0.25f32);
    settle(&mut rt, &mut w, &[], &[])?;
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    rt.advance_drivers(
        &mut w,
        &[Vec3::ZERO],
        &crate::movement::MovementControls::default(),
        0.,
    )?;
    assert!(matches!(
        w.placement_state(FIRST + 1)?,
        Some(PlacementState::Dormant { .. })
    ));
    assert!(w.region_contact_ready(FIRST));
    Ok(())
}

#[test]
fn leased_prefab_keeps_links_through_migration_and_checkpoints_all_members() -> Result<()> {
    use crate::{
        movement::linear::{LINEAR_BODY, LinearBody},
        scene::{Interpolation, Skin, Track, TrackValues},
    };
    let dir = tempfile::tempdir()?;
    let save = tempfile::tempdir()?;
    let mut w = world(dir.path())?;
    let index = Arc::make_mut(w.regions.as_mut().unwrap());
    let root = &mut index.prototypes[0].entity;
    root.components.insert(REGIONAL_ACTOR.into(), true.into());
    root.components.insert(
        LINEAR_BODY.into(),
        serde_json::to_value(LinearBody {
            support: Some(member_ref(1)),
            ..Default::default()
        })?,
    );
    let joint = Entity {
        components: [(
            crate::physics::COLLIDER.into(),
            serde_json::to_value(crate::physics::BoxCollider::default())?,
        )]
        .into(),
        ..Default::default()
    };
    let local = Mat4::from_translation(Vec3::Y);
    let equipment = Entity {
        parent: Some(member_ref(1)),
        local,
        skin: Some(Box::new(Skin {
            joints: vec![member_ref(1)],
            inverse_bind: vec![Mat4::IDENTITY],
        })),
        components: [("game.socket".into(), member_ref(1).into())].into(),
        animation: Some(Arc::new(vec![
            Track {
                target: member_ref(1),
                times: vec![0.],
                values: TrackValues::Translation(vec![[0., 0., 0.]]),
                interpolation: Interpolation::Step,
            },
            Track {
                target: member_ref(0),
                times: vec![0.],
                values: TrackValues::Translation(vec![[1., 0., 0.]]),
                interpolation: Interpolation::Step,
            },
        ])),
        ..Default::default()
    };
    assert!(
        index
            .set_owned_members(
                0,
                vec![Entity {
                    parent: Some(member_ref(2)),
                    ..Default::default()
                }]
            )
            .is_err()
    );
    index.set_owned_members(0, vec![joint, equipment])?;
    w.register_prefab_references(|e, map| {
        if let Some(target) = e.components.get_mut("game.socket") {
            *target = map(target.as_u64().context("expected socket ID")?).into();
        }
        Ok(())
    });
    let (socket, bag) = (placement_member(FIRST, 1)?, placement_member(FIRST, 2)?);
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert_eq!(
        w.entities[&bag].components["game.socket"].as_u64(),
        Some(socket)
    );
    let lease = rt.hold_placement(&w, bag)?;
    let incarnation = w.entities.incarnation(bag);
    let weak = w.weak_placement(bag).unwrap();
    assert_eq!(weak.resolve(&w), Some(bag));
    assert_eq!(w.entities[&bag].parent, Some(socket));
    assert_eq!(w.entities[&bag].skin.as_ref().unwrap().joints, [socket]);
    assert_eq!(
        w.entities[&bag].animation.as_ref().unwrap()[0].target,
        socket
    );
    assert_eq!(
        w.typed_component::<LinearBody>(FIRST, LINEAR_BODY)?
            .unwrap()
            .support,
        Some(socket)
    );
    let new_pos = Vec3::new(-135., 0., 133.);
    w.set_local(FIRST, Mat4::from_translation(new_pos))?;
    rt.complete_actor_step(&mut w);
    w.set_typed_component(bag, "game.parcel.count", 3u32);
    w.rebase_regions([-4, 4])?;
    settle(&mut rt, &mut w, &[], &[])?;
    assert_eq!(w.region_actor_cell(FIRST), Some([-5, 4]));
    assert_eq!(w.entities.incarnation(bag), incarnation);
    assert_eq!(w.entities[&bag].local, local);
    let path = save.path().join("courier.json");
    w.save(&path)?;
    let mut reopened = World::load(&path)?;
    assert!(!reopened.entities.contains_key(&bag));
    let mut copy = Residency::open(&reopened)?.unwrap();
    let pos = w.entities[&FIRST].local.w_axis.truncate();
    settle(&mut copy, &mut reopened, &[pos], &[pos])?;
    assert_eq!(reopened.entities[&bag].parent, Some(socket));
    assert_eq!(
        reopened
            .typed_component::<u32>(bag, "game.parcel.count")?
            .as_deref(),
        Some(&3)
    );
    drop(lease);
    settle(&mut rt, &mut w, &[], &[])?;
    assert!(!w.entities.contains_key(&socket) && !w.entities.contains_key(&bag));
    let shift = w.rebase_regions([-5, 4])?;
    let pos = pos - shift;
    settle(&mut rt, &mut w, &[pos], &[pos])?;
    let tracks = w.entities[&bag].animation.as_ref().unwrap();
    let TrackValues::Translation(keys) = &tracks[1].values else {
        panic!("expected root translation keys")
    };
    assert_eq!(keys[0], [161., 0., -128.]);
    assert_ne!(w.entities.incarnation(bag), incarnation);
    assert_eq!(weak.resolve(&w), None);
    assert_eq!(weak.resolve(&reopened), None);
    let _lease = rt.hold_placement(&w, FIRST)?;
    w.destroy_placement(FIRST)?;
    settle(&mut rt, &mut w, &[pos], &[pos])?;
    assert!(!w.entities.contains_key(&bag));
    assert_eq!(w.placement_state(FIRST)?, Some(PlacementState::Destroyed));
    Ok(())
}

fn sector_fixture(dir: &Path, side: i64) -> Result<World> {
    use crate::scene::{Material, Mesh};
    let mut w = World::default();
    let material = w.spawn(Entity {
        material: Some(Box::new(Material::default())),
        ..Default::default()
    });
    let mesh = Mesh {
        positions: vec![
            [0., 0., 0.],
            [1024., 0., 0.],
            [0., 0., 1024.],
            [1024., 0., 1024.],
        ],
        normals: vec![[0., 1., 0.]; 4],
        uv: vec![[0., 0.]; 4],
        indices: vec![0, 2, 1, 1, 2, 3],
        joints: vec![],
        weights: vec![],
    };
    let asset = VisualAsset::cook_mesh(dir, &mesh)?;
    let mut sectors = Vec::new();
    let mut rows = Vec::new();
    for x in -side / 2..side / 2 {
        for z in -side / 2..side / 2 {
            let cell = [x * 32, z * 32];
            rows.push(Placement::in_cell(
                rows.len() as u64,
                0,
                cell,
                Mat4::IDENTITY,
            ));
            sectors.push(VisualSector {
                cell,
                bounds: [0., 0., 1024., 1024.],
                parts: vec![VisualPart {
                    name: "District".into(),
                    asset: asset.clone(),
                    material,
                    local: Mat4::IDENTITY,
                    components: Default::default(),
                }],
            });
        }
    }
    let mut index = WorldIndex::cook_with_sector_size(
        dir,
        vec![Prototype {
            mesh: 1,
            interactive: false,
            entity: Entity::default(),
        }],
        rows,
        32,
    )?;
    for (i, s) in sectors.iter().enumerate() {
        index.set_cell_proxies_identified(s.cell, vec![(1, Mat4::IDENTITY, Some(i as u64))])?;
    }
    index.package_coarse_geometry()?;
    index.set_visual_sectors(360., sectors)?;
    w.regions = Some(Arc::new(index));
    Ok(w)
}

#[test]
fn square_world_extent_does_not_increase_the_set_of_loaded_sectors_at_a_fixed_view() -> Result<()> {
    let mut reference = None;
    for side in [4i64, 16] {
        let dir = tempfile::tempdir()?;
        let save = tempfile::tempdir()?;
        let w = sector_fixture(dir.path(), side)?;
        let scene = save.path().join("square.json");
        w.save(&scene)?;
        drop(w);
        drop(dir);
        let mut w = World::load(&scene)?;
        let index = w.regions.clone().unwrap();
        assert!(index.coarse.is_empty());
        assert_eq!(index.packages.len(), (side * side) as usize);
        let mut rt = Residency::open(&w)?.unwrap();
        let mut states = Vec::new();
        for at in [
            Vec3::ZERO,
            Vec3::new(700., 0., 700.),
            Vec3::new(-128., 0., 128.),
        ] {
            settle(&mut rt, &mut w, &[at], &[])?;
            let c = rt.counts();
            assert_eq!((c.failed_pages, c.missing_visual_sectors), (0, 0));
            assert_eq!(w.partition.visual_rows.len(), c.visual_sectors);
            assert_eq!(w.assets().meshes.len(), usize::from(c.visual_sectors != 0));
            states.push((
                c.visual_sectors,
                c.visual_sector_bytes,
                c.pages,
                c.payload_bytes,
            ));
        }
        println!(
            "square {}m, {} sectors, {} bytes scene directory, working sets {:?}",
            side * 1024,
            index.visual_sector_count(),
            fs::metadata(&scene)?.len(),
            states
        );
        if let Some(first) = &reference {
            assert_eq!(first, &states);
        } else {
            reference = Some(states);
        }
    }
    Ok(())
}

#[test]
fn failed_visual_package_preserves_other_views_and_retries_after_repair() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = sector_fixture(dir.path(), 4)?;
    let index = w.regions.clone().unwrap();
    // The manifest is shared by these identical districts. A missing mesh must leave no partial rows.
    let p = index.scenery.parts(dir.path(), 0)?.remove(0);
    let VisualAsset::Mesh(key) = p.asset else {
        unreachable!()
    };
    let path = dir.path().join(key);
    let data = fs::read(&path)?;
    fs::write(&path, [0u8; 8])?;
    let mut rt = Residency::open(&w)?.unwrap();
    let now = Instant::now();
    settle_at(&mut rt, &mut w, &[Vec3::ZERO], &[], now)?;
    assert_eq!(rt.counts().missing_visual_sectors, 4);
    assert!(w.partition.visual_rows.is_empty() && !rt.spawn_ready(&w, None));
    fs::write(path, data)?;
    settle_at(
        &mut rt,
        &mut w,
        &[Vec3::ZERO],
        &[],
        now + Duration::from_secs(2),
    )?;
    assert!(rt.spawn_ready(&w, None));
    let first = w.partition.visual_rows.clone();
    let far = Vec3::new(1600., 0., 1600.);
    settle(&mut rt, &mut w, &[Vec3::ZERO, far], &[])?;
    assert!(
        first.is_subset(&w.partition.visual_rows) && w.partition.visual_rows.len() > first.len()
    );
    settle(&mut rt, &mut w, &[far], &[])?;
    // Both districts share the same immutable mesh inside WorldAssets; visual_rows holds only
    // instance part rows (zero intersection across districts) while the shared mesh stays live.
    assert!(
        first
            .intersection(&w.partition.visual_rows)
            .next()
            .is_none()
    );
    assert_eq!(w.assets().meshes.len(), 1);
    let sample_mesh = w
        .partition
        .visual_rows
        .iter()
        .find_map(|id| w.entities[id].instance.as_ref().map(|i| i.mesh))
        .unwrap();
    assert!(w.resolve_mesh(sample_mesh).is_some());
    Ok(())
}

#[test]
fn failed_coarse_package_uses_detail_outside_the_refinement_radius() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = sector_fixture(dir.path(), 4)?;
    let index = Arc::make_mut(w.regions.as_mut().unwrap());
    index.visual_radius = 128.;
    let package = index.packages.iter().find(|p| p.tile == [0, 0]).unwrap();
    fs::write(dir.path().join(&package.key), [0u8; 8])?;
    let mut rt = Residency::open(&w)?.unwrap();
    // The cell starts 96 m from the view, beyond the normal 76.8 m detail radius.
    settle(&mut rt, &mut w, &[Vec3::new(-96., 0., 1.)], &[])?;
    assert!(rt.counts().failed_pages > 0);
    assert_eq!(rt.counts().uncovered_cells, 0);
    assert_eq!(rt.counts().detailed_cells, 1);
    assert!(
        rt.proxies()
            .iter()
            .flat_map(|rows| rows.iter())
            .any(|p| p.mesh == 1)
    );
    Ok(())
}

#[test]
fn last_visual_part_missing_a_shared_dependency_cannot_publish_a_partial_sector() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut w = sector_fixture(dir.path(), 4)?;
    let index = Arc::make_mut(w.regions.as_mut().unwrap());
    let first = index.scenery.parts(dir.path(), 0)?.remove(0);
    let mut second = first.clone();
    second.asset = VisualAsset::Shared(732);
    index.set_visual_sectors(
        64.,
        vec![VisualSector {
            cell: [0, 0],
            bounds: [0., 0., 32., 32.],
            parts: vec![first, second],
        }],
    )?;
    let mut rt = Residency::open(&w)?.unwrap();
    let now = Instant::now();
    settle_at(&mut rt, &mut w, &[Vec3::ZERO], &[], now)?;
    assert!(w.partition.visual_rows.is_empty());
    assert_eq!(rt.counts().failed_pages, 1);
    let demo = World::demo();
    let mesh = demo.entities.values().find_map(|e| e.mesh.clone()).unwrap();
    w.entities.insert(
        732,
        Entity {
            mesh: Some(mesh),
            ..Default::default()
        },
    );
    settle_at(
        &mut rt,
        &mut w,
        &[Vec3::ZERO],
        &[],
        now + Duration::from_secs(2),
    )?;
    assert_eq!(w.partition.visual_rows.len(), 2);
    assert_eq!(w.assets().meshes.len(), 1);
    assert_eq!(rt.counts().failed_pages, 0);
    Ok(())
}

#[test]
fn visual_sector_stream_in_and_eviction_keeps_incremental_extraction() -> Result<()> {
    use crate::render::{Camera, MaterialPrograms, SceneExtractor};

    let dir = tempfile::tempdir()?;
    let mut w = sector_fixture(dir.path(), 4)?;
    let mut rt = Residency::open(&w)?.unwrap();
    let mut extractor = SceneExtractor::default();
    let materials = Arc::new(MaterialPrograms::default());
    let cam = Camera::default();

    // Baseline snapshot before any visual sector is resident.
    let initial = extractor.snapshot(&w, cam, [16, 16], materials.clone())?;
    assert!(initial.scene.stats.full_rebuild);
    let cursor = w.entities.cursor();

    // Stream in the visual sector around origin; meshes publish into WorldAssets and
    // part rows are plain leaves so Entities::journal must remain valid.
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[])?;
    assert!(!w.partition.visual_rows.is_empty());
    assert!(!w.assets().meshes.is_empty());
    assert!(
        w.entities.changes(&cursor).is_some(),
        "visual sector load must not invalidate Entities::journal"
    );
    let after_load = extractor.snapshot(&w, cam, [16, 16], materials.clone())?;
    assert!(
        !after_load.scene.stats.full_rebuild,
        "visual sector load should stay on the incremental extraction path"
    );

    // Move far away so the visual sector evicts cleanly without invalidating the journal.
    let cursor = w.entities.cursor();
    settle(&mut rt, &mut w, &[Vec3::new(10_000., 0., 0.)], &[])?;
    assert!(w.partition.visual_rows.is_empty());
    assert!(w.assets().meshes.is_empty());
    assert!(
        w.entities.changes(&cursor).is_some(),
        "visual sector eviction must not invalidate Entities::journal"
    );
    let after_evict = extractor.snapshot(&w, cam, [16, 16], materials)?;
    assert!(
        !after_evict.scene.stats.full_rebuild,
        "visual sector eviction should stay on the incremental extraction path"
    );
    Ok(())
}

#[test]
fn directory_fault_blocks_contacts_across_a_sector_edge_and_recovers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let index = WorldIndex::open_or_cook(dir.path(), |dir| {
        let field = crate::physics::HeightField {
            size: [2, 2],
            spacing: glam::Vec2::splat(64.),
            heights: [0.; 4].into(),
            layers: u32::MAX,
        };
        let template = Prototype::heightfield(dir, "edge".into(), &field)?;
        WorldIndex::cook_with_sector_size(
            dir,
            vec![template],
            [
                Placement::in_cell(10, 0, [-1, 0], Mat4::IDENTITY),
                Placement::in_cell(11, 0, [2000, 0], Mat4::IDENTITY),
            ],
            1,
        )
    })?;
    assert!(index.regions.is_empty() && index.prototypes.is_empty());
    let path = dir.path().join(&index.shards[0].key);
    let bytes = fs::read(&path)?;
    fs::write(&path, b"broken")?;
    let mut world = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    let mut rt = Residency::open(&world)?.unwrap();
    let now = Instant::now();
    let at = Vec3::X * 16.;
    settle_at(&mut rt, &mut world, &[at], &[at], now)?;
    assert_eq!(rt.counts().page_descriptors, 0);
    assert_eq!(rt.counts().failed_pages, 1);
    assert!(world.partition.waiting && !rt.spawn_ready(&world, None));
    fs::write(path, bytes)?;
    let retry = now + Duration::from_millis(rt.policy.retry_ms + 1);
    settle_at(&mut rt, &mut world, &[at], &[at], retry)?;
    assert!(!world.partition.waiting);
    assert_eq!(rt.counts().page_descriptors, 1);
    assert!(world.entities.contains_key(&(FIRST + 10)));
    world.set_typed_component(FIRST + 10, "game.surface_phase", 7u32);
    let save = tempfile::tempdir()?;
    let scene = save.path().join("world.json");
    world.save(&scene)?;
    let mut restored = World::load(&scene)?;
    let mut fresh = Residency::open(&restored)?.unwrap();
    settle(&mut fresh, &mut restored, &[at], &[at])?;
    assert_eq!(
        restored
            .typed_component::<u32>(FIRST + 10, "game.surface_phase")?
            .as_deref(),
        Some(&7)
    );
    settle_at(&mut rt, &mut world, &[CELL * 2000. * Vec3::X], &[], retry)?;
    assert_eq!(rt.counts().page_descriptors, 1);
    assert!(!world.entities.contains_key(&(FIRST + 10)));
    assert_eq!(rt.counts().cpu_staging_bytes, 0);
    Ok(())
}
#[test]
fn staging_budget_counts_overlapping_jobs_and_returns_credit_on_consumption() -> Result<()> {
    let mut budget = staging::Budget {
        limit: 1000,
        ..Default::default()
    };
    assert!(budget.reserve(600)?);
    assert!(!budget.reserve(500)?);
    assert!(budget.reserve(400)?);
    assert!(budget.reserve(1001).is_err());
    budget.release(600);
    assert!(budget.reserve(500)?);
    budget.release(400);
    budget.release(500);
    assert_eq!((budget.used, budget.peak, budget.deferred), (0, 1000, 1));
    Ok(())
}

#[test]
fn collision_only_templates_leave_shared_mesh_slots_stable_after_reopening() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut collider = Entity::default();
    collider.components.insert(
        crate::physics::COLLIDER.into(),
        serde_json::to_value(crate::physics::BoxCollider::default())?,
    );
    let index = WorldIndex::open_or_cook(dir.path(), |dir| {
        WorldIndex::cook(
            dir,
            vec![
                Prototype {
                    entity: collider,
                    interactive: true,
                    mesh: 0,
                },
                Prototype {
                    entity: Entity::default(),
                    interactive: false,
                    mesh: 32,
                },
            ],
            [
                Placement::in_cell(1, 0, [0, 0], Mat4::IDENTITY),
                Placement::in_cell(2, 1, [0, 0], Mat4::IDENTITY),
            ],
        )
    })?;
    assert!(index.shared(0).is_none());
    assert_eq!(index.shared(1).unwrap().mesh, 32);
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    crate::movement::register_scene_hooks();
    let mut rt = Residency::open(&w)?.unwrap();
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert!(
        w.entities
            .has_component(FIRST + 1, crate::physics::COLLIDER)
    );
    assert_eq!(rt.proxies().iter().map(|p| p.len()).sum::<usize>(), 1);
    Ok(())
}

#[test]
#[ignore = "release benchmark for main-thread hibernation of a 1,000-root interactive sector"]
fn thousand_placement_sector_hibernation() -> Result<()> {
    measure_sector_hibernation("unchanged", 1, false, false)
}

#[test]
#[ignore = "release benchmark for sparse placement keys and in-flight snapshots"]
fn sparse_sector_hibernation_with_snapshot() -> Result<()> {
    measure_sector_hibernation("sparse, snapshot", 97, false, true)?;
    measure_sector_hibernation("sparse, snapshot, 125 modified", 97, true, true)?;
    measure_random_and_mixed_sector_hibernation()
}

#[test]
fn region_chunks_group_mixed_and_random_keys_and_invalidate_weak_handles_on_unload() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let plain = Entity {
        instance: Some(crate::scene::Instance::new(1, None)),
        ..Default::default()
    };
    let mut collidable = plain.clone();
    collidable.components.insert(
        crate::physics::COLLIDER.into(),
        serde_json::to_value(crate::physics::BoxCollider::default())?,
    );
    let mut actor = collidable.clone();
    actor
        .components
        .insert(REGIONAL_ACTOR.into(), serde_json::Value::Bool(true));

    // Random non-monotonic 50-bit placement keys inside the same region cell [0, 0].
    let mut state = 0x1234_5678_9abc_def1u64;
    let mut next_key = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state & ((1u64 << 44) - 1)
    };
    let mut placements = Vec::new();
    let mut keys = Vec::new();
    for i in 0..96 {
        let key = next_key();
        keys.push(key);
        let proto = if i == 0 {
            2
        } else if i % 3 == 0 {
            1
        } else {
            0
        };
        placements.push(Placement::identified(key, proto, Mat4::IDENTITY));
    }
    let index = Arc::new(WorldIndex::cook(
        directory.path(),
        vec![
            Prototype {
                mesh: 1,
                interactive: true,
                entity: plain.clone(),
            },
            Prototype {
                mesh: 1,
                interactive: true,
                entity: collidable.clone(),
            },
            Prototype {
                mesh: 1,
                interactive: true,
                entity: actor.clone(),
            },
        ],
        placements,
    )?);
    let mut world = World {
        regions: Some(index.clone()),
        ..Default::default()
    };
    let mut ids = Vec::new();
    for (i, &key) in keys.iter().enumerate() {
        let id = FIRST + key;
        ids.push(id);
        let (proto, template) = if i == 0 {
            (2, &actor)
        } else if i % 3 == 0 {
            (1, &collidable)
        } else {
            (0, &plain)
        };
        world.activate_placement(
            lifecycle::Activation {
                id,
                prototype: proto,
                entity: template.clone(),
                original: template.clone(),
                shift: Vec3::ZERO,
                fresh: true,
            },
            &index,
        )?;
    }
    // 96 random-key entities across 3 signatures share ~5 chunks (NOT 96 sparse pages).
    assert_eq!(world.entities.group_count(), 3);
    assert!(
        world.entities.chunk_count() <= 8,
        "expected dense regional chunks, got {}",
        world.entities.chunk_count()
    );
    let actor_id = ids[0];
    let actor_slot = world.entities.slot_handle(actor_id).unwrap();
    let weak = world.weak_placement(actor_id).unwrap();
    assert_eq!(weak.resolve(&world), Some(actor_id));

    // Migrating actor to another cell preserves durable ID and runtime EntitySlot handle.
    assert!(world.set_actor_cell(actor_id, Some([3, -2])));
    assert_eq!(
        world.entities.group_of(actor_id).and_then(|g| g.region),
        Some([3, -2])
    );
    assert_eq!(world.entities.resolve_slot(actor_slot), Some(actor_id));
    assert_eq!(weak.resolve(&world), Some(actor_id));

    // Unloading invalidates old weak references even after re-activating the same durable ID.
    let snapshot = world.clone();
    let retired = world.hibernate_placements(&ids, Instant::now(), Duration::MAX)?;
    assert_eq!(retired, ids.len());
    assert!(world.entities.is_empty() && world.partition.live.is_empty());
    assert_eq!(world.entities.resolve_slot(actor_slot), None);
    assert_eq!(weak.resolve(&world), None);
    assert_eq!(snapshot.entities.len(), ids.len());
    assert_eq!(weak.resolve(&snapshot), Some(actor_id));

    world.activate_placement(
        lifecycle::Activation {
            id: actor_id,
            prototype: 2,
            entity: actor.clone(),
            original: actor,
            shift: Vec3::ZERO,
            fresh: true,
        },
        &index,
    )?;
    assert_eq!(world.entities.resolve_slot(actor_slot), None);
    assert_eq!(weak.resolve(&world), None);
    Ok(())
}

fn measure_random_and_mixed_sector_hibernation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let plain = Entity {
        instance: Some(crate::scene::Instance::new(1, None)),
        ..Default::default()
    };
    let mut mixed = plain.clone();
    mixed.components.insert(
        crate::physics::COLLIDER.into(),
        serde_json::to_value(crate::physics::BoxCollider::default())?,
    );
    let mut state = 0xfeed_face_cafe_beefu64;
    let mut keys = Vec::with_capacity(1000);
    for _ in 0..1000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        keys.push(state & ((1u64 << 44) - 1));
    }
    keys.sort_unstable();
    keys.dedup();
    let index = Arc::new(WorldIndex::cook(
        directory.path(),
        vec![
            Prototype {
                mesh: 1,
                interactive: true,
                entity: plain.clone(),
            },
            Prototype {
                mesh: 1,
                interactive: true,
                entity: mixed.clone(),
            },
        ],
        keys.iter()
            .enumerate()
            .map(|(i, &k)| Placement::identified(k, (i % 2) as u32, Mat4::IDENTITY)),
    )?);
    let mut world = World {
        regions: Some(index.clone()),
        ..Default::default()
    };
    let roots: Vec<_> = keys.iter().map(|&k| FIRST + k).collect();
    let mut times = Vec::new();
    let mut chunks = 0;
    let mut mem_bytes = 0;
    for _ in 0..8 {
        for (i, &id) in roots.iter().enumerate() {
            let proto = (i % 2) as u32;
            let tpl = if proto == 0 { &plain } else { &mixed };
            world.activate_placement(
                lifecycle::Activation {
                    id,
                    prototype: proto,
                    entity: tpl.clone(),
                    original: tpl.clone(),
                    shift: Vec3::ZERO,
                    fresh: true,
                },
                &index,
            )?;
        }
        chunks = world.entities.chunk_count();
        mem_bytes = world.entities.estimated_bytes() + world.partition.live.estimated_bytes();
        let snapshot = world.clone();
        let start = Instant::now();
        let retired = world.hibernate_placements(&roots, start, Duration::MAX)?;
        assert_eq!(retired, roots.len());
        times.push(start.elapsed().as_secs_f64() * 1000.);
        assert!(world.partition.live.is_empty() && world.entities.is_empty());
        assert_eq!(snapshot.entities.len(), roots.len());
    }
    times.sort_by(f64::total_cmp);
    eprintln!(
        "Hibernating {} random-key mixed-signature roots, main thread: median {:.3} ms, max {:.3} ms (chunks={}, mem={:.1} KiB)",
        roots.len(),
        (times[3] + times[4]) * 0.5,
        times[7],
        chunks,
        mem_bytes as f64 / 1024.
    );
    Ok(())
}

fn measure_sector_hibernation(
    label: &str,
    stride: u64,
    checkpoint: bool,
    hold_snapshot: bool,
) -> Result<()> {
    let directory = tempfile::tempdir()?;
    let prototype = Entity {
        instance: Some(crate::scene::Instance::new(1, None)),
        ..Default::default()
    };
    let index = Arc::new(WorldIndex::cook(
        directory.path(),
        vec![Prototype {
            mesh: 1,
            interactive: true,
            entity: prototype.clone(),
        }],
        (0..1000).map(|key| Placement::identified(key * stride, 0, Mat4::IDENTITY)),
    )?);
    let mut world = World {
        regions: Some(index.clone()),
        ..Default::default()
    };
    let roots: Vec<_> = (0..1000).map(|key| FIRST + key * stride).collect();
    let mut times = Vec::new();
    let mut chunks = 0;
    let mut mem_bytes = 0;
    for _ in 0..8 {
        for &id in &roots {
            world.activate_placement(
                lifecycle::Activation {
                    id,
                    prototype: 0,
                    entity: prototype.clone(),
                    original: prototype.clone(),
                    shift: Vec3::ZERO,
                    fresh: true,
                },
                &index,
            )?;
        }
        if checkpoint {
            for &id in roots.iter().step_by(8) {
                world.set_typed_component(id, "test.counter", times.len() as u32);
            }
        }
        chunks = world.entities.chunk_count();
        mem_bytes = world.entities.estimated_bytes() + world.partition.live.estimated_bytes();
        let snapshot = hold_snapshot.then(|| world.clone());
        let start = Instant::now();
        let retired = world.hibernate_placements(&roots, start, Duration::MAX)?;
        assert_eq!(retired, roots.len());
        times.push(start.elapsed().as_secs_f64() * 1000.);
        assert!(world.partition.live.is_empty() && world.entities.is_empty());
        assert_eq!(
            world.region_changes.records.len(),
            if checkpoint { 125 } else { 0 }
        );
        if let Some(snapshot) = snapshot {
            assert_eq!(snapshot.entities.len(), roots.len());
            assert_eq!(snapshot.partition.live.len(), roots.len());
        }
    }
    times.sort_by(f64::total_cmp);
    eprintln!(
        "Hibernating 1,000 {label} roots, main thread: median {:.3} ms, max {:.3} ms (chunks={chunks}, mem={:.1} KiB)",
        (times[3] + times[4]) * 0.5,
        times[7],
        mem_bytes as f64 / 1024.
    );
    Ok(())
}

#[test]
fn residency_loads_and_releases_rlrp_v3_package_dependencies() -> Result<()> {
    use crate::assets::registry::AssetKind;
    let dir = tempfile::tempdir()?;
    let mut w = world(dir.path())?;

    let mut index = (*w.regions.clone().unwrap()).clone();
    let region_idx = index
        .regions
        .iter()
        .position(|r| r.tile == [0, 0] && r.contact)
        .expect("contact region at [0, 0]");
    let rows: Vec<Placement> = vec![Placement::identified(0, 0, Mat4::IDENTITY)];

    // Write a real content-addressed Mesh dependency file inside `index.directory`
    // and replace cell [0, 0]'s pack with an RLRP v3 page declaring that dependency.
    let mesh = crate::assets::primitives::cube();
    let mesh_bytes = serde_json::to_vec(&mesh)?;
    let dep_digest: [u8; 32] = Sha256::digest(&mesh_bytes).into();
    let hex: String = dep_digest.iter().map(|b| format!("{b:02x}")).collect();
    std::fs::write(index.directory.join(&hex), &mesh_bytes)?;

    let v3_bytes = pack::encode_with_deps(
        &rows,
        &[pack::PackDependency {
            kind: AssetKind::Mesh,
            digest: dep_digest,
        }],
    );
    let page_digest: String = Sha256::digest(&v3_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let pack_name = page_digest.clone();
    std::fs::write(index.directory.join(&pack_name), &v3_bytes)?;
    let region = &mut index.regions[region_idx];
    region.pack = pack_name;
    region.offset = 0;
    region.stored_bytes = v3_bytes.len();
    region.digest = page_digest;
    w.regions = Some(Arc::new(index));

    let mut rt = Residency::open(&w)?.unwrap();
    assert_eq!(w.assets.meshes.len(), 0);
    settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO])?;
    assert_eq!(
        w.assets.meshes.len(),
        1,
        "RLRP v3 dependency must be committed into WorldAssets on page load"
    );

    // Move far away so cell [0, 0] evicts and releases its dependency lease.
    settle(&mut rt, &mut w, &[Vec3::X * 2000.], &[Vec3::X * 2000.])?;
    assert_eq!(
        w.assets.meshes.len(),
        0,
        "RLRP v3 dependency lease must be released when page unloads"
    );
    Ok(())
}

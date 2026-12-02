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
    index.read_batch(vec![2], &tx);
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
        if rt.counts().pending == 0 {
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
    assert!(w.region_waiting);
    assert!(w.entities.is_empty());
    rt.advance(&mut w, &[], &[])?;
    assert_eq!(rt.counts().failed_pages, 0);
    assert!(!w.region_waiting);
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
    assert!(!w.region_waiting);

    let far = Vec3::X * 90.;
    let views = [Vec3::ZERO, far];
    rt.advance_at(&mut w, &views, &[Vec3::ZERO], now)?;
    assert_eq!(rt.counts().missing_visual, 1);
    assert!(!w.region_waiting);

    fs::write(&path, payload)?;
    let actors = [Vec3::ZERO, far];
    let retry = now + Duration::from_millis(rt.policy.retry_ms);
    rt.advance_at(&mut w, &views, &actors, retry - Duration::from_nanos(1))?;
    assert_eq!(rt.counts().pending, 0);
    assert!(w.region_waiting);
    settle_at(&mut rt, &mut w, &views, &actors, retry)?;
    assert_eq!(rt.counts().failed_pages, 0);
    assert_eq!(rt.counts().missing_visual, 0);
    assert_eq!(rt.counts().active, 2);
    assert_eq!(rt.counts().proxies, 3);
    assert!(!w.region_waiting);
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
            .flat_map(|p| p.iter())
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
    index.set_cell_proxy([0, 0], 150, Mat4::from_translation(Vec3::X * 16.));
    index.visual_radius = 100.;
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
    let mut rt = Residency::open(&w)?.unwrap();
    let actors = [(7, Vec3::X * 52.), (8, Vec3::X * 120.)];
    rt.advance_actors(&mut w, &[Vec3::ZERO], &actors, 0.016)?;
    assert!(!w.region_contact_ready(7));
    assert!(w.region_contact_ready(8));
    assert!(!w.region_waiting);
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
    index.set_cell_proxies_identified([0, 0], vec![(11, pos, Some(18))]);
    let mut w = World {
        regions: Some(Arc::new(index)),
        ..Default::default()
    };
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
    index.set_cell_proxy([0, 0], 159, Mat4::IDENTITY);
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
    assert!(dir.join("directory-v2.json").is_file());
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

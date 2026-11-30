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
            Placement::new(0, Mat4::IDENTITY),
            Placement::new(1, Mat4::IDENTITY),
            Placement::new(0, Mat4::from_translation(Vec3::X * 90.)),
        ],
    )?;
    Ok(World {
        regions: Some(Arc::new(regions)),
        ..Default::default()
    })
}
fn settle(rt: &mut Residency, w: &mut World, views: &[Vec3], actors: &[Vec3]) -> Result<()> {
    let until = Instant::now() + Duration::from_secs(3);
    loop {
        rt.advance(w, views, actors)?;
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
    let r = &w.regions.as_ref().unwrap().regions[0];
    fs::write(dir.path().join(&r.digest), [0; 8])?;
    assert!(settle(&mut rt, &mut w, &[Vec3::ZERO], &[Vec3::ZERO]).is_err());
    assert!(w.entities.is_empty());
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

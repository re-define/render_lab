use anyhow::Result;
use glam::{Mat4, Vec3};
use rayon::ThreadPoolBuilder;
use render_lab::{
    engine::{
        BoundSystems, Edit, FixedDomain, Schedule, SimulationData,
        SimulationData::{Component, LocalTransform, LocalTransformsById},
        SimulationSystem, System, SystemAccess, SystemContext, SystemOrder, TickRate,
        TransformBindings, TransformTargets,
    },
    render::{Camera, SceneExtractor},
    scene::{Entity, Id, LocalPose, World},
};
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

struct Declared(SystemAccess<'static>);
impl SimulationSystem for Declared {
    fn access(&self) -> SystemAccess<'_> {
        self.0
    }
    fn run(&self, _: &mut SystemContext, _: f32) -> Result<()> {
        Ok(())
    }
}

struct AddEntity;
impl System for AddEntity {
    fn update(&self, w: &World, _: f32) -> Result<Edit> {
        let count = w.entities.len();
        Ok(Box::new(move |w| {
            w.spawn(Entity {
                name: count.to_string(),
                ..Default::default()
            });
        }))
    }
}

struct Nudge {
    id: Id,
    delta: f32,
}
impl SimulationSystem for Nudge {
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Nudge",
            reads: &[LocalTransform],
            writes: &[LocalTransform],
        }
    }
    fn run(&self, cx: &mut SystemContext, dt: f32) -> Result<()> {
        let local = cx.local(self.id)?.unwrap() * Mat4::from_translation(Vec3::X * self.delta * dt);
        cx.set_pose([(self.id, local)])
    }
}

type Job = dyn Fn(&mut SystemContext<'_>, f32) -> Result<()> + Send + Sync;
type Selector = dyn Fn(&TransformBindings<'_>) -> Result<TransformTargets> + Send + Sync;
struct Task {
    targets: Box<Selector>,
    access: SystemAccess<'static>,
    order: SystemOrder<'static>,
    job: Box<Job>,
}
impl SimulationSystem for Task {
    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        (self.targets)(bindings)
    }
    fn access(&self) -> SystemAccess<'_> {
        self.access
    }
    fn order(&self) -> SystemOrder<'_> {
        self.order
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        (self.job)(cx, dt)
    }
}

fn task(
    key: &'static str,
    after: &'static [&'static str],
    reads: &'static [SimulationData],
    writes: &'static [SimulationData],
    job: impl Fn(&mut SystemContext<'_>, f32) -> Result<()> + Send + Sync + 'static,
) -> Arc<dyn System> {
    scoped_task(
        key,
        after,
        reads,
        writes,
        |_| Ok(TransformTargets::default()),
        job,
    )
}

fn scoped_task(
    key: &'static str,
    after: &'static [&'static str],
    reads: &'static [SimulationData],
    writes: &'static [SimulationData],
    targets: impl Fn(&TransformBindings<'_>) -> Result<TransformTargets> + Send + Sync + 'static,
    job: impl Fn(&mut SystemContext<'_>, f32) -> Result<()> + Send + Sync + 'static,
) -> Arc<dyn System> {
    Arc::new(Task {
        targets: Box::new(targets),
        access: SystemAccess {
            name: key,
            reads,
            writes,
        },
        order: SystemOrder {
            key: Some(key),
            after,
        },
        job: Box::new(job),
    })
}

#[test]
fn automatic_groups_and_opaque_plugins_preserve_order_and_cap_catch_up() -> Result<()> {
    let mut schedule = Schedule::default();
    let write = |name| {
        Arc::new(Declared(SystemAccess {
            name,
            reads: &[],
            writes: &[Component("clock")],
        }))
    };
    let read = |name| {
        Arc::new(Declared(SystemAccess {
            name,
            reads: &[Component("clock")],
            writes: &[],
        }))
    };
    let unrelated = || {
        Arc::new(Declared(SystemAccess {
            name: "pose",
            reads: &[],
            writes: &[LocalTransform],
        }))
    };
    schedule.add_system(write("advance"));
    schedule.add_system(unrelated());
    schedule.add_system(read("consume"));
    schedule.add_system(read("observe"));
    schedule.add_system(write("reset"));
    schedule.stage(vec![write("one"), write("two")]);
    schedule.add_system(unrelated());
    let groups: Vec<Vec<_>> = schedule
        .stages()
        .map(|(group, _)| group.iter().map(|s| s.name).collect())
        .collect();
    assert_eq!(
        groups,
        [
            vec!["advance", "pose"],
            vec!["consume", "observe"],
            vec!["reset"],
            vec!["one"],
            vec!["two"],
            vec!["pose"]
        ]
    );
    let report = schedule.describe();
    for conflict in [
        "stage boundary: write/read component clock: advance → consume",
        "stage boundary: read/write component clock: observe → reset",
        "write/write component clock: one → two",
    ] {
        assert!(report.contains(conflict), "{report}");
    }

    // Opaque System plugins serialize commits within explicit stages and cap fixed catch-up.
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut w = Arc::new(World::default());
    let mut opaque_sched = Schedule::default();
    opaque_sched.stage(vec![Arc::new(AddEntity), Arc::new(AddEntity)]);
    opaque_sched.stage(vec![Arc::new(AddEntity)]);
    opaque_sched.tick(&mut w, 0.1, &pool)?;
    assert_eq!(
        w.entities
            .values()
            .map(|e| e.name.as_str())
            .collect::<Vec<_>>(),
        ["0", "1", "2"]
    );

    let mut capped_world = Arc::new(World::default());
    let mut capped = Schedule::default();
    capped.fixed_stage(Duration::from_millis(125), 2, vec![Arc::new(AddEntity)])?;
    for (dt, expected) in [(0.0625, 0), (0.0625, 1), (0.0, 1), (1.0, 3), (0.0, 3)] {
        capped.tick(&mut capped_world, dt, &pool)?;
        assert_eq!(capped_world.entities.len(), expected);
    }

    // Opaque plugin with empty access list still receives exclusive World write barrier.
    struct EmptyAccessOpaque;
    impl System for EmptyAccessOpaque {
        fn access(&self) -> SystemAccess<'_> {
            SystemAccess {
                name: "legacy",
                reads: &[],
                writes: &[],
            }
        }
        fn update(&self, _: &World, _: f32) -> Result<Edit> {
            Ok(Box::new(|_| {}))
        }
    }
    let mut s = Schedule::default();
    s.add_system(task("before", &[], &[], &[], |_, _| Ok(())));
    s.add_system(Arc::new(EmptyAccessOpaque));
    s.add_system(task("after", &[], &[], &[], |_, _| Ok(())));
    let stages = s.stages().map(|(a, _)| a.to_vec()).collect::<Vec<_>>();
    assert_eq!(stages.len(), 3);
    assert_eq!(stages[1][0].writes.as_ref(), [SimulationData::World]);
    Ok(())
}

#[test]
fn pose_batch_validates_before_commit_and_journals_only_changed_rows() -> Result<()> {
    let mut world = World::demo();
    let id = world
        .entities
        .iter()
        .find(|(_, e)| e.instance.is_some())
        .map(|(&id, _)| id)
        .unwrap();
    let removed = world.spawn(Default::default());
    let first = Mat4::from_translation(Vec3::X);
    let last = Mat4::from_translation(Vec3::Y);
    let mut extractor = SceneExtractor::default();
    let mut snapshot =
        |w: &World| extractor.snapshot(w, Camera::default(), [64, 32], Default::default());
    snapshot(&world)?;
    for (bad_id, invalid) in [
        (Id::MAX, first),
        (id, Mat4::from_cols_array(&[f32::NAN; 16])),
    ] {
        assert!(LocalPose::prepare(&world, [(id, first), (bad_id, invalid)]).is_err());
    }
    assert_eq!(snapshot(&world)?.scene.stats.entities_visited, 0);
    let pose = LocalPose::prepare(&world, [(id, first), (removed, last), (id, last)])?;
    world.entities.remove(&removed);
    snapshot(&world)?;
    pose.apply(&mut world);
    assert_eq!(world.entities[&id].local, last);
    let stats = snapshot(&world)?.scene.stats;
    assert_eq!((stats.entities_visited, stats.instances_updated), (1, 1));
    LocalPose::prepare(&world, [(id, last)])?.apply(&mut world);
    assert_eq!(snapshot(&world)?.scene.stats.entities_visited, 0);
    Ok(())
}

#[test]
fn named_domain_orders_reverse_registrations_rolls_back_failed_steps_and_preserves_other_clocks()
-> Result<()> {
    let clock = FixedDomain {
        name: "replay",
        step: Duration::from_secs_f64(1. / 60.),
        max_steps: 4,
    };
    let trailing = FixedDomain {
        name: "trailing",
        step: Duration::from_secs_f64(1. / 60.),
        max_steps: 4,
    };
    for workers in [1, 4] {
        let pool = ThreadPoolBuilder::new().num_threads(workers).build()?;
        let run = |cadence: &[f32], fail: bool| -> Result<_> {
            let fail_once = AtomicBool::new(fail);
            let mut base = World::default();
            let id = base.spawn(Default::default());
            let mut world = Arc::new(base);
            let mut sched = Schedule::default();
            sched.set_profiling(true);
            sched.add_fixed_system(
                clock,
                task(
                    "feedback",
                    &["body"],
                    &[Component("path")],
                    &[Component("path")],
                    move |cx, _| {
                        let n = cx.component::<u64>(id, "path")?.unwrap();
                        if fail_once.swap(false, Ordering::Relaxed) {
                            anyhow::bail!("fault after producer commit")
                        }
                        cx.set_component(id, "path", (*n * 10 + 2).into())
                    },
                ),
            )?;
            sched.add_fixed_system(trailing, task("wind", &[], &[], &[], |_, _| Ok(())))?;
            sched.add_fixed_system(
                clock,
                task(
                    "body",
                    &[],
                    &[Component("path")],
                    &[Component("path")],
                    move |cx, _| {
                        let n = cx
                            .component::<u64>(id, "path")?
                            .map(|x| *x)
                            .unwrap_or_default();
                        cx.set_component(id, "path", (n * 10 + 1).into())
                    },
                ),
            )?;
            assert!(sched.describe().contains("after body"));
            assert!(
                sched
                    .add_fixed_system(
                        FixedDomain {
                            max_steps: 1,
                            ..clock
                        },
                        Arc::new(Nudge { id, delta: 0. })
                    )
                    .is_err()
            );
            for &dt in cadence {
                if sched.tick(&mut world, dt, &pool).is_err() {
                    let measured = sched.tick_profile().unwrap();
                    assert!(measured.counts.undo_records > 0 && measured.counts.components > 0);
                    assert!(
                        measured.evaluate > Duration::ZERO
                            && measured.capture_undo > Duration::ZERO
                            && measured.rollback > Duration::ZERO,
                        "failed step profile {measured:?}"
                    );
                    assert!(fail && !world.entities[&id].components.contains_key("path"));
                    sched.tick(&mut world, 0., &pool)?;
                }
            }
            assert_eq!(
                sched.stages().map(|(_, n)| n).collect::<Vec<_>>(),
                [2, 2, 2]
            );
            Ok(world.entities[&id].components["path"].as_u64().unwrap())
        };
        for fail in [false, true] {
            assert_eq!(run(&[1. / 30.], fail)?, 1212);
            assert_eq!(run(&[1. / 60., 1. / 60.], fail)?, 1212);
        }
    }
    Ok(())
}

#[test]
fn independent_branches_and_disjoint_pose_writers_execute_concurrently() -> Result<()> {
    let both = Arc::new((Mutex::new(0), Condvar::new()));
    let rendezvous = || {
        let both = both.clone();
        move |cx: &mut SystemContext<'_>, _: f32| {
            assert!(cx.resource::<u32>("weather")?.is_none());
            let mut count = both.0.lock().unwrap();
            *count += 1;
            both.1.notify_all();
            let (count, _) = both
                .1
                .wait_timeout_while(count, Duration::from_secs(3), |v| *v < 2)
                .unwrap();
            anyhow::ensure!(*count == 2, "independent systems did not run concurrently");
            Ok(())
        }
    };
    let mut s = Schedule::default();
    s.add_system(task(
        "first",
        &[],
        &[SimulationData::Resource("weather")],
        &[Component("a")],
        rendezvous(),
    ));
    s.add_system(task("dependent", &["first"], &[], &[], |_, _| Ok(())));
    s.add_system(task(
        "last",
        &[],
        &[SimulationData::Resource("weather")],
        &[Component("b")],
        rendezvous(),
    ));
    let groups = s
        .stages()
        .map(|(g, _)| g.iter().map(|s| s.name).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    assert_eq!(groups, [vec!["first", "last"], vec!["dependent"]]);
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    s.tick(&mut Arc::new(World::default()), 0., &pool)?;

    let mut world = World::default();
    let a = world.spawn(Default::default());
    let b = world.spawn(Default::default());
    let pose_gate = Arc::new((Mutex::new(0), Condvar::new()));
    let mut pose_sched = Schedule::default();
    for (key, id) in [("bones", a), ("shards", b)] {
        let gate = pose_gate.clone();
        pose_sched.add_system(scoped_task(
            key,
            &[],
            &[],
            &[LocalTransformsById],
            move |_| {
                Ok(TransformTargets {
                    reads: vec![],
                    writes: vec![id, id],
                })
            },
            move |cx, _| {
                let mut count = gate.0.lock().unwrap();
                *count += 1;
                gate.1.notify_all();
                let (count, _) = gate
                    .1
                    .wait_timeout_while(count, Duration::from_secs(3), |v| *v < 2)
                    .unwrap();
                anyhow::ensure!(*count == 2, "second pose writer never started");
                cx.set_pose([(id, Mat4::from_translation(Vec3::X))])
            },
        ));
    }
    let mut world = Arc::new(world);
    pose_sched.tick(&mut world, 0., &pool)?;
    assert_eq!(pose_sched.stages().count(), 1);
    for id in [a, b] {
        assert_eq!(world.entities[&id].local.w_axis.x, 1.);
    }
    Ok(())
}

#[test]
fn dependency_and_access_violations_are_rejected_and_rolled_back() -> Result<()> {
    use SimulationData::Resource;
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut w = Arc::new(World::default());
    let mut s = Schedule::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    s.stage(vec![task("start", &[], &[], &[], move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    })]);
    s.add_system(task("consumer", &["producer"], &[], &[], |_, _| Ok(())));
    assert!(
        s.tick(&mut w, 0., &pool)
            .unwrap_err()
            .to_string()
            .contains("unknown")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    s.add_system(task("producer", &[], &[], &[], |_, _| Ok(())));
    s.validate()?;
    s.add_system(task("producer", &[], &[], &[], |_, _| Ok(())));
    assert!(s.validate().unwrap_err().to_string().contains("duplicate"));

    let mut cyclic = Schedule::default();
    cyclic.add_system(task("a", &["b"], &[], &[], |_, _| Ok(())));
    cyclic.add_system(task("b", &["a"], &[], &[], |_, _| Ok(())));
    assert!(cyclic.validate().unwrap_err().to_string().contains("cycle"));

    // Conflicting resource type rolls back prior writes in the same tick.
    let mut typed = Schedule::default();
    typed.add_system(task("seed", &[], &[], &[Resource("dt")], |cx, _| {
        cx.set_resource("dt", 1u32)
    }));
    typed.add_system(task("bad", &[], &[], &[Resource("dt")], |cx, _| {
        cx.set_resource("dt", "incorrect")
    }));
    assert!(
        typed
            .tick(&mut w, 0., &pool)
            .unwrap_err()
            .to_string()
            .contains("type mismatch")
    );

    // Undeclared world/resource/pose access discards staged edits and rolls back prior batches.
    for read_violation in [false, true] {
        let mut w = World::default();
        let id = w.spawn(Default::default());
        let mut w = Arc::new(w);
        let mut seed = Schedule::default();
        seed.stage(vec![task(
            "seed",
            &[],
            &[],
            &[Component("state"), Resource("clock")],
            move |cx, _| {
                cx.set_typed_component(id, "state", 17u32)?;
                cx.set_resource("clock", 12u32)
            },
        )]);
        seed.tick(&mut w, 0., &pool)?;

        let mut s = Schedule::default();
        s.add_system(task(
            "modify",
            &[],
            &[],
            &[
                LocalTransform,
                Component("state"),
                Component("new"),
                Resource("clock"),
            ],
            move |cx, _| {
                cx.set_pose([(id, Mat4::from_translation(Vec3::Z))])?;
                cx.set_component(id, "state", serde_json::json!(99))?;
                cx.set_component(id, "new", serde_json::Value::Null)?;
                cx.set_resource("clock", 99u32)
            },
        ));
        s.add_system(task(
            "invalid",
            &["modify"],
            &[],
            &[Component("new")],
            move |cx, _| {
                cx.set_component(id, "new", serde_json::json!(123))?;
                if read_violation {
                    cx.world()?;
                } else {
                    cx.set_resource("clock", 0u32)?;
                }
                Ok(())
            },
        ));
        let err = s.tick(&mut w, 0., &pool).unwrap_err().to_string();
        assert!(
            err.contains(if read_violation {
                "undeclared read"
            } else {
                "undeclared write"
            }),
            "{err}"
        );
        assert_eq!(w.entities[&id].local, Mat4::IDENTITY);
        assert!(w.entities.component_owners("new").is_empty());
        let mut verify = Schedule::default();
        verify.add_system(task(
            "check",
            &[],
            &[Component("state"), Resource("clock")],
            &[],
            move |cx, _| {
                assert_eq!(*cx.component::<u32>(id, "state")?.unwrap(), 17);
                assert_eq!(cx.resource::<u32>("clock")?, Some(&12));
                Ok(())
            },
        ));
        verify.tick(&mut w, 0., &pool)?;
    }

    for violation in ["read", "write", "selector"] {
        let mut world = World::default();
        let a = world.spawn(Default::default());
        let b = world.spawn(Default::default());
        let mut schedule = Schedule::default();
        let seed = task("seed", &[], &[], &[Component("binding")], move |cx, _| {
            cx.set_component(a, "binding", b.into())
        });
        let invalid = scoped_task(
            "invalid",
            &[],
            &[Component("binding"), LocalTransformsById],
            &[LocalTransformsById],
            move |bindings| {
                if violation == "selector" {
                    bindings.component_owners("undeclared selector input")?;
                }
                Ok(TransformTargets {
                    reads: vec![a],
                    writes: vec![a],
                })
            },
            move |cx, _| {
                if violation == "read" {
                    cx.local(b)?;
                }
                cx.set_pose([
                    (a, Mat4::from_translation(Vec3::X)),
                    (b, Mat4::from_translation(Vec3::Y)),
                ])
            },
        );
        schedule.fixed_stage(Duration::from_millis(125), 1, vec![seed, invalid])?;
        let mut world = Arc::new(world);
        let err = schedule
            .tick(&mut world, 0.125, &pool)
            .unwrap_err()
            .to_string();
        assert!(err.contains("undeclared"), "{err}");
        assert!(world.first_raw_component("binding").is_none());
        assert_eq!(world.entities[&a].local, Mat4::IDENTITY);
        assert_eq!(world.entities[&b].local, Mat4::IDENTITY);
    }
    Ok(())
}

#[test]
fn scoped_transform_sets_rebind_dynamically_and_cache_immutable_bindings() -> Result<()> {
    let world = World::default();
    for (read_a, write_a, read_b, write_b, expected) in [
        (vec![4], vec![9], vec![4], vec![7], None),
        (
            vec![],
            vec![9, 4, 9],
            vec![7, 4],
            vec![],
            Some("write/read"),
        ),
        (vec![4], vec![9], vec![], vec![4], Some("read/write")),
        (vec![], vec![4], vec![], vec![4], Some("write/write")),
    ] {
        let mut schedule = Schedule::default();
        for (name, reads, writes) in [("a", read_a, write_a), ("b", read_b, write_b)] {
            schedule.add_system(scoped_task(
                name,
                &[],
                &[LocalTransformsById],
                &[LocalTransformsById],
                move |_| {
                    Ok(TransformTargets {
                        reads: reads.clone(),
                        writes: writes.clone(),
                    })
                },
                |_, _| Ok(()),
            ));
        }
        schedule.bind_transforms(&world)?;
        assert_eq!(
            schedule.stages().count(),
            1 + usize::from(expected.is_some())
        );
        if let Some(hazard) = expected {
            assert!(
                schedule
                    .describe()
                    .contains(&format!("{hazard} LocalTransform entity 4"))
            );
        }
    }

    // Dynamic substep rebinding resolves inside each fixed substep.
    const KEY: &str = "active joint";
    let mut world = World::default();
    let a = world.spawn(Default::default());
    let b = world.spawn(Default::default());
    let mut world = Arc::new(world);
    let mut schedule = Schedule::default();
    let choose = task(
        "switch",
        &[],
        &[Component(KEY)],
        &[Component(KEY)],
        move |cx, _| {
            let next = if cx.component::<Id>(a, KEY)?.is_some_and(|id| *id == b) {
                a
            } else {
                b
            };
            cx.set_typed_component(a, KEY, next)
        },
    );
    let actor = scoped_task(
        "actor",
        &[],
        &[Component(KEY), LocalTransformsById],
        &[LocalTransformsById],
        move |cx| {
            let id = *cx.component::<Id>(a, KEY)?.unwrap();
            Ok(TransformTargets {
                reads: vec![id],
                writes: vec![id],
            })
        },
        move |cx, _| {
            let id = *cx.component::<Id>(a, KEY)?.unwrap();
            cx.set_pose([(id, cx.local(id)?.unwrap() * Mat4::from_translation(Vec3::X))])
        },
    );
    let shard = scoped_task(
        "shard",
        &[],
        &[LocalTransformsById],
        &[LocalTransformsById],
        move |_| {
            Ok(TransformTargets {
                reads: vec![b],
                writes: vec![b],
            })
        },
        move |cx, _| {
            let x = cx.local(b)?.unwrap().w_axis.x;
            cx.set_pose([(b, Mat4::from_translation(Vec3::X * (10. * x)))])
        },
    );
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    schedule.fixed_stage(Duration::from_millis(125), 2, vec![choose, actor, shard])?;
    schedule.bind_transforms(&world)?;
    assert!(schedule.describe().contains("pending binding"));
    schedule.tick(&mut world, 0.25, &pool)?;
    assert_eq!(world.entities[&a].local.w_axis.x, 1.);
    assert_eq!(world.entities[&b].local.w_axis.x, 100.);

    // Immutable BoundSystems compute bound_transforms once per membership epoch.
    struct BoundWrite {
        id: Id,
        evaluations: Arc<AtomicUsize>,
    }
    impl SimulationSystem for BoundWrite {
        fn access(&self) -> SystemAccess<'_> {
            SystemAccess {
                name: "bound writer",
                reads: &[],
                writes: &[LocalTransformsById],
            }
        }
        fn bound_transforms(&self) -> Option<TransformTargets> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            Some(TransformTargets {
                reads: vec![],
                writes: vec![self.id, self.id],
            })
        }
        fn run(&self, cx: &mut SystemContext, _: f32) -> Result<()> {
            cx.set_pose([(self.id, Mat4::from_translation(Vec3::Y))])
        }
    }
    let evaluated = Arc::new(AtomicUsize::new(0));
    let mut systems = BoundSystems::default();
    let counts = evaluated.clone();
    systems.register(move |&id| BoundWrite {
        id,
        evaluations: counts.clone(),
    });
    let mut w = World::default();
    let first = w.spawn(Default::default());
    let next = w.spawn(Default::default());
    w.entities
        .get_mut(&first)
        .unwrap()
        .components
        .insert("bound".into(), true.into());
    let mut bound_sched = Schedule::default();
    systems.install(
        &mut bound_sched,
        FixedDomain {
            name: "test-rig",
            step: Duration::from_millis(125),
            max_steps: 4,
        },
        &w,
        "bound",
        |w| {
            Ok((
                w.entities.component_owners("bound")[0],
                Box::new(|_| Ok(true)),
            ))
        },
    )?;
    let mut w = Arc::new(w);
    bound_sched.bind_transforms(&w)?;
    bound_sched.tick(&mut w, 0.5, &pool)?;
    assert_eq!(evaluated.load(Ordering::Relaxed), 1);
    assert_eq!(w.entities[&first].local.w_axis.y, 1.);
    let rows = &mut Arc::make_mut(&mut w).entities;
    rows.get_mut(&first).unwrap().components.remove("bound");
    rows.get_mut(&next)
        .unwrap()
        .components
        .insert("bound".into(), true.into());
    bound_sched.tick(&mut w, 0.5, &pool)?;
    assert_eq!(evaluated.load(Ordering::Relaxed), 2);
    assert_eq!(w.entities[&next].local.w_axis.y, 1.);
    Ok(())
}

#[test]
fn multi_rate_clocks_overlap_frame_systems_and_interleave_world_time() -> Result<()> {
    let gate = Arc::new((Mutex::new(0), Condvar::new()));
    let mut schedule = Schedule::default();
    for (name, component) in [("wind", "wind phase"), ("effects", "effect phase")] {
        let gate = gate.clone();
        schedule.add_frame_system(
            name,
            task(name, &[], &[], &[], move |_, dt| {
                if dt == 0.0 {
                    let (lock, ready) = &*gate;
                    let mut reached = lock.lock().unwrap();
                    *reached += 1;
                    ready.notify_all();
                    let (reached, _) = ready
                        .wait_timeout_while(reached, Duration::from_secs(2), |n| *n < 2)
                        .unwrap();
                    anyhow::ensure!(*reached == 2, "{component} did not overlap");
                }
                Ok(())
            }),
        )?;
    }
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut world = Arc::new(World::default());
    schedule.tick(&mut world, 0., &pool)?;
    schedule.set_tick_rate("wind", TickRate::Hertz(15))?;
    schedule.set_tick_rate("effects", TickRate::Hertz(30))?;
    for _ in 0..60 {
        schedule.tick(&mut world, 1. / 60., &pool)?;
    }
    assert_eq!(
        schedule.stages().map(|(_, n)| n).collect::<Vec<_>>(),
        [16, 31]
    );
    assert!(
        schedule
            .set_tick_rate("missing", TickRate::Default)
            .is_err()
    );
    assert!(schedule.set_tick_rate("wind", TickRate::Hertz(0)).is_err());
    schedule.set_tick_rate("wind", TickRate::Default)?;
    assert_eq!(schedule.fixed_seconds("wind"), None);
    assert!(schedule.describe_clocks().contains("effects · 30.00 Hz"));

    for cadence in [vec![0.125], vec![0.0625, 0.0625]] {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut interleaved = Schedule::default();
        for (name, hz, after) in [("fast", 64., &[][..]), ("slow", 32., &["fast"][..])] {
            let log = log.clone();
            interleaved.add_fixed_system(
                FixedDomain {
                    name,
                    step: Duration::from_secs_f64(1. / hz),
                    max_steps: 8,
                },
                task(name, after, &[], &[], move |cx, dt| {
                    assert_eq!(f64::from(dt), 1. / hz);
                    log.lock()
                        .unwrap()
                        .push(((cx.time_seconds() * 64.).round() as u32, name));
                    Ok(())
                }),
            )?;
        }
        let mut world = Arc::new(World::default());
        for dt in cadence {
            interleaved.tick(&mut world, dt, &pool)?;
        }
        assert_eq!(world.time_seconds(), 0.125);
        assert_eq!(
            *log.lock().unwrap(),
            [
                (1, "fast"),
                (2, "fast"),
                (2, "slow"),
                (3, "fast"),
                (4, "fast"),
                (4, "slow"),
                (5, "fast"),
                (6, "fast"),
                (6, "slow"),
                (7, "fast"),
                (8, "fast"),
                (8, "slow")
            ]
        );
    }
    Ok(())
}

#[test]
fn failed_substep_restores_the_original_mesh_allocation() -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut world = Arc::new(World::demo());
    let (&id, original) = world
        .entities
        .iter()
        .find_map(|(id, e)| e.mesh.as_ref().map(|mesh| (id, mesh.clone())))
        .unwrap();
    let deform = task(
        "deform",
        &[],
        &[SimulationData::Mesh],
        &[SimulationData::Mesh],
        move |cx, _| {
            let mut mesh = cx.mesh(id)?.unwrap().clone();
            mesh.positions[0][0] += 1.;
            cx.set_mesh(id, Arc::new(mesh))
        },
    );
    let fail = task(
        "after deformation",
        &["deform"],
        &[SimulationData::Mesh],
        &[],
        move |cx, _| {
            anyhow::ensure!(cx.mesh(id)?.is_some(), "missing deformed mesh");
            anyhow::bail!("test rollback")
        },
    );
    let mut schedule = Schedule::default();
    schedule.fixed_stage(Duration::from_millis(100), 1, vec![deform, fail])?;
    assert!(
        schedule
            .tick(&mut world, 0.1, &pool)
            .unwrap_err()
            .to_string()
            .contains("test rollback")
    );
    assert!(Arc::ptr_eq(
        world.entities[&id].mesh.as_ref().unwrap(),
        &original
    ));
    Ok(())
}

#[test]
fn chunk_dirty_bits_and_substep_failure_rollback_preserve_snapshots() -> Result<()> {
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut world = World::default();
    let root = world.spawn(Entity {
        local: Mat4::from_translation(Vec3::X),
        ..Default::default()
    });
    let child = world.spawn(Entity {
        parent: Some(root),
        local: Mat4::from_translation(Vec3::Y),
        ..Default::default()
    });
    let untouched = world.spawn(Entity::default());
    world.entities.clear_dirty();
    assert_eq!(world.entities.dirty_chunk_count(), 0);
    assert!(world.entities.dirty_ids().is_empty());

    let mut world = Arc::new(world);
    let snapshot_before = world.clone();
    let original_group = world.entities.slot_meta(root).unwrap().group_id;
    let move_and_tag = task(
        "move_and_tag",
        &[],
        &[SimulationData::LocalTransform],
        &[
            SimulationData::LocalTransform,
            SimulationData::Component("step4.tag"),
        ],
        move |cx, _| {
            cx.set_pose([
                (root, Mat4::from_translation(Vec3::new(5., 0., 0.))),
                (child, Mat4::from_translation(Vec3::new(0., 3., 0.))),
            ])?;
            cx.set_component(root, "step4.tag", serde_json::json!(42u32))
        },
    );
    let fail = task(
        "fail_mid_substep",
        &["move_and_tag"],
        &[SimulationData::LocalTransform],
        &[],
        move |cx, _| {
            assert_eq!(
                cx.local(root)?.unwrap(),
                Mat4::from_translation(Vec3::new(5., 0., 0.))
            );
            anyhow::bail!("simulated mid-substep failure")
        },
    );
    let mut schedule = Schedule::default();
    schedule.fixed_stage(Duration::from_millis(100), 1, vec![move_and_tag, fail])?;
    assert!(
        schedule
            .tick(&mut world, 0.1, &pool)
            .unwrap_err()
            .to_string()
            .contains("simulated mid-substep failure")
    );
    // Transforms, component membership, chunk signature, and in-flight snapshot are all intact.
    assert_eq!(world.entities[&root].local, Mat4::from_translation(Vec3::X));
    assert_eq!(
        world.entities[&child].local,
        Mat4::from_translation(Vec3::Y)
    );
    assert!(world.entities.component_owners("step4.tag").is_empty());
    assert_eq!(
        world.entities.slot_meta(root).unwrap().group_id,
        original_group
    );
    assert_eq!(
        snapshot_before.entities[&root].local,
        Mat4::from_translation(Vec3::X)
    );
    // Clean commit marks only the mutated chunk rows dirty.
    Arc::make_mut(&mut world).entities.clear_dirty();
    let mut ok_schedule = Schedule::default();
    ok_schedule.fixed_stage(
        Duration::from_millis(100),
        1,
        vec![task(
            "move_root_only",
            &[],
            &[],
            &[SimulationData::LocalTransform],
            move |cx, _| cx.set_pose([(root, Mat4::from_translation(Vec3::new(2., 0., 0.)))]),
        )],
    )?;
    ok_schedule.tick(&mut world, 0.1, &pool)?;
    let dirty = world.entities.dirty_ids();
    assert!(dirty.contains(&root));
    assert!(!dirty.contains(&untouched));
    Ok(())
}

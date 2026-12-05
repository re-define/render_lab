//! Drive the same region interest collection and fixed simulation as Engine, without GPU submission.
use super::{assembly::SceneConfiguration, windward};
use crate::scene::{Id, regions::Residency};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
};

#[derive(Default, Serialize)]
struct Totals {
    frames: u32,
    dispatched: usize,
    published: usize,
    bytes: usize,
    max_pending: usize,
    max_failed: usize,
    max_uncovered: usize,
    max_partial: usize,
    max_coarse: usize,
    max_terrain_holes: usize,
    max_unbound_proxies: usize,
    max_detail: usize,
    coldest_frame_missing_pages: usize,
    actor_migrations: usize,
    peak_actors: usize,
    peak_pedestrians: usize,
    peak_pedestrians_in_frustum: usize,
    pedestrian_cell_crossings: usize,
    pedestrian_sector_crossings: usize,
}
#[derive(Default, Serialize)]
struct ActorTotals {
    crossings: usize,
    sector_crossings: usize,
    sleeps: usize,
    wakes: usize,
    max_restore_shift_m: f32,
    max_restore_phase_change: f64,
    max_restore_progress_change_m: f64,
}
#[derive(Clone, Serialize)]
struct Actor {
    id: Id,
    name: String,
    cell: Option<[i64; 2]>,
    position: Option<[f32; 3]>,
    resident: bool,
    contact_ready: bool,
    patrol_phase: Option<f64>,
    patrol_distance_m: Option<f64>,
    velocity: Option<[f32; 3]>,
    support: Option<Id>,
}
#[test]
#[ignore = "writes the complete Windward residency and actor identity trace during two authored tours"]
fn windward_streaming_acceptance() -> Result<()> {
    let dir = std::env::var_os("WINDWARD_REGION_TRACE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/windward-region-trace"));
    fs::create_dir_all(&dir)?;
    let mut output = BufWriter::new(fs::File::create(dir.join("frames.jsonl"))?);
    let hz = 30u32;
    let mut w = windward::scene()?;
    SceneConfiguration::restore(&mut w)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut systems = SceneConfiguration::prepare(&w, &pool, Default::default())?;
    let tour = systems
        .camera_route
        .context("Windward needs an authored tour")?;
    let mut rt = Residency::open(&w)?.context("missing world directory")?;
    let bindings: Vec<crate::render::clusters::RegionClusterBinding> = serde_json::from_value(
        w.first_raw_component(crate::render::clusters::REGION_BINDINGS_SETTING)
            .context("missing regional mesh bindings")?
            .1
            .clone(),
    )?;
    let valid_tags: BTreeSet<_> = bindings
        .iter()
        .filter(|b| {
            w.entities.get(&b.mesh).is_some_and(|e| {
                e.mesh.as_ref().is_some_and(|m| !m.indices.is_empty()) && e.hierarchy.is_some()
            }) && w
                .entities
                .get(&b.material)
                .is_some_and(|e| e.material.is_some())
        })
        .map(|b| b.tag)
        .collect();
    let radius = w.regions.as_ref().unwrap().visual_radius;
    let layout = w.regions.as_ref().unwrap().clone();
    let mut w = Arc::new(w);
    let count = (tour.seconds * hz as f32).round() as u32;
    let mut totals = Vec::new();
    let mut known = BTreeMap::new();
    let mut returned = BTreeSet::new();
    let mut last_live = BTreeSet::new();
    let mut ever_dormant = BTreeSet::new();
    let mut written_actors = BTreeSet::new();
    let mut actor_totals = BTreeMap::<Id, ActorTotals>::new();
    let mut previous = BTreeMap::<Id, Actor>::new();
    let mut pedestrian_cells = BTreeMap::<Id, [i64; 2]>::new();
    let mut across_cells = BTreeSet::new();
    let mut across_sectors = BTreeSet::new();
    for round in 0..2 {
        let mut stats = Totals::default();
        for frame in 0..=count {
            let camera = (tour.sample)(frame as f32 / count as f32);
            let mut views = Vec::new();
            systems.technique.residency_views(camera, &mut views);
            let dt = 1. / hz as f32;
            rt.advance_drivers(Arc::make_mut(&mut w), &views, &systems.movement, dt)?;
            let c = rt.counts();
            let mut terrain = BTreeSet::new();
            let mut unbound = 0;
            for block in rt.proxies().iter() {
                for p in block.in_frame(w.region_origin) {
                    if !views.iter().any(|&eye| p.visible_from(eye, radius)) {
                        continue;
                    }
                    if !valid_tags.contains(&p.mesh) {
                        unbound += 1;
                    } else if windward::terrain_tag(p.mesh) {
                        let pos = p.interest_cell.map_or(p.model.w_axis.truncate(), |[x, z]| {
                            glam::Vec3::new(x, 0., z)
                        });
                        terrain.insert(w.region_cell_at(pos));
                    }
                }
            }
            let holes: Vec<_> = rt.visible_cells().difference(&terrain).copied().collect();
            stats.max_terrain_holes = stats.max_terrain_holes.max(holes.len());
            stats.max_unbound_proxies = stats.max_unbound_proxies.max(unbound);
            let live: BTreeSet<_> = w.active_region_actors().collect();
            for id in last_live.difference(&live) {
                ever_dormant.insert(*id);
            }
            for id in live.difference(&last_live) {
                if ever_dormant.contains(id) {
                    returned.insert(*id);
                }
            }
            last_live = live.clone();
            for &id in &live {
                if w.entities.has_component(id, windward::residents::CROWD) {
                    let at = w
                        .region_actor_cell(id)
                        .context("active pedestrian without owner")?;
                    if let Some(prev) = pedestrian_cells.insert(id, at)
                        && prev != at
                    {
                        stats.pedestrian_cell_crossings += 1;
                        across_cells.insert(id);
                        if layout.sector_of(prev) != layout.sector_of(at) {
                            stats.pedestrian_sector_crossings += 1;
                            across_sectors.insert(id);
                        }
                    }
                    continue;
                }
                known
                    .entry(id)
                    .or_insert_with(|| w.entities[&id].name.clone());
            }
            let mut actors = Vec::new();
            for (&id, name) in &known {
                let sampled = w.inspect_region_actor(id)?;
                let p = sampled.as_ref().map(|(origin, e)| {
                    e.local.w_axis.truncate()
                        + crate::scene::regions::cell_offset(*origin, w.region_origin)
                });
                let state = sampled.as_ref().map(|(_, e)| &e.components);
                let patrol = state.and_then(|c| c.get(windward::residents::PATROL));
                let body = state
                    .and_then(|s| s.get(crate::movement::linear::LINEAR_BODY))
                    .map(|v| {
                        serde_json::from_value::<crate::movement::linear::LinearBody>(v.clone())
                    })
                    .transpose()?;
                let character = state
                    .and_then(|s| s.get(crate::movement::character::CHARACTER_BODY))
                    .map(|v| {
                        serde_json::from_value::<crate::movement::character::CharacterBody>(
                            v.clone(),
                        )
                    })
                    .transpose()?;
                let current = Actor {
                    id,
                    name: name.clone(),
                    cell: w.region_actor_cell(id),
                    position: p.map(|p| p.to_array()),
                    resident: live.contains(&id),
                    contact_ready: live.contains(&id) && w.region_contact_ready(id),
                    patrol_phase: patrol.and_then(|v| v["phase"].as_f64()),
                    patrol_distance_m: patrol.and_then(|v| v["travelled"].as_f64()),
                    velocity: body
                        .as_ref()
                        .map(|b| b.momentum / b.mass)
                        .or_else(|| character.as_ref().map(|c| c.particle.velocity()))
                        .map(|v| v.to_array()),
                    support: body
                        .as_ref()
                        .and_then(|b| b.support)
                        .or_else(|| character.as_ref().and_then(|b| b.support)),
                };
                let stats = actor_totals.entry(id).or_default();
                if let Some(prev) = previous.insert(id, current.clone()) {
                    if let (Some(a), Some(b)) = (prev.cell, current.cell)
                        && a != b
                    {
                        stats.crossings += 1;
                        stats.sector_crossings +=
                            usize::from(layout.sector_of(a) != layout.sector_of(b));
                    }
                    if prev.resident && !current.resident {
                        stats.sleeps += 1;
                    }
                    if !prev.resident && current.resident {
                        stats.wakes += 1;
                        if let (Some(a), Some(b)) = (prev.position, current.position) {
                            stats.max_restore_shift_m = stats
                                .max_restore_shift_m
                                .max(glam::Vec3::from(a).distance(glam::Vec3::from(b)));
                        }
                        if let (Some(a), Some(b)) = (prev.patrol_phase, current.patrol_phase) {
                            stats.max_restore_phase_change =
                                stats.max_restore_phase_change.max((a - b).abs());
                        }
                        if let (Some(a), Some(b)) =
                            (prev.patrol_distance_m, current.patrol_distance_m)
                        {
                            stats.max_restore_progress_change_m =
                                stats.max_restore_progress_change_m.max((a - b).abs());
                        }
                    }
                }
                actors.push(current);
            }
            // Observe activation before the newly awake actor gets its first fixed step.
            // Sleeping rows and restored rows must agree at this lifecycle boundary.
            systems.schedule.tick(&mut w, dt, &pool)?;
            rt.complete_actor_step(Arc::make_mut(&mut w));
            written_actors.extend(live);
            let population = windward::residents::census(&w, &rt, camera, [1920, 1080]);
            stats.peak_pedestrians = stats.peak_pedestrians.max(population.active);
            stats.peak_pedestrians_in_frustum =
                stats.peak_pedestrians_in_frustum.max(population.in_frustum);
            ensure!(
                c.visual_cells
                    == c.coarse_cells + c.detailed_cells + c.partial_cells + c.uncovered_cells,
                "inconsistent representation census"
            );
            serde_json::to_writer(
                &mut output,
                &serde_json::json!({
                    "round":round,"frame":frame,"seconds":frame as f64/f64::from(hz),"camera":camera.eye().to_array(),
                    "origin":w.region_origin,"residency":c,"regional_actors":actors,"crowd":population,
                    "unbound_proxy_draws":unbound,"uncovered_terrain_cells":holes
                }),
            )?;
            writeln!(&mut output)?;
            stats.frames += 1;
            stats.dispatched += c.pages_dispatched;
            stats.published += c.pages_published;
            stats.bytes += c.published_bytes;
            stats.max_pending = stats.max_pending.max(c.pending);
            stats.max_failed = stats.max_failed.max(c.failed_pages);
            stats.max_uncovered = stats.max_uncovered.max(c.uncovered_cells);
            stats.max_partial = stats.max_partial.max(c.partial_cells);
            stats.max_coarse = stats.max_coarse.max(c.coarse_cells);
            stats.max_detail = stats.max_detail.max(c.detailed_cells);
            stats.coldest_frame_missing_pages =
                stats.coldest_frame_missing_pages.max(c.missing_visual);
            stats.actor_migrations += rt.counts().actor_migrations;
            stats.peak_actors = stats.peak_actors.max(w.active_region_actors().count());
            std::thread::yield_now();
        }
        totals.push(stats);
    }
    output.flush()?;
    let summary = serde_json::json!({"simulation_hz":hz,"route_seconds":tour.seconds,"origin":w.region_origin,
        "rounds":totals,"actors":actor_totals,"observed_actor_ids":written_actors,"restored_actor_ids":returned,
        "simulated_pedestrians":pedestrian_cells.len(),"pedestrians_crossing_cells":across_cells.len(),
        "pedestrians_crossing_sectors":across_sectors.len()});
    fs::write(
        dir.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    eprintln!("{summary}");
    ensure!(
        totals.iter().all(|s| s.max_failed == 0
            && s.max_uncovered == 0
            && s.max_partial == 0
            && s.max_terrain_holes == 0
            && s.max_unbound_proxies == 0),
        "logical coverage or file read failure; inspect frames.jsonl"
    );
    ensure!(
        totals
            .iter()
            .all(|s| s.max_detail > 0 && s.max_coarse > 0 && s.dispatched > 0 && s.published > 0),
        "tour did not exercise streaming"
    );
    ensure!(
        actor_totals
            .values()
            .any(|stats| stats.sector_crossings > 0),
        "no actor crossed absolute sector ownership"
    );
    ensure!(
        totals
            .iter()
            .all(|s| s.peak_pedestrians > 1 && s.peak_pedestrians_in_frustum > 1)
            && across_cells.len() > 1
            && !across_sectors.is_empty(),
        "tour did not observe walking crowds crossing cell and sector boundaries"
    );
    ensure!(
        actor_totals.values().all(|s| s.max_restore_shift_m < 0.001
            && s.max_restore_phase_change < 1e-5
            && s.max_restore_progress_change_m < 1e-5),
        "reactivation changed persisted motion or animation"
    );
    ensure!(
        !returned.is_empty() && totals.iter().map(|s| s.actor_migrations).sum::<usize>() > 0,
        "tour did not restore or migrate an actor"
    );
    Ok(())
}

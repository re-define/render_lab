//! Shared debug commands for the GPUI console and integration tests.
use crate::{
    engine::{Engine, TransitionOutcome},
    experiments::{self, cartoon, gaussian, motion, restir, texture, vegetation},
    import,
    render::{
        Camera, clusters, ibl,
        post::{DebugView, Mode},
    },
    rhi::PassReport,
    scene::World,
};
use anyhow::{Context, Result, bail, ensure};
use std::{path::Path, sync::Arc};
mod audio;
mod camera;
mod lights;
mod memory;
mod object;

const HELP: &str = concat!(
    "open/map [NAME|PATH|list|status|preload|cancel] · regions [status] · rebase [here|X Z|auto [CELLS|off]] · ",
    "clip list/pause/resume/switch/rate/signal · ",
    "fit · camera [orbit/fly/toggle/speed/pos/target/angles/distance/near] · pause · rdg · timeline FILE.json · hud on/off · post off/taa/dlss/dlaa/reset/status",
    " · post view motion/reprojection/off · stats · schedule [profile on/off] · tick [MODULE HZ/frame/default] · interp [on/off/status] · simlod [status/off/on [FULL_M MEDIUM_M]]",
    " · memory idle/alloc/driver [NAME or #OWNER] · light list/point/sun/move/aim/power/color/sky/enable/angular-radius · import/save/load PATH · lod PIXELS",
    " · lodview on/off · vegetation auto/triangles/voxels/raster/pixels/cache/shadows/wind/time/view/camera",
    " · audio status/play/stop/volume/cues · hair status/wind/stiffness/head/view/reset",
    " · control [ENTITY] · drive SIDE FORWARD [camera] [orient|strafe] · motion SPEED TURN [STRAFE] · motionroot controller/clip · motionsearch kd/scan · motionbudget N/off · record PATH · stoprecord",
    " · contact status/physics/auto/manual/target/hand/grip/limbs/feet/view/action/graph/param/inject · contact mode free/contact · contact gravity G · contact impulse J · contact spin DEG/S",
    " · toon outline/width/light/threshold/sdf/view · texture neural/original/stats",
    " · gaussian load/tile/bvh/compact-tile/compact-bvh/scan/original/stats",
    " · object [ID [static|movable off|query|simulated] | velocity X Y Z | drive SPEED/off | impulse JX JY JZ [at PX PY PZ]]",
    " · restir gi/uniform/ris/reuse/reference/rays/denoise/source/lights/candidates/samples/ev/camera/history-stats",
    " · ibl ev/yaw/view/sky · effect restart/time SECONDS · rays hardware/software/normals/distance/off · feature forest/water/actor/ibl/restir on/off",
);

pub struct Console {
    pub recording: Option<crate::recording::LiveRecording>,
    pub paused: bool,
    pub show_graph: bool,
    pub show_hud: bool,
}
impl Default for Console {
    fn default() -> Self {
        Self {
            recording: None,
            paused: false,
            show_graph: true,
            show_hud: true,
        }
    }
}
impl Console {
    pub fn toggle_pause(&mut self, engine: &mut Engine) {
        self.paused = !self.paused;
        engine.audio.set_paused(self.paused);
    }

    pub fn execute(
        &mut self,
        engine: &mut Engine,
        passes: &[PassReport],
        line: &str,
    ) -> Result<String> {
        let line = line.trim();
        let (verb, arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let arg = arg.trim();
        let arg = arg
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(arg);
        match verb {
            "help" => return Ok(HELP.into()),
            "clip" => {
                return crate::animation::playback::command(Arc::make_mut(&mut engine.world), arg);
            }
            "timeline" => {
                ensure!(!arg.is_empty(), "timeline FILE.json");
                crate::rhi::timeline::export(passes, Path::new(arg))?;
                return Ok(format!("GPU timeline saved to {arg}"));
            }
            "audio" => return audio::command(&mut engine.audio, arg),
            "camera" => return camera::command(engine, arg),
            "object" => return object::command(engine, arg),
            "memory" => return memory::describe(engine.last_memory().as_ref(), arg),
            "drive" => {
                let mut words = arg.split_whitespace();
                let side = words
                    .next()
                    .context("drive SIDE FORWARD [camera] [orient|strafe]")?
                    .parse()?;
                let forward = words
                    .next()
                    .context("drive SIDE FORWARD [camera] [orient|strafe]")?
                    .parse()?;
                let mut space = crate::movement::InputSpace::ParentLocal;
                let mut facing = engine.movement.facing_mode();
                for token in words {
                    match token {
                        "camera" => {
                            space = crate::movement::InputSpace::CameraRelative {
                                yaw: engine.camera.yaw,
                            };
                        }
                        "orient" => {
                            facing = crate::movement::FacingMode::OrientToMovement;
                            engine.movement.set_facing_mode(facing);
                        }
                        "strafe" => {
                            facing = crate::movement::FacingMode::Strafe;
                            engine.movement.set_facing_mode(facing);
                        }
                        _ => bail!("drive SIDE FORWARD [camera] [orient|strafe]"),
                    }
                }
                let id = engine
                    .movement
                    .target(&engine.world)
                    .context("select a controlled entity")?;
                engine.movement.apply_analog_with_context(
                    Arc::make_mut(&mut engine.world),
                    id,
                    crate::movement::AnalogMove { side, forward },
                    crate::movement::MoveContext { space, facing },
                )?;
                return Ok(format!(
                    "Entity {id}: axes {side}, {forward} ({space:?}, {facing:?})"
                ));
            }
            "interp" => {
                match arg {
                    "" | "status" => {}
                    "on" => engine.set_substep_interpolation(true),
                    "off" => engine.set_substep_interpolation(false),
                    _ => bail!("interp [on|off|status]"),
                }
                return Ok(format!(
                    "Substep render interpolation: {}",
                    if engine.substep_interpolation() {
                        "on"
                    } else {
                        "off"
                    }
                ));
            }
            "simlod" => {
                let parts: Vec<_> = arg.split_whitespace().collect();
                match parts.as_slice() {
                    [] | ["status"] => {}
                    ["off"] => engine.sim_lod.enabled = false,
                    ["on"] => engine.sim_lod.enabled = true,
                    ["on", full, medium] => {
                        let f: f32 = full.parse()?;
                        let m: f32 = medium.parse()?;
                        ensure!(
                            f.is_finite() && m.is_finite() && f > 0. && m > f,
                            "simlod on FULL_M MEDIUM_M requires 0 < FULL_M < MEDIUM_M"
                        );
                        engine.sim_lod.enabled = true;
                        engine.sim_lod.full_distance = f;
                        engine.sim_lod.medium_distance = m;
                    }
                    _ => bail!("simlod [status | off | on [FULL_M MEDIUM_M]]"),
                }
                return Ok(format!(
                    "SimLOD {} · full <= {:.1} m · medium <= {:.1} m",
                    if engine.sim_lod.enabled { "on" } else { "off" },
                    engine.sim_lod.full_distance,
                    engine.sim_lod.medium_distance
                ));
            }
            "control" => {
                if !arg.is_empty() {
                    engine
                        .movement
                        .select(Arc::make_mut(&mut engine.world), arg.parse()?)?;
                }
                return Ok(format!(
                    "Controlled entity: {:?}. Available: {:?}",
                    engine.movement.target(&engine.world),
                    engine.movement.candidates(&engine.world)
                ));
            }
            "hair" => {
                let mut reply =
                    crate::experiments::hair::command(Arc::make_mut(&mut engine.world), arg)?;
                if matches!(arg, "" | "status")
                    && let Some(ppm) = engine.last_counter(crate::experiments::hair::STRETCH)
                {
                    reply.push_str(&format!(
                        " · last rendered peak stretch {:.2}%",
                        ppm as f64 / 10_000.
                    ));
                }
                return Ok(reply);
            }
            "contact" => return motion::silver::contact::command(engine, arg),
            "tick" => {
                let mut words = arg.split_whitespace();
                if let Some(name) = words.next() {
                    let value = words.next().context("tick MODULE HZ/frame/default")?;
                    ensure!(words.next().is_none(), "tick MODULE HZ/frame/default");
                    use crate::engine::TickRate;
                    let rate = match value {
                        "default" => TickRate::Default,
                        "frame" => TickRate::Frame,
                        _ => TickRate::Hertz(
                            value
                                .parse()
                                .context("expected integer tick frequency in Hz")?,
                        ),
                    };
                    engine.schedule.set_tick_rate(name, rate)?;
                }
                return Ok(format!(
                    "World {:.6} s · {}",
                    engine.world.time_seconds(),
                    engine.schedule.describe_clocks()
                ));
            }
            "schedule" => {
                match arg {
                    "" => return Ok(engine.schedule.describe()),
                    "profile on" => engine.schedule.set_profiling(true),
                    "profile off" => engine.schedule.set_profiling(false),
                    "profile" => (),
                    _ => anyhow::bail!("schedule [profile [on|off]]"),
                }
                return Ok(engine.schedule.tick_profile().map_or_else(||"Simulation profiling off".into(), |p| format!(
                    "Last tick (ms): binding {:.3}, worker evaluation {:.3}, commit {:.3}, rollback preparation {:.3}, rollback {:.3} · writes {} (components {}) · pose {} B · undo {} records / {} matrix B",
                    p.binding.as_secs_f64()*1e3,p.evaluate.as_secs_f64()*1e3,p.commit.as_secs_f64()*1e3,p.capture_undo.as_secs_f64()*1e3,p.rollback.as_secs_f64()*1e3, p.counts.writes,p.counts.components,p.counts.pose_bytes,p.counts.undo_records,p.counts.undo_pose_bytes
                )));
            }
            "record" => {
                ensure!(self.recording.is_none(), "a recording is already running");
                self.recording = Some(crate::recording::LiveRecording::new(Path::new(arg))?);
                engine.capture_viewport = true;
            }
            "stoprecord" => {
                engine.capture_viewport = false;
                let recording = self.recording.take().context("no recording is running")?;
                let dropped = recording.dropped();
                recording.finish()?;
                return Ok(format!(
                    "Recording saved. Encoder queue dropped {dropped} samples."
                ));
            }
            "fit" => {
                let near_floor = engine.camera.near_floor;
                engine.camera = Camera {
                    near_floor,
                    ..Camera::fit(&engine.world)?
                };
                engine.camera_control.speed_scale = 1.;
                engine.post.reset();
            }
            "pause" => self.toggle_pause(engine),
            "rdg" => self.show_graph = !self.show_graph,
            "hud" => {
                self.show_hud = match arg {
                    "on" => true,
                    "off" => false,
                    "" => !self.show_hud,
                    _ => bail!("hud on/off"),
                }
            }
            "post" => match arg {
                "" | "status" => {
                    let dlss = engine.dlss_unavailable().unwrap_or("initialized");
                    return Ok(format!(
                        "Post-processing {:?} · View {:?} · NVIDIA NGX {dlss}",
                        engine.post.mode(),
                        engine.post.view()
                    ));
                }
                "off" => engine.select_post(Mode::Off)?,
                "taa" => engine.select_post(Mode::Taa)?,
                "dlss" | "dlaa" => {
                    let mode = if arg == "dlss" {
                        Mode::Dlss
                    } else {
                        Mode::Dlaa
                    };
                    engine.select_post(mode)?;
                    return Ok(if mode == Mode::Dlss {
                        "NVIDIA DLSS Quality selected"
                    } else {
                        "NVIDIA DLAA selected"
                    }
                    .into());
                }
                "reset" => engine.post.reset(),
                "view motion" => engine.post.select_view(DebugView::Motion),
                "view reprojection" => engine.post.select_view(DebugView::Reprojection),
                "view off" => engine.post.select_view(DebugView::Off),
                _ => {
                    bail!("post off/taa/dlss/dlaa/reset/status · post view motion/reprojection/off")
                }
            },
            "stats" => {
                let total = passes.iter().map(|p| p.ms).sum::<f64>();
                return Ok(format!(
                    "{} entities · {} passes · {total:.3} ms GPU scopes",
                    engine.world.entities.len(),
                    passes.len()
                ));
            }
            "save" => engine.save_scene(Path::new(arg))?,
            "load" => {
                experiments::ensure_world_loader(engine);
                let world = World::load(Path::new(arg))?;
                engine.replace_world(world)?;
            }
            "open" | "map" => {
                experiments::ensure_world_loader(engine);
                let words: Vec<_> = arg.split_whitespace().collect();
                match words.as_slice() {
                    [] | ["status"] => {
                        let status = match engine.transition_status() {
                            Some(s) => format!(
                                "transition {:?} ({:?}, {:.1} ms)",
                                s.target, s.phase, s.elapsed_ms
                            ),
                            None => "idle".into(),
                        };
                        return Ok(format!(
                            "World epoch {} · origin {:?} · {} entities · {status}",
                            engine.world_epoch,
                            engine.world.region_origin,
                            engine.world.entities.len()
                        ));
                    }
                    ["list"] => {
                        let names: Vec<_> = crate::presets::PRESETS
                            .iter()
                            .map(|(n, _)| *n)
                            .chain(["demo"])
                            .collect();
                        return Ok(format!("Available maps: {}", names.join(", ")));
                    }
                    ["cancel"] => {
                        engine.cancel_transition();
                        return Ok("Cancelled pending map transition".into());
                    }
                    ["preload", rest @ ..] if !rest.is_empty() => {
                        let target = rest.join(" ");
                        engine.preload_map(&target, Default::default())?;
                        return Ok(format!("Preloading map {target:?} in background"));
                    }
                    ["--sync", rest @ ..] if !rest.is_empty() => {
                        let target = rest.join(" ");
                        engine.replace_target(&target)?;
                        return Ok(format!(
                            "Opened {target:?} synchronously (epoch {})",
                            engine.world_epoch
                        ));
                    }
                    _ => {
                        let outcome = engine.begin_map_switch(arg, Default::default())?;
                        return Ok(match outcome {
                            TransitionOutcome::Committed => {
                                format!("Switched to {arg:?} (epoch {})", engine.world_epoch)
                            }
                            TransitionOutcome::Pending => {
                                format!("Streaming transition to {arg:?} in background")
                            }
                        });
                    }
                }
            }
            "regions" => {
                if !matches!(arg, "" | "status") {
                    bail!("regions [status]");
                }
                let Some(rt) = &engine.residency else {
                    return Ok(format!(
                        "No streamed regions · origin {:?} · auto-rebase {}",
                        engine.world.region_origin, engine.auto_rebase_cells
                    ));
                };
                let c = rt.counts();
                return Ok(format!(
                    "Origin {:?} · auto-rebase {} cells · visible {} (missing {}, uncovered {}) · loaded {} · pending {} · active {} (blocked {})",
                    engine.world.region_origin,
                    engine.auto_rebase_cells,
                    c.visual_cells,
                    c.missing_visual,
                    c.uncovered_cells,
                    c.pages,
                    c.pending,
                    c.active,
                    c.blocked_actors
                ));
            }
            "rebase" => {
                let words: Vec<_> = arg.split_whitespace().collect();
                match words.as_slice() {
                    [] | ["status"] => {
                        return Ok(format!(
                            "Region origin {:?} · auto-rebase {} cells ({:.0} m)",
                            engine.world.region_origin,
                            engine.auto_rebase_cells,
                            engine.auto_rebase_cells as f32 * crate::scene::regions::CELL
                        ));
                    }
                    ["here"] => {
                        let anchor = engine
                            .movement
                            .target(&engine.world)
                            .and_then(|id| engine.world.entities.get(&id))
                            .map_or_else(|| engine.camera.eye(), |e| e.local.w_axis.truncate());
                        let cell = engine.world.region_cell_at(anchor);
                        let shift = engine.rebase_regions(cell)?;
                        return Ok(format!("Rebased to {cell:?} (shift {shift:?})"));
                    }
                    ["auto", "off"] => {
                        engine.auto_rebase_cells = 0;
                        return Ok("Automatic floating-origin rebasing disabled".into());
                    }
                    ["auto", cells] => {
                        let n: u32 = cells.parse()?;
                        ensure!(
                            n == 0 || (4..=4096).contains(&n),
                            "rebase auto CELLS requires 0 (off) or 4..=4096"
                        );
                        engine.auto_rebase_cells = n;
                        return Ok(format!(
                            "Automatic floating-origin rebasing threshold: {n} cells ({:.0} m)",
                            n as f32 * crate::scene::regions::CELL
                        ));
                    }
                    [x, z] => {
                        let cell = [x.parse::<i64>()?, z.parse::<i64>()?];
                        let shift = engine.rebase_regions(cell)?;
                        return Ok(format!("Rebased to {cell:?} (shift {shift:?})"));
                    }
                    _ => bail!("rebase [status | here | X Z | auto [CELLS|off]]"),
                }
            }
            "import" => {
                let mut candidate = (*engine.world).clone();
                import::import(&mut candidate, Path::new(arg))?;
                let camera = Camera::fit(&candidate)?;
                experiments::configure_candidate(engine, candidate)?;
                engine.camera = camera;
                engine.post.reset();
            }
            "lodview" => {
                let e = Arc::make_mut(&mut engine.world)
                    .entities
                    .values_mut()
                    .find(|e| e.components.contains_key(clusters::SETTING))
                    .context("scene has no cluster geometry settings")?;
                let enabled = match arg {
                    "on" => true,
                    "off" => false,
                    "" => !e
                        .components
                        .get(clusters::VISUALIZE)
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    _ => bail!("lodview on/off"),
                };
                e.components
                    .insert(clusters::VISUALIZE.into(), enabled.into());
                return Ok(format!(
                    "LOD colors {} · L0 green / L1 blue / L2 yellow / L3 orange / L4 violet",
                    if enabled { "on" } else { "off" }
                ));
            }
            "lod" => {
                let pixels: f32 = arg.parse()?;
                ensure!(
                    pixels.is_finite() && pixels >= 0.,
                    "expected nonnegative pixel error"
                );
                let settings = Arc::make_mut(&mut engine.world)
                    .entities
                    .values_mut()
                    .find_map(|e| e.components.get_mut(clusters::SETTING))
                    .context("no cluster LOD settings in this scene")?;
                *settings = pixels.into();
            }
            "rays" => {
                ensure!(
                    matches!(
                        arg,
                        "hardware" | "software" | "normals" | "distance" | "off"
                    ),
                    "rays hardware/software/normals/distance/off"
                );
                let world = Arc::make_mut(&mut engine.world);
                ensure!(
                    arg != "hardware" || engine.ray_caps.pipeline,
                    "hardware inspection requires VK_KHR_ray_tracing_pipeline"
                );
                let key = crate::render::rays::VIEW;
                let id = world
                    .first_raw_component(key)
                    .map(|p| p.0)
                    .unwrap_or_else(|| {
                        world.spawn(crate::scene::Entity {
                            name: "Ray inspection".into(),
                            ..Default::default()
                        })
                    });
                world.set_setting(id, key, arg.into());
                engine.post.reset();
                return Ok(format!("Ray inspection {arg}"));
            }
            "feature" => return experiments::composition::command(engine, arg),
            "effect" => return experiments::effects::command(engine, arg),
            "toon" => return cartoon::command(engine, arg),
            "light" => return lights::command(engine, arg),
            "vegetation" => return vegetation::command(engine, arg),
            "gaussian" => return gaussian::command(engine, arg),
            "texture" => return texture::command(engine, arg),
            "ibl" => return ibl::command(engine, arg),
            "restir" => return restir::command(engine, arg),
            "motionbudget" => {
                if !arg.is_empty() {
                    let limit = if arg == "off" {
                        None
                    } else {
                        Some(
                            arg.parse()
                                .context("motionbudget requires a positive actor count or off")?,
                        )
                    };
                    engine
                        .extraction
                        .set_visual_pose_budget(limit, motion::silver::cosmetic_pose);
                }
                return Ok(format!(
                    "Visual pose budget {:?}; {} cosmetic actors held at the last snapshot",
                    engine.extraction.visual_pose_budget(),
                    engine.extraction.held_visual_actors()
                ));
            }
            "motionroot" => {
                let target = engine.movement.target(&engine.world);
                motion::silver::set_root_source(Arc::make_mut(&mut engine.world), target, arg)?;
            }
            "motionsearch" => motion::silver::set_search(Arc::make_mut(&mut engine.world), arg)?,
            "motion" => {
                let values: Vec<f32> = arg
                    .split_whitespace()
                    .map(str::parse)
                    .collect::<Result<_, _>>()?;
                ensure!(
                    (2..=3).contains(&values.len()),
                    "motion SPEED TURN [STRAFE]"
                );
                motion::silver::set_goal(
                    Arc::make_mut(&mut engine.world),
                    values[0],
                    values[1],
                    values.get(2).copied().unwrap_or(0.),
                )?;
            }
            _ => bail!("Unknown command '{verb}'. Type help."),
        }
        Ok(format!("{line} ✓"))
    }
}

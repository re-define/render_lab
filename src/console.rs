//! Shared debug commands for the GPUI console and integration tests.
use crate::{
    engine::{Engine, TransitionOutcome},
    import,
    render::{
        Camera, clusters,
        post::{DebugView, Mode},
    },
    rhi::PassReport,
    scene::World,
};
use anyhow::{Context, Result, bail, ensure};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::{self, JoinHandle},
};
mod audio;
mod camera;
mod ibl;
mod lights;
mod memory;
mod object;
mod particles;
mod restir;

const CORE_HELP: &[&str] = &[
    "open/map [NAME|PATH|list|status|preload|cancel]",
    "regions [status]",
    "rebase [here|X Z|auto [CELLS|off]]",
    "clip list/pause/resume/switch/rate/signal",
    "fit",
    "camera [orbit/fly/toggle/speed/pos/target/angles/distance/near]",
    "pause",
    "rdg",
    "timeline FILE.json",
    "hud on/off",
    "post off/taa/dlss/dlaa/reset/status",
    "post view motion/reprojection/off",
    "stats",
    "schedule [profile on/off]",
    "tick [MODULE HZ/frame/default]",
    "physics [async|lockstep|hz N|status]",
    "interp [on/off/status]",
    "simlod [status/off/on [FULL_M MEDIUM_M]]",
    "memory idle/alloc/driver [NAME or #OWNER]",
    "light list/point/sphere/sun/spot/rect/disk/tube/hemi/move/aim/power/color/enable/angular-radius/radius/two-sided",
    "import/save/load PATH",
    "lod PIXELS",
    "lodview on/off",
    "audio status/play/stop/volume/bus/cues",
    "control [ENTITY]",
    "drive SIDE FORWARD [camera] [orient|strafe]",
    "record PATH [FPS]",
    "stoprecord",
    "object [ID [static|movable off|query|simulated] | velocity X Y Z | drive SPEED/off | impulse JX JY JZ [at PX PY PZ]]",
    "ibl ev/yaw/view/sky",
    "restir gi/uniform/ris/reuse/reference/rays/denoise/source/lights/candidates/samples/ev/camera/history-stats",
    "particles status/preset/burst/rate/count/clear/on/off",
    "rays hardware/software/normals/distance/off",
];

/// Result of dispatching a command to a [`CommandExtension`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandOutcome {
    /// Extension recognized and handled the verb (empty string triggers default `"{line} ✓"` reply).
    Handled(String),
    /// Extension does not own this verb; continue checking remaining extensions.
    Unhandled,
}

/// Optional scene- or host-specific console commands attached outside the core engine.
pub trait CommandExtension: Send + Sync {
    fn help(&self) -> &'static [&'static str];
    fn execute(&self, engine: &mut Engine, verb: &str, args: &str) -> Result<CommandOutcome>;
}

/// Interactive host UI flags separated from core command dispatch state.
#[derive(Clone, Copy, Debug)]
pub struct ConsoleUiState {
    pub paused: bool,
    pub show_graph: bool,
    pub show_hud: bool,
}

impl Default for ConsoleUiState {
    fn default() -> Self {
        Self {
            paused: false,
            show_graph: true,
            show_hud: true,
        }
    }
}

/// Shell-style tokenizer supporting single/double quotes and escaped quotes inside quoted paths.
pub fn tokenize_args(input: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if c == '\\' && q == '"' && matches!(chars.peek(), Some('"' | '\\')) {
                    current.push(chars.next().unwrap());
                } else if c == q {
                    quote = None;
                } else {
                    current.push(c);
                }
            }
            None => match c {
                '"' | '\'' => {
                    quote = Some(c);
                    in_token = true;
                }
                ch if ch.is_whitespace() => {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                _ => {
                    current.push(c);
                    in_token = true;
                }
            },
        }
    }
    ensure!(quote.is_none(), "unclosed quote in console command");
    if in_token {
        tokens.push(current);
    }
    Ok(tokens)
}

enum AsyncJobResult {
    LoadedWorld {
        path: PathBuf,
        world: Result<World>,
    },
    ImportedScene {
        path: PathBuf,
        scene: Result<import::ImportedScene>,
    },
    StoppedRecording {
        dropped: u64,
        outcome: Result<()>,
    },
}

struct PendingConsoleJob {
    receiver: Receiver<AsyncJobResult>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for PendingConsoleJob {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Default)]
pub struct Console {
    pub recording: Option<crate::recording::LiveRecording>,
    pub ui: ConsoleUiState,
    extensions: Vec<Arc<dyn CommandExtension>>,
    pending_job: Option<PendingConsoleJob>,
}

impl Console {
    pub fn with_extension(extension: Arc<dyn CommandExtension>) -> Self {
        let mut console = Self::default();
        console.push_extension(extension);
        console
    }

    /// Register an additional command extension checked in registration order.
    pub fn push_extension(&mut self, extension: Arc<dyn CommandExtension>) {
        self.extensions.push(extension);
    }

    pub fn is_paused(&self) -> bool {
        self.ui.paused
    }

    pub fn toggle_pause(&mut self, engine: &mut Engine) {
        self.ui.paused = !self.ui.paused;
        engine.audio.set_paused(self.ui.paused);
    }

    /// Execute a command asynchronously when it would otherwise stall the interactive UI thread
    /// (`load`, `import`, `stoprecord`). All other commands run inline immediately.
    pub fn execute_async(
        &mut self,
        engine: &mut Engine,
        passes: &[PassReport],
        line: &str,
    ) -> Result<String> {
        let trimmed = line.trim();
        let (verb, raw_arg) = trimmed
            .split_once(char::is_whitespace)
            .unwrap_or((trimmed, ""));
        match verb {
            "load" => {
                ensure!(
                    self.pending_job.is_none(),
                    "another background console task is still running"
                );
                let tokens = tokenize_args(raw_arg)?;
                ensure!(tokens.len() == 1, "load PATH");
                let path = PathBuf::from(&tokens[0]);
                let bg_path = path.clone();
                let (tx, rx) = mpsc::channel();
                let worker =
                    thread::Builder::new()
                        .name("console-load".into())
                        .spawn(move || {
                            let world = World::load(&bg_path);
                            let _ = tx.send(AsyncJobResult::LoadedWorld {
                                path: bg_path,
                                world,
                            });
                        })?;
                self.pending_job = Some(PendingConsoleJob {
                    receiver: rx,
                    worker: Some(worker),
                });
                Ok(format!("Loading {} in background…", path.display()))
            }
            "import" => {
                ensure!(
                    self.pending_job.is_none(),
                    "another background console task is still running"
                );
                let tokens = tokenize_args(raw_arg)?;
                ensure!(tokens.len() == 1, "import PATH");
                let path = PathBuf::from(&tokens[0]);
                let bg_path = path.clone();
                let (tx, rx) = mpsc::channel();
                let worker =
                    thread::Builder::new()
                        .name("console-import".into())
                        .spawn(move || {
                            let scene = import::ImporterRegistry::default().load(&bg_path);
                            let _ = tx.send(AsyncJobResult::ImportedScene {
                                path: bg_path,
                                scene,
                            });
                        })?;
                self.pending_job = Some(PendingConsoleJob {
                    receiver: rx,
                    worker: Some(worker),
                });
                Ok(format!("Importing {} in background…", path.display()))
            }
            "stoprecord" => {
                ensure!(
                    self.pending_job.is_none(),
                    "another background console task is still running"
                );
                engine.capture_viewport = false;
                let recording = self.recording.take().context("no recording is running")?;
                let dropped = recording.dropped();
                let (tx, rx) = mpsc::channel();
                let worker = thread::Builder::new()
                    .name("console-stoprecord".into())
                    .spawn(move || {
                        let outcome = recording.finish();
                        let _ = tx.send(AsyncJobResult::StoppedRecording { dropped, outcome });
                    })?;
                self.pending_job = Some(PendingConsoleJob {
                    receiver: rx,
                    worker: Some(worker),
                });
                Ok("Finalizing recording in background…".into())
            }
            _ => self.execute(engine, passes, line),
        }
    }

    /// Poll any in-flight background console job and commit its result on the main thread.
    pub fn poll_async(&mut self, engine: &mut Engine) -> Option<String> {
        let job = self.pending_job.as_ref()?;
        match job.receiver.try_recv() {
            Ok(result) => {
                let mut finished = self.pending_job.take().unwrap();
                if let Some(worker) = finished.worker.take() {
                    let _ = worker.join();
                }
                let message = match result {
                    AsyncJobResult::LoadedWorld { path, world } => {
                        match world.and_then(|w| engine.replace_world(w)) {
                            Ok(()) => format!("Loaded {}", path.display()),
                            Err(e) => format!("Load {} failed: {e:#}", path.display()),
                        }
                    }
                    AsyncJobResult::ImportedScene { path, scene } => {
                        match scene.and_then(|imported| {
                            let was_async = engine.suspend_async_physics()?;
                            let res = (|| -> Result<()> {
                                let mut candidate = (*engine.world).clone();
                                imported.merge_into(&mut candidate)?;
                                let camera = Camera::fit(&candidate)?;
                                engine.reconfigure_world(candidate)?;
                                engine.camera = camera;
                                engine.post.reset();
                                Ok(())
                            })();
                            if was_async {
                                let _ = engine.resume_async_physics();
                            }
                            res
                        }) {
                            Ok(()) => format!("Imported {}", path.display()),
                            Err(e) => format!("Import {} failed: {e:#}", path.display()),
                        }
                    }
                    AsyncJobResult::StoppedRecording { dropped, outcome } => match outcome {
                        Ok(()) => {
                            format!("Recording saved. Encoder queue dropped {dropped} samples.")
                        }
                        Err(e) => format!("Recording failed: {e:#}"),
                    },
                };
                Some(message)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.pending_job = None;
                Some("Background console task terminated unexpectedly".into())
            }
        }
    }

    pub fn execute(
        &mut self,
        engine: &mut Engine,
        passes: &[PassReport],
        line: &str,
    ) -> Result<String> {
        let line = line.trim();
        let (verb, raw_arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let raw_arg = raw_arg.trim();
        let arg = raw_arg
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw_arg);
        let async_readonly = matches!(
            verb,
            "help"
                | "physics"
                | "camera"
                | "post"
                | "hud"
                | "stats"
                | "rdg"
                | "interp"
                | "record"
                | "stoprecord"
                | "pause"
                | "memory"
        );
        let was_async = if !async_readonly {
            engine.suspend_async_physics()?
        } else {
            false
        };
        let result = self.execute_inner(engine, passes, line, verb, raw_arg, arg);
        if was_async {
            let _ = engine.resume_async_physics();
        }
        result
    }

    fn execute_inner(
        &mut self,
        engine: &mut Engine,
        passes: &[PassReport],
        line: &str,
        verb: &str,
        raw_arg: &str,
        arg: &str,
    ) -> Result<String> {
        match verb {
            "help" => {
                let mut entries: Vec<&'static str> = CORE_HELP.to_vec();
                for ext in &self.extensions {
                    entries.extend_from_slice(ext.help());
                }
                return Ok(entries.join(" · "));
            }
            "clip" => {
                return clip_command(Arc::make_mut(&mut engine.world), arg);
            }
            "timeline" => {
                let tokens = tokenize_args(raw_arg)?;
                ensure!(tokens.len() == 1, "timeline FILE.json");
                crate::rhi::timeline::export(passes, Path::new(&tokens[0]))?;
                return Ok(format!("GPU timeline saved to {}", tokens[0]));
            }
            "audio" => return audio::command(&mut engine.audio, raw_arg),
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
            "physics" => {
                use crate::engine::SimulationThreadingMode;
                let mut words = arg.split_whitespace();
                match words.next().unwrap_or("status") {
                    "async" => engine.set_threading_mode(SimulationThreadingMode::Async)?,
                    "lockstep" => engine.set_threading_mode(SimulationThreadingMode::Lockstep)?,
                    "hz" => {
                        let hz: f32 = words
                            .next()
                            .context("physics hz N")?
                            .parse()
                            .context("expected numeric Hz")?;
                        engine.set_physics_step_hz(hz)?;
                    }
                    "gravity" => {
                        let scale: f32 = words
                            .next()
                            .context("physics gravity SCALE")?
                            .parse()
                            .context("expected numeric gravity scale")?;
                        engine.set_global_gravity_scale(scale)?;
                    }
                    "status" => {}
                    _ => bail!("physics [async|lockstep|hz N|gravity SCALE|status]"),
                }
                let m = engine.physics_metrics();
                let st = m.streaming;
                let mode_str = match engine.threading_mode() {
                    SimulationThreadingMode::Async if st.native_solver => {
                        "async (lab-physics Native Chaos SoA)"
                    }
                    SimulationThreadingMode::Async => "async (lab-physics LegacyBridge)",
                    SimulationThreadingMode::Lockstep => "lockstep",
                };
                return Ok(format!(
                    "Physics {mode_str} · target {:.0} Hz · actual {:.1} Hz · step {:.3} ms · ticks {} · cells {} (+{}/-{} rebuilds {}) · static {}(over {}) · terrain {} · vol {} · dyn {}(sleep {}) · actors {} · rebases {}",
                    engine.physics_step_hz(),
                    m.actual_hz,
                    m.step_us as f64 / 1000.0,
                    m.total_substeps,
                    st.resident_cells,
                    st.cells_streamed_in,
                    st.cells_streamed_out,
                    st.dirty_cell_rebuilds,
                    st.static_boxes,
                    st.oversized_boxes,
                    st.terrain_tiles,
                    st.gravity_volumes,
                    st.dynamic_bodies,
                    st.sleeping_bodies,
                    engine.physics_snapshot().actors.len(),
                    st.rebases,
                ));
            }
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
                let tokens = tokenize_args(raw_arg)?;
                ensure!((1..=2).contains(&tokens.len()), "record PATH [FPS]");
                let rec = if let Some(fps) = tokens.get(1) {
                    crate::recording::LiveRecording::with_fps(Path::new(&tokens[0]), fps.parse()?)?
                } else {
                    crate::recording::LiveRecording::new(Path::new(&tokens[0]))?
                };
                self.recording = Some(rec);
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
            "rdg" => self.ui.show_graph = !self.ui.show_graph,
            "hud" => {
                self.ui.show_hud = match arg {
                    "on" => true,
                    "off" => false,
                    "" => !self.ui.show_hud,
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
            "save" => {
                let tokens = tokenize_args(raw_arg)?;
                ensure!(tokens.len() == 1, "save PATH");
                engine.save_scene(Path::new(&tokens[0]))?;
            }
            "load" => {
                let tokens = tokenize_args(raw_arg)?;
                ensure!(tokens.len() == 1, "load PATH");
                let world = World::load(Path::new(&tokens[0]))?;
                engine.replace_world(world)?;
            }
            "open" | "map" => {
                let tokens = tokenize_args(raw_arg)?;
                let words: Vec<&str> = tokens.iter().map(String::as_str).collect();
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
                        let names = engine.effective_world_loader().list_targets();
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
                        let target = if words.len() == 1 {
                            words[0].to_owned()
                        } else {
                            arg.to_owned()
                        };
                        let outcome = engine.begin_map_switch(&target, Default::default())?;
                        return Ok(match outcome {
                            TransitionOutcome::Committed => {
                                format!("Switched to {target:?} (epoch {})", engine.world_epoch)
                            }
                            TransitionOutcome::Pending => {
                                format!("Streaming transition to {target:?} in background")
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
                let tokens = tokenize_args(raw_arg)?;
                ensure!(tokens.len() == 1, "import PATH");
                let mut candidate = (*engine.world).clone();
                import::import(&mut candidate, Path::new(&tokens[0]))?;
                let camera = Camera::fit(&candidate)?;
                engine.reconfigure_world(candidate)?;
                engine.camera = camera;
                engine.post.reset();
            }
            "lodview" => {
                let (id, current) = engine
                    .world
                    .first_raw_component(clusters::SETTING)
                    .map(|(id, _)| {
                        let enabled = engine
                            .world
                            .raw_component(id, clusters::VISUALIZE)
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        (id, enabled)
                    })
                    .context("scene has no cluster geometry settings")?;
                let enabled = match arg {
                    "on" => true,
                    "off" => false,
                    "" => !current,
                    _ => bail!("lodview on/off"),
                };
                Arc::make_mut(&mut engine.world).set_setting(
                    id,
                    clusters::VISUALIZE,
                    enabled.into(),
                );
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
                let (id, _) = engine
                    .world
                    .first_raw_component(clusters::SETTING)
                    .context("no cluster LOD settings in this scene")?;
                Arc::make_mut(&mut engine.world).set_setting(id, clusters::SETTING, pixels.into());
            }
            "rays" => {
                ensure!(
                    matches!(
                        arg,
                        "hardware" | "software" | "normals" | "distance" | "off"
                    ),
                    "rays hardware/software/normals/distance/off"
                );
                ensure!(
                    arg != "hardware" || engine.ray_caps.pipeline,
                    "hardware inspection requires VK_KHR_ray_tracing_pipeline"
                );
                let world = Arc::make_mut(&mut engine.world);
                let key = crate::render::accel::VIEW;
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
            "light" => return lights::command(engine, arg),
            "ibl" => return ibl::command(engine, arg),
            "restir" => return restir::command(engine, arg),
            "particles" => return particles::command(engine, arg),
            _ => {
                for ext in &self.extensions {
                    match ext.execute(engine, verb, raw_arg)? {
                        CommandOutcome::Handled(reply) => {
                            return Ok(if reply.is_empty() {
                                format!("{line} ✓")
                            } else {
                                reply
                            });
                        }
                        CommandOutcome::Unhandled => continue,
                    }
                }
                bail!("Unknown command '{verb}'. Type help.");
            }
        }
        Ok(format!("{line} ✓"))
    }
}

fn clip_command(w: &mut crate::scene::World, arg: &str) -> Result<String> {
    use crate::animation::playback;
    use std::fmt::Write;
    let args: Vec<_> = arg.split_whitespace().collect();
    match args.as_slice() {
        [] | ["list"] => {
            let mut out = String::new();
            for &id in w.entities.component_owners(playback::PLAYER) {
                let s = playback::state(w, id)?;
                writeln!(
                    out,
                    "Player {id}, clip {}, {:.3}s, {}",
                    s.clip,
                    s.time,
                    if s.paused { "paused" } else { "playing" }
                )?;
                for clip in playback::clips(w, id)? {
                    writeln!(out, "  {clip} {}", w.entities[&clip].name)?;
                }
            }
            Ok(if out.is_empty() {
                "No clip players".into()
            } else {
                out.trim_end().to_owned()
            })
        }
        [verb @ ("pause" | "resume"), id] => {
            playback::set_paused(w, id.parse()?, *verb == "pause")?;
            Ok(format!("Player {id} {verb}"))
        }
        ["switch", id, clip, fade] => {
            playback::switch(w, id.parse()?, clip.parse()?, fade.parse()?)?;
            Ok(format!("Player {id} switched to {clip}"))
        }
        ["rate", id, speed, m @ ("loop" | "once")] => {
            playback::set_rate(w, id.parse()?, speed.parse()?, *m == "loop")?;
            Ok(format!("Player {id}, {speed}x {m}"))
        }
        ["signal", id, signal] => Ok(if playback::trigger(w, id.parse()?, signal)? {
            "Transition started"
        } else {
            "No matching transition"
        }
        .into()),
        _ => anyhow::bail!(
            "clip list | pause ID | resume ID | switch ID CLIP FADE_SECONDS | rate ID SPEED loop/once | signal ID EVENT"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestExt {
        verb: &'static str,
        help: &'static [&'static str],
    }

    impl CommandExtension for TestExt {
        fn help(&self) -> &'static [&'static str] {
            self.help
        }

        fn execute(&self, _engine: &mut Engine, verb: &str, args: &str) -> Result<CommandOutcome> {
            if verb == self.verb {
                Ok(CommandOutcome::Handled(format!("{verb}:{args}")))
            } else {
                Ok(CommandOutcome::Unhandled)
            }
        }
    }

    #[test]
    fn tokenize_args_handles_quoted_paths_with_spaces_and_rejects_unclosed_quotes() -> Result<()> {
        assert_eq!(
            tokenize_args(r#""my dir/scene file.gltf" 60 'alt path'"#)?,
            vec!["my dir/scene file.gltf", "60", "alt path"]
        );
        assert!(tokenize_args(r#""unclosed path"#).is_err());
        Ok(())
    }

    #[test]
    fn chained_command_extensions_dispatch_without_using_errors_for_unknown_verbs() -> Result<()> {
        let mut engine = Engine::open_headless(World::demo())?;
        let mut console = Console::with_extension(Arc::new(TestExt {
            verb: "alpha",
            help: &["alpha ARG"],
        }));
        console.push_extension(Arc::new(TestExt {
            verb: "beta",
            help: &["beta ARG"],
        }));
        assert_eq!(console.execute(&mut engine, &[], "alpha one")?, "alpha:one");
        assert_eq!(console.execute(&mut engine, &[], "beta two")?, "beta:two");
        let help = console.execute(&mut engine, &[], "help")?;
        assert!(help.contains("alpha ARG") && help.contains("beta ARG"));
        assert!(console.execute(&mut engine, &[], "nonexistent").is_err());
        assert_eq!(
            memory::describe(None, "")?,
            "Waiting for first frame memory statistics"
        );
        Ok(())
    }

    #[test]
    fn light_commands_spawn_edit_and_list_all_light_kinds() -> Result<()> {
        let mut engine = Engine::open_headless(World::demo())?;
        let mut console = Console::default();
        let created = [
            console.execute(&mut engine, &[], "light point 1 2 3 10 15 1 0.8 0.5")?,
            console.execute(&mut engine, &[], "light sphere 2 3 4 12 18 0.4 0.9 0.9 1")?,
            console.execute(&mut engine, &[], "light sun -0.3 -1 0.2 2.5 1 0.95 0.9")?,
            console.execute(
                &mut engine,
                &[],
                "light spot 0 5 0 0 -1 0 25 20 12 30 1 1 0.8",
            )?,
            console.execute(&mut engine, &[], "light rect 0 4 0 0 -1 0 3 1.5 8 16 1 1 1")?,
            console.execute(
                &mut engine,
                &[],
                "light disk 1 4 0 0 -1 0 0.8 10 14 0.8 1 0.9",
            )?,
            console.execute(
                &mut engine,
                &[],
                "light tube 0 3 0 1 0 0 4 0.08 6 12 0.7 0.9 1",
            )?,
            console.execute(&mut engine, &[], "light hemi 0.8 0.4 0.6 1 0.2 0.15 0.1")?,
        ];
        let ids: Vec<u64> = created
            .iter()
            .map(|msg| msg.rsplit_once('#').unwrap().1.parse().unwrap())
            .collect();
        // Edit spot radius & aim, rect two-sided, tube aim, hemi aim.
        console.execute(&mut engine, &[], &format!("light radius {} 0.2", ids[3]))?;
        console.execute(&mut engine, &[], &format!("light aim {} 0 -1 0.5", ids[3]))?;
        console.execute(&mut engine, &[], &format!("light two-sided {} on", ids[4]))?;
        console.execute(&mut engine, &[], &format!("light aim {} 0 0 1", ids[6]))?;
        console.execute(&mut engine, &[], &format!("light aim {} 0 1 0", ids[7]))?;
        // Point lights cannot be aimed; directional lights cannot take two-sided.
        assert!(
            console
                .execute(&mut engine, &[], &format!("light aim {} 0 -1 0", ids[0]))
                .is_err()
        );
        assert!(
            console
                .execute(&mut engine, &[], &format!("light two-sided {} on", ids[2]))
                .is_err()
        );
        let listing = console.execute(&mut engine, &[], "light list")?;
        for tag in [
            "point", "sphere", "sun", "spot", "rect", "disk", "tube", "hemi",
        ] {
            assert!(
                listing.contains(tag),
                "expected '{tag}' in light list: {listing}"
            );
        }
        assert!(listing.contains("2s"));
        Ok(())
    }
}

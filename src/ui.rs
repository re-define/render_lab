mod benchmark;
mod hud;
mod input;
mod inspector;
mod state;
mod theme;
mod tour;
mod viewport;

use crate::cli::WindowMode;
use gpui::{prelude::*, *};
use render_lab::{
    console::Console,
    engine::Engine,
    scene::{Id, World},
};
use state::TelemetryState;
use std::{rc::Rc, time::Instant};
use tour::Tour;
use viewport::ViewportSurface;

pub struct ControlGroup {
    pub label: String,
    pub buttons: Vec<(&'static str, String, bool)>,
}

/// Optional host-supplied inspector controls and detail rows decoupled from specific experiments.
pub trait SceneInspector {
    fn controls(&self, _world: &World) -> Vec<ControlGroup> {
        Vec::new()
    }
    fn details(&self, _world: &World, _target: Option<Id>) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }
}

struct Studio {
    engine: Engine,
    last_world_epoch: u64,
    last_region_origin: [i64; 2],
    focus: FocusHandle,
    previous: Instant,
    navigation: Rc<input::Navigation>,
    tour: Tour,
    motion_keys: [i8; 2],
    motion_anchor: Option<(Id, glam::Vec3)>,
    keyboard_motion: bool,
    benchmark: Option<benchmark::Benchmark>,
    viewport: Rc<dyn ViewportSurface>,
    hud: Option<Entity<hud::Hud>>,
    telemetry: TelemetryState,
    command: Option<String>,
    command_history: Vec<String>,
    history_cursor: Option<usize>,
    message: String,
    console: Console,
    scene_inspector: Box<dyn SceneInspector>,
    inspector: inspector::InspectorState,
    show_shortcuts: bool,
    show_scene_controls: bool,
}

impl Studio {
    fn query_scene_details(&self) -> Vec<String> {
        self.scene_inspector
            .details(
                &self.engine.world,
                self.engine.movement.target(&self.engine.world),
            )
            .unwrap_or_default()
    }

    fn character_orbit_active(&self) -> bool {
        self.engine.camera_control.mode == render_lab::render::CameraMode::Orbit
            && self
                .engine
                .movement
                .target(&self.engine.world)
                .is_some_and(|id| self.engine.movement.camera_follows(&self.engine.world, id))
    }

    fn control_motion(&mut self, dt: f32) -> bool {
        let Some(id) = self.engine.movement.target(&self.engine.world) else {
            self.motion_keys = [0; 2];
            self.motion_anchor = None;
            return false;
        };
        let root = self
            .engine
            .actor_world_position(id)
            .unwrap_or_else(|| self.engine.world.entities[&id].local.w_axis.truncate());
        let follows = self.engine.camera_control.mode == render_lab::render::CameraMode::Orbit
            && self.engine.movement.camera_follows(&self.engine.world, id);
        let keys = self.navigation.motion_keys(follows);
        let jump = follows && self.navigation.take_jump_pressed();
        let vault = follows && self.navigation.take_vault_pressed();
        let sprint = follows && self.navigation.sprint_down();
        let followed = self.motion_anchor.map_or(root, |(old, previous)| {
            if old != id || !follows {
                return root;
            }
            let delta = (root - previous) * (1. - (-6. * dt).exp());
            self.engine.camera.target += delta;
            previous + delta
        });
        self.motion_anchor = Some((id, followed));
        // An idle keyboard leaves a restored or scripted analog command in control.
        let send_input = keys != self.motion_keys || keys != [0; 2] || jump || vault;
        if send_input {
            let input = render_lab::movement::MovementInput {
                planar: render_lab::movement::AnalogMove {
                    side: f32::from(keys[0]),
                    forward: f32::from(keys[1]),
                },
                vertical: 0.0,
                jump,
                sprint,
                actions: if vault { 1 } else { 0 },
            };
            let ctx = render_lab::movement::MoveContext {
                space: render_lab::movement::InputSpace::CameraRelative {
                    yaw: self.engine.camera.yaw,
                },
                facing: self.engine.movement.facing_mode(),
            };
            if let Err(e) = self.engine.apply_movement_input(id, input, ctx) {
                self.message = format!("{e:#}");
            }
        }
        self.motion_keys = keys;
        true
    }

    fn key(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let k = &event.keystroke;
        if let Some(line) = &mut self.command {
            if k.modifiers.control && k.key == "v" {
                if let Some(s) = cx.read_from_clipboard().and_then(|c| c.text()) {
                    line.push_str(s.trim_end());
                }
                cx.notify();
                return;
            }
            match k.key.as_str() {
                "enter" => {
                    let text = self.command.take().unwrap();
                    self.history_cursor = None;
                    let trimmed = text.trim();
                    if !trimmed.is_empty()
                        && self.command_history.last().map(String::as_str) != Some(trimmed)
                    {
                        self.command_history.push(trimmed.to_owned());
                        if self.command_history.len() > 64 {
                            self.command_history.remove(0);
                        }
                    }
                    self.motion_anchor = None;
                    self.message = self
                        .console
                        .execute_async(&mut self.engine, &self.telemetry.latest.passes, &text)
                        .unwrap_or_else(|e| format!("{e:#}"));
                }
                "escape" => {
                    self.command = None;
                    self.history_cursor = None;
                }
                "up" if !self.command_history.is_empty() => {
                    let next = match self.history_cursor {
                        None => self.command_history.len() - 1,
                        Some(i) => i.saturating_sub(1),
                    };
                    self.history_cursor = Some(next);
                    *line = self.command_history[next].clone();
                }
                "down" => {
                    if let Some(i) = self.history_cursor {
                        if i + 1 < self.command_history.len() {
                            let next = i + 1;
                            self.history_cursor = Some(next);
                            *line = self.command_history[next].clone();
                        } else {
                            self.history_cursor = None;
                            line.clear();
                        }
                    }
                }
                "backspace" => {
                    line.pop();
                }
                "space" => line.push(' '),
                _ => {
                    if let Some(c) = &k.key_char {
                        line.push_str(c);
                    }
                }
            }
        } else {
            match k.key.as_str() {
                "/" | "enter" if !event.is_held => {
                    self.navigation.clear();
                    self.command = Some(String::new());
                    self.history_cursor = None;
                }
                "f1" if !event.is_held => {
                    self.show_shortcuts = !self.show_shortcuts;
                }
                "r" if !event.is_held && self.engine.camera_route.is_some() => {
                    self.tour.toggle_manual();
                }
                "tab" if !event.is_held && !k.modifiers.control && !k.modifiers.alt => {
                    let mode = self.engine.camera_control.toggle_mode();
                    self.message = format!("Camera mode: {mode:?}");
                }
                "f" => {
                    self.tour = Tour::Idle;
                    let _ = self.console.execute(
                        &mut self.engine,
                        &self.telemetry.latest.passes,
                        "fit",
                    );
                }
                _ => self.navigation.key(k, true),
            }
        }
        cx.notify();
    }

    fn schedule_frame(entity: WeakEntity<Self>, window: &mut Window) {
        // gpui 0.2.2's `window.request_animation_frame()` panics outside `Render::render` /
        // `prepaint` / `paint`. GPUI's VSync loop drains `on_next_frame` each frame, and
        // `step_frame` calls `cx.notify()` only on user interaction or throttled telemetry ticks.
        window.on_next_frame(move |window, cx| {
            if let Some(studio) = entity.upgrade() {
                let keep_running = studio.update(cx, |this, cx| this.step_frame(window, cx));
                if keep_running {
                    Self::schedule_frame(entity, window);
                }
            }
        });
    }

    /// Advance simulation, input, tour, async console jobs, and completed GPU frames once per
    /// animation frame outside `Render::render()`.
    fn step_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let now = Instant::now();
        let dt = (now - self.previous).as_secs_f32().min(0.1);
        self.previous = now;
        let mut ui_dirty = false;

        if let Some(async_msg) = self.console.poll_async(&mut self.engine) {
            self.message = async_msg;
            ui_dirty = true;
        }
        if self.engine.world_epoch != self.last_world_epoch {
            self.last_world_epoch = self.engine.world_epoch;
            self.last_region_origin = self.engine.world.region_origin;
            self.tour = Tour::Idle;
            self.motion_anchor = None;
            self.inspector.reset_for_world();
            self.telemetry.reset_for_world();
            ui_dirty = true;
        } else if self.engine.world.region_origin != self.last_region_origin {
            let shift = render_lab::scene::regions::cell_offset(
                self.engine.world.region_origin,
                self.last_region_origin,
            );
            if let Some((_, anchor)) = &mut self.motion_anchor {
                *anchor -= shift;
            }
            self.last_region_origin = self.engine.world.region_origin;
        }
        if !window.is_window_active() || self.command.is_some() {
            self.navigation.clear();
        } else {
            self.navigation.set_modifiers(window.modifiers());
        }
        let char_orbit = self.character_orbit_active();
        let manual = self.navigation.advance(
            &mut self.engine.camera_control,
            &mut self.engine.camera,
            dt,
            char_orbit,
        );
        let keyboard_motion = self.control_motion(dt);
        if keyboard_motion != self.keyboard_motion {
            self.keyboard_motion = keyboard_motion;
            ui_dirty = true;
        }
        if manual {
            self.tour = Tour::Idle;
        }
        let extent = ViewportSurface::extent(self.viewport.as_ref());
        let step = if self.console.ui.paused || !window.is_window_active() {
            0.
        } else {
            dt
        };
        let automatic = self.tour.is_automatic();
        let tour_finished = match self
            .tour
            .advance(&mut self.engine, window, extent, step, now)
        {
            Ok(finished) => finished,
            Err(error) => {
                eprintln!("Viewport tour failed: {error:#}");
                cx.quit();
                return false;
            }
        };
        if let Some(extent) = extent
            && let Err(e) = self.engine.tick(step, extent)
        {
            if automatic {
                eprintln!("Viewport tour tick failed: {e:#}");
                cx.quit();
                return false;
            }
            self.message = format!("{e:#}");
            ui_dirty = true;
        }
        let mut received_frame = false;
        while let Some(frame) = self.engine.take_frame() {
            match frame {
                Ok(mut f) => {
                    if let Some(recording) = self.console.recording.as_mut()
                        && let Err(error) = recording.offer(&mut f)
                    {
                        if let Some(failed) = self.console.recording.take() {
                            failed.abort();
                        }
                        self.engine.capture_viewport = false;
                        self.message = format!("Recording stopped: {error:#}");
                        ui_dirty = true;
                    }
                    if self.benchmark.as_mut().is_some_and(|b| b.observe(&f)) {
                        if let Some(recording) = self.console.recording.take() {
                            let dropped = recording.dropped();
                            match recording.finish() {
                                Ok(()) => println!("LIVE_RECORDING dropped_samples={dropped}"),
                                Err(error) => eprintln!("Benchmark recording failed: {error:#}"),
                            }
                        }
                        cx.quit();
                        return false;
                    }
                    self.telemetry.observe(f);
                    received_frame = true;
                }
                Err(e) => {
                    if self.benchmark.is_some() || automatic {
                        eprintln!("Viewport failed: {e}");
                        cx.quit();
                        return false;
                    }
                    self.message = e;
                    ui_dirty = true;
                }
            }
        }
        if received_frame {
            if self.console.ui.show_hud
                && let Some(mut metrics) = self.telemetry.maybe_hud_metrics(now)
                && let Some(hud) = &self.hud
            {
                let pm = self.engine.physics_metrics();
                let um = self.engine.uaf_metrics();
                let st = pm.streaming;
                let phys_tag = if pm.async_mode {
                    if st.native_solver { "Chaos" } else { "Async" }
                } else {
                    "Lock"
                };
                let stream_str = if st.native_solver {
                    format!(
                        " · {}c {}d({}z)",
                        st.resident_cells, st.dynamic_bodies, st.sleeping_bodies
                    )
                } else {
                    String::new()
                };
                let g_str = self
                    .engine
                    .movement
                    .target(&self.engine.world)
                    .and_then(|id| self.engine.physics_snapshot().actor(id))
                    .map(|a| format!(" · {:.2}g", a.gravity_scale))
                    .unwrap_or_default();
                metrics.sim_summary = if um.actors_evaluated > 0 {
                    format!(
                        "Phys {phys_tag} {:.0}Hz {:.2}ms{stream_str} · UAF {:.2}/{:.2}ms ({}){g_str}",
                        pm.actual_hz,
                        pm.step_us as f64 / 1000.0,
                        um.main_submit_us as f64 / 1000.0,
                        um.worker_eval_us as f64 / 1000.0,
                        um.actors_evaluated,
                    )
                } else {
                    format!(
                        "Phys {phys_tag} {:.0}Hz {:.2}ms{stream_str}{g_str}",
                        pm.actual_hz,
                        pm.step_us as f64 / 1000.0,
                    )
                };
                hud.update(cx, |hud, cx| hud.update(metrics, cx));
            }
            let inspector_open = self.console.ui.show_graph;
            let details_source = &self.scene_inspector;
            let world = &self.engine.world;
            let target = self.engine.movement.target(world);
            if self
                .telemetry
                .maybe_refresh_display(now, inspector_open, || {
                    details_source.details(world, target).unwrap_or_default()
                })
            {
                if let Some(sel) = self.inspector.selected_pass
                    && sel >= self.telemetry.display.passes.len()
                {
                    self.inspector.selected_pass = None;
                }
                ui_dirty = true;
            }
        }
        if tour_finished {
            let (tick, snapshot) = self.engine.frame_ids();
            println!("LIVE_TOUR_END tick={tick} snapshot={snapshot}");
            cx.quit();
            return false;
        }
        if ui_dirty {
            cx.notify();
        }
        true
    }

    fn render_header(&self, has_controls: bool, cx: &mut Context<Self>) -> Div {
        let d = &self.telemetry.display;
        let fps_accent = theme::fps_color(d.fps);
        let mut stats = div()
            .flex()
            .items_center()
            .gap_2()
            .child(theme::header_metric(
                "FPS",
                if d.fps > 0. {
                    format!("{:.0} · {:.1}ms", d.fps, d.frame_ms)
                } else {
                    "—".into()
                },
                fps_accent,
            ))
            .child(theme::header_metric(
                "GPU",
                if d.gpu_ms > 0. {
                    format!("{:.1}ms", d.gpu_ms)
                } else {
                    "—".into()
                },
                theme::ACCENT_BLUE,
            ));
        if !self.console.ui.show_hud && d.extent[0] > 0 {
            stats = stats.child(theme::header_metric(
                "RES",
                format!("{}×{}", d.extent[0], d.extent[1]),
                0xcbd5e1,
            ));
        }

        let mut tools = div()
            .flex()
            .items_center()
            .gap_2()
            .child(
                theme::toolbar_button(
                    "pause",
                    if self.console.ui.paused {
                        "▶ Resume"
                    } else {
                        "❚❚ Pause"
                    },
                    self.console.ui.paused,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.console.toggle_pause(&mut this.engine);
                    cx.notify();
                })),
            )
            .child(
                theme::toolbar_button(
                    "camera-mode",
                    match self.engine.camera_control.mode {
                        render_lab::render::CameraMode::Orbit => "Orbit",
                        render_lab::render::CameraMode::FreeFly => "Free Fly",
                    },
                    self.engine.camera_control.mode == render_lab::render::CameraMode::FreeFly,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.engine.camera_control.toggle_mode();
                    cx.notify();
                })),
            );
        if has_controls {
            tools = tools.child(
                theme::toolbar_button("scene-controls-toggle", "Scene", self.show_scene_controls)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.show_scene_controls = !this.show_scene_controls;
                        cx.notify();
                    })),
            );
        }
        tools = tools
            .child(
                theme::toolbar_button("hud-toggle", "HUD", self.console.ui.show_hud).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.console.ui.show_hud = !this.console.ui.show_hud;
                        cx.notify();
                    }),
                ),
            )
            .child(
                theme::toolbar_button("rdg-toggle", "Inspector", self.console.ui.show_graph)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.console.ui.show_graph = !this.console.ui.show_graph;
                        render_lab::rhi::set_detailed_reports(this.console.ui.show_graph);
                        if this.console.ui.show_graph {
                            let details = this.query_scene_details();
                            this.telemetry
                                .capture_inspector_snapshot(Instant::now(), details);
                        }
                        cx.notify();
                    })),
            )
            .child(
                theme::toolbar_button("shortcuts-toggle", "?", self.show_shortcuts).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.show_shortcuts = !this.show_shortcuts;
                        cx.notify();
                    }),
                ),
            );

        div()
            .px_4()
            .py(px(8.))
            .flex()
            .items_center()
            .justify_between()
            .gap_4()
            .bg(rgb(theme::BG_HEADER))
            .border_b_1()
            .border_color(rgb(theme::BORDER_SUBTLE))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_4()
                    .min_w_0()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0xf0f7ff))
                            .child("Render Lab"),
                    )
                    .child(stats),
            )
            .child(tools)
    }

    fn render_scene_bar(
        &self,
        controls: Vec<ControlGroup>,
        visualize: bool,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut bar = div().flex().items_center().flex_wrap().gap_3();
        let mut control_index = 0usize;
        if self.show_scene_controls {
            for group in controls {
                let mut group_row = div().flex().items_center().gap(px(6.)).child(
                    div()
                        .text_color(rgb(theme::TEXT_MUTED))
                        .font_weight(FontWeight::MEDIUM)
                        .child(group.label),
                );
                for (label, command, selected) in group.buttons {
                    let index = control_index;
                    control_index += 1;
                    group_row = group_row.child(
                        div()
                            .id(("scene-control", index))
                            .cursor_pointer()
                            .rounded_sm()
                            .border_1()
                            .border_color(rgb(if selected {
                                theme::BORDER_ACCENT
                            } else {
                                theme::BORDER_CARD
                            }))
                            .px(px(8.))
                            .py(px(3.))
                            .bg(rgb(if selected { 0x1e3b52 } else { 0x162130 }))
                            .text_color(rgb(if selected {
                                0xe6f4ff
                            } else {
                                theme::TEXT_SECONDARY
                            }))
                            .hover(|s| s.bg(rgb(0x23384f)))
                            .child(label)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.message = this
                                    .console
                                    .execute_async(
                                        &mut this.engine,
                                        &this.telemetry.latest.passes,
                                        &command,
                                    )
                                    .unwrap_or_else(|e| format!("{e:#}"));
                                cx.notify();
                            })),
                    );
                }
                bar = bar.child(group_row);
            }
        }
        if visualize {
            let mut lod_row = div().flex().items_center().gap_1();
            for (i, &color) in render_lab::render::clusters::LOD_COLORS.iter().enumerate() {
                let name = if i == 9 {
                    "L9+".to_owned()
                } else {
                    format!("L{i}")
                };
                if self
                    .telemetry
                    .display
                    .counters
                    .get(name.as_str())
                    .copied()
                    .unwrap_or(0)
                    > 0
                {
                    lod_row = lod_row.child(theme::pill(name, 0x162130, color));
                }
            }
            bar = bar.child(lod_row);
        }
        div()
            .px_4()
            .py(px(6.))
            .bg(rgb(theme::BG_SUBBAR))
            .border_b_1()
            .border_color(rgb(theme::BORDER_SUBTLE))
            .text_xs()
            .child(bar)
    }

    fn render_shortcuts_bar(&self) -> Div {
        let mut bar = div()
            .px_4()
            .py(px(6.))
            .flex()
            .items_center()
            .flex_wrap()
            .gap_4()
            .text_xs()
            .bg(rgb(theme::BG_SUBBAR))
            .border_t_1()
            .border_color(rgb(theme::BORDER_SUBTLE));
        if self.engine.camera_route.is_some() {
            bar = bar.child(theme::keycap("R", "Route"));
        }
        if self.keyboard_motion {
            bar = bar.child(theme::keycap("IJKL", "Character"));
        }
        bar.child(theme::keycap("Tab", "Orbit / Fly"))
            .child(theme::keycap("WASD / QE", "Move (Shift / Ctrl)"))
            .child(theme::keycap("Wheel", "Zoom / Speed"))
            .child(theme::keycap("RMB / MMB", "Rotate / Pan"))
            .when(
                !self.keyboard_motion && self.engine.camera_route.is_none(),
                |d| d.child(theme::keycap("F", "Fit")),
            )
            .child(theme::keycap("/", "Console (↑↓ History)"))
            .child(theme::keycap("F1", "Hide Shortcuts"))
    }
}

impl Render for Studio {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let key = render_lab::render::clusters::VISUALIZE;
        let entities = &self.engine.world.entities;
        let visualize = entities.component_owners(key).iter().any(|&id| {
            self.engine
                .world
                .raw_component(id, key)
                .and_then(|v| v.as_bool())
                == Some(true)
        });
        let controls = self.scene_inspector.controls(&self.engine.world);
        let has_controls = !controls.is_empty();
        let show_subbar = visualize || (has_controls && self.show_scene_controls);

        let viewport = self.viewport.clone().element(
            self.command.is_none().then_some(&self.navigation),
            self.console.ui.show_hud,
        );

        let console_bar = div()
            .px_4()
            .py(px(7.))
            .flex()
            .items_center()
            .justify_between()
            .gap_4()
            .text_xs()
            .bg(rgb(theme::BG_CONSOLE))
            .border_t_1()
            .border_color(rgb(theme::BORDER_SUBTLE))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .when(self.command.is_some(), |d| d.font_family(theme::MONO_FONT))
                    .text_color(rgb(if self.command.is_some() {
                        0x7dd3fc
                    } else {
                        0xb5c9dd
                    }))
                    .child(
                        self.command
                            .as_ref()
                            .map(|s| format!("❯ {s}▏"))
                            .unwrap_or_else(|| self.message.clone()),
                    ),
            )
            .child(
                div()
                    .text_color(rgb(theme::TEXT_MUTED))
                    .child("/ Console · F1 Shortcuts"),
            );

        div()
            .size_full()
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::key))
            .on_key_up(cx.listener(|this, event: &KeyUpEvent, _, _| {
                this.navigation.key(&event.keystroke, false);
            }))
            .on_modifiers_changed(cx.listener(|this, event: &ModifiersChangedEvent, _, _| {
                this.navigation.set_modifiers(event.modifiers);
            }))
            .bg(rgb(theme::BG_ROOT))
            .text_color(rgb(theme::TEXT_PRIMARY))
            .flex()
            .flex_col()
            .font_family(theme::UI_FONT)
            .child(self.render_header(has_controls, cx))
            .when(show_subbar, |root| {
                root.child(self.render_scene_bar(controls, visualize, cx))
            })
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(viewport)
                    .when(self.console.ui.show_graph, |d| {
                        d.child(self.inspector_drawer(cx))
                    }),
            )
            .when(self.show_shortcuts, |root| {
                root.child(self.render_shortcuts_bar())
            })
            .child(console_bar)
    }
}

pub fn run(
    mut engine: Engine,
    console: Console,
    scene_inspector: Box<dyn SceneInspector>,
    mode: WindowMode,
) {
    let (benchmark, tour) = match mode {
        WindowMode::Interactive => (None, Tour::Idle),
        WindowMode::Benchmark(frames) => (Some(benchmark::Benchmark::new(frames)), Tour::Idle),
        WindowMode::Tour { viewport } => (
            None,
            Tour::Waiting {
                viewport,
                resize_started: None,
            },
        ),
    };
    engine.set_ordered_completions(benchmark.is_some());
    engine.set_substep_interpolation(benchmark.is_none());
    if benchmark.is_none() {
        let _ = engine.set_threading_mode(render_lab::engine::SimulationThreadingMode::Async);
    }
    Application::new().run(move |cx| {
        let bounds = Bounds::centered(None, size(px(1440.), px(860.)), cx);
        let studio = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: Some(TitlebarOptions {
                        title: Some("Render Lab".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                move |window, cx| {
                    cx.new(move |cx| {
                        let focus = cx.focus_handle();
                        focus.focus(window);
                        cx.observe_window_activation(window, |studio: &mut Studio, window, _| {
                            if !window.is_window_active() {
                                studio.navigation.clear();
                            }
                        })
                        .detach();
                        let viewport = viewport::create(window).expect("create Vulkan viewport");
                        let closing = viewport.clone();
                        window.on_window_should_close(cx, move |_, _| {
                            ViewportSurface::detach_overlay(closing.as_ref());
                            true
                        });
                        unsafe {
                            engine.set_viewport_handle(ViewportSurface::window_handle(
                                viewport.as_ref(),
                            ));
                        }
                        let last_world_epoch = engine.world_epoch;
                        let last_region_origin = engine.world.region_origin;
                        Studio::schedule_frame(cx.entity().downgrade(), window);
                        Studio {
                            engine,
                            last_world_epoch,
                            last_region_origin,
                            focus,
                            previous: Instant::now(),
                            navigation: Default::default(),
                            tour,
                            motion_keys: [0; 2],
                            motion_anchor: None,
                            keyboard_motion: false,
                            benchmark,
                            viewport,
                            hud: None,
                            telemetry: TelemetryState::default(),
                            command: None,
                            command_history: Vec::new(),
                            history_cursor: None,
                            message: "Ready · Press / for console or open Inspector".into(),
                            console,
                            scene_inspector,
                            inspector: inspector::InspectorState::default(),
                            show_shortcuts: false,
                            show_scene_controls: true,
                        }
                    })
                },
            )
            .unwrap();
        cx.on_window_closed(move |cx| {
            if !cx
                .windows()
                .iter()
                .any(|window| window.window_id() == studio.window_id())
            {
                cx.quit();
            }
        })
        .detach();
        let viewport = studio
            .update(cx, |studio, _, _| studio.viewport.clone())
            .unwrap();
        let overlay = hud::open(viewport.as_ref(), cx);
        cx.on_app_quit(move |_| {
            viewport.detach_overlay();
            std::future::ready(())
        })
        .detach();
        let _ = studio.update(cx, move |studio, _, cx| {
            match overlay {
                Ok(overlay) => studio.hud = Some(overlay),
                Err(error) => studio.message = format!("HUD unavailable: {error:#}"),
            }
            cx.notify();
        });
        cx.activate(true);
    });
}

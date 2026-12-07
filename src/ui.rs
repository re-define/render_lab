mod benchmark;
mod hud;
mod input;
mod inspector;
mod tour;
mod viewport;
use crate::cli::WindowMode;
use gpui::{prelude::*, *};
use render_lab::{
    console::Console,
    engine::Engine,
    rdg::Queue,
    rhi::{FrameMemory, FrameProfile, PassReport, ResourceReport},
    scene::{Id, World},
};
use std::{collections::VecDeque, rc::Rc, sync::Arc, time::Instant};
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

const HISTORY_LEN: usize = 72;

struct FrameRateTracker {
    last_completed: Option<Instant>,
    frame_ms: VecDeque<f32>,
    gpu_ms: VecDeque<f32>,
}

impl Default for FrameRateTracker {
    fn default() -> Self {
        Self {
            last_completed: None,
            frame_ms: VecDeque::with_capacity(HISTORY_LEN),
            gpu_ms: VecDeque::with_capacity(HISTORY_LEN),
        }
    }
}

impl FrameRateTracker {
    fn record(&mut self, completed: Instant, gpu_ms: f64) {
        if let Some(prev) = self.last_completed {
            let ms = (completed.saturating_duration_since(prev).as_secs_f64() * 1000.)
                .clamp(0.1, 250.) as f32;
            if self.frame_ms.len() == HISTORY_LEN {
                self.frame_ms.pop_front();
            }
            self.frame_ms.push_back(ms);
        }
        self.last_completed = Some(completed);
        if self.gpu_ms.len() == HISTORY_LEN {
            self.gpu_ms.pop_front();
        }
        self.gpu_ms.push_back(gpu_ms.clamp(0., 250.) as f32);
    }

    fn summary(&self) -> (f64, f64, f64) {
        if self.frame_ms.is_empty() {
            return (0., 0., 0.);
        }
        let sum: f64 = self.frame_ms.iter().map(|&v| f64::from(v)).sum();
        let avg_ms = sum / self.frame_ms.len() as f64;
        let fps = if avg_ms > 0. { 1000. / avg_ms } else { 0. };
        let mut sorted: Vec<f32> = self.frame_ms.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        let p99_idx = ((sorted.len() as f64 * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        let p99_ms = f64::from(sorted[p99_idx]).max(0.1);
        let fps_1pct = 1000. / p99_ms;
        (fps, fps_1pct, avg_ms)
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
    motion_anchor: Option<(render_lab::scene::Id, glam::Vec3)>,
    keyboard_motion: bool,
    benchmark: Option<benchmark::Benchmark>,
    viewport: Rc<dyn viewport::ViewportSurface>,
    counters: render_lab::rhi::FrameCounters,
    passes: Vec<PassReport>,
    resources: Vec<ResourceReport>,
    memory: FrameMemory,
    extent: [u32; 2],
    gpu: String,
    hud: Option<Entity<hud::Hud>>,
    hud_updated: Option<Instant>,
    tracker: FrameRateTracker,
    profile: FrameProfile,
    command: Option<String>,
    message: String,
    console: Console,
    scene_inspector: Box<dyn SceneInspector>,
    inspector: inspector::InspectorState,
}

fn queue_color(queue: Queue) -> u32 {
    match queue {
        Queue::Graphics => 0x58c4f6,
        Queue::Compute => 0xb28dff,
        Queue::Transfer => 0xf5b963,
    }
}

fn toolbar_button(id: &'static str, label: &'static str, active: bool) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .rounded_md()
        .border_1()
        .border_color(rgb(if active { 0x38bdf8 } else { 0x263549 }))
        .px_3()
        .py(px(4.))
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .bg(rgb(if active { 0x1b3b52 } else { 0x182231 }))
        .text_color(rgb(if active { 0xe6f4ff } else { 0xb5c8db }))
        .hover(|style| style.bg(rgb(0x243a52)))
        .child(label)
}

fn header_metric(label: &'static str, value: String, accent: u32) -> Div {
    div()
        .flex()
        .items_center()
        .gap_1()
        .px_2()
        .py(px(3.))
        .rounded_md()
        .bg(rgb(0x131c29))
        .border_1()
        .border_color(rgb(0x213044))
        .text_xs()
        .child(div().text_color(rgb(0x7c93aa)).child(label))
        .child(
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(accent))
                .child(value),
        )
}

fn keycap(key: &'static str, desc: &'static str) -> Div {
    div()
        .flex()
        .items_center()
        .gap_1()
        .child(
            div()
                .px(px(5.))
                .py(px(1.))
                .rounded_sm()
                .bg(rgb(0x1b2738))
                .border_1()
                .border_color(rgb(0x2e4159))
                .text_color(rgb(0xd8e8f8))
                .child(key),
        )
        .child(div().text_color(rgb(0x889fb6)).child(desc))
}

impl Studio {
    fn control_motion(&mut self, dt: f32) -> bool {
        let Some(id) = self.engine.movement.target(&self.engine.world) else {
            self.motion_keys = [0; 2];
            self.motion_anchor = None;
            return false;
        };
        let root = self.engine.world.entities[&id].local.w_axis.truncate();
        let keys = self.navigation.motion_keys();
        let new_actor = self.motion_anchor.is_none_or(|(old, _)| old != id);
        let follows = self.engine.camera_control.mode == render_lab::render::CameraMode::Orbit
            && self.engine.movement.camera_follows(&self.engine.world, id);
        let followed = self.motion_anchor.map_or(root, |(old, previous)| {
            if old != id || !follows {
                return root;
            }
            let delta = (root - previous) * (1. - (-5. * dt).exp());
            self.engine.camera.target += delta;
            previous + delta
        });
        self.motion_anchor = Some((id, followed));
        // An idle keyboard leaves a restored or scripted analog command in control.
        if (keys != self.motion_keys || (new_actor && keys != [0; 2]))
            && let Err(e) = self.engine.movement.apply_in_camera(
                Arc::make_mut(&mut self.engine.world),
                id,
                render_lab::engine::MoveIntent {
                    side: keys[0],
                    forward: keys[1],
                },
                self.engine.camera.yaw,
            )
        {
            self.message = format!("{e:#}");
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
                    self.motion_anchor = None;
                    self.message = self
                        .console
                        .execute_async(&mut self.engine, &self.passes, &text)
                        .unwrap_or_else(|e| format!("{e:#}"));
                }
                "escape" => self.command = None,
                "backspace" => {
                    line.pop();
                }
                "space" => line.push(' '),
                _ => {
                    if let Some(c) = &k.key_char {
                        line.push_str(c)
                    }
                }
            }
        } else {
            match k.key.as_str() {
                "/" | "enter" if !event.is_held => {
                    self.navigation.clear();
                    self.command = Some(String::new());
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
                    let _ = self.console.execute(&mut self.engine, &self.passes, "fit");
                }
                _ => self.navigation.key(k, true),
            }
        }
        cx.notify();
    }
    fn schedule_frame(entity: WeakEntity<Self>, window: &mut Window) {
        // Note: gpui 0.2.2's `window.request_animation_frame()` calls `current_view().unwrap()`,
        // which panics outside `Render::render` / `prepaint` / `paint`. GPUI's VSync frame loop
        // already drains `on_next_frame` callbacks each frame, and `step_frame` calls `cx.notify()`
        // whenever UI state or a newly retired GPU frame requires a redraw.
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
        let manual =
            self.navigation
                .advance(&mut self.engine.camera_control, &mut self.engine.camera, dt);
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
                    let gpu_ms = f
                        .profile
                        .gpu_span_ms
                        .unwrap_or_else(|| f.passes.iter().map(|p| p.ms).sum());
                    self.tracker.record(f.completed, gpu_ms);
                    if self.console.ui.show_hud
                        && self
                            .hud_updated
                            .is_none_or(|previous| now.duration_since(previous).as_millis() >= 100)
                        && let Some(hud) = &self.hud
                    {
                        let temporal = f.profile.post_state.label();
                        let (fps, fps_1pct, frame_ms) = self.tracker.summary();
                        let cpu_ms = f.profile.cpu_total_ms();
                        let used = f.memory.managed.driver_heap_usage_bytes;
                        let budget = f.memory.managed.driver_heap_budget_bytes;
                        let vram_used_mib = if used > 0 {
                            used as f64 / (1024. * 1024.)
                        } else {
                            f.memory.device_local_bytes as f64 / (1024. * 1024.)
                        };
                        let vram_budget_mib = budget as f64 / (1024. * 1024.);
                        let vram_pct = if budget > 0 {
                            used as f64 / budget as f64 * 100.
                        } else {
                            0.
                        };
                        let metrics = hud::HudMetrics {
                            fps,
                            fps_1pct,
                            frame_ms,
                            gpu_ms,
                            cpu_ms,
                            extent: f.extent,
                            mode: f.presentation.clone().unwrap_or_else(|| "Offscreen".into()),
                            temporal,
                            vram_used_mib,
                            vram_budget_mib,
                            vram_pct,
                            passes: f.passes.len(),
                            resources: f.profile.resource_count,
                            template_hit: f.profile.rdg_template_hit,
                            history_frame_ms: self.tracker.frame_ms.iter().copied().collect(),
                            history_gpu_ms: self.tracker.gpu_ms.iter().copied().collect(),
                        };
                        hud.update(cx, |hud, cx| hud.update(metrics, cx));
                        self.hud_updated = Some(now);
                    }
                    self.counters = f.counters;
                    self.passes = f.passes;
                    self.resources = f.resources;
                    self.memory = f.memory;
                    self.extent = f.extent;
                    self.gpu = f.gpu;
                    self.profile = f.profile;
                    if self.inspector.selected_pass >= self.passes.len() && !self.passes.is_empty()
                    {
                        self.inspector.selected_pass = 0;
                    }
                    ui_dirty = true;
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
}

impl Render for Studio {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let keyboard_motion = self.keyboard_motion;
        let key = render_lab::render::clusters::VISUALIZE;
        let entities = &self.engine.world.entities;
        let visualize = entities.component_owners(key).iter().any(|&id| {
            self.engine
                .world
                .raw_component(id, key)
                .and_then(|v| v.as_bool())
                == Some(true)
        });
        let mut legend = div().flex().items_center().gap_2();
        let controls = self.scene_inspector.controls(&self.engine.world);
        let has_controls = !controls.is_empty();
        let mut control_index = 0usize;
        for group in controls {
            legend = legend.child(
                div()
                    .text_color(rgb(0x88a0b8))
                    .font_weight(FontWeight::MEDIUM)
                    .child(group.label),
            );
            for (label, command, selected) in group.buttons {
                let index = control_index;
                control_index += 1;
                legend = legend.child(
                    div()
                        .id(("scene-control", index))
                        .cursor_pointer()
                        .rounded_sm()
                        .border_1()
                        .border_color(rgb(if selected { 0x38bdf8 } else { 0x263549 }))
                        .px_2()
                        .py(px(2.))
                        .bg(rgb(if selected { 0x1e3b52 } else { 0x182332 }))
                        .text_color(rgb(if selected { 0xe6f4ff } else { 0xb5c8db }))
                        .hover(|s| s.bg(rgb(0x253c54)))
                        .child(label)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.message = this
                                .console
                                .execute_async(&mut this.engine, &this.passes, &command)
                                .unwrap_or_else(|e| format!("{e:#}"));
                            cx.notify();
                        })),
                );
            }
        }
        if visualize {
            for (i, &color) in render_lab::render::clusters::LOD_COLORS.iter().enumerate() {
                let name = if i == 9 {
                    "L9+".to_owned()
                } else {
                    format!("L{i}")
                };
                if self.counters.get(name.as_str()).copied().unwrap_or(0) > 0 {
                    legend = legend.child(
                        div()
                            .px(px(5.))
                            .py(px(1.))
                            .rounded_sm()
                            .bg(rgb(0x162130))
                            .text_color(rgb(color))
                            .child(name),
                    );
                }
            }
        }

        let (fps, _, frame_ms) = self.tracker.summary();
        let gpu_ms = self
            .profile
            .gpu_span_ms
            .unwrap_or_else(|| self.passes.iter().map(|p| p.ms).sum());
        let fps_accent = if fps >= 58. {
            0x4ade80
        } else if fps >= 30. {
            0xfbbf24
        } else {
            0xf87171
        };

        let header_stats = div()
            .flex()
            .items_center()
            .gap_1()
            .child(header_metric(
                "FPS",
                if fps > 0. {
                    format!("{fps:.1} ({frame_ms:.1}ms)")
                } else {
                    "—".into()
                },
                fps_accent,
            ))
            .child(header_metric("GPU", format!("{gpu_ms:.2}ms"), 0x58c4f6))
            .child(header_metric(
                "RDG",
                format!("{}p · {}r", self.passes.len(), self.resources.len()),
                0xb28dff,
            ))
            .when(self.extent[0] > 0, |d| {
                d.child(header_metric(
                    "RES",
                    format!("{}×{}", self.extent[0], self.extent[1]),
                    0xcbd5e1,
                ))
            });

        let tools = div()
            .flex()
            .gap_1()
            .items_center()
            .child(
                toolbar_button(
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
                toolbar_button(
                    "camera-mode",
                    match self.engine.camera_control.mode {
                        render_lab::render::CameraMode::Orbit => "Orbit",
                        render_lab::render::CameraMode::FreeFly => "Free fly",
                    },
                    self.engine.camera_control.mode == render_lab::render::CameraMode::FreeFly,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.engine.camera_control.toggle_mode();
                    cx.notify();
                })),
            )
            .child(
                toolbar_button("hud-toggle", "HUD", self.console.ui.show_hud).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.console.ui.show_hud = !this.console.ui.show_hud;
                        cx.notify();
                    }),
                ),
            )
            .child(
                toolbar_button("rdg-toggle", "Inspector", self.console.ui.show_graph).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.console.ui.show_graph = !this.console.ui.show_graph;
                        render_lab::rhi::set_detailed_reports(this.console.ui.show_graph);
                        cx.notify();
                    }),
                ),
            );

        let viewport = self.viewport.clone().element(
            self.command.is_none().then_some(&self.navigation),
            self.console.ui.show_hud,
        );

        let mut footer_keys = div()
            .px_3()
            .py(px(4.))
            .flex()
            .items_center()
            .flex_wrap()
            .gap_3()
            .text_xs()
            .bg(rgb(0x111925))
            .border_t_1()
            .border_color(rgb(0x1d2a3c));

        if self.engine.camera_route.is_some() {
            footer_keys = footer_keys.child(keycap("R", "Route"));
        }
        if keyboard_motion {
            footer_keys = footer_keys.child(keycap("IJKL", "Character"));
        }
        footer_keys = footer_keys
            .child(keycap("Tab", "Orbit / Fly"))
            .child(keycap("WASD / QE", "Move (Shift / Ctrl)"))
            .child(keycap("Wheel", "Zoom / Speed"))
            .child(keycap("RMB / MMB", "Rotate / Pan"))
            .when(
                !keyboard_motion && self.engine.camera_route.is_none(),
                |d| d.child(keycap("F", "Fit")),
            )
            .child(keycap("/", "Console"));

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
            .bg(rgb(0x0d141e))
            .text_color(rgb(0xe5edf5))
            .flex()
            .flex_col()
            .font_family("Segoe UI")
            .child(
                div()
                    .px_3()
                    .py_2()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .bg(rgb(0x111a27))
                    .border_b_1()
                    .border_color(rgb(0x1f2e42))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .min_w_0()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(0xf0f7ff))
                                            .child("Render Lab"),
                                    )
                                    .child(
                                        div()
                                            .truncate()
                                            .text_xs()
                                            .text_color(rgb(0x7e96ae))
                                            .child(self.gpu.clone()),
                                    ),
                            )
                            .child(header_stats),
                    )
                    .child(tools),
            )
            .when(visualize || has_controls, |root| {
                root.child(
                    div()
                        .px_3()
                        .py(px(4.))
                        .bg(rgb(0x131d2b))
                        .border_b_1()
                        .border_color(rgb(0x1d2b3e))
                        .text_xs()
                        .child(legend.flex_wrap()),
                )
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
            .child(footer_keys)
            .child(
                div()
                    .px_3()
                    .py(px(6.))
                    .text_xs()
                    .bg(rgb(0x090f17))
                    .border_t_1()
                    .border_color(rgb(0x182334))
                    .text_color(rgb(if self.command.is_some() {
                        0x7dd3fc
                    } else {
                        0xaec3d8
                    }))
                    .child(
                        self.command
                            .as_ref()
                            .map(|s| format!("❯ {s}▏"))
                            .unwrap_or_else(|| self.message.clone()),
                    ),
            )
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
    Application::new().run(move |cx| {
        let bounds = Bounds::centered(None, size(px(1400.), px(840.)), cx);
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
                            counters: Default::default(),
                            passes: vec![],
                            resources: vec![],
                            memory: FrameMemory::default(),
                            extent: [0, 0],
                            gpu: String::new(),
                            hud: None,
                            hud_updated: None,
                            tracker: FrameRateTracker::default(),
                            profile: FrameProfile::default(),
                            command: None,
                            message:
                                "Press / for console · Click Inspector for RDG, Passes & Resources"
                                    .into(),
                            console,
                            scene_inspector,
                            inspector: inspector::InspectorState::default(),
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

//! Smoothed, throttled UI telemetry state that keeps live metrics and Inspector panels calm
//! and legible instead of flickering at full GPU frame rate.
use super::{hud::HudMetrics, theme};
use render_lab::rhi::{
    Frame, FrameCounters, FrameMemory, FrameProfile, PassReport, ResourceReport,
};
use std::{
    collections::{HashMap, VecDeque},
    time::{Duration, Instant},
};

pub(super) const HISTORY_LEN: usize = 72;
/// Header and HUD numeric refresh cadence (~2.8 Hz): responsive without jitter.
pub(super) const HEADER_HUD_REFRESH: Duration = Duration::from_millis(350);
/// Inspector table/timeline live refresh cadence (2 Hz): easy to scan and click.
pub(super) const INSPECTOR_REFRESH: Duration = Duration::from_millis(500);
const RDG_HIT_WINDOW: usize = 64;
const EMA_ALPHA: f64 = 0.18;

fn ema(current: f64, sample: f64, initialized: bool) -> f64 {
    if !initialized {
        sample
    } else {
        current + EMA_ALPHA * (sample - current)
    }
}

pub(super) struct FrameRateTracker {
    last_completed: Option<Instant>,
    pub(super) frame_ms: VecDeque<f32>,
    pub(super) gpu_ms: VecDeque<f32>,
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
    pub(super) fn record(&mut self, completed: Instant, gpu_ms: f64) {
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

    pub(super) fn summary(&self) -> (f64, f64, f64) {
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

    pub(super) fn clear(&mut self) {
        self.last_completed = None;
        self.frame_ms.clear();
        self.gpu_ms.clear();
    }
}

#[derive(Default)]
struct SmoothedTimings {
    initialized: bool,
    gpu_ms: f64,
    cpu_ms: f64,
    stages: [f64; 10],
    pass_ms: HashMap<String, f64>,
}

impl SmoothedTimings {
    fn reset(&mut self) {
        self.initialized = false;
        self.gpu_ms = 0.;
        self.cpu_ms = 0.;
        self.stages = [0.; 10];
        self.pass_ms.clear();
    }

    fn record(&mut self, gpu_ms: f64, profile: &FrameProfile, passes: &[PassReport]) {
        let init = self.initialized;
        self.gpu_ms = ema(self.gpu_ms, gpu_ms, init);
        self.cpu_ms = ema(self.cpu_ms, profile.cpu_total_ms(), init);
        let raw_stages = [
            gpu_ms,
            profile.main_ms,
            profile.extract_ms,
            profile.build_ms,
            profile.compile_ms,
            profile.preparation.rhi_prepare_ms,
            profile.record_ms,
            profile.acquire_ms,
            profile.submit_ms,
            profile.retire_ms,
        ];
        for (slot, sample) in self.stages.iter_mut().zip(raw_stages) {
            *slot = ema(*slot, sample, init);
        }
        for pass in passes {
            self.pass_ms
                .entry(pass.name.clone())
                .and_modify(|v| *v = ema(*v, pass.ms, true))
                .or_insert(pass.ms);
        }
        if self.pass_ms.len() > passes.len().saturating_mul(2).max(256) {
            self.pass_ms
                .retain(|name, _| passes.iter().any(|p| p.name == *name));
        }
        self.initialized = true;
    }

    fn smoothed_pass_ms(&self, pass: &PassReport) -> f64 {
        self.pass_ms.get(&pass.name).copied().unwrap_or(pass.ms)
    }
}

pub(super) const STAGE_META: [(&str, u32); 10] = [
    ("GPU Span", theme::ACCENT_CYAN),
    ("Main Tick", theme::ACCENT_GREEN),
    ("Extract", 0x34d399),
    ("RDG Build", 0xa78bfa),
    ("RDG Compile", 0xc084fc),
    ("RHI Prepare", theme::ACCENT_WARN),
    ("Record Cmds", 0xf59e0b),
    ("WSI Acquire", 0xfb923c),
    ("Submit", theme::ACCENT_DANGER),
    ("Retire", 0x94a3b8),
];

/// Latest raw frame payload retained for console queries and on-demand inspector capture.
#[derive(Default)]
pub(super) struct LatestFrame {
    pub(super) passes: Vec<PassReport>,
    pub(super) resources: Vec<ResourceReport>,
    pub(super) memory: FrameMemory,
    pub(super) counters: FrameCounters,
    pub(super) profile: FrameProfile,
    pub(super) extent: [u32; 2],
    pub(super) gpu: String,
    pub(super) presentation: String,
    pub(super) frame_seq: u64,
}

/// Stabilized snapshot rendered by Studio header and Inspector tabs.
#[derive(Default)]
pub(super) struct DisplaySnapshot {
    pub(super) fps: f64,
    pub(super) fps_1pct: f64,
    pub(super) frame_ms: f64,
    pub(super) gpu_ms: f64,
    pub(super) cpu_ms: f64,
    pub(super) rdg_hit_pct: f64,
    pub(super) extent: [u32; 2],
    pub(super) gpu: String,
    pub(super) stages: [f64; 10],
    pub(super) passes: Vec<PassReport>,
    pub(super) resources: Vec<ResourceReport>,
    pub(super) memory: FrameMemory,
    pub(super) counters: FrameCounters,
    pub(super) profile: FrameProfile,
    pub(super) scene_details: Vec<String>,
    pub(super) captured_frame: u64,
}

#[derive(Default)]
pub(super) struct TelemetryState {
    pub(super) tracker: FrameRateTracker,
    smoother: SmoothedTimings,
    rdg_hits: VecDeque<bool>,
    pub(super) latest: LatestFrame,
    pub(super) display: DisplaySnapshot,
    pub(super) frozen: bool,
    last_hud_push: Option<Instant>,
    last_header_push: Option<Instant>,
    last_inspector_push: Option<Instant>,
    frame_seq: u64,
}

impl TelemetryState {
    pub(super) fn observe(&mut self, frame: Frame) {
        let gpu_ms = frame
            .profile
            .gpu_span_ms
            .unwrap_or_else(|| frame.passes.iter().map(|p| p.ms).sum());
        self.frame_seq = self.frame_seq.saturating_add(1);
        self.tracker.record(frame.completed, gpu_ms);
        self.smoother.record(gpu_ms, &frame.profile, &frame.passes);
        if self.rdg_hits.len() == RDG_HIT_WINDOW {
            self.rdg_hits.pop_front();
        }
        self.rdg_hits.push_back(frame.profile.rdg_template_hit);

        self.latest.passes = frame.passes;
        self.latest.resources = frame.resources;
        self.latest.memory = frame.memory;
        self.latest.counters = frame.counters;
        self.latest.profile = frame.profile;
        self.latest.extent = frame.extent;
        self.latest.gpu = frame.gpu;
        self.latest.presentation = frame.presentation.unwrap_or_else(|| "Offscreen".to_owned());
        self.latest.frame_seq = self.frame_seq;
    }

    pub(super) fn rdg_hit_pct(&self) -> f64 {
        if self.rdg_hits.is_empty() {
            return 0.;
        }
        let hits = self.rdg_hits.iter().filter(|&&h| h).count();
        hits as f64 / self.rdg_hits.len() as f64 * 100.
    }

    pub(super) fn maybe_hud_metrics(&mut self, now: Instant) -> Option<HudMetrics> {
        if self.frame_seq == 0 {
            return None;
        }
        let extent_changed = self.display.extent != self.latest.extent;
        let due = extent_changed
            || self
                .last_hud_push
                .is_none_or(|prev| now.saturating_duration_since(prev) >= HEADER_HUD_REFRESH);
        if !due {
            return None;
        }
        self.last_hud_push = Some(now);
        let (fps, fps_1pct, frame_ms) = self.tracker.summary();
        let used = self.latest.memory.managed.driver_heap_usage_bytes;
        let budget = self.latest.memory.managed.driver_heap_budget_bytes;
        let vram_used_mib = if used > 0 {
            used as f64 / (1024. * 1024.)
        } else {
            self.latest.memory.device_local_bytes as f64 / (1024. * 1024.)
        };
        let vram_budget_mib = budget as f64 / (1024. * 1024.);
        let vram_pct = if budget > 0 {
            used as f64 / budget as f64 * 100.
        } else {
            0.
        };
        Some(HudMetrics {
            fps,
            fps_1pct,
            frame_ms,
            gpu_ms: self.smoother.gpu_ms,
            cpu_ms: self.smoother.cpu_ms,
            extent: self.latest.extent,
            mode: self.latest.presentation.clone(),
            temporal: self.latest.profile.post_state.label(),
            vram_used_mib,
            vram_budget_mib,
            vram_pct,
            sim_summary: String::new(),
            history_frame_ms: self.tracker.frame_ms.iter().copied().collect(),
            history_gpu_ms: self.tracker.gpu_ms.iter().copied().collect(),
        })
    }

    /// Refresh stabilized header metrics (every 350 ms) and, when open & unfrozen, the full
    /// Inspector snapshot (every 500 ms). Returns `true` only if visible UI actually changed.
    pub(super) fn maybe_refresh_display(
        &mut self,
        now: Instant,
        inspector_open: bool,
        details_fn: impl FnOnce() -> Vec<String>,
    ) -> bool {
        if self.frame_seq == 0 {
            return false;
        }
        let mut dirty = false;
        let extent_changed = self.display.extent != self.latest.extent;
        let header_due = extent_changed
            || self
                .last_header_push
                .is_none_or(|prev| now.saturating_duration_since(prev) >= HEADER_HUD_REFRESH);
        if header_due {
            let (fps, fps_1pct, frame_ms) = self.tracker.summary();
            self.display.fps = fps;
            self.display.fps_1pct = fps_1pct;
            self.display.frame_ms = frame_ms;
            self.display.gpu_ms = self.smoother.gpu_ms;
            self.display.cpu_ms = self.smoother.cpu_ms;
            self.display.rdg_hit_pct = self.rdg_hit_pct();
            self.display.extent = self.latest.extent;
            if self.display.gpu != self.latest.gpu {
                self.display.gpu = self.latest.gpu.clone();
            }
            self.last_header_push = Some(now);
            dirty = true;
        }

        if inspector_open && !self.frozen {
            let inspector_due = self
                .last_inspector_push
                .is_none_or(|prev| now.saturating_duration_since(prev) >= INSPECTOR_REFRESH);
            if inspector_due {
                self.capture_inspector_snapshot(now, details_fn());
                dirty = true;
            }
        }
        dirty
    }

    /// Immediately snapshot the latest frame into the Inspector (used on open or manual Capture).
    pub(super) fn capture_inspector_snapshot(&mut self, now: Instant, scene_details: Vec<String>) {
        if self.frame_seq == 0 {
            return;
        }
        let mut passes = self.latest.passes.clone();
        for pass in &mut passes {
            pass.ms = self.smoother.smoothed_pass_ms(pass);
        }
        self.display.stages = self.smoother.stages;
        self.display.passes = passes;
        self.display.resources = self.latest.resources.clone();
        self.display.memory = self.latest.memory.clone();
        self.display.counters = self.latest.counters.clone();
        self.display.profile = self.latest.profile.clone();
        self.display.gpu_ms = self.smoother.gpu_ms;
        self.display.cpu_ms = self.smoother.cpu_ms;
        self.display.rdg_hit_pct = self.rdg_hit_pct();
        self.display.scene_details = scene_details;
        self.display.captured_frame = self.latest.frame_seq;
        self.last_inspector_push = Some(now);
    }

    pub(super) fn reset_for_world(&mut self) {
        self.tracker.clear();
        self.smoother.reset();
        self.rdg_hits.clear();
        self.frozen = false;
        self.last_hud_push = None;
        self.last_header_push = None;
        self.last_inspector_push = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_frame(completed: Instant, gpu_ms: f64, hit: bool) -> Frame {
        let profile = FrameProfile {
            gpu_span_ms: Some(gpu_ms),
            rdg_template_hit: hit,
            ..Default::default()
        };
        Frame {
            first_profile: std::sync::Arc::new(profile.clone()),
            profile,
            completed,
            sequence: 1,
            pixels: Vec::new(),
            counters: FrameCounters::default(),
            extent: [1280, 720],
            passes: Vec::new(),
            resources: Vec::new(),
            gpu: "RTX Test".into(),
            memory: FrameMemory::default(),
            presentation: Some("Swapchain".into()),
            submissions: 1,
        }
    }

    #[test]
    fn throttling_and_ema_keep_display_calm_between_refresh_intervals() {
        let t0 = Instant::now();
        let mut state = TelemetryState::default();

        state.observe(synthetic_frame(t0, 10.0, true));
        assert!(state.maybe_refresh_display(t0, true, || vec!["ok".into()]));
        assert!((state.display.gpu_ms - 10.0).abs() < 1e-6);

        // 16 ms later: spike to 40 ms must NOT force an immediate UI redraw.
        let t1 = t0 + Duration::from_millis(16);
        state.observe(synthetic_frame(t1, 40.0, false));
        assert!(!state.maybe_refresh_display(t1, true, || unreachable!("should be throttled")));
        assert!((state.display.gpu_ms - 10.0).abs() < 1e-6);

        // After 360 ms: header refreshes with EMA-smoothed value (well below raw 40 ms spike).
        let t2 = t0 + Duration::from_millis(360);
        assert!(state.maybe_refresh_display(t2, true, || vec!["should-wait".into()]));
        assert!(state.display.gpu_ms > 10.0 && state.display.gpu_ms < 20.0);
        // Inspector snapshot is still on the 500 ms cadence.
        assert_eq!(state.display.captured_frame, 1);

        // After 520 ms: Inspector refreshes and rolling hit rate is 50%.
        let t3 = t0 + Duration::from_millis(520);
        assert!(state.maybe_refresh_display(t3, true, || vec!["fresh".into()]));
        assert_eq!(state.display.captured_frame, 2);
        assert_eq!(state.display.scene_details, vec!["fresh"]);
        assert!((state.display.rdg_hit_pct - 50.0).abs() < 1e-6);
    }

    #[test]
    fn freeze_locks_inspector_snapshot_while_header_still_updates() {
        let t0 = Instant::now();
        let mut state = TelemetryState::default();
        state.observe(synthetic_frame(t0, 12.0, true));
        state.maybe_refresh_display(t0, true, || vec!["frame-1".into()]);
        assert_eq!(state.display.captured_frame, 1);

        state.frozen = true;
        let t1 = t0 + Duration::from_secs(1);
        state.observe(synthetic_frame(t1, 24.0, true));
        assert!(state.maybe_refresh_display(t1, true, || unreachable!("frozen")));
        // Header updated calmly, Inspector stayed locked at frame 1.
        assert_eq!(state.display.captured_frame, 1);
        assert_eq!(state.display.scene_details, vec!["frame-1"]);

        // Manual capture grabs frame 2 on demand.
        state.capture_inspector_snapshot(t1, vec!["frame-2".into()]);
        assert_eq!(state.display.captured_frame, 2);
        assert_eq!(state.display.scene_details, vec!["frame-2"]);
    }
}

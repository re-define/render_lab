//! Backend-agnostic RDG execution metadata, atlas residency descriptors, and frame telemetry.
use super::Resource;
use std::{collections::BTreeMap, sync::Weak, time::Instant};

/// Stable identifier for an active render viewport within a world.
/// Supports arbitrary N-view rendering (primary, secondary inspector, reflections, minimaps, etc.).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct ViewId(pub u32);

impl ViewId {
    pub const PRIMARY: Self = Self(0);
    pub const SECONDARY: Self = Self(1);

    #[inline]
    pub const fn is_primary(self) -> bool {
        self.0 == Self::PRIMARY.0
    }
}

/// Each entry identifies the immutable virtual tile occupying one physical rectangle.
#[derive(Clone, Debug)]
pub struct AtlasMapping {
    /// A retired image may release its storage as soon as the streaming owner leaves the scene.
    pub owner: Weak<()>,
    pub generation: u64,
    pub tiles: Vec<Option<u32>>,
}

/// Statistics describing how much scene work was performed while building a frame snapshot.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ExtractionStats {
    pub full_rebuild: bool,
    /// Distinct ECS entity records inspected while extracting this snapshot.
    pub entities_visited: usize,
    pub transforms_updated: usize,
    pub palettes_updated: usize,
    /// Per-actor pose records consumed from the journal since this reader's last snapshot.
    pub pose_blocks_read: usize,
    pub pose_locals_read: usize,
    /// Palette entries actually inspected, including a dense scan when most joints changed.
    pub palette_joints_examined: usize,
    /// Distinct cosmetic actors retaining their last published presentation pose.
    pub held_visual_actors: usize,
    /// Live instance records constructed or changed; deleting a draw retires its slot.
    pub instances_updated: usize,
}

/// Typed post-processing mode carried in [`FrameStamp`] and [`crate::rhi::FrameProfile`]
/// so telemetry and HUD consumers never scrape pass-name strings.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum PostProcessState {
    #[default]
    Off,
    Taa,
    Dlss,
    Dlaa,
}

impl PostProcessState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "AA off",
            Self::Taa => "TAA",
            Self::Dlss => "DLSS Q",
            Self::Dlaa => "DLAA",
        }
    }
}

/// Monotonic CPU timestamps traveling with an admitted frame submission.
#[derive(Default, Clone, Copy)]
pub struct FrameStamp {
    pub tick_id: u64,
    pub snapshot_id: u64,
    pub skipped_ticks: u64,
    pub has_secondary: bool,
    pub post_state: PostProcessState,
    pub generation: u64,
    pub origin: Option<Instant>,
    pub tick_started: Option<Instant>,
    pub snapshot_ready: Option<Instant>,
    pub render_dequeued: Option<Instant>,
    pub plan_ready: Option<Instant>,
}

/// Pipeline warmup counts accumulated prior to frame submission.
#[derive(Clone, Copy, Default, Debug)]
pub struct PipelineWarmup {
    pub created: usize,
    pub elapsed_ms: f64,
}

/// Pure telemetry and resource-classification hints attached to a compiled RDG submission.
#[derive(Default)]
pub struct FrameTelemetry {
    pub skin_pages: Vec<Resource>,
    pub material_atlas: Option<Resource>,
    pub atlas_build: (u64, usize),
    pub region_model_rows: usize,
    pub shadow_proxy_pages: usize,
    pub instance_visits: usize,
    pub build_stages_us: BTreeMap<&'static str, u64>,
    pub build_ms: f64,
    pub main_ms: f64,
    pub extract_ms: f64,
    pub extraction: ExtractionStats,
}

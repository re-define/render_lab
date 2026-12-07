//! Completed-frame data shared with telemetry, capture, and the UI.
use crate::rdg::Queue;
use std::{sync::Arc, time::Instant};

#[derive(Default, Clone, serde::Serialize)]
pub struct AllocationInfo {
    /// Driver-required binding range, excluding other ranges and unassigned block space.
    pub allocated_bytes: u64,
    pub offset: u64,
    pub pooled: bool,
    pub memory_type: u32,
    pub heap_index: u32,
    pub device_local: bool,
}

#[derive(Default, Clone, serde::Serialize)]
pub struct FrameMemory {
    pub managed: super::ManagedMemory,
    /// Logical atlas bytes visible through the descriptor. atlas.allocated_bytes includes growth capacity.
    pub atlas_buffer_bytes: u64,
    pub atlas: Option<AllocationInfo>,
    /// Binding ranges for live RDG resources and the descriptor heap in this frame slot.
    pub device_local_bytes: u64,
    pub nonlocal_bytes: u64,
}

/// CPU-side observations in microseconds on one engine clock. GPU intervals have their own origin.
#[derive(Default, Clone, serde::Serialize)]
pub struct CpuFrameTimes {
    pub tick: u64,
    pub snapshot: u64,
    pub render: u64,
    pub plan: u64,
    pub rhi: u64,
    pub acquire: u64,
    pub submit: u64,
    pub present_return: Option<u64>,
    pub retired: u64,
}
/// Opt-in CPU diagnostics for a frame's large transient buffer bindings, grouped by name.
#[derive(Default, Clone, serde::Serialize)]
pub struct BufferPreparation {
    pub requests: usize,
    pub requested_bytes: u64,
    pub bound_capacity_bytes: u64,
    pub local_bound_bytes: u64,
    pub allocations: usize,
    pub allocated_bytes: u64,
    pub allocation_ms: f64,
    pub size_mismatches: usize,
    pub reuses: usize,
    pub releases: usize,
    pub released_bytes: u64,
    pub release_ms: f64,
    pub uploaded_bytes: u64,
    pub zeroed_bytes: u64,
    pub upload_ms: f64,
    pub descriptor_writes: usize,
    pub descriptor_ms: f64,
    pub vk_create_buffer_ms: f64,
    pub vk_allocate_memory_ms: f64,
    pub vk_bind_buffer_memory_ms: f64,
    pub vk_destroy_buffer_ms: f64,
    pub vk_free_memory_ms: f64,
}

#[derive(Default, Clone, serde::Serialize)]
pub struct FrameProfile {
    pub cpu_times_us: Option<CpuFrameTimes>,
    pub tick_id: u64,
    pub snapshot_id: u64,
    /// Stable viewport identifier for this submission (supports N views per tick).
    pub view_id: crate::rdg::ViewId,
    /// Convenience mirror (`view_id != ViewId::PRIMARY`) kept for telemetry compatibility.
    pub secondary_view: bool,
    /// Typed active temporal/upscaling post-processing mode for this frame.
    pub post_state: crate::rdg::PostProcessState,
    /// Monotonic frame submission ID for this backend, including offscreen frames.
    pub submission_id: u64,
    pub skipped_render_ticks: u64,
    pub history_generation: u64,
    /// Time in the main-to-render channel and from plan completion to RHI preparation.
    pub render_queue_ms: f64,
    pub rhi_queue_ms: f64,
    /// CPU time from simulation tick start to return from vkQueuePresentKHR, when issued.
    pub tick_to_present_request_ms: Option<f64>,
    pub tick_to_completion_ms: Option<f64>,
    pub frames_in_flight: usize,
    pub resident_upload_bytes: u64,
    pub tile_atlas_copy_bytes: u64,
    pub tile_atlas_binding_bytes: u64,
    /// Bytes actually written to the texture atlas in this submission, included in resident uploads.
    pub atlas_upload_bytes: u64,
    pub atlas_revision: u64,
    /// Payload bytes copied into CPU pages when constructing this atlas version, excluding page COW.
    /// Count once per revision, even when the same version serves multiple submissions.
    pub atlas_version_repack_bytes: usize,
    /// Logical temporary buffer payloads served by an earlier physical allocation in this frame.
    pub transient_reuse_bytes: u64,
    /// Payload bytes written through mapped buffers, excluding resident assets and zero padding.
    pub dynamic_upload_bytes: u64,
    pub scene_table_upload_bytes: u64,
    /// Current and previous skin matrix bytes actually copied to mapped GPU pages.
    pub skin_pose_upload_bytes: u64,
    /// CPU visits to instances during geometry routing and packet preparation.
    pub geometry_instance_visits: usize,
    /// Regional model rows packed on the CPU when pages change or their backing compacts.
    pub region_model_rows: usize,
    /// Source proxy pages whose light-space bin membership was recomputed on the CPU.
    pub shadow_proxy_pages: usize,
    pub extraction_full_rebuild: bool,
    pub updated_transforms: usize,
    pub updated_palettes: usize,
    pub pose_blocks_read: usize,
    pub pose_locals_read: usize,
    pub palette_joints_examined: usize,
    pub extracted_entities: usize,
    pub updated_instances: usize,
    pub acceleration_builds: usize,
    pub acceleration_updates: usize,
    pub main_ms: f64,
    pub extract_ms: f64,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub build_stages_us: std::collections::BTreeMap<&'static str, u64>,
    pub build_ms: f64,
    pub compile_ms: f64,
    pub rdg_template_hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rdg_template_miss: Option<serde_json::Value>,
    pub surface_create_ms: f64,
    pub swapchain_recreate_ms: f64,
    #[serde(flatten)]
    pub preparation: ResourcePreparationProfile,
    pub acquire_ms: f64,
    pub record_ms: f64,
    pub submit_ms: f64,
    pub present_ms: f64,
    pub retire_ms: f64,
    /// CPU time accessing the mapped output and copying its pixels into the completed frame.
    /// Zero when the frame does not request output pixels.
    pub output_readback_ms: f64,
    pub rhi_ms: f64,
    pub gpu_span_ms: Option<f64>,
    pub task_workers: usize,
    pub recording_workers: usize,
    pub recording_chunks: usize,
    pub overlapping_recordings: usize,
    pub dependency_edges: usize,
    pub resource_count: usize,
    pub culled_passes: usize,
    pub pipeline_creations: usize,
    pub pipeline_create_ms: f64,
    pub resource_barriers: usize,
    pub barrier_calls: usize,
    pub memory_barriers: usize,
    pub image_barriers: usize,
    pub timeline_waits: usize,
    pub timeline_signals: usize,
    /// Distinct physical queues receiving at least one submission for this frame.
    pub physical_queues: usize,
    /// Number of queues available to the mapping chosen by the execution policy.
    pub physical_queue_limit: usize,
    pub wsi_transitions: usize,
    pub wsi_binary_pairs: usize,
}

impl FrameProfile {
    /// Total CPU wall time across main-thread, render-build, RDG compile, RHI prepare, and record stages.
    pub fn cpu_total_ms(&self) -> f64 {
        self.main_ms
            + self.build_ms
            + self.compile_ms
            + self.preparation.rhi_prepare_ms
            + self.record_ms
    }

    /// Strongly-typed timing & worker metric samples for benchmark aggregation (avoids JSON reflection).
    pub fn timing_samples(&self) -> Vec<(&'static str, f64)> {
        let mut out = vec![
            ("render_queue_ms", self.render_queue_ms),
            ("rhi_queue_ms", self.rhi_queue_ms),
            ("main_ms", self.main_ms),
            ("extract_ms", self.extract_ms),
            ("build_ms", self.build_ms),
            ("compile_ms", self.compile_ms),
            ("surface_create_ms", self.surface_create_ms),
            ("swapchain_recreate_ms", self.swapchain_recreate_ms),
            ("rhi_prepare_ms", self.preparation.rhi_prepare_ms),
            ("rhi_queue_plan_ms", self.preparation.rhi_queue_plan_ms),
            (
                "rhi_transient_plan_ms",
                self.preparation.rhi_transient_plan_ms,
            ),
            ("rhi_resources_ms", self.preparation.rhi_resources_ms),
            ("rhi_slot_setup_ms", self.preparation.rhi_slot_setup_ms),
            ("rhi_materialize_ms", self.preparation.rhi_materialize_ms),
            ("rhi_addresses_ms", self.preparation.rhi_addresses_ms),
            ("rhi_pass_setup_ms", self.preparation.rhi_pass_setup_ms),
            ("acquire_ms", self.acquire_ms),
            ("record_ms", self.record_ms),
            ("submit_ms", self.submit_ms),
            ("present_ms", self.present_ms),
            ("retire_ms", self.retire_ms),
            ("output_readback_ms", self.output_readback_ms),
            ("rhi_ms", self.rhi_ms),
            ("pipeline_create_ms", self.pipeline_create_ms),
            ("recording_workers", self.recording_workers as f64),
            ("overlapping_recordings", self.overlapping_recordings as f64),
        ];
        if let Some(ms) = self.tick_to_present_request_ms {
            out.push(("tick_to_present_request_ms", ms));
        }
        if let Some(ms) = self.tick_to_completion_ms {
            out.push(("tick_to_completion_ms", ms));
        }
        if let Some(ms) = self.gpu_span_ms {
            out.push(("gpu_span_ms", ms));
        }
        out
    }
}
#[derive(Default, Clone, serde::Serialize)]
pub struct ResourcePreparationProfile {
    pub rhi_prepare_ms: f64,
    /// CPU subsets of RHI preparation; exclude GPU execution and command recording.
    pub rhi_queue_plan_ms: f64,
    pub rhi_transient_plan_ms: f64,
    pub rhi_resources_ms: f64,
    pub rhi_slot_setup_ms: f64,
    pub rhi_materialize_ms: f64,
    pub rhi_addresses_ms: f64,
    pub rhi_pass_setup_ms: f64,
    /// Top named resource binding costs, collected only with RENDER_LAB_PROFILE_RESOURCES.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rhi_slow_resources_ms: Vec<(String, f64)>,
    /// Dedicated and aliased transient buffers of at least 1 MiB. Persistent assets and images
    /// are excluded. Timed uploads include host mapping and any zeroed tail bytes.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub rhi_buffer_preparation: std::collections::BTreeMap<String, BufferPreparation>,
}
pub type FrameCounters = Arc<std::collections::BTreeMap<&'static str, u64>>;

pub struct Frame {
    pub first_profile: Arc<FrameProfile>,
    pub profile: FrameProfile,
    pub completed: Instant,
    pub sequence: u64,
    pub pixels: Vec<u8>,
    pub counters: FrameCounters,
    pub extent: [u32; 2],
    pub passes: Vec<PassReport>,
    pub resources: Vec<ResourceReport>,
    pub gpu: String,
    pub memory: FrameMemory,
    pub presentation: Option<String>,
    pub submissions: usize,
}
#[derive(Debug, serde::Serialize)]
pub struct QueueBatch {
    pub queue: usize,
    pub signal: u64,
    /// Timeline points actually waited by vkQueueSubmit2 after wait coalescing.
    pub waits: Vec<(usize, u64)>,
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct PassResourceReport {
    pub id: usize,
    pub name: String,
    pub kind: &'static str,
    pub detail: String,
    pub access: String,
    pub reads: bool,
    pub writes: bool,
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct ResourceReport {
    pub id: usize,
    pub name: String,
    pub kind: &'static str,
    pub backing: &'static str,
    pub detail: String,
    pub bytes: u64,
    pub first_pass: usize,
    pub last_pass: usize,
    pub writers: Vec<usize>,
    pub readers: Vec<usize>,
}
#[derive(Clone)]
pub struct PassReport {
    pub batch: Arc<QueueBatch>,
    /// GPU start and end in milliseconds from this frame's earliest scope.
    pub interval: Option<[f64; 2]>,
    pub phase: crate::rdg::PassPhase,
    pub queue: Queue,
    pub op: &'static str,
    pub name: String,
    /// Indices in Frame::passes, in submission order.
    pub parents: Vec<usize>,
    /// Total RDG resource barriers attached to this pass (always populated even when detailed
    /// inspector barrier strings are omitted).
    pub barrier_count: usize,
    pub barriers: Vec<String>,
    pub resources: Vec<PassResourceReport>,
    pub ms: f64,
}

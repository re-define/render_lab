//! RHI-level compiled frame submission and external streaming residency bindings.
//!
//! This module defines the clean execution contract between `rdg`/`streaming` and `rhi`:
//! `rhi::Backend` executes a [`FrameSubmission`] containing a compiled [`Plan`], external
//! streaming residency descriptors, and pure [`FrameTelemetry`] without depending on `render`.
use crate::{
    rdg::{
        AtlasMapping, FrameStamp, FrameTelemetry, Graph, Op, PipelineWarmup, Plan, Resource,
        Storage, TileCopy,
    },
    streaming::{CopyTicket, FeedbackSink, Lease, PAGE_BYTES, Upload},
};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Deref,
    sync::Arc,
};

struct AtlasUpload {
    mapping: AtlasMapping,
    slots: Vec<usize>,
    regions: std::sync::Weak<[TileCopy]>,
}

/// External streaming pages, staging uploads, feedback sinks, and incremental atlas mappings
/// bound to logical RDG [`Resource`] handles for a single submitted frame.
#[derive(Default)]
pub struct FrameResidency {
    pub(crate) stream_calls: usize,
    pub(crate) stream_reads: usize,
    pub(crate) stream_copies: usize,

    pub(crate) physical_pages: BTreeMap<Resource, Arc<Lease>>,
    pub(crate) upload_sources: BTreeMap<Resource, (Upload, Arc<CopyTicket>)>,
    pub(crate) roots: BTreeSet<Resource>,
    pub(crate) root_bindings: BTreeMap<Resource, (u64, std::sync::Weak<()>)>,
    pub(crate) feedback: BTreeMap<Resource, FeedbackSink>,
    atlases: BTreeMap<Resource, Option<AtlasUpload>>,
}

impl FrameResidency {
    pub fn validate(&self, graph: &Graph) -> Result<()> {
        let buffer_size = |r: Resource| match graph.resources.get(r.0) {
            Some((_, Storage::Buffer { bytes, .. })) => Some(*bytes),
            _ => None,
        };
        for &page in self.physical_pages.keys() {
            ensure!(
                buffer_size(page) == Some(PAGE_BYTES),
                "imported page size differs from its backing"
            );
        }
        for (&src, (upload, _)) in &self.upload_sources {
            ensure!(
                buffer_size(src) == Some(upload.bytes()),
                "upload size differs from its backing"
            );
        }
        Ok(())
    }

    pub fn atlas(
        &self,
        image: Resource,
        regions: &Arc<[TileCopy]>,
    ) -> Option<(&AtlasMapping, &[usize])> {
        let upload = self.atlases.get(&image)?.as_ref()?;
        std::ptr::eq(upload.regions.as_ptr(), Arc::as_ptr(regions))
            .then_some((&upload.mapping, &upload.slots))
    }

    pub fn upload_atlas(
        &mut self,
        graph: &mut Graph,
        name: &str,
        image: Resource,
        tiles: Vec<(usize, TileCopy)>,
        mapping: AtlasMapping,
    ) -> Result<()> {
        let (slots, regions): (Vec<_>, Vec<_>) = tiles.into_iter().unzip();
        ensure!(
            slots
                .iter()
                .all(|&slot| mapping.tiles.get(slot).is_some_and(Option::is_some)),
            "atlas upload references an unmapped tile"
        );
        let spans: Arc<[TileCopy]> = regions.into();
        // Only this exact immutable copy list can reuse the previous slot contents.
        self.atlases
            .entry(image)
            .and_modify(|v| *v = None)
            .or_insert_with(|| {
                Some(AtlasUpload {
                    mapping,
                    slots,
                    regions: Arc::downgrade(&spans),
                })
            });
        graph.pass(
            name,
            Op::UploadAtlas {
                image,
                spans,
                preserve: false,
            },
        );
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn bind_stream_for_test(
        &mut self,
        graph: &mut Graph,
        stream: &mut crate::streaming::Streamer,
        adapter: Option<[u8; 8]>,
    ) -> (u64, Resource, Vec<Option<crate::streaming::Binding>>) {
        use crate::rdg::ImportedBufferCopy;
        use crate::streaming::PageBinding;
        use std::collections::HashMap;
        let mut selection = stream.select(adapter, true, usize::MAX, usize::MAX);
        let mut page_refs: HashMap<(u64, usize), Resource> = HashMap::new();
        let mut physical_page = |residency: &mut Self, graph: &mut Graph, lease: Arc<Lease>| {
            *page_refs.entry(lease.key()).or_insert_with(|| {
                let r = graph.imported_buffer("Stream page", PAGE_BYTES);
                residency.physical_pages.insert(r, lease);
                r
            })
        };
        if !selection.copies.is_empty() {
            let mut copies = Vec::with_capacity(selection.copies.len());
            for (upload, ticket) in selection.copies.drain(..) {
                let dst = physical_page(self, graph, ticket.lease.clone());
                let bytes = upload.bytes();
                let src = graph.upload_source(dst, bytes);
                self.upload_sources.insert(src, (upload, ticket));
                copies.push(ImportedBufferCopy { src, dst, bytes });
            }
            graph.pass("Upload streamed pages", Op::CopyImportedBuffers { copies });
        }
        let mut roots: HashMap<crate::streaming::RootId, Resource> = HashMap::new();
        let bindings = selection
            .bindings
            .iter()
            .map(|b| match b {
                PageBinding::Root { id, owner, data } => *roots.entry(*id).or_insert_with(|| {
                    let r = graph.resident_input("Pinned stream root", data.clone());
                    self.roots.insert(r);
                    self.root_bindings.insert(r, (id.0, Arc::downgrade(owner)));
                    r
                }),
                PageBinding::Page(lease) => physical_page(self, graph, lease.clone()),
            })
            .collect();
        let table = graph.address_table(bindings);
        (selection.generation, table, selection.parts)
    }
}

/// Compiled RDG [`Plan`] plus external residency bindings and execution metadata consumed by [`super::Backend`].
pub struct FrameSubmission {
    pub(crate) residency: FrameResidency,
    pub(crate) stamp: FrameStamp,
    pub(crate) pipeline_warmup: Option<PipelineWarmup>,
    pub(crate) commands: Plan,
    pub(crate) output: Resource,
    pub(crate) capture_output: bool,
    pub(crate) telemetry: FrameTelemetry,
}

impl FrameSubmission {
    /// Construct a submission from a compiled RDG plan and explicit external bindings.
    pub fn new(
        commands: Plan,
        output: Resource,
        capture_output: bool,
        residency: FrameResidency,
        telemetry: FrameTelemetry,
    ) -> Self {
        Self {
            residency,
            stamp: FrameStamp::default(),
            pipeline_warmup: None,
            commands,
            output,
            capture_output,
            telemetry,
        }
    }

    /// Convenience helper for standalone RHI/RDG tests without constructing a scene `FrameGraph`.
    #[cfg(test)]
    pub(crate) fn from_graph(
        mut graph: Graph,
        residency: FrameResidency,
        output: Resource,
    ) -> Result<Self> {
        let [w, h] = graph.output_extent();
        let bytes = u64::from(w) * u64::from(h);
        ensure!(
            matches!(graph.resources.get(output.0), Some((_, Storage::Buffer { bytes: size, .. })) if (*size as u64) / 4 >= bytes),
            "frame output must be a buffer covering the output extent"
        );
        ensure!(
            graph.host_readable_buffer(output),
            "select an owned output buffer for the frame"
        );
        if !graph
            .passes
            .iter()
            .any(|p| matches!(p.op, Op::HostRead(r) | Op::ExportBuffer(r) | Op::Present(r) if r == output))
        {
            graph.pass("Capture viewport", Op::HostRead(output));
        }
        let capture_output = graph
            .passes
            .iter()
            .any(|p| matches!(p.op, Op::HostRead(r) if r == output));
        residency.validate(&graph)?;
        let commands = graph.compile_frame_with(None)?;
        Ok(Self::new(
            commands,
            output,
            capture_output,
            residency,
            FrameTelemetry::default(),
        ))
    }
}

impl Deref for FrameSubmission {
    type Target = Plan;
    fn deref(&self) -> &Plan {
        &self.commands
    }
}

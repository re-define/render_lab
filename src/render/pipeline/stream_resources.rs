//! Bind immutable residency selections to stable RDG resource handles for a single frame.
pub use crate::rdg::AtlasMapping;
use crate::render::{FrameGraph, Snapshot};
use crate::{
    rdg::{ImportedBufferCopy, Op, Resource, TileCopy},
    streaming::{Binding, Lease, PAGE_BYTES, PageBinding, Selection, StreamStats, Streamer},
};
use anyhow::Result;
use std::{collections::HashMap, sync::Arc};

#[cfg(test)]
#[allow(dead_code)]
pub struct StreamView {
    pub generation: u64,
    pub table: Resource,
    pub parts: Vec<Option<Binding>>,
    pub uploads: usize,
    pub stats: StreamStats,
}

/// Frame-local selection. Only pages referenced by a consumer need RDG resource handles.
pub(crate) struct SelectedStream {
    selection: Selection,
    uploads: usize,
    roots: HashMap<*const u8, Resource>,
}

impl SelectedStream {
    pub(crate) fn detail(&self, unit: usize) -> Option<Binding> {
        self.selection
            .parts
            .get(unit)
            .copied()
            .flatten()
            .filter(|b| b.level > 0)
    }

    pub(crate) fn stats(&self) -> (&StreamStats, usize) {
        (&self.selection.stats, self.uploads)
    }

    fn page(&mut self, g: &mut FrameGraph, index: usize) -> Resource {
        match &self.selection.bindings[index] {
            PageBinding::Root(data) => *self
                .roots
                .entry(data.as_ptr())
                .or_insert_with(|| g.pinned_input("Pinned stream root", data.clone())),
            PageBinding::Page(lease) => g.physical_page(lease.clone()),
        }
    }

    pub(crate) fn append_pages(
        &mut self,
        g: &mut FrameGraph,
        binding: Binding,
        count: usize,
        out: &mut Vec<crate::rdg::AddressEntry>,
    ) {
        for index in 0..count {
            let resource = self.page(g, binding.first_page as usize + index);
            let offset = if index == 0 {
                u64::from(binding.word_offset) * 4
            } else {
                0
            };
            out.push(crate::rdg::AddressEntry::new(resource, offset));
        }
    }

    #[cfg(test)]
    fn bind_all(mut self, g: &mut FrameGraph) -> StreamView {
        let bindings = (0..self.selection.bindings.len())
            .map(|i| self.page(g, i))
            .collect();
        StreamView {
            generation: self.selection.generation,
            parts: self.selection.parts,
            stats: self.selection.stats,
            uploads: self.uploads,
            table: g.address_table(bindings),
        }
    }
}

impl FrameGraph {
    #[cfg(test)]
    pub(crate) fn bind_stream(&mut self, stream: &mut Streamer, s: &Snapshot) -> StreamView {
        self.select_stream(stream, s).bind_all(self)
    }

    pub(crate) fn select_stream(&mut self, stream: &mut Streamer, s: &Snapshot) -> SelectedStream {
        let start = Self::profile_start();
        let remaining_reads = s
            .stream_limits
            .read_pages
            .saturating_sub(self.residency.stream_reads);
        let remaining_copies = s
            .stream_limits
            .copy_pages
            .saturating_sub(self.residency.stream_copies);
        // Work-conserving fair share: when the first streamer (Cluster-LOD) runs before
        // virtual textures and VT has pending demand, reserve a fair floor so clusters
        // cannot starve VT; any unused budget rolls over automatically to the next streamer.
        let (reserve_reads, reserve_copies) = if self.residency.stream_calls == 0 {
            let (vt_reads, vt_copies) = s.scene.texture_pages.pending_demand();
            if vt_reads > 0 || vt_copies > 0 {
                static TURN: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                let turn = TURN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let fair = |total: usize, demand: usize| -> usize {
                    if demand == 0 || total == 0 {
                        0
                    } else if total == 1 {
                        turn & 1
                    } else {
                        (total / 2).min(demand)
                    }
                };
                (
                    fair(remaining_reads, vt_reads),
                    fair(remaining_copies, vt_copies),
                )
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let selection = stream.select(
            s.stream_adapter,
            !s.secondary_view,
            remaining_reads.saturating_sub(reserve_reads),
            remaining_copies.saturating_sub(reserve_copies),
        );
        self.residency.stream_calls += 1;
        self.residency.stream_reads += selection.issued_reads;
        self.residency.stream_copies += selection.copies.len();
        self.profile_end("stream_selection", start);
        let start = Self::profile_start();
        let view = self.import_selection(selection);
        self.profile_end("stream_import", start);
        view
    }

    #[cfg(test)]
    pub(crate) fn bind_stream_for_test(
        &mut self,
        stream: &mut Streamer,
        adapter: Option<[u8; 8]>,
    ) -> StreamView {
        self.import_selection(stream.select(adapter, true, usize::MAX, usize::MAX))
            .bind_all(self)
    }

    fn physical_page(&mut self, lease: Arc<Lease>) -> Resource {
        *self.page_refs.entry(lease.key()).or_insert_with(|| {
            let resource = self.graph.imported_buffer("Stream page", PAGE_BYTES);
            self.residency.physical_pages.insert(resource, lease);
            resource
        })
    }

    fn import_selection(&mut self, mut selection: Selection) -> SelectedStream {
        let uploads = selection.copies.len();
        if uploads > 0 {
            let mut copies = Vec::with_capacity(uploads);
            for (upload, ticket) in selection.copies.drain(..) {
                let dst = self.physical_page(ticket.lease.clone());
                let bytes = upload.bytes();
                let src = self.graph.upload_source(dst, bytes);
                self.residency.upload_sources.insert(src, (upload, ticket));
                copies.push(ImportedBufferCopy { src, dst, bytes });
            }
            self.pass("Upload streamed pages", Op::CopyImportedBuffers { copies });
        }
        SelectedStream {
            selection,
            uploads,
            roots: HashMap::new(),
        }
    }

    pub(crate) fn stream_request_buffer(&mut self, stream: &Streamer) -> Resource {
        self.input("Visible streaming units", stream.feedback_buffer())
    }

    pub(crate) fn observe_stream_requests(
        &mut self,
        stream: &Streamer,
        buffer: Resource,
        secondary: bool,
    ) {
        self.pass(
            "Read visible streaming units",
            Op::Counters {
                buffer,
                first: 0,
                labels: vec![],
            },
        );
        self.residency
            .feedback
            .insert(buffer, stream.feedback_sink(secondary));
    }

    pub(crate) fn pinned_input(&mut self, name: &str, data: Arc<[u8]>) -> Resource {
        let resource = self.resident_input(name, data);
        self.residency.roots.insert(resource);
        resource
    }

    pub fn upload_atlas(
        &mut self,
        name: &str,
        image: Resource,
        tiles: Vec<(usize, TileCopy)>,
        mapping: AtlasMapping,
    ) -> Result<()> {
        self.residency
            .upload_atlas(&mut self.graph, name, image, tiles, mapping)
    }
}

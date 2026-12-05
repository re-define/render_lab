//! Bind immutable residency selections to stable RDG resource handles for a single frame.
use crate::render::{FrameGraph, Snapshot};
use crate::{
    rdg::{Graph, ImportedBufferCopy, Op, Resource, Storage, TileCopy},
    streaming::{
        Binding, CopyTicket, FeedbackSink, Lease, PAGE_BYTES, PageBinding, Selection, StreamStats,
        Streamer, Upload,
    },
};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

/// Each entry identifies the immutable virtual tile occupying one physical rectangle.
#[derive(Clone, Debug)]
pub struct AtlasMapping {
    /// A retired image may release its storage as soon as the streaming owner leaves the scene.
    pub owner: std::sync::Weak<()>,
    pub generation: u64,
    pub tiles: Vec<Option<u32>>,
}

#[cfg(test)]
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

struct AtlasUpload {
    mapping: AtlasMapping,
    slots: Vec<usize>,
    regions: std::sync::Weak<[TileCopy]>,
}

#[derive(Default)]
pub(crate) struct FrameResidency {
    pub(crate) stream_calls: usize,
    pub(crate) stream_reads: usize,
    pub(crate) stream_copies: usize,

    pub physical_pages: BTreeMap<Resource, Arc<Lease>>,
    pub upload_sources: BTreeMap<Resource, (Upload, Arc<CopyTicket>)>,
    pub roots: BTreeSet<Resource>,
    pub feedback: BTreeMap<Resource, FeedbackSink>,
    atlases: BTreeMap<Resource, Option<AtlasUpload>>,
}

impl FrameResidency {
    pub(crate) fn validate(&self, graph: &Graph) -> Result<()> {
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

    pub(crate) fn atlas(
        &self,
        image: Resource,
        regions: &Arc<[TileCopy]>,
    ) -> Option<(&AtlasMapping, &[usize])> {
        let upload = self.atlases.get(&image)?.as_ref()?;
        std::ptr::eq(upload.regions.as_ptr(), Arc::as_ptr(regions))
            .then_some((&upload.mapping, &upload.slots))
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
        let (slots, regions): (Vec<_>, Vec<_>) = tiles.into_iter().unzip();
        ensure!(
            slots
                .iter()
                .all(|&slot| mapping.tiles.get(slot).is_some_and(Option::is_some)),
            "atlas upload references an unmapped tile"
        );
        let spans: Arc<[TileCopy]> = regions.into();
        // Only this exact immutable copy list can reuse the previous slot contents.
        self.residency
            .atlases
            .entry(image)
            .and_modify(|v| *v = None)
            .or_insert_with(|| {
                Some(AtlasUpload {
                    mapping,
                    slots,
                    regions: Arc::downgrade(&spans),
                })
            });
        self.pass(
            name,
            Op::UploadAtlas {
                image,
                spans,
                preserve: false,
            },
        );
        Ok(())
    }
}

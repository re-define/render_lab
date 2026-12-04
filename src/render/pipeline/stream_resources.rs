//! Bind immutable residency selections to stable RDG resource handles for a single frame.
use crate::render::{FrameGraph, Snapshot};
use crate::{
    rdg::{Graph, Op, Resource, Storage, TileCopy},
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

pub struct StreamView {
    pub generation: u64,
    pub table: Resource,
    pub parts: Vec<Option<Binding>>,
    pub uploads: usize,
    pub stats: StreamStats,
}

struct AtlasUpload {
    mapping: AtlasMapping,
    slots: Vec<usize>,
    regions: std::sync::Weak<[TileCopy]>,
}

#[derive(Default)]
pub(crate) struct FrameResidency {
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
        ensure!(
            self.feedback
                .keys()
                .all(|r| !graph.retained_capacity.contains(r)),
            "feedback requires exact buffer capacity"
        );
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
    pub(crate) fn bind_stream(&mut self, stream: &mut Streamer, s: &Snapshot) -> StreamView {
        let selection = stream.select(
            s.stream_adapter,
            !s.secondary_view,
            s.stream_limits
                .read_pages
                .saturating_sub(self.residency.stream_reads),
            s.stream_limits
                .copy_pages
                .saturating_sub(self.residency.stream_copies),
        );
        self.residency.stream_reads += selection.issued_reads;
        self.residency.stream_copies += selection.copies.len();
        self.import_selection(selection)
    }

    #[cfg(test)]
    pub(crate) fn bind_stream_for_test(
        &mut self,
        stream: &mut Streamer,
        adapter: Option<[u8; 8]>,
    ) -> StreamView {
        self.import_selection(stream.select(adapter, true, usize::MAX, usize::MAX))
    }

    fn physical_page(&mut self, lease: Arc<Lease>) -> Resource {
        *self.page_refs.entry(lease.key()).or_insert_with(|| {
            let resource = self.graph.imported_buffer("Stream page", PAGE_BYTES);
            self.residency.physical_pages.insert(resource, lease);
            resource
        })
    }

    fn import_selection(&mut self, selection: Selection) -> StreamView {
        let uploads = selection.copies.len();
        for (upload, ticket) in selection.copies {
            let dst = self.physical_page(ticket.lease.clone());
            let bytes = upload.bytes();
            let src = self.graph.upload_source(dst, bytes);
            self.residency.upload_sources.insert(src, (upload, ticket));
            self.pass(
                "Upload streamed page",
                Op::CopyImportedBuffer { src, dst, bytes },
            );
        }
        let mut roots = HashMap::new();
        let bindings = selection
            .bindings
            .into_iter()
            .map(|binding| match binding {
                PageBinding::Root(data) => *roots
                    .entry(data.as_ptr())
                    .or_insert_with(|| self.pinned_input("Pinned stream root", data)),
                PageBinding::Page(lease) => self.physical_page(lease),
            })
            .collect();
        StreamView {
            generation: selection.generation,
            parts: selection.parts,
            stats: selection.stats,
            uploads,
            table: self.address_table(bindings),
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

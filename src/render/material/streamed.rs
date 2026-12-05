//! Per-world virtual texture addresses. The streamer owns file reads, admission and retirement.
use crate::{
    rdg::{Access, AddressEntry, Dispatch, Op, Resource, Shader},
    render::{FrameGraph, Snapshot, visibility::ResolveInputs},
    scene::Id,
    streaming::{PAGE_BYTES, Package, Streamer, texture::TexturePages},
};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Default)]
pub(in crate::render) struct Library {
    sources: BTreeMap<Id, Arc<TexturePages>>,
    handles: BTreeMap<Id, u32>,
    active: Arc<Mutex<Option<Active>>>,
    pending_demand: Arc<[AtomicUsize; 2]>,
}
struct Active {
    stream: Streamer,
    headers: Vec<[u32; 4]>,
    units: usize,
    bound_sources: BTreeMap<Id, Arc<TexturePages>>,
    packages: HashMap<PathBuf, Arc<Package>>,
    unit_bases: HashMap<PathBuf, usize>,
}
impl Library {
    pub(in crate::render) fn reuse(
        sources: BTreeMap<Id, Arc<TexturePages>>,
        old: Option<&Arc<Self>>,
    ) -> Arc<Self> {
        if let Some(old) = old.filter(|lib| lib.sources == sources) {
            return old.clone();
        }
        let handles = sources
            .keys()
            .enumerate()
            .map(|(i, &id)| (id, i as u32 + 1))
            .collect();
        let (active, pending_demand) = match old.filter(|_| !sources.is_empty()) {
            Some(old) => (old.active.clone(), old.pending_demand.clone()),
            None => (
                Default::default(),
                Arc::new([
                    AtomicUsize::new(usize::from(!sources.is_empty())),
                    AtomicUsize::new(usize::from(!sources.is_empty())),
                ]),
            ),
        };
        Arc::new(Self {
            sources,
            handles,
            active,
            pending_demand,
        })
    }
    pub(in crate::render) fn pending_demand(&self) -> (usize, usize) {
        if self.sources.is_empty() {
            return (0, 0);
        }
        (
            self.pending_demand[0].load(Ordering::Relaxed),
            self.pending_demand[1].load(Ordering::Relaxed),
        )
    }
    pub(in crate::render) fn handle(&self, id: Option<Id>) -> u32 {
        id.and_then(|id| self.handles.get(&id).copied())
            .unwrap_or(0)
    }
    pub(in crate::render) fn tail_mips(&self, id: Id) -> &[u8] {
        self.sources.get(&id).map_or(&[], |s| &s.tail_mips)
    }
    fn open(&self) -> Result<Active> {
        let mut packages = Vec::new();
        let mut cached = HashMap::new();
        let mut unit_bases = HashMap::new();
        let mut headers = Vec::new();
        let mut units = 0;
        ensure!(
            self.sources.len() < 32768,
            "virtual texture handle overflow"
        );
        for spec in self.sources.values() {
            let package = Arc::new(Package::open(&spec.package)?);
            spec.validate_package(&package)?;
            headers.push([
                (self.sources.len() + units) as u32,
                spec.extent[0],
                spec.extent[1],
                spec.levels().count() as u32,
            ]);
            unit_bases.insert(spec.package.clone(), units);
            units += package.parts.len();
            cached.insert(spec.package.clone(), package.clone());
            packages.push((*package).clone());
        }
        let policy = crate::streaming::settings::Settings::load()?;
        Ok(Active {
            stream: Streamer::with_policy(packages, policy.texture_pages, policy)?,
            headers,
            units,
            bound_sources: self.sources.clone(),
            packages: cached,
            unit_bases,
        })
    }
    /// Incrementally remap the resident VT streamer when scene textures are added or removed
    /// without dropping resident GPU pages or restarting the I/O pipeline.
    fn sync_active(&self, active: &mut Active) -> Result<()> {
        if active.bound_sources == self.sources {
            return Ok(());
        }
        ensure!(
            self.sources.len() < 32768,
            "virtual texture handle overflow"
        );
        let mut next_packages = HashMap::with_capacity(self.sources.len());
        let mut ordered = Vec::with_capacity(self.sources.len());
        let mut next_bases = HashMap::with_capacity(self.sources.len());
        let mut headers = Vec::with_capacity(self.sources.len());
        let mut units = 0;
        for spec in self.sources.values() {
            let package = if let Some(existing) = active.packages.get(&spec.package) {
                existing.clone()
            } else {
                let opened = Arc::new(Package::open(&spec.package)?);
                spec.validate_package(&opened)?;
                opened
            };
            let old_base = active.unit_bases.get(&spec.package).copied();
            headers.push([
                (self.sources.len() + units) as u32,
                spec.extent[0],
                spec.extent[1],
                spec.levels().count() as u32,
            ]);
            next_bases.insert(spec.package.clone(), units);
            units += package.parts.len();
            next_packages.insert(spec.package.clone(), package.clone());
            ordered.push((package, old_base));
        }
        let entries: Vec<(&Package, Option<usize>)> = ordered
            .iter()
            .map(|(pkg, base)| (pkg.as_ref(), *base))
            .collect();
        active.stream.replace_packages(&entries, None)?;
        active.headers = headers;
        active.units = units;
        active.bound_sources = self.sources.clone();
        active.packages = next_packages;
        active.unit_bases = next_bases;
        Ok(())
    }
    pub(in crate::render) fn bind(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        addresses: &mut Vec<AddressEntry>,
    ) -> Result<Option<(u32, Resource)>> {
        if self.sources.is_empty() {
            return Ok(None);
        }
        let mut active = self.active.lock().unwrap();
        if let Some(a) = active.as_mut() {
            self.sync_active(a)?;
        } else {
            *active = Some(self.open()?);
        }
        let a = active.as_mut().unwrap();
        let mut selection = g.select_stream(&mut a.stream, s);
        let (stats, _) = selection.stats();
        self.pending_demand[0].store(stats.deferred_units, Ordering::Relaxed);
        self.pending_demand[1].store(a.stream.staged_copy_count(), Ordering::Relaxed);
        let mut rows = Vec::with_capacity(a.headers.len() + a.units);
        rows.extend_from_slice(&a.headers);
        for unit in 0..a.units {
            let first = if let Some(binding) = selection.detail(unit) {
                let start = u32::try_from(addresses.len())? + 1;
                selection.append_pages(
                    g,
                    binding,
                    binding.payload_words.div_ceil(PAGE_BYTES / 4),
                    addresses,
                );
                start
            } else {
                0
            };
            rows.push([first, 0, 0, 0]);
        }
        let (stats, uploads) = selection.stats();
        let metrics = [
            uploads as u32,
            stats.reads.min(u32::MAX as u64) as u32,
            stats.deferred_units as u32,
            (stats.first_use_p95_ms * 1000.) as u32,
            rows[a.headers.len()..].iter().filter(|r| r[0] != 0).count() as u32,
        ];
        let metrics = g.input(
            "Texture residency metrics",
            bytemuck::bytes_of(&metrics).to_vec(),
        );
        g.pass(
            "Count texture residency",
            Op::Counters {
                buffer: metrics,
                first: 0,
                labels: vec![
                    "VT page uploads",
                    "VT cumulative reads",
                    "VT deferred units",
                    "VT first use p95 us",
                    "VT resident tiles",
                ],
            },
        );
        let input = g.input(
            "Virtual material page table",
            bytemuck::cast_slice(&rows).to_vec(),
        );
        let index = addresses.len().try_into()?;
        addresses.push(input.into());
        Ok(Some((index, g.stream_request_buffer(&a.stream))))
    }
    pub(in crate::render) fn feedback(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        input: ResolveInputs,
        requests: Resource,
    ) {
        let [w, h] = s.extent;
        let stats = g.input("Texture footprint samples", vec![0; 8]);
        g.pass(
            "Request visible material tiles",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(crate::render::spirv!("material_feedback.comp")),
                    bindings: vec![
                        (input.ids, Access::ComputeSample),
                        (input.objects, Access::ComputeRead),
                        (requests, Access::ComputeReadWrite),
                        (input.addresses, Access::ComputeRead),
                        (input.camera, Access::ComputeRead),
                        (stats, Access::ComputeReadWrite),
                    ],
                    push: vec![],
                },
                groups: [w.div_ceil(32), h.div_ceil(32), 1],
            },
        );
        g.pass(
            "Count virtual texture samples",
            Op::Counters {
                buffer: stats,
                first: 0,
                labels: vec!["VT visible samples", "VT fallback samples"],
            },
        );
        g.observe_stream_requests(
            &self.active.lock().unwrap().as_ref().unwrap().stream,
            requests,
            s.secondary_view,
        );
    }
}

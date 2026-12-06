use super::{Key, PAGE_BYTES, Part, feedback::PRIORITY_MASK};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    time::Instant,
};

/// Physical units for hierarchical geometry. Other stream clients use independent parts.
pub(crate) struct RefinementDependencies {
    parents: Vec<Vec<usize>>,
    coarse_first: Vec<usize>,
}

impl RefinementDependencies {
    pub fn new(parents: Vec<Vec<usize>>) -> Result<Self> {
        let mut children = vec![Vec::new(); parents.len()];
        let mut remaining: Vec<_> = parents.iter().map(Vec::len).collect();
        let mut ready = VecDeque::new();
        for (unit, deps) in parents.iter().enumerate() {
            if deps.is_empty() {
                ready.push_back(unit);
            }
            for &parent in deps {
                ensure!(parent < parents.len(), "invalid refinement unit dependency");
                children[parent].push(unit);
            }
        }
        let mut coarse_first = Vec::with_capacity(parents.len());
        while let Some(unit) = ready.pop_front() {
            coarse_first.push(unit);
            for &child in &children[unit] {
                remaining[child] -= 1;
                if remaining[child] == 0 {
                    ready.push_back(child);
                }
            }
        }
        ensure!(
            coarse_first.len() == parents.len(),
            "cyclic refinement unit dependencies"
        );
        Ok(Self {
            parents,
            coarse_first,
        })
    }

    fn with_ancestors(&self, ranked: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut ranks = vec![usize::MAX; self.parents.len()];
        let mut levels = vec![0usize; self.parents.len()];
        for (rank, &(unit, level)) in ranked.iter().enumerate() {
            ranks[unit] = rank;
            levels[unit] = level;
        }
        // A finer request gives its priority to each prerequisite exactly once per edge.
        for &unit in self.coarse_first.iter().rev() {
            if levels[unit] > 0 {
                for &parent in &self.parents[unit] {
                    ranks[parent] = ranks[parent].min(ranks[unit]);
                    levels[parent] = levels[parent].max(1);
                }
            }
        }
        let mut order: Vec<_> = self
            .coarse_first
            .iter()
            .copied()
            .filter(|&unit| levels[unit] > 0)
            .map(|unit| (unit, levels[unit]))
            .collect();
        // Stable order puts every prerequisite before equally ranked descendants.
        order.sort_by_key(|&(unit, _)| ranks[unit]);
        order
    }

    pub(super) fn suspend_failed(
        &self,
        demand: &mut BTreeMap<usize, u32>,
        failed: impl Iterator<Item = usize>,
    ) {
        let mut blocked = vec![false; self.parents.len()];
        for unit in failed {
            blocked[unit] = true;
        }
        for &unit in &self.coarse_first {
            if blocked[unit] || self.parents[unit].iter().any(|&p| blocked[p]) {
                blocked[unit] = true;
            }
        }
        // Missing fine data still requests its reachable coarse fallback, even
        // when the GPU only reported the finest unit this frame.
        for &unit in self.coarse_first.iter().rev() {
            if blocked[unit]
                && let Some(word) = demand.remove(&unit)
            {
                for &parent in &self.parents[unit] {
                    let fallback = (1u32 << 24) | (word & PRIORITY_MASK);
                    let vote = demand.entry(parent).or_default();
                    *vote = (*vote).max(fallback);
                }
            }
        }
    }
}

pub(super) struct Admission {
    pub levels: Vec<usize>,
    // A sorted list is also the request order used when a frame has limited copy capacity.
    pub requests: Vec<Key>,
    pub wanted: BTreeSet<Key>,
}
impl Admission {
    pub fn new(
        parts: &[Option<Part>],
        demand: &BTreeMap<usize, u32>,
        room: usize,
        waiting: &BTreeMap<usize, (usize, u64, Instant)>,
        frame: u64,
        dependencies: Option<&RefinementDependencies>,
    ) -> Self {
        let mut ranked: Vec<_> = demand
            .iter()
            .filter_map(|(&i, &w)| {
                let part = parts.get(i)?.as_ref()?;
                let level = ((w >> 24) as usize).min(part.levels.len());
                let wait = waiting.get(&i).map_or(0, |v| frame.saturating_sub(v.1));
                Some((i, level, w & PRIORITY_MASK, wait))
            })
            .collect();
        // Reserve whole drawable representations. Break equal benefit by age then stable identity.
        ranked.sort_unstable_by_key(|&(unit, _, priority, age)| {
            (std::cmp::Reverse(priority), std::cmp::Reverse(age), unit)
        });
        let ranked: Vec<_> = ranked
            .into_iter()
            .map(|(unit, level, _, _)| (unit, level))
            .collect();
        let ranked = match dependencies {
            Some(deps) => deps.with_ancestors(&ranked),
            None => ranked,
        };
        let mut levels = vec![0; parts.len()];
        let mut requests = Vec::new();
        let mut free = room;
        for &(i, level) in &ranked {
            if dependencies
                .is_some_and(|deps| deps.parents[i].iter().any(|&parent| levels[parent] == 0))
            {
                continue;
            }
            let p = parts[i].as_ref().unwrap();
            for l in (1..=level).rev() {
                let n = if p.root_offset(l).is_some() {
                    0
                } else {
                    p.levels[l - 1].bytes.div_ceil(PAGE_BYTES)
                };
                if n <= free {
                    levels[i] = l;
                    free -= n;
                    requests.extend((0..n).map(|j| (i, l, j)));
                    break;
                }
            }
        }
        // Spend spare slots on intermediate fallbacks. Load lower-cost fallbacks before
        // their own fine representation while preserving priority across independent units.
        for &(i, _) in &ranked {
            let p = parts[i].as_ref().unwrap();
            for l in 1..levels[i] {
                if p.root_offset(l).is_some() {
                    continue;
                }
                let n = p.levels[l - 1].bytes.div_ceil(PAGE_BYTES);
                if n <= free {
                    free -= n;
                    requests.extend((0..n).map(|j| (i, l, j)));
                }
            }
        }
        let order: BTreeMap<_, _> = ranked
            .iter()
            .enumerate()
            .map(|(rank, row)| (row.0, rank))
            .collect();
        requests.sort_unstable_by_key(|&(i, l, page)| (order[&i], l, page));
        let wanted = requests.iter().copied().collect();
        Self {
            levels,
            requests,
            wanted,
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct StreamStats {
    /// Accepted file reads, including requests which become stale while in flight.
    pub reads: u64,
    pub rereads: u64,
    pub reread_bytes: u64,
    pub requested_bytes: u64,
    /// Wall time from the first observed request for a unit/level to a binding selecting it.
    pub first_use_p95_ms: f64,
    pub deferred_units: usize,
    /// Number of read batches deferred due to `DiskIoService` channel backpressure.
    pub backpressure_drops: u64,
}
#[derive(Default)]
pub(super) struct Metrics {
    pub stats: StreamStats,
    seen: BTreeSet<Key>,
    samples: VecDeque<f64>,
    changed: bool,
}
impl Metrics {
    pub(super) fn remap(&mut self, rows: &BTreeMap<usize, usize>) {
        self.seen = self
            .seen
            .iter()
            .filter_map(|(i, l, p)| Some((*rows.get(i)?, *l, *p)))
            .collect();
    }
    pub fn read(&mut self, k: Key, bytes: usize) {
        self.stats.reads += 1;
        self.stats.requested_bytes += bytes as u64;
        if !self.seen.insert(k) {
            self.stats.rereads += 1;
            self.stats.reread_bytes += bytes as u64;
        }
    }
    pub fn available(&mut self, start: Instant) {
        if self.samples.len() == 512 {
            self.samples.pop_front();
        }
        self.samples
            .push_back(start.elapsed().as_secs_f64() * 1000.);
        self.changed = true;
    }
    pub fn finish(&mut self) {
        if !std::mem::take(&mut self.changed) {
            return;
        }
        let mut samples: Vec<_> = self.samples.iter().copied().collect();
        let index = (samples.len() * 95).div_ceil(100) - 1;
        self.stats.first_use_p95_ms = *samples
            .select_nth_unstable_by(index, |a, b| a.total_cmp(b))
            .1;
    }
}

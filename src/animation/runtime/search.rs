//! Generic 24-D feature / 6-D orthonormal PCA KD-tree and linear scan Motion Matching index.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

pub type Feature = [f32; 24];
type Point = [f32; 6];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    #[default]
    Kd,
    Scan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CandidateClass {
    Idle,
    Transition,
    Steady,
}

#[derive(Deserialize)]
struct Node {
    low: Point,
    high: Point,
    first: usize,
    count: usize,
}

impl Node {
    fn lower_bound(&self, point: &Point) -> f32 {
        (0..point.len())
            .map(|i| {
                let delta = (self.low[i] - point[i])
                    .max(point[i] - self.high[i])
                    .max(0.);
                delta * delta
            })
            .sum()
    }
}

#[derive(Deserialize)]
pub struct MotionSearchIndex {
    version: u32,
    mean: Feature,
    gain: Feature,
    axes: [Feature; 6],
    nodes: Vec<Node>,
    order: Vec<usize>,
    #[serde(skip)]
    samples: Vec<Feature>,
    #[serde(skip)]
    candidates: Vec<CandidateClass>,
    #[serde(skip)]
    lookahead: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SearchHit {
    pub sample: usize,
    pub cost: f32,
    pub evaluated: usize,
}

struct Query<'a> {
    features: Feature,
    span: &'a Range<usize>,
    next: usize,
    class: Option<CandidateClass>,
}

#[derive(Deserialize)]
struct CookedIndex<'a> {
    format: u32,
    source_key: &'a str,
    tree_sha256: &'a str,
    #[serde(borrow)]
    tree: &'a serde_json::value::RawValue,
}

/// Compute the deterministic SHA-256 integrity key for a cooked motion search index.
pub fn source_key_hash(domain: &[u8], text_sources: &[&str], binary_data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(domain);
    for text in text_sources {
        hash.update(text.replace("\r\n", "\n").as_bytes());
        hash.update([0]);
    }
    hash.update(binary_data);
    format!("{:x}", hash.finalize())
}

/// Validate and deserialize a cooked search tree envelope against its expected source key.
pub fn read_cooked_tree(text: &str, expected: &str) -> Result<MotionSearchIndex> {
    use sha2::{Digest, Sha256};
    let cooked: CookedIndex<'_> = serde_json::from_str(text)?;
    ensure!(
        cooked.format == 2 && cooked.source_key == expected,
        "stale motion search index; run python tools/motion_index.py"
    );
    ensure!(
        format!("{:x}", Sha256::digest(cooked.tree.get().as_bytes())) == cooked.tree_sha256,
        "damaged motion search index; run python tools/motion_index.py"
    );
    Ok(serde_json::from_str(cooked.tree.get())?)
}

impl MotionSearchIndex {
    pub fn load_cooked(
        cooked_json: &str,
        expected_source_key: &str,
        raw: Vec<Feature>,
        clips: &[(Range<usize>, String)],
        clip_classes: &BTreeMap<String, CandidateClass>,
        lookahead: usize,
    ) -> Result<Self> {
        let mut index = read_cooked_tree(cooked_json, expected_source_key)?;
        ensure!(
            index.version == 1 && !index.nodes.is_empty(),
            "invalid motion index version or root"
        );
        let expected: Vec<_> = clips
            .iter()
            .flat_map(|(r, _)| r.start..r.end - lookahead)
            .collect();
        let mut candidates = index.order.clone();
        candidates.sort_unstable();
        ensure!(
            expected == candidates,
            "motion index does not cover the pose bank"
        );
        for (i, node) in index.nodes.iter().enumerate() {
            let valid = if node.count == 0 {
                node.first > i && node.first < index.nodes.len() - 1
            } else {
                node.first
                    .checked_add(node.count)
                    .is_some_and(|end| end <= index.order.len())
            };
            ensure!(valid, "invalid motion tree node");
        }
        index.samples = raw.iter().map(|row| index.normalize(row)).collect();
        index.candidates = vec![CandidateClass::Transition; raw.len()];
        for (span, name) in clips {
            index.candidates[span.clone()].fill(
                *clip_classes
                    .get(name)
                    .with_context(|| format!("missing animation category for clip {name}"))?,
            );
        }
        index.lookahead = lookahead;
        Ok(index)
    }

    pub fn candidate(&self, sample: usize) -> CandidateClass {
        self.candidates[sample]
    }

    fn normalize(&self, raw: &Feature) -> Feature {
        std::array::from_fn(|i| (raw[i] - self.mean[i]) * self.gain[i])
    }

    fn score(&self, id: usize, query: &Query, hit: &mut SearchHit) {
        if query
            .class
            .is_some_and(|class| class != self.candidates[id])
        {
            return;
        }
        if id != query.next && id.abs_diff(query.next) < 8 && query.span.contains(&id) {
            return;
        }
        let mut cost = if id == query.next {
            0.
        } else if query.span.contains(&id) {
            0.28
        } else {
            0.42
        };
        for (a, b) in self.samples[id].iter().zip(query.features.iter()) {
            let delta = a - b;
            cost += delta * delta;
        }
        hit.evaluated += 1;
        if cost < hit.cost || (cost == hit.cost && id < hit.sample) {
            hit.cost = cost;
            hit.sample = id;
        }
    }

    fn visit(&self, node: usize, projected: &Point, query: &Query, hit: &mut SearchHit) {
        let node = &self.nodes[node];
        if node.count > 0 {
            for &id in &self.order[node.first..node.first + node.count] {
                if id != query.next {
                    self.score(id, query, hit);
                }
            }
            return;
        }
        let children = [node.first, node.first + 1];
        let mut bounds = children.map(|id| (id, self.nodes[id].lower_bound(projected)));
        if bounds[1].1 < bounds[0].1 {
            bounds.swap(0, 1);
        }
        for (child, lower) in bounds {
            // Orthonormal projection cannot increase a distance. Leave room
            // for rounding in the baked float32 bounds and runtime dot products.
            if lower <= hit.cost * 1.00001 + 0.0001 {
                self.visit(child, projected, query, hit);
            }
        }
    }

    pub fn nearest(
        &self,
        raw: &Feature,
        mode: SearchMode,
        next: usize,
        span: &Range<usize>,
        clips: &[(Range<usize>, String)],
        class: Option<CandidateClass>,
    ) -> SearchHit {
        #[cfg(test)]
        let _timer = crate::cpu_probe::time("Intent nearest (inside sample)");
        let query = Query {
            features: self.normalize(raw),
            span,
            next,
            class,
        };
        let mut hit = SearchHit {
            sample: usize::MAX,
            cost: f32::INFINITY,
            evaluated: 0,
        };
        match mode {
            SearchMode::Scan => {
                for (r, _) in clips {
                    for id in r.start..r.end - self.lookahead {
                        self.score(id, &query, &mut hit);
                    }
                }
            }
            SearchMode::Kd => {
                if next + self.lookahead < span.end {
                    self.score(next, &query, &mut hit);
                }
                let projected = self.axes.map(|axis| {
                    axis.iter()
                        .zip(query.features.iter())
                        .map(|(a, b)| a * b)
                        .sum()
                });
                self.visit(0, &projected, &query, &mut hit);
            }
        }
        hit
    }
}

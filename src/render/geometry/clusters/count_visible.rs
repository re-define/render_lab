//! Optional census of region placements that survive final opaque depth and visibility.
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, spirv},
    scene::Id,
};
use anyhow::{Result, ensure};
use std::ops::Range;

pub(crate) struct CountedSurfaces {
    tags: Range<Id>,
    eligible: Vec<u32>,
}

impl CountedSurfaces {
    pub(super) fn decode(value: &serde_json::Value) -> Result<Self> {
        let [first, end]: [Id; 2] = serde_json::from_value(value.clone())?;
        ensure!(first <= end, "invalid counted region tag range");
        Ok(Self {
            tags: first..end,
            eligible: Vec::new(),
        })
    }

    pub(super) fn register_range(&mut self, tag: Id, first: u32, count: u32) {
        if !self.tags.contains(&tag) || count == 0 {
            return;
        }
        let start = first as usize;
        let end = start + count as usize;
        if self.eligible.len() < end.div_ceil(32) {
            self.eligible.resize(end.div_ceil(32), 0);
        }
        for word in start / 32..end.div_ceil(32) {
            let lo = start.saturating_sub(word * 32);
            let hi = (end - word * 32).min(32);
            self.eligible[word] |= (u32::MAX << lo) & (u32::MAX >> (32 - hi));
        }
    }

    pub(crate) fn count(self, g: &mut FrameGraph, ids: Resource) {
        let counts = g.input("Visible region object and pixel counts", vec![0; 8]);
        if !self.eligible.is_empty() {
            let seen = g.input(
                "Region surfaces with visible samples",
                vec![0; self.eligible.len() * 4],
            );
            let eligible = g.input(
                "Counted region surfaces",
                bytemuck::cast_slice(&self.eligible).to_vec(),
            );
            let groups = [g.extent[0].div_ceil(8), g.extent[1].div_ceil(8), 1];
            g.pass_in(
                PassPhase::Counters,
                "Count final visible region placements",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(spirv!("count_region_visibility.comp")),
                        bindings: vec![
                            (ids, Access::ComputeSample),
                            (eligible, Access::ComputeRead),
                            (seen, Access::ComputeReadWrite),
                            (counts, Access::ComputeReadWrite),
                        ],
                        push: vec![],
                    },
                    groups,
                },
            );
        }
        g.pass(
            "Read final regional visibility census",
            Op::Counters {
                buffer: counts,
                first: 0,
                labels: vec![
                    "Visible counted region objects",
                    "Visible counted region pixels",
                ],
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdg::Storage;

    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn gpu_counts_only_final_visible_surfaces_once() -> Result<()> {
        let gpu = &mut crate::rhi::Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        // Occupy multiple mask words. Surface 34 is eligible but fully occluded. Visibility
        // IDs 1 and 32 occur more than once, ID 33 is outside the selected tag interval.
        let ids = [1u32, 32, 32, 33, 0, 1, 0, 0, 0, 32, 0, 0, 1, 257, 0, 0, 0];
        let mut graph = FrameGraph::new([ids.len() as u32, 1]);
        let pixels: Vec<_> = ids.iter().map(|&id| [id, 0u32]).collect();
        let source = graph.input(
            "Synthetic depth winners",
            bytemuck::cast_slice(&pixels).to_vec(),
        );
        let visibility = graph.resource("Final opaque visibility", Storage::Color);
        graph.pass(
            "Upload final IDs",
            Op::WritePixels {
                buffer: source,
                image: visibility,
            },
        );
        let mut counted = CountedSurfaces::decode(&serde_json::json!([10, 12]))?;
        for (tag, surface) in [(10, 0), (11, 31), (12, 32), (11, 33)] {
            counted.register_range(tag, surface, 1);
        }
        counted.count(&mut graph, visibility);
        let output = graph.input("Unused display", vec![0; ids.len() * 4]);
        graph.set_output(output);
        let frame = gpu.execute(graph.compile()?, &workers)?;
        assert_eq!(frame.counters["Visible counted region objects"], 2);
        assert_eq!(frame.counters["Visible counted region pixels"], 6);
        Ok(())
    }
}

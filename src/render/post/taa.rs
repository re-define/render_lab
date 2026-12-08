use super::*;
use crate::rdg::PassPhase;
use crate::rdg::{Access, Dispatch, Op, Shader};
use anyhow::ensure;
use bytemuck::{Pod, Zeroable};

#[derive(Default)]
pub struct TaaPostAlgorithm;

impl RenderAlgorithm for TaaPostAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "post.taa",
            label: "Temporal Anti-Aliasing (TAA)",
            module: RenderModuleKind::PostProcess,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(super::super::spirv!("taa.comp")),
            Shader::Compute(super::super::spirv!("taa_debug.comp")),
            Shader::Compute(super::super::spirv!("motion_view.comp")),
        ]);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    flags: [u32; 4],
    jitter: [f32; 4],
    history_stamp: [u32; 4],
}

impl PostProcessAlgorithm for TaaPostAlgorithm {
    fn resolve(
        &self,
        graph: &mut FrameGraph,
        frame: &TemporalFrame,
        inputs: Inputs,
    ) -> Result<Output> {
        use Access::{ComputeRead as R, ComputeSample as S, ComputeWrite as W};
        let [width, height] = graph.extent;
        let count = width
            .checked_mul(height)
            .ok_or_else(|| anyhow::anyhow!("TAA viewport overflow"))? as usize;
        ensure!(count != 0, "empty TAA viewport");

        let debug = frame.debug;
        let output_hdr = debug == DebugView::Off;
        let output = graph.local_buffer(
            if debug == DebugView::Off {
                "Temporal AA color"
            } else {
                "Temporal diagnostic color"
            },
            count * if output_hdr { 16 } else { 4 },
        );
        let groups = [width.div_ceil(8), height.div_ceil(8), 1];
        if debug == DebugView::Motion {
            let extent = graph.extent;
            graph.pass_in(
                PassPhase::Post,
                "Visualize motion vectors",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(crate::render::spirv!("motion_view.comp")),
                        bindings: vec![(inputs.motion, R), (output, W)],
                        push: bytemuck::bytes_of(&extent).to_vec(),
                    },
                    groups,
                },
            );
            return Ok(Output::DisplayDebug(output));
        }
        // Ping-pong double-buffered history per viewport (`ViewId`) and extent eliminates the
        // extra full-screen `taa_store.comp` copy pass.
        let view_mix = u64::from(frame.view_id().0).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let flip = (frame.history_slot() & 1) != 0;
        let hist_a = graph.history_buffer(
            "Temporal history color and depth A",
            u64::from_be_bytes(*b"TAAcolrA") ^ view_mix,
            16 + count * 16,
        );
        let hist_b = graph.history_buffer(
            "Temporal history color and depth B",
            u64::from_be_bytes(*b"TAAcolrB") ^ view_mix,
            16 + count * 16,
        );
        let tags_a = graph.history_buffer(
            "Temporal history surface tags A",
            u64::from_be_bytes(*b"TAAtagsA") ^ view_mix,
            count * 4,
        );
        let tags_b = graph.history_buffer(
            "Temporal history surface tags B",
            u64::from_be_bytes(*b"TAAtagsB") ^ view_mix,
            count * 4,
        );
        let (prev_history, next_history, prev_tags, next_tags) = if flip {
            (hist_b, hist_a, tags_b, tags_a)
        } else {
            (hist_a, hist_b, tags_a, tags_b)
        };
        let view = View {
            flags: [
                width,
                height,
                u32::from(frame.stationary_camera),
                debug as u32,
            ],
            jitter: [
                frame.jitter[0],
                frame.jitter[1],
                frame.jitter_delta[0],
                frame.jitter_delta[1],
            ],
            history_stamp: [
                frame.color_generation as u32,
                (frame.color_generation >> 32) as u32,
                1,
                u32::from(frame.reset),
            ],
        };
        let view = graph.input(
            "Temporal resolve settings",
            bytemuck::bytes_of(&view).to_vec(),
        );
        let shader: &'static [u8] = if output_hdr {
            super::super::spirv!("taa.comp")
        } else {
            super::super::spirv!("taa_debug.comp")
        };
        graph.pass_in(
            PassPhase::Post,
            if debug == DebugView::Reprojection {
                "Visualize temporal reprojection error"
            } else {
                "Temporal AA resolve"
            },
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings: vec![
                        (inputs.motion, R),
                        (inputs.depth, S),
                        (view, R),
                        (inputs.color, R),
                        (prev_history, R),
                        (prev_tags, R),
                        (output, W),
                        (next_history, W),
                        (next_tags, W),
                    ],
                    push: vec![],
                },
                groups,
            },
        );
        Ok(if output_hdr {
            Output::SceneRadiance(output)
        } else {
            Output::DisplayDebug(output)
        })
    }
}

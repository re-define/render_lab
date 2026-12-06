use super::*;
use crate::rdg::PassPhase;
use crate::rdg::{Access, Dispatch, Dlss, ImageDesc, ImageFormat, Op, Shader, Storage};

#[derive(Default)]
pub struct DlssPostAlgorithm;

impl RenderAlgorithm for DlssPostAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "post.dlss",
            label: "NVIDIA DLSS / DLAA",
            module: RenderModuleKind::PostProcess,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.push(Shader::Compute(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/dlss_input.comp.spv"
        ))));
    }
}

impl PostProcessAlgorithm for DlssPostAlgorithm {
    fn supports_upscaling(&self) -> bool {
        true
    }

    fn resolve(
        &self,
        graph: &mut FrameGraph,
        frame: &TemporalFrame,
        inputs: Inputs,
    ) -> Result<Output> {
        use Access::{ComputeRead as R, ComputeWrite as W};
        let input_extent = graph.extent;
        let output_extent = graph.output_extent();
        let image = |g: &mut FrameGraph, name, format, extent| {
            g.resource(name, Storage::Image(ImageDesc::new(extent, format)))
        };
        let buffer = |g: &mut FrameGraph, name, [width, height]: [u32; 2], stride| {
            g.local_buffer(name, width as usize * height as usize * stride)
        };
        let packed = buffer(graph, "DLSS packed input color", input_extent, 16);
        let vectors = buffer(graph, "DLSS motion vectors", input_extent, 4);
        let color = image(
            graph,
            "DLSS input color",
            ImageFormat::Rgba32Float,
            input_extent,
        );
        let motion = image(
            graph,
            "DLSS input motion",
            ImageFormat::Rg16Float,
            input_extent,
        );
        let output = image(
            graph,
            "DLSS output",
            ImageFormat::Rgba32Float,
            output_extent,
        );
        let groups = |extent: [u32; 2]| [extent[0].div_ceil(8), extent[1].div_ceil(8), 1];
        graph.pass_in(
            PassPhase::Post,
            "Prepare DLSS color and motion",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(include_bytes!(concat!(
                        env!("OUT_DIR"),
                        "/dlss_input.comp.spv"
                    ))),
                    bindings: vec![
                        (inputs.color, R),
                        (inputs.motion, R),
                        (packed, W),
                        (vectors, W),
                    ],
                    push: bytemuck::bytes_of(&input_extent).to_vec(),
                },
                groups: groups(input_extent),
            },
        );
        graph.pass(
            "Copy DLSS color image",
            Op::WritePixels {
                buffer: packed,
                image: color,
            },
        );
        graph.pass(
            "Copy DLSS motion image",
            Op::WritePixels {
                buffer: vectors,
                image: motion,
            },
        );
        graph.pass_in(
            PassPhase::Post,
            if frame.mode == Mode::Dlaa {
                "NVIDIA DLAA"
            } else {
                "NVIDIA DLSS Quality"
            },
            Op::Dlss(Dlss {
                color,
                depth: inputs.depth,
                motion,
                output,
                hdr: true,
                reset: frame.reset,
                jitter: frame.jitter,
            }),
        );
        let unpack = buffer(graph, "DLSS packed output color", output_extent, 16);
        graph.pass(
            "Copy DLSS output to frame color",
            Op::ReadPixels {
                image: output,
                buffer: unpack,
            },
        );
        Ok(Output::SceneRadiance(unpack))
    }
}

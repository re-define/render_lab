use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader, Storage},
    render::{
        FrameGraph,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        post::ToneMapAlgorithm,
        spirv,
    },
};
use Access::{ComputeRead as R, ComputeSample as S, ComputeWrite as W};

/// ACES filmic HDR-to-sRGB BGRA tone-mapping algorithm.
#[derive(Default)]
pub struct AcesToneMapAlgorithm;

impl RenderAlgorithm for AcesToneMapAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "tonemap.aces",
            label: "ACES Filmic Tone Mapping",
            module: RenderModuleKind::ToneMap,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("tone_map.comp")),
            Shader::Compute(spirv!("tone_map_image.comp")),
        ]);
    }
}

impl ToneMapAlgorithm for AcesToneMapAlgorithm {
    fn apply(
        &self,
        graph: &mut FrameGraph,
        _snapshot: &crate::render::Snapshot,
        hdr_color: Resource,
    ) -> Resource {
        tone_map(graph, hdr_color)
    }
}

pub(crate) fn tone_map(g: &mut FrameGraph, output: Resource) -> Resource {
    let [w, h] = g.output_extent();
    let ldr = g.resource(
        "Tone-mapped BGRA pixels",
        Storage::Buffer {
            bytes: w as usize * h as usize * 4,
            initial: None,
        },
    );
    let is_image = g.image_desc(output).is_some();
    if !is_image {
        g.prefer_local_buffer(output);
    }
    g.prefer_local_buffer(ldr);
    let (shader, input_access): (&'static [u8], Access) = if is_image {
        (spirv!("tone_map_image.comp"), S)
    } else {
        (spirv!("tone_map.comp"), R)
    };
    g.pass_in(
        PassPhase::Post,
        "Tone map linear scene color",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings: vec![(output, input_access), (ldr, W)],
                push: bytemuck::bytes_of(&[w, h]).to_vec(),
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
    ldr
}

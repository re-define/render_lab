use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader, Storage},
    render::{FrameGraph, spirv},
};
use Access::{ComputeRead as R, ComputeWrite as W};
pub(in crate::render) fn tone_map(g: &mut FrameGraph, output: Resource) -> Resource {
    let [w, h] = g.output_extent();
    let ldr = g.resource(
        "Tone-mapped BGRA pixels",
        Storage::Buffer {
            bytes: w as usize * h as usize * 4,
            initial: None,
        },
    );
    g.prefer_local_buffer(output);
    g.prefer_local_buffer(ldr);
    g.pass_in(
        PassPhase::Post,
        "Tone map linear scene color",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spirv!("tone_map.comp")),
                bindings: vec![(output, R), (ldr, W)],
                push: bytemuck::bytes_of(&[w, h]).to_vec(),
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
    ldr
}

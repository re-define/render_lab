use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{
        FrameGraph, Snapshot, lighting::FrameLighting, pipeline::modules::ShadowMaskSlot,
        visibility::ResolveInputs,
    },
};
use Access::{
    ComputeDisjointWrite as DW, ComputeRead as R, ComputeReadWrite as RW, ComputeSample as S,
    ComputeWrite as W,
};
use anyhow::Result;
pub(in crate::render) fn shade(
    g: &mut FrameGraph,
    s: &Snapshot,
    inputs: ResolveInputs,
    texture: Resource,
    background: u32,
    lighting: &FrameLighting,
) -> Result<Resource> {
    let [w, h] = s.extent;
    let count = w
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("viewport overflow"))? as usize;
    let ResolveInputs {
        ids,
        objects,
        addresses,
        camera: view,
        ..
    } = inputs;
    let output = g.local_buffer("Linear HDR scene color", count * 16);
    let models = &s.materials.kernels;
    let bins = g.input("Material shading bins", vec![0; 16 * models.len()]);
    // Classification and scattering contend on these counters for every
    // visible pixel. Keep atomics and the scattered pixel list on the GPU heap.
    g.prefer_local_buffer(bins);
    let args = g.local_buffer("Shading dispatches", 16 * models.len());
    let list = g.local_buffer("Visible pixel list", 4 * count);
    let classify = |shader, destination| Op::Compute {
        program: Dispatch {
            shader: Shader::Compute(shader),
            bindings: vec![(ids, S), (objects, R), (bins, RW), (destination, W)],
            push: bytemuck::bytes_of(&[w, h, background]).to_vec(),
        },
        groups: [w.div_ceil(8), h.div_ceil(8), 1],
    };
    g.pass_in(
        PassPhase::Bins,
        "Classify visible pixels",
        classify(spirv!("classify.comp"), output),
    );
    g.pass_in(
        PassPhase::Bins,
        "Allocate material bins",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spirv!("allocate.comp")),
                bindings: vec![(bins, RW), (args, W)],
                push: (models.len() as u32).to_ne_bytes().to_vec(),
            },
            groups: [1; 3],
        },
    );
    g.pass_in(
        PassPhase::Bins,
        "Scatter visible pixels",
        classify(spirv!("scatter.comp"), list),
    );
    let scene_lights = (s.scene.lights.present && models.iter().any(|k| k.scene_lit.is_some()))
        .then(|| s.scene.lights.bind(g));
    let mut neutral_shadow_mask = None;
    let pre_shade_mask = g.blackboard.get::<ShadowMaskSlot>().copied();
    // Skip indirect dispatches for material bins guaranteed to have zero instances in this scene,
    // while always keeping the zero-cost counter readback pass for telemetry compatibility.
    let mut active_bins: Option<u64> = (models.len() <= 64).then_some(0u64);
    if let Some(mask) = active_bins.as_mut() {
        for mat in s.scene.materials.values() {
            if let Ok(bin) = s.materials.bin(&mat.shading) {
                *mask |= 1u64 << bin;
            }
        }
        // Any instance without an explicit material (or empty default scenes) routes to bin 0 (PBR).
        if s.scene.instances.iter().any(|i| i.material.is_none())
            || s.scene
                .routes
                .materials
                .first()
                .is_some_and(Option::is_none)
        {
            *mask |= 1u64;
        }
    }
    for (index, model) in models.iter().enumerate() {
        let name = model.label;
        let mut shader = model.shader;
        let bin = u32::try_from(index)?;
        let bin_used = active_bins.is_none_or(|mask| (mask & (1u64 << index)) != 0);
        if bin_used {
            let mut bindings = vec![
                (ids, S),
                (objects, R),
                (list, R),
                (addresses, R),
                (view, R),
                (texture, R),
                // Each bin shades a disjoint partition of screen pixels -> no WAW barriers between bins.
                (output, DW),
                (bins, R),
            ];
            if let Some(inputs) = lighting.materials.iter().find(|inputs| inputs.bin == bin) {
                bindings.extend_from_slice(&inputs.bindings);
            } else if let (Some(table), Some(scene_lit)) = (scene_lights, model.scene_lit) {
                shader = scene_lit;
                bindings.push((table, R));
                let shadow_mask = pre_shade_mask.unwrap_or_else(|| {
                    *neutral_shadow_mask.get_or_insert_with(|| {
                        g.input(
                            "Unshadowed scene mask",
                            bytemuck::cast_slice(&[1.0f32; 4]).to_vec(),
                        )
                    })
                });
                bindings.push((shadow_mask, R));
            }
            g.pass_in(
                PassPhase::Shade,
                &format!("Shade {name}"),
                Op::ComputeIndirect {
                    program: Dispatch {
                        shader: Shader::Compute(shader),
                        bindings,
                        push: bin.to_ne_bytes().to_vec(),
                    },
                    args,
                    offset: u64::from(bin) * 16,
                },
            );
        }
        g.pass(
            &format!("Count {name}"),
            Op::Counters {
                buffer: bins,
                first: bin as usize * 4,
                labels: vec![name],
            },
        );
    }
    Ok(output)
}

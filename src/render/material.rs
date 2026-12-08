pub(in crate::render) mod atlas;
pub mod interface;
pub(in crate::render) mod streamed;
use super::*;
/// Shader resource order after the shared visibility-resolve bindings.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum LightingInput {
    Environment,
    EnvironmentControls,
    Direct,
    DirectControls,
    IndirectDiffuse,
    SceneLights,
    ShadowMask,
}
impl LightingInput {
    pub const DIRECT_DIFFUSE: &'static [Self] =
        &[Self::Direct, Self::DirectControls, Self::IndirectDiffuse];
    pub const INDIRECT: &'static [Self] = &[Self::DirectControls, Self::IndirectDiffuse];
    pub const IBL: &'static [Self] = &[Self::Environment, Self::EnvironmentControls];
}

/// Each entry is a compute kernel with the per-pixel resolve ABI in shaders/materials/resolve.slang.
/// A frame snapshot retains the registry used to assign its GPU bin indices.
#[derive(Clone)]
pub struct MaterialPrograms {
    pub(super) kernels: Vec<MaterialKernel>,
}

/// A visibility-resolve compute kernel writing linear RGBA32F at binding 6.
pub type MaterialCode = &'static [u8];
macro_rules! spirv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}
pub(crate) use spirv;

pub(crate) use spirv as material_code;

#[derive(Clone)]
pub(super) struct MaterialKernel {
    key: Shading,
    lighting: &'static [LightingInput],
    pub label: &'static str,
    pub shader: MaterialCode,
}
impl Default for MaterialPrograms {
    fn default() -> Self {
        Self {
            kernels: vec![
                MaterialKernel {
                    key: Shading::Pbr,
                    lighting: &[],
                    label: "PBR pixels",
                    shader: material_code!("pbr.comp"),
                },
                MaterialKernel {
                    key: Shading::Toon,
                    lighting: &[],
                    label: "Toon pixels",
                    shader: material_code!("toon.comp"),
                },
            ],
        }
    }
}
impl MaterialPrograms {
    pub(crate) fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        for kernel in &self.kernels {
            shaders.push(Shader::Compute(kernel.shader));
        }
    }
    pub fn has_program(&self, name: &str) -> bool {
        self.kernels.iter().any(|k| k.label == name)
    }
    /// Returns the stable identifier to store in Material::shading. The GPU bin number
    /// belongs to this registry and is never serialized into the scene.
    pub fn register(&mut self, name: &'static str, spirv: MaterialCode) -> Result<Shading> {
        self.register_kernel(name, spirv, &[])
    }

    pub fn register_if_absent(
        &mut self,
        name: &'static str,
        spirv: MaterialCode,
    ) -> Result<Shading> {
        if let Some(existing) = self.kernels.iter().find(|k| k.label == name) {
            return Ok(existing.key.clone());
        }
        self.register(name, spirv)
    }

    pub fn register_lighting(
        &mut self,
        name: &'static str,
        shader: MaterialCode,
        inputs: &'static [LightingInput],
    ) -> Result<Shading> {
        ensure!(
            inputs
                .iter()
                .enumerate()
                .all(|(i, input)| !inputs[..i].contains(input)),
            "duplicate lighting input for {name}"
        );
        self.register_kernel(name, shader, inputs)
    }

    pub(crate) fn lighting(&self) -> impl Iterator<Item = (u32, &str, &[LightingInput])> {
        self.kernels
            .iter()
            .enumerate()
            .filter(|(_, kernel)| !kernel.lighting.is_empty())
            .map(|(bin, kernel)| (bin as u32, kernel.label, kernel.lighting))
    }

    fn register_kernel(
        &mut self,
        name: &'static str,
        shader: MaterialCode,
        lighting: &'static [LightingInput],
    ) -> Result<Shading> {
        ensure!(
            !name.trim().is_empty() && !self.kernels.iter().any(|k| k.label == name),
            "duplicate or empty shading program name"
        );
        validate_material_spirv(shader)?;
        let id = Shading::Custom(name.into());
        self.kernels.push(MaterialKernel {
            key: id.clone(),
            lighting,
            label: name,
            shader,
        });
        Ok(id)
    }
    pub(crate) fn bin(&self, id: &Shading) -> Result<u32> {
        self.kernels
            .iter()
            .position(|k| &k.key == id)
            .ok_or_else(|| anyhow::anyhow!("unregistered material program {id:?}"))?
            .try_into()
            .map_err(Into::into)
    }
}

pub(in crate::render) mod bindings;
mod shading;
pub(crate) use bindings::{MaterialBindings, ShadeItem, SurfaceInstance};
pub(in crate::render) use shading::shade;

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::rdg::Shader;
    shaders.extend([
        Shader::Compute(spirv!("allocate.comp")),
        Shader::Compute(spirv!("scatter.comp")),
        Shader::Compute(spirv!("classify.comp")),
    ]);
}

/// Validate the visibility-resolve material ABI (GLCompute, entry `main`, set 0 only,
/// and binding 6 holding a linear `vec4<f32>[]` pixel output buffer).
/// Kept in `render::material` rather than `rdg` so the render graph remains domain-agnostic.
fn validate_material_spirv(bytes: &[u8]) -> Result<()> {
    let stage = crate::rdg::reflect_spirv(bytes)?;
    ensure!(
        stage.execution_model == 5 && stage.entry_point == "main",
        "material SPIR-V must be GLCompute with entry point main"
    );
    ensure!(
        stage.runtime_array_layout(0, 6)
            == Some(crate::rdg::RuntimeArrayLayout {
                stride: 16,
                components: 4,
                scalar_bytes: 4,
                scalar: crate::rdg::ScalarKind::Float,
            }),
        "material binding 6 must hold a linear RGBA32F pixel array"
    );
    ensure!(
        stage.descriptor_sets().all(|set| set == 0),
        "material SPIR-V must only use descriptor set 0"
    );
    Ok(())
}

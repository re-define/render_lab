use super::*;
use device::{COLOR, DEPTH, Gpu};
use std::sync::{Mutex, OnceLock, RwLock};
use vulkanalia::vk::KhrRayTracingPipelineExtensionDeviceCommands;

type Variant = (Shader, usize);
#[derive(Default)]
struct PipelineSlot {
    value: OnceLock<Arc<Pipeline>>,
    init: Mutex<()>,
}

#[derive(Clone, Copy, Default)]
pub struct PipelineWarmup {
    pub created: usize,
    pub elapsed_ms: f64,
}

/// Device-local pipelines may be created while the RHI retires or records a previous frame.
pub(crate) struct PipelineLibrary {
    gpu: Arc<Gpu>,
    stride: u32,
    slots: RwLock<HashMap<Variant, Arc<PipelineSlot>>>,
}
impl PipelineLibrary {
    pub(super) fn new(gpu: Arc<Gpu>, stride: u32) -> Self {
        Self {
            gpu,
            stride,
            slots: RwLock::default(),
        }
    }
    pub(super) fn get(&self, key: Variant) -> Option<Arc<Pipeline>> {
        let slots = self.slots.read().unwrap();
        slots
            .get(&key)
            .and_then(|s| s.value.get().cloned())
            .or_else(|| {
                let reflected = key.0.reflected_binding_count().ok()?;
                (reflected <= key.1)
                    .then(|| slots.get(&(key.0, reflected))?.value.get().cloned())
                    .flatten()
            })
    }
    fn is_warm(slots: &HashMap<Variant, Arc<PipelineSlot>>, key: Variant) -> bool {
        slots.get(&key).is_some_and(|s| s.value.get().is_some())
            || key.0.reflected_binding_count().ok().is_some_and(|r| {
                r <= key.1
                    && slots
                        .get(&(key.0, r))
                        .is_some_and(|s| s.value.get().is_some())
            })
    }
    pub(crate) fn warm_shaders(
        &self,
        shaders: &[Shader],
        pool: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        let variants = shaders
            .iter()
            .map(|&shader| Ok((shader, shader.reflected_binding_count()?)))
            .collect::<Result<Vec<_>>>()?;
        self.warm(variants.into_iter(), pool)
    }
    pub(crate) fn warm_plan(
        &self,
        plan: &FramePlan,
        pool: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        if !self.gpu.ray_caps.inline {
            ensure!(
                !plan
                    .graph()
                    .passes
                    .iter()
                    .any(|p| matches!(p.op, Op::RayQuery { .. })),
                "compute ray queries require VK_KHR_ray_query"
            );
        }
        let variants = plan
            .graph()
            .passes
            .iter()
            .filter_map(|p| p.op.program())
            .map(|d| (d.shader, d.bindings.len()));
        self.warm(variants, pool)
    }
    fn warm(
        &self,
        variants: impl Iterator<Item = Variant>,
        pool: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        let missing: std::collections::HashSet<_> = {
            let slots = self.slots.read().unwrap();
            variants
                .filter(|&key| !Self::is_warm(&slots, key))
                .collect()
        };
        if missing.is_empty() {
            return Ok(Default::default());
        }
        let jobs = {
            let mut slots = self.slots.write().unwrap();
            missing
                .into_iter()
                .map(|key| (key, slots.entry(key).or_default().clone()))
                .collect::<Vec<_>>()
        };
        let started = Instant::now();
        let created = pool.install(|| {
            jobs.into_par_iter()
                .map(|((shader, count), slot)| {
                    let _guard = slot.init.lock().unwrap();
                    if slot.value.get().is_some() {
                        return Ok::<_, anyhow::Error>(0);
                    }
                    let pipe = Pipeline::new(&self.gpu, shader, count, self.stride)?;
                    slot.value.get_or_init(|| Arc::new(pipe));
                    Ok(1)
                })
                .sum::<Result<usize>>()
        })?;
        Ok(PipelineWarmup {
            created,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.,
        })
    }
}
struct Module<'a>(&'a vulkanalia::Device, vk::ShaderModule);
impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_shader_module(self.1, None) }
    }
}
pub(super) struct Pipeline(pub Arc<Gpu>, pub vk::Pipeline, pub Option<ray::ShaderTable>);
impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { self.0.dev.destroy_pipeline(self.1, None) }
    }
}
impl Pipeline {
    pub fn new(g: &Arc<Gpu>, shader: Shader, binding_count: usize, stride: u32) -> Result<Self> {
        ensure!(
            binding_count <= g.heap.max_push_data_size as usize / 4,
            "too many descriptor bindings"
        );
        ensure!(
            !shader.supports_clusters() || g.ray_caps.clusters,
            "cluster ray pipelines unavailable"
        );
        unsafe {
            let d = &g.dev;
            let mapping = (0..binding_count)
                .map(|i| vk::DescriptorSetAndBindingMappingEXT {
                    first_binding: i as u32,
                    binding_count: 1,
                    resource_mask: vk::SpirvResourceTypeFlagsEXT::ALL,
                    source: vk::DescriptorMappingSourceEXT::HEAP_WITH_PUSH_INDEX,
                    source_data: vk::DescriptorMappingSourceDataEXT {
                        push_index: vk::DescriptorMappingSourcePushIndexEXT {
                            push_offset: 4 * i as u32,
                            heap_index_stride: stride,
                            heap_array_stride: stride,
                            ..Default::default()
                        },
                    },
                    ..Default::default()
                })
                .collect::<Vec<_>>();
            let map = vk::ShaderDescriptorSetAndBindingMappingInfoEXT {
                mapping_count: mapping.len() as u32,
                mappings: mapping.as_ptr(),
                ..Default::default()
            };
            let shaders = match shader {
                Shader::Compute(cs) => vec![(vk::ShaderStageFlags::COMPUTE, cs)],
                Shader::Mesh(m, f) | Shader::MeshRaster(m, f, _) => {
                    vec![
                        (vk::ShaderStageFlags::MESH_EXT, m),
                        (vk::ShaderStageFlags::FRAGMENT, f),
                    ]
                }
                Shader::ClusterShadows(generation, miss, any) => vec![
                    (vk::ShaderStageFlags::RAYGEN_KHR, generation),
                    (vk::ShaderStageFlags::MISS_KHR, miss),
                    (vk::ShaderStageFlags::ANY_HIT_KHR, any),
                ],
                Shader::ClusterRays(generation, miss, any, closest) => vec![
                    (vk::ShaderStageFlags::RAYGEN_KHR, generation),
                    (vk::ShaderStageFlags::MISS_KHR, miss),
                    (vk::ShaderStageFlags::ANY_HIT_KHR, any),
                    (vk::ShaderStageFlags::CLOSEST_HIT_KHR, closest),
                ],
                Shader::RayTracing(generation, miss, closest) => vec![
                    (vk::ShaderStageFlags::RAYGEN_KHR, generation),
                    (vk::ShaderStageFlags::MISS_KHR, miss),
                    (vk::ShaderStageFlags::CLOSEST_HIT_KHR, closest),
                ],
            };
            let mut modules = vec![];
            let mut stages = vec![];
            for (stage, bytes) in shaders {
                ensure!(
                    bytes.len() >= 20 && bytes.len().is_multiple_of(4),
                    "invalid SPIR-V length"
                );
                let code = bytes
                    .chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let module = d.create_shader_module(
                    &vk::ShaderModuleCreateInfo {
                        code_size: bytes.len(),
                        code: code.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )?;
                modules.push(Module(d, module));
                let mut s = vk::PipelineShaderStageCreateInfo::builder()
                    .module(module)
                    .name(b"main\0")
                    .stage(stage)
                    .build();
                s.next = (&map as *const vk::ShaderDescriptorSetAndBindingMappingInfoEXT).cast();
                stages.push(s);
            }
            let mut flags = vk::PipelineCreateFlags2CreateInfo::builder()
                .flags(vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT);
            let pipe = match shader {
                Shader::Compute(_) => {
                    let info = vk::ComputePipelineCreateInfo::builder()
                        .stage(stages[0])
                        .push_next(&mut flags)
                        .build();
                    let pipe = d
                        .create_compute_pipelines(g.pipeline_cache.raw(), &[info], None)?
                        .0[0];
                    g.pipeline_cache.record_compilation();
                    pipe
                }
                Shader::Mesh(..) | Shader::MeshRaster(..) => {
                    let (color_format, blend_mode) = match shader {
                        Shader::MeshRaster(_, _, state) => {
                            let (format, _) = Image::format_aspect(state.color.into());
                            let available = g
                                .instance()
                                .get_physical_device_format_properties(g.physical, format)
                                .optimal_tiling_features;
                            let mut needed = vk::FormatFeatureFlags::COLOR_ATTACHMENT;
                            if state.blend != RasterBlend::Replace {
                                needed |= vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
                            }
                            ensure!(
                                available.contains(needed),
                                "raster color format {format:?} does not support {blend:?}",
                                blend = state.blend
                            );
                            (format, state.blend)
                        }
                        _ => (COLOR, RasterBlend::Replace),
                    };
                    let viewport = vk::PipelineViewportStateCreateInfo::builder()
                        .viewport_count(1)
                        .scissor_count(1);
                    let raster = vk::PipelineRasterizationStateCreateInfo::builder()
                        .polygon_mode(vk::PolygonMode::FILL)
                        .line_width(1.);
                    let ms = vk::PipelineMultisampleStateCreateInfo::builder()
                        .rasterization_samples(vk::SampleCountFlags::_1);
                    let depth = vk::PipelineDepthStencilStateCreateInfo::builder()
                        .depth_test_enable(true)
                        .depth_write_enable(shader.depth_writes())
                        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
                    let attachment = vk::PipelineColorBlendAttachmentState::builder()
                        .color_write_mask(vk::ColorComponentFlags::all());
                    let attachment = match blend_mode {
                        RasterBlend::Replace => attachment,
                        RasterBlend::SourceOver => attachment
                            .blend_enable(true)
                            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                            .src_alpha_blend_factor(vk::BlendFactor::ONE)
                            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
                        RasterBlend::Additive => attachment
                            .blend_enable(true)
                            .src_color_blend_factor(vk::BlendFactor::ONE)
                            .dst_color_blend_factor(vk::BlendFactor::ONE)
                            .src_alpha_blend_factor(vk::BlendFactor::ONE)
                            .dst_alpha_blend_factor(vk::BlendFactor::ONE),
                    };
                    let attachments = [attachment.build()];
                    let blend =
                        vk::PipelineColorBlendStateCreateInfo::builder().attachments(&attachments);
                    let dynamic = vk::PipelineDynamicStateCreateInfo::builder()
                        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
                    let colors = [color_format];
                    let mut rendering = vk::PipelineRenderingCreateInfo::builder()
                        .color_attachment_formats(&colors)
                        .depth_attachment_format(DEPTH);
                    let mut info = vk::GraphicsPipelineCreateInfo::builder()
                        .stages(&stages)
                        .viewport_state(&viewport)
                        .rasterization_state(&raster)
                        .multisample_state(&ms)
                        .depth_stencil_state(&depth)
                        .color_blend_state(&blend)
                        .dynamic_state(&dynamic)
                        .push_next(&mut flags)
                        .push_next(&mut rendering)
                        .build();
                    info.vertex_input_state = std::ptr::null();
                    info.input_assembly_state = std::ptr::null();
                    let pipe = d
                        .create_graphics_pipelines(g.pipeline_cache.raw(), &[info], None)?
                        .0[0];
                    g.pipeline_cache.record_compilation();
                    pipe
                }
                Shader::RayTracing(..) | Shader::ClusterShadows(..) | Shader::ClusterRays(..) => {
                    ensure!(
                        g.ray_caps.pipeline,
                        "RT experiment requires VK_KHR_ray_tracing_pipeline"
                    );
                    let unused = vk::SHADER_UNUSED_KHR;
                    let closest = match shader {
                        Shader::RayTracing(..) => 2,
                        Shader::ClusterRays(..) => 3,
                        _ => unused,
                    };
                    let groups = [0, 1, 2].map(|index| {
                        let hit = index == 2;
                        vk::RayTracingShaderGroupCreateInfoKHR::builder()
                            .type_(if hit {
                                vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP
                            } else {
                                vk::RayTracingShaderGroupTypeKHR::GENERAL
                            })
                            .general_shader(if hit { unused } else { index })
                            .closest_hit_shader(if hit { closest } else { unused })
                            .any_hit_shader(if hit && shader.supports_clusters() {
                                index
                            } else {
                                unused
                            })
                            .intersection_shader(unused)
                            .build()
                    });
                    let mut info = vk::RayTracingPipelineCreateInfoKHR::builder()
                        .stages(&stages)
                        .groups(&groups)
                        .max_pipeline_ray_recursion_depth(1)
                        .push_next(&mut flags);
                    let mut cluster =
                        vk::RayTracingPipelineClusterAccelerationStructureCreateInfoNV::builder()
                            .allow_cluster_acceleration_structure(true);
                    if shader.supports_clusters() {
                        info = info.push_next(&mut cluster);
                    }
                    let pipe = d
                        .create_ray_tracing_pipelines_khr(
                            vk::DeferredOperationKHR::null(),
                            g.pipeline_cache.raw(),
                            &[info],
                            None,
                        )?
                        .0[0];
                    g.pipeline_cache.record_compilation();
                    pipe
                }
            };
            let mut result = Self(g.clone(), pipe, None);
            if matches!(
                shader,
                Shader::RayTracing(..) | Shader::ClusterShadows(..) | Shader::ClusterRays(..)
            ) {
                result.2 = Some(ray::ShaderTable::new(g, pipe)?);
            }
            Ok(result)
        }
    }
}

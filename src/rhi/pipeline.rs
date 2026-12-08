use super::*;
use device::Gpu;
use std::sync::{Mutex, OnceLock, RwLock};
use vulkanalia::vk::KhrRayTracingPipelineExtensionDeviceCommands;

/// Full pipeline cache key: shader binary identity, heap binding count, and (for graphics
/// passes) declarative attachment formats, rasterization, depth, and blending state.
pub(super) type PipelineKey = (Shader, usize, Option<GraphicsPipelineDesc>);

/// Resolve the effective [`GraphicsPipelineDesc`] for a pass (`Some` for `Op::Draw`, `None` otherwise).
pub(super) fn pass_pipeline_key(graph: &Graph, pass: &Pass) -> Option<PipelineKey> {
    let program = pass.op.program()?;
    let gfx = match &pass.op {
        Op::Draw { color, depth, .. } => {
            let desc = pass.pipeline_desc.unwrap_or_else(|| GraphicsPipelineDesc {
                color_format: graph
                    .image_desc(*color)
                    .map_or(ImageFormat::Visibility, |d| d.format),
                depth_format: graph.image_desc(*depth).map(|d| d.format),
                ..Default::default()
            });
            Some(desc)
        }
        _ => None,
    };
    Some((program.shader, program.bindings.len(), gfx))
}

#[derive(Default)]
struct PipelineSlot {
    value: OnceLock<Arc<Pipeline>>,
    init: Mutex<()>,
}

/// Device-local pipelines may be created while the RHI retires or records a previous frame.
pub struct PipelineLibrary {
    gpu: Option<Arc<Gpu>>,
    stride: u32,
    slots: RwLock<HashMap<PipelineKey, Arc<PipelineSlot>>>,
}
impl PipelineLibrary {
    pub(super) fn new(gpu: Arc<Gpu>, stride: u32) -> Self {
        Self {
            gpu: Some(gpu),
            stride,
            slots: RwLock::default(),
        }
    }

    /// Headless no-op library used by [`super::NullRhiBackend`]; never touches Vulkan.
    pub(crate) fn noop() -> Self {
        Self {
            gpu: None,
            stride: 0,
            slots: RwLock::default(),
        }
    }

    fn canonical_key(key: PipelineKey) -> PipelineKey {
        match key.0.reflected_binding_count() {
            Ok(reflected) if reflected <= key.1 => (key.0, reflected, key.2),
            _ => key,
        }
    }

    pub(super) fn get(&self, key: PipelineKey) -> Option<Arc<Pipeline>> {
        let canonical = Self::canonical_key(key);
        let slots = self.slots.read().unwrap();
        slots
            .get(&canonical)
            .and_then(|s| s.value.get().cloned())
            .or_else(|| slots.get(&key).and_then(|s| s.value.get().cloned()))
    }
    fn is_warm(slots: &HashMap<PipelineKey, Arc<PipelineSlot>>, key: PipelineKey) -> bool {
        let canonical = Self::canonical_key(key);
        slots
            .get(&canonical)
            .is_some_and(|s| s.value.get().is_some())
            || slots.get(&key).is_some_and(|s| s.value.get().is_some())
    }
    pub fn warm_shaders(
        &self,
        shaders: &[Shader],
        pool: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        let Some(gpu) = &self.gpu else {
            return Ok(Default::default());
        };
        let variants = shaders
            .iter()
            .copied()
            .filter(|shader| match shader {
                Shader::RayTracing(..) => gpu.ray_caps.pipeline,
                Shader::ClusterShadows(..) | Shader::ClusterRays(..) => {
                    gpu.ray_caps.pipeline && gpu.ray_caps.clusters
                }
                Shader::Compute(..)
                | Shader::Mesh(..)
                | Shader::VertexFragment(..)
                | Shader::TaskMesh(..) => true,
            })
            .map(|shader| {
                let gfx = shader.is_graphics().then(GraphicsPipelineDesc::default);
                Ok((shader, shader.reflected_binding_count()?, gfx))
            })
            .collect::<Result<Vec<_>>>()?;
        self.warm(variants.into_iter(), pool)
    }
    pub fn warm_plan(
        &self,
        plan: &FrameSubmission,
        pool: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        let Some(gpu) = &self.gpu else {
            return Ok(Default::default());
        };
        if !gpu.ray_caps.inline {
            ensure!(
                !plan
                    .graph()
                    .passes
                    .iter()
                    .any(|p| matches!(p.op, Op::RayQuery { .. })),
                "compute ray queries require VK_KHR_ray_query"
            );
        }
        let graph = plan.graph();
        let variants = graph
            .passes
            .iter()
            .filter_map(|p| pass_pipeline_key(graph, p));
        self.warm(variants, pool)
    }
    fn warm(
        &self,
        variants: impl Iterator<Item = PipelineKey>,
        pool: &rayon::ThreadPool,
    ) -> Result<PipelineWarmup> {
        let Some(gpu) = &self.gpu else {
            return Ok(Default::default());
        };
        let missing: std::collections::HashSet<_> = {
            let slots = self.slots.read().unwrap();
            variants
                .map(Self::canonical_key)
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
                .map(|((shader, count, gfx), slot)| {
                    let _guard = slot.init.lock().unwrap();
                    if slot.value.get().is_some() {
                        return Ok::<_, anyhow::Error>(0);
                    }
                    let pipe = Pipeline::new(gpu, shader, count, gfx, self.stride)?;
                    slot.value.get_or_init(|| Arc::new(pipe));
                    Ok(1)
                })
                .sum::<Result<usize>>()
        })?;
        if created > 0 {
            gpu.pipeline_cache.flush_if_dirty(&gpu.dev);
        }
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
    pub fn new(
        g: &Arc<Gpu>,
        shader: Shader,
        binding_count: usize,
        graphics_desc: Option<GraphicsPipelineDesc>,
        stride: u32,
    ) -> Result<Self> {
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
            let linear_sampler = vk::SamplerCreateInfo::builder()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(vk::LOD_CLAMP_NONE)
                .build();
            let mut mapping = (0..binding_count)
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
            // Embedded immutable trilinear clamp-to-edge sampler at (set = 1, binding = 0)
            // so TextureCube/Texture2D shaders use hardware filtering without a sampler heap.
            mapping.push(vk::DescriptorSetAndBindingMappingEXT {
                descriptor_set: 1,
                first_binding: 0,
                binding_count: 1,
                resource_mask: vk::SpirvResourceTypeFlagsEXT::SAMPLER,
                source: vk::DescriptorMappingSourceEXT::HEAP_WITH_CONSTANT_OFFSET,
                source_data: vk::DescriptorMappingSourceDataEXT {
                    constant_offset: vk::DescriptorMappingSourceConstantOffsetEXT {
                        embedded_sampler: &linear_sampler,
                        ..Default::default()
                    },
                },
                ..Default::default()
            });
            let map = vk::ShaderDescriptorSetAndBindingMappingInfoEXT {
                mapping_count: mapping.len() as u32,
                mappings: mapping.as_ptr(),
                ..Default::default()
            };
            let shaders = match shader {
                Shader::Compute(cs) => vec![(vk::ShaderStageFlags::COMPUTE, cs)],
                Shader::VertexFragment(v, f) => {
                    vec![
                        (vk::ShaderStageFlags::VERTEX, v),
                        (vk::ShaderStageFlags::FRAGMENT, f),
                    ]
                }
                Shader::TaskMesh(t, m, f) => {
                    vec![
                        (vk::ShaderStageFlags::TASK_EXT, t),
                        (vk::ShaderStageFlags::MESH_EXT, m),
                        (vk::ShaderStageFlags::FRAGMENT, f),
                    ]
                }
                Shader::Mesh(m, f) => {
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
                Shader::Mesh(..) | Shader::VertexFragment(..) | Shader::TaskMesh(..) => {
                    let desc = graphics_desc.unwrap_or_default();
                    let polygon_mode = match desc.polygon_mode {
                        PolygonMode::Fill => vk::PolygonMode::FILL,
                        PolygonMode::Line => vk::PolygonMode::LINE,
                    };
                    let cull_mode = match desc.cull_mode {
                        CullMode::None => vk::CullModeFlags::NONE,
                        CullMode::Front => vk::CullModeFlags::FRONT,
                        CullMode::Back => vk::CullModeFlags::BACK,
                    };
                    let depth_compare_op = match desc.depth_compare {
                        CompareOp::Never => vk::CompareOp::NEVER,
                        CompareOp::Less => vk::CompareOp::LESS,
                        CompareOp::Equal => vk::CompareOp::EQUAL,
                        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
                        CompareOp::Greater => vk::CompareOp::GREATER,
                        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
                        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
                        CompareOp::Always => vk::CompareOp::ALWAYS,
                    };
                    let viewport = vk::PipelineViewportStateCreateInfo::builder()
                        .viewport_count(1)
                        .scissor_count(1);
                    let raster = vk::PipelineRasterizationStateCreateInfo::builder()
                        .polygon_mode(polygon_mode)
                        .cull_mode(cull_mode)
                        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                        .line_width(1.);
                    let ms = vk::PipelineMultisampleStateCreateInfo::builder()
                        .rasterization_samples(vk::SampleCountFlags::_1);
                    let depth = vk::PipelineDepthStencilStateCreateInfo::builder()
                        .depth_test_enable(desc.depth_test)
                        .depth_write_enable(desc.depth_write)
                        .depth_compare_op(depth_compare_op);
                    let attachment = match desc.blend_mode {
                        BlendMode::Opaque => vk::PipelineColorBlendAttachmentState::builder()
                            .color_write_mask(vk::ColorComponentFlags::all()),
                        BlendMode::AlphaBlend => vk::PipelineColorBlendAttachmentState::builder()
                            .blend_enable(true)
                            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                            .color_blend_op(vk::BlendOp::ADD)
                            .src_alpha_blend_factor(vk::BlendFactor::ONE)
                            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                            .alpha_blend_op(vk::BlendOp::ADD)
                            .color_write_mask(vk::ColorComponentFlags::all()),
                        BlendMode::Additive => vk::PipelineColorBlendAttachmentState::builder()
                            .blend_enable(true)
                            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                            .dst_color_blend_factor(vk::BlendFactor::ONE)
                            .color_blend_op(vk::BlendOp::ADD)
                            .src_alpha_blend_factor(vk::BlendFactor::ONE)
                            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                            .alpha_blend_op(vk::BlendOp::ADD)
                            .color_write_mask(vk::ColorComponentFlags::all()),
                    };
                    let attachments = [attachment.build()];
                    let blend =
                        vk::PipelineColorBlendStateCreateInfo::builder().attachments(&attachments);
                    let dynamic = vk::PipelineDynamicStateCreateInfo::builder()
                        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
                    let colors = [Image::format_aspect(desc.color_format).0];
                    let depth_format = desc
                        .depth_format
                        .map_or(vk::Format::UNDEFINED, |f| Image::format_aspect(f).0);
                    let mut rendering = vk::PipelineRenderingCreateInfo::builder()
                        .color_attachment_formats(&colors)
                        .depth_attachment_format(depth_format);
                    let vertex_input = vk::PipelineVertexInputStateCreateInfo::builder();
                    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::builder()
                        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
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
                    if matches!(shader, Shader::VertexFragment(..)) {
                        info.vertex_input_state = &*vertex_input;
                        info.input_assembly_state = &*input_assembly;
                    } else {
                        info.vertex_input_state = std::ptr::null();
                        info.input_assembly_state = std::ptr::null();
                    }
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

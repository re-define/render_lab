use super::allocator::{Allocator, Backing, Target};
use super::*;
use anyhow::{anyhow, bail};
use std::ffi::CStr;
use vulkanalia::loader::{LIBRARY, LibloadingLoader, Loader};

struct InstanceOwner {
    instance: vulkanalia::Instance,
    _entry: vulkanalia::Entry,
}
impl Drop for InstanceOwner {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) }
    }
}
/// Keeps the loader and instance alive through the last device call, including vendor shutdown.
pub(super) struct DeviceOwner {
    pub(super) dev: vulkanalia::Device,
    instance: InstanceOwner,
}
impl DeviceOwner {
    pub(super) fn instance(&self) -> &vulkanalia::Instance {
        &self.instance.instance
    }
}
impl Drop for DeviceOwner {
    fn drop(&mut self) {
        unsafe { self.dev.destroy_device(None) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageAliasReq {
    pub size: u64,
    pub alignment: u64,
    pub memory_type: u32,
}

/// Discovered Vulkan queue family indices for graphics, dedicated async compute, and DMA transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueFamilies {
    pub graphics: u32,
    pub compute: u32,
    pub transfer: u32,
    pub has_dedicated_compute: bool,
    pub has_dedicated_transfer: bool,
}

pub(super) struct Gpu {
    pub dev: vulkanalia::Device,
    pub queues: Vec<vk::Queue>,
    pub queue_family_for_queue: Vec<u32>,
    pub unique_queue_families: Vec<u32>,
    pub queue_stage_masks: Vec<vk::PipelineStageFlags2>,
    pub queue_families: QueueFamilies,
    pub physical: vk::PhysicalDevice,
    pub family: u32,
    pub name: String,
    pub stream_adapter: Option<[u8; 8]>,
    pub checkpoints: bool,
    pub memory_budget: bool,
    pub memory_priority: bool,
    pub display_timing: bool,
    pub explicit_queue_count: bool,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub allocator: std::sync::Mutex<Allocator>,
    pub image_req_cache:
        std::sync::Mutex<HashMap<(ImageDesc, vk::ImageUsageFlags), Option<ImageAliasReq>>>,
    pub limits: vk::PhysicalDeviceLimits,
    pub heap: vk::PhysicalDeviceDescriptorHeapPropertiesEXT,
    pub timestamp_bits: u32,
    pub common_clock: bool,
    pub ray: Option<RayProperties>,
    pub ray_caps: RayCapabilities,
    pub ngx: Option<ngx::Context>,
    pub dlss_unavailable: Option<String>,
    pub buffer_atomic64: bool,
    pub pipeline_cache: super::pipeline_cache::PipelineCache,
    owner: Arc<DeviceOwner>,
}

fn supported_stages_for_flags(flags: vk::QueueFlags) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    let mut stages = S::TOP_OF_PIPE
        | S::BOTTOM_OF_PIPE
        | S::ALL_COMMANDS
        | S::ALL_TRANSFER
        | S::COPY
        | S::CLEAR
        | S::HOST;
    if flags.contains(vk::QueueFlags::COMPUTE) {
        stages |= S::DRAW_INDIRECT
            | S::COMPUTE_SHADER
            | S::ACCELERATION_STRUCTURE_BUILD_KHR
            | S::RAY_TRACING_SHADER_KHR;
    }
    if flags.contains(vk::QueueFlags::GRAPHICS) {
        stages |= S::ALL_GRAPHICS
            | S::DRAW_INDIRECT
            | S::VERTEX_INPUT
            | S::VERTEX_SHADER
            | S::TASK_SHADER_EXT
            | S::MESH_SHADER_EXT
            | S::FRAGMENT_SHADER
            | S::EARLY_FRAGMENT_TESTS
            | S::LATE_FRAGMENT_TESTS
            | S::COLOR_ATTACHMENT_OUTPUT
            | S::BLIT
            | S::RESOLVE;
    }
    stages
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.allocator.get_mut().unwrap().trim_standby(&self.dev, 0);
        self.pipeline_cache.flush_and_destroy(&self.dev);
    }
}

pub(super) struct RayProperties {
    pub clusters: Option<vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV>,
    pub partitioned: Option<vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV>,
    pub pipeline: vk::PhysicalDeviceRayTracingPipelinePropertiesKHR,
    pub acceleration: vk::PhysicalDeviceAccelerationStructurePropertiesKHR,
}
static DISPLAY_TIMING_EXTENSIONS: [vk::ExtensionName; 3] = [
    vk::EXT_PRESENT_TIMING_EXTENSION.name,
    vk::KHR_PRESENT_ID2_EXTENSION.name,
    vk::KHR_CALIBRATED_TIMESTAMPS_EXTENSION.name,
];

impl Gpu {
    pub fn instance(&self) -> &vulkanalia::Instance {
        self.owner.instance()
    }

    pub(super) fn transient_image_req(
        &self,
        desc: ImageDesc,
        usage: vk::ImageUsageFlags,
    ) -> Option<ImageAliasReq> {
        if desc
            .extent
            .iter()
            .any(|&d| d == 0 || d > self.limits.max_image_dimension_2d)
        {
            return None;
        }
        let key = (desc, usage);
        if let Some(&cached) = self.image_req_cache.lock().unwrap().get(&key) {
            return cached;
        }
        let mut create = Image::create_info(desc, usage, &self.unique_queue_families);
        create.flags |= vk::ImageCreateFlags::ALIAS;
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut out = vk::MemoryRequirements2::builder().push_next(&mut dedicated);
        unsafe {
            self.dev.get_device_image_memory_requirements(
                &vk::DeviceImageMemoryRequirements::builder().create_info(&create),
                &mut out,
            );
        }
        let req = out.memory_requirements;
        let resolved = if dedicated.requires_dedicated_allocation != 0 || req.size == 0 {
            None
        } else {
            (0..self.memory.memory_type_count)
                .find(|&ty| {
                    req.memory_type_bits & (1 << ty) != 0
                        && self.memory.memory_types[ty as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .map(|memory_type| ImageAliasReq {
                    size: req.size,
                    alignment: req.alignment.max(1),
                    memory_type,
                })
        };
        self.image_req_cache.lock().unwrap().insert(key, resolved);
        resolved
    }
    pub fn open(request_display_timing: bool, config: crate::config::Rhi) -> Result<Arc<Self>> {
        let direct_storage = match std::env::var("RENDER_LAB_STREAM_IO").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("portable") => false,
            Ok("directstorage") => true,
            _ => bail!("RENDER_LAB_STREAM_IO expects portable or directstorage"),
        };
        ensure!(
            !direct_storage || cfg!(lab_directstorage),
            "DirectStorage requires a build with RENDER_LAB_DSTORAGE_SDK"
        );
        unsafe {
            let loader = LibloadingLoader::new(LIBRARY).map_err(|e| anyhow!("{e}"))?;
            let get_instance =
                std::mem::transmute::<extern "system" fn(), vk::PFN_vkGetInstanceProcAddr>(
                    loader
                        .load(b"vkGetInstanceProcAddr\0")
                        .map_err(|e| anyhow!("{e}"))?,
                );
            let entry = vulkanalia::Entry::new(loader).map_err(|e| anyhow!("{e}"))?;
            let version = vk::make_version(1, 4, 0);
            let app = vk::ApplicationInfo::builder()
                .application_name(b"Render Lab\0")
                .api_version(version);
            let mut instance_exts =
                vec![c"VK_KHR_surface".as_ptr(), c"VK_KHR_win32_surface".as_ptr()];
            let surface_caps2 = request_display_timing
                && entry
                    .enumerate_instance_extension_properties(None)?
                    .iter()
                    .any(|e| e.extension_name == vk::KHR_GET_SURFACE_CAPABILITIES2_EXTENSION.name);
            if surface_caps2 {
                instance_exts.push(c"VK_KHR_get_surface_capabilities2".as_ptr());
            }
            let ngx = ngx::Request::from_env().and_then(|request| {
                let required =
                    request.extensions(vk::Instance::null(), vk::PhysicalDevice::null())?;
                let supported = entry.enumerate_instance_extension_properties(None)?;
                for name in &required {
                    ensure!(
                        supported
                            .iter()
                            .any(|p| CStr::from_ptr(p.extension_name.as_ptr()) == name.as_c_str()),
                        "missing NGX instance extension {}",
                        name.to_string_lossy()
                    );
                }
                Ok((request, required))
            });
            if let Ok((_, extensions)) = &ngx {
                for name in extensions {
                    if !instance_exts
                        .iter()
                        .any(|&p| CStr::from_ptr(p) == name.as_c_str())
                    {
                        instance_exts.push(name.as_ptr());
                    }
                }
            }
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::builder()
                    .application_info(&app)
                    .enabled_extension_names(&instance_exts),
                None,
            )?;
            let owner = InstanceOwner {
                instance,
                _entry: entry,
            };
            let ins = &owner.instance;
            for pd in ins.enumerate_physical_devices()? {
                let props = ins.get_physical_device_properties(pd);
                let extensions = ins.enumerate_device_extension_properties(pd, None)?;
                let supported = |name| extensions.iter().any(|e| e.extension_name == name);
                if props.api_version < version
                    || !supported(vk::EXT_DESCRIPTOR_HEAP_EXTENSION.name)
                    || !supported(vk::KHR_SWAPCHAIN_EXTENSION.name)
                    || !supported(vk::EXT_MESH_SHADER_EXTENSION.name)
                {
                    continue;
                }
                let mut mf = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
                let mut h = vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default();
                let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut acceleration =
                    vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                let mut ray = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
                let as_extensions = [
                    vk::KHR_ACCELERATION_STRUCTURE_EXTENSION.name,
                    vk::KHR_DEFERRED_HOST_OPERATIONS_EXTENSION.name,
                ];
                let has_as = as_extensions.iter().all(|&name| supported(name));
                let pipeline_ext = vk::KHR_RAY_TRACING_PIPELINE_EXTENSION.name;
                let query_ext = vk::KHR_RAY_QUERY_EXTENSION.name;
                let mut inline = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
                let mut query = vk::PhysicalDeviceFeatures2::builder()
                    .push_next(&mut h)
                    .push_next(&mut v12)
                    .push_next(&mut v13)
                    .push_next(&mut mf);
                let timing_extensions =
                    surface_caps2 && DISPLAY_TIMING_EXTENSIONS.iter().copied().all(supported);
                let mut timing = vk::PhysicalDevicePresentTimingFeaturesEXT::default();
                let mut present_id = vk::PhysicalDevicePresentId2FeaturesKHR::default();
                if timing_extensions {
                    query = query.push_next(&mut timing).push_next(&mut present_id);
                }
                let mut cluster_feature =
                    vk::PhysicalDeviceClusterAccelerationStructureFeaturesNV::default();
                let cluster_ext = vk::NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION.name;
                if has_as && supported(pipeline_ext) && supported(cluster_ext) {
                    query = query.push_next(&mut cluster_feature);
                }
                let mut partitioned_feature =
                    vk::PhysicalDevicePartitionedAccelerationStructureFeaturesNV::default();
                let partitioned_ext = vk::NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION.name;
                if has_as && supported(partitioned_ext) {
                    query = query.push_next(&mut partitioned_feature);
                }
                let has_memory_priority_ext = supported(vk::EXT_MEMORY_PRIORITY_EXTENSION.name);
                let mut memory_priority_feature =
                    vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
                if has_memory_priority_ext {
                    query = query.push_next(&mut memory_priority_feature);
                }
                let has_pageable_ext = has_memory_priority_ext
                    && supported(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION.name);
                let mut pageable_feature =
                    vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
                if has_pageable_ext {
                    query = query.push_next(&mut pageable_feature);
                }
                if has_as {
                    query = query.push_next(&mut acceleration);
                    if supported(pipeline_ext) {
                        query = query.push_next(&mut ray);
                    }
                    if supported(query_ext) {
                        query = query.push_next(&mut inline);
                    }
                }
                ins.get_physical_device_features2(pd, &mut query);
                let int64 = query.features.shader_int64 != 0;
                let buffer_atomic64 = int64 && v12.shader_buffer_int64_atomics != 0;
                let has_as = has_as && acceleration.acceleration_structure != 0;
                let ray_caps = RayCapabilities {
                    pipeline: has_as && ray.ray_tracing_pipeline != 0,
                    inline: has_as && inline.ray_query != 0,
                    clusters: has_as
                        && ray.ray_tracing_pipeline != 0
                        && cluster_feature.cluster_acceleration_structure != 0,
                    partitioned_tlas: has_as
                        && (ray.ray_tracing_pipeline != 0 || inline.ray_query != 0)
                        && partitioned_feature.partitioned_acceleration_structure != 0,
                };
                if [
                    h.descriptor_heap,
                    mf.mesh_shader,
                    v12.buffer_device_address,
                    v12.timeline_semaphore,
                    v12.host_query_reset,
                    v13.dynamic_rendering,
                    v13.synchronization2,
                ]
                .contains(&0)
                {
                    continue;
                }
                let families = ins.get_physical_device_queue_family_properties(pd);
                let Some((family, q)) = families.iter().enumerate().find(|(_, q)| {
                    q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                        && q.timestamp_valid_bits > 0
                }) else {
                    continue;
                };
                let dedicated_compute = families.iter().enumerate().find_map(|(idx, props)| {
                    (idx != family
                        && props.queue_count > 0
                        && props.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !props.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && props.timestamp_valid_bits > 0)
                        .then_some(idx as u32)
                });
                let dedicated_transfer = families.iter().enumerate().find_map(|(idx, props)| {
                    (idx != family
                        && Some(idx as u32) != dedicated_compute
                        && props.queue_count > 0
                        && props.queue_flags.contains(vk::QueueFlags::TRANSFER)
                        && !props
                            .queue_flags
                            .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                        && props.timestamp_valid_bits > 0)
                        .then_some(idx as u32)
                });
                let mut heap = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
                ins.get_physical_device_properties2(
                    pd,
                    &mut vk::PhysicalDeviceProperties2::builder().push_next(&mut heap),
                );
                let queue_count = match std::env::var("RENDER_LAB_GPU_QUEUES") {
                    Ok(value) => {
                        let count: u32 = value.parse()?;
                        ensure!(
                            (1..=3).contains(&count),
                            "RENDER_LAB_GPU_QUEUES must be 1, 2 or 3"
                        );
                        count
                    }
                    Err(std::env::VarError::NotPresent) => 3,
                    Err(e) => return Err(e.into()),
                };
                let mut queue_specs: Vec<(u32, u32, vk::QueueFlags)> =
                    vec![(family as u32, 0, q.queue_flags)];
                let mut universal_used = 1u32;
                if queue_count >= 2 {
                    if let Some(cf) = dedicated_compute {
                        queue_specs.push((cf, 0, families[cf as usize].queue_flags));
                    } else if universal_used < q.queue_count {
                        queue_specs.push((family as u32, universal_used, q.queue_flags));
                        universal_used += 1;
                    }
                }
                if queue_count >= 3 {
                    if let Some(tf) = dedicated_transfer {
                        queue_specs.push((tf, 0, families[tf as usize].queue_flags));
                    } else if universal_used < q.queue_count {
                        queue_specs.push((family as u32, universal_used, q.queue_flags));
                    }
                }
                let mut family_counts: Vec<(u32, usize)> = Vec::new();
                for &(fam, _, _) in &queue_specs {
                    if let Some((_, count)) = family_counts.iter_mut().find(|(f, _)| *f == fam) {
                        *count += 1;
                    } else {
                        family_counts.push((fam, 1));
                    }
                }
                let queue_priorities: Vec<Vec<f32>> = family_counts
                    .iter()
                    .map(|&(_, count)| vec![1.0f32; count])
                    .collect();
                let queues: Vec<vk::DeviceQueueCreateInfo> = family_counts
                    .iter()
                    .zip(&queue_priorities)
                    .map(|(&(fam, _), prios)| {
                        vk::DeviceQueueCreateInfo::builder()
                            .queue_family_index(fam)
                            .queue_priorities(prios)
                            .build()
                    })
                    .collect();
                let unique_queue_families: Vec<u32> =
                    family_counts.iter().map(|&(fam, _)| fam).collect();
                let timestamp_bits = unique_queue_families
                    .iter()
                    .map(|&fam| families[fam as usize].timestamp_valid_bits)
                    .min()
                    .unwrap_or(q.timestamp_valid_bits);
                let mut exts = vec![
                    c"VK_EXT_descriptor_heap".as_ptr(),
                    c"VK_KHR_swapchain".as_ptr(),
                    c"VK_EXT_mesh_shader".as_ptr(),
                ];
                let display_timing =
                    timing_extensions && timing.present_timing != 0 && present_id.present_id2 != 0;
                if display_timing {
                    exts.extend(DISPLAY_TIMING_EXTENSIONS.iter().map(|name| name.as_ptr()));
                }
                let checkpoints = std::env::var_os("RENDER_LAB_GPU_CHECKPOINTS").is_some()
                    && supported(vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION.name);
                if checkpoints {
                    exts.push(c"VK_NV_device_diagnostic_checkpoints".as_ptr());
                }
                #[cfg(lab_directstorage)]
                let stream_adapter = if direct_storage
                    && supported(vk::KHR_EXTERNAL_MEMORY_WIN32_EXTENSION.name)
                    && supported(vk::KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION.name)
                {
                    let mut id = vk::PhysicalDeviceIDProperties::default();
                    ins.get_physical_device_properties2(
                        pd,
                        &mut vk::PhysicalDeviceProperties2::builder().push_next(&mut id),
                    );
                    let mut memory = vk::ExternalBufferProperties::default();
                    ins.get_physical_device_external_buffer_properties(
                        pd,
                        &vk::PhysicalDeviceExternalBufferInfo::builder()
                            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                            .handle_type(vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE),
                        &mut memory,
                    );
                    let mut sem = vk::ExternalSemaphoreProperties::default();
                    let mut ty = vk::SemaphoreTypeCreateInfo::builder()
                        .semaphore_type(vk::SemaphoreType::TIMELINE);
                    ins.get_physical_device_external_semaphore_properties(
                        pd,
                        &vk::PhysicalDeviceExternalSemaphoreInfo::builder()
                            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE)
                            .push_next(&mut ty),
                        &mut sem,
                    );
                    let ok = id.device_luid_valid != 0
                        && memory
                            .external_memory_properties
                            .external_memory_features
                            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                        && sem
                            .external_semaphore_features
                            .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE);
                    if ok {
                        exts.extend([
                            c"VK_KHR_external_memory_win32".as_ptr(),
                            c"VK_KHR_external_semaphore_win32".as_ptr(),
                        ]);
                    }
                    ok.then_some(*id.device_luid)
                } else {
                    None
                };
                #[cfg(not(lab_directstorage))]
                let stream_adapter = None;
                if direct_storage && stream_adapter.is_none() {
                    continue;
                }
                let ngx_device = ngx.as_ref().map_err(|e| anyhow!("{e:#}")).and_then(|(request, _)| {
                    ensure!(props.vendor_id == 0x10de, "the rendering adapter is not NVIDIA");
                    let required = request.extensions(ins.handle(), pd)?;
                    for name in &required {
                        ensure!(extensions.iter().any(|p| CStr::from_ptr(p.extension_name.as_ptr()) == name.as_c_str()),
                            "missing NGX device extension {}", name.to_string_lossy());
                        ensure!(name.as_c_str() != c"VK_EXT_buffer_device_address",
                            "NGX requested legacy VK_EXT_buffer_device_address, which conflicts with the Vulkan 1.2 core address feature");
                    }
                    Ok(required)
                });
                if let Ok(required) = &ngx_device {
                    for name in required {
                        if !exts.iter().any(|&p| CStr::from_ptr(p) == name.as_c_str()) {
                            exts.push(name.as_ptr());
                        }
                    }
                }
                let memory_budget = supported(vk::EXT_MEMORY_BUDGET_EXTENSION.name);
                if memory_budget {
                    exts.push(vk::EXT_MEMORY_BUDGET_EXTENSION.name.as_ptr());
                }
                let memory_priority =
                    has_memory_priority_ext && memory_priority_feature.memory_priority != 0;
                if memory_priority {
                    exts.push(vk::EXT_MEMORY_PRIORITY_EXTENSION.name.as_ptr());
                }
                let pageable_memory = memory_priority
                    && has_pageable_ext
                    && pageable_feature.pageable_device_local_memory != 0;
                if pageable_memory {
                    exts.push(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION.name.as_ptr());
                }
                let clock = [
                    vk::KHR_CALIBRATED_TIMESTAMPS_EXTENSION.name,
                    vk::EXT_CALIBRATED_TIMESTAMPS_EXTENSION.name,
                ]
                .into_iter()
                .find(|name| supported(*name));
                if let Some(name) = &clock {
                    exts.push(name.as_ptr());
                }
                let ray_properties = if ray_caps.pipeline || ray_caps.inline {
                    exts.extend(as_extensions.iter().map(|name| name.as_ptr()));
                    if ray_caps.pipeline {
                        exts.push(pipeline_ext.as_ptr());
                    }
                    if ray_caps.inline {
                        exts.push(query_ext.as_ptr());
                    }
                    let clusters = if ray_caps.clusters {
                        exts.push(cluster_ext.as_ptr());
                        let mut limits =
                            vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV::default();
                        ins.get_physical_device_properties2(
                            pd,
                            &mut vk::PhysicalDeviceProperties2::builder().push_next(&mut limits),
                        );
                        Some(limits)
                    } else {
                        None
                    };
                    let partitioned = if ray_caps.partitioned_tlas {
                        exts.push(partitioned_ext.as_ptr());
                        let mut limits =
                            vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV::default(
                            );
                        ins.get_physical_device_properties2(
                            pd,
                            &mut vk::PhysicalDeviceProperties2::builder().push_next(&mut limits),
                        );
                        Some(limits)
                    } else {
                        None
                    };
                    let mut properties = RayProperties {
                        clusters,
                        partitioned,
                        pipeline: Default::default(),
                        acceleration: Default::default(),
                    };
                    let mut props = vk::PhysicalDeviceProperties2::builder()
                        .push_next(&mut properties.acceleration);
                    if ray_caps.pipeline {
                        props = props.push_next(&mut properties.pipeline);
                    }
                    ins.get_physical_device_properties2(pd, &mut props);
                    properties.pipeline.next = std::ptr::null_mut();
                    properties.acceleration.next = std::ptr::null_mut();
                    Some(properties)
                } else {
                    None
                };
                let mut h =
                    vk::PhysicalDeviceDescriptorHeapFeaturesEXT::builder().descriptor_heap(true);
                let mut v12 = vk::PhysicalDeviceVulkan12Features::builder()
                    .shader_buffer_int64_atomics(buffer_atomic64)
                    .buffer_device_address(true)
                    .timeline_semaphore(true)
                    .host_query_reset(true);
                let mut v13 = vk::PhysicalDeviceVulkan13Features::builder()
                    .dynamic_rendering(true)
                    .synchronization2(true);
                let mut mf = vk::PhysicalDeviceMeshShaderFeaturesEXT::builder().mesh_shader(true);
                let mut acceleration =
                    vk::PhysicalDeviceAccelerationStructureFeaturesKHR::builder()
                        .acceleration_structure(true);
                let mut ray = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::builder()
                    .ray_tracing_pipeline(true);
                let features = vk::PhysicalDeviceFeatures::builder().shader_int64(buffer_atomic64);
                let mut create = vk::DeviceCreateInfo::builder()
                    .enabled_features(&features)
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&exts)
                    .push_next(&mut h)
                    .push_next(&mut v12)
                    .push_next(&mut v13)
                    .push_next(&mut mf);
                let mut timing =
                    vk::PhysicalDevicePresentTimingFeaturesEXT::builder().present_timing(true);
                let mut present_id =
                    vk::PhysicalDevicePresentId2FeaturesKHR::builder().present_id2(true);
                if display_timing {
                    create = create.push_next(&mut timing).push_next(&mut present_id);
                }
                if ray_caps.pipeline || ray_caps.inline {
                    create = create.push_next(&mut acceleration);
                }
                if ray_caps.inline {
                    inline.next = std::ptr::null_mut();
                    create = create.push_next(&mut inline);
                }
                if ray_caps.pipeline {
                    create = create.push_next(&mut ray);
                }
                cluster_feature.next = std::ptr::null_mut();
                if ray_caps.clusters {
                    create = create.push_next(&mut cluster_feature);
                }
                partitioned_feature.next = std::ptr::null_mut();
                if ray_caps.partitioned_tlas {
                    create = create.push_next(&mut partitioned_feature);
                }
                memory_priority_feature.next = std::ptr::null_mut();
                if memory_priority {
                    create = create.push_next(&mut memory_priority_feature);
                }
                pageable_feature.next = std::ptr::null_mut();
                if pageable_memory {
                    create = create.push_next(&mut pageable_feature);
                }
                let dev = ins.create_device(pd, &create, None)?;
                let memory = ins.get_physical_device_memory_properties(pd);
                let owner = Arc::new(DeviceOwner {
                    dev: dev.clone(),
                    instance: owner,
                });
                let ngx_context =
                    ngx_device.and_then(|_| ngx.unwrap().0.open(get_instance, pd, owner.clone()));
                let (ngx, dlss_unavailable) = match ngx_context {
                    Ok(context) => (Some(context), None),
                    Err(error) => (None, Some(format!("{error:#}"))),
                };
                let queues: Vec<vk::Queue> = queue_specs
                    .iter()
                    .map(|&(fam, idx, _)| dev.get_device_queue(fam, idx))
                    .collect();
                let queue_family_for_queue: Vec<u32> =
                    queue_specs.iter().map(|&(fam, _, _)| fam).collect();
                let queue_stage_masks: Vec<vk::PipelineStageFlags2> = queue_specs
                    .iter()
                    .map(|&(_, _, flags)| supported_stages_for_flags(flags))
                    .collect();
                let queue_families = QueueFamilies {
                    graphics: family as u32,
                    compute: dedicated_compute.unwrap_or(family as u32),
                    transfer: dedicated_transfer.unwrap_or(family as u32),
                    has_dedicated_compute: dedicated_compute.is_some(),
                    has_dedicated_transfer: dedicated_transfer.is_some(),
                };
                let pipeline_cache = super::pipeline_cache::PipelineCache::open(&dev, &props)?;
                return Ok(Arc::new(Self {
                    dev,
                    queues,
                    queue_family_for_queue,
                    unique_queue_families,
                    queue_stage_masks,
                    queue_families,
                    allocator: std::sync::Mutex::new(Allocator::new(config)),
                    image_req_cache: Default::default(),
                    physical: pd,
                    family: family as u32,
                    stream_adapter,
                    memory_budget,
                    memory_priority,
                    checkpoints,
                    display_timing,
                    name: props.device_name.to_string(),
                    explicit_queue_count: std::env::var_os("RENDER_LAB_GPU_QUEUES").is_some(),
                    memory,
                    limits: props.limits,
                    heap,
                    timestamp_bits,
                    common_clock: clock.is_some(),
                    ray: ray_properties,
                    ray_caps,
                    ngx,
                    dlss_unavailable,
                    buffer_atomic64,
                    pipeline_cache,
                    owner,
                }));
            }
            ensure!(
                !direct_storage,
                "no compatible Vulkan rendering adapter with DirectStorage resource and timeline-fence import"
            );
            bail!(
                "requires Vulkan 1.4, descriptor heap, mesh shaders, swapchain, timeline semaphores and a timestamp-capable graphics+compute queue"
            )
        }
    }
}
pub(super) struct Buffer {
    gpu: Arc<Gpu>,
    pub raw: vk::Buffer,
    backing: Backing,
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
    pub allocation: AllocationInfo,
    pub(super) class: Class,
    pub prefer_local: bool,
    pub prefer_host_cached: bool,
    pub address: u64,
    pub table: Option<crate::rdg::rows::Rows>,
    // An unchanged source can be reused only if it initialized the entire visible range.
    pub uploaded: Option<(std::sync::Weak<[u8]>, usize)>,
}
impl Buffer {
    pub(super) fn memory_block(&self) -> vk::DeviceMemory {
        self.backing.memory
    }
    pub(super) fn map_staging(&self) -> Result<std::ptr::NonNull<u8>> {
        if let Some(ptr) = self.backing.host_ptr(self.allocation.offset) {
            return Ok(ptr);
        }
        unsafe {
            let ptr = self.gpu.dev.map_memory(
                self.backing.memory,
                0,
                self.size,
                vk::MemoryMapFlags::empty(),
            )?;
            std::ptr::NonNull::new(ptr.cast()).context("null Vulkan staging mapping")
        }
    }
    pub(super) fn unmap_staging(&self) {
        if self.backing.is_mapped() {
            return;
        }
        unsafe {
            self.gpu.dev.unmap_memory(self.backing.memory);
        }
    }
    pub fn new(
        gpu: &Arc<Gpu>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        prefer_local: bool,
        tag: Purpose<'_>,
    ) -> Result<Self> {
        Self::new_mapped(gpu, bytes, usage, prefer_local, false, tag)
    }
    pub(super) fn new_mapped(
        gpu: &Arc<Gpu>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        prefer_local: bool,
        prefer_host_cached: bool,
        tag: Purpose<'_>,
    ) -> Result<Self> {
        Self::allocate(
            gpu,
            bytes,
            usage,
            prefer_local,
            tag,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            prefer_host_cached,
        )
    }
    pub fn device(
        gpu: &Arc<Gpu>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        tag: Purpose<'_>,
    ) -> Result<Self> {
        Self::allocate(
            gpu,
            bytes,
            usage,
            true,
            tag,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )
    }

    fn allocate(
        gpu: &Arc<Gpu>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        prefer_local: bool,
        tag: Purpose<'_>,
        memory: vk::MemoryPropertyFlags,
        prefer_host_cached: bool,
    ) -> Result<Self> {
        unsafe {
            if usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
                ensure!(
                    bytes <= u64::from(gpu.limits.max_storage_buffer_range),
                    "storage buffer exceeds device limit"
                );
            }
            let d = &gpu.dev;
            let raw = driver_profile::measure(
                |t| {
                    t.buffers_created += 1;
                    &mut t.create_buffer_ms
                },
                || {
                    let mut info = vk::BufferCreateInfo::builder()
                        .size(bytes)
                        .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
                    if gpu.unique_queue_families.len() > 1 {
                        info = info
                            .sharing_mode(vk::SharingMode::CONCURRENT)
                            .queue_family_indices(&gpu.unique_queue_families);
                    }
                    d.create_buffer(&info, None)
                },
            )?;
            let mut b = Self {
                gpu: gpu.clone(),
                raw,
                backing: Default::default(),
                size: bytes,
                usage,
                allocation: Default::default(),
                prefer_local,
                prefer_host_cached,
                class: tag.class,
                address: 0,
                table: None,
                uploaded: None,
            };
            (b.backing, b.allocation) = {
                let bind = |flags| {
                    Allocator::allocate_unlocked(
                        gpu,
                        Target::Buffer(raw, bytes),
                        flags,
                        prefer_local,
                        tag,
                    )
                };
                if prefer_host_cached && !memory.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
                    match bind(memory | vk::MemoryPropertyFlags::HOST_CACHED) {
                        Err(err)
                            if err.is::<allocator::NoCompatibleMemoryType>()
                                || slot::memory_pressure(&err) =>
                        {
                            bind(memory)
                        }
                        result => result,
                    }
                } else {
                    bind(memory)
                }
            }?;
            driver_profile::measure(
                |t| &mut t.bind_memory_ms,
                || d.bind_buffer_memory(raw, b.backing.memory, b.allocation.offset),
            )?;
            b.address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::builder().buffer(raw));
            Ok(b)
        }
    }
    pub fn use_bytes(&mut self, bytes: u64) {
        if self.backing.used != bytes {
            self.gpu
                .allocator
                .lock()
                .unwrap()
                .use_bytes(&mut self.backing, bytes);
        }
    }
    pub fn mapped<T>(&mut self, f: impl FnOnce(&mut [u8]) -> Result<T>) -> Result<T> {
        self.mapped_prefix(self.size as usize, f)
    }

    pub(super) fn mapped_prefix<T>(
        &mut self,
        bytes: usize,
        f: impl FnOnce(&mut [u8]) -> Result<T>,
    ) -> Result<T> {
        ensure!(bytes as u64 <= self.size, "mapping exceeds buffer capacity");
        if bytes == 0 {
            return f(&mut []);
        }
        unsafe {
            if let Some(data) = self.backing.host_slice(self.allocation.offset, bytes) {
                // Both pooled ranges and persistently-mapped dedicated buffers avoid per-frame
                // vkMapMemory/vkUnmapMemory syscalls.
                return f(data);
            }
            let ptr = self.gpu.dev.map_memory(
                self.backing.memory,
                0,
                bytes as u64,
                vk::MemoryMapFlags::empty(),
            )?;
            let res = f(std::slice::from_raw_parts_mut(ptr.cast(), bytes));
            self.gpu.dev.unmap_memory(self.backing.memory);
            res
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            driver_profile::measure(
                |t| {
                    t.buffers_destroyed += 1;
                    &mut t.destroy_buffer_ms
                },
                || self.gpu.dev.destroy_buffer(self.raw, None),
            );
            if !self.allocation.pooled && !self.backing.memory.is_null() {
                // A dedicated allocation has one owner. Unmap and free outside the allocator lock.
                if self.backing.is_mapped() {
                    self.gpu.dev.unmap_memory(self.backing.memory);
                }
                driver_profile::measure(
                    |t| &mut t.free_memory_ms,
                    || self.gpu.dev.free_memory(self.backing.memory, None),
                );
                self.gpu
                    .allocator
                    .lock()
                    .unwrap()
                    .finish_dedicated_release(self.backing, &self.allocation);
                return;
            }
            self.gpu.allocator.lock().unwrap().release_pooled(
                self.backing,
                &self.allocation,
                false,
            );
        }
    }
}
pub(super) const COLOR: vk::Format = vk::Format::R32G32_UINT;
pub(super) const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

pub(super) struct ImageBlock {
    gpu: Arc<Gpu>,
    pub backing: Backing,
    pub allocation: AllocationInfo,
}

impl ImageBlock {
    pub fn new(gpu: &Arc<Gpu>, memory_type: u32, bytes: u64, tag: Purpose<'_>) -> Result<Self> {
        let (backing, allocation) =
            Allocator::allocate_arena_unlocked(gpu, memory_type, bytes, tag)?;
        Ok(Self {
            gpu: gpu.clone(),
            backing,
            allocation,
        })
    }
}

impl Drop for ImageBlock {
    fn drop(&mut self) {
        if !self.backing.memory.is_null() {
            unsafe {
                driver_profile::measure(
                    |t| &mut t.free_memory_ms,
                    || self.gpu.dev.free_memory(self.backing.memory, None),
                );
            }
            self.gpu
                .allocator
                .lock()
                .unwrap()
                .finish_dedicated_release(self.backing, &self.allocation);
        }
    }
}

pub(super) struct ImageArena {
    pub block: Arc<ImageBlock>,
    pub offset: u64,
    pub bytes: u64,
    pub free: Arc<std::sync::Mutex<allocator::FreeRanges>>,
}
impl Drop for ImageArena {
    fn drop(&mut self) {
        self.free
            .lock()
            .unwrap()
            .release(self.offset..self.offset + self.bytes);
    }
}

pub(super) struct Image {
    pub atlas_version: Option<crate::rdg::AtlasMapping>,
    gpu: Arc<Gpu>,
    pub raw: vk::Image,
    backing: Backing,
    pub arena: Option<Arc<ImageArena>>,
    pub alias_offset: u64,
    pub view: vk::ImageView,
    pub view_type: vk::ImageViewType,
    pub range: vk::ImageSubresourceRange,
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    pub allocation: AllocationInfo,
}
impl Image {
    pub fn format_aspect(format: ImageFormat) -> (vk::Format, vk::ImageAspectFlags) {
        match format {
            ImageFormat::Depth => (DEPTH, vk::ImageAspectFlags::DEPTH),
            ImageFormat::Visibility => (COLOR, vk::ImageAspectFlags::COLOR),
            ImageFormat::Rgba8 => (vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR),
            ImageFormat::Rgba16Float => {
                (vk::Format::R16G16B16A16_SFLOAT, vk::ImageAspectFlags::COLOR)
            }
            ImageFormat::Rgba32Float => {
                (vk::Format::R32G32B32A32_SFLOAT, vk::ImageAspectFlags::COLOR)
            }
            ImageFormat::Rg16Float => (vk::Format::R16G16_SFLOAT, vk::ImageAspectFlags::COLOR),
            ImageFormat::R8Unorm => (vk::Format::R8_UNORM, vk::ImageAspectFlags::COLOR),
        }
    }

    pub fn create_info(
        desc: ImageDesc,
        usage: vk::ImageUsageFlags,
        queue_families: &[u32],
    ) -> vk::ImageCreateInfo {
        let (format, _) = Self::format_aspect(desc.format);
        let (image_type, depth, flags) = match desc.dimension {
            ImageViewDimension::D2 | ImageViewDimension::D2Array => {
                (vk::ImageType::_2D, 1, vk::ImageCreateFlags::empty())
            }
            ImageViewDimension::D3 => (
                vk::ImageType::_3D,
                desc.depth.max(1),
                vk::ImageCreateFlags::empty(),
            ),
            ImageViewDimension::Cube => {
                (vk::ImageType::_2D, 1, vk::ImageCreateFlags::CUBE_COMPATIBLE)
            }
        };
        let mut info = vk::ImageCreateInfo::builder()
            .flags(flags)
            .image_type(image_type)
            .format(format)
            .extent(vk::Extent3D {
                width: desc.extent[0],
                height: desc.extent[1],
                depth,
            })
            .mip_levels(desc.mip_levels.max(1))
            .array_layers(desc.array_layers.max(1))
            .samples(vk::SampleCountFlags::_1)
            .usage(usage);
        if queue_families.len() > 1 {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(queue_families);
        }
        info.build()
    }

    pub fn usage_for(format: ImageFormat, declared: ImageUsage) -> vk::ImageUsageFlags {
        let mut flags = match format {
            ImageFormat::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ImageFormat::Visibility => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ImageFormat::Rgba8
            | ImageFormat::Rgba16Float
            | ImageFormat::Rgba32Float
            | ImageFormat::Rg16Float
            | ImageFormat::R8Unorm => vk::ImageUsageFlags::empty(),
        };
        flags.set(vk::ImageUsageFlags::SAMPLED, declared.sampled);
        if declared.color_attachment {
            flags |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        flags.set(vk::ImageUsageFlags::TRANSFER_SRC, declared.copy_source);
        flags.set(vk::ImageUsageFlags::TRANSFER_DST, declared.copy_destination);
        flags.set(vk::ImageUsageFlags::STORAGE, declared.storage);
        flags
    }

    fn create_default_view(&mut self) -> Result<()> {
        if self.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE,
        ) {
            unsafe {
                self.view = self.gpu.dev.create_image_view(
                    &vk::ImageViewCreateInfo::builder()
                        .image(self.raw)
                        .view_type(self.view_type)
                        .format(self.format)
                        .subresource_range(self.range),
                    None,
                )?;
            }
        }
        Ok(())
    }

    fn create_uninitialized(
        gpu: &Arc<Gpu>,
        desc: ImageDesc,
        usage: vk::ImageUsageFlags,
        arena: Option<(Arc<ImageArena>, u64)>,
    ) -> Result<Self> {
        unsafe {
            let (format, aspect) = Self::format_aspect(desc.format);
            let mut create = Self::create_info(desc, usage, &gpu.unique_queue_families);
            if arena.is_some() {
                create.flags |= vk::ImageCreateFlags::ALIAS;
            }
            let raw = gpu.dev.create_image(&create, None)?;
            let range = vk::ImageSubresourceRange::builder()
                .aspect_mask(aspect)
                .level_count(desc.mip_levels.max(1))
                .layer_count(desc.array_layers.max(1))
                .build();
            let view_type = match desc.dimension {
                ImageViewDimension::D2 => vk::ImageViewType::_2D,
                ImageViewDimension::D2Array => vk::ImageViewType::_2D_ARRAY,
                ImageViewDimension::D3 => vk::ImageViewType::_3D,
                ImageViewDimension::Cube => vk::ImageViewType::CUBE,
            };
            let (arena, alias_offset, backing, allocation) = match arena {
                Some((arena, offset)) => {
                    let allocation = AllocationInfo {
                        allocated_bytes: arena.bytes,
                        offset: arena.offset + offset,
                        memory_type: arena.block.allocation.memory_type,
                        heap_index: arena.block.allocation.heap_index,
                        device_local: arena.block.allocation.device_local,
                        pooled: false,
                    };
                    let backing = arena.block.backing;
                    (Some(arena), offset, backing, allocation)
                }
                None => (None, 0, Default::default(), Default::default()),
            };
            Ok(Self {
                atlas_version: None,
                gpu: gpu.clone(),
                raw,
                format,
                usage,
                arena,
                alias_offset,
                view: vk::ImageView::null(),
                view_type,
                backing,
                range,
                allocation,
            })
        }
    }

    pub fn new(
        gpu: &Arc<Gpu>,
        desc: ImageDesc,
        usage: vk::ImageUsageFlags,
        tag: Purpose<'_>,
    ) -> Result<Self> {
        unsafe {
            let mut img = Self::create_uninitialized(gpu, desc, usage, None)?;
            (img.backing, img.allocation) = Allocator::allocate_unlocked(
                gpu,
                Target::Image(img.raw),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                tag,
            )?;
            gpu.dev
                .bind_image_memory(img.raw, img.backing.memory, img.allocation.offset)?;
            img.create_default_view()?;
            Ok(img)
        }
    }

    pub fn new_aliased(
        gpu: &Arc<Gpu>,
        desc: ImageDesc,
        usage: vk::ImageUsageFlags,
        arena: Arc<ImageArena>,
        offset: u64,
    ) -> Result<Self> {
        unsafe {
            let mut img = Self::create_uninitialized(gpu, desc, usage, Some((arena, offset)))?;
            gpu.dev
                .bind_image_memory(img.raw, img.backing.memory, img.allocation.offset)?;
            img.create_default_view()?;
            Ok(img)
        }
    }
}
impl Drop for Image {
    fn drop(&mut self) {
        unsafe {
            let d = &self.gpu.dev;
            if !self.view.is_null() {
                d.destroy_image_view(self.view, None);
            }
            d.destroy_image(self.raw, None);
            if self.arena.is_none() && !self.backing.memory.is_null() {
                if !self.allocation.pooled {
                    driver_profile::measure(
                        |t| &mut t.free_memory_ms,
                        || d.free_memory(self.backing.memory, None),
                    );
                    self.gpu
                        .allocator
                        .lock()
                        .unwrap()
                        .finish_dedicated_release(self.backing, &self.allocation);
                } else {
                    self.gpu.allocator.lock().unwrap().release_pooled(
                        self.backing,
                        &self.allocation,
                        true,
                    );
                }
            }
        }
    }
}

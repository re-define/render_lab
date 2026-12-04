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

pub(super) struct Gpu {
    pub dev: vulkanalia::Device,
    pub queues: Vec<vk::Queue>,
    pub physical: vk::PhysicalDevice,
    pub family: u32,
    pub name: String,
    pub stream_adapter: Option<[u8; 8]>,
    pub checkpoints: bool,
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

impl Drop for Gpu {
    fn drop(&mut self) {
        self.pipeline_cache.flush_and_destroy(&self.dev);
    }
}

pub(super) struct RayProperties {
    pub clusters: Option<vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV>,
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
            || desc.array_layers == 0
            || desc.array_layers > self.limits.max_image_array_layers
            || desc.mip_levels == 0
            || desc.mip_levels > desc.max_mips()
        {
            return None;
        }
        let key = (desc, usage);
        if let Some(&cached) = self.image_req_cache.lock().unwrap().get(&key) {
            return cached;
        }
        let create = Image::create_info(desc, usage);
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
    pub fn open(request_display_timing: bool) -> Result<Arc<Self>> {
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
                };
                if [
                    h.descriptor_heap,
                    mf.mesh_shader,
                    v12.buffer_device_address,
                    v12.timeline_semaphore,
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
                let priorities = vec![1.; q.queue_count.min(queue_count) as usize];
                let queues = [vk::DeviceQueueCreateInfo::builder()
                    .queue_family_index(family as u32)
                    .queue_priorities(&priorities)
                    .build()];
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
                    let mut properties = RayProperties {
                        clusters,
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
                    .timeline_semaphore(true);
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
                let queues = (0..priorities.len())
                    .map(|i| dev.get_device_queue(family as u32, i as u32))
                    .collect();
                let pipeline_cache = super::pipeline_cache::PipelineCache::open(&dev, &props)?;
                return Ok(Arc::new(Self {
                    dev,
                    queues,
                    allocator: Default::default(),
                    image_req_cache: Default::default(),
                    physical: pd,
                    family: family as u32,
                    stream_adapter,
                    checkpoints,
                    display_timing,
                    name: props.device_name.to_string(),
                    explicit_queue_count: std::env::var_os("RENDER_LAB_GPU_QUEUES").is_some(),
                    memory,
                    limits: props.limits,
                    heap,
                    timestamp_bits: q.timestamp_valid_bits,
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
    pub(super) retain_on_gap: bool,
    pub address: u64,
    pub table: Option<crate::rdg::rows::Rows>,
    // An unchanged source can be reused only if it initialized the entire visible range.
    pub uploaded: Option<(std::sync::Weak<[u8]>, usize)>,
}
impl Buffer {
    pub(super) fn memory_block(&self) -> vk::DeviceMemory {
        self.backing.memory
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

    /// A speculative size increase may use only the preferred placement. An exact-size
    /// retry keeps the existing mapped nonlocal fallback if the preferred heap is tight.
    pub(super) fn try_padded(
        gpu: &Arc<Gpu>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        prefer_local: bool,
        prefer_host_cached: bool,
        tag: Purpose<'_>,
    ) -> Result<Self> {
        if !prefer_local && !prefer_host_cached {
            return Self::new(gpu, bytes, usage, false, tag);
        }
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | if prefer_host_cached {
                vk::MemoryPropertyFlags::HOST_CACHED
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
        if !gpu.memory.memory_types[..gpu.memory.memory_type_count as usize]
            .iter()
            .any(|ty| ty.property_flags.contains(flags))
        {
            return Err(allocator::NoCompatibleMemoryType.into());
        }
        Self::allocate(
            gpu,
            bytes,
            usage,
            prefer_local,
            tag,
            flags,
            prefer_host_cached,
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
                |t| &mut t.create_buffer_ms,
                || {
                    d.create_buffer(
                        &vk::BufferCreateInfo::builder()
                            .size(bytes)
                            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                        None,
                    )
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
                retain_on_gap: false,
                class: tag.class,
                address: 0,
                table: None,
                uploaded: None,
            };
            (b.backing, b.allocation) = {
                let mut allocator = gpu.allocator.lock().unwrap();
                let mut bind = |flags| {
                    allocator.allocate(gpu, Target::Buffer(raw, bytes), flags, prefer_local, tag)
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
    pub(super) fn used_bytes(&self) -> u64 {
        self.backing.used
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
            if self.allocation.pooled {
                // This Buffer exclusively owns this bound interval until after its last GPU use.
                let data = self
                    .backing
                    .host_slice(self.allocation.offset, bytes)
                    .context("buffer block is not host visible")?;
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
                |t| &mut t.destroy_buffer_ms,
                || self.gpu.dev.destroy_buffer(self.raw, None),
            );
            if !self.allocation.pooled && !self.backing.memory.is_null() {
                // A dedicated allocation has one owner. Keep it charged to the ledger
                // until the driver returns, without holding the allocator lock during free.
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
            self.gpu
                .allocator
                .lock()
                .unwrap()
                .release(&self.gpu, self.backing, &self.allocation);
        }
    }
}
pub(super) const COLOR: vk::Format = vk::Format::R32G32_UINT;
pub(super) const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

pub(super) struct ImageArena {
    gpu: Arc<Gpu>,
    pub backing: Backing,
    pub allocation: AllocationInfo,
}

impl ImageArena {
    pub fn new(gpu: &Arc<Gpu>, memory_type: u32, bytes: u64, tag: Purpose<'_>) -> Result<Self> {
        let (backing, allocation) =
            gpu.allocator
                .lock()
                .unwrap()
                .allocate_arena(gpu, memory_type, bytes, tag)?;
        Ok(Self {
            gpu: gpu.clone(),
            backing,
            allocation,
        })
    }
}

impl Drop for ImageArena {
    fn drop(&mut self) {
        self.gpu
            .allocator
            .lock()
            .unwrap()
            .release(&self.gpu, self.backing, &self.allocation);
    }
}

pub(super) struct Image {
    pub atlas_version: Option<crate::render::AtlasMapping>,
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
            ImageFormat::Rgba32Float => {
                (vk::Format::R32G32B32A32_SFLOAT, vk::ImageAspectFlags::COLOR)
            }
            ImageFormat::Rg16Float => (vk::Format::R16G16_SFLOAT, vk::ImageAspectFlags::COLOR),
        }
    }

    pub fn create_info(desc: ImageDesc, usage: vk::ImageUsageFlags) -> vk::ImageCreateInfo {
        let (format, _) = Self::format_aspect(desc.format);
        vk::ImageCreateInfo::builder()
            .image_type(vk::ImageType::_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: desc.extent[0],
                height: desc.extent[1],
                depth: 1,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::_1)
            .usage(usage)
            .build()
    }

    pub fn usage_for(format: ImageFormat, declared: ImageUsage) -> vk::ImageUsageFlags {
        let mut flags = match format {
            ImageFormat::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ImageFormat::Visibility => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ImageFormat::Rgba8 | ImageFormat::Rgba32Float | ImageFormat::Rg16Float => {
                vk::ImageUsageFlags::empty()
            }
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

    pub fn new(
        gpu: &Arc<Gpu>,
        desc: ImageDesc,
        usage: vk::ImageUsageFlags,
        tag: Purpose<'_>,
    ) -> Result<Self> {
        unsafe {
            let d = &gpu.dev;
            let (format, aspect) = Self::format_aspect(desc.format);
            let create = Self::create_info(desc, usage);
            let raw = d.create_image(&create, None)?;
            let range = vk::ImageSubresourceRange::builder()
                .aspect_mask(aspect)
                .level_count(desc.mip_levels)
                .layer_count(desc.array_layers)
                .build();
            let view_type = if desc.array_layers > 1 {
                vk::ImageViewType::_2D_ARRAY
            } else {
                vk::ImageViewType::_2D
            };
            let mut img = Self {
                atlas_version: None,
                gpu: gpu.clone(),
                raw,
                format,
                usage,
                arena: None,
                alias_offset: 0,
                view: vk::ImageView::null(),
                view_type,
                backing: Default::default(),
                range,
                allocation: Default::default(),
            };
            (img.backing, img.allocation) = gpu.allocator.lock().unwrap().allocate(
                gpu,
                Target::Image(raw),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                tag,
            )?;
            d.bind_image_memory(raw, img.backing.memory, img.allocation.offset)?;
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
            let d = &gpu.dev;
            let (format, aspect) = Self::format_aspect(desc.format);
            let create = Self::create_info(desc, usage);
            let raw = d.create_image(&create, None)?;
            let range = vk::ImageSubresourceRange::builder()
                .aspect_mask(aspect)
                .level_count(desc.mip_levels)
                .layer_count(desc.array_layers)
                .build();
            let view_type = if desc.array_layers > 1 {
                vk::ImageViewType::_2D_ARRAY
            } else {
                vk::ImageViewType::_2D
            };
            let allocation = AllocationInfo {
                allocated_bytes: arena.allocation.allocated_bytes,
                offset,
                memory_type: arena.allocation.memory_type,
                heap_index: arena.allocation.heap_index,
                device_local: arena.allocation.device_local,
                pooled: false,
            };
            let mut img = Self {
                atlas_version: None,
                gpu: gpu.clone(),
                raw,
                format,
                usage,
                arena: Some(arena.clone()),
                alias_offset: offset,
                view: vk::ImageView::null(),
                view_type,
                backing: arena.backing,
                range,
                allocation,
            };
            d.bind_image_memory(raw, arena.backing.memory, offset)?;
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
            if self.arena.is_none() {
                self.gpu.allocator.lock().unwrap().release(
                    &self.gpu,
                    self.backing,
                    &self.allocation,
                );
            }
        }
    }
}

pub(super) struct ImageSubView {
    gpu: Arc<Gpu>,
    pub parent_raw: vk::Image,
    pub view: vk::ImageView,
    pub view_type: vk::ImageViewType,
    pub range: vk::ImageSubresourceRange,
    pub format: vk::Format,
}

impl ImageSubView {
    pub fn new(gpu: &Arc<Gpu>, parent: &Image, sub: ImageRange) -> Result<Self> {
        let range = vk::ImageSubresourceRange::builder()
            .aspect_mask(parent.range.aspect_mask)
            .base_mip_level(sub.base_mip)
            .level_count(sub.mip_count)
            .base_array_layer(sub.base_layer)
            .layer_count(sub.layer_count)
            .build();
        let view_type = if sub.layer_count > 1 {
            vk::ImageViewType::_2D_ARRAY
        } else {
            vk::ImageViewType::_2D
        };
        let view = if parent.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE,
        ) {
            unsafe {
                gpu.dev.create_image_view(
                    &vk::ImageViewCreateInfo::builder()
                        .image(parent.raw)
                        .view_type(view_type)
                        .format(parent.format)
                        .subresource_range(range),
                    None,
                )?
            }
        } else {
            vk::ImageView::null()
        };
        Ok(Self {
            gpu: gpu.clone(),
            parent_raw: parent.raw,
            view,
            view_type,
            range,
            format: parent.format,
        })
    }
}

impl Drop for ImageSubView {
    fn drop(&mut self) {
        if !self.view.is_null() {
            unsafe {
                self.gpu.dev.destroy_image_view(self.view, None);
            }
        }
    }
}

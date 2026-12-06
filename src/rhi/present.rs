use super::*;
mod timing;
use timing::DisplayTiming;
use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as Stage};
use vk::{
    KhrSurfaceExtensionInstanceCommands, KhrSwapchainExtensionDeviceCommands,
    KhrWin32SurfaceExtensionInstanceCommands,
};

/// Platform-abstracted native presentation surface handle (replaces raw `isize` handles).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WindowHandle {
    Win32 { hwnd: isize, hinstance: isize },
    Headless,
}

impl WindowHandle {
    /// Construct a Win32 presentation handle using the current executable module `HINSTANCE`.
    pub fn win32(hwnd: isize) -> Self {
        let hinstance = unsafe {
            windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as isize
        };
        Self::Win32 { hwnd, hinstance }
    }

    /// Construct a typed `WindowHandle` from a `raw_window_handle::RawWindowHandle`.
    pub fn from_raw(raw: raw_window_handle::RawWindowHandle) -> Result<Self> {
        match raw {
            raw_window_handle::RawWindowHandle::Win32(handle) => {
                let hinstance =
                    handle.hinstance.map_or_else(
                        || unsafe {
                            windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(
                                std::ptr::null(),
                            ) as isize
                        },
                        |h| h.get(),
                    );
                Ok(Self::Win32 {
                    hwnd: handle.hwnd.get(),
                    hinstance,
                })
            }
            other => anyhow::bail!("unsupported window handle platform: {other:?}"),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Acquired {
    image: vk::Image,
    index: u32,
    pub available: vk::Semaphore,
    pub finished: vk::Semaphore,
}
impl Acquired {
    pub unsafe fn copy(
        self,
        d: &vulkanalia::Device,
        cmd: vk::CommandBuffer,
        src: vk::Buffer,
        offset: u64,
        [width, height]: [u32; 2],
    ) {
        let range = vk::ImageSubresourceRange::builder()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let barrier = |old, new, src_stage, dst_stage, src_access, dst_access| {
            let image = vk::ImageMemoryBarrier2::builder()
                .image(self.image)
                .subresource_range(*range)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(src_stage)
                .dst_stage_mask(dst_stage)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .build();
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::builder().image_memory_barriers(&[image]),
            );
        };
        barrier(
            L::UNDEFINED,
            L::TRANSFER_DST_OPTIMAL,
            Stage::empty(),
            Stage::COPY,
            A::empty(),
            A::TRANSFER_WRITE,
        );
        let region = vk::BufferImageCopy::builder()
            .buffer_offset(offset)
            .image_subresource(
                vk::ImageSubresourceLayers::builder()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .build();
        d.cmd_copy_buffer_to_image(cmd, src, self.image, L::TRANSFER_DST_OPTIMAL, &[region]);
        barrier(
            L::TRANSFER_DST_OPTIMAL,
            L::PRESENT_SRC_KHR,
            Stage::COPY,
            Stage::empty(),
            A::TRANSFER_WRITE,
            A::empty(),
        );
    }
}
struct RetiredSwapchain {
    chain: vk::SwapchainKHR,
    finished: Vec<vk::Semaphore>,
    _timing: Option<DisplayTiming>,
    retire_after_frames: u8,
}

pub(super) struct Surface {
    gpu: Arc<Gpu>,
    pub window: WindowHandle,
    surface: vk::SurfaceKHR,
    chain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    finished: Vec<vk::Semaphore>,
    available: [vk::Semaphore; 2],
    retired: std::collections::VecDeque<RetiredSwapchain>,
    extent: [u32; 2],
    pub mode: vk::PresentModeKHR,
    dirty: bool,
    timing: Option<DisplayTiming>,
}
impl Surface {
    pub fn new(g: &Arc<Gpu>, window: WindowHandle) -> Result<Self> {
        let WindowHandle::Win32 { hwnd, hinstance } = window else {
            anyhow::bail!("cannot create a Vulkan swapchain surface for a headless handle")
        };
        unsafe {
            let resolved_hinstance = if hinstance == 0 {
                windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as _
            } else {
                hinstance as _
            };
            let info = vk::Win32SurfaceCreateInfoKHR {
                hwnd: hwnd as _,
                hinstance: resolved_hinstance,
                ..Default::default()
            };
            let surface = g.instance().create_win32_surface_khr(&info, None)?;
            let mut s = Self {
                gpu: g.clone(),
                window,
                surface,
                chain: vk::SwapchainKHR::null(),
                images: vec![],
                finished: vec![],
                available: [vk::Semaphore::null(); 2],
                retired: Default::default(),
                extent: [0; 2],
                mode: vk::PresentModeKHR::FIFO,
                dirty: true,
                timing: None,
            };
            ensure!(
                g.instance()
                    .get_physical_device_surface_support_khr(g.physical, g.family, surface)?,
                "queue family cannot present to viewport"
            );
            for semaphore in &mut s.available {
                *semaphore = g
                    .dev
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            }
            Ok(s)
        }
    }
    fn recreate(&mut self, extent: [u32; 2]) -> Result<bool> {
        unsafe {
            let g = &self.gpu;
            let ins = g.instance();
            let caps =
                ins.get_physical_device_surface_capabilities_khr(g.physical, self.surface)?;
            let actual = if caps.current_extent.width == u32::MAX {
                vk::Extent2D {
                    width: extent[0]
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: extent[1]
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            } else {
                caps.current_extent
            };
            if [actual.width, actual.height] != extent {
                return Ok(false);
            }
            ensure!(
                caps.supported_usage_flags
                    .contains(vk::ImageUsageFlags::TRANSFER_DST),
                "surface does not support transfer destination"
            );
            let modes =
                ins.get_physical_device_surface_present_modes_khr(g.physical, self.surface)?;
            self.mode = if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else {
                vk::PresentModeKHR::FIFO
            };
            let formats = ins.get_physical_device_surface_formats_khr(g.physical, self.surface)?;
            let format = formats
                .iter()
                .find(|f| {
                    matches!(
                        f.format,
                        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                    ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .context("surface lacks an sRGB BGRA8 presentation format")?;
            let mut n = caps.min_image_count.max(3);
            if caps.max_image_count != 0 {
                n = n.min(caps.max_image_count);
            }
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|&a| caps.supported_composite_alpha.contains(a))
            .context("unsupported composite alpha")?;
            let timed = DisplayTiming::supported(g, self.surface).unwrap_or_else(|e| {
                eprintln!("Display timing surface query unavailable: {e:#}");
                false
            });
            let flags = if timed {
                vk::SwapchainCreateFlagsKHR::PRESENT_ID_2
                    | vk::SwapchainCreateFlagsKHR::PRESENT_TIMING_EXT
            } else {
                Default::default()
            };
            let info = vk::SwapchainCreateInfoKHR::builder()
                .flags(flags)
                .surface(self.surface)
                .min_image_count(n)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(actual)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(self.mode)
                .clipped(true)
                .old_swapchain(self.chain);
            let chain = g.dev.create_swapchain_khr(&info, None)?;
            let old_chain = std::mem::replace(&mut self.chain, chain);
            let old_finished = std::mem::take(&mut self.finished);
            let old_timing = self.timing.take();
            if !old_chain.is_null() {
                // Defer old swapchain and its present-finished semaphores across several
                // timeline-retired frames instead of stalling the queue with queue_wait_idle.
                self.retired.push_back(RetiredSwapchain {
                    chain: old_chain,
                    finished: old_finished,
                    _timing: old_timing,
                    retire_after_frames: 4,
                });
            }
            self.timing = if timed {
                DisplayTiming::new(g, chain)
                    .map_err(|e| eprintln!("Display timing unavailable: {e:#}"))
                    .ok()
            } else {
                None
            };
            self.images = g.dev.get_swapchain_images_khr(chain)?;
            for _ in &self.images {
                self.finished.push(
                    g.dev
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                );
            }
            self.extent = extent;
            self.dirty = false;
            Ok(true)
        }
    }
    pub fn acquire(
        &mut self,
        extent: [u32; 2],
        slot: usize,
        recreate_ms: &mut f64,
    ) -> Result<Option<Acquired>> {
        unsafe {
            if self.dirty || self.extent != extent {
                let start = std::time::Instant::now();
                let ready = self.recreate(extent)?;
                *recreate_ms = start.elapsed().as_secs_f64() * 1000.;
                if !ready {
                    return Ok(None);
                }
            }
            match self.gpu.dev.acquire_next_image_khr(
                self.chain,
                u64::MAX,
                self.available[slot],
                vk::Fence::null(),
            ) {
                Ok((index, status)) => {
                    self.dirty = status == vk::SuccessCode::SUBOPTIMAL_KHR;
                    Ok(Some(Acquired {
                        image: self.images[index as usize],
                        index,
                        available: self.available[slot],
                        finished: self.finished[index as usize],
                    }))
                }
                Err(vk::ErrorCode::OUT_OF_DATE_KHR) => {
                    self.dirty = true;
                    Ok(None)
                }
                Err(e) => Err(e.into()),
            }
        }
    }
    pub fn present(
        &mut self,
        f: Acquired,
        submission: u64,
        trace: Option<&mut live_trace::Trace>,
    ) -> Result<()> {
        unsafe {
            let chains = [self.chain];
            let wait = [f.finished];
            let indices = [f.index];
            if let (Some(timing), Some(trace)) = (&mut self.timing, trace)
                && let Err(e) = timing.poll(&self.gpu, self.chain, trace)
            {
                eprintln!("Display timing unavailable: {e:#}");
                self.timing = None;
            }
            let mut info = vk::PresentInfoKHR::builder()
                .swapchains(&chains)
                .wait_semaphores(&wait)
                .image_indices(&indices);
            let request = self.timing.as_ref().and_then(DisplayTiming::request);
            let ids = [submission];
            let mut id_info = vk::PresentId2KHR::builder().present_ids(&ids);
            let mut timing_info;
            if let Some(req) = request.as_ref() {
                timing_info =
                    vk::PresentTimingsInfoEXT::builder().timing_infos(std::slice::from_ref(req));
                info = info.push_next(&mut id_info).push_next(&mut timing_info);
            }
            match self.gpu.dev.queue_present_khr(self.gpu.queues[0], &info) {
                Ok(status) => {
                    if request.is_some() {
                        self.timing.as_mut().unwrap().submitted();
                    }
                    self.dirty |= status == vk::SuccessCode::SUBOPTIMAL_KHR;
                }
                Err(vk::ErrorCode::OUT_OF_DATE_KHR) => self.dirty = true,
                Err(e) => return Err(e.into()),
            }
            Ok(())
        }
    }

    pub fn collect_retired(&mut self) {
        for item in &mut self.retired {
            item.retire_after_frames = item.retire_after_frames.saturating_sub(1);
        }
        while self
            .retired
            .front()
            .is_some_and(|item| item.retire_after_frames == 0)
        {
            let old = self.retired.pop_front().unwrap();
            unsafe {
                for sem in old.finished {
                    self.gpu.dev.destroy_semaphore(sem, None);
                }
                self.gpu.dev.destroy_swapchain_khr(old.chain, None);
            }
        }
    }
}
impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            let g = &self.gpu;
            let _ = g.dev.device_wait_idle();
            for old in self.retired.drain(..) {
                for s in old.finished {
                    g.dev.destroy_semaphore(s, None);
                }
                g.dev.destroy_swapchain_khr(old.chain, None);
            }
            for s in self.finished.drain(..) {
                g.dev.destroy_semaphore(s, None);
            }
            for semaphore in self.available {
                g.dev.destroy_semaphore(semaphore, None);
            }
            g.dev.destroy_swapchain_khr(self.chain, None);
            g.instance().destroy_surface_khr(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests;

use super::*;
use std::ffi::CString;

pub(super) struct Request {
    #[cfg(render_lab_ngx)]
    runtime: Vec<u16>,
    #[cfg(render_lab_ngx)]
    logs: Vec<u16>,
}

#[cfg(not(render_lab_ngx))]
impl Request {
    pub fn from_env() -> Result<Self> {
        anyhow::bail!("build with RENDER_LAB_NGX_SDK to enable NVIDIA NGX")
    }

    pub fn extensions(&self, _: vk::Instance, _: vk::PhysicalDevice) -> Result<Vec<CString>> {
        unreachable!()
    }

    pub fn open(
        self,
        _: vk::PFN_vkGetInstanceProcAddr,
        _: vk::PhysicalDevice,
        _: Arc<device::DeviceOwner>,
    ) -> Result<Context> {
        unreachable!()
    }
}

#[cfg(not(render_lab_ngx))]
pub(super) enum Context {}

#[cfg(not(render_lab_ngx))]
impl Context {
    pub fn evaluate(
        &self,
        _: crate::rdg::ViewId,
        _: vk::CommandBuffer,
        _: [(&Image, ImageDesc); 4],
        _: crate::rdg::Dlss,
    ) -> Result<()> {
        match *self {}
    }
    pub fn mark_submitted(&self, _: &[u64]) {
        match *self {}
    }
    pub fn collect_retired(&self, _: &Gpu, _: &queues::Timelines) -> Result<()> {
        match *self {}
    }
}

#[cfg(render_lab_ngx)]
#[path = "ngx_descriptors.rs"]
mod descriptors;

#[cfg(any(render_lab_ngx, test))]
#[path = "ngx_lifecycle.rs"]
mod lifecycle;

#[cfg(render_lab_ngx)]
mod native {
    use super::*;
    use anyhow::{Context as _, ensure};
    use std::{
        ffi::{CStr, c_void},
        os::windows::ffi::OsStrExt,
        path::PathBuf,
        ptr::{NonNull, null_mut},
        sync::Mutex,
    };

    use super::descriptors::VendorDescriptors;
    use super::lifecycle::{ApiCall, Retirement};

    #[repr(C)]
    struct NgxImage {
        image: vk::Image,
        view: vk::ImageView,
        format: u32,
        aspect: u32,
        width: u32,
        height: u32,
    }

    unsafe extern "C" {
        fn lab_ngx_extensions(
            instance: vk::Instance,
            physical: vk::PhysicalDevice,
            runtime: *const u16,
            logs: *const u16,
            count: *mut u32,
            properties: *mut *mut vk::ExtensionProperties,
        ) -> u32;
        fn lab_ngx_open(
            instance: vk::Instance,
            physical: vk::PhysicalDevice,
            device: vk::Device,
            get_instance: vk::PFN_vkGetInstanceProcAddr,
            get_device: vk::PFN_vkGetDeviceProcAddr,
            runtime: *const u16,
            logs: *const u16,
            context: *mut *mut c_void,
        ) -> u32;
        fn lab_ngx_evaluate(
            context: *mut c_void,
            feature_inout: *mut *mut c_void,
            cmd: vk::CommandBuffer,
            images: *const NgxImage,
            hdr: u32,
            reset: u32,
            jitter: *const f32,
        ) -> u32;
        fn lab_ngx_release_handle(handle: *mut c_void);
        fn lab_ngx_close(context: *mut c_void);
    }

    fn status(code: u32, operation: &str) -> Result<()> {
        ensure!(code == 1, "NVIDIA NGX {operation} returned 0x{code:08x}");
        Ok(())
    }

    impl Request {
        pub fn from_env() -> Result<Self> {
            let runtime = std::env::var_os("RENDER_LAB_NGX_RUNTIME")
                .map(PathBuf::from)
                .context("set RENDER_LAB_NGX_RUNTIME to the NVSDK feature DLL directory")?;
            let runtime = std::path::absolute(runtime)?;
            ensure!(
                runtime.join("nvngx_dlss.dll").is_file(),
                "NGX runtime directory has no nvngx_dlss.dll"
            );
            // NGX may still write its logs during deferred shutdown. Use one stable
            // per-user cache directory even when Windows reaps a stalled vendor thread.
            let directory = std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
                .join("RenderLab")
                .join("NGX");
            let directory = if std::fs::create_dir_all(&directory).is_ok() {
                directory
            } else {
                let exe = std::env::current_exe()?;
                let dir = exe
                    .parent()
                    .context("missing executable directory")?
                    .join("render-lab-ngx");
                std::fs::create_dir_all(&dir)?;
                dir
            };
            let wide = |path: &std::path::Path| path.as_os_str().encode_wide().chain([0]).collect();
            Ok(Self {
                runtime: wide(&runtime),
                logs: wide(&directory),
            })
        }

        pub fn extensions(
            &self,
            instance: vk::Instance,
            physical: vk::PhysicalDevice,
        ) -> Result<Vec<CString>> {
            let _guard = ApiCall::enter()?;
            let mut count = 0;
            let mut data = null_mut();
            unsafe {
                status(
                    lab_ngx_extensions(
                        instance,
                        physical,
                        self.runtime.as_ptr(),
                        self.logs.as_ptr(),
                        &mut count,
                        &mut data,
                    ),
                    "extension discovery",
                )?;
                if count == 0 {
                    return Ok(vec![]);
                }
                ensure!(
                    !data.is_null(),
                    "NGX extension discovery returned no properties"
                );
                Ok(std::slice::from_raw_parts(data, count as usize)
                    .iter()
                    .map(|extension| CStr::from_ptr(extension.extension_name.as_ptr()).to_owned())
                    .collect())
            }
        }

        pub fn open(
            self,
            get_instance: vk::PFN_vkGetInstanceProcAddr,
            physical: vk::PhysicalDevice,
            owner: Arc<device::DeviceOwner>,
        ) -> Result<Context> {
            let _guard = ApiCall::enter()?;
            let instance = owner.instance();
            let device = &owner.dev;
            let descriptors = VendorDescriptors::new(device)?;
            let retirement = Retirement::new()?;
            let mut pointer = null_mut();
            let code = unsafe {
                lab_ngx_open(
                    instance.handle(),
                    physical,
                    device.handle(),
                    get_instance,
                    instance.commands().get_device_proc_addr,
                    self.runtime.as_ptr(),
                    self.logs.as_ptr(),
                    &mut pointer,
                )
            };
            drop(_guard);
            let result = status(code, "initialization or capability query");
            let Some(pointer) = NonNull::new(pointer) else {
                result?;
                anyhow::bail!("NGX returned no context");
            };
            let context = Context {
                state: Mutex::new(State {
                    session: Some(Session {
                        pointer,
                        handles: Vec::new(),
                        _request: self,
                        _device: owner,
                    }),
                    active: std::collections::HashMap::new(),
                    retired: Vec::new(),
                    last_retire: Vec::new(),
                }),
                descriptors,
                retirement,
            };
            result?;
            Ok(context)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Config {
        input: [u32; 2],
        output: [u32; 2],
        hdr: bool,
    }

    struct FeatureHandle(NonNull<c_void>);
    // Access to SDK handles is serialized by ApiCall; retirement releases them on the RHI thread.
    unsafe impl Send for FeatureHandle {}

    struct State {
        session: Option<Session>,
        active: std::collections::HashMap<crate::rdg::ViewId, (Config, FeatureHandle)>,
        retired: Vec<(Vec<u64>, FeatureHandle)>,
        last_retire: Vec<u64>,
    }

    pub(crate) struct Context {
        descriptors: VendorDescriptors,
        state: Mutex<State>,
        retirement: Retirement<Session>,
    }

    struct Session {
        pointer: NonNull<c_void>,
        handles: Vec<FeatureHandle>,
        _request: Request,
        _device: Arc<device::DeviceOwner>,
    }
    // Access to this SDK handle is serialized by ApiCall; retirement owns it exclusively.
    unsafe impl Send for Session {}
    impl super::lifecycle::Close for Session {
        fn close(self) {
            unsafe {
                for handle in self.handles {
                    lab_ngx_release_handle(handle.0.as_ptr());
                }
                lab_ngx_close(self.pointer.as_ptr());
            }
        }
    }

    impl Context {
        pub fn evaluate(
            &self,
            view_id: crate::rdg::ViewId,
            cmd: vk::CommandBuffer,
            images: [(&Image, ImageDesc); 4],
            pass: crate::rdg::Dlss,
        ) -> Result<()> {
            let mut state = self.state.lock().unwrap();
            let pointer = state
                .session
                .as_ref()
                .expect("live NGX session")
                .pointer
                .as_ptr();
            let _guard = ApiCall::enter()?;
            let config = Config {
                input: images[0].1.extent,
                output: images[3].1.extent,
                hdr: pass.hdr,
            };
            let changed = state.active.get(&view_id).map(|(c, _)| *c) != Some(config);
            let mut feature_ptr = if changed {
                if let Some((_, old)) = state.active.remove(&view_id) {
                    let target = state.last_retire.clone();
                    state.retired.push((target, old));
                }
                null_mut()
            } else {
                state
                    .active
                    .get(&view_id)
                    .map_or(null_mut(), |(_, h)| h.0.as_ptr())
            };
            unsafe {
                let images = images.map(|(image, desc)| NgxImage {
                    image: image.raw,
                    view: image.view,
                    format: image.format.as_raw() as u32,
                    aspect: image.range.aspect_mask.bits(),
                    width: desc.extent[0],
                    height: desc.extent[1],
                });
                self.descriptors.bind(cmd);
                let code = lab_ngx_evaluate(
                    pointer,
                    &mut feature_ptr,
                    cmd,
                    images.as_ptr(),
                    u32::from(pass.hdr),
                    u32::from(changed || pass.reset),
                    pass.jitter.as_ptr(),
                );
                if code != 1 {
                    if let Some(old) = state.active.remove(&view_id).map(|(_, h)| h) {
                        let target = state.last_retire.clone();
                        state.retired.push((target, old));
                    } else if let Some(ptr) = NonNull::new(feature_ptr) {
                        let target = state.last_retire.clone();
                        state.retired.push((target, FeatureHandle(ptr)));
                    }
                    status(code, "DLSS evaluation")?;
                }
                if changed {
                    let handle = NonNull::new(feature_ptr)
                        .context("NGX did not return a DLSS feature handle")?;
                    state
                        .active
                        .insert(view_id, (config, FeatureHandle(handle)));
                }
            }
            Ok(())
        }

        pub fn mark_submitted(&self, retire: &[u64]) {
            let mut state = self.state.lock().unwrap();
            state.last_retire.clear();
            state.last_retire.extend_from_slice(retire);
        }

        pub fn collect_retired(&self, gpu: &Gpu, timelines: &queues::Timelines) -> Result<()> {
            let mut state = self.state.lock().unwrap();
            if state.retired.is_empty() {
                return Ok(());
            }
            let mut ready = Vec::new();
            let mut keep = Vec::new();
            for (target, handle) in state.retired.drain(..) {
                let done = target.is_empty() || timelines.ready(gpu, &target)?;
                if done {
                    ready.push(handle);
                } else {
                    keep.push((target, handle));
                }
            }
            state.retired = keep;
            drop(state);
            if !ready.is_empty() {
                let _guard = ApiCall::enter()?;
                for handle in ready {
                    unsafe {
                        lab_ngx_release_handle(handle.0.as_ptr());
                    }
                }
            }
            Ok(())
        }
    }

    impl Drop for Context {
        fn drop(&mut self) {
            let state = self.state.get_mut().unwrap();
            if let Some(mut session) = state.session.take() {
                for (_, (_, active)) in state.active.drain() {
                    session.handles.push(active);
                }
                for (_, retired) in state.retired.drain(..) {
                    session.handles.push(retired);
                }
                self.retirement.close(session);
            }
        }
    }
}

#[cfg(render_lab_ngx)]
pub(super) use native::Context;

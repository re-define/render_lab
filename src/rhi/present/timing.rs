//! Query the viewport presentation engine without scheduling a target time or waiting for a result.
use super::*;
use vk::{
    ExtPresentTimingExtensionDeviceCommands, KhrGetSurfaceCapabilities2ExtensionInstanceCommands,
};

const STAGE: vk::PresentStageFlagsEXT = vk::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT;
const CAPACITY: u32 = 64;

pub(super) struct DisplayTiming {
    domain_id: u64,
    outstanding: u32,
}
impl DisplayTiming {
    pub(super) unsafe fn supported(g: &Gpu, surface: vk::SurfaceKHR) -> Result<bool> {
        if !g.display_timing {
            return Ok(false);
        }
        let mut timing = vk::PresentTimingSurfaceCapabilitiesEXT::default();
        let mut ids = vk::SurfaceCapabilitiesPresentId2KHR::default();
        let mut caps = vk::SurfaceCapabilities2KHR::builder()
            .push_next(&mut timing)
            .push_next(&mut ids);
        g.instance().get_physical_device_surface_capabilities2_khr(
            g.physical,
            &vk::PhysicalDeviceSurfaceInfo2KHR::builder().surface(surface),
            &mut caps,
        )?;
        Ok(ids.present_id2_supported != 0
            && timing.present_timing_supported != 0
            && timing.present_stage_queries.contains(STAGE))
    }
    pub(super) unsafe fn new(g: &Gpu, chain: vk::SwapchainKHR) -> Result<Self> {
        let mut props = vk::SwapchainTimeDomainPropertiesEXT::default();
        g.dev
            .get_swapchain_time_domain_properties_ext(chain, &mut props)?;
        let count = props.time_domain_count as usize;
        ensure!(count > 0, "swapchain has no presentation time domains");
        let mut domains = vec![vk::TimeDomainKHR::default(); count];
        let mut ids = vec![0; count];
        props.time_domains = domains.as_mut_ptr();
        props.time_domain_ids = ids.as_mut_ptr();
        g.dev
            .get_swapchain_time_domain_properties_ext(chain, &mut props)?;
        ensure!(
            props.time_domain_count > 0,
            "presentation time domains disappeared"
        );
        g.dev
            .set_swapchain_present_timing_queue_size_ext(chain, CAPACITY)?;
        Ok(Self {
            domain_id: ids[0],
            outstanding: 0,
        })
    }
    pub(super) fn request(&self) -> Option<vk::PresentTimingInfoEXT> {
        (self.outstanding < CAPACITY).then(|| {
            vk::PresentTimingInfoEXT::builder()
                .time_domain_id(self.domain_id)
                .present_stage_queries(STAGE)
                .build()
        })
    }
    pub(super) fn submitted(&mut self) {
        self.outstanding += 1;
    }
    pub(super) unsafe fn poll(
        &mut self,
        gpu: &Gpu,
        chain: vk::SwapchainKHR,
        trace: &mut live_trace::Trace,
    ) -> Result<()> {
        if self.outstanding == 0 {
            return Ok(());
        }
        let mut stages = [vk::PresentStageTimeEXT::default(); 8];
        let mut rows = stages
            .each_mut()
            .map(|stage| vk::PastPresentationTimingEXT {
                present_stage_count: 1,
                present_stages: stage,
                ..Default::default()
            });
        let mut results = vk::PastPresentationTimingPropertiesEXT {
            presentation_timing_count: rows.len() as u32,
            presentation_timings: rows.as_mut_ptr(),
            ..Default::default()
        };
        let info = vk::PastPresentationTimingInfoEXT::builder().swapchain(chain);
        let result = (gpu.dev.commands().get_past_presentation_timing_ext)(
            gpu.dev.handle(),
            &*info,
            &mut results,
        );
        ensure!(
            result == vk::Result::SUCCESS || result == vk::Result::INCOMPLETE,
            "get presentation timings: {result:?}"
        );
        for (r, stage) in rows
            .iter()
            .zip(stages)
            .take(results.presentation_timing_count as usize)
        {
            if r.report_complete != 0 {
                self.outstanding = self.outstanding.saturating_sub(1);
                trace.display(
                    r.present_id,
                    chain.as_raw(),
                    r.time_domain_id,
                    r.time_domain.as_raw(),
                    if stage.stage == STAGE { stage.time } else { 0 },
                );
            }
        }
        Ok(())
    }
}

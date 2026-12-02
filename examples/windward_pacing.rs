//! Drive the same tour from a wall clock without waiting for each frame or running an encoder.
use anyhow::{Context, Result, ensure};
use render_lab::{
    experiments::{self, windward},
    render::post::Mode,
    rhi::Frame,
};
use std::{
    io::Write,
    path::PathBuf,
    ptr::{null, null_mut},
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::HWND, System::LibraryLoader::GetModuleHandleW, UI::WindowsAndMessaging::*,
};

const EXTENT: [u32; 2] = [1920, 1080];

struct HiddenViewport(HWND);

impl HiddenViewport {
    fn open() -> Result<Self> {
        unsafe {
            // The swapchain matches the client extent in physical pixels.
            SetProcessDPIAware();
            let hwnd = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                windows_sys::w!("STATIC"),
                windows_sys::w!("Windward pacing"),
                WS_POPUP,
                0,
                0,
                EXTENT[0] as i32,
                EXTENT[1] as i32,
                null_mut(),
                null_mut(),
                GetModuleHandleW(null()),
                null(),
            );
            if hwnd.is_null() {
                return Err(std::io::Error::last_os_error())
                    .context("create hidden Vulkan viewport");
            }
            Ok(Self(hwnd))
        }
    }

    fn pump(&self) {
        unsafe {
            let mut message = MSG::default();
            while PeekMessageW(&mut message, self.0, 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
    }
}

impl Drop for HiddenViewport {
    fn drop(&mut self) {
        unsafe { DestroyWindow(self.0) };
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let present = args.iter().any(|arg| arg == "--present");
    let mut args = args.into_iter().filter(|arg| arg != "--present");
    let path = PathBuf::from(
        args.next()
            .context("usage: windward_pacing [--present] OUT.jsonl [seconds] [Hz]")?,
    );
    let seconds = args
        .next()
        .map(|s| s.to_string_lossy().parse::<u32>())
        .transpose()?
        .unwrap_or(48);
    let hz = args
        .next()
        .map(|s| s.to_string_lossy().parse::<u32>())
        .transpose()?
        .unwrap_or(30);
    ensure!(
        (1..=300).contains(&seconds) && (1..=120).contains(&hz) && args.next().is_none(),
        "invalid pacing interval"
    );
    // Drop the engine first so its RHI thread releases the surface while the HWND is alive.
    let viewport = present.then(HiddenViewport::open).transpose()?;
    let mut engine = experiments::open(windward::scene()?)?;
    if let Some(viewport) = &viewport {
        unsafe { engine.set_viewport_window(viewport.0 as isize) };
    }
    engine.select_post(Mode::Taa)?;
    engine.set_ordered_completions(true);
    let route = engine.camera_route.context("missing causeway route")?;
    let slots = seconds * hz;
    let mut next = 0;
    let mut admitted = 0;
    let mut ticks = 0;
    let mut records = Vec::new();
    let mut present_requests = 0;
    let mut readback_frames = 0;
    engine.prepare_initial_view(EXTENT)?;
    let origin = Instant::now();
    let mut collect = |f: Frame, records: &mut Vec<serde_json::Value>| {
        let p = f.profile;
        let present_requested = p.tick_to_present_request_ms.is_some();
        let readback = !f.pixels.is_empty();
        present_requests += usize::from(present_requested);
        readback_frames += usize::from(readback);
        records.push(serde_json::json!({"kind":"frame","tick":p.tick_id,"snapshot":p.snapshot_id,"submission":p.submission_id,
            "retired_ms":f.completed.duration_since(origin).as_secs_f64()*1000.,"gpu_ms":p.gpu_span_ms,
            "latency_ms":p.tick_to_completion_ms,"build_ms":p.build_ms,"main_ms":p.main_ms,
            "render_queue_ms":p.render_queue_ms,"rhi_queue_ms":p.rhi_queue_ms,"rhi_prepare_ms":p.rhi_prepare_ms,
            "acquire_ms":p.acquire_ms,"record_ms":p.record_ms,"submit_ms":p.submit_ms,"present_ms":p.present_ms,
            "tick_to_present_request_ms":p.tick_to_present_request_ms,"retire_ms":p.retire_ms,"rhi_ms":p.rhi_ms,
            "output_readback_ms":p.output_readback_ms,
            "present_requested":present_requested,"presentation":f.presentation,"readback":readback}));
    };
    let pump = || {
        if let Some(viewport) = &viewport {
            viewport.pump();
        }
    };
    while next < slots {
        pump();
        let deadline = origin + Duration::from_secs_f64(f64::from(next) / f64::from(hz));
        while Instant::now() < deadline {
            pump();
            if let Some(frame) = engine.take_frame() {
                collect(frame.map_err(anyhow::Error::msg)?, &mut records);
            }
            std::thread::sleep(
                deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(2)),
            );
        }
        while let Some(frame) = engine.take_frame() {
            collect(frame.map_err(anyhow::Error::msg)?, &mut records);
        }
        let slot = ((origin.elapsed().as_secs_f64() * f64::from(hz)) as u32).clamp(next, slots - 1);
        engine.camera = engine.route_camera(route, slot as f32 / (slots - 1).max(1) as f32);
        let dt = if ticks == 0 {
            0.
        } else {
            (slot - next + 1) as f32 / hz as f32
        };
        admitted += usize::from(engine.tick(dt, EXTENT)?);
        ticks += 1;
        next = slot + 1;
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while records.len() < admitted {
        pump();
        ensure!(
            Instant::now() < deadline,
            "timed out retiring the last pacing frames"
        );
        if let Some(frame) = engine.take_frame() {
            collect(frame.map_err(anyhow::Error::msg)?, &mut records);
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    for record in records {
        writeln!(out, "{record}")?;
    }
    writeln!(
        out,
        "{}",
        serde_json::json!({"kind":"summary","seconds":seconds,"hz":hz,"extent":EXTENT,
        "mode":if present {"present"} else {"offscreen"},"present_requests":present_requests,"readback_frames":readback_frames,
        "initial_view":engine.initial_view,"target_slots":slots,"ticks":ticks,"submitted":admitted,"missed_tick_slots":slots-ticks,
        "rejected_ticks":ticks as usize-admitted})
    )?;
    out.flush()?;
    ensure!(
        !present || present_requests > 0,
        "no swapchain present request during the run"
    );
    Ok(())
}

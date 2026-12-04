//! Optional viewport telemetry. The RHI never waits for the consumer or for display feedback.
use super::{
    frame::{CpuFrameTimes, FrameProfile},
    vk,
};
use anyhow::{Context, Result};
use serde::{Serialize, Serializer};
use std::{
    fs::File,
    io::{BufWriter, Write},
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
};

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Event {
    Frame {
        tick: u64,
        submission: u64,
        skipped: u64,
        extent: [u32; 2],
        #[serde(serialize_with = "serialize_mode")]
        mode: vk::PresentModeKHR,
        cpu_us: CpuFrameTimes,
        gpu_ms: Option<f64>,
        extract_ms: f64,
    },
    Display {
        submission: u64,
        chain: u64,
        clock: u64,
        domain: i32,
        first_pixel_out_ns: u64,
    },
}
fn serialize_mode<S: Serializer>(
    mode: &vk::PresentModeKHR,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&format_args!("{mode:?}"))
}

pub(super) struct Trace {
    tx: Option<SyncSender<Event>>,
    writer: Option<JoinHandle<std::io::Result<()>>>,
    lost: usize,
}
impl Trace {
    pub fn open() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("RENDER_LAB_LIVE_TRACE") else {
            return Ok(None);
        };
        let file = File::create(&path).with_context(|| format!("create live trace {path:?}"))?;
        let (tx, rx) = mpsc::sync_channel::<Event>(4096);
        let writer = thread::Builder::new()
            .name("lab-live-trace".into())
            .spawn(move || {
                let mut out = BufWriter::new(file);
                for event in rx {
                    serde_json::to_writer(&mut out, &event)?;
                    out.write_all(b"\n")?;
                }
                out.flush()
            })?;
        Ok(Some(Self {
            tx: Some(tx),
            writer: Some(writer),
            lost: 0,
        }))
    }
    fn send(&mut self, event: Event) {
        if self.tx.as_ref().unwrap().try_send(event).is_err() {
            self.lost += 1;
        }
    }
    pub fn frame(
        &mut self,
        p: &FrameProfile,
        times: &CpuFrameTimes,
        extent: [u32; 2],
        mode: vk::PresentModeKHR,
    ) {
        self.send(Event::Frame {
            tick: p.tick_id,
            submission: p.submission_id,
            skipped: p.skipped_render_ticks,
            extent,
            mode,
            cpu_us: times.clone(),
            gpu_ms: p.gpu_span_ms,
            extract_ms: p.extract_ms,
        });
    }
    pub fn display(
        &mut self,
        submission: u64,
        chain: u64,
        clock: u64,
        domain: i32,
        first_pixel_out_ns: u64,
    ) {
        self.send(Event::Display {
            submission,
            chain,
            clock,
            domain,
            first_pixel_out_ns,
        });
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
        self.tx.take();
        match self.writer.take().unwrap().join() {
            Ok(Ok(())) => eprintln!("LIVE_TRACE_END lost_events={}", self.lost),
            result => eprintln!("Live trace writer failed: {result:?}"),
        }
    }
}

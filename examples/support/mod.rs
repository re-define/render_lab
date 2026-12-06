//! Wait for the single in-flight frame used by the synchronous comparison programs.
use anyhow::Result;
use render_lab::{engine::Engine, rhi::Frame};
use std::time::{Duration, Instant};

pub fn wait_frame(engine: &Engine, deadline: Instant, _poll_interval: Duration) -> Result<Frame> {
    engine
        .wait_frame(deadline.saturating_duration_since(Instant::now()))
        .ok_or_else(|| anyhow::anyhow!("GPU frame timed out"))?
        .map_err(anyhow::Error::msg)
}

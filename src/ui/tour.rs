//! Camera playback shared by the R key and the foreground CLI tour.
use anyhow::{Result, ensure};
use gpui::{Window, px, size};
use render_lab::engine::Engine;
use std::time::{Duration, Instant};

pub(super) enum Tour {
    Idle,
    Waiting {
        viewport: Option<[u32; 2]>,
        resize_started: Option<Instant>,
    },
    Playing {
        elapsed: f32,
        automatic: bool,
    },
}

impl Tour {
    pub(super) fn toggle_manual(&mut self) {
        *self = match self {
            Self::Idle => Self::Playing {
                elapsed: 0.,
                automatic: false,
            },
            _ => Self::Idle,
        };
    }

    pub(super) fn is_automatic(&self) -> bool {
        matches!(
            self,
            Self::Waiting { .. }
                | Self::Playing {
                    automatic: true,
                    ..
                }
        )
    }

    /// Return true after sampling the CLI tour endpoint, so the caller can tick it before exiting.
    pub(super) fn advance(
        &mut self,
        engine: &mut Engine,
        window: &mut Window,
        extent: Option<[u32; 2]>,
        step: f32,
        now: Instant,
    ) -> Result<bool> {
        let Some(route) = engine.camera_route else {
            ensure!(!self.is_automatic(), "scene has no camera tour");
            *self = Self::Idle;
            return Ok(false);
        };
        if let Self::Waiting {
            viewport,
            resize_started,
        } = self
        {
            let Some(actual) = extent else {
                return Ok(false);
            };
            if let Some(target) = *viewport
                && target != actual
            {
                if let Some(start) = *resize_started {
                    ensure!(
                        now - start < Duration::from_secs(3),
                        "requested {target:?} physical pixels, measured {actual:?}"
                    );
                } else {
                    let delta = |i: usize| {
                        px((target[i] as f32 - actual[i] as f32) / window.scale_factor())
                    };
                    let old = window.bounds().size;
                    window.resize(size(old.width + delta(0), old.height + delta(1)));
                    *resize_started = Some(now);
                }
                return Ok(false);
            }
            if !window.is_window_active() {
                return Ok(false);
            }
            let (tick, snapshot) = engine.frame_ids();
            println!(
                "LIVE_TOUR_BEGIN tick={} prior_snapshot={snapshot} post={:?} route_seconds={}",
                tick + 1,
                engine.post.mode(),
                route.seconds
            );
            *self = Self::Playing {
                elapsed: 0.,
                automatic: true,
            };
        }
        let Self::Playing { elapsed, automatic } = self else {
            return Ok(false);
        };
        let progress = (*elapsed / route.seconds).min(1.);
        engine.camera = engine.route_camera(route, progress);
        if progress < 1. {
            *elapsed += step;
            return Ok(false);
        }
        let finished = *automatic;
        *self = Self::Idle;
        Ok(finished)
    }
}

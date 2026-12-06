use super::*;

#[derive(Clone, Default)]
pub(super) struct HudMetrics {
    pub fps: f64,
    pub fps_1pct: f64,
    pub frame_ms: f64,
    pub gpu_ms: f64,
    pub cpu_ms: f64,
    pub extent: [u32; 2],
    pub mode: String,
    pub temporal: &'static str,
    pub vram_used_mib: f64,
    pub vram_budget_mib: f64,
    pub vram_pct: f64,
    pub passes: usize,
    pub resources: usize,
    pub template_hit: bool,
    pub history_frame_ms: Vec<f32>,
    pub history_gpu_ms: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Hud {
    metrics: Option<HudMetrics>,
}

impl Hud {
    pub fn update(&mut self, metrics: HudMetrics, cx: &mut Context<Self>) {
        self.metrics = Some(metrics);
        cx.notify();
    }
}

fn fps_color(fps: f64) -> u32 {
    if fps >= 58. {
        0x4ade80
    } else if fps >= 30. {
        0xfbbf24
    } else {
        0xf87171
    }
}

fn badge(text: impl Into<SharedString>, bg_hex: u32, fg_hex: u32) -> Div {
    div()
        .px_2()
        .py(px(1.))
        .rounded_sm()
        .bg(rgb(bg_hex))
        .text_color(rgb(fg_hex))
        .text_xs()
        .child(text.into())
}

impl Render for Hud {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .items_start()
            .p_3()
            .font_family("Segoe UI")
            .when_some(self.metrics.clone(), |hud, m| {
                let frame_hist = m.history_frame_ms.clone();
                let gpu_hist = m.history_gpu_ms.clone();
                let sparkline = canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| {
                        let w = f32::from(bounds.size.width);
                        let h = f32::from(bounds.size.height);
                        if w <= 2. || h <= 2. {
                            return;
                        }
                        let max_ms = frame_hist
                            .iter()
                            .chain(gpu_hist.iter())
                            .copied()
                            .fold(20.0_f32, f32::max)
                            .clamp(20., 66.7);
                        // 60 FPS (16.67 ms) and 120 FPS (8.33 ms) subtle guide lines
                        for (target_ms, color) in [(16.67_f32, 0xfbbf2444), (8.33_f32, 0x4ade8033)]
                        {
                            if target_ms < max_ms {
                                let y = h - (target_ms / max_ms) * h;
                                window.paint_quad(fill(
                                    Bounds::new(
                                        bounds.origin + point(px(0.), px(y)),
                                        size(px(w), px(1.)),
                                    ),
                                    rgba(color),
                                ));
                            }
                        }
                        let count = frame_hist.len().max(gpu_hist.len()).max(1);
                        let step = w / count as f32;
                        let bar_w = (step - 1.).max(1.5);
                        for i in 0..count {
                            let x = i as f32 * step;
                            if let Some(&fms) = frame_hist.get(i) {
                                let bh = ((fms / max_ms).clamp(0., 1.) * h).max(1.);
                                let col = if fms > 33.3 {
                                    0xf8717177
                                } else if fms > 16.67 {
                                    0xfbbf2466
                                } else {
                                    0x64748b66
                                };
                                window.paint_quad(fill(
                                    Bounds::new(
                                        bounds.origin + point(px(x), px(h - bh)),
                                        size(px(bar_w), px(bh)),
                                    ),
                                    rgba(col),
                                ));
                            }
                            if let Some(&gms) = gpu_hist.get(i) {
                                let gh = ((gms / max_ms).clamp(0., 1.) * h).max(1.);
                                window.paint_quad(fill(
                                    Bounds::new(
                                        bounds.origin + point(px(x), px(h - gh)),
                                        size(px(bar_w), px(gh)),
                                    ),
                                    rgba(0x38bdf8cc),
                                ));
                            }
                        }
                    },
                )
                .w(px(286.))
                .h(px(30.))
                .rounded_sm()
                .bg(rgba(0x090f18aa));

                let vram_text = if m.vram_budget_mib > 0. {
                    format!(
                        "VRAM {:.0} / {:.0} MiB ({:.1}%)",
                        m.vram_used_mib, m.vram_budget_mib, m.vram_pct
                    )
                } else {
                    format!("VRAM {:.0} MiB", m.vram_used_mib)
                };

                hud.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .px_3()
                        .py_2()
                        .rounded_lg()
                        .border_1()
                        .border_color(rgba(0x4a6b8a55))
                        .bg(rgba(0x0b121de6))
                        .text_color(rgb(0xe2eef7))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_3()
                                .child(
                                    div()
                                        .flex()
                                        .items_baseline()
                                        .gap_2()
                                        .child(
                                            div()
                                                .text_base()
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(rgb(fps_color(m.fps)))
                                                .child(format!("{:.1} FPS", m.fps)),
                                        )
                                        .child(div().text_xs().text_color(rgb(0x94a9be)).child(
                                            format!("1%L {:.0} · {:.1} ms", m.fps_1pct, m.frame_ms),
                                        )),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(badge(
                                            format!("{}×{}", m.extent[0], m.extent[1]),
                                            0x1a2838,
                                            0xb8d0e6,
                                        ))
                                        .child(badge(m.temporal, 0x1e3246, 0x7dd3fc)),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_3()
                                .text_xs()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(div().size(px(6.)).rounded_full().bg(rgb(0x38bdf8)))
                                        .child(
                                            div()
                                                .text_color(rgb(0xdbeafe))
                                                .child(format!("GPU {:.2} ms", m.gpu_ms)),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(div().size(px(6.)).rounded_full().bg(rgb(0xa78bfa)))
                                        .child(
                                            div()
                                                .text_color(rgb(0xd4d4f7))
                                                .child(format!("CPU {:.2} ms", m.cpu_ms)),
                                        ),
                                )
                                .child(div().text_color(rgb(0x94a9be)).child(m.mode.clone())),
                        )
                        .child(sparkline)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .text_xs()
                                .text_color(rgb(0x9cb3c9))
                                .child(vram_text)
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(format!("{} passes · {} res", m.passes, m.resources))
                                        .child(badge(
                                            if m.template_hit { "RDG HIT" } else { "RDG NEW" },
                                            if m.template_hit { 0x16382b } else { 0x3b2c17 },
                                            if m.template_hit { 0x6ee7b7 } else { 0xfcd34d },
                                        )),
                                ),
                        ),
                )
            })
    }
}

pub(super) fn open(
    viewport: &dyn viewport::ViewportSurface,
    cx: &mut App,
) -> anyhow::Result<Entity<Hud>> {
    let mut mounted = Ok(());
    let window = cx.open_window(
        WindowOptions {
            titlebar: None,
            window_bounds: Some(WindowBounds::Windowed(Bounds::new(
                point(px(0.), px(0.)),
                size(px(360.), px(160.)),
            ))),
            focus: false,
            show: false,
            kind: WindowKind::PopUp,
            window_background: WindowBackgroundAppearance::Transparent,
            is_resizable: false,
            is_minimizable: false,
            ..Default::default()
        },
        |window, cx| {
            mounted = viewport.attach_overlay(window);
            cx.new(|_| Hud::default())
        },
    )?;
    if let Err(error) = mounted {
        let _ = window.update(cx, |_, window, _| window.remove_window());
        return Err(error);
    }
    window.entity(cx)
}

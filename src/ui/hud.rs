use super::{theme, viewport};
use gpui::{prelude::*, *};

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
    pub sim_summary: String,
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

fn format_vram_compact(used_mib: f64, budget_mib: f64, pct: f64) -> String {
    if budget_mib >= 1024. {
        format!(
            "{:.1}/{:.1} GiB ({:.0}%)",
            used_mib / 1024.,
            budget_mib / 1024.,
            pct
        )
    } else if budget_mib > 0. {
        format!("{used_mib:.0}/{budget_mib:.0} MiB")
    } else {
        format!("{used_mib:.0} MiB")
    }
}

impl Render for Hud {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .items_start()
            .p_3()
            .font_family(theme::UI_FONT)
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
                                    0x64748b55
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
                .w_full()
                .h(px(34.))
                .rounded_sm()
                .bg(rgba(0x080d15bb));

                let vram = format_vram_compact(m.vram_used_mib, m.vram_budget_mib, m.vram_pct);

                hud.child(
                    div()
                        .w(px(324.))
                        .flex()
                        .flex_col()
                        .gap_2()
                        .px(px(14.))
                        .py(px(10.))
                        .rounded_lg()
                        .border_1()
                        .border_color(rgba(0x3d587366))
                        .bg(rgba(0x0b121de8))
                        .text_color(rgb(theme::TEXT_PRIMARY))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .child(
                                    div()
                                        .flex()
                                        .items_baseline()
                                        .gap_2()
                                        .child(
                                            div()
                                                .font_family(theme::MONO_FONT)
                                                .text_base()
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(rgb(theme::fps_color(m.fps)))
                                                .child(format!("{:.0} FPS", m.fps)),
                                        )
                                        .child(
                                            div()
                                                .font_family(theme::MONO_FONT)
                                                .text_xs()
                                                .text_color(rgb(theme::TEXT_SECONDARY))
                                                .child(format!(
                                                    "{:.1}ms · 1%L {:.0}",
                                                    m.frame_ms, m.fps_1pct
                                                )),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(theme::pill(
                                            format!("{}×{}", m.extent[0], m.extent[1]),
                                            0x1a2838,
                                            0xb8d0e6,
                                        ))
                                        .child(theme::pill(m.temporal, 0x1e3246, 0x7dd3fc)),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .text_xs()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_3()
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(5.))
                                                .child(
                                                    div()
                                                        .size(px(6.))
                                                        .rounded_full()
                                                        .bg(rgb(theme::ACCENT_CYAN)),
                                                )
                                                .child(
                                                    div()
                                                        .font_family(theme::MONO_FONT)
                                                        .text_color(rgb(0xdbeafe))
                                                        .child(format!("GPU {:.1}ms", m.gpu_ms)),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(5.))
                                                .child(
                                                    div()
                                                        .size(px(6.))
                                                        .rounded_full()
                                                        .bg(rgb(theme::ACCENT_PURPLE)),
                                                )
                                                .child(
                                                    div()
                                                        .font_family(theme::MONO_FONT)
                                                        .text_color(rgb(0xd4d4f7))
                                                        .child(format!("CPU {:.1}ms", m.cpu_ms)),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .font_family(theme::MONO_FONT)
                                        .text_color(rgb(theme::TEXT_SECONDARY))
                                        .child(vram),
                                ),
                        )
                        .child(sparkline)
                        .when(!m.sim_summary.is_empty(), |d| {
                            d.child(
                                div()
                                    .font_family(theme::MONO_FONT)
                                    .text_xs()
                                    .text_color(rgb(0x93c5fd))
                                    .child(m.sim_summary.clone()),
                            )
                        })
                        .when(!m.mode.is_empty() && m.mode != "Swapchain", |d| {
                            d.child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT_MUTED))
                                    .child(m.mode.clone()),
                            )
                        }),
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
                size(px(360.), px(188.)),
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

use super::*;
use render_lab::rhi::{FrameMemory, FrameProfile};

impl Studio {
    pub(super) fn telemetry_tab(&self) -> Div {
        let d = &self.telemetry.display;
        let p = &d.profile;
        let max_stage = d.stages.iter().copied().fold(1.0_f64, f64::max);

        let mut timing_card = theme::section_card().child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0xdbeafe))
                        .child("Pipeline Timings (Smoothed)"),
                )
                .child(
                    div()
                        .font_family(theme::MONO_FONT)
                        .text_color(rgb(theme::TEXT_MUTED))
                        .child(if self.telemetry.frozen {
                            format!("Frame #{}", theme::format_count(d.captured_frame))
                        } else {
                            "2 Hz EMA".into()
                        }),
                ),
        );

        for ((label, color), ms) in state::STAGE_META.into_iter().zip(d.stages) {
            let frac = (ms / max_stage).clamp(0., 1.) as f32;
            let bar = canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let w = f32::from(bounds.size.width) * frac;
                    if w > 0.5 {
                        window.paint_quad(fill(
                            Bounds::new(bounds.origin, size(px(w), bounds.size.height)),
                            rgb(color),
                        ));
                    }
                },
            )
            .flex_1()
            .h(px(6.))
            .rounded_sm()
            .bg(rgb(theme::BG_WELL));

            timing_card = timing_card.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .w(px(82.))
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(label),
                    )
                    .child(bar)
                    .child(
                        div()
                            .w(px(64.))
                            .flex()
                            .justify_end()
                            .font_family(theme::MONO_FONT)
                            .text_color(rgb(theme::TEXT_PRIMARY))
                            .child(format!("{ms:.2} ms")),
                    ),
            );
        }

        let mem_card = memory_card(&d.memory, p, &d.gpu);

        let mut counters_card = theme::section_card().child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(0xdbeafe))
                .child("Scene Details & GPU Counters"),
        );

        if let Some(status) = self.engine.transition_status() {
            counters_card =
                counters_card.child(div().text_xs().text_color(rgb(0xfcd34d)).child(format!(
                    "Map transition · {} · {:?} · {:.0} ms",
                    status.target, status.phase, status.elapsed_ms
                )));
        }
        for line in &d.scene_details {
            counters_card = counters_card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0xb8cde0))
                    .child(line.clone()),
            );
        }
        for (name, n) in d.counters.iter() {
            if *n > 0 {
                counters_card = counters_card.child(
                    div()
                        .flex()
                        .justify_between()
                        .text_xs()
                        .py(px(2.))
                        .border_b_1()
                        .border_color(rgb(theme::BORDER_SUBTLE))
                        .child(div().text_color(rgb(theme::TEXT_SECONDARY)).child(*name))
                        .child(
                            div()
                                .font_family(theme::MONO_FONT)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(theme::TEXT_PRIMARY))
                                .child(theme::format_count(*n)),
                        ),
                );
            }
        }

        div().flex().flex_col().flex_1().min_h_0().child(
            div()
                .id("telemetry-scroll")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .flex()
                .flex_col()
                .gap_3()
                .child(timing_card)
                .child(mem_card)
                .child(counters_card),
        )
    }
}

fn memory_card(mem: &FrameMemory, p: &FrameProfile, gpu_name: &str) -> Div {
    let managed = &mem.managed;
    let driver_used = managed.driver_heap_usage_bytes;
    let driver_budget = managed.driver_heap_budget_bytes;
    let pct = if driver_budget > 0 {
        (driver_used as f64 / driver_budget as f64 * 100.).clamp(0., 100.)
    } else {
        0.
    };
    let frac = (pct / 100.) as f32;
    let vram_bar = canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            let w = f32::from(bounds.size.width) * frac;
            if w > 0.5 {
                let col = if frac > 0.85 {
                    theme::ACCENT_DANGER
                } else if frac > 0.65 {
                    theme::ACCENT_WARN
                } else {
                    0x34d399
                };
                window.paint_quad(fill(
                    Bounds::new(bounds.origin, size(px(w), bounds.size.height)),
                    rgb(col),
                ));
            }
        },
    )
    .w_full()
    .h(px(6.))
    .rounded_sm()
    .bg(rgb(theme::BG_WELL));

    let kv = |k: &'static str, v: String| {
        div()
            .flex()
            .justify_between()
            .gap_2()
            .text_xs()
            .child(div().text_color(rgb(theme::TEXT_SECONDARY)).child(k))
            .child(
                div()
                    .font_family(theme::MONO_FONT)
                    .text_color(rgb(theme::TEXT_PRIMARY))
                    .child(v),
            )
    };

    let dl = &managed.device_local;
    theme::section_card()
        .child(
            div()
                .flex()
                .justify_between()
                .items_center()
                .text_xs()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0xdbeafe))
                        .child("Memory & Streaming"),
                )
                .child(theme::pill(
                    if p.extraction_full_rebuild {
                        "FULL REBUILD"
                    } else {
                        "INCREMENTAL"
                    },
                    if p.extraction_full_rebuild {
                        0x3d2224
                    } else {
                        0x143529
                    },
                    if p.extraction_full_rebuild {
                        0xfca5a5
                    } else {
                        0x6ee7b7
                    },
                )),
        )
        .when(!gpu_name.is_empty(), |card| {
            card.child(
                div()
                    .text_xs()
                    .truncate()
                    .text_color(rgb(theme::TEXT_MUTED))
                    .child(gpu_name.to_owned()),
            )
        })
        .child(vram_bar)
        .child(kv(
            "Driver VRAM",
            if driver_budget > 0 {
                format!(
                    "{} / {} ({pct:.1}%)",
                    theme::format_bytes(driver_used),
                    theme::format_bytes(driver_budget)
                )
            } else {
                theme::format_bytes(mem.device_local_bytes)
            },
        ))
        .child(kv(
            "VRAM Breakdown",
            format!(
                "Tr {} · As {} · St {} · RT {}",
                theme::format_bytes(dl.transient),
                theme::format_bytes(dl.asset),
                theme::format_bytes(dl.stream_page + dl.stream_texture),
                theme::format_bytes(dl.acceleration + dl.build_scratch)
            ),
        ))
        .child(kv(
            "RDG Device / Host",
            format!(
                "{} / {}",
                theme::format_bytes(mem.device_local_bytes),
                theme::format_bytes(mem.nonlocal_bytes)
            ),
        ))
        .child(kv(
            "Transient Alias Reuse",
            theme::format_bytes(p.transient_reuse_bytes),
        ))
        .child(kv(
            "Dynamic / Skin Uploads",
            format!(
                "{} / {}",
                theme::format_bytes(p.dynamic_upload_bytes),
                theme::format_bytes(p.skin_pose_upload_bytes)
            ),
        ))
        .child(kv(
            "Stream Pages (C/R/Ret)",
            format!(
                "{} / {} / {}",
                managed.stream_page_counters.created,
                managed.stream_page_counters.relocated,
                managed.stream_page_counters.retired
            ),
        ))
        .child(kv(
            "ECS Visited / Xform",
            format!(
                "{} / {}",
                theme::format_count(p.extracted_entities as u64),
                theme::format_count(p.updated_transforms as u64)
            ),
        ))
}

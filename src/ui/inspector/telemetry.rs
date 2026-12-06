use super::*;
use render_lab::rhi::FrameMemory;

impl Studio {
    pub(super) fn telemetry_tab(&self) -> Div {
        let p = &self.profile;
        let gpu_ms = p
            .gpu_span_ms
            .unwrap_or_else(|| self.passes.iter().map(|x| x.ms).sum());
        let stages = [
            ("GPU Span", gpu_ms, 0x38bdf8),
            ("Main Tick", p.main_ms, 0x4ade80),
            ("Extract", p.extract_ms, 0x34d399),
            ("RDG Build", p.build_ms, 0xa78bfa),
            ("RDG Compile", p.compile_ms, 0xc084fc),
            ("RHI Prepare", p.preparation.rhi_prepare_ms, 0xfbbf24),
            ("Record Cmds", p.record_ms, 0xf59e0b),
            ("WSI Acquire", p.acquire_ms, 0xfb923c),
            ("Submit", p.submit_ms, 0xf87171),
            ("Retire", p.retire_ms, 0x94a3b8),
        ];
        let max_stage = stages.iter().map(|s| s.1).fold(1.0_f64, f64::max);

        let mut timing_card = div()
            .rounded_md()
            .bg(rgb(0x152030))
            .p_2()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(0xdbeafe))
                    .child("Frame Pipeline Timings"),
            );

        for (label, ms, color) in stages {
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
            .bg(rgb(0x0c131e));

            timing_card = timing_card.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .child(div().w(px(78.)).text_color(rgb(0x9ab3cc)).child(label))
                    .child(bar)
                    .child(
                        div()
                            .w(px(56.))
                            .flex()
                            .justify_end()
                            .text_color(rgb(0xe2eef7))
                            .child(format!("{ms:.2} ms")),
                    ),
            );
        }

        let mem_card = memory_card(&self.memory, p);

        let mut counters_card = div()
            .rounded_md()
            .bg(rgb(0x152030))
            .p_2()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(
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
        if let Ok(lines) = self.scene_inspector.details(
            &self.engine.world,
            self.engine.movement.target(&self.engine.world),
        ) {
            for line in lines {
                counters_card =
                    counters_card.child(div().text_xs().text_color(rgb(0xb8cde0)).child(line));
            }
        }
        for (name, n) in self.counters.iter() {
            if *n > 0 {
                counters_card = counters_card.child(
                    div()
                        .flex()
                        .justify_between()
                        .text_xs()
                        .py(px(1.))
                        .border_b_1()
                        .border_color(rgb(0x1c293b))
                        .child(div().text_color(rgb(0x90a8c0)).child(*name))
                        .child(
                            div()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(0xe8f3fc))
                                .child(format!("{n}")),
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
                .gap_2()
                .child(timing_card)
                .child(mem_card)
                .child(counters_card),
        )
    }
}

fn memory_card(mem: &FrameMemory, p: &FrameProfile) -> Div {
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
                    0xf87171
                } else if frac > 0.65 {
                    0xfbbf24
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
    .bg(rgb(0x0c131e));

    let kv = |k: &'static str, v: String| {
        div()
            .flex()
            .justify_between()
            .text_xs()
            .child(div().text_color(rgb(0x8ea4ba)).child(k))
            .child(div().text_color(rgb(0xe2eef7)).child(v))
    };

    let dl = &managed.device_local;
    div()
        .rounded_md()
        .bg(rgb(0x152030))
        .p_2()
        .flex()
        .flex_col()
        .gap(px(4.))
        .child(
            div()
                .flex()
                .justify_between()
                .text_xs()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0xdbeafe))
                        .child("Memory, Streaming & Extraction"),
                )
                .child(pill(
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
        .child(vram_bar)
        .child(kv(
            "Driver VRAM",
            if driver_budget > 0 {
                format!(
                    "{} / {} ({pct:.1}%)",
                    format_bytes(driver_used),
                    format_bytes(driver_budget)
                )
            } else {
                format_bytes(mem.device_local_bytes)
            },
        ))
        .child(kv(
            "VRAM Breakdown",
            format!(
                "Tr {} · As {} · St {} · RT {}",
                format_bytes(dl.transient),
                format_bytes(dl.asset),
                format_bytes(dl.stream_page + dl.stream_texture),
                format_bytes(dl.acceleration + dl.build_scratch)
            ),
        ))
        .child(kv(
            "RDG Device / Nonlocal",
            format!(
                "{} / {}",
                format_bytes(mem.device_local_bytes),
                format_bytes(mem.nonlocal_bytes)
            ),
        ))
        .child(kv(
            "Transient Alias Reuse",
            format_bytes(p.transient_reuse_bytes),
        ))
        .child(kv(
            "Dynamic / Skin Uploads",
            format!(
                "{} / {}",
                format_bytes(p.dynamic_upload_bytes),
                format_bytes(p.skin_pose_upload_bytes)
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
            format!("{} / {}", p.extracted_entities, p.updated_transforms),
        ))
}

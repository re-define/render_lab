use super::*;

impl Studio {
    pub(super) fn passes_tab(&self, cx: &mut Context<Self>) -> Div {
        let d = &self.telemetry.display;
        let mut gfx = (0usize, 0.0_f64);
        let mut comp = (0usize, 0.0_f64);
        let mut xfer = (0usize, 0.0_f64);
        for p in &d.passes {
            match p.queue {
                Queue::Graphics => {
                    gfx.0 += 1;
                    gfx.1 += p.ms;
                }
                Queue::Compute => {
                    comp.0 += 1;
                    comp.1 += p.ms;
                }
                Queue::Transfer => {
                    xfer.0 += 1;
                    xfer.1 += p.ms;
                }
            }
        }
        let total_gpu_ms = d.gpu_ms.max(gfx.1 + comp.1 + xfer.1).max(0.001);

        let queue_card = |label: &'static str, color: u32, (count, ms): (usize, f64)| {
            div()
                .flex_1()
                .rounded_md()
                .bg(rgb(theme::BG_CARD))
                .border_1()
                .border_color(rgb(theme::BORDER_SUBTLE))
                .border_l_2()
                .border_color(rgb(color))
                .px_3()
                .py(px(6.))
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(theme::TEXT_SECONDARY))
                        .child(label)
                        .child(
                            div()
                                .font_family(theme::MONO_FONT)
                                .child(format!("{count}")),
                        ),
                )
                .child(
                    div()
                        .font_family(theme::MONO_FONT)
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(color))
                        .child(format!("{ms:.2} ms")),
                )
        };

        let summary_strip = div()
            .flex()
            .gap_2()
            .child(queue_card(
                "Graphics",
                theme::queue_color(Queue::Graphics),
                gfx,
            ))
            .child(queue_card(
                "Compute",
                theme::queue_color(Queue::Compute),
                comp,
            ))
            .child(queue_card(
                "Transfer",
                theme::queue_color(Queue::Transfer),
                xfer,
            ));

        let gantt = self.gpu_gantt_strip(total_gpu_ms);

        let filter_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        theme::filter_chip(
                            "qf-all",
                            "All",
                            self.inspector.queue_filter.is_none(),
                            0x7dd3fc,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.queue_filter = None;
                            cx.notify();
                        })),
                    )
                    .child(
                        theme::filter_chip(
                            "qf-gfx",
                            "Gfx",
                            self.inspector.queue_filter == Some(Queue::Graphics),
                            theme::queue_color(Queue::Graphics),
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.queue_filter = Some(Queue::Graphics);
                            cx.notify();
                        })),
                    )
                    .child(
                        theme::filter_chip(
                            "qf-comp",
                            "Comp",
                            self.inspector.queue_filter == Some(Queue::Compute),
                            theme::queue_color(Queue::Compute),
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.queue_filter = Some(Queue::Compute);
                            cx.notify();
                        })),
                    )
                    .child(
                        theme::filter_chip(
                            "qf-xfer",
                            "Xfer",
                            self.inspector.queue_filter == Some(Queue::Transfer),
                            theme::queue_color(Queue::Transfer),
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.queue_filter = Some(Queue::Transfer);
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .id("sort-passes")
                    .cursor_pointer()
                    .px(px(8.))
                    .py(px(3.))
                    .rounded_sm()
                    .border_1()
                    .border_color(rgb(if self.inspector.sort_by_gpu {
                        theme::ACCENT_PURPLE
                    } else {
                        theme::BORDER_CARD
                    }))
                    .bg(rgb(if self.inspector.sort_by_gpu {
                        0x2d2144
                    } else {
                        theme::BG_CARD
                    }))
                    .text_xs()
                    .text_color(rgb(if self.inspector.sort_by_gpu {
                        0xd8b4fe
                    } else {
                        theme::TEXT_SECONDARY
                    }))
                    .child(if self.inspector.sort_by_gpu {
                        "Slowest ↓"
                    } else {
                        "DAG Order"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.inspector.sort_by_gpu = !this.inspector.sort_by_gpu;
                        cx.notify();
                    })),
            );

        let mut panel = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .gap(px(10.))
            .child(summary_strip)
            .child(gantt)
            .child(filter_bar);

        if let Some(res_id) = self.inspector.focused_resource {
            let res_name = d
                .resources
                .iter()
                .find(|r| r.id == res_id)
                .map_or_else(|| format!("Resource #{res_id}"), |r| r.name.clone());
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_3()
                    .py(px(5.))
                    .rounded_md()
                    .bg(rgb(0x1b2e44))
                    .border_1()
                    .border_color(rgb(theme::ACCENT_CYAN))
                    .text_xs()
                    .child(
                        div()
                            .truncate()
                            .text_color(rgb(0xbae6fd))
                            .child(format!("Resource: {res_name}")),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_3()
                            .child(
                                div()
                                    .id("jump-focused-res")
                                    .cursor_pointer()
                                    .text_color(rgb(0x7dd3fc))
                                    .child("Lifetime →")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.inspector.tab = InspectorTab::Resources;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                div()
                                    .id("clear-focused-res")
                                    .cursor_pointer()
                                    .text_color(rgb(0xfca5a5))
                                    .child("×")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.inspector.focused_resource = None;
                                        cx.notify();
                                    })),
                            ),
                    ),
            );
        }

        if let Some(detail) = self.selected_pass_detail(total_gpu_ms, cx) {
            panel = panel.child(detail);
        }

        panel.child(self.pass_dag_list(total_gpu_ms, cx))
    }

    fn gpu_gantt_strip(&self, total_gpu_ms: f64) -> Div {
        let d = &self.telemetry.display;
        let mut lanes = 1usize;
        let mut bars = Vec::new();
        for (idx, p) in d.passes.iter().enumerate() {
            if let Some([start, end]) = p.interval {
                lanes = lanes.max(p.batch.queue + 1);
                bars.push((
                    idx,
                    p.batch.queue,
                    start.max(0.) as f32,
                    end.max(start) as f32,
                    theme::queue_color(p.queue),
                ));
            }
        }
        let span = bars
            .iter()
            .map(|b| b.3)
            .fold(total_gpu_ms as f32, f32::max)
            .max(0.01);
        let selected = self.inspector.selected_pass;
        let lane_h = 13.0_f32;
        let total_h = (lanes as f32 * lane_h + 6.).clamp(20., 48.);
        let timeline = canvas(
            |_, _, _| (),
            move |bounds, _, window, _| {
                let w = f32::from(bounds.size.width);
                if w <= 2. {
                    return;
                }
                for lane in 0..lanes {
                    let y = lane as f32 * lane_h + 3.;
                    window.paint_quad(fill(
                        Bounds::new(
                            bounds.origin + point(px(0.), px(y)),
                            size(px(w), px(lane_h - 3.)),
                        ),
                        rgba(0x090f18bb),
                    ));
                }
                for &(idx, lane, s, e, col) in &bars {
                    let x0 = (s / span).clamp(0., 1.) * w;
                    let bw = (((e - s) / span) * w).max(2.);
                    let y = lane as f32 * lane_h + 3.;
                    let fill_col = if selected == Some(idx) { 0xffffff } else { col };
                    window.paint_quad(fill(
                        Bounds::new(
                            bounds.origin + point(px(x0), px(y)),
                            size(px(bw.min(w - x0)), px(lane_h - 3.)),
                        ),
                        rgb(fill_col),
                    ));
                }
            },
        )
        .w_full()
        .h(px(total_h));

        div()
            .rounded_md()
            .bg(rgb(theme::BG_CARD))
            .border_1()
            .border_color(rgb(theme::BORDER_SUBTLE))
            .px_3()
            .py_2()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(theme::TEXT_SECONDARY))
                    .child(format!(
                        "Timeline · {} queue{} · {} barriers",
                        lanes,
                        if lanes == 1 { "" } else { "s" },
                        d.profile.resource_barriers,
                    ))
                    .child(
                        div()
                            .font_family(theme::MONO_FONT)
                            .text_color(rgb(theme::TEXT_PRIMARY))
                            .child(format!("{span:.2} ms")),
                    ),
            )
            .child(timeline)
    }

    fn selected_pass_detail(&self, total_gpu_ms: f64, cx: &mut Context<Self>) -> Option<Div> {
        let sel = self.inspector.selected_pass?;
        let d = &self.telemetry.display;
        let p = d.passes.get(sel)?;
        let pct = (p.ms / total_gpu_ms * 100.).clamp(0., 100.);
        let children: Vec<usize> = d
            .passes
            .iter()
            .enumerate()
            .filter_map(|(i, other)| other.parents.contains(&sel).then_some(i))
            .collect();

        let interval_str = p
            .interval
            .map_or_else(|| "—".into(), |[a, b]| format!("{a:.2}–{b:.2} ms"));

        let mut dep_row = div().flex().flex_wrap().gap(px(5.));
        for &parent in &p.parents {
            if let Some(pp) = d.passes.get(parent) {
                dep_row = dep_row.child(
                    div()
                        .id(("jump-parent", parent))
                        .cursor_pointer()
                        .px(px(6.))
                        .py(px(2.))
                        .rounded_sm()
                        .bg(rgb(0x16324a))
                        .hover(|s| s.bg(rgb(0x1f4564)))
                        .text_xs()
                        .text_color(rgb(0x7dd3fc))
                        .child(format!("↑ #{parent} {}", pp.name))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = Some(parent);
                            cx.notify();
                        })),
                );
            }
        }
        for &child in &children {
            if let Some(cp) = d.passes.get(child) {
                dep_row = dep_row.child(
                    div()
                        .id(("jump-child", child))
                        .cursor_pointer()
                        .px(px(6.))
                        .py(px(2.))
                        .rounded_sm()
                        .bg(rgb(0x3a2a16))
                        .hover(|s| s.bg(rgb(0x4d381e)))
                        .text_xs()
                        .text_color(rgb(0xfcd34d))
                        .child(format!("↓ #{child} {}", cp.name))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = Some(child);
                            cx.notify();
                        })),
                );
            }
        }

        let mut res_list = div()
            .id("pass-resources-list")
            .max_h(px(140.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(4.));

        for (i, r) in p.resources.iter().enumerate() {
            let (dir_lbl, dir_bg, dir_fg) = match (r.reads, r.writes) {
                (true, true) => ("RW", 0x3b2c15, 0xfbbf24),
                (false, true) => ("W", 0x133829, 0x34d399),
                _ => ("R", 0x152f46, 0x38bdf8),
            };
            let (k_bg, k_fg) = theme::kind_colors(r.kind);
            let res_id = r.id;
            let focused = self.inspector.focused_resource == Some(res_id);
            res_list = res_list.child(
                div()
                    .id(("pass-res", i))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .px(px(8.))
                    .py(px(4.))
                    .rounded_sm()
                    .bg(rgb(if focused { 0x1e354d } else { 0x111a26 }))
                    .hover(|s| s.bg(rgb(theme::BG_CARD_HOVER)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.inspector.focused_resource =
                            if this.inspector.focused_resource == Some(res_id) {
                                None
                            } else {
                                Some(res_id)
                            };
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .min_w_0()
                            .flex_1()
                            .child(theme::pill(dir_lbl, dir_bg, dir_fg))
                            .child(theme::pill(r.kind, k_bg, k_fg))
                            .child(
                                div()
                                    .text_xs()
                                    .truncate()
                                    .text_color(rgb(theme::TEXT_PRIMARY))
                                    .child(r.name.clone()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .text_xs()
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(r.detail.clone())
                            .child(theme::pill(r.access.clone(), 0x1a2636, 0x9cb3c9)),
                    ),
            );
        }

        let mut card = div()
            .rounded_md()
            .bg(rgb(theme::BG_CARD_ELEVATED))
            .border_1()
            .border_color(rgb(theme::BORDER_CARD))
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .min_w_0()
                            .child(theme::pill(format!("#{sel}"), 0x223347, 0xb8d0e6))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .truncate()
                                    .text_color(rgb(theme::TEXT_PRIMARY))
                                    .child(p.name.clone()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .font_family(theme::MONO_FONT)
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::queue_color(p.queue)))
                                    .child(format!("{:.2} ms ({:.1}%)", p.ms, pct)),
                            )
                            .child(
                                div()
                                    .id("close-pass-detail")
                                    .cursor_pointer()
                                    .px(px(5.))
                                    .rounded_sm()
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT_MUTED))
                                    .hover(|s| {
                                        s.bg(rgb(theme::BG_CARD_HOVER))
                                            .text_color(rgb(theme::TEXT_PRIMARY))
                                    })
                                    .child("×")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.inspector.selected_pass = None;
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap(px(5.))
                    .child(theme::pill(
                        format!("{:?}", p.queue),
                        0x1e2d40,
                        theme::queue_color(p.queue),
                    ))
                    .child(theme::pill(p.op, 0x232f42, 0xcbd5e1))
                    .child(theme::pill(p.phase.key(), 0x1d293a, 0x9cb3c9))
                    .child(theme::pill(
                        format!("Q{} #{} · {interval_str}", p.batch.queue, p.batch.signal),
                        0x152030,
                        theme::TEXT_SECONDARY,
                    )),
            );

        if !p.parents.is_empty() || !children.is_empty() {
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_MUTED))
                            .child(format!(
                                "Dependencies (↑{} parents · ↓{} children)",
                                p.parents.len(),
                                children.len()
                            )),
                    )
                    .child(dep_row),
            );
        }

        if !p.resources.is_empty() {
            let writes = p.resources.iter().filter(|r| r.writes).count();
            let reads = p.resources.iter().filter(|r| r.reads).count();
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_MUTED))
                            .child(format!("Resources ({reads} R · {writes} W)"))
                            .child("click to highlight"),
                    )
                    .child(res_list),
            );
        }

        if !p.barriers.is_empty() {
            let barriers = div()
                .id("pass-barriers-list")
                .max_h(px(64.))
                .overflow_y_scroll()
                .flex()
                .flex_col()
                .gap(px(2.))
                .children(p.barriers.iter().map(|b| {
                    div()
                        .text_xs()
                        .text_color(rgb(0xb2c7dc))
                        .child(format!("• {b}"))
                }));
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_MUTED))
                            .child(format!("Barriers ({})", p.barriers.len())),
                    )
                    .child(barriers),
            );
        }

        Some(card)
    }

    fn pass_dag_list(&self, total_gpu_ms: f64, cx: &mut Context<Self>) -> Stateful<Div> {
        const ROW: f32 = 50.;
        let d = &self.telemetry.display;
        let mut order: Vec<usize> = d
            .passes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                self.inspector
                    .queue_filter
                    .is_none_or(|q| p.queue == q)
                    .then_some(i)
            })
            .collect();
        if self.inspector.sort_by_gpu {
            order.sort_by(|&a, &b| d.passes[b].ms.total_cmp(&d.passes[a].ms));
        }

        let show_edges = !self.inspector.sort_by_gpu && self.inspector.queue_filter.is_none();
        let height = px(order.len() as f32 * ROW);
        let selected = self.inspector.selected_pass;
        let max_pass_ms = d.passes.iter().map(|p| p.ms).fold(0.001_f64, f64::max);

        let lines = if show_edges {
            let edges = d
                .passes
                .iter()
                .enumerate()
                .flat_map(|(to, p)| p.parents.iter().map(move |&from| (from, to)))
                .collect::<Vec<_>>();
            Some(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| {
                        for layer in 0..3 {
                            for &(from, to) in &edges {
                                let kind = if selected == Some(to) {
                                    1
                                } else if selected == Some(from) {
                                    2
                                } else {
                                    0
                                };
                                if kind != layer {
                                    continue;
                                }
                                let color = match kind {
                                    1 => rgb(theme::ACCENT_CYAN),
                                    2 => rgb(0xf59e0b),
                                    _ => rgba(0x30425888),
                                };
                                let thickness = if kind == 0 { 1. } else { 1.5 };
                                let x = 4. + (from % 6) as f32 * 4.;
                                let top = from as f32 * ROW + 28.;
                                let bottom = to as f32 * ROW + 20.;
                                let seg = |w: &mut Window, sx: f32, sy: f32, sw: f32, sh: f32| {
                                    w.paint_quad(fill(
                                        Bounds::new(
                                            bounds.origin + point(px(sx), px(sy)),
                                            size(px(sw), px(sh)),
                                        ),
                                        color,
                                    ));
                                };
                                seg(window, x, top, 30. - x, thickness);
                                seg(window, x, top, thickness, (bottom - top).max(1.));
                                seg(window, x, bottom, 30. - x, thickness);
                            }
                        }
                    },
                )
                .w(px(32.))
                .h(height),
            )
        } else {
            None
        };

        let mut nodes = div().flex_col().flex().flex_1().min_w_0();
        for (list_idx, &row) in order.iter().enumerate() {
            let pass = &d.passes[row];
            let qcol = theme::queue_color(pass.queue);
            let is_sel = selected == Some(row);
            let is_parent = selected
                .and_then(|s| d.passes.get(s))
                .is_some_and(|s| s.parents.contains(&row));
            let is_child = selected.is_some_and(|s| pass.parents.contains(&s));
            let res_touch = self.inspector.focused_resource.and_then(|rid| {
                pass.resources
                    .iter()
                    .find(|r| r.id == rid)
                    .map(|r| (r.reads, r.writes))
            });
            let heat_frac = (pass.ms / max_pass_ms).clamp(0., 1.) as f32;
            let pct = (pass.ms / total_gpu_ms * 100.).clamp(0., 100.);
            let reads = pass.resources.iter().filter(|r| r.reads).count();
            let writes = pass.resources.iter().filter(|r| r.writes).count();

            let bg_col = if is_sel {
                theme::BG_CARD_ACTIVE
            } else if res_touch.is_some() {
                0x1b2e42
            } else if is_parent || is_child {
                0x182435
            } else {
                theme::BG_CARD
            };

            let heat_bar = canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let w = f32::from(bounds.size.width) * heat_frac;
                    if w > 0.5 {
                        window.paint_quad(fill(
                            Bounds::new(bounds.origin, size(px(w), bounds.size.height)),
                            rgba((qcol << 8) | 0x33),
                        ));
                    }
                },
            )
            .w_full()
            .h(px(3.));

            let mut top_line = div().flex().items_center().justify_between().gap_2().child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .font_family(theme::MONO_FONT)
                            .text_xs()
                            .text_color(rgb(theme::TEXT_MUTED))
                            .child(format!("#{row}")),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(if is_sel {
                                FontWeight::SEMIBOLD
                            } else {
                                FontWeight::NORMAL
                            })
                            .truncate()
                            .text_color(rgb(theme::TEXT_PRIMARY))
                            .child(pass.name.clone()),
                    ),
            );

            if let Some((r, w)) = res_touch {
                let (lbl, bg, fg) = match (r, w) {
                    (true, true) => ("RW", 0x3b2c15, 0xfbbf24),
                    (false, true) => ("W", 0x133829, 0x34d399),
                    _ => ("R", 0x152f46, 0x38bdf8),
                };
                top_line = top_line.child(theme::pill(lbl, bg, fg));
            }
            top_line = top_line.child(
                div()
                    .font_family(theme::MONO_FONT)
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(if pass.ms >= 1.0 { 0xfcd34d } else { qcol }))
                    .child(format!("{:.2} ms", pass.ms)),
            );

            let bottom_line = div()
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .text_color(rgb(theme::TEXT_MUTED))
                .child(format!("{} · {}", pass.op, pass.phase.key()))
                .child(
                    div()
                        .font_family(theme::MONO_FONT)
                        .child(format!("R{reads} W{writes} · {pct:.1}%")),
                );

            let node = div()
                .id(("pass-row", list_idx))
                .cursor_pointer()
                .h(px(44.))
                .px(px(10.))
                .py(px(4.))
                .flex()
                .flex_col()
                .justify_between()
                .rounded_md()
                .border_l_2()
                .border_color(rgb(if is_sel { 0xf8fafc } else { qcol }))
                .bg(rgb(bg_col))
                .hover(|s| s.bg(rgb(theme::BG_CARD_HOVER)))
                .child(top_line)
                .child(bottom_line)
                .child(heat_bar)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.inspector.selected_pass = if this.inspector.selected_pass == Some(row) {
                        None
                    } else {
                        Some(row)
                    };
                    cx.notify();
                }));

            nodes = nodes.child(
                div()
                    .h(px(ROW))
                    .flex()
                    .flex_col()
                    .justify_center()
                    .child(node),
            );
        }

        div()
            .id("rdg-passes-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .child(
                div()
                    .flex()
                    .when_some(lines, |d, l| d.child(l))
                    .child(nodes),
            )
    }
}

use super::*;
use render_lab::rhi::ResourceReport;

impl Studio {
    pub(super) fn resources_tab(&self, cx: &mut Context<Self>) -> Div {
        let total_logical: u64 = self.resources.iter().map(|r| r.bytes).sum();
        let transient_count = self
            .resources
            .iter()
            .filter(|r| r.backing == "Transient")
            .count();

        let summary = div()
            .rounded_md()
            .bg(rgb(0x152030))
            .p_2()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(0xdbeafe))
                    .child(format!(
                        "{} live RDG resources ({transient_count} transient)",
                        self.resources.len()
                    ))
                    .child(format!("Logical {}", format_bytes(total_logical))),
            )
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(0x8ea4ba))
                    .child(format!(
                        "Device {} · Nonlocal {}",
                        format_bytes(self.memory.device_local_bytes),
                        format_bytes(self.memory.nonlocal_bytes)
                    ))
                    .child(format!(
                        "Alias reuse {}",
                        format_bytes(self.profile.transient_reuse_bytes)
                    )),
            );

        let filters = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_1()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(
                        filter_chip(
                            "bf-all",
                            "All",
                            self.inspector.backing_filter.is_none(),
                            0x7dd3fc,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.backing_filter = None;
                            cx.notify();
                        })),
                    )
                    .child(
                        filter_chip(
                            "bf-trans",
                            "Transient",
                            self.inspector.backing_filter == Some("Transient"),
                            0xd8b4fe,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.backing_filter = Some("Transient");
                            cx.notify();
                        })),
                    )
                    .child(
                        filter_chip(
                            "bf-img",
                            "Image",
                            self.inspector.backing_filter == Some("Image"),
                            0x7dd3fc,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.backing_filter = Some("Image");
                            cx.notify();
                        })),
                    )
                    .child(
                        filter_chip(
                            "bf-res",
                            "Resident",
                            self.inspector.backing_filter == Some("Resident"),
                            0x6ee7b7,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.backing_filter = Some("Resident");
                            cx.notify();
                        })),
                    )
                    .child(
                        filter_chip(
                            "bf-stream",
                            "Stream",
                            self.inspector.backing_filter == Some("Stream"),
                            0xfcd34d,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.backing_filter = Some("Stream");
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .id("sort-resources")
                    .cursor_pointer()
                    .px_2()
                    .py(px(2.))
                    .rounded_sm()
                    .bg(rgb(0x162233))
                    .text_xs()
                    .text_color(rgb(0x9fc2e0))
                    .child(if self.inspector.resource_sort_by_bytes {
                        "Sort: Size ↓"
                    } else {
                        "Sort: Lifetime"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.inspector.resource_sort_by_bytes =
                            !this.inspector.resource_sort_by_bytes;
                        cx.notify();
                    })),
            );

        let mut list: Vec<&ResourceReport> = self
            .resources
            .iter()
            .filter(|r| self.inspector.backing_filter.is_none_or(|b| r.backing == b))
            .collect();
        if self.inspector.resource_sort_by_bytes {
            list.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.id.cmp(&b.id)));
        } else {
            list.sort_by_key(|r| (r.first_pass, r.last_pass, r.id));
        }

        let mut panel = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .gap_2()
            .child(summary)
            .child(filters);

        if let Some(fid) = self.inspector.focused_resource
            && let Some(res) = self.resources.iter().find(|r| r.id == fid)
        {
            let mut writers = div().flex().flex_wrap().gap_1();
            for &w in &res.writers {
                let pname = self
                    .passes
                    .get(w)
                    .map_or("pass", |p| p.name.as_str())
                    .to_owned();
                writers = writers.child(
                    div()
                        .id(("res-writer", w))
                        .cursor_pointer()
                        .px(px(5.))
                        .py(px(1.))
                        .rounded_sm()
                        .bg(rgb(0x143529))
                        .hover(|s| s.bg(rgb(0x1c4a39)))
                        .text_xs()
                        .text_color(rgb(0x6ee7b7))
                        .child(format!("W #{w} {pname}"))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = w;
                            this.inspector.tab = InspectorTab::Passes;
                            cx.notify();
                        })),
                );
            }
            let mut readers = div().flex().flex_wrap().gap_1();
            for &r in &res.readers {
                let pname = self
                    .passes
                    .get(r)
                    .map_or("pass", |p| p.name.as_str())
                    .to_owned();
                readers = readers.child(
                    div()
                        .id(("res-reader", r))
                        .cursor_pointer()
                        .px(px(5.))
                        .py(px(1.))
                        .rounded_sm()
                        .bg(rgb(0x16324a))
                        .hover(|s| s.bg(rgb(0x1f4564)))
                        .text_xs()
                        .text_color(rgb(0x7dd3fc))
                        .child(format!("R #{r} {pname}"))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = r;
                            this.inspector.tab = InspectorTab::Passes;
                            cx.notify();
                        })),
                );
            }
            let (k_bg, k_fg) = kind_colors(res.kind);
            let (b_bg, b_fg) = backing_colors(res.backing);
            panel = panel.child(
                div()
                    .rounded_md()
                    .bg(rgb(0x162131))
                    .border_1()
                    .border_color(rgb(0x2d4560))
                    .p_2()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .min_w_0()
                                    .child(pill(res.kind, k_bg, k_fg))
                                    .child(pill(res.backing, b_bg, b_fg))
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .truncate()
                                            .child(res.name.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x9fc2e0))
                                    .child(res.detail.clone()),
                            ),
                    )
                    .child(div().text_xs().text_color(rgb(0x889eb5)).child(format!(
                        "Lifetime: Pass #{} → #{} · {} writers · {} readers (click pass to jump)",
                        res.first_pass,
                        res.last_pass,
                        res.writers.len(),
                        res.readers.len()
                    )))
                    .when(!res.writers.is_empty(), |d| d.child(writers))
                    .when(!res.readers.is_empty(), |d| d.child(readers)),
            );
        }

        let pass_count = self.passes.len().max(1) as f32;
        let mut rows = div()
            .id("resources-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(4.));

        for (i, r) in list.into_iter().enumerate() {
            let (k_bg, k_fg) = kind_colors(r.kind);
            let (b_bg, b_fg) = backing_colors(r.backing);
            let res_id = r.id;
            let focused = self.inspector.focused_resource == Some(res_id);
            let first = r.first_pass as f32;
            let last = r.last_pass as f32;
            let writers = r.writers.clone();
            let readers = r.readers.clone();
            let lifetime_bar = canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let w = f32::from(bounds.size.width);
                    let h = f32::from(bounds.size.height);
                    if w <= 2. {
                        return;
                    }
                    let x0 = (first / pass_count) * w;
                    let x1 = ((last + 1.) / pass_count) * w;
                    window.paint_quad(fill(
                        Bounds::new(
                            bounds.origin + point(px(x0), px(2.)),
                            size(px((x1 - x0).max(3.)), px(h - 4.)),
                        ),
                        rgba(0x475569aa),
                    ));
                    for &rp in &readers {
                        let rx = (rp as f32 / pass_count) * w;
                        window.paint_quad(fill(
                            Bounds::new(
                                bounds.origin + point(px(rx), px(1.)),
                                size(px(3.), px(h - 2.)),
                            ),
                            rgb(0x38bdf8),
                        ));
                    }
                    for &wp in &writers {
                        let wx = (wp as f32 / pass_count) * w;
                        window.paint_quad(fill(
                            Bounds::new(bounds.origin + point(px(wx), px(0.)), size(px(3.), px(h))),
                            rgb(0x34d399),
                        ));
                    }
                },
            )
            .w_full()
            .h(px(8.))
            .rounded_sm()
            .bg(rgb(0x0b121c));

            rows = rows.child(
                div()
                    .id(("res-row", i))
                    .cursor_pointer()
                    .rounded_md()
                    .px_2()
                    .py(px(5.))
                    .bg(rgb(if focused { 0x1e334a } else { 0x141d2b }))
                    .border_1()
                    .border_color(rgb(if focused { 0x38bdf8 } else { 0x1c2839 }))
                    .hover(|s| s.bg(rgb(0x1b2a3e)))
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.inspector.focused_resource = Some(res_id);
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .min_w_0()
                                    .flex_1()
                                    .child(pill(r.kind, k_bg, k_fg))
                                    .child(pill(r.backing, b_bg, b_fg))
                                    .child(
                                        div()
                                            .text_xs()
                                            .truncate()
                                            .text_color(rgb(0xe5eff9))
                                            .child(r.name.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x9ab3cc))
                                    .child(r.detail.clone()),
                            ),
                    )
                    .child(lifetime_bar)
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(0x768ca3))
                            .child(format!("Passes #{}..#{}", r.first_pass, r.last_pass))
                            .child(format!("W{} · R{}", r.writers.len(), r.readers.len())),
                    ),
            );
        }

        panel.child(rows)
    }
}

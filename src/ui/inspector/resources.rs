use super::*;
use render_lab::rhi::ResourceReport;

const DEFAULT_VISIBLE_RESOURCES: usize = 80;

impl Studio {
    pub(super) fn resources_tab(&self, cx: &mut Context<Self>) -> Div {
        let d = &self.telemetry.display;
        let total_logical: u64 = d.resources.iter().map(|r| r.bytes).sum();
        let transient_count = d
            .resources
            .iter()
            .filter(|r| r.backing == "Transient")
            .count();

        let summary = theme::section_card()
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(0xdbeafe))
                    .child(format!(
                        "{} resources ({transient_count} transient)",
                        theme::format_count(d.resources.len() as u64),
                    ))
                    .child(
                        div()
                            .font_family(theme::MONO_FONT)
                            .child(format!("Logical {}", theme::format_bytes(total_logical))),
                    ),
            )
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(theme::TEXT_SECONDARY))
                    .child(div().font_family(theme::MONO_FONT).child(format!(
                        "Device {} · Host {}",
                        theme::format_bytes(d.memory.device_local_bytes),
                        theme::format_bytes(d.memory.nonlocal_bytes)
                    )))
                    .child(div().font_family(theme::MONO_FONT).child(format!(
                        "Alias {}",
                        theme::format_bytes(d.profile.transient_reuse_bytes)
                    ))),
            );

        let filters = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(5.))
                    .child(
                        theme::filter_chip(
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
                        theme::filter_chip(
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
                        theme::filter_chip(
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
                        theme::filter_chip(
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
                        theme::filter_chip(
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
                    .px(px(8.))
                    .py(px(3.))
                    .rounded_sm()
                    .border_1()
                    .border_color(rgb(theme::BORDER_CARD))
                    .bg(rgb(theme::BG_CARD))
                    .hover(|s| s.bg(rgb(theme::BG_CARD_HOVER)))
                    .text_xs()
                    .text_color(rgb(0x9fc2e0))
                    .child(if self.inspector.resource_sort_by_bytes {
                        "Size ↓"
                    } else {
                        "Lifetime"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.inspector.resource_sort_by_bytes =
                            !this.inspector.resource_sort_by_bytes;
                        cx.notify();
                    })),
            );

        let mut list: Vec<&ResourceReport> = d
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
            .gap(px(10.))
            .child(summary)
            .child(filters);

        if let Some(fid) = self.inspector.focused_resource
            && let Some(res) = d.resources.iter().find(|r| r.id == fid)
        {
            let mut writers = div().flex().flex_wrap().gap(px(5.));
            for &w in &res.writers {
                let pname = d
                    .passes
                    .get(w)
                    .map_or("pass", |p| p.name.as_str())
                    .to_owned();
                writers = writers.child(
                    div()
                        .id(("res-writer", w))
                        .cursor_pointer()
                        .px(px(6.))
                        .py(px(2.))
                        .rounded_sm()
                        .bg(rgb(0x143529))
                        .hover(|s| s.bg(rgb(0x1c4a39)))
                        .text_xs()
                        .text_color(rgb(0x6ee7b7))
                        .child(format!("W #{w} {pname}"))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = Some(w);
                            this.inspector.tab = InspectorTab::Passes;
                            cx.notify();
                        })),
                );
            }
            let mut readers = div().flex().flex_wrap().gap(px(5.));
            for &r in &res.readers {
                let pname = d
                    .passes
                    .get(r)
                    .map_or("pass", |p| p.name.as_str())
                    .to_owned();
                readers = readers.child(
                    div()
                        .id(("res-reader", r))
                        .cursor_pointer()
                        .px(px(6.))
                        .py(px(2.))
                        .rounded_sm()
                        .bg(rgb(0x16324a))
                        .hover(|s| s.bg(rgb(0x1f4564)))
                        .text_xs()
                        .text_color(rgb(0x7dd3fc))
                        .child(format!("R #{r} {pname}"))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = Some(r);
                            this.inspector.tab = InspectorTab::Passes;
                            cx.notify();
                        })),
                );
            }
            let (k_bg, k_fg) = theme::kind_colors(res.kind);
            let (b_bg, b_fg) = theme::backing_colors(res.backing);
            panel = panel.child(
                div()
                    .rounded_md()
                    .bg(rgb(theme::BG_CARD_ELEVATED))
                    .border_1()
                    .border_color(rgb(0x2d4560))
                    .p_3()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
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
                                    .gap(px(5.))
                                    .min_w_0()
                                    .child(theme::pill(res.kind, k_bg, k_fg))
                                    .child(theme::pill(res.backing, b_bg, b_fg))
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
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .font_family(theme::MONO_FONT)
                                            .text_xs()
                                            .text_color(rgb(0x9fc2e0))
                                            .child(res.detail.clone()),
                                    )
                                    .child(
                                        div()
                                            .id("close-res-detail")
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
                                                this.inspector.focused_resource = None;
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_MUTED))
                            .child(format!(
                                "Pass #{} → #{} · {} writers · {} readers",
                                res.first_pass,
                                res.last_pass,
                                res.writers.len(),
                                res.readers.len()
                            )),
                    )
                    .when(!res.writers.is_empty(), |d| d.child(writers))
                    .when(!res.readers.is_empty(), |d| d.child(readers)),
            );
        }

        let total_matching = list.len();
        let visible_limit = if self.inspector.show_all_resources {
            total_matching
        } else {
            total_matching.min(DEFAULT_VISIBLE_RESOURCES)
        };
        let pass_count = d.passes.len().max(1) as f32;
        let mut rows = div()
            .id("resources-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(6.));

        for (i, r) in list.into_iter().take(visible_limit).enumerate() {
            let (k_bg, k_fg) = theme::kind_colors(r.kind);
            let (b_bg, b_fg) = theme::backing_colors(r.backing);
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
                            rgb(theme::ACCENT_CYAN),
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
            .bg(rgb(theme::BG_WELL));

            rows = rows.child(
                div()
                    .id(("res-row", i))
                    .cursor_pointer()
                    .rounded_md()
                    .px(px(10.))
                    .py(px(7.))
                    .bg(rgb(if focused {
                        theme::BG_CARD_ACTIVE
                    } else {
                        theme::BG_CARD
                    }))
                    .border_1()
                    .border_color(rgb(if focused {
                        theme::BORDER_ACCENT
                    } else {
                        theme::BORDER_SUBTLE
                    }))
                    .hover(|s| s.bg(rgb(theme::BG_CARD_HOVER)))
                    .flex()
                    .flex_col()
                    .gap(px(5.))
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
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .min_w_0()
                                    .flex_1()
                                    .child(theme::pill(r.kind, k_bg, k_fg))
                                    .child(theme::pill(r.backing, b_bg, b_fg))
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
                                    .font_family(theme::MONO_FONT)
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT_SECONDARY))
                                    .child(r.detail.clone()),
                            ),
                    )
                    .child(lifetime_bar)
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_MUTED))
                            .child(
                                div()
                                    .font_family(theme::MONO_FONT)
                                    .child(format!("Passes #{}..#{}", r.first_pass, r.last_pass)),
                            )
                            .child(div().font_family(theme::MONO_FONT).child(format!(
                                "W{} · R{}",
                                r.writers.len(),
                                r.readers.len()
                            ))),
                    ),
            );
        }

        if total_matching > DEFAULT_VISIBLE_RESOURCES {
            rows = rows.child(
                div()
                    .id("toggle-all-resources")
                    .cursor_pointer()
                    .rounded_md()
                    .py(px(6.))
                    .flex()
                    .justify_center()
                    .bg(rgb(theme::BG_CARD))
                    .border_1()
                    .border_color(rgb(theme::BORDER_CARD))
                    .hover(|s| s.bg(rgb(theme::BG_CARD_HOVER)))
                    .text_xs()
                    .text_color(rgb(0x7dd3fc))
                    .child(if self.inspector.show_all_resources {
                        format!("Show top {DEFAULT_VISIBLE_RESOURCES} only")
                    } else {
                        format!("Showing {visible_limit} of {total_matching} · Show all")
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.inspector.show_all_resources = !this.inspector.show_all_resources;
                        cx.notify();
                    })),
            );
        }

        panel.child(rows)
    }
}

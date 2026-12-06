use super::*;
use render_lab::rhi::{FrameMemory, ResourceReport};

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum InspectorTab {
    #[default]
    Passes,
    Resources,
    Telemetry,
}

#[derive(Default)]
pub(super) struct InspectorState {
    pub tab: InspectorTab,
    pub wide: bool,
    pub queue_filter: Option<Queue>,
    pub sort_by_gpu: bool,
    pub selected_pass: usize,
    pub focused_resource: Option<usize>,
    pub resource_sort_by_bytes: bool,
    pub backing_filter: Option<&'static str>,
}

impl InspectorState {
    pub fn reset_for_world(&mut self) {
        self.selected_pass = 0;
        self.focused_resource = None;
    }
}

pub(super) fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / (1024. * 1024. * 1024.))
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024. * 1024.))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.)
    } else {
        format!("{bytes} B")
    }
}

fn kind_colors(kind: &str) -> (u32, u32) {
    match kind {
        "Img" => (0x16324a, 0x7dd3fc),
        "Vis" => (0x2a1f47, 0xc4b5fd),
        "Depth" => (0x1a363c, 0x5eead4),
        "Buf" => (0x1f2b3a, 0xb8cde0),
        "BLAS" | "TLAS" | "CLAS" | "CBLAS" => (0x3c2718, 0xfdba74),
        _ => (0x243040, 0xcbd5e1),
    }
}

fn backing_colors(backing: &str) -> (u32, u32) {
    match backing {
        "Transient" => (0x2d2049, 0xd8b4fe),
        "Stream" => (0x3c2a14, 0xfcd34d),
        "Resident" | "Root" => (0x143529, 0x6ee7b7),
        "Image" => (0x16324a, 0x7dd3fc),
        "Accel" => (0x3d2224, 0xfca5a5),
        _ => (0x1f2b3a, 0x9cb3c9),
    }
}

fn pill(text: impl Into<SharedString>, bg_hex: u32, fg_hex: u32) -> Div {
    div()
        .px(px(5.))
        .py(px(1.))
        .rounded_sm()
        .bg(rgb(bg_hex))
        .text_color(rgb(fg_hex))
        .text_xs()
        .child(text.into())
}

fn tab_button(
    id: &'static str,
    label: &'static str,
    active: bool,
    tab: InspectorTab,
    cx: &mut Context<Studio>,
) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .flex_1()
        .flex()
        .justify_center()
        .py(px(5.))
        .rounded_md()
        .text_xs()
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .bg(rgb(if active { 0x223b52 } else { 0x131c28 }))
        .text_color(rgb(if active { 0xe6f3ff } else { 0x8ea4ba }))
        .hover(|s| s.bg(rgb(0x1d3043)))
        .child(label)
        .on_click(cx.listener(move |this, _, _, cx| {
            this.inspector.tab = tab;
            cx.notify();
        }))
}

fn filter_chip(id: &'static str, label: &'static str, active: bool, accent: u32) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .px_2()
        .py(px(2.))
        .rounded_sm()
        .text_xs()
        .border_1()
        .border_color(rgb(if active { accent } else { 0x243244 }))
        .bg(rgb(if active { 0x1d3247 } else { 0x131c28 }))
        .text_color(rgb(if active { 0xebf5ff } else { 0x8ea4ba }))
        .hover(|s| s.bg(rgb(0x1c2b3c)))
        .child(label)
}

impl Studio {
    pub(super) fn inspector_drawer(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let width = if self.inspector.wide { 660. } else { 440. };
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe6f2fc))
                            .child("RDG & Frame Inspector"),
                    )
                    .child(pill(
                        if self.profile.rdg_template_hit {
                            "CACHE HIT"
                        } else {
                            "RECOMPILED"
                        },
                        if self.profile.rdg_template_hit {
                            0x143529
                        } else {
                            0x3b2a14
                        },
                        if self.profile.rdg_template_hit {
                            0x6ee7b7
                        } else {
                            0xfcd34d
                        },
                    )),
            )
            .child(
                div()
                    .id("inspector-width")
                    .cursor_pointer()
                    .px_2()
                    .py(px(2.))
                    .rounded_sm()
                    .bg(rgb(0x1a2636))
                    .hover(|s| s.bg(rgb(0x25364c)))
                    .text_xs()
                    .text_color(rgb(0x9fc2e0))
                    .child(if self.inspector.wide {
                        "Compact"
                    } else {
                        "Wide ⟷"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.inspector.wide = !this.inspector.wide;
                        cx.notify();
                    })),
            );

        let tabs = div()
            .flex()
            .gap_1()
            .p(px(3.))
            .rounded_md()
            .bg(rgb(0x0d141e))
            .child(tab_button(
                "tab-passes",
                "RDG & Passes",
                self.inspector.tab == InspectorTab::Passes,
                InspectorTab::Passes,
                cx,
            ))
            .child(tab_button(
                "tab-resources",
                "Resources",
                self.inspector.tab == InspectorTab::Resources,
                InspectorTab::Resources,
                cx,
            ))
            .child(tab_button(
                "tab-telemetry",
                "Perf & Scene",
                self.inspector.tab == InspectorTab::Telemetry,
                InspectorTab::Telemetry,
                cx,
            ));

        let body = match self.inspector.tab {
            InspectorTab::Passes => self.passes_tab(cx),
            InspectorTab::Resources => self.resources_tab(cx),
            InspectorTab::Telemetry => self.telemetry_tab(),
        };

        div()
            .id("inspector-drawer")
            .w(px(width))
            .min_w(px(340.))
            .h_full()
            .border_l_1()
            .border_color(rgb(0x223145))
            .bg(rgb(0x101824))
            .p_2()
            .flex()
            .flex_col()
            .gap_2()
            .child(header)
            .child(tabs)
            .child(body)
    }

    fn passes_tab(&self, cx: &mut Context<Self>) -> Div {
        let mut gfx = (0usize, 0.0_f64);
        let mut comp = (0usize, 0.0_f64);
        let mut xfer = (0usize, 0.0_f64);
        for p in &self.passes {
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
        let total_gpu_ms = self
            .profile
            .gpu_span_ms
            .unwrap_or_else(|| (gfx.1 + comp.1 + xfer.1).max(0.001))
            .max(0.001);

        let queue_card = |label: &'static str, color: u32, (count, ms): (usize, f64)| {
            div()
                .flex_1()
                .rounded_md()
                .bg(rgb(0x152030))
                .border_l_2()
                .border_color(rgb(color))
                .px_2()
                .py_1()
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(0x8ea4ba))
                        .child(label)
                        .child(format!("{count}")),
                )
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(color))
                        .child(format!("{ms:.2} ms")),
                )
        };

        let summary_strip = div()
            .flex()
            .gap_1()
            .child(queue_card("Graphics", queue_color(Queue::Graphics), gfx))
            .child(queue_card("Compute", queue_color(Queue::Compute), comp))
            .child(queue_card("Transfer", queue_color(Queue::Transfer), xfer));

        let gantt = self.gpu_gantt_strip(total_gpu_ms);

        let filter_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_1()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        filter_chip(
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
                        filter_chip(
                            "qf-gfx",
                            "Gfx",
                            self.inspector.queue_filter == Some(Queue::Graphics),
                            queue_color(Queue::Graphics),
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.queue_filter = Some(Queue::Graphics);
                            cx.notify();
                        })),
                    )
                    .child(
                        filter_chip(
                            "qf-comp",
                            "Comp",
                            self.inspector.queue_filter == Some(Queue::Compute),
                            queue_color(Queue::Compute),
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.queue_filter = Some(Queue::Compute);
                            cx.notify();
                        })),
                    )
                    .child(
                        filter_chip(
                            "qf-xfer",
                            "Xfer",
                            self.inspector.queue_filter == Some(Queue::Transfer),
                            queue_color(Queue::Transfer),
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
                    .px_2()
                    .py(px(2.))
                    .rounded_sm()
                    .bg(rgb(if self.inspector.sort_by_gpu {
                        0x33274a
                    } else {
                        0x152030
                    }))
                    .text_xs()
                    .text_color(rgb(if self.inspector.sort_by_gpu {
                        0xd8b4fe
                    } else {
                        0x94a9be
                    }))
                    .child(if self.inspector.sort_by_gpu {
                        "Sort: Slowest ↓"
                    } else {
                        "Sort: DAG Order"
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
            .gap_2()
            .child(summary_strip)
            .child(gantt)
            .child(filter_bar);

        if let Some(res_id) = self.inspector.focused_resource {
            let res_name = self
                .resources
                .iter()
                .find(|r| r.id == res_id)
                .map_or_else(|| format!("Resource #{res_id}"), |r| r.name.clone());
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_2()
                    .py(px(3.))
                    .rounded_sm()
                    .bg(rgb(0x1f3045))
                    .border_1()
                    .border_color(rgb(0x38bdf8))
                    .text_xs()
                    .child(
                        div()
                            .truncate()
                            .text_color(rgb(0xbae6fd))
                            .child(format!("Highlight resource: {res_name}")),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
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
        let mut lanes = 1usize;
        let mut bars = Vec::new();
        for (idx, p) in self.passes.iter().enumerate() {
            if let Some([start, end]) = p.interval {
                lanes = lanes.max(p.batch.queue + 1);
                bars.push((
                    idx,
                    p.batch.queue,
                    start.max(0.) as f32,
                    end.max(start) as f32,
                    queue_color(p.queue),
                ));
            }
        }
        let span = bars
            .iter()
            .map(|b| b.3)
            .fold(total_gpu_ms as f32, f32::max)
            .max(0.01);
        let selected = self.inspector.selected_pass;
        let lane_h = 12.0_f32;
        let total_h = (lanes as f32 * lane_h + 6.).clamp(18., 46.);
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
                        rgba(0x0b121daa),
                    ));
                }
                for &(idx, lane, s, e, col) in &bars {
                    let x0 = (s / span).clamp(0., 1.) * w;
                    let bw = (((e - s) / span) * w).max(2.);
                    let y = lane as f32 * lane_h + 3.;
                    let is_sel = idx == selected;
                    let fill_col = if is_sel { 0xffffff } else { col };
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
            .bg(rgb(0x131d2b))
            .px_2()
            .py_1()
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(0x8ea4ba))
                    .child(format!(
                        "GPU Timeline ({} queue{} · {} barriers · {} waits)",
                        lanes,
                        if lanes == 1 { "" } else { "s" },
                        self.profile.resource_barriers,
                        self.profile.timeline_waits
                    ))
                    .child(format!("{span:.2} ms")),
            )
            .child(timeline)
    }

    fn selected_pass_detail(&self, total_gpu_ms: f64, cx: &mut Context<Self>) -> Option<Div> {
        let sel = self.inspector.selected_pass;
        let p = self.passes.get(sel)?;
        let pct = (p.ms / total_gpu_ms * 100.).clamp(0., 100.);
        let children: Vec<usize> = self
            .passes
            .iter()
            .enumerate()
            .filter_map(|(i, other)| other.parents.contains(&sel).then_some(i))
            .collect();

        let interval_str = p
            .interval
            .map_or_else(|| "—".into(), |[a, b]| format!("{a:.2}–{b:.2} ms"));

        let mut dep_row = div().flex().flex_wrap().gap_1();
        for &parent in &p.parents {
            if let Some(pp) = self.passes.get(parent) {
                dep_row = dep_row.child(
                    div()
                        .id(("jump-parent", parent))
                        .cursor_pointer()
                        .px(px(5.))
                        .py(px(1.))
                        .rounded_sm()
                        .bg(rgb(0x16324a))
                        .hover(|s| s.bg(rgb(0x1f4564)))
                        .text_xs()
                        .text_color(rgb(0x7dd3fc))
                        .child(format!("↑ #{parent} {}", pp.name))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = parent;
                            cx.notify();
                        })),
                );
            }
        }
        for &child in &children {
            if let Some(cp) = self.passes.get(child) {
                dep_row = dep_row.child(
                    div()
                        .id(("jump-child", child))
                        .cursor_pointer()
                        .px(px(5.))
                        .py(px(1.))
                        .rounded_sm()
                        .bg(rgb(0x3a2a16))
                        .hover(|s| s.bg(rgb(0x4d381e)))
                        .text_xs()
                        .text_color(rgb(0xfcd34d))
                        .child(format!("↓ #{child} {}", cp.name))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.inspector.selected_pass = child;
                            cx.notify();
                        })),
                );
            }
        }

        let mut res_list = div()
            .id("pass-resources-list")
            .max_h(px(136.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(3.));

        for (i, r) in p.resources.iter().enumerate() {
            let (dir_lbl, dir_bg, dir_fg) = match (r.reads, r.writes) {
                (true, true) => ("RW", 0x3b2c15, 0xfbbf24),
                (false, true) => ("W", 0x133829, 0x34d399),
                _ => ("R", 0x152f46, 0x38bdf8),
            };
            let (k_bg, k_fg) = kind_colors(r.kind);
            let res_id = r.id;
            let focused = self.inspector.focused_resource == Some(res_id);
            res_list = res_list.child(
                div()
                    .id(("pass-res", i))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_1()
                    .px(px(6.))
                    .py(px(3.))
                    .rounded_sm()
                    .bg(rgb(if focused { 0x1e354d } else { 0x121b27 }))
                    .hover(|s| s.bg(rgb(0x1b2a3c)))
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
                            .gap_1()
                            .min_w_0()
                            .flex_1()
                            .child(pill(dir_lbl, dir_bg, dir_fg))
                            .child(pill(r.kind, k_bg, k_fg))
                            .child(
                                div()
                                    .text_xs()
                                    .truncate()
                                    .text_color(rgb(0xdfe9f3))
                                    .child(r.name.clone()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .text_xs()
                            .text_color(rgb(0x8ca4bc))
                            .child(r.detail.clone())
                            .child(pill(r.access.clone(), 0x1a2636, 0x9cb3c9)),
                    ),
            );
        }

        let mut card = div()
            .rounded_md()
            .bg(rgb(0x162131))
            .border_1()
            .border_color(rgb(0x273a52))
            .p_2()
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
                            .gap_1()
                            .min_w_0()
                            .child(pill(format!("#{sel}"), 0x223347, 0xb8d0e6))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .truncate()
                                    .text_color(rgb(0xf0f6fc))
                                    .child(p.name.clone()),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(queue_color(p.queue)))
                            .child(format!("{:.3} ms ({:.1}%)", p.ms, pct)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap_1()
                    .child(pill(
                        format!("{:?}", p.queue),
                        0x1e2d40,
                        queue_color(p.queue),
                    ))
                    .child(pill(p.op, 0x232f42, 0xcbd5e1))
                    .child(pill(p.phase.key(), 0x1d293a, 0x9cb3c9))
                    .child(pill(
                        format!("Q{} #{} · {interval_str}", p.batch.queue, p.batch.signal),
                        0x182332,
                        0x8ea4ba,
                    )),
            );

        if !p.parents.is_empty() || !children.is_empty() {
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .child(div().text_xs().text_color(rgb(0x889eb5)).child(format!(
                        "Dependencies (↑{} parents · ↓{} children)",
                        p.parents.len(),
                        children.len()
                    )))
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
                    .gap(px(3.))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(0x889eb5))
                            .child(format!("Resources ({reads} read · {writes} write)"))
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
                    .gap(px(2.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x889eb5))
                            .child(format!("Barriers ({})", p.barriers.len())),
                    )
                    .child(barriers),
            );
        }

        Some(card)
    }

    fn pass_dag_list(&self, total_gpu_ms: f64, cx: &mut Context<Self>) -> Stateful<Div> {
        const ROW: f32 = 46.;
        let mut order: Vec<usize> = self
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
            order.sort_by(|&a, &b| self.passes[b].ms.total_cmp(&self.passes[a].ms));
        }

        let show_edges = !self.inspector.sort_by_gpu && self.inspector.queue_filter.is_none();
        let height = px(order.len() as f32 * ROW);
        let selected = self.inspector.selected_pass;
        let max_pass_ms = self.passes.iter().map(|p| p.ms).fold(0.001_f64, f64::max);

        let lines = if show_edges {
            let edges = self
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
                                let kind = if to == selected {
                                    1 // upstream parent -> selected (cyan)
                                } else if from == selected {
                                    2 // selected -> downstream child (amber)
                                } else {
                                    0 // background edge
                                };
                                if kind != layer {
                                    continue;
                                }
                                let color = match kind {
                                    1 => rgb(0x38bdf8),
                                    2 => rgb(0xf59e0b),
                                    _ => rgba(0x30425899),
                                };
                                let thickness = if kind == 0 { 1. } else { 1.5 };
                                let x = 4. + (from % 6) as f32 * 4.;
                                let top = from as f32 * ROW + 26.;
                                let bottom = to as f32 * ROW + 18.;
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
            let pass = &self.passes[row];
            let qcol = queue_color(pass.queue);
            let is_sel = selected == row;
            let is_parent = self
                .passes
                .get(selected)
                .is_some_and(|s| s.parents.contains(&row));
            let is_child = pass.parents.contains(&selected);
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
                0x23384f
            } else if res_touch.is_some() {
                0x1b2e42
            } else if is_parent || is_child {
                0x192536
            } else {
                0x141d2b
            };

            let heat_bar = canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let w = f32::from(bounds.size.width) * heat_frac;
                    if w > 0.5 {
                        window.paint_quad(fill(
                            Bounds::new(bounds.origin, size(px(w), bounds.size.height)),
                            rgba((qcol << 8) | 0x22),
                        ));
                    }
                },
            )
            .w_full()
            .h(px(3.));

            let mut top_line = div().flex().items_center().justify_between().gap_1().child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x6f859c))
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
                            .text_color(rgb(0xe8f1fa))
                            .child(pass.name.clone()),
                    ),
            );

            if let Some((r, w)) = res_touch {
                let (lbl, bg, fg) = match (r, w) {
                    (true, true) => ("RW", 0x3b2c15, 0xfbbf24),
                    (false, true) => ("W", 0x133829, 0x34d399),
                    _ => ("R", 0x152f46, 0x38bdf8),
                };
                top_line = top_line.child(pill(lbl, bg, fg));
            }
            top_line = top_line.child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(if pass.ms >= 1.0 { 0xfcd34d } else { qcol }))
                    .child(format!("{:.3} ms", pass.ms)),
            );

            let bottom_line = div()
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .text_color(rgb(0x7e94ab))
                .child(format!("{} · {}", pass.op, pass.phase.key()))
                .child(format!("R{reads} W{writes} · {pct:.1}%"));

            let node = div()
                .id(("pass-row", list_idx))
                .cursor_pointer()
                .h(px(41.))
                .px_2()
                .py(px(2.))
                .flex()
                .flex_col()
                .justify_between()
                .rounded_md()
                .border_l_2()
                .border_color(rgb(if is_sel { 0xf8fafc } else { qcol }))
                .bg(rgb(bg_col))
                .hover(|s| s.bg(rgb(0x213247)))
                .child(top_line)
                .child(bottom_line)
                .child(heat_bar)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.inspector.selected_pass = row;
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

    fn resources_tab(&self, cx: &mut Context<Self>) -> Div {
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

    fn telemetry_tab(&self) -> Div {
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

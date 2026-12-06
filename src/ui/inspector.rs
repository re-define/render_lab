mod passes;
mod resources;
mod telemetry;

use super::*;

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
}

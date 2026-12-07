mod passes;
mod resources;
mod telemetry;

use super::{Studio, state, theme};
use gpui::{prelude::*, *};
use render_lab::rdg::Queue;
use std::time::Instant;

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
    pub selected_pass: Option<usize>,
    pub focused_resource: Option<usize>,
    pub resource_sort_by_bytes: bool,
    pub backing_filter: Option<&'static str>,
    pub show_all_resources: bool,
}

impl InspectorState {
    pub fn reset_for_world(&mut self) {
        self.selected_pass = None;
        self.focused_resource = None;
        self.show_all_resources = false;
    }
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
        .py(px(6.))
        .rounded_md()
        .text_xs()
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .bg(rgb(if active { 0x203950 } else { 0x111a26 }))
        .text_color(rgb(if active {
            0xe6f3ff
        } else {
            theme::TEXT_SECONDARY
        }))
        .hover(|s| s.bg(rgb(0x1b2e41)))
        .child(label)
        .on_click(cx.listener(move |this, _, _, cx| {
            this.inspector.tab = tab;
            cx.notify();
        }))
}

impl Studio {
    pub(super) fn inspector_drawer(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let width = if self.inspector.wide { 680. } else { 480. };
        let d = &self.telemetry.display;
        let frozen = self.telemetry.frozen;
        let hit_pct = d.rdg_hit_pct;
        let (cache_bg, cache_fg) = if hit_pct >= 60. {
            (0x143529, 0x6ee7b7)
        } else {
            (0x263244, 0xb8cde0)
        };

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
                            .text_color(rgb(theme::TEXT_PRIMARY))
                            .child("Inspector"),
                    )
                    .child(theme::pill(
                        format!("Cache {hit_pct:.0}%"),
                        cache_bg,
                        cache_fg,
                    ))
                    .when(frozen, |row| {
                        row.child(theme::pill("FROZEN", 0x3b2a14, 0xfcd34d))
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .id("inspector-freeze")
                            .cursor_pointer()
                            .px(px(8.))
                            .py(px(3.))
                            .rounded_sm()
                            .border_1()
                            .border_color(rgb(if frozen {
                                theme::ACCENT_WARN
                            } else {
                                theme::BORDER_CARD
                            }))
                            .bg(rgb(if frozen { 0x3b2a14 } else { 0x162232 }))
                            .hover(|s| s.bg(rgb(if frozen { 0x4b361a } else { 0x203147 })))
                            .text_xs()
                            .text_color(rgb(if frozen { 0xfcd34d } else { 0x9fc2e0 }))
                            .child(if frozen { "▶ Live" } else { "❚❚ Freeze" })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.telemetry.frozen = !this.telemetry.frozen;
                                if !this.telemetry.frozen {
                                    let details = this.query_scene_details();
                                    this.telemetry
                                        .capture_inspector_snapshot(Instant::now(), details);
                                }
                                cx.notify();
                            })),
                    )
                    .when(frozen, |row| {
                        row.child(
                            div()
                                .id("inspector-capture")
                                .cursor_pointer()
                                .px(px(7.))
                                .py(px(3.))
                                .rounded_sm()
                                .border_1()
                                .border_color(rgb(theme::BORDER_CARD))
                                .bg(rgb(0x162232))
                                .hover(|s| s.bg(rgb(0x203147)))
                                .text_xs()
                                .text_color(rgb(0x7dd3fc))
                                .child("↻")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let details = this.query_scene_details();
                                    this.telemetry
                                        .capture_inspector_snapshot(Instant::now(), details);
                                    cx.notify();
                                })),
                        )
                    })
                    .child(
                        div()
                            .id("inspector-width")
                            .cursor_pointer()
                            .px(px(8.))
                            .py(px(3.))
                            .rounded_sm()
                            .border_1()
                            .border_color(rgb(theme::BORDER_CARD))
                            .bg(rgb(0x162232))
                            .hover(|s| s.bg(rgb(0x203147)))
                            .text_xs()
                            .text_color(rgb(0x9fc2e0))
                            .child(if self.inspector.wide {
                                "Compact"
                            } else {
                                "Wide"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.inspector.wide = !this.inspector.wide;
                                cx.notify();
                            })),
                    ),
            );

        let tabs = div()
            .flex()
            .gap(px(4.))
            .p(px(4.))
            .rounded_md()
            .bg(rgb(theme::BG_WELL))
            .border_1()
            .border_color(rgb(theme::BORDER_SUBTLE))
            .child(tab_button(
                "tab-passes",
                "Passes",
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
                "Telemetry",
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
            .min_w(px(360.))
            .h_full()
            .border_l_1()
            .border_color(rgb(theme::BORDER_SUBTLE))
            .bg(rgb(theme::BG_DRAWER))
            .p_3()
            .flex()
            .flex_col()
            .gap_3()
            .child(header)
            .child(tabs)
            .child(body)
    }
}

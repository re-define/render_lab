//! Shared palette, typography, formatting, and compact UI primitives for Studio, HUD, and Inspector.
use gpui::{prelude::*, *};
use render_lab::rdg::Queue;

#[cfg(target_os = "windows")]
pub(super) const UI_FONT: &str = "Segoe UI";
#[cfg(not(target_os = "windows"))]
pub(super) const UI_FONT: &str = "sans-serif";

#[cfg(target_os = "windows")]
pub(super) const MONO_FONT: &str = "Consolas";
#[cfg(not(target_os = "windows"))]
pub(super) const MONO_FONT: &str = "monospace";

pub(super) const BG_ROOT: u32 = 0x0c121b;
pub(super) const BG_HEADER: u32 = 0x101824;
pub(super) const BG_SUBBAR: u32 = 0x121c2a;
pub(super) const BG_DRAWER: u32 = 0x0f1722;
pub(super) const BG_CARD: u32 = 0x141f2e;
pub(super) const BG_CARD_ELEVATED: u32 = 0x182536;
pub(super) const BG_CARD_ACTIVE: u32 = 0x1f344b;
pub(super) const BG_CARD_HOVER: u32 = 0x1c2c40;
pub(super) const BG_WELL: u32 = 0x0a1019;
pub(super) const BG_CONSOLE: u32 = 0x090e16;

pub(super) const BORDER_SUBTLE: u32 = 0x1c293a;
pub(super) const BORDER_CARD: u32 = 0x24354a;
pub(super) const BORDER_ACCENT: u32 = 0x38bdf8;

pub(super) const TEXT_PRIMARY: u32 = 0xe8f0f8;
pub(super) const TEXT_SECONDARY: u32 = 0x9ab0c6;
pub(super) const TEXT_MUTED: u32 = 0x6f869e;

pub(super) const ACCENT_CYAN: u32 = 0x38bdf8;
pub(super) const ACCENT_BLUE: u32 = 0x58c4f6;
pub(super) const ACCENT_PURPLE: u32 = 0xb28dff;
pub(super) const ACCENT_AMBER: u32 = 0xf5b963;
pub(super) const ACCENT_GREEN: u32 = 0x4ade80;
pub(super) const ACCENT_WARN: u32 = 0xfbbf24;
pub(super) const ACCENT_DANGER: u32 = 0xf87171;

pub(super) fn queue_color(queue: Queue) -> u32 {
    match queue {
        Queue::Graphics => ACCENT_BLUE,
        Queue::Compute => ACCENT_PURPLE,
        Queue::Transfer => ACCENT_AMBER,
    }
}

pub(super) fn fps_color(fps: f64) -> u32 {
    if fps >= 58. {
        ACCENT_GREEN
    } else if fps >= 30. {
        ACCENT_WARN
    } else {
        ACCENT_DANGER
    }
}

pub(super) fn kind_colors(kind: &str) -> (u32, u32) {
    match kind {
        "Img" => (0x16324a, 0x7dd3fc),
        "Vis" => (0x2a1f47, 0xc4b5fd),
        "Depth" => (0x1a363c, 0x5eead4),
        "Buf" => (0x1f2b3a, 0xb8cde0),
        "BLAS" | "TLAS" | "CLAS" | "CBLAS" | "PTLAS" => (0x3c2718, 0xfdba74),
        _ => (0x243040, 0xcbd5e1),
    }
}

pub(super) fn backing_colors(backing: &str) -> (u32, u32) {
    match backing {
        "Transient" => (0x2d2049, 0xd8b4fe),
        "Stream" => (0x3c2a14, 0xfcd34d),
        "Resident" | "Root" => (0x143529, 0x6ee7b7),
        "Image" => (0x16324a, 0x7dd3fc),
        "Accel" => (0x3d2224, 0xfca5a5),
        _ => (0x1f2b3a, 0x9cb3c9),
    }
}

pub(super) fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / (1024. * 1024. * 1024.))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024. * 1024.))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.)
    } else {
        format!("{bytes} B")
    }
}

pub(super) fn format_count(n: u64) -> String {
    let raw = n.to_string();
    let len = raw.len();
    if len <= 3 {
        return raw;
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, ch) in raw.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(super) fn pill(text: impl Into<SharedString>, bg_hex: u32, fg_hex: u32) -> Div {
    div()
        .px(px(6.))
        .py(px(1.))
        .rounded_sm()
        .bg(rgb(bg_hex))
        .text_color(rgb(fg_hex))
        .text_xs()
        .child(text.into())
}

pub(super) fn toolbar_button(id: &'static str, label: &'static str, active: bool) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .rounded_md()
        .border_1()
        .border_color(rgb(if active { BORDER_ACCENT } else { BORDER_CARD }))
        .px_3()
        .py(px(5.))
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .bg(rgb(if active { 0x1b3b52 } else { 0x162130 }))
        .text_color(rgb(if active { 0xe6f4ff } else { 0xb5c8db }))
        .hover(|style| style.bg(rgb(0x23384f)))
        .child(label)
}

pub(super) fn header_metric(label: &'static str, value: String, accent: u32) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(6.))
        .px(px(9.))
        .py(px(4.))
        .rounded_md()
        .bg(rgb(0x131d2b))
        .border_1()
        .border_color(rgb(BORDER_SUBTLE))
        .text_xs()
        .child(div().text_color(rgb(TEXT_MUTED)).child(label))
        .child(
            div()
                .font_family(MONO_FONT)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(accent))
                .child(value),
        )
}

pub(super) fn filter_chip(
    id: &'static str,
    label: &'static str,
    active: bool,
    accent: u32,
) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .px(px(8.))
        .py(px(3.))
        .rounded_sm()
        .text_xs()
        .border_1()
        .border_color(rgb(if active { accent } else { BORDER_CARD }))
        .bg(rgb(if active { 0x1c3146 } else { 0x131c28 }))
        .text_color(rgb(if active { 0xebf5ff } else { TEXT_SECONDARY }))
        .hover(|s| s.bg(rgb(BG_CARD_HOVER)))
        .child(label)
}

pub(super) fn keycap(key: &'static str, desc: &'static str) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(5.))
        .child(
            div()
                .px(px(6.))
                .py(px(2.))
                .rounded_sm()
                .bg(rgb(0x1b2738))
                .border_1()
                .border_color(rgb(0x2e4159))
                .font_family(MONO_FONT)
                .text_color(rgb(0xd8e8f8))
                .child(key),
        )
        .child(div().text_color(rgb(TEXT_SECONDARY)).child(desc))
}

pub(super) fn section_card() -> Div {
    div()
        .rounded_md()
        .bg(rgb(BG_CARD))
        .border_1()
        .border_color(rgb(BORDER_SUBTLE))
        .p_3()
        .flex()
        .flex_col()
        .gap(px(6.))
}

#[cfg(test)]
mod tests {
    use super::{format_bytes, format_count};

    #[test]
    fn format_count_inserts_thousands_separators() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(42), "42");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1_000), "1,000");
        assert_eq!(format_count(79_511), "79,511");
        assert_eq!(format_count(1_234_567), "1,234,567");
    }

    #[test]
    fn format_bytes_scales_cleanly() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MiB");
    }
}

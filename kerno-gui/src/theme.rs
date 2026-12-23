//! Кольори, відступи й дрібні віджети, спільні для всього вікна.

use eframe::egui;
use egui::{Color32, CornerRadius, Stroke};

pub struct Palette {
    pub bg: Color32,
    pub side: Color32,
    pub card: Color32,
    pub hover: Color32,
    pub border: Color32,
    pub text: Color32,
    pub strong: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub user: Color32,
    pub code: Color32,
    /// Ключові слова в коді.
    pub keyword: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub err: Color32,
}

const fn rgb(v: u32) -> Color32 {
    Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

const DARK: Palette = Palette {
    bg: rgb(0x14171c),
    side: rgb(0x191d23),
    card: rgb(0x20252d),
    hover: rgb(0x2a313b),
    border: rgb(0x2c323c),
    text: rgb(0xd3d7de),
    strong: rgb(0xf4f6f9),
    muted: rgb(0x929aa7),
    accent: rgb(0x6c9cff),
    user: rgb(0x23314d),
    code: rgb(0x0f1216),
    keyword: rgb(0xc792ea),
    ok: rgb(0x55c283),
    warn: rgb(0xe0b04a),
    err: rgb(0xf0766c),
};

const LIGHT: Palette = Palette {
    bg: rgb(0xffffff),
    side: rgb(0xf5f6f8),
    card: rgb(0xf0f2f5),
    hover: rgb(0xe4e8ee),
    border: rgb(0xdde1e7),
    text: rgb(0x2a303b),
    strong: rgb(0x0f131a),
    muted: rgb(0x646c79),
    accent: rgb(0x2f6fde),
    user: rgb(0xe3ecff),
    code: rgb(0xf6f7f9),
    keyword: rgb(0x8534c7),
    ok: rgb(0x1f8a4c),
    warn: rgb(0x9a6a00),
    err: rgb(0xc93a30),
};

pub fn palette(ui: &egui::Ui) -> &'static Palette {
    if ui.visuals().dark_mode { &DARK } else { &LIGHT }
}

/// Розміри, спільні для обох тем. Викликається один раз на старті.
pub fn setup(ctx: &egui::Context) {
    ctx.all_styles_mut(|s| {
        s.text_styles.iter_mut().for_each(|(_, f)| f.size *= 1.1);
        // Стандартний дрібний текст (9 пт) важко читати.
        s.text_styles.insert(egui::TextStyle::Small, egui::FontId::proportional(11.5));
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.spacing.button_padding = egui::vec2(8.0, 4.0);
        s.spacing.menu_margin = egui::Margin::same(6);
        s.spacing.interact_size.y = 24.0;
        // Кожен кадр анімації — робота процесора, який потрібен моделі.
        s.animation_time = 0.0;
    });
}

pub fn apply(ctx: &egui::Context, dark: bool) {
    let p = if dark { &DARK } else { &LIGHT };
    let mut v = if dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.panel_fill = p.bg;
    v.window_fill = p.side;
    v.window_stroke = Stroke::new(1.0, p.border);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = p.code;
    v.faint_bg_color = p.card;
    v.weak_text_color = Some(p.muted);
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.err;
    v.hyperlink_color = p.accent;
    v.selection.bg_fill = if dark { rgb(0x2b4476) } else { rgb(0xc9dbff) };
    v.selection.stroke = Stroke::new(1.0, p.strong);
    let w = &mut v.widgets;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    for (state, fill, text) in [
        (&mut w.inactive, p.card, p.text),
        (&mut w.hovered, p.hover, p.strong),
        (&mut w.active, p.hover, p.strong),
        (&mut w.open, p.hover, p.strong),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::NONE;
        state.fg_stroke = Stroke::new(1.0, text);
        state.corner_radius = CornerRadius::same(6);
        state.expansion = 0.0;
    }
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
    ctx.set_visuals(v);
}

/// Кнопка без рамки: фон з'являється лише під курсором.
pub fn quiet(ui: &mut egui::Ui, text: impl Into<egui::WidgetText>, tip: &str) -> egui::Response {
    ui.add(egui::Button::new(text.into()).frame_when_inactive(false)).on_hover_text(tip)
}

/// Позначка «працює». Змінюється раз на секунду, а не 60 разів, як звичайний спінер.
pub fn working(ui: &mut egui::Ui) {
    let p = palette(ui);
    let phase = ui.input(|i| i.time) as usize % 3;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(22.0, 12.0), egui::Sense::hover());
    for n in 0..3 {
        let color = if n == phase { p.accent } else { p.border };
        ui.painter().circle_filled(egui::pos2(rect.left() + 4.0 + 7.0 * n as f32, rect.center().y), 2.5, color);
    }
    ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
}

pub fn dot(ui: &mut egui::Ui, color: Color32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, color);
    response
}

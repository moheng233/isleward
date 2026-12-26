use iced::{Color, Size, Theme, alignment};
use iced_wgpu::Renderer;
use iced_wgpu::core::{
    InputMethod, Point, Rectangle, Renderer as _,
    renderer::Quad,
    text::{self, Paragraph as _, Renderer as _},
};

#[derive(Default)]
pub(super) struct Preedit {
    // iced_wgpu 在提交时才读取段落，必须持有到 present。
    paragraph: <Renderer as text::Renderer>::Paragraph,
}

impl Preedit {
    pub(super) fn draw(
        &mut self,
        ime: &InputMethod,
        renderer: &mut Renderer,
        theme: &Theme,
        viewport: Size,
    ) {
        let InputMethod::Enabled {
            cursor,
            preedit: Some(preedit),
            ..
        } = ime
        else {
            return;
        };
        let content = preedit.content.as_str();
        if content.is_empty() {
            return;
        }
        let palette = theme.palette();
        let background = Color {
            a: 1.0,
            ..palette.background
        };
        let selection = preedit
            .selection
            .clone()
            .filter(|range| content.get(range.clone()).is_some());
        let spans: Vec<text::Span<'_>> = if let Some(range) = selection {
            let selected = if range.is_empty() {
                "\u{200a}"
            } else {
                &content[range.clone()]
            };
            vec![
                text::Span::new(&content[..range.start]),
                text::Span::new(selected).color(background),
                text::Span::new(&content[range.end..]),
            ]
        } else {
            vec![text::Span::new(content)]
        };
        self.paragraph = text::Paragraph::with_spans(text::Text {
            content: &spans,
            bounds: Size::INFINITE,
            size: preedit.text_size.unwrap_or_else(|| renderer.default_size()),
            line_height: text::LineHeight::default(),
            font: renderer.default_font(),
            align_x: text::Alignment::Default,
            align_y: alignment::Vertical::Top,
            shaping: text::Shaping::Advanced,
            wrapping: text::Wrapping::None,
        });
        let size = self.paragraph.min_bounds();
        let position = Point::new(
            cursor.x.min(viewport.width - size.width).max(0.),
            (cursor.y + cursor.height - size.height)
                .clamp(0., (viewport.height - size.height).max(0.)),
        );
        let bounds = Rectangle::new(position, size);
        let quad = |bounds| Quad {
            bounds,
            ..Quad::default()
        };
        renderer.fill_quad(quad(bounds), background);
        for rect in self.paragraph.span_bounds(1) {
            renderer.fill_quad(quad(rect + (position - Point::ORIGIN)), palette.text);
        }
        renderer.fill_paragraph(&self.paragraph, position, palette.text, bounds);
        renderer.fill_quad(
            quad(Rectangle {
                y: bounds.y + bounds.height - 1.,
                height: 1.,
                ..bounds
            }),
            palette.text,
        );
    }
}

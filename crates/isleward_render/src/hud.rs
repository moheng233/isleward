mod text;

use bootstarp_render::{BootError, GameResult};
pub use text::{Glyph, Line, Text};
use voxel::Shape;

pub struct Hud<'a> {
    pub size: [f32; 2],
    pub layers: &'a [Vec<Item>],
    pub text: Option<&'a Text>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Item {
    pub rect: [f32; 4],
    pub color: [f32; 4],
    pub kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Rect { radius: f32 },
    Icon(Shape),
    MaterialIcon { shape: Shape, slot: u8 },
    Glyph(Glyph),
}

impl Line {
    pub fn append(self, items: &mut Vec<Item>, left: f32, center_y: f32, color: [f32; 4]) {
        let scale = self.scale;
        let x = (left * scale).round();
        let y = (center_y * scale).round();
        items.extend(self.glyphs.into_iter().map(|glyph| {
            let [dx, dy, w, h] = glyph.bounds;
            Item {
                rect: [(x + dx) / scale, (y + dy) / scale, w / scale, h / scale],
                color,
                kind: Kind::Glyph(glyph),
            }
        }));
    }
}

impl Hud<'_> {
    pub(crate) fn encode(&self, out: &mut Vec<crate::compositor::Item>) -> GameResult {
        let [width, height] = self.size;
        if !self.size.iter().all(|s| s.is_finite() && *s > 0.) {
            return Err(BootError::Generic("invalid HUD size".into()));
        }
        for layer in self.layers {
            out.reserve(layer.len());
            for item in layer {
                let [x, y, w, h] = item.rect;
                let rect = [
                    2. * x / width - 1.,
                    1. - 2. * y / height,
                    2. * w / width,
                    -2. * h / height,
                ];
                let style = match item.kind {
                    Kind::Rect { radius } => [0., w, h, radius],
                    Kind::Icon(shape) => [shape.as_u8() as f32, w, h, 0.],
                    Kind::MaterialIcon { shape, slot } => {
                        [shape.as_u8() as f32, w, h, f32::from(slot) + 1.]
                    }
                    Kind::Glyph(glyph) => {
                        if self
                            .text
                            .is_none_or(|text| text.generation != glyph.generation)
                        {
                            return Err(BootError::Generic(
                                "missing or stale HUD glyph cache".into(),
                            ));
                        }
                        [-1., glyph.bounds[2], glyph.bounds[3], glyph.word as f32]
                    }
                };
                out.push([rect, item.color, style, [0.; 4]]);
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct MaskCursor {
    current: Option<(u64, usize)>,
}

impl MaskCursor {
    pub fn advance<'a>(&mut self, text: &'a Text) -> (&'a [u8], usize) {
        let start = self
            .current
            .as_ref()
            .filter(|(id, _)| *id == text.generation)
            .map_or(0, |(_, n)| *n);
        self.current = Some((text.generation, text.masks.len()));
        (&text.masks, start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_uploads_are_incremental_per_view_and_reset_with_the_atlas() {
        let mut text = Text::new(Vec::new(), "sans-serif", "en");
        text.masks.extend([255, 0, 0, 0]);
        let glyph = Glyph {
            bounds: [0., 0., 1., 1.],
            id: 1,
            word: 0,
            generation: text.generation,
        };
        let layers = [vec![Item {
            rect: glyph.bounds,
            color: [1.; 4],
            kind: Kind::Glyph(glyph),
        }]];
        let encode = |text: Option<&Text>| {
            Hud {
                size: [20., 20.],
                layers: &layers,
                text,
            }
            .encode(&mut Vec::new())
        };
        assert!(encode(None).is_err());
        encode(Some(&text)).unwrap();
        let mut cursor = MaskCursor::default();
        assert_eq!(cursor.advance(&text).1, 0);
        assert_eq!(cursor.advance(&text).1, 4);
        text.masks.extend([0; 4]);
        assert_eq!(cursor.advance(&text).1, 4);
        assert_eq!(MaskCursor::default().advance(&text).1, 0);
        text.set_scale(2.);
        text.masks.extend([0; 8]);
        assert_eq!(cursor.advance(&text).1, 0);
        assert_eq!(text.coverage(glyph), None);
        assert!(encode(Some(&text)).is_err());
    }
}

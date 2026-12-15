use cosmic_text::{
    Attrs, Buffer, CacheKey, FontSystem, Metrics, Shaping, SwashCache, SwashContent, Weight, fontdb,
};
use std::collections::HashMap;

pub(super) struct Text {
    fonts: FontSystem,
    swash: SwashCache,
    glyphs: HashMap<CacheKey, Glyph>,
    pub masks: Vec<u8>,
    pub scale: f32,
}

#[derive(Clone, Copy)]
pub(super) struct Glyph {
    pub bounds: [f32; 4],
    pub word: u32,
}

pub(super) struct Line {
    pub width: f32,
    pub glyphs: Vec<Glyph>,
}

impl Text {
    pub fn new() -> Self {
        let mut db = fontdb::Database::new();
        db.load_font_data(include_bytes!("../../../../assets/fonts/NotoSansSC-Hud.ttf").to_vec());
        db.set_sans_serif_family("Noto Sans SC");
        Self {
            fonts: FontSystem::new_with_locale_and_db("zh-CN".into(), db),
            swash: SwashCache::new(),
            glyphs: HashMap::new(),
            masks: Vec::new(),
            scale: 0.,
        }
    }

    pub fn set_scale(&mut self, scale: f32) {
        if self.scale != scale {
            self.scale = scale;
            self.glyphs.clear();
            self.masks.clear();
        }
    }

    fn rasterize(&mut self, key: CacheKey) -> Glyph {
        let image = self
            .swash
            .get_image_uncached(&mut self.fonts, key)
            .expect("HUD glyph");
        assert_eq!(image.content, SwashContent::Mask);
        let p = image.placement;
        // Each glyph starts on a storage word so appending it never rewrites a live word.
        let word = (self.masks.len() / 4) as u32;
        self.masks.extend_from_slice(&image.data);
        self.masks.resize(self.masks.len().next_multiple_of(4), 0);
        Glyph {
            bounds: [
                p.left as f32,
                -p.top as f32,
                p.width as f32,
                p.height as f32,
            ],
            word,
        }
    }

    pub fn line(&mut self, size: f32, message: &str) -> Line {
        let mut buffer = Buffer::new_empty(Metrics::new(size, size));
        buffer.set_text(
            message,
            &Attrs::new().weight(Weight::MEDIUM),
            Shaping::Advanced,
            None,
        );
        buffer.shape_until_scroll(&mut self.fonts, false);
        let run = buffer.layout_runs().next().expect("single-line HUD label");
        let baseline = ((run.line_y - size * 0.5) * self.scale).round();
        let mut glyphs = Vec::with_capacity(run.glyphs.len());
        for glyph in run.glyphs {
            debug_assert_ne!(glyph.glyph_id, 0, "missing HUD glyph in {message}");
            if message[glyph.start..glyph.end].trim().is_empty() {
                continue;
            }
            let physical = glyph.physical((0., baseline), self.scale);
            let key = physical.cache_key;
            let mut mask = if let Some(&mask) = self.glyphs.get(&key) {
                mask
            } else {
                let mask = self.rasterize(key);
                self.glyphs.insert(key, mask);
                mask
            };
            mask.bounds[0] += physical.x as f32;
            mask.bounds[1] += physical.y as f32;
            glyphs.push(mask);
        }
        Line {
            width: run.line_w,
            glyphs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn embedded_font_rasterizes_the_hud_without_fallback() {
        let copy = concat!(
            include_str!("../../workshop.rs"),
            include_str!("../panel.rs")
        );
        let chars: BTreeSet<_> = copy
            .chars()
            .filter(|c| !c.is_ascii())
            .chain('!'..='~')
            .collect();
        let mut text = Text::new();
        text.set_scale(1.);
        for ch in chars {
            let line = text.line(16., &ch.to_string());
            assert_eq!(line.glyphs.len(), 1, "{ch}");
            let glyph = line.glyphs[0];
            let [_, _, w, h] = glyph.bounds;
            let start = glyph.word as usize * 4;
            let pixels = &text.masks[start..start + (w * h) as usize];
            assert!(pixels.iter().any(|&a| a > 0), "blank glyph: {ch}");
        }
        assert!(text.glyphs.keys().all(|key| key.glyph_id != 0));
        assert!(text.masks.iter().any(|a| (1..255).contains(a)));
    }
}

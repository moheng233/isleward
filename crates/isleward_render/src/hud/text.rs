use cosmic_text::{
    Attrs, Buffer, CacheKey, FontSystem, Metrics, Shaping, SwashCache, SwashContent, Weight, fontdb,
};
use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
        .expect("glyph cache generation exhausted")
}

pub struct Text {
    fonts: FontSystem,
    swash: SwashCache,
    glyphs: HashMap<CacheKey, Glyph>,
    pub(super) masks: Vec<u8>,
    pub(super) generation: u64,
    scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub bounds: [f32; 4],
    pub id: u16,
    pub(super) word: u32,
    pub(super) generation: u64,
}

pub struct Line {
    pub width: f32,
    pub glyphs: Vec<Glyph>,
    pub(super) scale: f32,
}

impl Text {
    pub fn new(font: Vec<u8>, family: &str, locale: &str) -> Self {
        let mut db = fontdb::Database::new();
        db.load_font_data(font);
        db.set_sans_serif_family(family);
        Self {
            fonts: FontSystem::new_with_locale_and_db(locale.into(), db),
            swash: SwashCache::new(),
            glyphs: HashMap::new(),
            masks: Vec::new(),
            generation: next_generation(),
            scale: 1.,
        }
    }

    pub fn set_scale(&mut self, scale: f32) {
        assert!(scale.is_finite() && scale > 0.);
        if self.scale != scale {
            self.scale = scale;
            self.glyphs.clear();
            self.masks.clear();
            self.generation = next_generation();
        }
    }

    pub fn mask_bytes(&self) -> usize {
        self.masks.len()
    }

    pub fn coverage(&self, glyph: Glyph) -> Option<&[u8]> {
        if self.generation != glyph.generation {
            return None;
        }
        let [_, _, w, h] = glyph.bounds;
        let offset = glyph.word as usize * 4;
        self.masks
            .get(offset..offset.checked_add((w * h) as usize)?)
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
            id: key.glyph_id,
            word,
            generation: self.generation,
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
            scale: self.scale,
        }
    }
}

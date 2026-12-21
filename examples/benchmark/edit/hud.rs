use isleward::scenes::{
    MATERIALS,
    hud::{self, Canvas, HAND_HELP, TEAL, Viewport},
};
use isleward_render::{
    Camera,
    hud::{Hud, Item, Text},
};
use voxel::StateId;

pub(super) struct Overlay {
    previous: Option<(Viewport, usize)>,
    text: Text,
    layers: [Vec<Item>; 2],
}

impl Overlay {
    pub(super) fn new() -> Self {
        Self {
            previous: None,
            text: hud::text(),
            layers: Default::default(),
        }
    }

    pub(super) fn update(&mut self, camera: &Camera, active: usize) -> Hud<'_> {
        let view = Viewport::new(camera);
        self.text.set_scale(view.scale);
        if self.previous != Some((view, active)) {
            let tools = &mut self.layers[0];
            tools.clear();
            let mut c = Canvas::new(view, tools, &mut self.text);
            hud::title(&mut c, TEAL, active, 68.);
            hud::flight_hint(&mut c);
            hud::tool_strip(
                &mut c,
                HAND_HELP,
                0,
                false,
                (StateId::CUBE.geometry(), MATERIALS[0].0.color),
                TEAL,
            );
            self.previous = Some((view, active));
        }
        Hud {
            size: [view.w, view.h],
            layers: &self.layers,
            text: Some(&self.text),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use isleward_render::hud::Kind;

    #[test]
    fn order_counts_change_only_the_order_row() {
        let mut overlay = Overlay::new();
        let mut camera = Camera::new(DVec3::ZERO);
        for (w, h) in [(1120, 720), (2560, 1440), (720, 1080)] {
            camera.resize(w, h);
            let idle = overlay.update(&camera, 0);
            assert!(idle.layers[1].is_empty());
            let idle_items = idle.layers[0].clone();
            assert_eq!(
                idle_items
                    .iter()
                    .filter(|item| item.rect[2..] == [136., 42.])
                    .count(),
                3
            );
            let mut counts = Vec::new();
            for active in [1, 2] {
                let hud = overlay.update(&camera, active);
                let (order, rest): (Vec<_>, Vec<_>) = hud.layers[0]
                    .iter()
                    .copied()
                    .partition(|item| (68.0..100.0).contains(&item.rect[1]));
                assert_eq!(rest, idle_items);
                assert_eq!(order[0].rect, [22., 68., 235., 32.]);
                assert!(
                    order[1..]
                        .iter()
                        .all(|item| matches!(item.kind, Kind::Glyph(_)))
                );
                assert!(hud.layers[1].is_empty());
                let items = hud.layers[0].clone();
                let masks = hud.text.unwrap().mask_bytes();
                let same = overlay.update(&camera, active);
                assert_eq!(same.layers[0], items);
                assert_eq!(same.text.unwrap().mask_bytes(), masks);
                counts.push(order);
            }
            assert_ne!(counts[0], counts[1]);
            assert_eq!(overlay.update(&camera, 0).layers[0], idle_items);
        }
    }
}

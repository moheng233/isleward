use super::{Context, Driver, GameResult, KeyCode, SpatialId, SpatialSnapshot, Workshop};
use isleward::scenes::hud::Viewport;
use isleward_render::debug::{DebugDraw, Depth};

pub(super) mod check;
mod display;
mod draw;
mod support;

use display::{Action, Display};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Layer {
    Center,
    Collider,
    Character,
    Group,
    Points,
    Normals,
    Pressure,
    Friction,
    Penetration,
    Support,
}

impl Layer {
    const fn bit(self) -> u16 {
        1 << self as u16
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
enum Geometry {
    Raw,
    #[default]
    Solved,
    Compare,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    #[default]
    Target,
    Neighbors,
    Nearby,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preset {
    Structure,
    Balance,
    Collision,
    Player,
}

impl Preset {
    fn layers(self) -> u16 {
        use Layer::*;
        let layers: &[Layer] = match self {
            Self::Structure => &[Center, Collider],
            Self::Balance => &[Center, Group, Points, Normals, Support],
            Self::Collision => &[Collider, Points, Normals, Pressure, Friction, Penetration],
            Self::Player => &[Character, Collider],
        };
        layers.iter().fold(0, |mask, l| mask | l.bit())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Options {
    enabled: bool,
    layers: u16,
    geometry: Geometry,
    depth: Depth,
    scope: Scope,
    compact: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            enabled: false,
            layers: 0,
            geometry: Geometry::Solved,
            depth: Depth::XRay,
            scope: Scope::Target,
            compact: false,
        }
    }
}

impl Options {
    fn has(self, layer: Layer) -> bool {
        self.layers & layer.bit() != 0
    }

    fn sampling(self) -> bool {
        self.enabled
            && (self.scope == Scope::Neighbors
                || self.layers & !(Layer::Character.bit() | Layer::Collider.bit()) != 0)
    }

    fn toggle(&mut self, bits: u16) {
        if !self.enabled || self.layers & bits == 0 {
            self.layers |= bits;
        } else {
            self.layers &= !bits;
        }
        self.enabled = self.layers != 0;
    }

    fn apply(&mut self, action: Action) {
        match action {
            Action::Toggle(l) => self.toggle(l.bit()),
            Action::Contacts => self.toggle(Layer::Points.bit() | Layer::Normals.bit()),
            Action::Master => {
                if self.layers == 0 {
                    self.layers = Preset::Structure.layers();
                }
                self.enabled = !self.enabled;
            }
            Action::Scope(scope) => self.scope = scope,
            Action::Geometry(mode) => {
                self.geometry = mode;
                self.layers |= Layer::Collider.bit();
                self.enabled = true;
            }
            Action::Depth(depth) => self.depth = depth,
            Action::Preset(preset) => {
                self.layers = preset.layers();
                self.enabled = true;
                self.scope = if preset == Preset::Player {
                    Scope::Nearby
                } else {
                    Scope::Target
                };
            }
            Action::Compact => self.compact = !self.compact,
            Action::Unpin | Action::Close => (),
        }
    }
}

#[derive(Default)]
pub(super) struct Inspector {
    options: Options,
    pub(super) settings: bool,
    resume: bool,
    pins: Vec<SpatialId>,
    lost: bool,
    alert: Option<(u64, &'static str)>,
}

impl Inspector {
    pub(super) fn reconcile(&mut self, old: &[SpatialSnapshot], states: &[SpatialSnapshot]) {
        if self.pins.is_empty() {
            return;
        }
        let n = self.pins.len();
        self.pins.retain(|id| states.iter().any(|s| s.id == *id));
        let tick = states[0].tick;
        if n != self.pins.len() {
            self.lost = self.pins.is_empty();
            self.alert = Some((tick + 150, "目标已移除或焊入其他实体"));
        } else if self.pins.iter().any(|id| {
            let revision = |snapshots: &[SpatialSnapshot]| {
                snapshots
                    .iter()
                    .find(|s| s.id == *id)
                    .map(|s| s.structure_revision)
            };
            revision(old) != revision(states)
        }) {
            self.alert = Some((tick + 90, "结构已变化，保留原身份"));
        }
    }

    fn pin(&mut self, aimed: Option<SpatialId>, multi: bool) {
        self.lost = false;
        self.alert = None;
        self.options.scope = Scope::Target;
        if !multi {
            let release = self.pins.len() == 1 && self.pins.first() == aimed.as_ref();
            self.pins.clear();
            if release {
                return;
            }
        }
        if let Some(id) = aimed {
            if let Some(i) = self.pins.iter().position(|&x| x == id) {
                self.pins.remove(i);
            } else {
                self.pins.push(id);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Frame {
    pub(super) draw: DebugDraw,
    pub(super) display: Option<Display>,
}

fn shift(ctx: &Context) -> bool {
    ctx.keyboard.is_key_down(KeyCode::ShiftLeft) || ctx.keyboard.is_key_down(KeyCode::ShiftRight)
}

impl Workshop {
    fn configure(&mut self, action: Action) {
        let before = self.inspector.options.sampling();
        if action == Action::Unpin {
            self.inspector.pin(None, false);
        } else {
            self.inspector.options.apply(action);
        }
        self.update_sampling(before);
    }

    fn update_sampling(&mut self, before: bool) {
        let enabled = self.inspector.options.sampling();
        if enabled != before {
            match &mut self.driver {
                Driver::Replay(world) => world.set_contact_debug(enabled),
                Driver::Live(live) => live.set_contact_debug(enabled),
            }
        }
    }

    fn close_inspector(&mut self, ctx: &Context) -> GameResult {
        self.inspector.settings = false;
        if self.inspector.resume {
            self.grab(ctx, true)?;
        }
        Ok(())
    }

    pub(super) fn inspector_key(&mut self, ctx: &Context, key: KeyCode) -> GameResult<bool> {
        use KeyCode::*;
        if self.inspector.settings && key == Escape {
            self.close_inspector(ctx)?;
        } else if key == KeyP && shift(ctx) {
            if self.inspector.settings {
                self.close_inspector(ctx)?;
            } else if self.held.is_some()
                || self.replica.is_some()
                || self.brush.dragging()
                || self.part_pressed()
                || self.weld.is_some()
            {
                self.notice = Some((self.tick + 90, "请先结束当前操作"));
            } else {
                self.inspector.resume = self.captured;
                if self.captured {
                    self.grab(ctx, false)?;
                }
                self.inspector.settings = true;
            }
        } else {
            let action = match key {
                KeyC => Action::Toggle(Layer::Center),
                KeyK => Action::Toggle(Layer::Collider),
                KeyJ => Action::Contacts,
                KeyP => Action::Master,
                _ => return Ok(self.inspector.settings),
            };
            self.configure(action);
        }
        Ok(true)
    }

    pub(super) fn inspector_click(&mut self, ctx: &Context) -> GameResult {
        match display::hover(Viewport::new(&self.camera), self.mouse) {
            Some(Action::Close) => self.close_inspector(ctx)?,
            Some(action) => self.configure(action),
            None => (),
        }
        Ok(())
    }

    pub(super) fn pin_target(&mut self, ctx: &Context) {
        let aimed = self.hit().map(|(state, _)| state.id);
        self.pin_inspection(aimed, shift(ctx));
    }

    fn pin_inspection(&mut self, aimed: Option<SpatialId>, multi: bool) {
        let before = self.inspector.options.sampling();
        self.inspector.pin(aimed, multi);
        if !self.inspector.options.enabled && aimed.is_some() {
            self.inspector.options.apply(Action::Master);
        }
        self.update_sampling(before);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotkeys_and_master_keep_independent_layers() {
        let mut o = Options::default();
        assert!(!o.sampling());
        o.apply(Action::Toggle(Layer::Collider));
        assert!(o.enabled && !o.sampling() && !o.has(Layer::Center));
        o.apply(Action::Contacts);
        assert!(o.sampling() && o.has(Layer::Points) && o.has(Layer::Normals));
        let saved = o.layers;
        o.apply(Action::Master);
        assert!(!o.sampling());
        o.apply(Action::Master);
        assert_eq!(o.layers, saved);
        o.apply(Action::Contacts);
        assert!(o.has(Layer::Collider) && !o.sampling());
        o.apply(Action::Toggle(Layer::Collider));
        assert!(!o.enabled);
        o.apply(Action::Toggle(Layer::Center));
        assert!(o.enabled && o.has(Layer::Center) && !o.has(Layer::Collider));
    }
}

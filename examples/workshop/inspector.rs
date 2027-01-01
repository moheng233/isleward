use super::{Context, Driver, GameResult, KeyCode, SpatialId, SpatialSnapshot, Workshop};
use crate::logic::debug::Sampling;
use isleward_render::debug::{DebugDraw, Depth};

pub(super) mod check;
mod display;
mod draw;
mod solver;
mod support;

pub(super) use display::{Action, Display};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Layer {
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
    Merged,
    Coloring,
}

impl Layer {
    const fn bit(self) -> u16 {
        1 << self as u16
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Geometry {
    Raw,
    #[default]
    Solved,
    Compare,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scope {
    #[default]
    Target,
    Neighbors,
    Nearby,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Preset {
    Structure,
    Balance,
    Collision,
    Solver,
    Player,
}

impl Preset {
    fn layers(self) -> u16 {
        use Layer::*;
        let layers: &[Layer] = match self {
            Self::Structure => &[Center, Collider],
            Self::Balance => &[Center, Group, Points, Normals, Support],
            Self::Collision => &[Collider, Points, Normals, Pressure, Friction, Penetration],
            Self::Solver => &[Merged, Coloring],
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

    fn sampling(self) -> Sampling {
        if !self.enabled {
            return Sampling::Off;
        }
        if self.has(Layer::Merged) || self.has(Layer::Coloring) {
            return Sampling::Solver;
        }
        Sampling::contacts(
            self.scope == Scope::Neighbors
                || self.layers & !(Layer::Character.bit() | Layer::Collider.bit()) != 0,
        )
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
                if preset == Preset::Solver {
                    self.depth = Depth::Always;
                }
                self.scope = if matches!(preset, Preset::Player | Preset::Solver) {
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
        self.options.scope = if self.options.has(Layer::Merged) && aimed.is_some() {
            Scope::Neighbors
        } else {
            Scope::Target
        };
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

    fn update_sampling(&mut self, before: Sampling) {
        let sampling = self.inspector.options.sampling();
        if sampling != before {
            match &mut self.driver {
                Driver::Replay(world) => world.set_physics_debug(sampling),
                Driver::Live(live) => live.set_physics_debug(sampling),
            }
        }
    }

    fn close_inspector(&mut self) -> GameResult {
        self.inspector.settings = false;
        if self.inspector.resume {
            self.grab(true)?;
        }
        Ok(())
    }

    pub(super) fn open_inspector(&mut self) -> GameResult {
        if self.held.is_some()
            || self.replica.is_some()
            || self.brush.dragging()
            || self.part_pressed()
            || self.weld.is_some()
        {
            self.notice = Some((self.tick + 90, "请先结束当前操作"));
            return Ok(());
        }
        self.inspector.resume = self.captured;
        if self.captured {
            self.grab(false)?;
        }
        self.inspector.settings = true;
        Ok(())
    }

    pub(super) fn inspector_key(&mut self, ctx: &Context, key: KeyCode) -> GameResult<bool> {
        use KeyCode::*;
        let toggle = key == KeyP && shift(ctx);
        if self.inspector.settings && (key == Escape || toggle) {
            self.close_inspector()?;
        } else if toggle {
            self.open_inspector()?;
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

    pub(super) fn inspect_action(&mut self, action: Action) -> GameResult {
        if action == Action::Close {
            return self.close_inspector();
        }
        self.configure(action);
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
        assert_eq!(o.sampling(), Sampling::Off);
        o.apply(Action::Toggle(Layer::Collider));
        assert!(o.enabled && !o.sampling().enabled() && !o.has(Layer::Center));
        o.apply(Action::Contacts);
        assert_eq!(o.sampling(), Sampling::Contacts);
        assert!(o.has(Layer::Points) && o.has(Layer::Normals));
        let saved = o.layers;
        o.apply(Action::Master);
        assert_eq!(o.sampling(), Sampling::Off);
        o.apply(Action::Master);
        assert_eq!(o.layers, saved);
        o.apply(Action::Contacts);
        assert!(o.has(Layer::Collider) && !o.sampling().enabled());
        o.apply(Action::Toggle(Layer::Collider));
        assert!(!o.enabled);
        o.apply(Action::Toggle(Layer::Center));
        assert!(o.enabled && o.has(Layer::Center) && !o.has(Layer::Collider));
    }

    #[test]
    fn solver_layers_can_be_sampled_separately_and_restore_after_hiding() {
        let mut o = Options::default();
        o.apply(Action::Preset(Preset::Solver));
        assert_eq!(o.scope, Scope::Nearby);
        assert_eq!(o.depth, Depth::Always);
        o.apply(Action::Depth(Depth::Visible));
        assert_eq!(o.depth, Depth::Visible);
        assert_eq!(o.sampling(), Sampling::Solver);
        o.apply(Action::Toggle(Layer::Merged));
        assert!(o.has(Layer::Coloring) && !o.has(Layer::Merged));
        assert_eq!(o.sampling(), Sampling::Solver);
        o.apply(Action::Master);
        assert_eq!(o.sampling(), Sampling::Off);
        o.apply(Action::Master);
        o.apply(Action::Contacts);
        o.apply(Action::Toggle(Layer::Coloring));
        assert_eq!(o.sampling(), Sampling::Contacts);
        o.apply(Action::Toggle(Layer::Merged));
        assert_eq!(o.sampling(), Sampling::Solver);
        assert!(!o.has(Layer::Coloring));
    }
}

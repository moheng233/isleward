use super::*;
use isleward_render::preview::PlacementGrid;

const REACH: f64 = 128.; // 16 metres, in local voxels
pub(super) const HOLD: u64 = 12;
pub(super) const MAX_CELLS: i32 = 32768;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub(super) enum Tool {
    #[default]
    Hand,
    Build,
    Gravity,
    Weld,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub(super) enum BuildItem {
    #[default]
    Voxel,
    Part,
}

pub(super) fn mounting_face(normal: IVec3) -> Option<(usize, Face)> {
    match normal.to_array() {
        [1, 0, 0] => Some((0, Face::NegX)),
        [-1, 0, 0] => Some((0, Face::PosX)),
        [0, 1, 0] => Some((1, Face::NegY)),
        [0, -1, 0] => Some((1, Face::PosY)),
        [0, 0, 1] => Some((2, Face::NegZ)),
        [0, 0, -1] => Some((2, Face::PosZ)),
        _ => None,
    }
}
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub(super) enum Plane {
    #[default]
    Auto,
    Wall,
    Floor,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Form {
    #[default]
    Cube,
    Ramp,
    Outer,
    Inner,
}
impl Form {
    pub const ALL: [Self; 4] = [Self::Cube, Self::Ramp, Self::Outer, Self::Inner];

    pub fn state(self, orientation: Orientation) -> StateId {
        let kind = match self {
            Self::Cube => ShapeKind::Cube,
            Self::Ramp => ShapeKind::Ramp,
            Self::Outer => ShapeKind::OuterCorner,
            Self::Inner => ShapeKind::InnerCorner,
        };
        StateId::for_orientation(kind, orientation)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Sample {
    pub material: usize,
    pub form: Form,
    pub symbol: Symbol,
}

impl Sample {
    pub fn from_hit(state: &SpatialSnapshot, target: HitTarget) -> Option<Self> {
        let HitTarget::Voxel { cell, .. } = target else {
            return None;
        };
        Self::from_symbol(state.voxels.symbol_at(cell))
    }

    fn from_symbol(symbol: Symbol) -> Option<Self> {
        let material = MATERIALS
            .iter()
            .position(|(m, _)| m.slot == symbol.material())?;
        let form = match symbol.state().kind() {
            ShapeKind::Air => return None,
            ShapeKind::Cube => Form::Cube,
            ShapeKind::Ramp => Form::Ramp,
            ShapeKind::OuterCorner => Form::Outer,
            ShapeKind::InnerCorner => Form::Inner,
        };
        Some(Self {
            material,
            form,
            symbol,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Region {
    pub lo: IVec3,
    pub hi: IVec3,
}
impl Region {
    pub fn size(self) -> IVec3 {
        self.hi - self.lo + IVec3::ONE
    }
    pub fn volume(self) -> i32 {
        self.size().element_product()
    }
    pub fn cells(self) -> impl Iterator<Item = IVec3> {
        let Self { lo, hi } = self;
        (lo.z..=hi.z).flat_map(move |z| {
            (lo.y..=hi.y).flat_map(move |y| (lo.x..=hi.x).map(move |x| IVec3::new(x, y, z)))
        })
    }
}

#[derive(Clone, Copy)]
struct Contact {
    cell: IVec3,
    anchor: IVec3,
    base: Face,
    auto: usize,
    wall: usize,
    axis: usize,
    step: IVec3,
    hit: DVec3,
    bias: DVec3,
}

fn sheet_axis(state: &SpatialSnapshot, cell: IVec3) -> Option<usize> {
    let occupied = |p| !state.voxels.symbol_at(p).is_air();
    match IVec3::AXES.map(|axis| occupied(cell + axis) || occupied(cell - axis)) {
        [false, true, true] => Some(0),
        [true, false, true] => Some(1),
        [true, true, false] => Some(2),
        _ => None,
    }
}

impl Contact {
    fn initial_axis(self, mode: Plane) -> usize {
        match mode {
            Plane::Auto => self.auto,
            Plane::Wall => self.wall,
            Plane::Floor => 2,
        }
    }

    fn aim_axis(self, mode: Plane, delta: IVec3) -> usize {
        if mode == Plane::Floor {
            return 2;
        }
        let [x, y, z] = delta.to_array().map(|n| n != 0);
        match (x, y, z) {
            (false, true, true) => 0,
            (true, false, true) => 1,
            (true, true, false) if mode == Plane::Auto => 2,
            // A line constrains the plane only when it cannot lie on the current one.
            (false, false, true) if self.axis == 2 => self.wall,
            (true, false, false) if self.axis == 0 && mode == Plane::Wall => 1,
            (false, true, false) if self.axis == 1 && mode == Plane::Wall => 0,
            (true, false, false) if self.axis == 0 => 2,
            (false, true, false) if self.axis == 1 => 2,
            // A hit on a distant background deck must not rotate a wall.
            _ => self.axis,
        }
    }

    fn cursor(self, cam: &Camera, pose: Pose, delta: Option<IVec3>) -> Option<IVec3> {
        let axis = self.axis;
        // On a thin edge the ray can be parallel to the selected plane. Follow
        // the actual voxel displacement instead of extrapolating across it.
        if let Some(offset) = delta.filter(|d| d[axis] == 0) {
            return self.anchor.checked_add(offset);
        }
        let (origin, dir) = pose.local_ray(cam.position, cam.forward());
        let origin = origin * 8.;
        let distance = self.hit[axis] - origin[axis];
        if dir[axis].abs() <= 1e-12 {
            return (distance.abs() <= 1e-8).then_some(self.anchor);
        }
        let t = distance / dir[axis];
        if !(0.0..=REACH * 2.).contains(&t) || t == 0. {
            return None;
        }
        let mut end = (origin + dir * t + self.bias).floor().as_ivec3();
        end[axis] = self.anchor[axis];
        Some(end)
    }

    fn selection(
        self,
        cam: &Camera,
        pose: Pose,
        delta: Option<IVec3>,
        layers: i32,
    ) -> Option<(Region, IVec3)> {
        let cursor = self.cursor(cam, pose, delta)?;
        let end =
            cursor.checked_add(IVec3::AXES[self.axis] * self.step[self.axis] * (layers - 1))?;
        if (end - self.anchor).abs().max_element() >= 128 {
            return None;
        }
        let region = Region {
            lo: self.anchor.min(end),
            hi: self.anchor.max(end),
        };
        Some((region, cursor))
    }
}

struct Drag {
    owner: SpatialId,
    contact: Contact,
    start: u64,
    layers: i32,
    delta: Option<IVec3>,
    locked: bool,
}

impl Drag {
    fn extending(&self, tick: u64) -> bool {
        tick.saturating_sub(self.start) >= HOLD
    }

    fn aim(&mut self, mode: Plane, cam: &Camera, pose: Pose) {
        if self.locked || mode == Plane::Floor {
            return;
        }
        let c = &mut self.contact;
        if let Some(delta) = self.delta {
            c.axis = c.aim_axis(mode, delta);
        } else if mode == Plane::Auto && c.cursor(cam, pose, None).is_none() {
            // Looking past the horizon of a floor can start a wall in empty space.
            let axis = if c.axis == 2 { c.wall } else { 2 };
            let other = Contact { axis, ..*c };
            if let Some(end) = other.cursor(cam, pose, None)
                && end[c.axis] != c.anchor[c.axis]
            {
                c.axis = axis;
            }
        }
        if let Some((area, _)) = c.selection(cam, pose, self.delta, self.layers) {
            self.locked = area.size().cmpgt(IVec3::ONE).bitmask().count_ones() == 2;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Preview {
    pub area: Option<Region>,
    pub grid: Option<PlacementGrid>,
    pub axis: Option<usize>,
    pub pose: Orientation,
    pub symbol: Symbol,
}

#[derive(Default)]
pub(super) struct Brush {
    pub tool: Tool,
    pub physical_tools: bool,
    pub item: BuildItem,
    pub removing: bool,
    pub plane: Plane,
    pub material: usize,
    pub form: Form,
    pub fixed_base: Option<Face>,
    spin: Spin,
    drag: Option<Drag>,
}

impl Brush {
    pub fn placing_voxels(&self) -> bool {
        self.tool == Tool::Build && !self.removing && self.item == BuildItem::Voxel
    }

    pub fn editing_voxels(&self) -> bool {
        self.tool == Tool::Build && (self.removing || self.item == BuildItem::Voxel)
    }

    pub fn toggle_removal(&mut self) {
        if self.tool == Tool::Build {
            self.cancel();
            self.removing = !self.removing;
        }
    }

    pub fn sample(&mut self, sample: Sample) {
        self.cancel();
        self.item = BuildItem::Voxel;
        self.removing = false;
        self.material = sample.material;
        self.form = sample.form;
        let pose = sample.symbol.state().orientation();
        self.fixed_base = pose.map(|p| p.base);
        self.spin = pose.unwrap_or_default().spin;
    }

    fn pose(&self, contact: Option<Contact>) -> Orientation {
        let base = self.fixed_base.or_else(|| contact.map(|c| c.base));
        Orientation {
            base: base.unwrap_or(Face::NegZ),
            spin: self.spin,
        }
    }
    pub fn orientation_key(
        &mut self,
        key: KeyCode,
        enabled: bool,
        cam: &Camera,
        state: &SpatialSnapshot,
    ) -> bool {
        if !self.placing_voxels() || !enabled {
            return false;
        }
        match key {
            KeyCode::KeyR if self.form != Form::Cube => self.spin = self.pose(None).rotate().spin,
            KeyCode::KeyX if self.form != Form::Cube => {
                let pose = self.pose(self.contact(cam, state));
                self.fixed_base = Some(pose.cycle_base().base);
            }
            KeyCode::KeyG => self.fixed_base = None,
            KeyCode::KeyR | KeyCode::KeyX => {}
            _ => return false,
        }
        true
    }
    pub fn cancel(&mut self) {
        self.drag = None;
    }
    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }
    pub fn owner(&self) -> Option<SpatialId> {
        self.drag.as_ref().map(|d| d.owner)
    }
    pub fn cycle_plane(&mut self) {
        self.plane = match self.plane {
            Plane::Auto => Plane::Wall,
            Plane::Wall => Plane::Floor,
            Plane::Floor => Plane::Auto,
        };
        if let Some(d) = &mut self.drag {
            if self.plane == Plane::Wall && d.contact.axis != 2 {
                return;
            }
            d.contact.axis = d.contact.initial_axis(self.plane);
            if let Some(delta) = d.delta {
                d.contact.axis = d.contact.aim_axis(self.plane, delta);
            }
            d.locked = d.layers > 1;
        }
    }
    pub fn wheel(&mut self, step: i32) {
        if step == 0 {
            return;
        }
        if let Some(d) = &mut self.drag {
            d.layers = d.layers.saturating_add(step).clamp(1, 64);
            d.locked = true;
            return;
        }
        let tools = [Tool::Hand, Tool::Build, Tool::Gravity, Tool::Weld];
        let count = if self.physical_tools {
            tools.len()
        } else {
            Tool::Gravity as usize
        };
        let next = tools[(self.tool as usize + step.rem_euclid(count as i32) as usize) % count];
        if self.tool != next {
            self.tool = next;
            self.removing = false;
        }
    }
    fn contact(&self, cam: &Camera, state: &SpatialSnapshot) -> Option<Contact> {
        if !self.editing_voxels() {
            return None;
        }
        if let Some(drag) = &self.drag {
            return (drag.owner == state.id).then_some(drag.contact);
        }
        let (origin, dir) = state.pose.local_ray(cam.position, cam.forward());
        let (cell, normal, hit) = pick(state, origin * 8., dir)?;
        let (face_axis, base) = mounting_face(normal)?;
        let auto = sheet_axis(state, cell).unwrap_or(face_axis);
        let wall = if face_axis != 2 {
            face_axis
        } else if auto != 2 {
            auto
        } else {
            usize::from(dir.y.abs() > dir.x.abs())
        };
        let mut outward = IVec3::from_array(dir.to_array().map(|v| if v > 0. { -1 } else { 1 }));
        outward[face_axis] = normal[face_axis];
        let (anchor, step) = if self.removing {
            (cell, -outward)
        } else {
            (cell.checked_add(normal)?, outward)
        };
        let mut contact = Contact {
            cell,
            anchor,
            base,
            auto,
            wall,
            axis: auto,
            step,
            hit,
            // Exact boundary hits must quantise to the pressed cell on both
            // sides of a face. Do not shift the grid during the rest of a drag.
            bias: (anchor.as_dvec3() + DVec3::splat(0.5) - hit) * 1e-7,
        };
        contact.axis = contact.initial_axis(self.plane);
        Some(contact)
    }
    pub fn press(&mut self, cam: &Camera, state: &SpatialSnapshot, tick: u64) {
        self.drag = self.contact(cam, state).map(|contact| Drag {
            owner: state.id,
            contact,
            start: tick,
            layers: 1,
            delta: None,
            locked: false,
        });
    }
    pub fn update_drag(
        &mut self,
        cam: &Camera,
        state: &SpatialSnapshot,
        hit: Option<Hit>,
        tick: u64,
    ) {
        let Some(d) = &mut self.drag else { return };
        if d.owner != state.id || !d.extending(tick) {
            return;
        }
        d.delta = match hit.map(|h| h.target) {
            Some(HitTarget::Voxel { cell, .. }) => cell.checked_sub(d.contact.cell),
            _ => None,
        };
        d.aim(self.plane, cam, state.pose);
    }
    pub fn preview(&self, cam: &Camera, state: &SpatialSnapshot, tick: u64) -> Preview {
        let contact = self.contact(cam, state);
        let pose = self.pose(contact);
        let (delta, layers) = match &self.drag {
            None => (Some(IVec3::ZERO), 1),
            Some(d) if !d.extending(tick) => (Some(IVec3::ZERO), d.layers),
            Some(d) => (d.delta, d.layers),
        };
        let selection = contact.and_then(|c| c.selection(cam, state.pose, delta, layers));
        let grid = match (self.placing_voxels(), contact, selection) {
            (true, Some(c), Some((_, cell))) => {
                let normal = IVec3::AXES[c.axis] * c.step[c.axis];
                mounting_face(normal).map(|(_, face)| PlacementGrid {
                    pose: state.pose,
                    cell,
                    face,
                })
            }
            _ => None,
        };
        Preview {
            area: selection.map(|(area, _)| area),
            grid,
            axis: contact.map(|c| c.axis),
            pose,
            symbol: Symbol::new(
                self.form.state(pose),
                MaterialId(MATERIALS[self.material].0.slot),
            ),
        }
    }
    pub fn release(
        &mut self,
        cam: &Camera,
        state: &SpatialSnapshot,
        tick: u64,
    ) -> Option<EditCommand> {
        self.drag.as_ref()?;
        let preview = self.preview(cam, state, tick);
        self.cancel();
        let r = preview.area.filter(|r| r.volume() <= MAX_CELLS)?;
        let action = if self.removing {
            Action::Dismantle
        } else {
            Action::Place
        };
        Some(EditCommand {
            target: state.id,
            action,
            material: preview.symbol,
            cells: r.cells().collect(),
        })
    }
}

fn pick(state: &SpatialSnapshot, origin: DVec3, dir: DVec3) -> Option<(IVec3, IVec3, DVec3)> {
    crate::logic::pick::brush_hit(state, origin, dir, REACH)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_preserves_material_shape_and_pose_but_excludes_scenery_paint() {
        let mut brush = Brush::default();
        for (m, _) in MATERIALS {
            for base in Face::ALL {
                for spin in Spin::ALL {
                    for form in Form::ALL {
                        let symbol =
                            Symbol::new(form.state(Orientation { base, spin }), MaterialId(m.slot));
                        brush.sample(Sample::from_symbol(symbol).unwrap());
                        assert_eq!(MATERIALS[brush.material].0.slot, symbol.material());
                        assert_eq!(brush.form.state(brush.pose(None)), symbol.state());
                        assert_eq!(brush.fixed_base.is_some(), form != Form::Cube);
                    }
                }
            }
        }
        for symbol in [Symbol::AIR, Symbol::cube(21), Symbol::cube(31)] {
            assert!(Sample::from_symbol(symbol).is_none());
        }
    }

    struct Fixture {
        world: LogicWorld,
        state: SpatialSnapshot,
    }

    impl Fixture {
        fn new(model: VoxelModel) -> Self {
            let mut world = LogicWorld::default();
            let id = world.spawn(model, Pose::IDENTITY).unwrap();
            let state = world.snapshot(id).unwrap();
            Self { world, state }
        }

        fn release(
            &mut self,
            brush: &mut Brush,
            camera: &Camera,
            tick: u64,
        ) -> Result<usize, String> {
            let Some(command) = brush.release(camera, &self.state, tick) else {
                return Ok(0);
            };
            self.world.advance_before(tick)?;
            let mut result = self.world.step([command])?;
            self.state = self.world.snapshot(self.state.id).unwrap();
            result.accepted.pop().unwrap()
        }

        fn advance(&mut self, tick: u64) -> Result<usize, String> {
            self.world.advance_before(tick)?;
            let result = self.world.step([])?;
            self.state = self.world.snapshot(self.state.id).unwrap();
            Ok(result.committed)
        }
    }

    fn aimed(eye: DVec3, target: DVec3) -> Camera {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = eye / 8.;
        camera.look_at(target / 8.);
        camera
    }

    fn point_at(brush: &mut Brush, state: &SpatialSnapshot, camera: &Camera) -> Preview {
        let hit = state.pick(camera.position, camera.forward(), 16.);
        brush.update_drag(camera, state, hit, HOLD);
        brush.preview(camera, state, HOLD)
    }

    #[test]
    fn build_item_survives_removal_and_tool_changes() {
        let mut b = Brush::default();
        b.wheel(-1);
        assert!(b.placing_voxels());
        b.item = BuildItem::Part;
        assert!(!b.editing_voxels());
        b.toggle_removal();
        assert!(b.editing_voxels() && !b.placing_voxels());
        b.toggle_removal();
        assert_eq!(b.item, BuildItem::Part);
        assert!(!b.editing_voxels());

        b.physical_tools = true;
        b.toggle_removal();
        for tool in [Tool::Gravity, Tool::Weld, Tool::Hand, Tool::Build] {
            b.wheel(1);
            assert_eq!(b.tool, tool);
            assert_eq!(b.item, BuildItem::Part);
            assert!(!b.removing);
        }
        b.toggle_removal();
        let symbol = Symbol::new(
            Form::Ramp.state(Orientation::default()),
            MaterialId(MATERIALS[1].0.slot),
        );
        b.sample(Sample::from_symbol(symbol).unwrap());
        assert!(b.placing_voxels());
        assert_eq!((b.material, b.form), (1, Form::Ramp));
    }

    #[test]
    fn thin_deck_edge_and_wall_top_keep_their_plane_without_changing_mounting_face() {
        for (max, eye, target, normal, delta, axis) in [
            (
                IVec3::new(4, 4, 0),
                DVec3::new(0.5, -8., 0.5),
                DVec3::new(0.5, 0., 0.5),
                IVec3::NEG_Y,
                IVec3::X * 3,
                2,
            ),
            (
                IVec3::new(4, 0, 4),
                DVec3::new(0.5, 0.5, 12.),
                DVec3::new(0.5, 0.5, 5.),
                IVec3::Z,
                IVec3::X * 3,
                1,
            ),
        ] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.fill(IVec3::ZERO, max, Symbol::cube(23)).unwrap();
            edit.publish();
            let state = Fixture::new(model).state;
            let start = aimed(eye, target);
            let end = aimed(eye, target + delta.as_dvec3());
            let cell = (target - normal.as_dvec3() * 0.5).floor().as_ivec3();
            for removing in [false, true] {
                let mut b = Brush {
                    tool: Tool::Build,
                    form: Form::Ramp,
                    removing,
                    ..Brush::default()
                };
                let anchor = if removing { cell } else { cell + normal };
                let hover = b.preview(&start, &state, 0);
                assert_eq!(hover.axis, Some(axis));
                assert_eq!(hover.pose.base, mounting_face(normal).unwrap().1);
                assert_eq!(hover.area.unwrap().lo, anchor);
                b.press(&start, &state, 0);
                let preview = point_at(&mut b, &state, &end);
                assert_eq!(preview.pose, hover.pose);
                assert_eq!(preview.axis, hover.axis);
                let expected = Region {
                    lo: anchor,
                    hi: anchor + delta,
                };
                assert_eq!(preview.area, Some(expected));
                let command = b.release(&end, &state, HOLD).unwrap();
                assert_eq!(command.cells, expected.cells().collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn line_can_become_a_wall_but_rectangle_or_wheel_locks_the_axis() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for cell in [
            IVec3::ZERO,
            IVec3::new(3, 0, 0),
            IVec3::new(3, 0, 3),
            IVec3::new(1, 3, 0),
        ] {
            edit.set(cell, Symbol::cube(23)).unwrap();
        }
        edit.publish();
        let state = Fixture::new(model).state;
        let eye = DVec3::new(0.5, -8., 6.);
        let start = aimed(eye, DVec3::new(0.5, 0.5, 1.));
        let row = aimed(eye, DVec3::new(3.5, 0.5, 1.));
        let wall = aimed(eye, DVec3::new(3.5, 0., 3.5));
        let floor = aimed(eye, DVec3::new(1.5, 3.5, 1.));
        for removing in [false, true] {
            let mut b = Brush {
                tool: Tool::Build,
                removing,
                ..Brush::default()
            };
            b.press(&start, &state, 0);
            let early = state.pick(floor.position, floor.forward(), 16.).unwrap();
            b.update_drag(&floor, &state, Some(early), HOLD - 1);
            assert_eq!(
                b.preview(&floor, &state, HOLD - 1).area.unwrap().volume(),
                1
            );
            let line = point_at(&mut b, &state, &row);
            assert_eq!(line.axis, Some(2));
            assert_eq!(line.area.unwrap().size(), IVec3::new(4, 1, 1));
            let rectangle = point_at(&mut b, &state, &wall);
            assert_eq!(rectangle.axis, Some(1));
            assert_eq!(rectangle.area.unwrap().size(), IVec3::new(4, 1, 4));
            assert_eq!(point_at(&mut b, &state, &floor).axis, Some(1));
            b.cancel();

            b.press(&start, &state, 0);
            let before_wheel = state.pick(wall.position, wall.forward(), 16.).unwrap();
            b.update_drag(&wall, &state, Some(before_wheel), HOLD - 1);
            b.wheel(2);
            let extended = point_at(&mut b, &state, &row);
            assert_eq!(extended.axis, Some(2));
            assert_eq!(extended.area.unwrap().size(), IVec3::new(4, 1, 3));
            b.cancel();

            b.press(&start, &state, 0);
            point_at(&mut b, &state, &row);
            b.wheel(2);
            let extended = point_at(&mut b, &state, &floor);
            assert_eq!(extended.axis, Some(2));
            assert_eq!(extended.area.unwrap().size(), IVec3::new(2, 4, 3));
            assert_eq!(point_at(&mut b, &state, &wall).axis, Some(2));
            b.cycle_plane();
            let switched = point_at(&mut b, &state, &wall);
            assert_eq!(switched.axis, Some(1));
            assert_eq!(switched.area.unwrap().size(), IVec3::new(4, 3, 4));
            assert_eq!(switched.pose, line.pose);
            b.cycle_plane();
            let horizontal = point_at(&mut b, &state, &floor);
            assert_eq!(horizontal.axis, Some(2));
            assert_eq!(horizontal.area.unwrap().size(), IVec3::new(2, 4, 3));
            let command = b.release(&floor, &state, HOLD).unwrap();
            assert_eq!(
                command.cells,
                horizontal.area.unwrap().cells().collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn fixed_wall_ignores_a_distant_deck_behind_the_drag() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(IVec3::new(-7, 1, 0), IVec3::new(5, 8, 0), Symbol::cube(23))
            .unwrap();
        edit.fill(
            IVec3::new(8, 59, -1),
            IVec3::new(12, 64, -1),
            Symbol::cube(23),
        )
        .unwrap();
        edit.publish();
        let state = Fixture::new(model).state;
        let eye = DVec3::new(2.4, -30., 12.96);
        let start = aimed(eye, DVec3::new(-6.5, 8.5, 1.));
        let wall = aimed(eye, DVec3::new(5.5, 8.5, 7.5));
        let mut b = Brush {
            tool: Tool::Build,
            plane: Plane::Wall,
            ..Brush::default()
        };
        b.press(&start, &state, 0);
        let background = state.pick(wall.position, wall.forward(), 16.).unwrap();
        assert_eq!(
            background.target,
            HitTarget::Voxel {
                cell: IVec3::new(9, 61, -1),
                normal: IVec3::Z
            }
        );
        let visible = point_at(&mut b, &state, &wall);
        let expected = Region {
            lo: IVec3::new(-7, 8, 1),
            hi: IVec3::new(5, 8, 7),
        };
        assert_eq!(visible.axis, Some(1));
        assert_eq!(visible.area, Some(expected));
        assert_eq!(
            b.release(&wall, &state, HOLD).unwrap().cells,
            expected.cells().collect::<Vec<_>>()
        );
    }

    #[test]
    fn fixing_an_inferred_wall_in_air_keeps_the_visible_projection() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for cell in [IVec3::ZERO, IVec3::new(0, 3, 3)] {
            edit.set(cell, Symbol::cube(23)).unwrap();
        }
        edit.publish();
        let state = Fixture::new(model).state;
        let eye = DVec3::new(2.5, -8., 6.);
        let start = aimed(eye, DVec3::new(0.5, 0.5, 1.));
        let wall = aimed(eye, DVec3::new(0.5, 3., 3.5));
        let air = aimed(eye, DVec3::new(0.5, 5.5, 8.5));
        let mut b = Brush {
            tool: Tool::Build,
            ..Brush::default()
        };
        b.press(&start, &state, 0);
        assert_eq!(point_at(&mut b, &state, &wall).axis, Some(0));
        let before = point_at(&mut b, &state, &air);
        assert_eq!(before.area.unwrap().size(), IVec3::new(1, 6, 8));
        b.cycle_plane();
        let after = point_at(&mut b, &state, &air);
        assert_eq!(b.plane, Plane::Wall);
        assert_eq!(after.axis, before.axis);
        assert_eq!(after.area, before.area);
        assert_eq!(after.grid, before.grid);
    }

    #[test]
    fn dragging_into_air_can_raise_a_wall_but_never_overrides_fixed_floor() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::cube(23)).unwrap();
        edit.publish();
        let state = Fixture::new(model).state;
        let eye = DVec3::new(0.5, -8., 6.);
        let start = aimed(eye, DVec3::new(0.5, 0.5, 1.));
        let sky = aimed(eye, DVec3::new(3.5, 0.5, 7.5));
        let mut b = Brush {
            tool: Tool::Build,
            ..Brush::default()
        };
        b.press(&start, &state, 0);
        let wall = point_at(&mut b, &state, &sky);
        assert_eq!(wall.axis, Some(1));
        assert_eq!(wall.area.unwrap().size(), IVec3::new(4, 1, 7));
        b.cycle_plane();
        b.cycle_plane();
        let floor = point_at(&mut b, &state, &sky);
        assert_eq!(floor.axis, Some(2));
        assert_eq!(floor.area, None);
        assert!(b.release(&sky, &state, HOLD).is_none());
    }

    #[test]
    fn dragging_across_another_island_keeps_the_pressed_parent() {
        let mut world = LogicWorld::default();
        for x in [0., 1.] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(IVec3::ZERO, Symbol::cube(31)).unwrap();
            edit.publish();
            world
                .spawn(
                    model,
                    Pose {
                        translation: DVec3::X * x,
                        ..Pose::IDENTITY
                    },
                )
                .unwrap();
        }
        let states = world.snapshots();
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(0.0625, -2., 0.0625);
        camera.look_at(camera.position + DVec3::Y);
        let mut placement = Brush {
            tool: Tool::Build,
            ..Brush::default()
        };
        placement.press(&camera, &states[0], 0);
        let mut brush = Brush {
            tool: Tool::Build,
            removing: true,
            ..Brush::default()
        };
        brush.press(&camera, &states[0], 0);
        camera.position += DVec3::X;
        let (under_cursor, _) =
            crate::logic::pick::pick_scene(&states, camera.position, camera.forward(), 16.)
                .unwrap();
        assert_eq!(under_cursor.id, states[1].id);
        placement.update_drag(&camera, &states[0], None, HOLD);
        brush.update_drag(&camera, &states[0], None, HOLD);
        assert!(
            placement
                .preview(&camera, under_cursor, HOLD)
                .grid
                .is_none()
        );
        assert_eq!(
            placement.preview(&camera, &states[0], HOLD).grid,
            Some(PlacementGrid {
                pose: states[0].pose,
                cell: IVec3::new(8, -1, 0),
                face: Face::PosY,
            })
        );
        assert_eq!(brush.owner(), Some(states[0].id));
        assert!(brush.preview(&camera, under_cursor, HOLD).area.is_none());
        let cmd = brush.release(&camera, &states[0], HOLD).unwrap();
        assert_eq!(cmd.target, states[0].id);
        assert!(cmd.cells.contains(&IVec3::ZERO) && cmd.cells.contains(&(IVec3::X * 8)));
        assert!(brush.owner().is_none());
        world.step([cmd]).unwrap();
        world
            .advance_before(1 + Action::Dismantle.duration())
            .unwrap();
        let after = world.snapshots();
        assert!(after[0].voxels.symbol_at(IVec3::ZERO).is_air());
        assert_eq!(after[1].structure_revision, states[1].structure_revision);
        assert_eq!(after[1].voxels.symbol_at(IVec3::ZERO), Symbol::cube(31));
    }

    #[test]
    fn brush_on_rotated_parent_respects_part_pickup_but_not_empty_extent() {
        use crate::{
            logic::StructureCommand,
            part::{CellBox, MeterBox, PartDefinition, PartDefinitions, Placement},
        };
        let pose = Pose {
            translation: DVec3::new(9., -13., 7.),
            rotation: glam::DQuat::from_rotation_z(0.83),
        };
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        let rear = IVec3::Y * 2;
        edit.set(rear, Symbol::cube(31)).unwrap();
        edit.set(rear + IVec3::X, Symbol::cube(31)).unwrap();
        edit.publish();
        static DEFS: std::sync::LazyLock<PartDefinitions> = std::sync::LazyLock::new(|| {
            let definition = PartDefinition::new(
                IVec3::new(2, 1, 1),
                IVec3::ZERO,
                vec![CellBox {
                    min: IVec3::ZERO,
                    max: IVec3::ONE,
                }],
                vec![MeterBox {
                    min: DVec3::ZERO,
                    max: DVec3::splat(0.125),
                }],
                None,
            )
            .unwrap();
            PartDefinitions::fixture([("test:part/post", definition)]).unwrap()
        });
        let mut world = LogicWorld::with_definitions(&DEFS);
        let target = world.spawn(model, pose).unwrap();
        let kind = DEFS.get("test:part/post").unwrap();
        let cmd = StructureCommand {
            target,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install: vec![Placement::new(kind, IVec3::ZERO, Orientation::default())],
        };
        assert!(world.step_commands([cmd.into()]).unwrap().accepted[0].is_ok());
        world.advance_before(31).unwrap();
        let state = world.snapshot(target).unwrap();
        let mut camera = Camera::new(pose.translation);
        let mut brush = Brush {
            tool: Tool::Build,
            item: BuildItem::Part,
            removing: true,
            ..Brush::default()
        };
        for x in [0.0625, 0.1875] {
            camera.position = pose.translation + pose.rotation * DVec3::new(x, -1., 0.0625);
            camera.look_at(camera.position + pose.rotation * DVec3::Y);
            let preview = brush.preview(&camera, &state, state.tick);
            brush.press(&camera, &state, state.tick);
            let command = brush.release(&camera, &state, state.tick);
            if x < 0.125 {
                assert!(preview.area.is_none() && command.is_none());
            } else {
                assert_eq!(preview.area.unwrap().lo, rear + IVec3::X);
                assert_eq!(command.unwrap().cells, [rear + IVec3::X]);
            }
        }
    }

    #[test]
    fn orientation_keys_reach_all_solid_states_without_changing_tools() {
        let camera = Camera::new(DVec3::ZERO);
        let snapshot = Fixture::new(VoxelModel::empty()).state;
        let preview = |brush: &Brush| brush.preview(&camera, &snapshot, 0);
        let mut reached = std::collections::BTreeSet::new();
        for form in Form::ALL {
            let mut brush = Brush {
                tool: Tool::Build,
                form,
                ..Brush::default()
            };
            let first = preview(&brush).symbol;
            assert!(!brush.orientation_key(KeyCode::KeyF, true, &camera, &snapshot));
            if form == Form::Cube {
                for key in [KeyCode::KeyR, KeyCode::KeyX] {
                    assert!(brush.orientation_key(key, true, &camera, &snapshot));
                    assert_eq!(preview(&brush).pose, Orientation::default());
                    assert_eq!(preview(&brush).symbol, first);
                }
                assert!(first.state().orientation().is_none());
                assert!(reached.insert(first.state().as_u8()));
                continue;
            }
            let mut faces = Vec::new();
            for _ in Face::ALL {
                let pose = preview(&brush).pose;
                assert!(!faces.contains(&pose.base));
                faces.push(pose.base);
                for _ in Spin::ALL {
                    let current = preview(&brush);
                    let state = current.symbol.state();
                    assert_eq!(state.orientation(), Some(current.pose));
                    assert!(reached.insert(state.as_u8()));
                    assert!(brush.orientation_key(KeyCode::KeyR, true, &camera, &snapshot));
                    assert_eq!(preview(&brush).pose.base, pose.base);
                }
                assert_eq!(preview(&brush).pose, pose);
                assert!(brush.orientation_key(KeyCode::KeyX, true, &camera, &snapshot));
                assert_eq!(preview(&brush).pose.spin, pose.spin);
            }
            assert_eq!(preview(&brush).symbol, first);
        }
        assert!(reached.into_iter().eq(1..voxel::STATE_COUNT as u8));
        for (tool, item, removing, enabled) in [
            (Tool::Hand, BuildItem::Voxel, false, true),
            (Tool::Build, BuildItem::Part, false, true),
            (Tool::Build, BuildItem::Voxel, true, true),
            (Tool::Build, BuildItem::Voxel, false, false),
        ] {
            let mut brush = Brush {
                tool,
                item,
                removing,
                form: Form::Ramp,
                ..Brush::default()
            };
            for key in [KeyCode::KeyR, KeyCode::KeyX, KeyCode::KeyG] {
                assert!(!brush.orientation_key(key, enabled, &camera, &snapshot));
            }
            assert_eq!(preview(&brush).pose, Orientation::default());
        }
    }

    #[test]
    fn world_ray_clips_all_poses_and_selects_the_logical_neighbour() {
        let cell = IVec3::new(-3, 2, -5);
        let center = cell.as_dvec3() + DVec3::splat(0.5);
        for form in [Form::Ramp, Form::Outer, Form::Inner] {
            for base in Face::ALL {
                for spin in Spin::ALL {
                    let pose = Orientation { base, spin };
                    let state = form.state(pose);
                    let [x, y, z] = pose.axes().map(|a| DVec3::from_array(a.map(f64::from)));
                    let world = |a, b, c| center + x * (a - 0.5) + y * (b - 0.5) + z * (c - 0.5);
                    let mut model = VoxelModel::empty();
                    let mut edit = model.begin_edit();
                    edit.set(cell, Symbol::new(state, MaterialId(22))).unwrap();
                    edit.publish();
                    let snapshot = Fixture::new(model).state;
                    let points: &[(f64, f64, f64)] = match form {
                        Form::Ramp => &[(0.625, 0.25, 0.375)],
                        Form::Outer => &[(0.625, 0.25, 0.375), (0.25, 0.625, 0.375)],
                        Form::Inner => &[(0.625, 0.25, 0.75), (0.25, 0.625, 0.75)],
                        _ => unreachable!(),
                    };
                    for &(a, b, height) in points {
                        let hit = pick(&snapshot, world(a, b, 2.), -z).unwrap();
                        assert_eq!((hit.0, hit.1), (cell, z.as_ivec3()), "{form:?} {pose:?}");
                        assert!(hit.2.distance(world(a, b, height)) < 1e-8);
                        let hit = pick(&snapshot, world(a, b, -1.), z).unwrap();
                        assert_eq!((hit.0, hit.1), (cell, -z.as_ivec3()));
                        assert!(hit.2.distance(world(a, b, 0.)) < 1e-8);
                    }
                }
            }
        }
    }

    #[test]
    fn coincident_wedges_keep_distinct_placement_directions() {
        let states: Vec<_> = Face::ALL
            .into_iter()
            .flat_map(|base| {
                Spin::ALL.map(move |spin| Form::Ramp.state(Orientation { base, spin }))
            })
            .filter(|s| s.geometry() == Shape::RampUpXPos)
            .collect();
        assert_eq!(states.len(), 2);
        let mut hits = Vec::new();
        for state in states {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(IVec3::ZERO, Symbol::new(state, MaterialId(22)))
                .unwrap();
            edit.publish();
            let origin = DVec3::new(0.375, 0.5, 2.);
            let snapshot = Fixture::new(model).state;
            let hit = pick(&snapshot, origin, -DVec3::Z).unwrap();
            hits.push(hit);
            let mut camera = Camera::new(DVec3::ZERO);
            camera.position = origin / 8.;
            camera.look_at(hit.2 / 8.);
            let mut brush = Brush {
                tool: Tool::Build,
                form: Form::Inner,
                ..Brush::default()
            };
            brush.press(&camera, &snapshot, 0);
            brush.wheel(1);
            let preview = brush.preview(&camera, &snapshot, HOLD);
            assert_eq!(preview.pose.base, state.orientation().unwrap().base);
            let grid = preview.grid.unwrap();
            assert_eq!((grid.cell, grid.face), (hit.1, preview.pose.base));
            assert_eq!(
                preview.area.unwrap(),
                Region {
                    lo: hit.1,
                    hi: hit.1 * 2
                }
            );
        }
        assert_eq!(hits[0].2, hits[1].2);
        assert!(hits.iter().any(|hit| hit.1 == IVec3::X));
        assert!(hits.iter().any(|hit| hit.1 == IVec3::Z));
    }

    #[test]
    fn all_six_faces_build_outwards_and_dismantle_inwards() {
        let cell = IVec3::new(-5, -12, -22);
        for (normal, base, axis) in [
            (IVec3::Z, Face::NegZ, 2),
            (IVec3::NEG_Z, Face::PosZ, 2),
            (IVec3::X, Face::NegX, 0),
            (IVec3::NEG_X, Face::PosX, 0),
            (IVec3::Y, Face::NegY, 1),
            (IVec3::NEG_Y, Face::PosY, 1),
        ] {
            let mut across = IVec3::ZERO;
            across[(axis + 1) % 3] = 2;
            across[(axis + 2) % 3] = -3;
            let opposite = cell + across - normal * 3;
            let hit = cell.as_dvec3() + (IVec3::ONE + normal).as_dvec3() * 0.5;
            for removing in [false, true] {
                let mut model = VoxelModel::empty();
                let mut edit = model.begin_edit();
                edit.fill(cell.min(opposite), cell.max(opposite), Symbol::cube(23))
                    .unwrap();
                edit.publish();
                let mut fixture = Fixture::new(model);
                let mut camera = Camera::new(DVec3::ZERO);
                camera.position = (hit + normal.as_dvec3() * 12.) / 8.;
                camera.look_at(hit / 8.);
                let mut brush = Brush {
                    tool: Tool::Build,
                    removing,
                    form: Form::Ramp,
                    spin: Spin::Deg90,
                    ..Brush::default()
                };
                let (start, step) = if !removing {
                    (cell + normal, normal)
                } else {
                    (cell, -normal)
                };
                let hover = brush.preview(&camera, &fixture.state, 0);
                assert_eq!(hover.axis, Some(axis));
                let grid = |cell| {
                    (!removing).then_some(PlacementGrid {
                        pose: fixture.state.pose,
                        cell,
                        face: base,
                    })
                };
                assert_eq!(hover.grid, grid(start));
                assert_eq!(
                    hover.pose,
                    Orientation {
                        base,
                        spin: Spin::Deg90
                    }
                );
                assert_eq!(
                    hover.area,
                    Some(Region {
                        lo: start,
                        hi: start
                    })
                );
                brush.press(&camera, &fixture.state, 0);
                brush.wheel(3);
                brush.wheel(-1);
                camera.look_at((hit + across.as_dvec3()) / 8.);
                let end = start + across + step * 2;
                let preview = brush.preview(&camera, &fixture.state, HOLD);
                assert_eq!(preview.grid, grid(start + across));
                let area = preview.area.unwrap();
                assert_eq!(
                    area,
                    Region {
                        lo: start.min(end),
                        hi: start.max(end)
                    }
                );
                assert_eq!(preview.symbol, hover.symbol);
                assert_eq!(brush.tool, Tool::Build);
                assert_eq!(brush.removing, removing);
                assert_eq!(fixture.release(&mut brush, &camera, HOLD).unwrap(), 36);
                assert_eq!(fixture.advance(HOLD + 30).unwrap(), 36);
                for p in area.cells() {
                    let actual = fixture.state.voxels.symbol_at(p);
                    if !removing {
                        assert_eq!(actual, hover.symbol);
                    } else {
                        assert!(actual.is_air());
                    }
                }
                assert_eq!(fixture.state.voxels.symbol_at(opposite), Symbol::cube(23));
            }
        }
    }

    #[test]
    fn quick_wheel_keeps_the_pressed_face_and_never_crosses_the_first_layer() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::cube(21)).unwrap();
        edit.publish();
        let mut fixture = Fixture::new(model);
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(0.5, -5., 4.) / 8.;
        let mut b = Brush {
            form: Form::Ramp,
            tool: Tool::Build,
            ..Brush::default()
        };
        camera.look_at(DVec3::new(0.5, 0.5, 1.) / 8.);
        assert_eq!(b.preview(&camera, &fixture.state, 0).pose.base, Face::NegZ);
        assert!(b.orientation_key(KeyCode::KeyR, true, &camera, &fixture.state));
        camera.look_at(DVec3::new(0.5, 0., 0.5) / 8.);
        let side = b.preview(&camera, &fixture.state, 0);
        assert_eq!(
            side.pose,
            Orientation {
                base: Face::PosY,
                spin: Spin::Deg90
            }
        );
        assert!(b.orientation_key(KeyCode::KeyX, true, &camera, &fixture.state));
        assert_eq!(b.fixed_base, Some(side.pose.cycle_base().base));
        b.press(&camera, &fixture.state, 1);
        camera.look_at(DVec3::new(0.5, 0.5, 1.) / 8.);
        assert_eq!(
            b.preview(&camera, &fixture.state, 2).pose,
            side.pose.cycle_base()
        );
        assert!(b.orientation_key(KeyCode::KeyG, true, &camera, &fixture.state));
        b.wheel(-2);
        assert_eq!(b.preview(&camera, &fixture.state, 2).area, side.area);
        b.wheel(100);
        assert_eq!(
            b.preview(&camera, &fixture.state, 2).area.unwrap().size(),
            IVec3::new(1, 64, 1)
        );
        b.wheel(-61);
        let preview = b.preview(&camera, &fixture.state, 2);
        assert_eq!(preview.symbol, side.symbol);
        assert_eq!(
            preview.area.unwrap(),
            Region {
                lo: IVec3::NEG_Y * 3,
                hi: IVec3::NEG_Y
            }
        );
        assert_eq!(fixture.release(&mut b, &camera, 2).unwrap(), 3);
        assert_eq!(b.preview(&camera, &fixture.state, 3).pose.base, Face::NegZ);
        assert_eq!(fixture.advance(32).unwrap(), 3);
        assert!(
            preview
                .area
                .unwrap()
                .cells()
                .all(|cell| fixture.state.voxels.symbol_at(cell) == side.symbol)
        );
    }

    #[test]
    fn invalid_demolition_never_falls_back_to_the_pressed_cell() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::cube(21)).unwrap();
        edit.publish();
        let mut fixture = Fixture::new(model);
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(0.5, -8., 0.5) / 8.;
        let aim = |x, y, z| DVec3::new(x, y, z) / 8.;
        let mut brush = Brush {
            tool: Tool::Build,
            removing: true,
            ..Brush::default()
        };
        for (target, oversized) in [(aim(0.5, -9., 0.5), false), (aim(32.5, 0., 15.5), true)] {
            camera.look_at(aim(0.5, 0., 0.5));
            brush.press(&camera, &fixture.state, 0);
            brush.wheel(63);
            camera.look_at(target);
            let area = brush.preview(&camera, &fixture.state, HOLD).area;
            assert_eq!(area.map(Region::volume), oversized.then_some(33 * 64 * 16));
            assert_eq!(fixture.release(&mut brush, &camera, HOLD).unwrap(), 0);
            assert_eq!(fixture.state.active().count(), 0);
            assert!(!brush.dragging());
        }

        camera.look_at(aim(0.5, 0., 0.5));
        brush.press(&camera, &fixture.state, HOLD);
        brush.wheel(63);
        camera.look_at(aim(32.5, 0., 15.5));
        let volume = |b: &Brush| {
            b.preview(&camera, &fixture.state, 2 * HOLD)
                .area
                .unwrap()
                .volume()
        };
        assert!(volume(&brush) > MAX_CELLS);
        brush.wheel(-2);
        assert!(volume(&brush) <= MAX_CELLS);
        assert_eq!(fixture.release(&mut brush, &camera, 2 * HOLD).unwrap(), 1);
    }

    #[test]
    fn changing_pose_in_a_held_drag_commits_the_visible_state() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(
            IVec3::new(-4, -4, -1),
            IVec3::new(4, 4, -1),
            Symbol::cube(23),
        )
        .unwrap();
        edit.publish();
        let mut fixture = Fixture::new(model);
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(0.05, -2., 1.);
        camera.look_at(DVec3::new(0.5, 0.5, 0.) / 8.);
        let mut brush = Brush {
            form: Form::Outer,
            tool: Tool::Build,
            ..Brush::default()
        };
        brush.press(&camera, &fixture.state, 0);
        camera.look_at(DVec3::new(2.5, 3.5, 0.) / 8.);
        let before = brush.preview(&camera, &fixture.state, HOLD);
        assert!(brush.orientation_key(KeyCode::KeyR, true, &camera, &fixture.state));
        assert_eq!(brush.spin, Spin::Deg90);
        assert!(brush.orientation_key(KeyCode::KeyX, true, &camera, &fixture.state));
        assert!(brush.dragging());
        let after = brush.preview(&camera, &fixture.state, HOLD);
        assert_eq!(after.pose.spin, Spin::Deg90);
        assert_ne!(after.pose.base, Face::NegZ);
        assert_eq!(before.area, after.area);
        assert_ne!(before.symbol, after.symbol);
        assert_eq!(fixture.release(&mut brush, &camera, HOLD).unwrap(), 12);
        assert_eq!(fixture.advance(HOLD + 30).unwrap(), 12);
        assert!(
            after
                .area
                .unwrap()
                .cells()
                .all(|cell| fixture.state.voxels.symbol_at(cell) == after.symbol)
        );
    }

    #[test]
    fn wedge_air_and_negative_coordinates() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(
            IVec3::NEG_X,
            Symbol::new(voxel::Ramp::builder().build().id(), MaterialId(22)),
        )
        .unwrap();
        edit.set(IVec3::new(-1, 2, 0), Symbol::cube(22)).unwrap();
        edit.publish();
        let origin = DVec3::new(-0.1, -1., 0.8);
        let snapshot = Fixture::new(model).state;
        assert_eq!(pick(&snapshot, origin, DVec3::Y).unwrap().0.y, 2);
        let hit = pick(&snapshot, DVec3::new(-0.1, 0.5, 2.), -DVec3::Z).unwrap();
        assert_eq!((hit.0, hit.1), (IVec3::NEG_X, IVec3::Z));
        assert!((hit.2.z - 0.1).abs() < 1e-8);
    }
    #[test]
    fn side_contact_stays_single_without_motion_and_removal_is_delayed() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        let cell = IVec3::new(-1, -1, -1);
        edit.set(cell, Symbol::cube(21)).unwrap();
        edit.publish();
        let mut a = Fixture::new(model);
        let mut cam = Camera::new(DVec3::ZERO);
        cam.position = DVec3::new(-0.06, -1., -0.03);
        cam.look_at((cell.as_dvec3() + DVec3::splat(0.5)) / 8.);
        let mut b = Brush::default();
        b.wheel(1);
        b.press(&cam, &a.state, 1);
        let rect = b.preview(&cam, &a.state, 15).area.unwrap();
        assert_eq!((rect.lo, rect.hi), (cell - IVec3::Y, cell - IVec3::Y));
        b.toggle_removal();
        assert!(!b.dragging());
        assert!(b.release(&cam, &a.state, 15).is_none());
        b.press(&cam, &a.state, 16);
        assert_eq!(a.release(&mut b, &cam, 17).unwrap(), 1);
        assert_eq!(a.advance(46).unwrap(), 0);
        assert!(!a.state.voxels.symbol_at(cell).is_air());
        assert_eq!(a.advance(47).unwrap(), 1);
        assert!(a.state.voxels.symbol_at(cell).is_air());
        b.wheel(1);
        assert_eq!(b.tool, Tool::Hand);
        b.wheel(1);
        assert!(b.placing_voxels());
    }

    #[test]
    fn press_anchor_drag_planes_and_commit() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(
            IVec3::new(-12, -12, -1),
            IVec3::new(12, 12, -1),
            Symbol::cube(23),
        )
        .unwrap();
        edit.publish();
        let mut a = Fixture::new(model);
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(0.05, -2., 1.);
        let aim = |x, y, z| DVec3::new(x, y, z) / 8.;
        let mut b = Brush::default();
        camera.look_at(aim(0.5, 0.5, 0.));
        assert!(b.preview(&camera, &a.state, 0).area.is_none());
        b.wheel(1);
        b.press(&camera, &a.state, 0);
        camera.look_at(aim(3.5, 2.5, 0.));
        assert_eq!(b.preview(&camera, &a.state, 11).area.unwrap().volume(), 1);
        assert_eq!(
            b.preview(&camera, &a.state, 12).area.unwrap().size(),
            IVec3::new(4, 3, 1)
        );
        assert_eq!(a.release(&mut b, &camera, 13).unwrap(), 12);
        assert_eq!(a.advance(42).unwrap(), 0);
        assert_eq!(a.advance(43).unwrap(), 12);
        b.cycle_plane();
        let hit = a
            .state
            .pick(camera.position, camera.forward(), 16.)
            .unwrap();
        assert_eq!(
            hit.target,
            HitTarget::Voxel {
                cell: IVec3::new(3, 0, 0),
                normal: IVec3::Z
            }
        );
        b.press(&camera, &a.state, 44);
        assert_eq!(
            b.preview(&camera, &a.state, 44).area.unwrap().lo,
            IVec3::new(3, 0, 1)
        );
        camera.look_at(aim(6.5, 2.5, 5.));
        let hit = a.state.pick(camera.position, camera.forward(), 16.);
        b.update_drag(&camera, &a.state, hit, 60);
        let preview = b.preview(&camera, &a.state, 60);
        let wall = preview.area.unwrap().size();
        assert!(wall.z > 1 && wall.y == 1);
        assert_eq!(preview.grid.unwrap().face, Face::PosY);
        b.wheel(3);
        assert_eq!(b.preview(&camera, &a.state, 60).grid, preview.grid);
        assert_eq!(
            b.preview(&camera, &a.state, 60).area.unwrap().size(),
            wall + IVec3::Y * 3
        );
        b.cycle_plane();
        assert!(b.dragging());
        assert_eq!(b.owner(), Some(a.state.id));
        camera.look_at(aim(-3.5, 2.5, 0.));
        let hit = a.state.pick(camera.position, camera.forward(), 16.);
        b.update_drag(&camera, &a.state, hit, 61);
        let floor = b.preview(&camera, &a.state, 61);
        assert_eq!(floor.axis, Some(2));
        assert_eq!(
            floor.area,
            Some(Region {
                lo: IVec3::new(-4, 0, 1),
                hi: IVec3::new(3, 0, 4)
            })
        );
        b.cancel();
        b.press(&camera, &a.state, 61);
        b.wheel(4);
        assert_eq!(b.preview(&camera, &a.state, 75).area.unwrap().size().z, 5);
        b.cancel();
        assert_eq!(a.release(&mut b, &camera, 76).unwrap(), 0);
        b.cycle_plane();
        assert_eq!(b.plane, Plane::Auto);
    }
}

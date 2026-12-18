use super::*;

const REACH: f64 = 128.; // 16 metres, in local voxels
pub(super) const HOLD: u64 = 12;
pub(super) const MAX_CELLS: i32 = 32768;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub(super) enum Tool {
    #[default]
    Hand,
    Place,
    Remove,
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
    anchor: IVec3,
    base: Face,
    axis: usize,
    step: i32,
    plane: f64,
    bias: DVec3,
}

impl Contact {
    fn region(self, cam: &Camera, extend: bool, layers: i32) -> Option<Region> {
        let mut end = self.anchor;
        let axis = self.axis;
        if extend {
            let origin = cam.position * 8.;
            let dir = cam.forward();
            let distance = self.plane - origin[axis];
            // A ray lying in a slope's logical grid plane has no unique endpoint.
            if dir[axis].abs() > 1e-12 {
                let t = distance / dir[axis];
                if !(0.0..=REACH * 2.).contains(&t) {
                    return None;
                }
                end = (origin + dir * t + self.bias).floor().as_ivec3();
            } else if distance.abs() > 1e-8 {
                return None;
            }
        }
        end[axis] = self.anchor[axis] + self.step * (layers - 1);
        if (end - self.anchor).abs().max_element() >= 128 {
            return None;
        }
        Some(Region {
            lo: self.anchor.min(end),
            hi: self.anchor.max(end),
        })
    }
}

struct Drag {
    contact: Contact,
    start: u64,
    layers: i32,
}

#[derive(Clone, Copy)]
pub(super) struct Preview {
    pub area: Option<Region>,
    pub axis: Option<usize>,
    pub pose: Orientation,
    pub symbol: Symbol,
}

#[derive(Default)]
pub(super) struct Brush {
    pub tool: Tool,
    pub plane: Plane,
    pub material: usize,
    pub form: Form,
    pub fixed_base: Option<Face>,
    spin: Spin,
    drag: Option<Drag>,
}

impl Brush {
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
        model: &ModelVersion,
    ) -> bool {
        if self.tool != Tool::Place || !enabled {
            return false;
        }
        match key {
            KeyCode::KeyR if self.form != Form::Cube => self.spin = self.pose(None).rotate().spin,
            KeyCode::KeyF if self.form != Form::Cube => {
                let pose = self.pose(self.contact(cam, model));
                self.fixed_base = Some(pose.cycle_base().base);
            }
            KeyCode::KeyG => self.fixed_base = None,
            KeyCode::KeyR | KeyCode::KeyF => {}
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
    pub fn cycle_plane(&mut self) {
        self.cancel();
        self.plane = match self.plane {
            Plane::Auto => Plane::Wall,
            Plane::Wall => Plane::Floor,
            Plane::Floor => Plane::Auto,
        };
    }
    pub fn wheel(&mut self, step: i32) {
        if let Some(d) = &mut self.drag {
            d.layers = d.layers.saturating_add(step).clamp(1, 64);
            return;
        }
        self.tool = [Tool::Hand, Tool::Place, Tool::Remove]
            [(self.tool as i32 + step).rem_euclid(3) as usize];
    }
    fn contact(&self, cam: &Camera, model: &ModelVersion) -> Option<Contact> {
        if let Some(drag) = &self.drag {
            return Some(drag.contact);
        }
        if self.tool == Tool::Hand {
            return None;
        }
        let origin = cam.position * 8.;
        let dir = cam.forward();
        let (cell, normal, hit) = pick(model, origin, dir)?;
        let (face_axis, base) = match normal.to_array() {
            [1, 0, 0] => (0, Face::NegX),
            [-1, 0, 0] => (0, Face::PosX),
            [0, 1, 0] => (1, Face::NegY),
            [0, -1, 0] => (1, Face::PosY),
            [0, 0, 1] => (2, Face::NegZ),
            [0, 0, -1] => (2, Face::PosZ),
            _ => unreachable!("pick always returns a signed grid axis"),
        };
        let axis = match self.plane {
            Plane::Floor => 2,
            Plane::Wall if face_axis == 2 => usize::from(dir.y.abs() > dir.x.abs()),
            _ => face_axis,
        };
        let outward = if axis == face_axis {
            normal[axis]
        } else if dir[axis] > 0. {
            -1
        } else {
            1
        };
        let (anchor, step) = if self.tool == Tool::Place {
            (cell + normal, outward)
        } else {
            (cell, -outward)
        };
        // Use the actual point of contact, not the centre of the adjacent cell.
        // This keeps the selection stable at grazing angles and negative coordinates.
        Some(Contact {
            anchor,
            base,
            axis,
            step,
            plane: hit[axis],
            // Exact boundary hits must quantise to the pressed cell on both
            // sides of a face. Do not shift the grid during the rest of a drag.
            bias: (anchor.as_dvec3() + DVec3::splat(0.5) - hit) * 1e-7,
        })
    }
    pub fn press(&mut self, cam: &Camera, model: &ModelVersion, tick: u64) {
        self.drag = self.contact(cam, model).map(|contact| Drag {
            contact,
            start: tick,
            layers: 1,
        });
    }
    pub fn preview(&self, cam: &Camera, model: &ModelVersion, tick: u64) -> Preview {
        let contact = self.contact(cam, model);
        let pose = self.pose(contact);
        let (extend, layers) = self
            .drag
            .as_ref()
            .map_or((false, 1), |d| (tick >= d.start + HOLD, d.layers));
        Preview {
            area: contact.and_then(|c| c.region(cam, extend, layers)),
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
        let preview = self.preview(cam, &state.voxels, tick);
        self.cancel();
        let r = preview.area.filter(|r| r.volume() <= MAX_CELLS)?;
        let action = match self.tool {
            Tool::Hand => return None,
            Tool::Place => Action::Place,
            Tool::Remove => Action::Dismantle,
        };
        Some(EditCommand {
            target: state.id,
            action,
            material: preview.symbol,
            cells: r.cells().collect(),
        })
    }
}

// Clip the DDA interval to z <= 1-x (and/or 1-y) in the canonical low-side
// coordinates. The inner corner is a union, not an intersection of half spaces.
fn axis(v: [i8; 3]) -> IVec3 {
    IVec3::from_array(v.map(i32::from))
}

fn surface(state: StateId, p: DVec3, v: DVec3, lo: f64, hi: f64) -> Option<(f64, IVec3)> {
    let shape = state.geometry();
    let kind = voxel::geometry_kind(shape);
    match kind {
        ShapeKind::Air => return None,
        ShapeKind::Cube => return Some((lo, IVec3::ZERO)),
        _ => {}
    }
    let [x, y, z] = voxel::geometry_frame(shape)
        .axes()
        .map(|a| axis(a).as_dvec3());
    let center = p - DVec3::splat(0.5);
    let clip = |n: DVec3, mut range: (f64, f64)| {
        let k = n.dot(v);
        let d = -n.dot(center);
        if k.abs() < 1e-12 {
            if d < 0. {
                return None;
            }
        } else if k < 0. {
            range.0 = range.0.max(d / k);
        } else {
            range.1 = range.1.min(d / k);
        }
        (range.0 < range.1 - 1e-10).then_some(range)
    };
    let range = (lo, hi);
    let (t, _) = match kind {
        ShapeKind::Ramp => clip(z + x, range)?,
        ShapeKind::OuterCorner => clip(z + y, clip(z + x, range)?)?,
        ShapeKind::InnerCorner => [clip(z + x, range), clip(z + y, range)]
            .into_iter()
            .flatten()
            .min_by(|a, b| a.0.total_cmp(&b.0))?,
        _ => unreachable!(),
    };
    Some((
        t,
        if t > lo + 1e-8 {
            axis(state.orientation().unwrap().axes()[2])
        } else {
            IVec3::ZERO
        },
    ))
}

fn pick(model: &ModelVersion, origin: DVec3, dir: DVec3) -> Option<(IVec3, IVec3, DVec3)> {
    if origin.abs().max_element() > i32::MAX as f64 - 512. {
        return None;
    }
    let mut cell = origin.floor().as_ivec3();
    let step = dir.signum().as_ivec3();
    let delta = dir.abs().recip();
    let mut next = DVec3::splat(f64::INFINITY);
    for i in 0..3 {
        if dir[i].abs() > 1e-12 {
            next[i] = (f64::from(cell[i] + i32::from(step[i] > 0)) - origin[i]) / dir[i];
        }
    }
    let mut t = 0.;
    let mut normal = IVec3::ZERO;
    while t < REACH {
        let end = next.min_element();
        let sym = model.symbol_at(cell);
        if !sym.is_air()
            && end > t + 1e-10
            && let Some((dist, face)) = surface(
                sym.state(),
                origin - cell.as_dvec3(),
                dir,
                t,
                end.min(REACH),
            )
        {
            let n = if face == IVec3::ZERO { normal } else { face };
            if n != IVec3::ZERO {
                return Some((cell, n, origin + dir * dist));
            }
        }
        t = end;
        normal = IVec3::ZERO;
        for i in 0..3 {
            if next[i] <= t + 1e-10 {
                cell[i] += step[i];
                next[i] += delta[i];
                if normal == IVec3::ZERO {
                    normal[i] = -step[i];
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn orientation_keys_reach_all_solid_states_without_changing_tools() {
        let camera = Camera::new(DVec3::ZERO);
        let model = VoxelModel::empty();
        let preview = |brush: &Brush| brush.preview(&camera, &model.snapshot(), 0);
        let mut reached = std::collections::BTreeSet::new();
        for form in Form::ALL {
            let mut brush = Brush {
                tool: Tool::Place,
                form,
                ..Brush::default()
            };
            let first = preview(&brush).symbol;
            if form == Form::Cube {
                for key in [KeyCode::KeyR, KeyCode::KeyF] {
                    assert!(brush.orientation_key(key, true, &camera, &model.snapshot()));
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
                    assert!(brush.orientation_key(KeyCode::KeyR, true, &camera, &model.snapshot()));
                    assert_eq!(preview(&brush).pose.base, pose.base);
                }
                assert_eq!(preview(&brush).pose, pose);
                assert!(brush.orientation_key(KeyCode::KeyF, true, &camera, &model.snapshot()));
                assert_eq!(preview(&brush).pose.spin, pose.spin);
            }
            assert_eq!(preview(&brush).symbol, first);
        }
        assert!(reached.into_iter().eq(1..voxel::STATE_COUNT as u8));
        for (tool, enabled) in [
            (Tool::Hand, true),
            (Tool::Remove, true),
            (Tool::Place, false),
        ] {
            let mut brush = Brush {
                tool,
                form: Form::Ramp,
                ..Brush::default()
            };
            for key in [KeyCode::KeyR, KeyCode::KeyF, KeyCode::KeyG] {
                assert!(!brush.orientation_key(key, enabled, &camera, &model.snapshot()));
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
                    let [x, y, z] = pose.axes().map(|a| axis(a).as_dvec3());
                    let world = |a, b, c| center + x * (a - 0.5) + y * (b - 0.5) + z * (c - 0.5);
                    let mut model = VoxelModel::empty();
                    let mut edit = model.begin_edit();
                    edit.set(cell, Symbol::new(state, MaterialId(22))).unwrap();
                    edit.publish();
                    let points: &[(f64, f64, f64)] = match form {
                        Form::Ramp => &[(0.625, 0.25, 0.375)],
                        Form::Outer => &[(0.625, 0.25, 0.375), (0.25, 0.625, 0.375)],
                        Form::Inner => &[(0.625, 0.25, 0.75), (0.25, 0.625, 0.75)],
                        _ => unreachable!(),
                    };
                    for &(a, b, height) in points {
                        let hit = pick(&model.snapshot(), world(a, b, 2.), -z).unwrap();
                        assert_eq!((hit.0, hit.1), (cell, z.as_ivec3()), "{form:?} {pose:?}");
                        assert!(hit.2.distance(world(a, b, height)) < 1e-8);
                        let hit = pick(&model.snapshot(), world(a, b, -1.), z).unwrap();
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
            let hit = pick(&model.snapshot(), origin, -DVec3::Z).unwrap();
            hits.push(hit);
            let mut camera = Camera::new(DVec3::ZERO);
            camera.position = origin / 8.;
            camera.look_at(hit.2 / 8.);
            let mut brush = Brush {
                tool: Tool::Place,
                form: Form::Inner,
                ..Brush::default()
            };
            brush.press(&camera, &model.snapshot(), 0);
            brush.wheel(1);
            let preview = brush.preview(&camera, &model.snapshot(), HOLD);
            assert_eq!(preview.pose.base, state.orientation().unwrap().base);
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
            for tool in [Tool::Place, Tool::Remove] {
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
                    tool,
                    form: Form::Ramp,
                    spin: Spin::Deg90,
                    ..Brush::default()
                };
                let (start, step) = if tool == Tool::Place {
                    (cell + normal, normal)
                } else {
                    (cell, -normal)
                };
                let hover = brush.preview(&camera, &fixture.state.voxels, 0);
                assert_eq!(hover.axis, Some(axis));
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
                brush.press(&camera, &fixture.state.voxels, 0);
                brush.wheel(3);
                brush.wheel(-1);
                camera.look_at((hit + across.as_dvec3()) / 8.);
                let end = start + across + step * 2;
                let preview = brush.preview(&camera, &fixture.state.voxels, HOLD);
                let area = preview.area.unwrap();
                assert_eq!(
                    area,
                    Region {
                        lo: start.min(end),
                        hi: start.max(end)
                    }
                );
                assert_eq!(preview.symbol, hover.symbol);
                assert_eq!(brush.tool, tool);
                assert_eq!(fixture.release(&mut brush, &camera, HOLD).unwrap(), 36);
                assert_eq!(fixture.advance(HOLD + 30).unwrap(), 36);
                for p in area.cells() {
                    let actual = fixture.state.voxels.symbol_at(p);
                    if tool == Tool::Place {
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
            tool: Tool::Place,
            ..Brush::default()
        };
        camera.look_at(DVec3::new(0.5, 0.5, 1.) / 8.);
        assert_eq!(
            b.preview(&camera, &fixture.state.voxels, 0).pose.base,
            Face::NegZ
        );
        assert!(b.orientation_key(KeyCode::KeyR, true, &camera, &fixture.state.voxels));
        camera.look_at(DVec3::new(0.5, 0., 0.5) / 8.);
        let side = b.preview(&camera, &fixture.state.voxels, 0);
        assert_eq!(
            side.pose,
            Orientation {
                base: Face::PosY,
                spin: Spin::Deg90
            }
        );
        assert!(b.orientation_key(KeyCode::KeyF, true, &camera, &fixture.state.voxels));
        assert_eq!(b.fixed_base, Some(side.pose.cycle_base().base));
        b.press(&camera, &fixture.state.voxels, 1);
        camera.look_at(DVec3::new(0.5, 0.5, 1.) / 8.);
        assert_eq!(
            b.preview(&camera, &fixture.state.voxels, 2).pose,
            side.pose.cycle_base()
        );
        assert!(b.orientation_key(KeyCode::KeyG, true, &camera, &fixture.state.voxels));
        b.wheel(-2);
        assert_eq!(b.preview(&camera, &fixture.state.voxels, 2).area, side.area);
        b.wheel(100);
        assert_eq!(
            b.preview(&camera, &fixture.state.voxels, 2)
                .area
                .unwrap()
                .size(),
            IVec3::new(1, 64, 1)
        );
        b.wheel(-61);
        let preview = b.preview(&camera, &fixture.state.voxels, 2);
        assert_eq!(preview.symbol, side.symbol);
        assert_eq!(
            preview.area.unwrap(),
            Region {
                lo: IVec3::NEG_Y * 3,
                hi: IVec3::NEG_Y
            }
        );
        assert_eq!(fixture.release(&mut b, &camera, 2).unwrap(), 3);
        assert_eq!(
            b.preview(&camera, &fixture.state.voxels, 3).pose.base,
            Face::NegZ
        );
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
            tool: Tool::Remove,
            ..Brush::default()
        };
        for (target, oversized) in [(aim(0.5, -9., 0.5), false), (aim(32.5, 0., 15.5), true)] {
            camera.look_at(aim(0.5, 0., 0.5));
            brush.press(&camera, &fixture.state.voxels, 0);
            brush.wheel(63);
            camera.look_at(target);
            let area = brush.preview(&camera, &fixture.state.voxels, HOLD).area;
            assert_eq!(area.map(Region::volume), oversized.then_some(33 * 64 * 16));
            assert_eq!(fixture.release(&mut brush, &camera, HOLD).unwrap(), 0);
            assert_eq!(fixture.state.active().count(), 0);
            assert!(!brush.dragging());
        }

        camera.look_at(aim(0.5, 0., 0.5));
        brush.press(&camera, &fixture.state.voxels, HOLD);
        brush.wheel(63);
        camera.look_at(aim(32.5, 0., 15.5));
        let volume = |b: &Brush| {
            b.preview(&camera, &fixture.state.voxels, 2 * HOLD)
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
            tool: Tool::Place,
            ..Brush::default()
        };
        brush.press(&camera, &fixture.state.voxels, 0);
        camera.look_at(DVec3::new(2.5, 3.5, 0.) / 8.);
        let before = brush.preview(&camera, &fixture.state.voxels, HOLD);
        assert!(brush.orientation_key(KeyCode::KeyR, true, &camera, &fixture.state.voxels));
        assert_eq!(brush.spin, Spin::Deg90);
        assert!(brush.orientation_key(KeyCode::KeyF, true, &camera, &fixture.state.voxels));
        assert!(brush.dragging());
        let after = brush.preview(&camera, &fixture.state.voxels, HOLD);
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
        assert_eq!(pick(&model.snapshot(), origin, DVec3::Y).unwrap().0.y, 2);
        let hit = pick(&model.snapshot(), DVec3::new(-0.1, 0.5, 2.), -DVec3::Z).unwrap();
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
        b.press(&cam, &a.state.voxels, 1);
        let rect = b.preview(&cam, &a.state.voxels, 15).area.unwrap();
        assert_eq!((rect.lo, rect.hi), (cell - IVec3::Y, cell - IVec3::Y));
        b.cancel();
        b.wheel(1);
        b.press(&cam, &a.state.voxels, 16);
        assert_eq!(a.release(&mut b, &cam, 17).unwrap(), 1);
        assert_eq!(a.advance(46).unwrap(), 0);
        assert!(!a.state.voxels.symbol_at(cell).is_air());
        assert_eq!(a.advance(47).unwrap(), 1);
        assert!(a.state.voxels.symbol_at(cell).is_air());
        b.wheel(1);
        assert_eq!(b.tool, Tool::Hand);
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
        assert!(b.preview(&camera, &a.state.voxels, 0).area.is_none());
        b.wheel(1);
        b.press(&camera, &a.state.voxels, 0);
        camera.look_at(aim(3.5, 2.5, 0.));
        assert_eq!(
            b.preview(&camera, &a.state.voxels, 11)
                .area
                .unwrap()
                .volume(),
            1
        );
        assert_eq!(
            b.preview(&camera, &a.state.voxels, 12).area.unwrap().size(),
            IVec3::new(4, 3, 1)
        );
        assert_eq!(a.release(&mut b, &camera, 13).unwrap(), 12);
        assert_eq!(a.advance(42).unwrap(), 0);
        assert_eq!(a.advance(43).unwrap(), 12);
        b.cycle_plane();
        b.press(&camera, &a.state.voxels, 44);
        camera.look_at(aim(6.5, 2.5, 5.));
        let wall = b.preview(&camera, &a.state.voxels, 60).area.unwrap().size();
        assert!(wall.z > 1 && wall.y == 1);
        b.wheel(3);
        assert_eq!(
            b.preview(&camera, &a.state.voxels, 60).area.unwrap().size(),
            wall + IVec3::Y * 3
        );
        b.cycle_plane();
        assert!(!b.dragging());
        camera.look_at(aim(-3.5, 2.5, 0.));
        b.press(&camera, &a.state.voxels, 61);
        b.wheel(4);
        assert_eq!(
            b.preview(&camera, &a.state.voxels, 75)
                .area
                .unwrap()
                .size()
                .z,
            5
        );
        b.cancel();
        assert_eq!(a.release(&mut b, &camera, 76).unwrap(), 0);
        b.cycle_plane();
        assert_eq!(b.plane, Plane::Auto);
    }
}

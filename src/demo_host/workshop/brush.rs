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
    Floor,
    Wall,
    Volume,
}

#[derive(Clone, Copy, Debug)]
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

#[derive(Copy, Clone)]
struct Drag {
    anchor: IVec3,
    axis: usize,
    start: u64,
    extrusion: i32,
    plane: f64,
    bias: DVec3,
}

#[derive(Default)]
pub(super) struct Brush {
    pub tool: Tool,
    pub plane: Plane,
    pub material: usize,
    pub shape: usize,
    drag: Option<Drag>,
}

impl Brush {
    pub fn symbol(&self) -> Symbol {
        Symbol::new((self.shape + 1) as u8, MATERIALS[self.material].0)
    }
    pub fn cancel(&mut self) {
        self.drag = None;
    }
    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }
    pub fn held(&self, tick: u64) -> bool {
        self.drag.is_some_and(|d| tick >= d.start + HOLD)
    }
    pub fn cycle_plane(&mut self) {
        self.cancel();
        self.plane = match self.plane {
            Plane::Floor => Plane::Wall,
            Plane::Wall => Plane::Volume,
            Plane::Volume => Plane::Floor,
        };
    }
    pub fn wheel(&mut self, step: i32) {
        if let Some(d) = &mut self.drag {
            if self.plane == Plane::Volume {
                d.extrusion = (d.extrusion + step).clamp(-63, 63);
            }
            return;
        }
        self.tool = [Tool::Hand, Tool::Place, Tool::Remove]
            [(self.tool as i32 + step).rem_euclid(3) as usize];
    }
    fn begin(&self, cam: &Camera, model: &VoxelModel, tick: u64) -> Option<Drag> {
        if self.tool == Tool::Hand {
            return None;
        }
        let origin = cam.position * 8.;
        let dir = cam.forward();
        let (cell, normal, hit) = pick(model, origin, dir)?;
        let anchor = if self.tool == Tool::Place {
            cell + normal
        } else {
            cell
        };
        let axis = if self.plane != Plane::Wall {
            2
        } else if normal.x != 0 {
            0
        } else if normal.y != 0 {
            1
        } else {
            usize::from(dir.y.abs() > dir.x.abs())
        };
        // Use the actual point of contact, not the centre of the adjacent cell.
        // This keeps the selection stable at grazing angles and negative coordinates.
        Some(Drag {
            anchor,
            axis,
            start: tick,
            extrusion: 0,
            plane: hit[axis],
            // Exact boundary hits must quantise to the pressed cell on both
            // sides of a face. Do not shift the grid during the rest of a drag.
            bias: (anchor.as_dvec3() + DVec3::splat(0.5) - hit) * 1e-7,
        })
    }
    pub fn press(&mut self, cam: &Camera, model: &VoxelModel, tick: u64) {
        self.drag = self.begin(cam, model, tick);
    }
    pub fn preview(&self, cam: &Camera, model: &VoxelModel, tick: u64) -> Option<Region> {
        let d = self.drag.or_else(|| self.begin(cam, model, tick))?;
        let mut end = d.anchor;
        if self.held(tick) {
            let origin = cam.position * 8.;
            let dir = cam.forward();
            let t = (d.plane - origin[d.axis]) / dir[d.axis];
            if !(0.0..=REACH * 2.).contains(&t) {
                return None;
            }
            let p = (origin + dir * t + d.bias).floor().as_ivec3();
            for i in 0..3 {
                if i != d.axis {
                    end[i] = p[i];
                }
            }
            end.z += d.extrusion;
            if (end - d.anchor).abs().max_element() >= 128 {
                return None;
            }
        }
        Some(Region {
            lo: d.anchor.min(end),
            hi: d.anchor.max(end),
        })
    }
    pub fn release(
        &mut self,
        cam: &Camera,
        agenda: &mut Agenda,
        tick: u64,
    ) -> Result<usize, String> {
        if self.drag.is_none() {
            return Ok(0);
        }
        let area = self.preview(cam, &agenda.model, tick);
        self.cancel();
        let Some(r) = area.filter(|r| r.volume() <= MAX_CELLS) else {
            return Ok(0);
        };
        let action = match self.tool {
            Tool::Hand => return Ok(0),
            Tool::Place => Action::Place,
            Tool::Remove => Action::Dismantle,
        };
        agenda.request(tick, action, self.symbol(), r.cells())
    }
}

// Clip the DDA interval to z <= 1-x (and/or 1-y) in the canonical low-side
// coordinates. The inner corner is a union, not an intersection of half spaces.
fn surface(shape: u8, p: DVec3, v: DVec3, lo: f64, hi: f64) -> Option<(f64, IVec3)> {
    if shape == 1 {
        return Some((lo, IVec3::ZERO));
    }
    let code = shape - 2;
    let z = if code & 4 == 0 { DVec3::Z } else { -DVec3::Z };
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
    let x = if code & 1 == 0 { DVec3::X } else { -DVec3::X };
    let y = if code & 2 == 0 { DVec3::Y } else { -DVec3::Y };
    let range = (lo, hi);
    let (t, _) = match code / 8 {
        0 => clip(
            z + [DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y][(code & 3) as usize],
            range,
        )?,
        1 => clip(z + y, clip(z + x, range)?)?,
        _ => [clip(z + x, range), clip(z + y, range)]
            .into_iter()
            .flatten()
            .min_by(|a, b| a.0.total_cmp(&b.0))?,
    };
    Some((
        t,
        if t > lo + 1e-8 {
            z.as_ivec3()
        } else {
            IVec3::ZERO
        },
    ))
}

fn pick(model: &VoxelModel, origin: DVec3, dir: DVec3) -> Option<(IVec3, IVec3, DVec3)> {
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
                sym.shape(),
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
    #[test]
    fn wedge_air_and_negative_coordinates() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::NEG_X, Symbol::new(2, 22)).unwrap();
        edit.set(IVec3::new(-1, 2, 0), Symbol::new(1, 22)).unwrap();
        edit.publish();
        let origin = DVec3::new(-0.1, -1., 0.8);
        assert_eq!(pick(&model, origin, DVec3::Y).unwrap().0.y, 2);
        let hit = pick(&model, DVec3::new(-0.1, 0.5, 2.), -DVec3::Z).unwrap();
        assert_eq!((hit.0, hit.1), (IVec3::NEG_X, IVec3::Z));
        assert!((hit.2.z - 0.1).abs() < 1e-8);
    }
    #[test]
    fn side_contact_stays_single_without_motion_and_removal_is_delayed() {
        let mut a = Agenda::new(VoxelModel::empty());
        let mut edit = a.model.begin_edit();
        let cell = IVec3::new(-1, -1, -1);
        edit.set(cell, Symbol::new(1, 21)).unwrap();
        edit.publish();
        let mut cam = Camera::new(DVec3::ZERO);
        cam.position = DVec3::new(-0.06, -1., -0.03);
        cam.look_at((cell.as_dvec3() + DVec3::splat(0.5)) / 8.);
        let mut b = Brush::default();
        b.wheel(1);
        b.press(&cam, &a.model, 1);
        let rect = b.preview(&cam, &a.model, 15).unwrap();
        assert_eq!((rect.lo, rect.hi), (cell - IVec3::Y, cell - IVec3::Y));
        b.cancel();
        b.wheel(1);
        b.press(&cam, &a.model, 16);
        assert_eq!(b.release(&cam, &mut a, 17).unwrap(), 1);
        assert_eq!(a.advance(46).unwrap(), 0);
        assert!(!a.model.symbol_at(cell).is_air());
        assert_eq!(a.advance(47).unwrap(), 1);
        assert!(a.model.symbol_at(cell).is_air());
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
            Symbol::new(1, 23),
        )
        .unwrap();
        edit.publish();
        let mut a = Agenda::new(model);
        let mut camera = Camera::new(DVec3::ZERO);
        camera.position = DVec3::new(0.05, -2., 1.);
        let aim = |x, y, z| DVec3::new(x, y, z) / 8.;
        let mut b = Brush::default();
        camera.look_at(aim(0.5, 0.5, 0.));
        assert!(b.preview(&camera, &a.model, 0).is_none());
        b.wheel(1);
        b.press(&camera, &a.model, 0);
        camera.look_at(aim(3.5, 2.5, 0.));
        assert_eq!(b.preview(&camera, &a.model, 11).unwrap().volume(), 1);
        assert_eq!(
            b.preview(&camera, &a.model, 12).unwrap().size(),
            IVec3::new(4, 3, 1)
        );
        assert_eq!(b.release(&camera, &mut a, 13).unwrap(), 12);
        assert_eq!(a.advance(42).unwrap(), 0);
        assert_eq!(a.advance(43).unwrap(), 12);
        b.cycle_plane();
        b.press(&camera, &a.model, 44);
        camera.look_at(aim(6.5, 2.5, 5.));
        let wall = b.preview(&camera, &a.model, 60).unwrap().size();
        assert!(wall.z > 1 && wall.y == 1);
        b.cycle_plane();
        camera.look_at(aim(-3.5, 2.5, 0.));
        b.press(&camera, &a.model, 61);
        b.wheel(4);
        assert_eq!(b.preview(&camera, &a.model, 75).unwrap().size().z, 5);
        b.cancel();
        assert_eq!(b.release(&camera, &mut a, 76).unwrap(), 0);
    }
}

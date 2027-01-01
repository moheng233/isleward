use super::{LogicWorld, SpatialEntity, SpatialId, SpatialSnapshot};
use crate::part::{PartKey, PartVersion};
use glam::{DVec3, IVec3};
use isleward_physics::broad_phase::Aabb;
use std::sync::Arc;
use voxel::{BLOCK_SIZE, ModelVersion, ShapeKind, StateId};

#[cfg(test)]
mod tests;

pub const MAX_REACH_METERS: f64 = 4096.;
const CELLS_PER_METER: f64 = 8.;
const BLOCK_METERS: f64 = BLOCK_SIZE as f64 / CELLS_PER_METER;
const PARALLEL: f64 = 1e-12;
const CROSSING: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub distance: f64,
    pub target: HitTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitTarget {
    Voxel { cell: IVec3, normal: IVec3 },
    Part(PartKey),
}

pub fn pick_scene(
    states: &[SpatialSnapshot],
    origin: DVec3,
    direction: DVec3,
    reach: f64,
) -> Option<(&SpatialSnapshot, Hit)> {
    let projection = &states.first()?.bodies;
    let ids = projection.pick_candidates(segment(origin, direction, reach)?);
    closest(
        states
            .iter()
            .filter(|s| {
                !Arc::ptr_eq(&s.bodies, projection)
                    || ids.binary_search(&s.id).is_ok()
                    || !projection.matches(s)
            })
            .filter_map(|s| Some((s.id, s, s.pick(origin, direction, reach)?))),
    )
}

pub(super) fn segment(
    origin: DVec3,
    direction: DVec3,
    reach: f64,
) -> Option<impl Fn(Aabb) -> bool> {
    if !origin.is_finite() || !(reach > 0. && reach <= MAX_REACH_METERS) {
        return None;
    }
    let dir = (direction / direction.abs().max_element()).try_normalize()?;
    let margin = (origin.abs().max_element() + reach) * 64. * f64::EPSILON + 1e-8;
    Some(move |bounds: Aabb| {
        // 粗筛取闭区间；最终开闭边界和同距裁决由局部 DDA 与拾取盒决定。
        let bounds = bounds.expanded(margin);
        let mut near = 0_f64;
        let mut far = reach;
        for i in 0..3 {
            if dir[i] == 0. {
                if origin[i] < bounds.min[i] || origin[i] > bounds.max[i] {
                    return false;
                }
                continue;
            }
            let a = (bounds.min[i] - origin[i]) / dir[i];
            let b = (bounds.max[i] - origin[i]) / dir[i];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
            if near > far {
                return false;
            }
        }
        true
    })
}

fn closest<T>(hits: impl Iterator<Item = (SpatialId, T, Hit)>) -> Option<(T, Hit)> {
    hits.min_by(|(a, _, lhs), (b, _, rhs)| lhs.distance.total_cmp(&rhs.distance).then(a.cmp(b)))
        .map(|(_, entity, hit)| (entity, hit))
}

impl LogicWorld {
    pub(super) fn pick(
        &self,
        origin: DVec3,
        direction: DVec3,
        reach: f64,
    ) -> Option<(SpatialId, Hit)> {
        self.pick_except(origin, direction, reach, None)
    }

    pub(super) fn pick_except(
        &self,
        origin: DVec3,
        direction: DVec3,
        reach: f64,
        exclude: Option<SpatialId>,
    ) -> Option<(SpatialId, Hit)> {
        let ids = self
            .physics
            .projection
            .pick_candidates(segment(origin, direction, reach)?);
        closest(
            ids.into_iter()
                .filter(|id| Some(*id) != exclude)
                .filter_map(|id| {
                    let entity = self.entities.get(&id)?;
                    Some((id, id, entity.pick(origin, direction, reach)?))
                }),
        )
    }
}

impl SpatialSnapshot {
    pub fn pick(&self, origin: DVec3, direction: DVec3, reach: f64) -> Option<Hit> {
        let (origin, dir) = self.pose.local_ray(origin, direction);
        self.pick_local(origin, dir, reach)
    }

    pub fn pick_local(&self, origin: DVec3, direction: DVec3, reach: f64) -> Option<Hit> {
        pick_local(&self.voxels, &self.parts, origin, direction, reach)
    }
}

impl SpatialEntity {
    pub(super) fn pick(&self, eye: DVec3, direction: DVec3, reach: f64) -> Option<Hit> {
        let (origin, dir) = self.simulation.pose.local_ray(eye, direction);
        pick_local(
            &self.config.voxels.snapshot(),
            &self.config.parts.current,
            origin,
            dir,
            reach,
        )
    }
}

pub(super) fn pick_local(
    voxels: &ModelVersion,
    parts: &PartVersion,
    origin: DVec3,
    direction: DVec3,
    reach: f64,
) -> Option<Hit> {
    nearest(
        voxels,
        parts,
        origin,
        direction.try_normalize()?,
        reach,
        InitialCell::Include,
    )
}

fn nearest(
    voxels: &ModelVersion,
    parts: &PartVersion,
    origin: DVec3,
    dir: DVec3,
    reach: f64,
    initial: InitialCell,
) -> Option<Hit> {
    if !origin.is_finite() || !(reach > 0. && reach <= MAX_REACH_METERS) {
        return None;
    }
    let mut best = voxel_hit(
        voxels,
        origin * CELLS_PER_METER,
        dir,
        reach * CELLS_PER_METER,
        initial,
    )
    .map(|(cell, normal, t)| Hit {
        distance: t / CELLS_PER_METER,
        target: HitTarget::Voxel { cell, normal },
    });
    if parts.is_empty() {
        return best;
    }

    for block in grid(origin / BLOCK_METERS, dir, 0., reach / BLOCK_METERS) {
        if best.is_some_and(|hit| block.enter * BLOCK_METERS > hit.distance) {
            break;
        }
        for part in parts.in_block(block.cell) {
            for bounds in part.pickup() {
                let Some((distance, _)) = slab(origin, dir, bounds.min, bounds.max) else {
                    continue;
                };
                if distance >= reach {
                    continue;
                }
                let key = part.key();
                if best.is_none_or(|hit| {
                    distance < hit.distance
                        || (distance == hit.distance
                            && matches!(hit.target, HitTarget::Part(old) if key < old))
                }) {
                    best = Some(Hit {
                        distance,
                        target: HitTarget::Part(key),
                    });
                }
            }
        }
    }
    best
}

fn slab(origin: DVec3, dir: DVec3, min: DVec3, max: DVec3) -> Option<(f64, f64)> {
    let mut enter = 0_f64;
    let mut exit = f64::INFINITY;
    for i in 0..3 {
        if dir[i].abs() <= PARALLEL {
            if origin[i] < min[i] || origin[i] >= max[i] {
                return None;
            }
            continue;
        }
        let a = (min[i] - origin[i]) / dir[i];
        let b = (max[i] - origin[i]) / dir[i];
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter < exit).then_some((enter, exit))
}

struct Crossing {
    cell: IVec3,
    normal: IVec3,
    enter: f64,
    exit: f64,
}

fn grid(origin: DVec3, dir: DVec3, start: f64, limit: f64) -> impl Iterator<Item = Crossing> {
    let position = (origin + dir * start).floor();
    let mut cell = position.as_ivec3();
    let step = dir.signum().as_ivec3();
    let mut next = DVec3::splat(f64::INFINITY);
    let mut normal = IVec3::ZERO;
    let mut enter = start;
    let mut valid = position == cell.as_dvec3();
    let boundary = move |cell: IVec3, i: usize| {
        (f64::from(cell[i]) + f64::from(u8::from(step[i] > 0)) - origin[i]) / dir[i]
    };
    for i in 0..3 {
        if dir[i].abs() > PARALLEL {
            next[i] = boundary(cell, i);
        }
    }
    std::iter::from_fn(move || {
        while valid && enter < limit {
            let exit = next.min_element();
            let span = Crossing {
                cell,
                normal,
                enter,
                exit,
            };
            enter = exit;
            normal = IVec3::ZERO;
            for i in 0..3 {
                if next[i] <= exit + CROSSING {
                    let Some(value) = cell[i].checked_add(step[i]) else {
                        valid = false;
                        break;
                    };
                    cell[i] = value;
                    next[i] = boundary(cell, i);
                    if normal == IVec3::ZERO {
                        normal[i] = -step[i];
                    }
                }
            }
            if exit > span.enter + CROSSING {
                return Some(span);
            }
        }
        None
    })
}

enum InitialCell {
    Include,
    RequireEntryFace,
}

pub fn brush_hit(
    state: &SpatialSnapshot,
    origin: DVec3,
    dir: DVec3,
    reach: f64,
) -> Option<(IVec3, IVec3, DVec3)> {
    if !origin.is_finite()
        || !dir.is_normalized()
        || !(reach > 0. && reach <= MAX_REACH_METERS * CELLS_PER_METER)
        || origin.abs().max_element() > i32::MAX as f64 - 512.
    {
        return None;
    }
    let hit = nearest(
        &state.voxels,
        &state.parts,
        origin / CELLS_PER_METER,
        dir,
        reach / CELLS_PER_METER,
        InitialCell::RequireEntryFace,
    )?;
    let HitTarget::Voxel { cell, normal } = hit.target else {
        return None;
    };
    Some((
        cell,
        normal,
        origin + dir * (hit.distance * CELLS_PER_METER),
    ))
}

fn entry_face(p: DVec3, dir: DVec3) -> (f64, IVec3) {
    let mut latest = f64::NEG_INFINITY;
    let mut normal = IVec3::ZERO;
    for i in 0..3 {
        if dir[i].abs() <= PARALLEL {
            continue;
        }
        let start = (f64::from(u8::from(dir[i] < 0.)) - p[i]) / dir[i];
        if start > latest {
            latest = start;
            normal = IVec3::ZERO;
            normal[i] = -dir[i].signum() as i32;
        }
    }
    (latest, normal)
}

fn voxel_hit(
    model: &ModelVersion,
    origin: DVec3,
    dir: DVec3,
    reach: f64,
    initial: InitialCell,
) -> Option<(IVec3, IVec3, f64)> {
    let bounds = model.aabb()?;
    let (first, last) = slab(
        origin,
        dir,
        bounds.min.as_dvec3(),
        bounds.max.as_dvec3() + DVec3::ONE,
    )?;
    if first >= reach {
        return None;
    }
    // Enter from the preceding cell so DDA still decides the logical attachment face.
    for span in grid(origin, dir, (first - 1.).max(0.), reach.min(last)) {
        let cell = span.cell;
        let sym = model.symbol_at(cell);
        if sym.is_air() {
            continue;
        }
        let p = origin - cell.as_dvec3();
        let (lo, entry) = if span.normal == IVec3::ZERO && matches!(initial, InitialCell::Include) {
            entry_face(p, dir)
        } else {
            (span.enter, span.normal)
        };
        let Some((distance, face)) = surface(sym.state(), p, dir, lo, span.exit.min(reach)) else {
            continue;
        };
        let normal = if face == IVec3::ZERO { entry } else { face };
        if normal != IVec3::ZERO {
            return Some((cell, normal, distance.max(0.)));
        }
    }
    None
}

fn axis(v: [i8; 3]) -> IVec3 {
    IVec3::from_array(v.map(i32::from))
}

pub(super) fn floor_voxel(model: &ModelVersion, feet: DVec3) -> Option<IVec3> {
    let point = feet * CELLS_PER_METER;
    let cell = point.floor().as_ivec3();
    if point.z.fract() != 0. || cell.as_dvec3() != point.floor() {
        return None;
    }
    let below = cell.checked_sub(IVec3::Z)?;
    let symbol = model.symbol_at(below);
    let local = point - below.as_dvec3();
    let (t, _) = surface(symbol.state(), local, DVec3::NEG_Z, 0., 1.)?;
    (t == 0.).then_some(below)
}

// The inner corner is a union, not an intersection of half spaces.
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
        if k.abs() < PARALLEL {
            if d < 0. {
                return None;
            }
        } else if k < 0. {
            range.0 = range.0.max(d / k);
        } else {
            range.1 = range.1.min(d / k);
        }
        (range.0.max(0.) < range.1 - CROSSING).then_some(range)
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

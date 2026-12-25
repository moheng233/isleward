use super::*;
use crate::world::cuboid;
use glam::{DMat3, DQuat, IVec3};
use isleward_physics::{CELL, Pose, geometry::Geometry};
use voxel::{MaterialId, ShapeKind, StateId, Symbol, VoxelModel};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const MID: DVec3 = DVec3::splat(0.5);

#[derive(Clone)]
struct Cell {
    state: StateId,
    axes: DMat3,
    center: DVec3,
    body: Body,
}

fn templates() -> Vec<Cell> {
    (0..=u8::MAX)
        .filter_map(StateId::from_u8)
        .filter(|s| *s != StateId::AIR)
        .map(|state| {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.set(IVec3::ZERO, Symbol::new(state, MaterialId(1)))
                .unwrap();
            edit.publish();
            let g = Geometry::compile(&model.snapshot(), None, |_| 1000.);
            let body = Body {
                id: 2,
                mass: g.mass(),
                colliders: g.colliders().into(),
                pose: Pose::IDENTITY,
                linear: O,
                angular: O,
                gravity: -9.81 * Z,
                prescribed: false,
                sleeping: false,
            };
            let [x, y, z] = state
                .orientation()
                .unwrap_or_default()
                .axes()
                .map(|a| DVec3::from_array(a.map(f64::from)));
            let axes = DMat3::from_cols(x, y, z);
            let center = match state.kind() {
                ShapeKind::Cube => MID,
                ShapeKind::Ramp => DVec3::new(1. / 3., 0.5, 1. / 3.),
                ShapeKind::OuterCorner => DVec3::new(3., 3., 2.) / 8.,
                ShapeKind::InnerCorner => DVec3::new(7., 7., 6.) / 16.,
                ShapeKind::Air => unreachable!(),
            };
            Cell {
                state,
                axes,
                center,
                body,
            }
        })
        .collect()
}

impl Cell {
    fn local(&self, p: DVec3) -> DVec3 {
        (MID + self.axes * (p - MID)) * CELL
    }

    fn support(&self, up: DVec3, tilt: bool) -> (DVec3, u8) {
        let n = self.axes.transpose() * up;
        match (self.state.kind(), n) {
            (ShapeKind::Ramp | ShapeKind::OuterCorner, d) if d == X => (X + Y * 0.5, 1),
            (ShapeKind::OuterCorner, d) if d == Y => (Y + X * 0.5, 1),
            (ShapeKind::Ramp, d) if d == Z => (Z + Y * 0.5, 1),
            (ShapeKind::OuterCorner, d) if d == Z => (Z, 0),
            (ShapeKind::InnerCorner, d) if d == Z && tilt => (Z, 0),
            // 内角顶面是两条非共线支棱，不能用一条棱的秩来判整块失稳。
            (ShapeKind::InnerCorner, d) if d == Z => (Z + Y * 0.5, 1),
            _ => (self.center + n * ((MID - self.center).dot(n) + 0.5), 2),
        }
    }

    fn place(&self, lower: bool, tilt: bool, offset: DVec3) -> (Body, u8) {
        let mut b = self.body.clone();
        let up = if lower { Z } else { -Z };
        let (anchor, dim) = self.support(up, tilt);
        let mut q = DQuat::IDENTITY;
        if tilt {
            if dim < 2 {
                let n = (up + 0.4 * (self.axes * (anchor - MID))).normalize();
                q = DQuat::from_rotation_arc(n, up);
            }
            if !lower {
                q = DQuat::from_rotation_z(0.37) * q;
            }
        }
        b.pose = Pose {
            rotation: q,
            translation: offset - q * self.local(anchor),
        };
        if lower {
            b.prescribed = true;
            b.id = 1;
            b.gravity = O;
        }
        (b, dim)
    }
}

fn single(cell: &Cell, lower: bool) -> ([Body; 2], [u8; 2], Verdict) {
    let (b, dim) = cell.place(lower, false, O);
    let paired = if lower { [dim, 2] } else { [2, dim] };
    let expected = if dim == 2 || cell.state.kind() == ShapeKind::InnerCorner {
        Verdict::Stable
    } else {
        Verdict::Unstable
    };
    let mut box_body = cuboid(
        if lower { 2 } else { 1 },
        DVec3::splat(1.5 * CELL),
        5.,
        O,
        O,
    );
    let mut v = b.center();
    v.z = if lower { 1.5 * CELL } else { -1.5 * CELL };
    box_body.pose.translation = v;
    if lower {
        box_body.gravity = -9.81 * Z;
        ([b, box_body], paired, expected)
    } else {
        box_body.prescribed = true;
        ([box_body, b], paired, expected)
    }
}

fn pair(bottom: &Cell, top: &Cell) -> ([Body; 2], [u8; 2], Verdict) {
    let (a, lo) = bottom.place(true, true, O);
    let off = if lo < 2 && top.support(-Z, true).1 == 2 {
        0.04 * CELL * (X + Y)
    } else {
        O
    };
    let (b, hi) = top.place(false, true, off);
    let expected = if lo == 2 && hi == 2 {
        Verdict::Stable
    } else {
        Verdict::Unstable
    };
    ([a, b], [lo, hi], expected)
}

fn check(c: &mut Checks, (mut bodies, dims, expected): ([Body; 2], [u8; 2], Verdict)) {
    if !confirm(c, &bodies, expected, Some(dims)) {
        return;
    }
    let f = World::default().step(c, &mut bodies);
    first_contact(c, &f);
    if expected == Verdict::Stable {
        equilibrium(c, &f, &f.before);
    } else {
        release(c, &f);
        c.require("overturn", 2, f.after[1].angular.length() > 1e-8);
    }
}

pub(super) fn register(out: &mut Vec<Case>) {
    let cells = templates();
    for bottom in &cells {
        let a = bottom.state.as_u8();
        for lower in [false, true] {
            let tier = if matches!(a, 1 | 2 | 26 | 50) {
                Tier::Quick
            } else {
                Tier::Full
            };
            let cell = bottom.clone();
            out.push(Case::new(
                "PVS-ORIENT-001",
                format!("state={a},lower={lower}"),
                tier,
                move |c| check(c, single(&cell, lower)),
            ));
        }
        for top in &cells {
            let b = top.state.as_u8();
            let tier = if matches!((a, b), (2, 2) | (2, 26) | (26, 50) | (50, 2)) {
                Tier::Quick
            } else {
                Tier::Full
            };
            let (l, h) = (bottom.clone(), top.clone());
            out.push(Case::new(
                "PVS-PAIR-001",
                format!("lower={a},upper={b}"),
                tier,
                move |c| check(c, pair(&l, &h)),
            ));
        }
    }
}

#[test]
fn certify_all_initial_contacts_before_replay() {
    let cells = templates();
    assert_eq!(cells.len(), 73);
    let mut counts = [[0_usize; 3]; 3];
    for a in &cells {
        assert!(a.local(a.center).distance(a.body.center()) < 1e-12);
        for (bodies, dims, expected) in [single(a, false), single(a, true)] {
            let sites = geometry::contacts(&bodies).unwrap();
            assert!(
                sites.iter().any(|s| s.dims == dims),
                "{:?} {dims:?} {sites:?}",
                a.state
            );
            let proof = balance::certify(&bodies, &sites);
            assert_eq!(
                proof.as_ref().ok().map(|p| p.verdict),
                Some(expected),
                "{:?} {dims:?} {sites:?} {proof:?}",
                a.state
            );
        }
        for b in &cells {
            let (bodies, dims, expected) = pair(a, b);
            let sites = geometry::contacts(&bodies).unwrap();
            assert!(
                sites.iter().any(|s| s.dims == dims),
                "{:?} {:?} {dims:?} {sites:?}",
                a.state,
                b.state
            );
            let proof = balance::certify(&bodies, &sites);
            assert_eq!(
                proof.as_ref().ok().map(|p| p.verdict),
                Some(expected),
                "{:?} {:?} {dims:?} {sites:?} {proof:?}",
                a.state,
                b.state
            );
            counts[dims[0] as usize][dims[1] as usize] += 1;
        }
    }
    assert!(counts.iter().flatten().all(|&n| n > 0), "{counts:?}");
}

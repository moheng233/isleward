use super::{Fixture, Verdict};
use crate::world::cuboid;
use glam::{DQuat, DVec3, IVec3};
use isleward_physics::{Body, CELL, Pose, geometry::Geometry};
use std::f64::consts::{FRAC_PI_4, FRAC_PI_6};
use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol, VoxelModel};

const G: DVec3 = DVec3::new(0., 0., -9.81);
const O: DVec3 = DVec3::ZERO;
const Z: DVec3 = DVec3::Z;

fn template(kind: ShapeKind, base: Face, spin: Spin) -> StateId {
    StateId::for_orientation(kind, Orientation { base, spin })
}

pub(super) fn voxels(
    id: u64,
    fixed: bool,
    cells: impl IntoIterator<Item = (IVec3, StateId)>,
) -> Body {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (cell, state) in cells {
        edit.set(cell, Symbol::new(state, MaterialId(1))).unwrap();
    }
    edit.publish();
    let g = Geometry::compile(&model.snapshot(), None, |_| 1000.);
    Body {
        id,
        pose: Pose::IDENTITY,
        linear: O,
        angular: O,
        mass: g.mass(),
        colliders: g.colliders().into(),
        prescribed: fixed,
        sleeping: false,
        gravity: if fixed { O } else { G },
    }
}

fn load(id: u64, kg: f64, half: DVec3, center: DVec3, pitch: f64) -> Body {
    let mut b = cuboid(id, half * CELL, kg, center * CELL, O);
    b.gravity = G;
    b.pose.rotation = DQuat::from_rotation_y(pitch);
    b
}

fn bridge() -> Fixture {
    let foot = |i, x, kind| {
        voxels(
            i,
            true,
            [(IVec3::new(x, 0, 0), template(kind, Face::PosZ, Spin::Deg0))],
        )
    };
    let mut cargo = voxels(
        4,
        false,
        [(
            IVec3::ZERO,
            template(ShapeKind::InnerCorner, Face::NegZ, Spin::Deg90),
        )],
    );
    cargo.pose.translation = DVec3::new(1.3, 0., 2.) * CELL;
    Fixture {
        name: "bridge",
        expected: Verdict::Stable,
        remove: Some(1),
        bodies: vec![
            foot(1, -5, ShapeKind::OuterCorner),
            foot(2, 4, ShapeKind::InnerCorner),
            load(3, 8., DVec3::new(6., 1., 0.5), DVec3::new(0., 0.5, 1.5), 0.),
            cargo,
        ],
    }
}

fn strip(id: u64, x: i32, spin: Spin) -> Body {
    let state = template(ShapeKind::Ramp, Face::NegZ, spin);
    voxels(id, true, (0..6).map(|y| (IVec3::new(x, y, 0), state)))
}

pub(super) fn tiles(lower: ShapeKind, upper: ShapeKind) -> [Body; 2] {
    let base = voxels(
        1,
        true,
        (-3..3).flat_map(|x| {
            (-3..3).map(move |y| {
                let spin = Spin::ALL[(x + 2 * y + 12) as usize % 4];
                (IVec3::new(x, y, -1), template(lower, Face::PosZ, spin))
            })
        }),
    );
    let cargo = voxels(
        2,
        false,
        [(IVec3::ZERO, template(upper, Face::NegZ, Spin::Deg0))],
    );
    [base, cargo]
}

fn valley() -> Fixture {
    let h = 0.75;
    Fixture {
        name: "valley",
        expected: Verdict::Stable,
        remove: Some(1),
        bodies: vec![
            strip(1, -1, Spin::Deg0),
            strip(2, 0, Spin::Deg180),
            load(
                3,
                5.,
                DVec3::new(h, 1.4, h),
                DVec3::new(0., 2.7, h * 2_f64.sqrt()),
                FRAC_PI_4,
            ),
        ],
    }
}

fn crest() -> Fixture {
    Fixture {
        name: "ridge",
        expected: Verdict::Unstable,
        remove: None,
        bodies: vec![
            strip(1, -1, Spin::Deg180),
            strip(2, 0, Spin::Deg0),
            load(
                3,
                1.,
                DVec3::new(1., 1.5, 0.5),
                DVec3::new(0.18, 2.8, 1.5),
                0.,
            ),
            load(
                4,
                20.,
                DVec3::new(0.4, 0.7, 1.5),
                DVec3::new(0.55, 2.8, 3.5),
                0.,
            ),
        ],
    }
}

fn foot() -> Fixture {
    let floor = voxels(
        1,
        true,
        (-3..0).flat_map(|x| (0..6).map(move |y| (IVec3::new(x, y, -1), StateId::CUBE))),
    );
    let angle = (1_f64 / 3.).atan();
    let (s, c) = angle.sin_cos();
    // 右下棱 x=z=2sinθ；左下棱 z=0，两片的接触法线不同。
    let center = DVec3::new(2. * s - c - 0.4 * s, 2.7, s + 0.4 * c);
    Fixture {
        name: "toe",
        expected: Verdict::Stable,
        remove: Some(2),
        bodies: vec![
            floor,
            strip(2, 0, Spin::Deg180),
            load(3, 7., DVec3::new(1., 1.4, 0.4), center, -angle),
        ],
    }
}

fn slope(steep: bool) -> Fixture {
    let ramp = template(ShapeKind::Ramp, Face::NegZ, Spin::Deg0);
    let mut base = voxels(
        1,
        true,
        (0..6).flat_map(|x| {
            (0..6).flat_map(move |y| {
                (-6..-x).map(move |z| {
                    (
                        IVec3::new(x, y, z),
                        if z == -x - 1 { ramp } else { StateId::CUBE },
                    )
                })
            })
        }),
    );
    let q = DQuat::from_rotation_y(if steep { 0. } else { -FRAC_PI_6 });
    base.pose.rotation = q;
    let center = DVec3::new(2.7, 2.55, -2.7) + 0.5 * (DQuat::from_rotation_y(FRAC_PI_4) * Z);
    let mut upper = load(2, 6., DVec3::new(0.9, 1.1, 0.5), q * center, FRAC_PI_4);
    upper.pose.rotation = q * upper.pose.rotation;
    Fixture {
        name: if steep { "slide" } else { "stick" },
        expected: if steep {
            Verdict::Unstable
        } else {
            Verdict::Stable
        },
        bodies: vec![base, upper],
        remove: None,
    }
}

fn steps() -> Fixture {
    let rising = template(ShapeKind::Ramp, Face::NegZ, Spin::Deg180);
    let base = voxels(
        1,
        true,
        (0..5).flat_map(|x| {
            (0..6).flat_map(move |y| {
                let top = x / 2;
                (-1..=top).map(move |z| {
                    let shape = if z < top || x % 2 == 1 {
                        StateId::CUBE
                    } else {
                        rising
                    };
                    (IVec3::new(x, y, z), shape)
                })
            })
        }),
    );
    let angle = -0.5_f64.atan();
    let center = DVec3::new(2., 2.65, 1.5) + 0.5 * (DQuat::from_rotation_y(angle) * Z);
    Fixture {
        name: "steps",
        expected: Verdict::Stable,
        remove: None,
        bodies: vec![base, load(2, 5., DVec3::new(1.9, 1.4, 0.5), center, angle)],
    }
}

pub(super) fn fixtures() -> Vec<Fixture> {
    vec![
        bridge(),
        valley(),
        crest(),
        foot(),
        slope(false),
        slope(true),
        steps(),
    ]
}

#[test]
fn loaded_before_and_after_cut() {
    use super::{balance, geometry};
    for f in fixtures() {
        let check = |b: &[Body], expected| {
            let s = geometry::contacts(b).unwrap_or_else(|e| panic!("{}: {e}", f.name));
            for (i, body) in b.iter().enumerate() {
                assert!(
                    s.iter().any(|p| p.a == i || p.b == i),
                    "{} not touching {}",
                    f.name,
                    body.id
                );
            }
            let proof = balance::certify(b, &s);
            assert_eq!(
                proof.as_ref().ok().map(|p| p.verdict),
                Some(expected),
                "{} {proof:?} {s:?}",
                f.name
            );
        };
        check(&f.bodies, f.expected);
        if let Some(id) = f.remove {
            let mut left = f.bodies;
            left.retain(|b| b.id != id);
            check(&left, Verdict::Unstable);
        }
    }
}

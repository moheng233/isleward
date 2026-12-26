use super::{
    constraints,
    impact::{Row, Source},
};
use crate::{
    broad_phase::Pair,
    solver::{Constraint, SOLVER_DELTA_MPS},
};
use glam::DVec3;

#[test]
fn a_sliding_crate_on_a_turning_plate_retains_the_microslip_direction() {
    // 斜抛 2 格箱第 107 刻，盘轴、箱体平移和自旋三个分量几乎抵消。
    let before = [
        1.6162342312638054,
        -0.09728242967303055,
        0.07652579701205178,
        -0.045826046487444067,
        0.5077825495751354,
        -0.06632038727094995,
        1.5089556146978527,
    ];
    let center_to_edge = DVec3::new(
        0.07065748885361378,
        -0.1620198081795982,
        -0.12502840087895106,
    );
    let point = DVec3::new(0.14345137906845107, -0.10614319849079185, 0.);
    let jac = vec![
        point.cross(DVec3::Z),
        DVec3::X,
        DVec3::Y,
        DVec3::Z,
        DVec3::X.cross(center_to_edge),
        DVec3::Y.cross(center_to_edge),
        DVec3::Z.cross(center_to_edge),
    ];
    let response = vec![
        DVec3::new(-0.09250266830176242, -0.12501635077965437, 0.),
        0.064 * DVec3::X,
        0.064 * DVec3::Y,
        0.064 * DVec3::Z,
        DVec3::new(
            1.0415054125729432e-17,
            0.7681744950002748,
            -0.9954497014554508,
        ),
        DVec3::new(
            -0.7681744950002746,
            -1.0410535660840552e-17,
            -0.43411961151660267,
        ),
        DVec3::new(
            0.9954497014554508,
            0.4341196115166028,
            -4.5184648888786895e-21,
        ),
    ];
    let contact = Source::Face(Constraint {
        pair: Pair {
            a: 1,
            b: 2,
            ca: 0,
            cb: 0,
        },
        point,
        normal: DVec3::Z,
        depth: 0.,
        j: 0.,
        friction: DVec3::ZERO,
        steady: false,
    });
    let mut rows = [Row::coupled(contact, jac, DVec3::Z, response, DVec3::ZERO).unwrap()];
    let mut after = before;
    constraints::solve(&mut rows, &mut after, &before).unwrap();
    let row = &rows[0];
    let v = row.velocity(&after);
    assert!(v.z.abs() <= SOLVER_DELTA_MPS && v.x > 0. && v.y < 0.);
    let slip = v.truncate();
    assert!(slip.length() > 1e-6 && row.pressure > 0.);
    assert!(
        (row.shear.truncate() + 0.65 * row.pressure * slip.normalize()).length()
            <= SOLVER_DELTA_MPS
    );
    let impulse = row.shear + row.normal * row.pressure;
    assert!(impulse.dot(row.velocity(&before) + v) < 0.);
    let mut replay = before;
    row.apply(&mut replay, impulse);
    for (a, b) in after.into_iter().zip(replay) {
        assert!((a - b).abs() <= SOLVER_DELTA_MPS);
    }
}

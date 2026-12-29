use super::*;
use crate::{
    DT, Mass,
    solver::audit::{ContactRow, StepAudit, Substep},
};

mod patches;
mod seams;
mod tangent;

const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;

fn brick(lo: [f64; 3], hi: [f64; 3]) -> Collider {
    Collider::cuboid(lo.into(), hi.into())
}

fn floor(tiles: impl Into<Arc<[Collider]>>) -> Body {
    let mut b = body(1, ZERO, 0., ZERO);
    b.colliders = tiles.into();
    b
}

fn cargo(half: DVec3, bottom: DVec3) -> Body {
    let mut b = body(2, bottom + Z * half.z, 1., -9.81 * Z);
    b.mass = Mass::cuboid(-half, half, 1.);
    b.colliders = [Collider::cuboid(-half, half)].into();
    b
}

fn orders(scene: [Body; 2], mut check: impl FnMut([Body; 2])) {
    for reverse_leaves in [false, true] {
        let mut pair = scene.clone();
        if reverse_leaves {
            for b in &mut pair {
                Arc::make_mut(&mut b.colliders).reverse();
            }
        }
        check(pair.clone());
        pair.reverse();
        check(pair);
    }
}

fn by_id(scene: &[Body], id: u64) -> &Body {
    scene.iter().find(|b| b.id == id).unwrap()
}

fn side(row: &ContactRow, id: u64) -> usize {
    let c = row.net;
    assert!(c.first == id || c.second == id, "{row:?}");
    usize::from(c.second == id)
}

fn normal_from(row: &ContactRow, id: u64) -> DVec3 {
    if side(row, id) == 0 {
        row.net.normal
    } else {
        -row.net.normal
    }
}

fn check_balance(scene: &[Body], s: &Substep) {
    for row in &s.rows {
        let c = row.net;
        assert_eq!(c.time, s.time);
        assert_ne!(c.first, c.second);
        assert!((c.normal.length() - 1.).abs() < EPS && c.normal_impulse >= 0.);
        for (i, id) in [c.first, c.second].into_iter().enumerate() {
            let b = by_id(scene, id);
            assert!(row.leaves[i] < b.colliders.len(), "{id}: {row:?}");
            let state = s.before.iter().find(|a| a.id == id).unwrap();
            assert_eq!(row.centers[i], state.center);
            assert!(state.pose.point(b.mass.center).distance(state.center) < EPS);
        }
    }
    for (i, b) in scene.iter().enumerate().filter(|(_, b)| !b.prescribed) {
        let (a, end) = (&s.before[i], &s.solved[i]);
        assert_eq!((a.id, end.id), (b.id, b.id));
        let (mut impulse, mut moment) = (ZERO, ZERO);
        let (mut j_scale, mut l_scale) = (0., 0.);
        for row in &s.rows {
            let c = row.net;
            if c.first != b.id && c.second != b.id {
                continue;
            }
            let j = (c.normal * c.normal_impulse + c.friction_impulse)
                * if c.first == b.id { -1. } else { 1. };
            let l = (c.point - a.center).cross(j);
            impulse += j;
            moment += l;
            j_scale += j.length();
            l_scale += l.length();
        }
        let r = DMat3::from_quat(a.pose.rotation);
        let measured_j = b.mass.kg * (end.linear - a.linear);
        let measured_l = r * b.mass.inertia * r.transpose() * (end.angular - a.angular);
        assert!(
            impulse.distance(measured_j) <= 1e-9 + 1e-10 * j_scale,
            "t={} body={} J={impulse:?} vs {measured_j:?}",
            s.time,
            b.id
        );
        assert!(
            moment.distance(measured_l) <= 1e-9 + 1e-10 * l_scale,
            "t={} body={} L={moment:?} vs {measured_l:?}",
            s.time,
            b.id
        );
    }
}

#[derive(Default)]
struct Run {
    plain: BroadPhase,
    audit: BroadPhase,
}

impl Run {
    fn with_warm_start(enabled: bool) -> Self {
        use crate::solver::small_steps::SmallStepConfig;
        let mut run = Self::default();
        for broad in [&mut run.plain, &mut run.audit] {
            let solver = SmallSteps::new(SmallStepConfig {
                warm_start: enabled,
                ..SmallStepConfig::default()
            })
            .unwrap();
            broad.solver = Some(Box::new(solver));
        }
        run
    }

    fn step(&mut self, scene: &mut [Body]) -> StepAudit {
        let audit = self.observe(scene);
        for s in &audit.substeps {
            check_balance(scene, s);
        }
        audit
    }

    fn observe(&mut self, scene: &mut [Body]) -> StepAudit {
        let mut observed = scene.to_vec();
        self.plain.step(scene, DT).unwrap();
        let audit = self.audit.step_with_audit(&mut observed, DT).unwrap();
        for (b, other) in scene.iter().zip(&observed) {
            assert_eq!(
                (b.id, b.pose, b.linear, b.angular, b.sleeping),
                (
                    other.id,
                    other.pose,
                    other.linear,
                    other.angular,
                    other.sleeping
                )
            );
        }
        assert_eq!(audit.substeps.first().unwrap().time, 0.);
        assert_eq!(audit.substeps.last().unwrap().time, DT);
        audit
    }
}

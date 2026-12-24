use crate::Checks;
use glam::DVec3;
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::{BroadPhase, StepStats},
    solver::{ContactDiagnostic, ContactSample, SolveDiagnostic, audit::StepAudit},
};

pub(crate) fn cuboid(id: u64, half: DVec3, kg: f64, position: DVec3, velocity: DVec3) -> Body {
    Body {
        id,
        pose: Pose {
            translation: position,
            ..Pose::IDENTITY
        },
        linear: velocity,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-half, half, kg),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: false,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

pub(crate) fn cube(id: u64, kg: f64, position: DVec3, velocity: DVec3) -> Body {
    cuboid(id, DVec3::splat(0.5), kg, position, velocity)
}

#[derive(Default)]
pub(crate) struct World {
    plain: BroadPhase,
    diagnostic: BroadPhase,
    convergence: BroadPhase,
    debug: BroadPhase,
    audit: BroadPhase,
    tick: usize,
}

#[derive(Debug)]
pub(crate) struct Frame {
    pub before: Vec<Body>,
    pub after: Vec<Body>,
    pub contacts: Vec<ContactDiagnostic>,
    pub solves: Vec<SolveDiagnostic>,
    pub stats: StepStats,
    pub audit: StepAudit,
    pub final_contacts: Vec<ContactSample>,
    pub hud_truncated: bool,
}

impl World {
    pub fn step(&mut self, c: &mut Checks, bodies: &mut [Body]) -> Frame {
        self.tick += 1;
        c.tick = self.tick;
        let before = bodies.to_vec();
        let mut observed = before.clone();
        let mut converged = before.clone();
        let mut debugged = before.clone();
        let mut audited = before.clone();
        self.plain.step(bodies, DT).unwrap();
        let reported = self
            .diagnostic
            .step_with_diagnostics(&mut observed, DT)
            .unwrap();
        let solves = self
            .convergence
            .step_with_convergence(&mut converged, DT)
            .unwrap();
        let debug = self
            .debug
            .step_with_contact_debug(&mut debugged, DT)
            .unwrap();
        let audit = self.audit.step_with_audit(&mut audited, DT).unwrap();
        let contacts: Vec<_> = audit
            .substeps
            .iter()
            .flat_map(|s| s.rows.iter())
            .map(|r| r.net)
            .filter(|r| r.normal_impulse != 0. || r.friction_impulse != DVec3::ZERO)
            .collect();
        assert!(
            reported
                .iter()
                .eq(contacts.iter().filter(|e| e.normal_impulse > 1e-10)),
            "diagnostics differ from committed impulses at tick={}",
            self.tick
        );
        for (i, b) in bodies.iter().enumerate() {
            assert!(
                b.pose.translation.is_finite()
                    && b.pose.rotation.is_normalized()
                    && b.linear.is_finite()
                    && b.angular.is_finite(),
                "non-finite state: id={}",
                b.id
            );
            for path in [&observed, &converged, &debugged, &audited] {
                let x = &path[i];
                assert_eq!(
                    (b.id, b.pose, b.linear, b.angular, b.sleeping),
                    (x.id, x.pose, x.linear, x.angular, x.sleeping),
                    "tick={} id={}",
                    self.tick,
                    b.id
                );
            }
        }
        let frame = Frame {
            before,
            after: bodies.to_vec(),
            contacts,
            solves,
            stats: self.plain.step_stats(),
            audit,
            final_contacts: debug.final_contacts,
            hud_truncated: debug.truncated,
        };
        c.record(&frame);
        crate::ledger::reconcile(c, &frame);
        frame
    }
}

pub(crate) fn once(c: &mut Checks, mut bodies: Vec<Body>) -> Frame {
    World::default().step(c, &mut bodies)
}

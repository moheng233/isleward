use crate::Checks;
use glam::DVec3;
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::{BroadPhase, StepStats},
    solver::{ContactDiagnostic, ContactSample, SolveDiagnostic, audit::StepAudit},
};

pub(crate) const SUBSTEPS: usize = 4;
pub(crate) const SUBSTEP_DT: f64 = DT / SUBSTEPS as f64;

pub(crate) fn landing_time(mut gap: f64, mut speed: f64, g: f64) -> f64 {
    for slice in 0..SUBSTEPS {
        speed += g * SUBSTEP_DT;
        if speed > 0. && gap <= speed * SUBSTEP_DT {
            return slice as f64 * SUBSTEP_DT + gap / speed;
        }
        gap -= speed * SUBSTEP_DT;
    }
    panic!("expected impact within one tick, remaining gap={gap}")
}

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

pub(crate) struct World {
    bp2: BroadPhase,
    plain: BroadPhase,
    diagnostic: BroadPhase,
    convergence: BroadPhase,
    debug: BroadPhase,
    audit: BroadPhase,
    tick: usize,
}

impl Default for World {
    fn default() -> Self {
        Self {
            bp2: BroadPhase::bp2(),
            plain: BroadPhase::default(),
            diagnostic: BroadPhase::default(),
            convergence: BroadPhase::default(),
            debug: BroadPhase::default(),
            audit: BroadPhase::default(),
            tick: 0,
        }
    }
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

fn committed(audit: &StepAudit) -> impl Iterator<Item = ([usize; 2], ContactDiagnostic)> + '_ {
    audit
        .substeps
        .iter()
        .flat_map(|s| &s.rows)
        .filter(|r| r.net.normal_impulse != 0. || r.net.friction_impulse != DVec3::ZERO)
        .map(|r| (r.leaves, r.net))
}

impl World {
    pub fn keep_awake(&mut self, id: u64) {
        for world in [
            &mut self.bp2,
            &mut self.plain,
            &mut self.diagnostic,
            &mut self.convergence,
            &mut self.debug,
            &mut self.audit,
        ] {
            world.keep_awake(id);
        }
    }

    pub fn step(&mut self, c: &mut Checks, bodies: &mut [Body]) -> Frame {
        self.tick += 1;
        c.tick = self.tick;
        let before = bodies.to_vec();
        let mut spatial = before.clone();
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
        let baseline = self.bp2.step_with_audit(&mut spatial, DT).unwrap();
        let mut expected = committed(&baseline);
        let mut contacts = Vec::new();
        for row in committed(&audit) {
            assert_eq!(
                expected.next(),
                Some(row),
                "BP2/BP3 impulses tick={}",
                self.tick
            );
            contacts.push(row.1);
        }
        assert_eq!(expected.next(), None, "BP3 lost impulse tick={}", self.tick);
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
            for path in [&observed, &converged, &debugged, &audited, &spatial] {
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

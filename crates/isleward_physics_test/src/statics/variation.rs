use super::{
    Verdict, confirm, equilibrium, first_contact, geometry, release, replay, terrain::voxels,
};
use crate::{
    Case, Checks, Tier,
    generated::Sequence,
    traverse,
    world::{World, cuboid},
};
use glam::{DQuat, DVec3, IVec3};
use isleward_physics::{Body, CELL, DT, topology::connected};
use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol};

pub(crate) const ID: &str = "PVS-GEN-002";
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const SPARE: u32 = 1 << 21;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Sample {
    seed: u64,
    keep: u32,
}

impl Sample {
    pub(crate) fn new(seed: u64) -> Self {
        let optional = if seed.is_multiple_of(2) {
            ((1 << 20) - 1) | ((seed as u32 >> 1 & 1) << 20)
        } else {
            1 | (seed as u32 >> 1 & 6)
        };
        Self {
            seed,
            keep: optional | SPARE,
        }
    }

    fn params(self) -> String {
        let mode = if self.seed.is_multiple_of(2) {
            "drop"
        } else {
            "bridge"
        };
        format!("gen=1,seed={},mode={mode},keep={:x}", self.seed, self.keep)
    }

    pub(crate) fn parse(params: &str) -> Result<Self, String> {
        let error = "invalid topology replay";
        let mut fields = params.split(',');
        let seed = fields
            .nth(1)
            .and_then(|s| s.strip_prefix("seed="))
            .and_then(|s| s.parse().ok())
            .ok_or(error)?;
        let keep = fields
            .nth(1)
            .and_then(|s| s.strip_prefix("keep="))
            .and_then(|s| u32::from_str_radix(s, 16).ok())
            .ok_or(error)?;
        let sample = Self { seed, keep };
        if keep & !Self::new(seed).keep != 0 || params != sample.params() {
            return Err(error.into());
        }
        Ok(sample)
    }

    pub(crate) fn case(self) -> Case {
        self.build(false)
    }

    pub(crate) fn reproduces(self, failure: &Checks) -> bool {
        let early = matches!(failure.failed_stage(), Some("flight" | "rocking"));
        self.build(early).execute(None).reproduces(failure)
    }

    fn build(self, probe_impact: bool) -> Case {
        let tier = match self.seed {
            0..=1 => Tier::Quick,
            12..=31 => Tier::Stress,
            _ => Tier::Full,
        };
        Case::new(ID, self.params(), tier, move |c| {
            let mut rng = Sequence(self.seed);
            if self.seed.is_multiple_of(2) {
                self.drop(c, &mut rng, probe_impact);
            } else {
                self.bridge(c, &mut rng);
            }
        })
    }

    pub(crate) fn reduce(self, mut fails: impl FnMut(Self) -> bool) -> (Self, usize) {
        let mut best = self;
        let mut attempts = 0;
        for width in [32, 16, 8, 4, 2, 1] {
            for i in (0..32).step_by(width).rev() {
                let mask = (u32::MAX >> (32 - width)) << i;
                let next = Self {
                    keep: best.keep & !mask,
                    ..self
                };
                if best != next {
                    attempts += 1;
                    if fails(next) {
                        best = next;
                    }
                }
            }
        }
        (best, attempts)
    }

    fn arrange(self, rng: &mut Sequence, mut bodies: Vec<Body>) -> Vec<Body> {
        let mut spare = cuboid(90, DVec3::splat(CELL), 0., 5. * Z, O);
        spare.prescribed = true;
        bodies.push(spare);
        for i in (1..bodies.len()).rev() {
            bodies.swap(i, rng.draw(i + 1));
        }
        bodies.retain(|b| match b.id {
            90 => self.keep & SPARE != 0,
            11..=13 => self.keep & (1 << (b.id - 11)) != 0,
            _ => true,
        });
        bodies
    }

    fn initial_drop(self, rng: &mut Sequence) -> (Vec<Body>, f64) {
        let mut tiles = Vec::new();
        let mut rim = 0;
        for x in -3..3 {
            for y in -3..3 {
                let state = random_state(rng, Face::PosZ);
                if !(-2..2).contains(&x) || !(-2..2).contains(&y) {
                    rim += 1;
                    if self.keep & (1 << (rim - 1)) == 0 {
                        continue;
                    }
                }
                tiles.push((IVec3::new(x, y, -1), state));
            }
        }
        let deck = voxels(1, true, tiles);
        let side = [IVec3::X, -IVec3::X, IVec3::Y, -IVec3::Y][rng.draw(4)];
        let state = random_state(rng, Face::NegZ);
        let wing = Spin::ALL
            .into_iter()
            .map(|spin| {
                StateId::for_orientation(
                    state.kind(),
                    Orientation {
                        base: Face::NegZ,
                        spin,
                    },
                )
            })
            .find(|&s| connected(Symbol::cube(1), Symbol::new(s, MaterialId(1)), side))
            .unwrap();
        let mut load = vec![(IVec3::ZERO, StateId::CUBE), (side, wing)];
        let top = random_state(rng, Face::NegZ);
        if self.keep & (1 << 20) != 0 {
            load.push((IVec3::Z, top));
        }
        let mut cargo = voxels(2, false, load);
        let gap = [1e-6, 1. / 64., 0.25][rng.draw(3)];
        cargo.pose.rotation = DQuat::from_rotation_z(rng.draw(628) as f64 / 100.)
            * DQuat::from_rotation_y((rng.draw(53) as f64 - 26.5) / 100.)
            * DQuat::from_rotation_x((rng.draw(47) as f64 - 23.5) / 100.);
        cargo.pose.translation = CELL * DVec3::new(offset(rng), offset(rng), 0.);
        cargo.pose.translation.z = gap - geometry::lowest(&cargo, Z).unwrap();
        (self.arrange(rng, vec![deck, cargo]), gap)
    }

    fn drop(self, c: &mut Checks, rng: &mut Sequence, probe_impact: bool) {
        let (mut bodies, gap) = self.initial_drop(rng);
        let i = bodies.iter().position(|b| b.id == 2).unwrap();
        let mut world = World::default();
        c.stage = "flight";
        c.require(
            "clear-drop",
            2,
            geometry::contacts(&bodies).is_ok_and(|s| s.is_empty()),
        );
        let mut landed = false;
        let mut rocking = false;
        let mut slept = false;
        let rim = (1 << 20) - 1;
        let extent = if self.keep & rim == rim { 3. } else { 2. } * CELL;
        for tick in 1..=replay::DEADLINE {
            let f = traverse::step(c, &mut world, &mut bodies);
            geometry::check_advance(c, &f);
            // 顶面按格完整铺满，边缘之外的悬伸点和底面的真实折角不在此判据内。
            for r in &f.contacts {
                let p = r.point;
                if p.x.abs().max(p.y.abs()) < extent - 1e-8 && p.z.abs() <= 1e-8 {
                    let n = if r.first == 1 { r.normal } else { -r.normal };
                    c.vector("interior-deck-normal", r.time, n, Z, 1e-10);
                }
            }
            if !landed && let Some(r) = f.contacts.iter().find(|r| r.normal_impulse > 1e-10) {
                let k = tick as f64;
                c.scalar(
                    "first-fall[m]",
                    2,
                    9.81 * DT * k * (0.5 * (k - 1.) * DT + r.time),
                    gap,
                    2e-8,
                );
                c.scalar("first-plane[m]", 2, r.point.z, 0., 1e-8);
                landed = true;
                c.stage = "rocking";
            }
            let b = &bodies[i];
            rocking |= landed && b.angular.length() > 1e-8;
            c.require(
                "sleep-only-on-support",
                b.id,
                !b.sleeping || (landed && !f.contacts.is_empty()),
            );
            c.require("no-spontaneous-wake", b.id, !slept || b.sleeping);
            slept |= b.sleeping;
            // 超出有限拼板的悬空顶点可以低于零，只有真实凸片相交才穿透。
            if geometry::lowest(b, Z).unwrap() < 0. {
                geometry::check_frame(c, &f);
            }
            if probe_impact && c.first_rule.is_some() {
                return;
            }
        }
        if probe_impact {
            return;
        }
        c.stage = "rest";
        c.require("landed", 2, landed);
        c.require("rocking", 2, rocking);
        c.require("rest-deadline", 2, bodies[i].sleeping);
        match geometry::seated(&bodies[i], Z) {
            Ok((exact, shift)) => {
                c.scalar("seating-shift[m]", 2, shift, 0., 1e-8);
                let mut seated = bodies.clone();
                seated[i] = exact;
                confirm(c, &seated, Verdict::Stable, None);
            }
            Err(reason) => c.undecided(reason),
        }
        replay::observe(c, &mut world, &mut bodies);
        c.require(
            "window-complete",
            2,
            c.tick == replay::DEADLINE + replay::WINDOW,
        );
    }

    fn bridge(self, c: &mut Checks, rng: &mut Sequence) {
        let span = 4 + rng.draw(3) as i32;
        let mut all = Vec::new();
        for (id, x) in [(1, -span), (2, span - 1), (11, 2), (12, -3)] {
            let mut foot = voxels(
                id,
                true,
                [(IVec3::new(x, 0, -1), random_state(rng, Face::PosZ))],
            );
            foot.pose.translation.y = (-0.5 + offset(rng)) * CELL;
            all.push(foot);
        }
        let mut beam = cuboid(
            3,
            CELL * DVec3::new(span as f64 + 0.5, 1.5, 0.5),
            8. + rng.draw(16) as f64,
            Z * (0.5 * CELL),
            O,
        );
        beam.gravity = -9.81 * Z;
        all.push(beam);
        for (id, x) in [(4, -1.75), (5, 1.75), (13, 0.)] {
            let mut load = voxels(id, false, [(IVec3::ZERO, random_state(rng, Face::NegZ))]);
            let q = DQuat::from_rotation_z(rng.draw(628) as f64 / 100.);
            load.pose.rotation = q;
            load.pose.translation =
                CELL * (DVec3::new(x, offset(rng), 1.) - q * DVec3::new(0.5, 0.5, 0.));
            all.push(load);
        }
        let mut bodies = self.arrange(rng, all);
        c.stage = "bearing";
        if !confirm(c, &bodies, Verdict::Stable, None) {
            return;
        }
        let mut world = World::default();
        let start = bodies.clone();
        for i in 0..4 {
            let f = traverse::step(c, &mut world, &mut bodies);
            if i == 0 {
                first_contact(c, &f);
            }
            equilibrium(c, &f, &start);
        }
        c.stage = "rest";
        replay::observe(c, &mut world, &mut bodies);
        c.stage = "release";
        bodies.retain(|b| !matches!(b.id, 1 | 12));
        if !confirm(c, &bodies, Verdict::Unstable, None) {
            return;
        }
        let f = traverse::step(c, &mut world, &mut bodies);
        release(c, &f);
        geometry::check_frame(c, &f);
        let beam = bodies.iter().find(|b| b.id == 3).unwrap();
        c.require("tips-to-cut", 3, !beam.sleeping && beam.angular.y < -1e-8);
        c.require(
            "no-ghost",
            1,
            f.contacts
                .iter()
                .all(|r| !matches!(r.first, 1 | 12) && !matches!(r.second, 1 | 12)),
        );
        c.require("window-complete", 3, c.tick == replay::WINDOW + 5);
    }
}

fn random_state(rng: &mut Sequence, base: Face) -> StateId {
    let kind = [
        ShapeKind::Ramp,
        ShapeKind::InnerCorner,
        ShapeKind::OuterCorner,
    ][rng.draw(3)];
    StateId::for_orientation(
        kind,
        Orientation {
            base,
            spin: Spin::ALL[rng.draw(4)],
        },
    )
}

fn offset(rng: &mut Sequence) -> f64 {
    (rng.draw(39) as f64 - 19.) * 0.01
}

pub(super) fn register(out: &mut Vec<Case>) {
    out.extend(
        (0..32)
            .chain([168, 206, 38, 42, 90, 208])
            .map(|seed| Sample::new(seed).case()),
    );
    out.push(overhang());
}

pub(crate) fn overhang() -> Case {
    let overhang = Sample { seed: 2, keep: 0 };
    Case::new(
        "PVS-OVERHANG-001",
        overhang.params(),
        Tier::Full,
        move |c| {
            overhang.drop(c, &mut Sequence(overhang.seed), false);
        },
    )
}

#[test]
fn reduction_preserves_impact_and_rejects_other_failures() {
    fn inject(s: Sample, stage: &'static str, id: u64) -> Checks {
        let (mut bodies, gap) = s.initial_drop(&mut Sequence(s.seed));
        let mut world = World::default();
        let mut c = Checks::default();
        c.stage = stage;
        for k in 1..=20 {
            let f = world.step(&mut c, &mut bodies);
            if let Some(r) = f.contacts.first() {
                let time = r.time + 1e-4;
                let k = k as f64;
                c.scalar(
                    "first-fall[m]",
                    id,
                    9.81 * DT * k * (0.5 * (k - 1.) * DT + time),
                    gap,
                    2e-8,
                );
                break;
            }
        }
        c
    }
    let original = Sample::new(2);
    let failure = inject(original, "flight", 2);
    assert_eq!(failure.first_rule, Some("first-fall[m]"));
    assert!(!inject(original, "rocking", 2).reproduces(&failure));
    assert!(!inject(original, "flight", 1).reproduces(&failure));
    let (small, _) = original.reduce(|s| inject(s, "flight", 2).reproduces(&failure));
    assert_eq!(small.keep, 0);
    let parsed = Sample::parse(&small.params()).unwrap();
    assert!(inject(parsed, "flight", 2).reproduces(&failure));
    let (large, gap) = original.initial_drop(&mut Sequence(original.seed));
    let (reduced, gap2) = parsed.initial_drop(&mut Sequence(parsed.seed));
    assert_eq!((large.len(), reduced.len(), gap), (3, 2, gap2));
    for body in reduced {
        let old = large.iter().find(|b| b.id == body.id).unwrap();
        assert!(old.mass.kg > body.mass.kg);
        assert_eq!(old.pose.rotation, body.pose.rotation);
    }
}

use crate::{
    Case, Checks, Tier, cube, once,
    world::{Frame, SUBSTEPS, World},
};
use glam::DVec3;
use isleward_physics::{Body, DT, broad_phase::BroadPhase};

pub const ID: &str = "PVS-GEN-001";

pub(crate) struct Sequence(pub u64);

impl Sequence {
    pub fn draw(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 as u128 * n as u128) >> 64) as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sample {
    seed: u64,
    n: usize,
    extras: usize,
}

impl Sample {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            n: 3 + Sequence(seed).draw(14),
            extras: 3,
        }
    }

    fn params(self) -> String {
        format!(
            "gen=1,seed={},n={},extras={}",
            self.seed, self.n, self.extras
        )
    }

    pub fn parse(params: &str) -> Result<Self, String> {
        let mut fields = params
            .split(',')
            .map(|field| field.split_once('=')?.1.parse::<u64>().ok());
        let (_, Some(Some(seed)), Some(Some(n)), Some(Some(extras))) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err("invalid generated replay".into());
        };
        let original = Self::new(seed);
        let sample = Self {
            seed,
            n: n as usize,
            extras: extras as usize,
        };
        if !(2..=original.n).contains(&sample.n)
            || sample.extras > original.extras
            || sample.params() != params
        {
            return Err("unknown generator or out-of-range replay".into());
        }
        Ok(sample)
    }

    pub fn case(self) -> Case {
        let tier = if self.seed < 2 {
            Tier::Quick
        } else {
            Tier::Full
        };
        Case::new(ID, self.params(), tier, move |c| {
            let scene = Scene::new(self);
            let frame = once(c, scene.bodies.clone());
            scene.check(c, frame);
        })
    }

    pub fn reduce(self, mut reproduces: impl FnMut(Self) -> bool) -> (Self, usize) {
        let mut best = self;
        let mut attempts = 0;
        for extras in 0..self.extras {
            attempts += 1;
            let next = Self { extras, ..best };
            if reproduces(next) {
                best = next;
                break;
            }
        }
        for n in 2..self.n {
            attempts += 1;
            let next = Self { n, ..best };
            if reproduces(next) {
                best = next;
                break;
            }
        }
        (best, attempts)
    }
}

struct Scene {
    bodies: Vec<Body>,
    masses: Vec<f64>,
    axis: DVec3,
    boost: DVec3,
    gap: f64,
    origin: DVec3,
}

impl Scene {
    fn new(sample: Sample) -> Self {
        let mut rng = Sequence(sample.seed);
        let axis = [
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            -DVec3::X,
            -DVec3::Y,
            -DVec3::Z,
        ][rng.draw(6)];
        let side = axis.any_orthonormal_vector();
        let boost = axis * [-30., 0., 30.][rng.draw(3)] + side * rng.draw(4) as f64;
        let origin = DVec3::new(-16., 1.125, -8.5) + axis * rng.draw(12) as f64;
        let gap = [0., 1. / 64., 3. * DT - 1e-6, 3. * DT + 1e-6][(sample.seed % 4) as usize];
        let mut bodies = Vec::new();
        let mut masses = Vec::new();
        // 所有前缀共用原始排列的子序列，删体不消耗或重排后续随机输入。
        let original = Sample::new(sample.seed);
        for i in 0..original.n {
            let kg = [100., 200., 800., 10_000.][rng.draw(4)];
            let (x, v) = if i == 0 { (-gap, 3.) } else { (i as f64, 0.) };
            masses.push(kg);
            bodies.push(cube(i as u64 + 1, kg, origin + x * axis, boost + v * axis));
        }
        for i in 0..original.extras {
            bodies.push(cube(
                100 + i as u64,
                100.,
                origin + (12. + 2. * i as f64) * side,
                -boost,
            ));
        }
        for i in (1..bodies.len()).rev() {
            bodies.swap(i, rng.draw(i + 1));
        }
        masses.truncate(sample.n);
        bodies.retain(|b| {
            b.id <= sample.n as u64 || (100..100 + sample.extras as u64).contains(&b.id)
        });
        Self {
            bodies,
            masses,
            axis,
            boost,
            gap,
            origin,
        }
    }

    fn check(&self, c: &mut Checks, mut f: Frame) {
        let n = self.masses.len();
        let hit = self.gap <= 3. * DT;
        let time = self.gap / 3.;
        let mass = self.masses.iter().sum::<f64>();
        let u = 3. * self.masses[0] / mass;
        let mut pulses = vec![0.; n - 1];
        for row in &f.contacts {
            let (a, b) = (row.first.min(row.second), row.first.max(row.second));
            if !hit || b != a + 1 || b > n as u64 {
                c.require("unexpected-impact", format_args!("{a}:{b}"), false);
                continue;
            }
            c.scalar("impact-time[s]", a, row.time, time, 1e-8 / 3. + 1e-13);
            pulses[a as usize - 1] += row.normal_impulse;
        }
        f.after.sort_by_key(|b| b.id);
        let mut suffix = mass;
        let mut p = DVec3::ZERO;
        for (i, b) in f.after.iter().enumerate() {
            if i >= n {
                c.vector("unrelated-v[m/s]", b.id, b.linear, -self.boost, 0.);
                continue;
            }
            assert_eq!(b.id, i as u64 + 1);
            let (v, x) = if hit {
                (u, i as f64 + u * (DT - time))
            } else if i == 0 {
                (3., 3. * DT - self.gap)
            } else {
                (0., i as f64)
            };
            c.vector(
                "v[m/s]",
                b.id,
                b.linear - self.boost,
                v * self.axis,
                if n == 2 { 1e-8 } else { 1e-6 },
            );
            c.vector(
                "position[m]",
                b.id,
                b.center(),
                self.origin + DT * self.boost + x * self.axis,
                1e-5,
            );
            c.vector("omega[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-6);
            p += self.masses[i] * (b.linear - self.boost);
            suffix -= self.masses[i];
            if i + 1 < n {
                c.scalar(
                    "J[Ns]",
                    b.id,
                    pulses[i],
                    if hit { suffix * u } else { 0. },
                    1e-6,
                );
            }
        }
        c.vector(
            "p[kg.m/s]",
            "chain",
            p,
            3. * self.masses[0] * self.axis,
            1e-9 + 1e-10 * 3. * self.masses[0],
        );
    }
}

pub fn register(out: &mut Vec<Case>) {
    out.extend((0..32).map(|seed| Sample::new(seed).case()));
    out.push(Case::new(
        "PVS-GUARD-001",
        "input=invalid",
        Tier::Full,
        |c| {
            let mut bodies = [
                cube(1, 100., DVec3::ZERO, DVec3::X),
                cube(2, 100., DVec3::X, DVec3::ZERO),
            ];
            bodies[1].mass.kg = 0.;
            c.require(
                "reject-before-step",
                2,
                BroadPhase::default().step(&mut bodies, DT).is_err(),
            );
            c.vector("no-partial-step[m]", 1, bodies[0].center(), DVec3::ZERO, 0.);
        },
    ));
    out.push(Case::new(
        "PVS-GUARD-001",
        "input=overlap",
        Tier::Full,
        |c| {
            let d = 1. / 1024.;
            let mut world = World::default();
            let mut bodies = [
                cube(1, 100., DVec3::ZERO, DVec3::ZERO),
                cube(2, 100., DVec3::X * (1. - d), DVec3::ZERO),
            ];
            for tick in 1..=5 {
                let f = world.step(c, &mut bodies);
                c.require("pose-only", tick, f.contacts.is_empty());
                if tick == 1 {
                    assert_eq!(f.audit.substeps.len(), SUBSTEPS + 1);
                    for (step, s) in f.audit.substeps.iter().enumerate() {
                        let depth = d * 0.75_f64.powi(step as i32);
                        c.vector(
                            "remaining-overlap[m]",
                            step,
                            s.before[1].center - s.before[0].center,
                            DVec3::X * (1. - depth),
                            1e-10,
                        );
                    }
                }
                for b in &bodies {
                    c.vector("no-injection[m/s]", b.id, b.linear, DVec3::ZERO, 0.);
                    c.vector("no-spin[rad/s]", b.id, b.angular, DVec3::ZERO, 0.);
                }
            }
            for (i, b) in bodies.iter().enumerate() {
                c.vector(
                    "corrected[m]",
                    b.id,
                    b.center(),
                    DVec3::X * (i as f64 - 0.5 * d),
                    1e-10,
                );
            }
        },
    ));
}

#[test]
fn reduction_preserves_the_failed_rule_and_original_order() {
    let original = Sample::new(12);
    let reproduce = |sample| {
        let scene = Scene::new(sample);
        let mut checks = Checks::default();
        let mut f = once(&mut checks, scene.bodies.clone());
        if scene.masses.len() >= 3 {
            for b in &mut f.after {
                if matches!(b.id, 2 | 3) {
                    b.linear += scene.axis * (if b.id == 2 { 2. } else { -2. } / b.mass.kg);
                }
            }
        }
        scene.check(&mut checks, f);
        checks.first_rule == Some("v[m/s]")
    };
    assert!(reproduce(original));
    let (minimal, attempts) = original.reduce(reproduce);
    assert_eq!((minimal.n, minimal.extras), (3, 0));
    assert!(attempts <= 17);
    let parsed = Sample::parse(&minimal.params()).unwrap();
    assert!(reproduce(parsed));
    let before = Scene::new(original);
    let after = Scene::new(parsed);
    assert!(
        before
            .bodies
            .iter()
            .filter(|b| b.id <= 3)
            .map(|b| (b.id, b.pose, b.linear, b.mass))
            .eq(after
                .bodies
                .iter()
                .map(|b| (b.id, b.pose, b.linear, b.mass)))
    );
    assert!(Sample::parse("gen=1,seed=12,n=1,extras=0").is_err());
}

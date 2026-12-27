use glam::DVec3;
use isleward_physics::{
    Body, Collider, DT, HZ, Mass, Pose,
    broad_phase::LocalTree,
    solver::{
        articulation::{Articulation, GroupStep, Joint, Ship, Stamp, advance_group},
        revolute::{Drive, Link, Motor, Mount, State},
    },
};
use std::{f64::consts::FRAC_PI_2, sync::Arc, time::Instant};

const SIDE: usize = 32;
const WARMUP: usize = 5;
const TICKS: usize = 40;
const SPEED: f64 = FRAC_PI_2;

fn deck(id: u64, position: DVec3, count: usize, uneven: bool) -> Body {
    let half = DVec3::new(2. * count as f64, 4., 0.5);
    let tile = 2. * half / DVec3::new(SIDE as f64, SIDE as f64, 1.);
    let colliders: Arc<[Collider]> = (0..SIDE * SIDE)
        .map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let min = tile * DVec3::new(x as f64, y as f64, 0.) - half;
            let notch = if uneven && (x + y) % 2 == 1 {
                0.125
            } else {
                0.
            };
            Collider::cuboid(min, min + tile - notch * DVec3::Z)
        })
        .collect();
    Body {
        id,
        pose: Pose {
            translation: position,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-half, half, 600.),
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        gravity: DVec3::ZERO,
        sleeping: false,
        prescribed: true,
        colliders,
    }
}

fn mount(base: Body, count: usize, drives: &mut Vec<(u64, Drive)>) -> Ship {
    let id = base.id;
    let half = DVec3::new(0.5, 0.25, 0.25);
    let mut joints = Vec::new();
    let mut states = Vec::new();
    for j in 0..count {
        let member = id + 1 + j as u64;
        let pivot = DVec3::new(4. * j as f64 - 2. * count as f64 + 2., 0., 1.5);
        joints.push(Joint {
            mount: Mount {
                base_id: id,
                pivot,
                axis: DVec3::Z,
                limits: None,
            },
            motor: Motor {
                max_torque: 360.,
                loss_w_per_nm2: 0.001,
            },
            link: Link {
                id: member,
                mass: Mass::cuboid(-half, half, 6.),
                colliders: [Collider::cuboid(-half, half)].into(),
                rest: Pose {
                    translation: pivot,
                    ..Pose::IDENTITY
                },
            },
        });
        states.push((
            member,
            State {
                angle: 0.,
                speed: SPEED,
            },
        ));
        drives.push((
            member,
            Drive {
                target_speed: SPEED,
                available_j: 30.,
            },
        ));
    }
    let rig = Articulation::new(id, joints).unwrap();
    Ship::mounted(
        base,
        rig,
        Stamp {
            id,
            generation: 1,
            tick: 0,
        },
        &states,
    )
    .unwrap()
}

fn verify(step: &GroupStep, islands: usize, count: usize, tick: usize, mut hash: u64) -> u64 {
    assert_eq!(step.roots.len(), islands);
    assert_eq!(step.axes.len(), islands * count);
    assert!(step.contacts.is_empty() && step.limits.is_empty() && step.impact_j == 0.);
    for a in &step.axes {
        assert!((a.state.angle - SPEED * DT * tick as f64).abs() < 1e-9);
        assert!((a.state.speed - SPEED).abs() < 1e-9);
        assert!(a.consumed_j.abs() < 1e-9 && a.member.linear.length() < 1e-9);
        let values = [
            a.state.angle,
            a.state.speed,
            a.consumed_j,
            a.motor_impulse,
            a.braking_j,
            a.loss_j,
        ]
        .into_iter()
        .chain(a.bearing.linear.to_array())
        .chain(a.bearing.angular.to_array())
        .chain(a.member.pose.translation.to_array())
        .chain(a.member.pose.rotation.to_array())
        .chain(a.member.linear.to_array())
        .chain(a.member.angular.to_array());
        for word in std::iter::once(a.member.id).chain(values.map(f64::to_bits)) {
            hash = (hash ^ word).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn measure(islands: usize, count: usize, uneven: bool, rounds: usize) -> u64 {
    let leaves = if uneven { SIDE * SIDE } else { 1 };
    let mut ns = Vec::with_capacity(TICKS * rounds);
    let mut reference = None;
    for _ in 0..rounds {
        let mut ships = Vec::new();
        let mut drives = Vec::new();
        for i in 0..islands {
            let base = deck(
                1 + (i * (count + 1)) as u64,
                DVec3::Y * (10. * i as f64),
                count,
                uneven,
            );
            if i == 0 {
                let tree = LocalTree::new(base.colliders.clone());
                assert_eq!(tree.debug_colliders(SIDE * SIDE).count(), leaves);
            }
            ships.push(mount(base, count, &mut drives));
        }
        let mut trace = 0xcbf29ce484222325;
        for tick in 1..=WARMUP + TICKS {
            let start = Instant::now();
            for ship in &mut ships {
                ship.begin(ship.stamp()).unwrap();
            }
            let step = advance_group(&mut ships, &drives).unwrap();
            let elapsed = start.elapsed().as_nanos();
            if tick > WARMUP {
                ns.push(elapsed);
            }
            trace = verify(&step, islands, count, tick, trace);
        }
        assert_eq!(*reference.get_or_insert(trace), trace);
    }
    let trace = reference.unwrap();
    ns.sort_unstable();
    let samples = ns.len();
    let percentile = |p: usize| ns[(p * samples).div_ceil(100) - 1];
    println!(
        "{{\"case\":\"rotor_group\",\"hz\":{HZ},\"islands\":{islands},\"axes\":{},\"leaves_per_deck\":{leaves},\"warmup\":{WARMUP},\"ticks\":{TICKS},\"rounds\":{rounds},\"samples\":{samples},\"trace\":\"{trace:016x}\",\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"max_ns\":{}}}",
        islands * count,
        percentile(50),
        percentile(95),
        percentile(99),
        percentile(100)
    );
    trace
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let rounds = args
        .next()
        .map_or(Ok(3), |n| n.parse::<usize>())
        .map_err(|e| e.to_string())?;
    if !(1..=10_000).contains(&rounds) || args.next().is_some() {
        return Err("用法：rotor_group [重复轮数 1..10000]".into());
    }
    for (islands, count) in [(5, 20), (20, 15)] {
        let flat = measure(islands, count, false, rounds);
        let uneven = measure(islands, count, true, rounds);
        assert_eq!(flat, uneven, "空载转轴受远处甲板几何影响");
    }
    Ok(())
}

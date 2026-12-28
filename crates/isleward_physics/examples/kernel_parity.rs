use bootstarp_tasks::{TaskLimits, TaskScheduler};
use glam::DVec3;
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::BroadPhase,
    solver::{
        articulation::{Articulation, Joint, Ship, Stamp, advance_mixed},
        revolute::{Drive, Link, Motor, Mount, State},
        small_steps::SmallSteps,
    },
};

fn cube(id: u64, translation: DVec3, half: DVec3, kg: f64) -> Body {
    Body {
        id,
        pose: Pose {
            translation,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-half, half, kg),
        colliders: [Collider::cuboid(-half, half)].into(),
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        gravity: DVec3::ZERO,
        prescribed: false,
        sleeping: false,
    }
}

fn motion(b: &Body) {
    println!(
        "{} {:?} {:?} {:?} {}",
        b.id, b.pose, b.linear, b.angular, b.sleeping
    );
}

fn cargo(broad: &mut BroadPhase, count: u64) {
    let mut solver = SmallSteps::default();
    let mut floor = cube(1, DVec3::ZERO, DVec3::new(256., 8., 0.5), 1000.);
    floor.prescribed = true;
    let mut bodies = vec![floor];
    for i in 0..count {
        let mut b = cube(
            i + 2,
            DVec3::new(i as f64 * 2., 0., 1.125),
            DVec3::splat(0.5),
            2.,
        );
        b.linear = DVec3::Y * 0.75;
        b.gravity = DVec3::NEG_Z * 9.81;
        bodies.push(b);
    }
    for tick in 0..200 {
        match tick {
            24 => bodies[1..].reverse(),
            160 => {
                bodies.remove(0);
            }
            175 => {
                bodies[0].gravity = DVec3::ZERO;
                bodies[0].mass.kg *= 2.;
            }
            _ => {}
        }
        solver.step(broad, &mut bodies, DT).unwrap();
        println!("cargo {count} {tick} {:?}", solver.stats());
        for b in &bodies {
            motion(b);
        }
        for c in solver.impulses() {
            println!("{c:?}");
        }
    }
}

fn rotor(broad: &mut BroadPhase) {
    let hull = cube(1, DVec3::ZERO, DVec3::ONE, 12.);
    let arm = cube(2, DVec3::new(0.5, 0., 2.), DVec3::splat(0.375), 3.);
    let joint = Joint {
        mount: Mount {
            base_id: 1,
            pivot: DVec3::Z * 2.,
            axis: DVec3::Z,
            limits: Some([-0.6, 0.6]),
        },
        motor: Motor {
            max_torque: 12.,
            loss_w_per_nm2: 0.001,
        },
        link: Link {
            id: 2,
            rest: arm.pose,
            mass: arm.mass,
            colliders: arm.colliders,
        },
    };
    let rig = Articulation::new(1, vec![joint]).unwrap();
    let stamp = Stamp {
        id: 1,
        generation: 1,
        tick: 0,
    };
    let mut ship = Ship::new(
        hull,
        rig,
        stamp,
        &[(
            2,
            State {
                angle: 0.,
                speed: 0.,
            },
        )],
    )
    .unwrap();
    for tick in 0..180 {
        ship.begin(Stamp { tick, ..stamp }).unwrap();
        let drive = Drive {
            target_speed: match tick {
                0..60 => 1.5,
                60..120 => -2.,
                _ => 0.003,
            },
            available_j: 4.,
        };
        let (out, _) = advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, drive)],
            &mut [],
            broad,
            true,
        )
        .unwrap();
        println!("rotor {tick} {out:?}");
        motion(ship.hull());
    }
}

fn main() {
    for workers in [1, 3] {
        let pool = TaskScheduler::new(TaskLimits {
            workers,
            background_workers: 0,
            ..TaskLimits::default()
        })
        .unwrap();
        let mut broad = BroadPhase::default();
        broad.set_executor(Some(pool.executor()));
        println!("workers {workers}");
        cargo(&mut broad, 1);
        cargo(&mut broad, 80);
        rotor(&mut broad);
    }
}

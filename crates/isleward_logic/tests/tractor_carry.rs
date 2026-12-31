use glam::{DQuat, DVec3, IVec3};
use isleward_logic::logic::{LogicWorld, Pose, SpatialSnapshot, TractorInput, WorkshopControl};
use isleward_physics::{CELL, DT, HZ};

#[path = "../../../src/scenes/forest.rs"]
pub mod forest;
#[path = "../../../src/scenes/yard.rs"]
pub mod yard;

const START: DVec3 = DVec3::new(1.875, -0.5, 0.);
const HEIGHT: f64 = 6. * CELL;
type Stack = [SpatialSnapshot; 2];

fn check_stack(pair: &Stack, offset: f64) {
    let [base, cargo] = pair;
    let relative = base.pose.local(cargo.pose.translation);
    let error = relative - DVec3::new(offset, 0., HEIGHT);
    assert!(
        error.length() <= 0.001,
        "tick {}, offset {offset}, drift {:?} mm",
        base.tick,
        error * 1000.
    );
}

fn lift(offset: f64) -> (Stack, impl FnMut(DVec3) -> Stack) {
    let mut w = LogicWorld::default();
    let deck = w.spawn(yard::deck(), Pose::IDENTITY).unwrap();
    w.enable_island(deck, IVec3::NEG_Z, DVec3::ZERO).unwrap();
    w.spawn_player(DVec3::new(0.3, -3.75, 0.)).unwrap();
    let [lower, upper] = [START, START + DVec3::new(offset, 0., HEIGHT)].map(|translation| {
        let pose = Pose {
            translation,
            ..Pose::IDENTITY
        };
        w.spawn_rigid(yard::practice_crate().unwrap(), pose, DVec3::ZERO)
            .unwrap()
    });
    w.workshop_control(WorkshopControl::default());
    w.advance_before(w.next_tick() + 45).unwrap();
    let base = w.snapshot(lower).unwrap();
    let hand = base.pose.point(DVec3::new(0., -3., 3.) * CELL);
    w.tractor(TractorInput::Grab {
        target: lower,
        revision: base.structure_revision,
        direction: (hand - w.player().unwrap().eye()).normalize(),
    });
    w.step([]).unwrap();
    let mut aim = move |shift: DVec3| {
        let ray = hand + shift - w.player().unwrap().eye();
        w.tractor(TractorInput::Aim {
            direction: ray.normalize(),
            distance: ray.length(),
            turn: DQuat::IDENTITY,
        });
        w.step([]).unwrap();
        let pair = [lower, upper].map(|id| w.snapshot(id).unwrap());
        assert!(pair[0].grip.is_some() && pair[1].grip.is_none());
        pair
    };
    for tick in -14..150 {
        let phase = std::f64::consts::PI * (f64::from(tick) / 90.).clamp(0., 1.);
        check_stack(&aim(0.4 * (1. - phase.cos()) * DVec3::Z), offset);
    }
    let hover = aim(0.8 * DVec3::Z);
    check_stack(&hover, offset);
    assert!(hover[0].pose.translation.z > 0.7);
    (hover, move |delta| aim(0.8 * DVec3::Z + delta))
}

fn smooth_carry(offset: f64, speed: f64, ramp: f64) {
    let ([initial, _], mut aim) = lift(offset);
    let end = 6. / speed + ramp;
    let mut peak_speed: f64 = 0.;
    let ticks = (end * HZ as f64).round() as u64 + 2 * HZ;
    for tick in 1..=ticks {
        let t = tick as f64 / HZ as f64;
        let distance = if t < ramp {
            speed * 0.5 * t * t / ramp
        } else if t < end - ramp {
            speed * (t - 0.5 * ramp)
        } else {
            6. - speed * 0.5 * (end - t).max(0.).powi(2) / ramp
        };
        let pair = aim(-distance * DVec3::X);
        check_stack(&pair, offset);
        peak_speed = peak_speed.max(-pair[0].linear.x);
        assert!(pair[0].pose.translation.z > 0.7);
        if tick == ticks {
            let travel = initial.pose.translation.x - pair[0].pose.translation.x;
            assert!((travel - 6.).abs() < 0.01, "{travel}");
        }
    }
    assert!(peak_speed > 0.95 * speed);
}

#[test]
fn smooth_four_meters_per_second_carry_keeps_the_stack_aligned() {
    smooth_carry(0., 4., 1.25);
}

#[test]
fn carrying_an_offset_crate_preserves_its_placement() {
    smooth_carry(0.15, 3., 1.);
}

#[test]
fn abruptly_stopping_the_lower_crate_lets_the_upper_slide_off() {
    let (_, mut aim) = lift(0.);
    for tick in 1..150 {
        let t = tick as f64 / HZ as f64;
        let distance = if t < 1. { 1.5 * t * t } else { 3. * (t - 0.5) };
        aim(-distance * DVec3::X);
    }
    let [base, cargo] = aim(-6. * DVec3::X);
    assert!(base.linear.x < -2.9 && cargo.linear.x < -2.9);
    assert!(
        base.pose
            .local(cargo.pose.translation)
            .distance(HEIGHT * DVec3::Z)
            < 0.05
    );
    for _ in 1..2 * HZ {
        aim(-6. * DVec3::X);
    }
    let [base, cargo] = aim(-6. * DVec3::X);
    let center = cargo.pose.point(0.5 * HEIGHT * DVec3::Z);
    assert!(base.pose.translation.z > 0.7);
    assert!(center.x < base.pose.translation.x - 1. && center.z < base.pose.translation.z);
}

#[test]
fn pulling_the_support_down_leaves_the_cargo_in_free_fall() {
    let ([_, cargo], mut aim) = lift(0.);
    for tick in 1..=6 {
        let t = tick as f64 * DT;
        let [base, falling] = aim(-6. * t * DVec3::Z);
        let free = cargo.linear - 9.81 * t * DVec3::Z;
        assert!((falling.linear - free).length() < 1e-8);
        assert!(falling.pose.translation.z > base.pose.translation.z + HEIGHT);
    }
}

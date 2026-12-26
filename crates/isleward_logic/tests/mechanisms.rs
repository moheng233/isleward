use glam::DVec3;
use isleward_logic::logic::mechanisms::{Bench, Cargo, Coupling};
use std::f64::consts::TAU;

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-8, "{a} != {b}");
}

fn table_inertia() -> f64 {
    let square = |size: f64| size.powi(4) / 6.;
    let outside = square(2.) - square(1.75) + square(0.5);
    let middle = square(1.75) - square(0.5);
    let trim = 4. * 0.5 * 0.125 * (0.9375_f64.powi(2) + (0.5 * 0.5 + 0.125 * 0.125) / 12.);
    (outside * 2. * 1200. + middle * (750. + 200.) + trim * (750. - 1200.)) / 8.
}

#[test]
fn motor_is_limited_and_coasts_without_power_then_brakes_and_reverses() {
    let mut bench = Bench::new().unwrap();
    let mut input = bench.input();
    input.rpm = 20;
    input.powered = true;
    let start = bench.step(input).unwrap();
    assert!(start.rpm > 0. && start.rpm < 20.);
    near(start.torque_nm, 360.);
    assert!(start.energy_j > 0. && start.energy_j <= 1800. / 60.);
    for _ in 0..180 {
        bench.step(input).unwrap();
    }
    let running = bench.meter();
    near(running.rpm, 20.);
    input.powered = false;
    input.rpm = 0;
    for _ in 0..120 {
        let coast = bench.step(input).unwrap();
        near(coast.rpm, 20.);
        near(coast.torque_nm, 0.);
        near(coast.energy_j, running.energy_j);
    }
    input.powered = true;
    let brake = bench.step(input).unwrap();
    assert!(brake.rpm < 20. && brake.rpm > 0. && brake.torque_nm < 0.);
    let decel = 360. / table_inertia() / TAU;
    near(brake.rpm, 20. - decel);
    input.rpm = -10;
    for i in 1..=240 {
        let m = bench.step(input).unwrap();
        near(m.torque_nm, -360.);
        near(m.rpm, 20. - f64::from(i + 1) * decel);
    }
    near(bench.meter().rpm, 20. - 241. * decel);
    let reach = (30. / decel).ceil() as i32;
    assert_eq!(reach, 265);
    for i in 242..=reach {
        near(
            bench.step(input).unwrap().rpm,
            (20. - f64::from(i) * decel).max(-10.),
        );
    }
    near(bench.meter().rpm, -10.);
    near(bench.step(input).unwrap().torque_nm, 0.);
}

#[test]
fn loose_cargo_falls_hits_the_turntable_and_is_carried_by_friction_only() {
    for cargo in [Cargo::Timber, Cargo::Steel] {
        let mut bench = Bench::new().unwrap();
        let mut input = bench.input();
        input.powered = true;
        input.rpm = 15;
        for _ in 0..150 {
            bench.step(input).unwrap();
        }
        let before = bench.meter();
        let initial = bench.snapshots();
        assert_eq!(initial.len(), 2);
        input.cargo = Some(cargo);
        let fall = bench.step(input).unwrap();
        near(fall.load_n, before.load_n);
        let dropped = bench.snapshots();
        let item = &dropped[2];
        let mass = item.free_mass.unwrap();
        near(
            mass,
            6. * 6.
                * 5.
                * if cargo == Cargo::Steel {
                    2.34375
                } else {
                    0.390625
                },
        );
        near(item.linear.z, -9.81 / 60.);
        near(item.angular.length(), 0.);
        let mut peak = 0f64;
        for _ in 1..240 {
            let step = bench.step(input).unwrap();
            peak = peak.max(step.load_n);
        }
        let steady = bench.meter();
        assert!(peak > steady.load_n);
        near(steady.load_n - before.load_n, 9.81 * mass);
        let landed = bench.snapshots();
        assert!(landed.iter().all(|s| s.tick == steady.tick));
        assert_eq!(landed[2].id, item.id);
        assert!(item.pose.translation.z > landed[2].pose.translation.z);
        near(landed[2].pose.translation.z, 1.);
        near(landed[2].angular.z, 15. * TAU / 60.);
        near(landed[2].linear.length(), 0.);
        input.cargo = None;
        let lifted = bench.step(input).unwrap();
        near(lifted.load_n, before.load_n);
        assert_eq!(bench.snapshots().len(), 2);
        near(item.linear.z, -9.81 / 60.);
    }
}

#[test]
fn cutting_a_powered_loaded_axis_preserves_pose_and_spin_then_the_pad_brakes_it() {
    let mut bench = Bench::new().unwrap();
    let mut input = bench.input();
    input.rpm = 18;
    input.powered = true;
    input.cargo = Some(Cargo::Timber);
    for _ in 0..180 {
        bench.step(input).unwrap();
    }
    let prior = bench.snapshots();
    let used = bench.meter().energy_j;
    near(bench.meter().rpm, 18.);
    input.coupling = Coupling::Free;
    input.powered = false;
    let cut = bench.step(input).unwrap();
    near(cut.energy_j, used);
    near(cut.load_n, 0.);
    assert!(cut.rpm > 0. && cut.rpm < 18.);
    let detached = bench.snapshots();
    for (a, b) in prior.iter().zip(&detached) {
        assert_eq!(a.id, b.id);
        let angle = (a.pose.rotation * b.pose.rotation.conjugate())
            .to_scaled_axis()
            .length();
        assert!(angle <= TAU * 18. / 3600. + 1e-10);
    }
    for _ in 0..150 {
        bench.step(input).unwrap();
    }
    near(bench.meter().rpm, 0.);
    input.coupling = Coupling::Bearing;
    let passive = bench.step(input).unwrap();
    assert!(passive.load_n > 0.);
    near(passive.load_n, (676.171875 + 70.3125) * 9.81);
    near(passive.energy_j, used);
    input.coupling = Coupling::Motor;
    input.powered = true;
    let started = bench.step(input).unwrap();
    assert!(started.rpm > 0. && started.rpm < 18.);
    assert_eq!(bench.snapshots()[1].id, prior[1].id);
    assert_eq!(bench.snapshots()[0].linear, DVec3::ZERO);
}

#[test]
fn invalid_controls_do_not_charge_publish_or_advance() {
    let mut bench = Bench::new().unwrap();
    let mut input = bench.input();
    let before = bench.step(input).unwrap();
    input.cargo = Some(Cargo::Steel);
    input.coupling = Coupling::Bearing;
    input.powered = true;
    assert!(bench.step(input).is_err());
    input.coupling = Coupling::Motor;
    input.rpm = i16::MIN;
    assert!(bench.step(input).is_err());
    assert_eq!(bench.meter(), before);
    assert_eq!(bench.snapshots().len(), 2);
    assert_eq!(bench.step(bench.input()).unwrap().tick, before.tick + 1);
}

#[test]
fn swaps_under_power_and_repeated_detach_keep_each_published_tick_consistent() {
    let mut bench = Bench::new().unwrap();
    let mut input = bench.input();
    let mut last = bench.step(input).unwrap();
    let base = bench.snapshots();
    let mut previous = None;
    for (speed, cargo, kg) in [
        (30, Cargo::Timber, 70.3125),
        (-30, Cargo::Steel, 421.875),
        (7, Cargo::Timber, 70.3125),
        (-13, Cargo::Steel, 421.875),
    ] {
        input.rpm = speed;
        input.cargo = Some(cargo);
        input.coupling = Coupling::Motor;
        input.powered = true;
        let mut current = None;
        for i in 0..720 {
            let m = bench.step(input).unwrap();
            assert_eq!(m.tick, last.tick + 1);
            assert!((0.0..=1800.).contains(&m.power_w));
            near(m.energy_j - last.energy_j, m.power_w / 60.);
            near(m.payload_kg, kg);
            assert!(m.torque_nm.abs() <= 360. + 1e-10);
            let states = bench.snapshots();
            assert_eq!(states.len(), 3);
            assert_eq!((states[0].id, states[1].id), (base[0].id, base[1].id));
            assert!(states.iter().all(|s| s.tick == m.tick));
            assert_ne!(Some(states[2].id), previous);
            assert_eq!(states[2].id, *current.get_or_insert(states[2].id));
            if i >= 660 {
                near(m.rpm, f64::from(speed));
                near(m.load_n, (676.171875 + kg) * 9.81);
                near(states[2].angular.z, f64::from(speed) * TAU / 60.);
                near(states[2].linear.length(), 0.);
                near(states[2].pose.translation.z, 1.);
            }
            last = m;
        }
        previous = current;
        input.coupling = Coupling::Free;
        input.powered = false;
        for _ in 0..240 {
            let m = bench.step(input).unwrap();
            near(m.load_n, 0.);
            near(m.energy_j, last.energy_j);
            last = m;
        }
        near(last.rpm, 0.);
        input.coupling = Coupling::Bearing;
        last = bench.step(input).unwrap();
        near(last.load_n, (676.171875 + kg) * 9.81);
    }
}

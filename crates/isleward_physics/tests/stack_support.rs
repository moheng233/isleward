use glam::{DQuat, DVec2, DVec3, IVec3};
use isleward_physics::{
    DT, Pose, TreeBody,
    broad_phase::BroadPhase,
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision},
    },
};
use voxel::{MaterialId, Symbol, VoxelModel};

fn practice_crate() -> Geometry {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for z in 0..6 {
        for y in -3..3 {
            for x in -4..4 {
                let slot = match (x, y, z) {
                    (-1 | 0, -3, 3 | 4) | (-4 | 3, -3 | 2, 0 | 5) => 34,
                    (-4 | 3, -3 | 2, _) | (_, -3 | 2, 0 | 5) | (-4 | 3, _, 0 | 5) => 22,
                    _ => 33,
                };
                edit.set(IVec3::new(x, y, z), Symbol::cube(slot)).unwrap();
            }
        }
    }
    edit.publish();
    Geometry::compile(&model.snapshot(), None, |MaterialId(slot)| match slot {
        22 => 750.,
        33 => 200.,
        34 => 1200.,
        _ => 1000.,
    })
}

fn body(id: u64, geometry: &Geometry, translation: DVec3, yaw: f64) -> TreeBody {
    TreeBody {
        id,
        pose: Pose {
            translation,
            rotation: DQuat::from_rotation_z(yaw),
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: geometry.mass(),
        colliders: geometry.sourced_tree(GridKey(id), Revision::new(1), Generation(id), [], None),
        prescribed: id == 1,
        gravity: if id == 1 {
            DVec3::ZERO
        } else {
            -9.81 * DVec3::Z
        },
        sleeping: false,
    }
}

fn dropped_crates(x: f64, y: f64, yaw: f64) -> [TreeBody; 3] {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(
        IVec3::new(-32, -24, -4),
        IVec3::new(31, 23, -1),
        Symbol::cube(34),
    )
    .unwrap();
    edit.publish();
    let deck = Geometry::compile(&model.snapshot(), None, |_| 1200.);
    let cargo = practice_crate();
    assert_eq!(cargo.mass().kg, 196.09375);
    let origin = DVec3::new(1.875, -0.5, 0.);
    let drop = DVec3::new(x, y, 0.75 + 0.15);
    [
        body(1, &deck, DVec3::ZERO, 0.),
        body(2, &cargo, origin, 0.),
        body(3, &cargo, origin + drop, yaw),
    ]
}

#[test]
fn offset_workshop_crate_does_not_sink_into_its_support_after_landing() {
    let mut bodies = dropped_crates(0.03, 0.02, 0.07);
    let mut world = BroadPhase::default();
    let mut advance = |ticks| {
        for _ in 0..ticks {
            world.step(&mut bodies, DT).unwrap();
        }
        let [_, lower, upper] = &bodies;
        lower.pose.local(upper.center()).z - lower.mass.center.z
    };
    let h20 = advance(20);
    let h180 = advance(180 - 20);
    assert!(h20 - h180 <= 1e-3, "relative height: {h20} -> {h180} m");
}

#[test]
fn aligned_workshop_crates_keep_contact_impulse_peaks_stable_after_landing() {
    let mut bodies = dropped_crates(0., 0., 0.);
    let limit = 0.05 * bodies[2].mass.kg * bodies[2].gravity.length() * DT;
    let mut world = BroadPhase::default();
    let awake = |b: &[TreeBody; 3]| !b[1].sleeping && !b[2].sleeping;
    let mut previous = None;
    let mut max_jump = DVec2::ZERO;
    let mut comparisons = 0;
    let mut invalid_tick = None;
    for tick in 1..=180 {
        let was_awake = awake(&bodies);
        let frame = world.step_with_contact_debug(&mut bodies, DT).unwrap();
        if tick < 20 || !was_awake || !awake(&bodies) {
            previous = None;
            continue;
        }
        let mut peak = DVec2::ZERO;
        for c in frame.events.iter().chain(&frame.final_contacts) {
            if matches!((c.first, c.second), (2, 3) | (3, 2)) {
                peak.x = peak.x.max(c.normal_impulse);
                peak.y = peak.y.max(c.friction_impulse.length());
            }
        }
        if frame.truncated || peak.x <= 0. || !peak.is_finite() {
            invalid_tick.get_or_insert(tick);
        }
        if let Some(last) = previous.replace(peak) {
            max_jump = max_jump.max((peak - last).abs());
            comparisons += 1;
        }
    }
    assert_eq!(invalid_tick, None, "missing support or incomplete contacts");
    assert!(comparisons > 0, "no consecutive awake samples");
    assert!(
        max_jump.max_element() <= limit,
        "normal and friction peak jumps {max_jump} N·s exceed {limit} N·s over {comparisons} pairs"
    );
}

fn landing_impact(s: &isleward_physics::solver::audit::Substep) -> bool {
    let Some((i, row)) = s
        .rows
        .iter()
        .enumerate()
        .find(|(_, r)| (r.net.first, r.net.second) == (2, 3) && r.net.normal_impulse > 0.)
    else {
        return false;
    };
    let velocity = |i: usize| {
        let b = &s.incoming[i];
        b.linear + b.angular.cross(row.net.point - b.center)
    };
    let speed = (velocity(2) - velocity(1)).dot(row.net.normal);
    assert!(
        s.external_dt == 0. || s.impact.as_ref().is_some_and(|h| h.rows.contains(&i)),
        "first load at {} s was not an impact",
        s.time
    );
    assert!(speed < 0. && row.net.normal.z > 0., "landing speed {speed}");
    assert_eq!((row.seed_normal, row.seed_friction), (0., DVec3::ZERO));
    true
}

fn ordinary_support(s: &isleward_physics::solver::audit::Substep) -> DVec2 {
    let mut load = DVec2::ZERO;
    if s.external_dt == 0. {
        return load;
    }
    for row in &s.rows[s.impact.as_ref().map_or(0, |h| h.rows.end)..] {
        let c = &row.net;
        let pair = match (c.first, c.second) {
            (1, 2) => 0,
            (2, 3) => 1,
            _ => panic!("unexpected support {c:?}"),
        };
        load[pair] += c.normal.z * c.normal_impulse + c.friction_impulse.z;
    }
    load
}

fn check_drop_impacts(mut bodies: [TreeBody; 3]) {
    let mut world = BroadPhase::default();
    let awake = |b: &[TreeBody; 3]| !b[1].sleeping && !b[2].sleeping;
    let weight = DVec2::new(2., 1.) * bodies[2].mass.kg * -bodies[2].gravity.z;
    let mut landed = false;
    let mut previous = false;
    let mut consecutive = false;
    let mut impacts = Vec::new();
    for tick in 1..=180 {
        let was_awake = awake(&bodies);
        let audit = world.step_with_audit(&mut bodies, DT).unwrap();
        if tick < 20 {
            landed = landed || audit.substeps.iter().any(landing_impact);
            continue;
        }
        let full = was_awake && awake(&bodies);
        consecutive |= previous && full;
        previous = full;
        if !was_awake {
            continue;
        }
        let mut total = DVec2::ZERO;
        let mut active_dt = 0.;
        for s in &audit.substeps {
            if s.time == 0. && (s.impact.is_some() || s.external_dt == 0.) {
                impacts.push(tick);
            }
            if !s.free[1].applied && !s.free[2].applied {
                continue;
            }
            active_dt += s.external_dt;
            let load = ordinary_support(s);
            assert!(
                load.cmpgt(DVec2::ZERO).all(),
                "T{tick} at {} s: {load} N·s",
                s.time
            );
            total += load;
        }
        let expected = weight * if full { DT } else { active_dt };
        assert!(
            (total - expected).abs().cmple(0.05 * expected).all(),
            "T{tick} ordinary support {total} vs {expected} N·s"
        );
    }
    assert!(landed, "no landing impact");
    assert!(consecutive, "no consecutive awake ticks");
    assert!(impacts.is_empty(), "tick-start impacts {impacts:?}");
}

#[test]
fn aligned_workshop_crates_keep_support_without_repeated_initial_impacts() {
    check_drop_impacts(dropped_crates(0., 0., 0.));
}

#[test]
fn offset_workshop_crates_keep_support_without_repeated_initial_impacts() {
    check_drop_impacts(dropped_crates(0.03, 0.02, 0.07));
}

#[test]
fn a_new_downward_velocity_on_a_loaded_crate_causes_an_initial_impact() {
    let mut bodies = dropped_crates(0., 0., 0.);
    let mut world = BroadPhase::default();
    for _ in 1..20 {
        world.step_with_audit(&mut bodies, DT).unwrap();
    }
    let before = world.step_with_audit(&mut bodies, DT).unwrap();
    assert!(!bodies[1].sleeping && !bodies[2].sleeping);
    let last = before
        .substeps
        .iter()
        .rfind(|s| s.time < DT || !s.rows.is_empty())
        .unwrap();
    assert!(ordinary_support(last).y > 0.);
    bodies[2].linear.z -= 1.;
    let audit = world.step_with_audit(&mut bodies, DT).unwrap();
    assert!(
        audit
            .substeps
            .iter()
            .take_while(|s| s.time == 0.)
            .any(landing_impact)
    );
}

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

#[test]
fn a_pressed_crate_resolves_the_same_corner_once_per_entry() {
    // 练习场重力枪按压滑动第 186 刻，取牵引施加后的自由状态。
    let [deck, _, _] = dropped_crates(0., 0., 0.);
    let cargo = practice_crate();
    let mut lower = body(
        9,
        &cargo,
        DVec3::new(
            1.8529158518324156,
            -0.5324317826813072,
            0.005121079757430036,
        ),
        0.,
    );
    lower.pose.rotation = DQuat::from_xyzw(
        0.0005455624913355836,
        -0.004694624173014475,
        -0.005854712630505596,
        0.9999716922020625,
    );
    lower.linear = DVec3::new(
        0.008561771398470225,
        0.005981490596733709,
        -0.03277881609593149,
    );
    lower.angular = DVec3::new(
        0.07985846297664279,
        0.12231741202414532,
        0.08727529920144454,
    );
    let mut upper = body(
        10,
        &cargo,
        DVec3::new(1.8470697669328673, -0.46881956212514325, 0.7570344699604532),
        0.,
    );
    upper.pose.rotation = DQuat::from_xyzw(
        -0.001389539937089188,
        -0.00541589377750677,
        0.037560280577781484,
        0.9992787211765656,
    );
    upper.linear = DVec3::new(-1.7398336534760483, 0.7923709913850363, -2.772459938980889);
    upper.angular = DVec3::new(
        -0.29260890482004864,
        -0.05953432249891394,
        0.04842920658838215,
    );
    upper.gravity = DVec3::ZERO;

    let mut bodies = [deck, lower, upper];
    let audit = BroadPhase::default()
        .step_with_audit(&mut bodies, DT)
        .unwrap();
    let tip = DVec3::new(-0.5, 0.375, 0.75);
    let mut rebounded = false;
    let mut entries = [0; 2];
    let mut impacts = Vec::new();
    for pair in audit.substeps.windows(2) {
        let (prev, hit) = (&pair[0], &pair[1]);
        // 甲板击中同侧底角后，上角与上箱从正间隙再次闭合。
        let foot = prev.before[1].pose.point(tip.with_z(0.));
        rebounded |= prev.rows.iter().any(|r| {
            let c = r.net;
            (c.first, c.second) == (1, 9)
                && c.normal_impulse > 0.
                && c.point.abs_diff_eq(foot, 1e-9)
        });
        if !prev
            .sweep_pairs
            .iter()
            .any(|p| p.contains(&(9, 1)) && p.contains(&(10, 1)))
        {
            continue;
        }
        let corner = hit.before[1].pose.point(tip);
        let local = hit.before[2].pose.local(corner);
        if local.z.abs() > 1e-9 || local.x.abs() >= 0.5 || local.y.abs() >= 0.375 {
            continue;
        }
        let start = prev.before[1].pose.point(tip);
        let gap = -prev.before[2].pose.local(start).z;
        assert!(gap > 1e-9, "repeated arrival at {} from {gap}", hit.time);
        assert_eq!(hit.time - prev.time, prev.drift_dt);
        assert_eq!(hit.external_dt, 0.);
        entries[usize::from(rebounded)] += 1;
        let mut normal = 0.;
        let mut dp = [DVec3::ZERO; 2];
        for row in &hit.rows {
            let c = row.net;
            let impulse = c.normal * c.normal_impulse + c.friction_impulse;
            if (c.first, c.second) == (1, 9) {
                dp[0] += impulse;
                continue;
            }
            assert_eq!((c.first, c.second), (9, 10));
            dp[0] -= impulse;
            dp[1] += impulse;
            if row.leaves == [1, 1] && c.point.abs_diff_eq(corner, 1e-9) && c.normal_impulse > 0. {
                let [a, b] = [1, 2].map(|i| {
                    let m = hit.before[i];
                    m.linear + m.angular.cross(c.point - m.center)
                });
                assert!((b - a).dot(c.normal) < 0.);
                normal += c.normal_impulse;
            }
        }
        impacts.push((hit.time, gap, normal, dp));
        for (slot, j) in [(1, dp[0]), (2, dp[1])] {
            let measured =
                bodies[slot].mass.kg * (hit.solved[slot].linear - hit.before[slot].linear);
            assert!(
                (measured - j).length() < 1e-9,
                "{}: {measured:?} vs {j:?}",
                hit.time
            );
        }
        assert!(
            normal > 0.,
            "unresolved corner, (t, gap, Jn, Δp)={impacts:?}, rows={:?}",
            hit.rows
        );
    }
    assert_eq!(entries, [1, 1]);

    // 甲板再次传力时，上箱左前底角始终投在下箱顶面内。
    let front = DVec3::new(-0.5, -0.375, 0.);
    let mut carried = false;
    let mut drift = 0.;
    let mut external = 0.;
    for s in &audit.substeps {
        assert_eq!(s.time, drift);
        drift += s.drift_dt;
        external += s.external_dt;
        let [a, b] = [s.before[1], s.before[2]];
        let point = b.pose.point(front);
        let p = a.pose.local(point);
        assert!(p.x.abs() < 0.5 && p.y.abs() < 0.375);
        assert!(p.z >= 0.75 - 1e-9, "missed front at {}: {p:?}", s.time);
        let mut dp = [DVec3::ZERO; 2];
        for row in &s.rows {
            let c = row.net;
            let j = c.normal * c.normal_impulse + c.friction_impulse;
            if (c.first, c.second) == (1, 9) {
                dp[0] += j;
                continue;
            }
            assert_eq!((c.first, c.second), (9, 10));
            dp[0] -= j;
            dp[1] += j;
            if c.normal_impulse > 0. && c.point.abs_diff_eq(point, 1e-9) {
                let [u, v] = [a, b].map(|m| m.linear + m.angular.cross(point - m.center));
                carried |= (v - u).dot(c.normal) < 0.;
            }
        }
        for (slot, j) in [(1, dp[0]), (2, dp[1])] {
            let body = &bodies[slot];
            let dv = s.solved[slot].linear - s.incoming[slot].linear - body.gravity * s.external_dt;
            assert!(
                (body.mass.kg * dv - j).length() < 1e-9,
                "{}: {slot}",
                s.time
            );
        }
    }
    assert_eq!((drift, external), (DT, DT));
    assert!(carried);
}

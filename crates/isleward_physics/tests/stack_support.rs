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

use super::*;

#[derive(Clone, Copy, Debug)]
enum Deck {
    Whole,
    Tiles,
    Uneven,
}

fn plate(style: Deck, velocity: DVec3, free: bool) -> Body {
    let lo = DVec3::new(-40., -40., -0.5);
    let hi = DVec3::new(40., 40., 0.);
    let mut deck = floor([Collider::cuboid(lo, hi)]);
    if !matches!(style, Deck::Whole) {
        let mut tiles = Vec::with_capacity(400);
        for x in -10..10 {
            for y in -10..10 {
                let z = if matches!(style, Deck::Uneven) && (x + y) % 2 != 0 {
                    -0.75
                } else {
                    -0.5
                };
                let (x, y) = (4. * f64::from(x), 4. * f64::from(y));
                tiles.push(brick([x, y, z], [x + 4., y + 4., 0.]));
            }
        }
        deck.colliders = tiles.into();
    }
    deck.mass = Mass::cuboid(lo, hi, 640_000.);
    deck.prescribed = !free;
    deck.linear = velocity;
    deck
}

fn ballast(split: bool, velocity: DVec3) -> Body {
    let half = DVec3::new(0.5, 0.375, 0.375);
    let mut load = cargo(half, DVec3::new(1.875, -0.5, 0.));
    load.mass = Mass::cuboid(-half, half, 420.).combined(Mass::cuboid(
        DVec3::new(-0.125, -0.375, -0.125),
        DVec3::new(0.125, -0.25, 0.25),
        16.,
    ));
    if split {
        load.colliders = [
            brick([-0.5, -0.375, -0.375], [0., 0., 0.375]),
            brick([0., -0.375, -0.375], [0.5, 0., 0.375]),
            brick([-0.5, 0., -0.375], [0., 0.375, 0.375]),
            brick([0., 0., -0.375], [0.5, 0.375, 0.375]),
        ]
        .into();
    }
    load.pose.rotation = DQuat::from_rotation_z(0.17);
    load.linear = velocity + 16. * Y;
    load
}

fn on_footprint(leaf: &Collider, local: DVec3) -> bool {
    (leaf.min.x - EPS..=leaf.max.x + EPS).contains(&local.x)
        && (leaf.min.y - EPS..=leaf.max.y + EPS).contains(&local.y)
}

fn verify_slide(scene: &[Body], audit: &StepAudit, warm: bool) {
    for s in &audit.substeps {
        let pose = |id| s.before.iter().find(|b| b.id == id).unwrap().pose;
        for row in &s.rows {
            let n = normal_from(row, 1);
            let p = row.net.point;
            let face = pose(1);
            assert!(n.distance(face.rotation * Z) < 1e-7, "side impact: {row:?}");
            let offset = face.local(p).z / n.dot(face.rotation * Z) * n;
            for (id, anchor) in [(1, p - offset), (2, p + offset)] {
                let piece = &by_id(scene, id).colliders[row.leaves[side(row, id)]];
                let local = pose(id).local(anchor);
                assert!(
                    on_footprint(piece, local),
                    "id={id} local={local:?} {piece:?}: {row:?}"
                );
            }
            if !warm {
                assert_eq!((row.seed_normal, row.seed_friction), (0., ZERO));
            }
        }
    }
}

fn slide(velocity: DVec3, free: bool) {
    for warm in [false, true] {
        for reverse in [false, true] {
            let mut reference = [plate(Deck::Whole, velocity, free), ballast(false, velocity)];
            if reverse {
                reference.reverse();
            }
            let mut control = Run::with_warm_start(warm);
            let trace = std::array::from_fn::<_, 3, _>(|_| {
                let audit = control.step(&mut reference);
                verify_slide(&reference, &audit, warm);
                reference.clone()
            });
            for (style, split) in [
                (Deck::Tiles, true),
                (Deck::Whole, true),
                (Deck::Tiles, false),
                (Deck::Uneven, false),
                (Deck::Uneven, true),
            ] {
                let mut pair = [plate(style, velocity, free), ballast(split, velocity)];
                if reverse {
                    pair.reverse();
                    for b in &mut pair {
                        Arc::make_mut(&mut b.colliders).reverse();
                    }
                }
                let mut run = Run::with_warm_start(warm);
                for (tick, expected) in trace.iter().enumerate() {
                    let audit = run.step(&mut pair);
                    verify_slide(&pair, &audit, warm);
                    for (a, b) in pair.iter().zip(expected) {
                        let delta = a.pose.rotation * b.pose.rotation.conjugate();
                        assert!(
                            a.pose.translation.abs_diff_eq(b.pose.translation, 1e-7)
                                && delta.xyz().length() * 2. < 1e-7
                                && a.linear.abs_diff_eq(b.linear, 1e-7)
                                && a.angular.abs_diff_eq(b.angular, 1e-7)
                                && a.sleeping == b.sleeping,
                            "{style:?} split={split} warm={warm} reversed={reverse} tick={tick} id={} delta x={:?} v={:?} w={:?}",
                            a.id,
                            a.pose.translation - b.pose.translation,
                            a.linear - b.linear,
                            a.angular - b.angular
                        );
                    }
                }
                let (a, b) = (by_id(&pair, 1), by_id(&pair, 2));
                assert!(a.pose.local(b.center()).y > 0. && (b.linear - a.linear).y > 15.);
            }
        }
    }
}

#[test]
fn split_cargo_crosses_a_fixed_deck_like_a_solid_box() {
    slide(ZERO, false);
}

#[test]
fn split_cargo_crosses_a_moving_deck_like_a_solid_box() {
    slide(DVec3::new(-9., 4., 6.), false);
}

#[test]
fn free_deck_and_cargo_keep_the_same_recoil_across_seams() {
    slide(DVec3::new(2., -3., 0.), true);
}

fn crossing(gap: f64) -> [Body; 2] {
    let deck = floor([
        brick([-1., -1., -0.25], [1., -gap, 0.]),
        brick([-1., gap, -0.5], [1., 1., 0.]),
    ]);
    let mut load = cargo(DVec3::new(0.03125, 0.0078125, 0.00390625), -0.03125 * Y);
    load.linear = 16. * Y;
    [deck, load]
}

fn cross(gap: f64) {
    orders(crossing(gap), |scene| {
        for warm in [true, false] {
            let mut pair = scene.clone();
            let audit = Run::with_warm_start(warm).step(&mut pair);
            verify_slide(&pair, &audit, warm);
            let first = &audit.substeps[0];
            assert!(
                first
                    .rows
                    .iter()
                    .any(|r| r.net.normal_impulse > REPORT_IMPULSE_NS)
            );
            assert!(first.rows.iter().all(|r| r.net.point.y < -gap));
            let next = audit.substeps.iter().find(|s| s.time == DT / 4.).unwrap();
            let y = next.before.iter().find(|m| m.id == 2).unwrap().center.y;
            assert!((0.066..0.067).contains(&(y + 0.03125)) && y > gap + 0.0078125);
            assert!(!next.rows.is_empty() && next.rows.iter().all(|r| r.net.point.y > gap));
            let loaded = next.rows.iter().any(|r| r.seed_normal > REPORT_IMPULSE_NS);
            assert_eq!(loaded, warm && gap == 0., "gap={gap}: {:?}", next.rows);
            if gap != 0. {
                assert!(
                    next.rows
                        .iter()
                        .all(|r| r.seed_normal == 0. && r.seed_friction == ZERO)
                );
            }
        }
    });
}

#[test]
fn continuous_face_transfers_load_over_a_66mm_slide() {
    cross(0.);
}

#[test]
fn a_slot_interrupts_the_same_66mm_slide() {
    cross(0.015625);
}

#[test]
fn no_riser_takes_no_distance_from_a_force_free_slide() {
    let [deck, mut load] = crossing(0.);
    load.gravity = ZERO;
    for shape in [
        floor([brick([-1., -1., -0.25], [1., 1., 0.])]),
        floor([
            brick([-1., -1., -0.25], [1., 0., 0.]),
            brick([-1., 0., -0.25], [1., 1., 0.]),
        ]),
        deck,
    ] {
        orders([shape, load.clone()], |mut scene| {
            let audit = Run::default().step(&mut scene);
            for s in &audit.substeps {
                let m = s.before.iter().find(|m| m.id == 2).unwrap();
                let expected = load.center() + s.time * load.linear;
                assert!(
                    m.center.distance(expected) <= CCD_RESERVE_M,
                    "t={} expected={expected:?} actual={m:?}",
                    s.time
                );
                assert!(m.linear.distance(load.linear) < EPS && m.angular.length() < EPS);
                assert!(
                    s.rows
                        .iter()
                        .all(|r| r.net.normal_impulse <= REPORT_IMPULSE_NS)
                );
            }
            let end = by_id(&scene, 2);
            assert!(end.center().distance(load.center() + DT * load.linear) <= CCD_RESERVE_M);
        });
    }
}

#[test]
fn the_far_lip_cannot_hit_before_the_front_reaches_it() {
    let gap = 0.015625;
    let [deck, load] = crossing(gap);
    let front = load.pose.point(load.colliders[0].max).y;
    let arrival = (gap - front) / load.linear.y;
    assert_eq!(arrival, 0.00244140625);
    for gravity in [load.gravity, ZERO] {
        let mut insert = load.clone();
        insert.gravity = gravity;
        orders([deck.clone(), insert], |mut scene| {
            let audit = Run::default().observe(&mut scene);
            for s in &audit.substeps {
                let m = s.before.iter().find(|m| m.id == 2).unwrap();
                let half = load.colliders[0].max;
                let leading = m.center.y + (m.pose.rotation.conjugate() * Y).abs().dot(half);
                for r in &s.rows {
                    let tile = &by_id(&scene, 1).colliders[r.leaves[side(r, 1)]];
                    if r.net.normal_impulse <= REPORT_IMPULSE_NS {
                        continue;
                    }
                    if normal_from(r, 1).y < -0.99 {
                        assert_eq!(tile.min.y, gap, "wrong side source: {r:?}");
                    }
                    if tile.min.y != gap {
                        continue;
                    }
                    assert!(
                        leading >= gap - SKIN
                            && (gravity != ZERO || s.time >= arrival - SKIN / load.linear.y),
                        "front={leading} far={gap} t*={arrival} gravity={gravity:?}: {r:?}"
                    );
                }
            }
        });
    }
}

#[test]
fn the_slot_load_uses_the_reported_moment_arms() {
    orders(crossing(0.015625), |mut scene| {
        let audit = Run::default().observe(&mut scene);
        check_balance(&scene, &audit.substeps[0]);
    });
}

#[test]
fn a_flat_launch_does_not_hit_the_spin_cap_before_the_far_lip() {
    orders(crossing(0.015625), |mut scene| {
        let audit = Run::default().observe(&mut scene);
        let first = &audit.substeps[0];
        let i = scene.iter().position(|b| b.id == 2).unwrap();
        let angle = first.path[i].angular.length() * (audit.substeps[1].time - first.time);
        let clipped = 2. * (std::f64::consts::FRAC_PI_4 / 2.).atan();
        assert!(
            angle < clipped - EPS,
            "initial drift angle={angle}, clipped={clipped}"
        );
    });
}

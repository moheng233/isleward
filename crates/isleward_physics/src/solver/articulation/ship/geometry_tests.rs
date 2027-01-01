use super::*;
use crate::{
    DT, Mass,
    broad_phase::BroadPhase,
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision},
        contact::Exclusion,
    },
    solver::{
        articulation::Joint,
        revolute::{Link, LinkOf, Motor, Mount, Revolute, TreeLink},
        small_steps::SmallSteps,
    },
};

const ZERO: DVec3 = DVec3::ZERO;
const Z: DVec3 = DVec3::Z;
const STAMP: Stamp = Stamp {
    id: 1,
    generation: 1,
    tick: 0,
};
pub(super) const HOUSING: SourceKey = SourceKey::Part { part: 9, piece: 0 };
pub(super) const IDLE: Drive = Drive {
    target_speed: 0.,
    available_j: 0.,
};

pub(super) fn housing() -> Collider {
    Collider::cuboid(-DVec3::ONE, DVec3::new(1., 1., -0.125))
}

pub(super) fn disk() -> Collider {
    let half = DVec3::new(1., 1., 0.125);
    Collider::cuboid(-half, half)
}

fn far() -> Collider {
    Collider::cuboid(DVec3::splat(4.), DVec3::splat(5.))
}

pub(super) fn compiled(
    id: u64,
    parts: impl IntoIterator<Item = (u64, u32, Collider)>,
) -> LocalTree {
    Geometry::default().sourced_tree(GridKey(id), Revision::new(1), Generation(id), parts, None)
}

fn mounted<G: BodyGeometry>(base: G, member: G) -> Ship<G> {
    rotor(base, member, ZERO, Z, 0.)
}

pub(super) fn rotor<G: BodyGeometry>(
    base: G,
    member: G,
    pivot: DVec3,
    axis: DVec3,
    speed: f64,
) -> Ship<G> {
    let hull = BodyOf {
        id: STAMP.id,
        mass: Mass::cuboid(-DVec3::ONE, DVec3::ONE, 12.),
        pose: Pose::IDENTITY,
        linear: ZERO,
        angular: ZERO,
        gravity: ZERO,
        prescribed: true,
        sleeping: false,
        colliders: base,
    };
    let joint = Joint {
        mount: Mount {
            base_id: hull.id,
            pivot,
            axis,
            limits: None,
        },
        motor: Motor {
            max_torque: 120.,
            loss_w_per_nm2: 0.001,
        },
        link: LinkOf {
            id: 2,
            rest: Pose::IDENTITY,
            mass: Mass::cuboid(disk().min, disk().max, 6.),
            colliders: member,
        },
    };
    let rig = Articulation::new(hull.id, vec![joint]).unwrap();
    Ship::mounted(hull, rig, STAMP, &[(2, State { angle: 0., speed })]).unwrap()
}

fn driven<G: BodyGeometry>(mut ship: Ship<G>, housing: Housing) -> GroupStep<G> {
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    let mask = Exclusion {
        parent: 0,
        housing,
        head_local: Aabb::from(&disk()),
    };
    broad.set_mounts(std::slice::from_ref(&ship));
    broad.sync(&[ship.members()[0].clone(), ship.hull().clone()], 0.);
    assert_eq!(broad.exclusion([1, 0]), Some(mask));
    assert_eq!(
        broad.exclusion([0, 1]),
        Some(Exclusion { parent: 1, ..mask })
    );
    broad.set_mounts(&[] as &[Ship<G>]);
    assert_eq!(broad.exclusion([1, 0]), None);

    let disk_geometry = ship.members()[0].colliders.clone();
    ship.begin(STAMP).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    ship.apply_kicks(&[(2, ZERO, 0.5 * Z)]).unwrap();
    let drive = Drive {
        target_speed: 5.,
        available_j: 20.,
    };
    let (step, frame) = solver
        .advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, drive)],
            &mut [],
            &mut broad,
            true,
        )
        .unwrap();
    assert!(step.contacts.is_empty() && frame.final_contacts.is_empty() && frame.events.is_empty());
    assert_eq!(broad.exclusion([0, 1]), Some(mask));
    assert_eq!(ship.stamp().tick, 1);
    assert_eq!(broad.stats().local_builds, 0);
    let axis = &step.axes[0];
    assert!(axis.member.colliders.same(&disk_geometry));
    assert!(ship.members()[0].colliders.same(&disk_geometry));
    assert_eq!(ship.states().next(), Some((2, axis.state)));
    let delta = 4. * (axis.state.speed - 0.5);
    assert!((delta - 120. * DT).abs() < 1e-9);
    assert!((axis.motor_impulse - delta).abs() < 1e-9);
    assert!((axis.bearing.angular.z + delta).abs() < 1e-9);
    assert!((axis.bearing.linear + 6. * 9.81 * DT * Z).length() < 1e-9);
    assert!((axis.loss_j - 0.001 * 120_f64.powi(2) * DT).abs() < 1e-9);
    let work = 2. * (axis.state.speed.powi(2) - 0.5_f64.powi(2));
    assert!((axis.consumed_j - axis.loss_j - work).abs() < 1e-9);
    assert_eq!((axis.braking_j, step.impact_j), (0., 0.));
    assert!((step.roots[0].on_root.angular.z + delta).abs() < 1e-9);
    assert!((step.roots[0].external.angular.z - 2.).abs() < 1e-9);
    step
}

#[test]
fn raw_and_sourced_mounts_match_through_projection_drive_and_publication() {
    let base = compiled(1, [(9, 0, housing()), (4, 0, far())]);
    let member = compiled(2, [(8, 0, disk())]);
    let head = Aabb::from(&disk());
    let mut raw: Ship = mounted([far(), housing()].into(), [disk()].into());
    raw.set_mount_interface(2, &housing(), head).unwrap();
    assert_eq!(
        raw.set_sourced_mount_interface(2, &base, HOUSING, head),
        Err(Error::Mount)
    );
    let mut tree = mounted(base.clone(), member.clone());
    tree.set_sourced_mount_interface(2, &base, HOUSING, head)
        .unwrap();
    assert_eq!(base.raw_for(HOUSING), Some(Raw(1)));
    let bare: GroupStep = driven(raw, Housing::Raw(Raw(1)));
    let sourced = driven(tree, Housing::Source(HOUSING));
    base.assert_unexported();
    member.assert_unexported();
    let (a, b) = (&bare.axes[0], &sourced.axes[0]);
    assert_eq!(a.state, b.state);
    assert_eq!(a.member.pose, b.member.pose);
    assert_eq!(
        (a.member.linear, a.member.angular),
        (b.member.linear, b.member.angular)
    );
    assert_eq!(
        (a.motor_impulse, a.consumed_j),
        (b.motor_impulse, b.consumed_j)
    );
    assert_eq!(
        (a.bearing.linear, a.bearing.angular),
        (b.bearing.linear, b.bearing.angular)
    );
}

#[test]
fn revolute_brakes_without_crediting_the_dissipated_work_on_both_geometries() {
    let base = compiled(1, [(4, 0, far())]);
    let member = compiled(2, [(8, 0, disk())]);
    let bare: Ship = mounted([far()].into(), [disk()].into());
    let tree = mounted(base.clone(), member.clone());
    let joint = &bare.rig.nodes[0].joint;
    let raw: Link = joint.link.clone();
    let local: TreeLink = tree.rig.nodes[0].joint.link.clone();
    let mut a: Revolute = Revolute::new(joint.mount, raw, joint.motor).unwrap();
    let mut b = Revolute::new(joint.mount, local, joint.motor).unwrap();
    let state = State {
        angle: 0.,
        speed: 2.,
    };
    let drive = Drive {
        target_speed: -5.,
        available_j: 20.,
    };
    let raw = a.step(bare.hull(), state, ZERO, drive).unwrap();
    let local = b.step(tree.hull(), state, ZERO, drive).unwrap();
    assert_eq!(a.inertia(), 4.);
    assert_eq!(a.inertia(), b.inertia());
    assert_eq!(raw.state, local.state);
    assert_eq!(raw.member.pose, local.member.pose);
    assert!(local.member.colliders.same(&member));
    assert!(raw.stop.is_none() && local.stop.is_none());
    assert_eq!(raw.motor_impulse, local.motor_impulse);
    assert_eq!(raw.energy.consumed_j, local.energy.consumed_j);
    assert_eq!(raw.energy.braking_j, local.energy.braking_j);
    assert!((local.motor_impulse + 120. * DT).abs() < 1e-9);
    assert!((local.state.speed - 1.5).abs() < 1e-9);
    assert!((local.energy.braking_j - 3.5).abs() < 1e-9);
    assert!((local.energy.loss_j - 0.24).abs() < 1e-9);
    assert_eq!(local.energy.loss_j, local.energy.consumed_j);
    assert_eq!(local.energy.impact_j, 0.);
    base.assert_unexported();
    member.assert_unexported();
}

fn axial_kick<G: BodyGeometry>(mut ship: Ship<G>) {
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    let impulse = -80. * 7. * Z;
    for expected in [impulse, ZERO] {
        assert!(ship.begin(ship.stamp()).unwrap().is_none());
        if expected != ZERO {
            let dv = impulse / ship.members()[0].mass.kg;
            ship.apply_kicks(&[(2, dv, ZERO)]).unwrap();
        }
        assert_eq!(ship.members()[0].linear, ZERO);
        assert_eq!(ship.members()[0].angular, ZERO);
        let (step, frame) = solver
            .advance_mixed(
                std::slice::from_mut(&mut ship),
                &[(2, IDLE)],
                &mut [],
                &mut broad,
                true,
            )
            .unwrap();
        assert!(ship.pending().is_none());
        assert!(frame.final_contacts.is_empty() && step.contacts.is_empty());
        assert_eq!(step.axes[0].member.linear, ZERO);
        assert_eq!(step.axes[0].state.speed, 0.);
        for load in [
            step.axes[0].bearing,
            step.roots[0].on_root,
            step.roots[0].external,
        ] {
            assert!(
                (load.linear - expected).length() < 1e-10,
                "{load:?} {expected:?}"
            );
            assert_eq!(load.angular, ZERO);
        }
    }
}

#[test]
fn prescribed_axial_kick_reaches_the_bearing_once_without_disk_recoil() {
    let head = Aabb::from(&disk());
    let mut raw: Ship = mounted([housing()].into(), [disk()].into());
    raw.set_mount_interface(2, &housing(), head).unwrap();
    axial_kick(raw);
    let base = compiled(1, [(9, 0, housing())]);
    let member = compiled(2, [(8, 0, disk())]);
    let mut tree = mounted(base.clone(), member.clone());
    tree.set_sourced_mount_interface(2, &base, HOUSING, head)
        .unwrap();
    axial_kick(tree);
    base.assert_unexported();
    member.assert_unexported();
}

#[test]
fn mount_requires_both_current_snapshots_and_rebinds_after_reindexing() {
    let first = compiled(1, [(9, 0, housing())]);
    let next = Geometry::default().sourced_tree(
        GridKey(1),
        Revision::new(2),
        Generation(1),
        [(9, 0, housing()), (4, 0, far())],
        Some((&first, &[4])),
    );
    let child = compiled(2, [(8, 0, disk())]);
    let replacement = Geometry::default().sourced_tree(
        GridKey(2),
        child.snapshot().unwrap().revision,
        Generation(3),
        [(8, 0, disk())],
        None,
    );
    let head = Aabb::from(&disk());
    let mut ship = mounted(first.clone(), child.clone());
    ship.set_sourced_mount_interface(2, &first, HOUSING, head)
        .unwrap();
    let mut broad = BroadPhase::default();
    broad.set_mounts(std::slice::from_ref(&ship));
    let mut pair = [ship.hull().clone(), ship.members()[0].clone()];
    broad.sync(&pair, 0.);
    let expected = Exclusion {
        parent: 0,
        housing: Housing::Source(HOUSING),
        head_local: head,
    };
    assert_eq!(broad.exclusion([0, 1]), Some(expected));
    pair[1].colliders = replacement;
    broad.sync(&pair, 0.);
    assert_eq!(broad.exclusion([0, 1]), None);
    pair[1].colliders = child.clone();
    pair[0].id = 3;
    broad.sync(&pair, 0.);
    assert_eq!(broad.exclusion([0, 1]), None);
    pair[0].id = 1;
    pair[0].colliders = next.clone();
    broad.sync(&pair, 0.);
    assert_eq!(broad.exclusion([0, 1]), None);
    assert_eq!(first.raw_for(HOUSING), Some(Raw(0)));
    assert_eq!(next.raw_for(HOUSING), Some(Raw(1)));

    let mut fresh = mounted(next.clone(), child);
    assert_eq!(
        fresh.set_sourced_mount_interface(2, &first, HOUSING, head),
        Err(Error::Mount)
    );
    let missing = SourceKey::Part { part: 9, piece: 1 };
    assert_eq!(
        fresh.set_sourced_mount_interface(2, &next, missing, head),
        Err(Error::Mount)
    );
    assert_eq!(fresh.mount_pairs().count(), 0);
    fresh
        .set_sourced_mount_interface(2, &next, HOUSING, head)
        .unwrap();
    broad.set_mounts(std::slice::from_ref(&fresh));
    assert_eq!(broad.exclusion([0, 1]), Some(expected));
    let (_, frame) = {
        fresh.begin(STAMP).unwrap();
        advance_mixed(
            std::slice::from_mut(&mut fresh),
            &[(2, IDLE)],
            &mut [],
            &mut broad,
            true,
        )
        .unwrap()
    };
    assert!(frame.final_contacts.is_empty());
    assert!(broad.local(0).same(&next));
    assert_eq!(broad.exclusion([0, 1]), Some(expected));
    first.assert_unexported();
    next.assert_unexported();
    fresh.members()[0].colliders.assert_unexported();
}

#[cfg(not(feature = "avbd"))]
#[test]
fn solver_layout_records_a_joint_once_at_its_anchor() {
    let base = compiled(1, [(9, 0, housing())]);
    let mut ship = mounted(base.clone(), compiled(2, [(8, 0, disk())]));
    ship.set_sourced_mount_interface(2, &base, HOUSING, Aabb::from(&disk()))
        .unwrap();
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    solver.set_layout_debug(true);
    for _ in 0..2 {
        ship.begin(ship.stamp()).unwrap();
        solver
            .advance_mixed(
                std::slice::from_mut(&mut ship),
                &[(2, IDLE)],
                &mut [],
                &mut broad,
                true,
            )
            .unwrap();
        let layout = solver.solver_layout().unwrap();
        let [c] = layout.constraints.as_slice() else {
            panic!("{layout:?}")
        };
        assert_eq!(c.kind, crate::solver::layout::ConstraintKind::Joint);
        assert!(c.bodies.contains(&1) && c.bodies.contains(&2));
        assert!(c.color.is_some() && !c.parallel_batch);
        assert_eq!(c.point, ZERO);
    }
}

#[test]
fn failed_assembly_preserves_publication_and_detachment_releases_the_same_slots() {
    let base = compiled(1, [(9, 0, housing())]);
    let child = compiled(2, [(8, 0, disk())]);
    let mut ship = mounted(base.clone(), child.clone());
    ship.set_sourced_mount_interface(2, &base, HOUSING, Aabb::from(&disk()))
        .unwrap();
    let mut broad = BroadPhase::default();
    let mut solver = SmallSteps::default();
    ship.begin(STAMP).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    let (_, frame) = solver
        .advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, IDLE)],
            &mut [],
            &mut broad,
            true,
        )
        .unwrap();
    assert!(frame.final_contacts.is_empty());
    let mask = broad.exclusion([0, 1]).unwrap();
    let detached = ship.detach(ship.stamp(), 2).unwrap();
    let mut ships = [ship, detached];
    for ship in &mut ships {
        ship.begin(ship.stamp()).unwrap();
    }
    let mut duplicate = [ships[1].hull().clone()];
    assert!(matches!(
        solver.advance_mixed(&mut ships, &[], &mut duplicate, &mut broad, true),
        Err(Error::Input)
    ));
    assert_eq!(broad.exclusion([0, 1]), Some(mask));
    assert!(ships.iter().all(|s| s.stamp().tick == 1));
    assert_eq!(ships[1].hull().pose, duplicate[0].pose);
    let (step, _) = solver
        .advance_mixed(&mut ships, &[], &mut [], &mut broad, true)
        .unwrap();
    assert!(step.contacts.iter().any(|row| row.normal_impulse > 0.));
    assert!(step.axes.is_empty());
    assert_eq!(broad.exclusion([0, 1]), None);
    assert!(broad.local(0).same(&base) && broad.local(1).same(&child));
    assert!(ships.iter().all(|s| s.stamp().tick == 2));
    base.assert_unexported();
    child.assert_unexported();
}

#[test]
fn same_shape_other_source_keeps_its_contact_when_housing_is_fully_excluded() {
    let mut solver = SmallSteps::default();
    let mut broad = BroadPhase::default();
    let child = compiled(2, [(8, 0, disk())]);
    for (tick, other) in [far(), housing(), far()].into_iter().enumerate() {
        let base = compiled(1, [(9, 0, housing()), (4, 0, other)]);
        let mut ship = mounted(base.clone(), child.clone());
        ship.set_sourced_mount_interface(2, &base, HOUSING, Aabb::from(&disk()))
            .unwrap();
        ship.begin(STAMP).unwrap();
        let (_, frame) = solver
            .advance_mixed(&mut [ship], &[(2, IDLE)], &mut [], &mut broad, true)
            .unwrap();
        assert_eq!(frame.final_contacts.is_empty(), tick != 1);
        base.assert_unexported();
        child.assert_unexported();
    }
}

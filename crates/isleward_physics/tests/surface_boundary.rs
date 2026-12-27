use glam::{DVec3, IVec3};
use isleward_physics::{
    Body, CELL, Collider, DT, Mass, Pose, broad_phase::BroadPhase, geometry::Geometry,
};
use voxel::{Shape, Symbol, VoxelModel};

const HALF: f64 = CELL / 4.;
const TOLERANCE_M: f64 = 1e-6;

fn voxels(cells: impl IntoIterator<Item = (IVec3, Symbol)>) -> Vec<Collider> {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (pos, symbol) in cells {
        edit.set(pos, symbol).unwrap();
    }
    edit.publish();
    Geometry::compile(&model.snapshot(), None, |_| 1000.).colliders()
}

fn base(colliders: Vec<Collider>, linear: DVec3) -> Body {
    Body {
        id: 1,
        pose: Pose::IDENTITY,
        linear,
        angular: DVec3::ZERO,
        mass: Mass::default(),
        colliders: colliders.into(),
        prescribed: true,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

fn sweep(base: &Body, start: DVec3, travel: DVec3, face_distance: Option<f64>) {
    let h = DVec3::splat(HALF);
    let probe = Body {
        id: 2,
        pose: Pose {
            translation: start,
            ..Pose::IDENTITY
        },
        linear: base.linear + travel / DT,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-h, h, 1.),
        colliders: vec![Collider::cuboid(-h, h)].into(),
        prescribed: false,
        sleeping: false,
        gravity: DVec3::ZERO,
    };
    let mut bodies = [base.clone(), probe];
    let hits = BroadPhase::default()
        .step_with_diagnostics(&mut bodies, DT)
        .unwrap();
    let shift = base.linear * DT;
    assert!(bodies[0].pose.translation.distance(shift) < TOLERANCE_M);
    let delta = bodies[1].center() - shift - start;
    let Some(distance) = face_distance else {
        assert!(hits.is_empty(), "start={start:?}, hits={hits:?}");
        assert!(
            delta.distance(travel) < TOLERANCE_M,
            "start={start:?}, delta={delta:?}"
        );
        return;
    };
    let gap = distance - HALF;
    let first = hits
        .first()
        .unwrap_or_else(|| panic!("missed face from {start:?}"));
    let impact_distance = first.time * travel.length() / DT;
    assert!(
        (impact_distance - gap).abs() < TOLERANCE_M,
        "start={start:?}, impact={impact_distance}, gap={gap}"
    );
    assert!(
        delta.distance(travel.normalize() * gap) < TOLERANCE_M,
        "start={start:?}, delta={delta:?}, gap={gap}, v={:?}, ω={:?}, first={first:?}",
        bodies[1].linear,
        bodies[1].angular
    );
}

#[test]
fn only_the_missing_cell_allows_passage_across_the_chunked_floor() {
    let hole = IVec3::new(-1, 1, -1);
    let grid = (-4..4).flat_map(|x| (0..4).map(move |y| IVec3::new(x, y, -1)));
    let cells = grid
        .clone()
        .filter(|&p| p != hole)
        .map(|p| (p, Symbol::cube(1)));
    let floor = base(voxels(cells), DVec3::ZERO);
    for p in grid {
        let start = (p.as_dvec3() + DVec3::new(0.5, 0.5, 3.)) * CELL;
        sweep(
            &floor,
            start,
            -DVec3::Z * (5. * CELL),
            (p != hole).then_some(start.z),
        );
    }
}

fn ramp(thin: bool) -> Body {
    let slope = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    let mut cells = Vec::new();
    for x in 0..24 {
        let top = 23 - x;
        for y in -6..6 {
            cells.push((IVec3::new(x, y, -1), Symbol::cube(1)));
            let bottom = if thin { (top - 1).max(0) } else { 0 };
            for z in bottom..top {
                cells.push((IVec3::new(x, y, z), Symbol::cube(1)));
            }
            cells.push((IVec3::new(x, y, top), slope));
        }
    }
    base(voxels(cells), DVec3::ZERO)
}

#[test]
fn only_the_thin_ramp_has_a_transverse_passage_above_its_floor() {
    let travel = DVec3::Y * (16. * CELL);
    let side = 2. * CELL;
    for thin in [true, false] {
        let ramp = ramp(thin);
        let passage = DVec3::new(6.5, -8., 7.5) * CELL;
        sweep(&ramp, passage, travel, (!thin).then_some(side));
        let corner = DVec3::new(6., -8., 17.) * CELL;
        let diagonal = DVec3::new(1., 0., 1.) * CELL;
        sweep(&ramp, corner + diagonal / 3., travel, Some(side));
        sweep(&ramp, corner + diagonal * (7. / 8.), travel, None);
    }
}

#[test]
fn a_one_cell_step_keeps_its_lower_tread_and_vertical_riser() {
    let lower = (-4..4).map(|x| IVec3::new(x, 0, -1));
    let upper = (0..4).map(|x| IVec3::new(x, 0, 0));
    let cells = lower.chain(upper).map(|p| (p, Symbol::cube(1)));
    let step = base(voxels(cells), DVec3::ZERO);
    let start = DVec3::new(-2.5, 0.5, 0.5) * CELL;
    sweep(&step, start, DVec3::X * (8. * CELL), Some(-start.x));
    sweep(&step, start, -DVec3::Z * (2. * CELL), Some(start.z));
}

#[test]
fn prescribed_thin_plate_sweeps_into_a_stationary_probe() {
    let plate = Collider::cuboid(DVec3::new(-0.307, -0.2, -0.2), DVec3::new(-0.304, 0.2, 0.2));
    let travel = DVec3::X * 0.8;
    let moving = base(vec![plate], travel / DT);
    sweep(&moving, DVec3::ZERO, -travel, Some(0.304));
}

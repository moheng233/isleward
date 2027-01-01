use super::*;
use crate::{DT, solver::layout::SolverBackend};

#[test]
fn solver_layout_reports_the_actual_backend_and_clears_old_constraints() {
    let mut solver = SmallSteps::default();
    let mut broad = BroadPhase::default();
    let mut pair = [
        body(11, -DVec3::Z, 0., DVec3::ZERO),
        body(42, DVec3::ZERO, 1., -9.81 * DVec3::Z),
    ];
    solver.set_layout_debug(true);
    solver.step(&mut broad, &mut pair, DT).unwrap();
    let layout = solver.solver_layout().unwrap();
    assert!(layout.merged.is_empty() && !layout.truncated);
    #[cfg(feature = "avbd")]
    {
        assert_eq!(layout.backend, SolverBackend::Avbd);
        assert!(layout.constraints.is_empty());
    }
    #[cfg(not(feature = "avbd"))]
    {
        assert_eq!(layout.backend, SolverBackend::Pgs { workers: 1 });
        let [c] = layout.constraints.as_slice() else {
            panic!("{layout:?}")
        };
        assert!(c.bodies.contains(&11) && c.bodies.contains(&42));
        assert!(c.color.is_some() && !c.parallel_batch);
        assert_eq!(c.kind, crate::solver::layout::ConstraintKind::Contact);
        let last = solver.substeps() - 1;
        let time = last as f64 * (DT / solver.substeps() as f64);
        let points: Vec<_> = solver
            .impulses()
            .iter()
            .filter(|i| i.time == time)
            .map(|i| i.point)
            .collect();
        assert_eq!(points.len(), 4);
        assert_eq!(c.point, points.iter().sum::<DVec3>() / 4.);
        let expected = c.point + DVec3::Y;
        solver.translate_impulses(DVec3::Y);
        assert_eq!(
            solver.solver_layout().unwrap().constraints[0].point,
            expected
        );
    }
    pair[1].pose.translation.z = 4.;
    solver.step(&mut broad, &mut pair, DT).unwrap();
    assert!(solver.solver_layout().unwrap().constraints.is_empty());
    solver.reset();
    assert_eq!(solver.solver_layout(), Some(&Default::default()));
    solver.set_layout_debug(false);
    assert!(solver.solver_layout().is_none());
}

#[cfg(not(feature = "avbd"))]
#[test]
fn solver_layout_counts_one_parallel_manifold_per_box_without_padding() {
    let mut floor = body(1, -DVec3::Z, 0., DVec3::ZERO);
    let half = DVec3::new(320., 1., 0.5);
    floor.colliders = [Collider::cuboid(-half, half)].into();
    let mut bodies = vec![floor];
    for i in 0..137 {
        bodies.push(body(
            i + 2,
            DVec3::X * (i as f64 * 2.),
            1.,
            -9.81 * DVec3::Z,
        ));
    }
    let mut solver = SmallSteps::default();
    solver.set_layout_debug(true);
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            solver
                .step(&mut BroadPhase::default(), &mut bodies, DT)
                .unwrap();
        });
    let layout = solver.solver_layout().unwrap();
    assert_eq!(layout.backend, SolverBackend::Pgs { workers: 2 });
    assert_eq!(layout.constraints.len(), 137);
    let color = layout.constraints[0].color.unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for c in &layout.constraints {
        assert!(c.parallel_batch && c.color == Some(color));
        assert!(c.bodies.contains(&1));
        assert!(seen.insert(*c.bodies.iter().max().unwrap()));
    }
}

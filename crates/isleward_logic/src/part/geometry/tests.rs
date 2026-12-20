use super::*;
use crate::part::{PartConfig, PartRegistry, Placement};
use voxel::{Face, Spin};

fn orientations() -> impl Iterator<Item = Orientation> {
    Face::ALL
        .into_iter()
        .flat_map(|base| Spin::ALL.map(|spin| Orientation { base, spin }))
}

fn cells_in(size: IVec3) -> impl Iterator<Item = IVec3> {
    (0..size.z).flat_map(move |z| {
        (0..size.y).flat_map(move |y| (0..size.x).map(move |x| IVec3::new(x, y, z)))
    })
}

#[test]
fn empty_grip_and_overlapping_occupancy_follow_the_cursor_across_all_orientations() {
    let size = IVec3::new(6, 3, 5);
    let grip = IVec3::new(2, 1, 1);
    let target = IVec3::new(-32, -1, -65);
    let boxes = [
        CellBox {
            min: IVec3::ZERO,
            max: IVec3::new(1, 3, 5),
        },
        CellBox {
            min: IVec3::new(0, 0, 4),
            max: size,
        },
        CellBox {
            min: IVec3::new(5, 1, 0),
            max: size,
        },
    ];
    let def = PartDefinition::new(size, grip, boxes.to_vec(), vec![], None).unwrap();
    let mut registry = PartRegistry::default();
    let kind = registry.register("test:grip", def).unwrap();
    let def = kind.definition();
    let mut last = 0;
    for orientation in orientations() {
        let at = def.place(target, orientation).unwrap();
        assert_eq!(at.orientation(), orientation);
        assert_eq!(at, def.place(target, orientation).unwrap());
        let extent = def.extent(at);
        assert_eq!(extent.min, at.origin());
        assert!(extent.contains(target));
        assert!(!def.occupancy(at).any(|b| b.contains(target)));
        let placement = Placement::new(kind.clone(), target, orientation);
        let resolved = placement.resolve().unwrap();
        let part = registry.instantiate(&mut last, placement).unwrap();
        assert_eq!(resolved.extent(), extent);
        assert_eq!(resolved.origin_vertex(), part.origin_vertex());
        assert_eq!(resolved.orientation(), orientation);
        assert!(resolved.kind().same_definition(&kind));
        assert!(resolved.occupancy().eq(part.occupancy()));
        let [x, y, z] = orientation
            .axes()
            .map(|a| IVec3::from_array(a.map(i32::from)));
        let mut min = target;
        let mut max = target;
        for c in cells_in(size) {
            let delta = c - grip;
            let placed = target + x * delta.x + y * delta.y + z * delta.z;
            min = min.min(placed);
            max = max.max(placed);
            assert_eq!(
                def.occupancy(at).filter(|b| b.contains(placed)).count(),
                boxes.iter().filter(|b| b.contains(c)).count(),
            );
        }
        assert_eq!(
            extent,
            CellBox {
                min,
                max: max + IVec3::ONE
            }
        );
    }
}

#[test]
fn resolved_tree_variants_use_the_same_geometry_and_colors_as_installation() {
    let base = TreeConfig {
        seed: 3,
        height_mm: 5000,
        crown_width_mm: 4000,
        trunk_diameter_mm: 300,
        yaw_deg: 0,
        foliage: [10, 20, 30],
        bark: [40, 50, 60],
    };
    let colored = TreeConfig {
        foliage: [30, 40, 50],
        bark: [50, 60, 70],
        ..base
    };
    let shaped = TreeConfig {
        seed: 99,
        height_mm: 8000,
        yaw_deg: 91,
        ..colored
    };
    let mut registry = PartRegistry::default();
    let kind = registry
        .register("test:tree", PartDefinition::tree(base).unwrap())
        .unwrap();
    let target = IVec3::new(-32, 33, -1);
    let mut placement = Placement::new(kind, target, Orientation::default());
    let original = placement.resolve().unwrap();
    let mut last = 0;
    for params in [colored, shaped] {
        placement.config = PartConfig::Tree(params);
        let preview = placement.resolve().unwrap();
        let installed = registry.instantiate(&mut last, placement.clone()).unwrap();
        assert_eq!(preview.tree_config(), Some(params));
        assert_eq!(preview.tree_config(), installed.tree_config());
        assert_eq!(preview.extent(), installed.extent());
        assert_eq!(
            preview.origin_vertex(),
            target - params.shape().unwrap().root_cell
        );
        assert!(preview.occupancy().eq(installed.occupancy()));
        assert_eq!(
            preview.occupancy().eq(original.occupancy()),
            params == colored
        );
    }
    placement.orientation = orientations()
        .find(|&o| o != Orientation::default())
        .unwrap();
    assert!(placement.resolve().is_err());
    placement.orientation = Orientation::default();
    placement.target = IVec3::splat(i32::MAX);
    assert!(placement.resolve().is_err());
    placement.target = IVec3::splat(i32::MIN);
    assert!(placement.resolve().is_err());
}

#[test]
fn metric_corners_match_grip_center_and_inverse_without_grid_rounding() {
    let size = IVec3::new(4, 1, 7);
    let grip = IVec3::new(3, 0, 2);
    let target = IVec3::new(-65, 33, -11);
    let shape = MeterBox {
        min: DVec3::new(-3., 1., -2.) / 64.,
        max: DVec3::new(41., 11., 57.) / 64.,
    };
    let def = PartDefinition::new(size, grip, vec![], vec![shape], None).unwrap();
    let center = |cell: IVec3| (cell.as_dvec3() + DVec3::splat(0.5)) / 8.;
    for orientation in orientations() {
        let at = def.place(target, orientation).unwrap();
        assert_eq!(def.point(at, center(grip)), center(target));
        assert!(def.occupancy(at).next().is_none());
        let [x, y, z] = orientation
            .axes()
            .map(|a| DVec3::from_array(a.map(f64::from)));
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for corner in cells_in(IVec3::splat(2)) {
            let p = shape.min + (shape.max - shape.min) * corner.as_dvec3();
            let placed = def.point(at, p);
            let d = placed - center(target);
            assert_eq!(center(grip) + DVec3::new(d.dot(x), d.dot(y), d.dot(z)), p);
            min = min.min(placed);
            max = max.max(placed);
        }
        let expected = MeterBox { min, max };
        assert!(def.collision(at).eq([expected]));
        assert!(def.pickup(at).eq([expected]));
    }
}

#[test]
fn explicit_pickup_is_independent_of_collision() {
    let solid = MeterBox {
        min: DVec3::ZERO,
        max: DVec3::splat(0.125),
    };
    let proxy = MeterBox {
        min: solid.max,
        max: DVec3::splat(0.5),
    };
    for pickup in [vec![], vec![proxy]] {
        let def = PartDefinition::new(
            IVec3::ONE,
            IVec3::ZERO,
            vec![],
            vec![solid],
            Some(pickup.clone()),
        )
        .unwrap();
        let at = def.place(IVec3::ZERO, Orientation::default()).unwrap();
        assert!(def.pickup(at).eq(pickup));
        assert!(def.collision(at).eq([solid]));
    }
}

#[test]
fn face_contact_does_not_imply_overlap() {
    let a = CellBox {
        min: -IVec3::ONE,
        max: IVec3::ONE,
    };
    let b = CellBox {
        min: IVec3::X,
        max: IVec3::splat(3),
    };
    assert!(a.contains(a.min) && !a.contains(IVec3::X));
    assert!(!a.intersects(b) && !b.intersects(a));
    assert!(a.intersects(CellBox {
        min: IVec3::ZERO,
        ..b
    }));
    let meters = |b: CellBox| MeterBox {
        min: b.min.as_dvec3() / 8.,
        max: b.max.as_dvec3() / 8.,
    };
    assert!(!meters(a).intersects(meters(b)));
    assert!(meters(a).intersects(MeterBox {
        min: DVec3::X * (0.125 - f64::EPSILON),
        ..meters(b)
    }));
}

#[test]
fn invalid_definition_inputs_are_rejected() {
    let zero = IVec3::ZERO;
    let one = IVec3::ONE;
    for (size, grip) in [(zero, zero), (-one, zero), (one, -one), (one, IVec3::Z)] {
        assert!(PartDefinition::new(size, grip, vec![], vec![], None).is_err());
    }
    for (min, max) in [
        (zero, IVec3::X),
        (one, zero),
        (-one, one),
        (zero, one + IVec3::Y),
    ] {
        assert!(PartDefinition::new(one, zero, vec![CellBox { min, max }], vec![], None).is_err());
    }
    for x in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
        let b = MeterBox {
            min: DVec3::ZERO,
            max: DVec3::new(x, 1., 1.),
        };
        assert!(PartDefinition::new(one, zero, vec![], vec![b], None).is_err());
        assert!(PartDefinition::new(one, zero, vec![], vec![], Some(vec![b])).is_err());
    }
}

#[test]
fn integer_limits_are_checked_before_translation() {
    let size = IVec3::splat(i32::MAX);
    let grip = IVec3::new(i32::MAX - 1, 0, 1);
    let full = CellBox {
        min: IVec3::ZERO,
        max: size,
    };
    let def = PartDefinition::new(size, grip, vec![full], vec![], None).unwrap();
    for orientation in orientations() {
        assert!(def.place(IVec3::splat(i32::MIN), orientation).is_err());
        assert!(def.place(IVec3::splat(i32::MAX), orientation).is_err());
        let at = def.place(IVec3::ZERO, orientation).unwrap();
        assert!(def.occupancy(at).eq([def.extent(at)]));
        assert!(def.extent(at).contains(IVec3::ZERO));
    }
}

#[test]
fn translated_proxies_must_remain_indexable_and_nonempty() {
    let high = IVec3::splat(i32::MAX - 1);
    let low = IVec3::splat(i32::MIN);
    let place = |target, min, max| {
        let b = MeterBox {
            min: DVec3::splat(min),
            max: DVec3::splat(max),
        };
        PartDefinition::new(IVec3::ONE, IVec3::ZERO, vec![], vec![], Some(vec![b]))
            .unwrap()
            .place(target, Orientation::default())
    };
    assert!(place(low, 0., 0.125).is_ok());
    assert!(place(low, -0.125, 0.125).is_err());
    assert!(place(high, 0., 0.1875).is_ok());
    assert!(place(high, 0., 0.25).is_err());
    assert!(place(high, 0., 1e-12).is_err());
}

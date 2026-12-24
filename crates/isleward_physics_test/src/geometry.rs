use glam::{DMat3, DQuat, DVec3, IVec3};
use isleward_physics::{
    CELL, Collider, Mass, Pose,
    broad_phase::{Aabb, LocalTree},
    geometry::Geometry,
    solver::overlaps,
};
use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol, VoxelModel};

const EDGE_M: f64 = 1. / 8.;
const DENSITY_KG_M3: f64 = 768.;
const LENGTH_TOL_M: f64 = 1e-12;
const INERTIA_TOL_KG_M2: f64 = 1e-12;
const HALF_PROBE_M: DVec3 = DVec3::splat(0.004);
const SAMPLES: [DVec3; 7] = [
    DVec3::new(0.14, 0.17, 0.24),
    DVec3::new(0.83, 0.17, 0.45),
    DVec3::new(0.17, 0.83, 0.45),
    DVec3::new(0.86, 0.77, 0.48),
    DVec3::new(0.69, 0.64, 0.35),
    DVec3::new(0.99, 0.22, 0.13),
    DVec3::new(1.09, 0.28, 0.12),
];

pub(crate) fn check() -> usize {
    assert_eq!(CELL, EDGE_M, "体素边长 (m)");
    check_pose();
    let mut checked = 0;
    check_single(ShapeKind::Cube, Orientation::default(), DMat3::IDENTITY);
    checked += 1;
    for (base, z) in [
        (Face::NegZ, DVec3::Z),
        (Face::PosZ, -DVec3::Z),
        (Face::NegX, DVec3::X),
        (Face::PosX, -DVec3::X),
        (Face::NegY, DVec3::Y),
        (Face::PosY, -DVec3::Y),
    ] {
        let u = if z.z == 0. { DVec3::Z } else { DVec3::X };
        let v = z.cross(u);
        for (spin, x) in Spin::ALL.into_iter().zip([u, v, -u, -v]) {
            let frame = DMat3::from_cols(x, z.cross(x), z);
            for kind in [
                ShapeKind::Ramp,
                ShapeKind::OuterCorner,
                ShapeKind::InnerCorner,
            ] {
                check_single(kind, Orientation { base, spin }, frame);
                checked += 1;
            }
        }
    }
    check_assembly();
    let indefinite = DMat3::from_cols_array(&[1., 2., 2., 2., 1., 2., 2., 2., 1.]);
    assert!(
        !positive_definite(indefinite),
        "反例：正对角、正行列式、非正定惯量 (kg·m²)={indefinite:?}"
    );
    assert_eq!(checked, 73, "非空形状与姿态覆盖数 (组)");
    checked
}

fn check_pose() {
    let rotation =
        DMat3::from_cols_array(&[9., 20., -12., -12., 15., 16., 20., 0., 15.]) * (1. / 25.);
    let translation = DVec3::new(-4.75, 12.5, 0.037);
    let local = DVec3::new(0.395, -0.171, 0.083);
    let world = translation + rotation * local;
    let ray = DVec3::new(0.6, 0., -0.8);
    for q in [
        DQuat::from_xyzw(0.2, 0.4, 0.4, 0.8),
        DQuat::from_xyzw(-0.2, -0.4, -0.4, -0.8),
    ] {
        let pose = Pose {
            translation,
            rotation: q,
        };
        let (origin, direction) = pose.local_ray(world, rotation * ray);
        check_point("姿态/正变换", pose.point(local), world);
        check_point("姿态/往返", pose.local(pose.point(local)), local);
        check_point("姿态/逆变换射线原点", origin, local);
        assert!(
            direction.distance(ray) <= 1e-14,
            "姿态 {q:?} 射线方向 (无量纲)={direction:?}，期望 {ray:?}，容差 1e-14"
        );
    }
}

fn compile(cells: &[(IVec3, ShapeKind)], orientation: Orientation) -> Geometry {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for &(cell, kind) in cells {
        let state = StateId::for_orientation(kind, orientation);
        edit.set(cell, Symbol::new(state, MaterialId(1)))
            .unwrap_or_else(|e| {
                panic!("体素 {cell:?} (格) {kind:?} {orientation:?} 写入失败：{e:?}")
            });
    }
    edit.publish();
    Geometry::compile(&model.snapshot(), None, |_| DENSITY_KG_M3)
}

fn cell_mass(cell: IVec3, kind: ShapeKind, frame: DMat3) -> Mass {
    // 对单位格的水平截面积分，避免复用三角网格。外角截面是边长 1−z 的正方形，内角是两条宽 1−z 的长条之并。
    let (fraction, center, inertia_per_kg) = match kind {
        ShapeKind::Cube => (1., DVec3::splat(0.5), DMat3::IDENTITY * (1. / 6.)),
        ShapeKind::Ramp => (
            0.5,
            DVec3::new(1. / 3., 0.5, 1. / 3.),
            DMat3::from_cols_array(&[5., 0., 1., 0., 4., 0., 1., 0., 5.]) * (1. / 36.),
        ),
        ShapeKind::OuterCorner => (
            1. / 3.,
            DVec3::new(3., 3., 2.) / 8.,
            DMat3::from_cols_array(&[31., -3., 6., -3., 31., 6., 6., 6., 38.]) * (1. / 320.),
        ),
        ShapeKind::InnerCorner => (
            2. / 3.,
            DVec3::new(7., 7., 6.) / 16.,
            DMat3::from_cols_array(&[183., 21., 18., 21., 183., 18., 18., 18., 214.])
                * (1. / 1280.),
        ),
        ShapeKind::Air => unreachable!(),
    };
    let kg = fraction * EDGE_M.powi(3) * DENSITY_KG_M3;
    let middle = DVec3::splat(0.5);
    Mass {
        kg,
        center: (cell.as_dvec3() + middle + frame * (center - middle)) * EDGE_M,
        inertia: frame * inertia_per_kg * frame.transpose() * (kg * EDGE_M.powi(2)),
    }
}

fn assembly_mass(pieces: &[Mass]) -> Mass {
    let kg = pieces.iter().map(|m| m.kg).sum::<f64>();
    let center = pieces.iter().map(|m| m.center * m.kg).sum::<DVec3>() / kg;
    let mut inertia = DMat3::ZERO;
    for (i, a) in pieces.iter().enumerate() {
        inertia += a.inertia;
        // 成对约化质量形式，不依赖逐次合并得到的中间质心。
        for b in &pieces[..i] {
            let d = a.center - b.center;
            let cross = DMat3::from_cols(d.cross(DVec3::X), d.cross(DVec3::Y), d.cross(DVec3::Z));
            inertia += cross.transpose() * cross * (a.kg * b.kg / kg);
        }
    }
    Mass {
        kg,
        center,
        inertia,
    }
}

fn check_point(object: &str, actual: DVec3, expected: DVec3) {
    let error = actual.distance(expected);
    assert!(
        error <= LENGTH_TOL_M,
        "{object} (m)={actual:?}，期望 {expected:?}，误差 {error} > {LENGTH_TOL_M}"
    );
}

fn norm(m: DMat3) -> f64 {
    (m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared()).sqrt()
}

fn positive_definite(m: DMat3) -> bool {
    m.x_axis.x > 0. && m.x_axis.x * m.y_axis.y > m.x_axis.y * m.y_axis.x && m.determinant() > 0.
}

fn check_mass(object: &str, actual: Mass, expected: Mass) {
    assert!(
        (actual.kg - expected.kg).abs() <= 1e-12,
        "{object} 质量 (kg)={}，期望 {}，容差 1e-12",
        actual.kg,
        expected.kg
    );
    check_point(&format!("{object} 质心"), actual.center, expected.center);
    let m = actual.inertia;
    let error = norm(m - expected.inertia);
    assert!(
        error <= INERTIA_TOL_KG_M2,
        "{object} 惯量 (kg·m²)={m:?}，期望 {:?}，误差 {error} > {INERTIA_TOL_KG_M2}",
        expected.inertia
    );
    assert!(
        norm(m - m.transpose()) <= INERTIA_TOL_KG_M2,
        "{object} 惯量 (kg·m²)={m:?} 非对称，容差 {INERTIA_TOL_KG_M2}"
    );
    assert!(positive_definite(m), "{object} 惯量 (kg·m²)={m:?} 非正定");
}

fn check_voxels(object: &str, geometry: &Geometry, expected: Mass) {
    let volume = geometry.mass().kg / DENSITY_KG_M3;
    let expected_volume = expected.kg / DENSITY_KG_M3;
    assert!(
        (volume - expected_volume).abs() <= 1e-15,
        "{object} 体积 (m³)={volume}，期望 {expected_volume}，容差 1e-15"
    );
    check_mass(object, geometry.mass(), expected);
}

fn cell_hit(kind: ShapeKind, min: DVec3, max: DVec3) -> bool {
    let low = min.max(DVec3::ZERO);
    if low.cmpge(max.min(DVec3::ONE)).any() {
        return false;
    }
    let height = match kind {
        ShapeKind::Cube => 1.,
        ShapeKind::Ramp => 1. - low.x,
        ShapeKind::OuterCorner => 1. - low.x.max(low.y),
        ShapeKind::InnerCorner => 1. - low.x.min(low.y),
        ShapeKind::Air => 0.,
    };
    low.z < height
}

fn check_probe(
    object: &str,
    tree: &LocalTree,
    part_start: usize,
    center: DVec3,
    expected: [bool; 2],
) {
    let probe = Collider::cuboid(center - HALF_PROBE_M, center + HALF_PROBE_M);
    let hit = |c: &Collider| overlaps(Pose::IDENTITY, c, Pose::IDENTITY, &probe);
    let mut visited = Vec::new();
    let mut raw = [false; 2];
    tree.any(Aabb::from(&probe), |i| {
        visited.push(i);
        raw[usize::from(i >= part_start)] |= hit(&tree.colliders()[i]);
        false
    });
    visited.sort_unstable();
    let all = tree
        .colliders()
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            (0..3)
                .all(|axis| probe.min[axis] <= c.max[axis] && probe.max[axis] >= c.min[axis])
                .then_some(i)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        visited, all,
        "{object} 探针中心 {center:?} m，裁剪叶编号 vs 穷举"
    );
    assert_eq!(
        raw, expected,
        "{object} 探针中心 {center:?} m，裁剪后相交 [体素,部件] vs 解析"
    );
    let mut surface = [false; 2];
    for (c, is_part) in tree.debug_colliders(part_start) {
        surface[usize::from(is_part)] |= hit(c);
    }
    assert_eq!(
        surface, expected,
        "{object} 探针中心 {center:?} m，合并表面相交 [体素,部件] vs 解析"
    );
}

fn check_single(kind: ShapeKind, orientation: Orientation, frame: DMat3) {
    let cell = IVec3::new(2, 1, 3);
    let object = format!("单格 {cell:?} {kind:?} {orientation:?}");
    let geometry = compile(&[(cell, kind)], orientation);
    check_voxels(&object, &geometry, cell_mass(cell, kind, frame));
    let tree = geometry.collision_tree(std::iter::empty());
    let half = HALF_PROBE_M / EDGE_M;
    let middle = DVec3::splat(0.5);
    for p in SAMPLES {
        let center = (cell.as_dvec3() + middle + frame * (p - middle)) * EDGE_M;
        let expected = cell_hit(kind, p - half, p + half);
        check_probe(
            &object,
            &tree,
            tree.colliders().len(),
            center,
            [expected, false],
        );
    }
}

fn check_assembly() {
    use ShapeKind::{Cube, InnerCorner, OuterCorner, Ramp};
    let cells = [
        (IVec3::NEG_X, Cube),
        (IVec3::ZERO, Cube),
        (IVec3::X, Cube),
        (IVec3::Z, Cube),
        (2 * IVec3::X, Ramp),
        (IVec3::X + IVec3::Z, Ramp),
        (2 * IVec3::Z, Ramp),
        (IVec3::Y, OuterCorner),
        (IVec3::X + IVec3::Y, InnerCorner),
    ];
    let geometry = compile(&cells, Orientation::default());
    let mut pieces = cells
        .iter()
        .map(|&(cell, kind)| cell_mass(cell, kind, DMat3::IDENTITY))
        .collect::<Vec<_>>();
    check_voxels("跨块组合体", &geometry, assembly_mass(&pieces));

    let offset = DVec3::new(0.173, -0.085, 0.018);
    let size = DVec3::new(0.257, 0.085, 0.091);
    let kg = 2.25;
    let variance = size * size / 12.;
    let part = Mass::cuboid(offset, offset + size, kg);
    let reference = Mass {
        kg,
        center: offset + size / 2.,
        inertia: DMat3::from_diagonal((DVec3::splat(variance.element_sum()) - variance) * kg),
    };
    check_mass("偏移部件", part, reference);
    pieces.push(reference);
    check_mass(
        "跨块组合体+偏移部件",
        geometry.mass().combined(part),
        assembly_mass(&pieces),
    );

    let parts = [
        Aabb {
            min: offset,
            max: offset + DVec3::new(0.071, size.y, size.z),
        },
        Aabb {
            min: offset + DVec3::X * 0.113,
            max: offset + size,
        },
    ];
    let tree = geometry.collision_tree(parts.map(|p| Collider::cuboid(p.min, p.max)).into_iter());
    let part_start = geometry.colliders().len();
    let bounds = tree.bounds().expect("跨块组合体+偏移部件缺少碰撞边界 (m)");
    check_point(
        "组合体碰撞下界",
        bounds.min,
        DVec3::new(-EDGE_M, offset.y, 0.),
    );
    check_point(
        "组合体碰撞上界",
        bounds.max,
        DVec3::new(offset.x + size.x, 2. * EDGE_M, 3. * EDGE_M),
    );
    let check = |center: DVec3| {
        let min = center - HALF_PROBE_M;
        let max = center + HALF_PROBE_M;
        let voxel = cells.iter().any(|&(cell, kind)| {
            cell_hit(
                kind,
                min / EDGE_M - cell.as_dvec3(),
                max / EDGE_M - cell.as_dvec3(),
            )
        });
        let part = parts
            .iter()
            .any(|p| min.cmplt(p.max).all() && max.cmpgt(p.min).all());
        check_probe(
            "跨块组合体+偏移部件",
            &tree,
            part_start,
            center,
            [voxel, part],
        );
    };
    for x in -2..=3 {
        for y in -1..=2 {
            for z in -1..=3 {
                for p in SAMPLES {
                    check((IVec3::new(x, y, z).as_dvec3() + p) * EDGE_M);
                }
            }
        }
    }
    for x in [-0.005, 0.002, 0.071, 0.09, 0.113, 0.256, 0.262] {
        check(offset + DVec3::new(x, 0.032, 0.067));
    }
    check(DVec3::new(-EDGE_M - HALF_PROBE_M.x, 0.03, 0.089));
    check(DVec3::new(0.22, 0., 0.085));
}

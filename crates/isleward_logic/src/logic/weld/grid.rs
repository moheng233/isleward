use crate::part::PartInstance;
use glam::{DMat3, DQuat, DVec3, IVec3};
use isleward_physics::{CELL, Pose};
use voxel::{Face, MaterialId, Orientation, Spin, StateId, Symbol};

const NORMALS: [IVec3; 6] = [
    IVec3::X,
    IVec3::Y,
    IVec3::Z,
    IVec3::NEG_X,
    IVec3::NEG_Y,
    IVec3::NEG_Z,
];

#[derive(Clone, Copy, Debug)]
pub(super) struct WeldTransform {
    axes: [IVec3; 3],
    source: IVec3,
    destination: IVec3,
}

fn quarter_turn(axis: IVec3, v: IVec3) -> IVec3 {
    axis.cross(v) + axis * axis.dot(v)
}

fn axes(pose: Orientation) -> [IVec3; 3] {
    pose.axes().map(|v| IVec3::from_array(v.map(i32::from)))
}

impl WeldTransform {
    pub(super) fn align(
        source_cell: IVec3,
        source_normal: IVec3,
        target_cell: IVec3,
        target_normal: IVec3,
        turns: u8,
    ) -> Result<Self, &'static str> {
        if !NORMALS.contains(&source_normal) || !NORMALS.contains(&target_normal) {
            return Err("invalid weld normal");
        }
        let destination = target_cell
            .checked_add(target_normal)
            .ok_or("weld destination overflow")?;
        let axes = IVec3::AXES.map(|v| {
            let mut v = if source_normal == -target_normal {
                v
            } else if source_normal == target_normal {
                let tangent = if source_normal.x == 0 {
                    IVec3::X
                } else {
                    IVec3::Y
                };
                tangent * (2 * tangent.dot(v)) - v
            } else {
                quarter_turn(source_normal.cross(-target_normal), v)
            };
            for _ in 0..turns % 4 {
                v = quarter_turn(target_normal, v);
            }
            v
        });
        Ok(Self {
            axes,
            source: source_cell,
            destination,
        })
    }

    pub(super) fn cell(self, cell: IVec3) -> Option<IVec3> {
        let d = cell.as_i64vec3() - self.source.as_i64vec3();
        let [x, y, z] = self.axes.map(|v| v.as_i64vec3());
        let p = self.destination.as_i64vec3() + x * d.x + y * d.y + z * d.z;
        Some(IVec3::new(
            p.x.try_into().ok()?,
            p.y.try_into().ok()?,
            p.z.try_into().ok()?,
        ))
    }

    pub(super) fn pose(self) -> Pose {
        let [x, y, z] = self.axes.map(|v| v.as_dvec3());
        let rotation = DQuat::from_mat3(&DMat3::from_cols(x, y, z));
        let center = |p: IVec3| (p.as_dvec3() + DVec3::splat(0.5)) * CELL;
        Pose {
            translation: center(self.destination) - rotation * center(self.source),
            rotation,
        }
    }

    fn orientation(self, pose: Orientation) -> Orientation {
        let [x, y, z] = self.axes;
        let rotated = axes(pose).map(|v| x * v.x + y * v.y + z * v.z);
        Face::ALL
            .into_iter()
            .flat_map(|base| Spin::ALL.map(|spin| Orientation { base, spin }))
            .find(|&candidate| axes(candidate) == rotated)
            .expect("proper grid rotations are closed under composition")
    }

    pub(super) fn symbol(self, symbol: Symbol) -> Symbol {
        let state = symbol.state();
        let Some(pose) = state.orientation() else {
            return symbol;
        };
        Symbol::new(
            StateId::for_orientation(state.kind(), self.orientation(pose)),
            MaterialId(symbol.material()),
        )
    }

    pub(super) fn part(self, part: &PartInstance) -> Result<PartInstance, String> {
        part.relocated(self.orientation(part.attachment().orientation()), |p| {
            self.cell(p)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::part::{PartConfig, PartDefinitions, PartId, PartType, Placement};
    use std::collections::HashSet;

    const SRC: IVec3 = IVec3::new(-71, 63, -9);
    const DST: IVec3 = IVec3::new(-2, -84, 17);

    #[test]
    fn all_face_pairs_and_spins_preserve_handedness_and_voxel_frames() {
        for source in NORMALS {
            for target in NORMALS {
                let transform = |n| WeldTransform::align(SRC, source, DST, target, n).unwrap();
                if source == -target {
                    assert_eq!(transform(0).axes, IVec3::AXES);
                }
                for n in 0..4 {
                    let t = transform(n);
                    let destination = DST + target;
                    assert_eq!(t.cell(SRC), Some(destination));
                    assert_eq!(t.cell(SRC + source), Some(DST));
                    for p in [SRC, DST, IVec3::ZERO, IVec3::new(21, -45, -16)] {
                        let center = |p: IVec3| p.as_dvec3() * CELL + DVec3::splat(CELL / 2.);
                        let expected = center(t.cell(p).unwrap());
                        assert!(t.pose().point(center(p)).abs_diff_eq(expected, 1e-12));
                    }
                    let rotate = |v| t.cell(SRC + v).unwrap() - destination;
                    let [x, y, z] = IVec3::AXES.map(rotate);
                    assert_eq!(x.cross(y), z);
                    for v in [x, y, z] {
                        assert!(NORMALS.contains(&v));
                    }
                    let next = transform(n + 1);
                    for (v, w) in t.axes.into_iter().zip(next.axes) {
                        if target.dot(v) == 0 {
                            assert_eq!(v.cross(w), target);
                        } else {
                            assert_eq!(v, w);
                        }
                    }
                    for id in 0..voxel::STATE_COUNT {
                        let state = StateId::from_u8(id as u8).unwrap();
                        let material = if state == StateId::AIR { 0 } else { 239 };
                        let symbol = t.symbol(Symbol::new(state, MaterialId(material)));
                        assert_eq!(symbol.material(), material);
                        assert_eq!(symbol.state().kind(), state.kind());
                        assert_eq!(
                            symbol.state().orientation().map(axes),
                            state.orientation().map(|o| axes(o).map(rotate))
                        );
                    }
                }
                assert_eq!(transform(4).axes, transform(0).axes);
            }
        }
    }

    fn instantiate(placement: Placement) -> PartInstance {
        PartDefinitions::native()
            .instantiate(&mut isleward_ecs::IdSource::default(), placement)
            .unwrap()
    }

    #[test]
    fn asymmetric_mount_and_derived_tree_rotate_without_reconstruction() {
        let kind = PartType::native(PartId::Oak);
        let mut config = kind.definition().default_tree_config().unwrap();
        config.seed += 1;
        let mut tree =
            Placement::new(kind, SRC, Orientation::default()).supported_by(SRC - IVec3::Z);
        tree.config = PartConfig::Tree(config);
        let tree = instantiate(tree);
        assert!(!std::ptr::eq(tree.geometry(), kind.definition()));
        assert!(
            kind.definition()
                .place(SRC, Orientation::default().rotate())
                .is_err()
        );
        let pose = Orientation {
            base: Face::PosX,
            spin: Spin::Deg270,
        };
        let beacon = instantiate(
            Placement::new(PartType::native(PartId::Beacon), DST, pose)
                .supported_by(DST + IVec3::X),
        );
        let t = WeldTransform::align(SRC, IVec3::NEG_Y, SRC - IVec3::Y, IVec3::Y, 1).unwrap();
        for original in [tree, beacon] {
            let mut part = original.clone();
            for _ in 0..4 {
                let moved = t.part(&part).unwrap();
                assert_eq!(moved.key(), part.key());
                assert!(moved.kind().same_definition(part.kind()));
                assert!(std::ptr::eq(moved.geometry(), part.geometry()));
                assert_eq!(moved.tree_config(), part.tree_config());
                assert_eq!(moved.support(), t.cell(part.support().unwrap()));
                let vertex = |p: &PartInstance| p.origin_vertex().as_dvec3() * CELL;
                assert!(
                    t.pose()
                        .point(vertex(&part))
                        .abs_diff_eq(vertex(&moved), 1e-12)
                );
                let local = DVec3::new(0.125, 0.25, 0.375);
                assert!(
                    t.pose()
                        .point(part.point(local))
                        .abs_diff_eq(moved.point(local), 1e-12)
                );
                let cells = |p: &PartInstance| {
                    p.occupancy()
                        .flat_map(|b| b.cells())
                        .collect::<HashSet<_>>()
                };
                assert_eq!(
                    cells(&moved),
                    cells(&part)
                        .into_iter()
                        .map(|p| t.cell(p).unwrap())
                        .collect()
                );
                part = moved;
            }
            assert!(original.same_installation(&part));
        }
    }

    #[test]
    fn rejects_invalid_faces_and_overflow_but_not_wide_intermediate_offsets() {
        let min = IVec3::splat(i32::MIN);
        let max = IVec3::splat(i32::MAX);
        for invalid in [IVec3::ZERO, IVec3::ONE, IVec3::X * 2, min] {
            assert!(WeldTransform::align(SRC, invalid, DST, IVec3::Z, 0).is_err());
            assert!(WeldTransform::align(SRC, IVec3::Z, DST, invalid, 0).is_err());
        }
        assert!(WeldTransform::align(SRC, IVec3::NEG_X, max, IVec3::X, 0).is_err());
        let identity =
            WeldTransform::align(min, IVec3::X, min + IVec3::X, IVec3::NEG_X, 0).unwrap();
        assert_eq!(identity.cell(max), Some(max));
        let shift = WeldTransform::align(SRC, IVec3::NEG_X, max - IVec3::X, IVec3::X, 0).unwrap();
        assert_eq!(shift.cell(SRC), Some(max));
        assert_eq!(shift.cell(SRC + IVec3::X), None);
        let cargo = instantiate(Placement::new(
            PartType::native(PartId::Cargo),
            SRC,
            Orientation::default(),
        ));
        assert!(shift.part(&cargo).is_err());
    }
}

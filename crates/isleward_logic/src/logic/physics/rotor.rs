use super::*;
use crate::material::STEEL_PANEL;
use glam::{DMat3, DQuat};
use isleward_defs::ROTOR_WIDTH;
use std::sync::LazyLock;
use voxel::Shape;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotorCommand {
    pub base: SpatialId,
    pub key: PartKey,
    pub powered: bool,
    pub target_rpm: i16,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorState {
    pub base: SpatialId,
    pub key: PartKey,
    pub head: SpatialId,
    pub angle: f64,
    pub rpm: f64,
    pub target_rpm: i16,
    pub powered: bool,
    pub load_n: f64,
    pub power_w: f64,
    pub energy_j: f64,
}

#[derive(Default, Clone)]
pub(in crate::logic) struct Rotors {
    pub(super) axes: BTreeMap<PartKey, RotorState>,
    pub(super) heads: BTreeMap<SpatialId, PartKey>,
}

impl Rotors {
    pub(super) fn is_head(&self, id: SpatialId) -> bool {
        self.heads.contains_key(&id)
    }

    pub(in crate::logic) fn connected(&self, id: SpatialId) -> bool {
        self.is_head(id) || self.axes.values().any(|r| r.base == id)
    }

    pub(super) fn insert(&mut self, base: SpatialId, key: PartKey, head: SpatialId) {
        self.heads.insert(head, key);
        self.axes.insert(
            key,
            RotorState {
                base,
                key,
                head,
                angle: 0.,
                rpm: 0.,
                target_rpm: 15,
                powered: false,
                load_n: 0.,
                power_w: 0.,
                energy_j: 0.,
            },
        );
    }
}

impl SpatialSnapshot {
    pub fn rotor(&self, key: PartKey) -> Option<RotorState> {
        self.rotors
            .axes
            .get(&key)
            .copied()
            .filter(|r| r.base == self.id)
    }

    pub fn rotor_head(&self) -> Option<RotorState> {
        let key = self.rotors.heads.get(&self.id)?;
        self.rotors.axes.get(key).copied()
    }
}

impl Physics {
    pub(in crate::logic) fn control_rotor(
        &mut self,
        c: RotorCommand,
    ) -> Result<Acceptance, String> {
        if c.target_rpm.unsigned_abs() > mechanisms::MAX_RPM as u16 {
            return Err("旋转轴目标转速超出范围".into());
        }
        let r = Arc::make_mut(&mut self.rotors)
            .axes
            .get_mut(&c.key)
            .filter(|r| r.base == c.base)
            .ok_or("旋转轴已拆除或移至其他结构")?;
        r.target_rpm = c.target_rpm;
        r.powered = c.powered;
        Ok(Acceptance {
            transaction: None,
            count: 1,
        })
    }
}

pub(super) fn disk_cell(c: IVec3) -> bool {
    c.z == 0 && (0..ROTOR_WIDTH).contains(&c.x) && (0..ROTOR_WIDTH).contains(&c.y)
}

pub(super) fn disk_cells() -> impl Iterator<Item = IVec3> {
    (0..ROTOR_WIDTH).flat_map(|x| (0..ROTOR_WIDTH).map(move |y| IVec3::new(x, y, 0)))
}

pub(super) fn disk() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    const LAST: i32 = ROTOR_WIDTH - 1;
    for cell in disk_cells() {
        let shape = match (cell.x, cell.y) {
            (0, 0) => Shape::RampXYXNegYNeg,
            (LAST, 0) => Shape::RampXYXPosYNeg,
            (0, LAST) => Shape::RampXYXNegYPos,
            (LAST, LAST) => Shape::RampXYXPosYPos,
            _ => Shape::Full,
        };
        edit.set(cell, Symbol::from_geometry(shape.as_u8(), STEEL_PANEL))
            .unwrap();
    }
    edit.publish();
    model
}

pub(super) fn disk_colliders() -> &'static [Collider] {
    static SURFACE: LazyLock<Vec<Collider>> =
        LazyLock::new(|| Geometry::compile(&disk().snapshot(), None, density).colliders());
    &SURFACE
}

fn rest(p: &ResolvedPlacement) -> Pose {
    let [x, y, z] = p
        .orientation()
        .axes()
        .map(|a| DVec3::from_array(a.map(f64::from)));
    Pose {
        translation: (p.origin_vertex().as_dvec3() + z) * CELL,
        rotation: DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize(),
    }
}

pub(super) fn mounted_pose(base: Pose, p: &ResolvedPlacement) -> Pose {
    let rest = rest(p);
    Pose {
        translation: base.point(rest.translation),
        rotation: (base.rotation * rest.rotation).normalize(),
    }
}

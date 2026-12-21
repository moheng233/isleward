use super::{Camera, DVec3, IVec3};
use crate::{
    logic::{SpatialSnapshot, StructureCommand, pick::HitTarget},
    part::PartType,
    placement::Action,
};
use isleward::scenes::forest::plant_at;
pub(super) use isleward::scenes::forest::{CENTER, missing_support};

pub(super) fn overlook(camera: &mut Camera) {
    let center = CENTER.as_dvec3() / 8.;
    camera.position = center + DVec3::new(23., -40., 19.);
    camera.look_at(center + DVec3::Z * 2.);
}

pub(super) fn visit(camera: &mut Camera) {
    let previous = camera.position;
    overlook(camera);
    if previous == camera.position {
        let ground = CENTER + IVec3::new(-60, 48, 1);
        let target = (ground.as_dvec3() + DVec3::new(0.5, 0.5, 0.)) / 8.;
        camera.position = target + DVec3::new(0., -4., 1.8);
        camera.look_at(target);
    }
}

pub(super) fn edit(
    kind: &PartType,
    camera: &Camera,
    state: &SpatialSnapshot,
) -> Result<StructureCommand, &'static str> {
    let hit = state
        .pick(camera.position, camera.forward(), 16.)
        .ok_or("请瞄准草地或树木")?;
    let mut command = StructureCommand {
        target: state.id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![],
    };
    match hit.target {
        HitTarget::Part(key)
            if state
                .parts
                .get(key)
                .is_some_and(|p| p.kind().same_definition(kind)) =>
        {
            command.action = Action::Dismantle;
            command.remove.push(key);
        }
        HitTarget::Voxel { cell, normal } if normal == IVec3::Z => {
            let tree = plant_at(kind, cell + normal, &state.voxels)
                .map_err(|_| "树木配置无效")?
                .ok_or("请在平整草地上种树")?;
            command.install.push(tree);
        }
        _ => return Err("请瞄准草地或树木"),
    }
    Ok(command)
}

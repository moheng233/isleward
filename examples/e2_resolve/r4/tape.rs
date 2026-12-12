//! Fixed synthetic edits. This creates CPU tree authority (the normal M1
//! input), never Packed words, Gather records, or GPU summary contents.

use super::Result;
use glam::{DVec3, IVec3};
use std::sync::Arc;
use voxel::{ModelVersion, Shape, Symbol, VoxelModel};
use voxel_render::{
    gpu::{
        e2_m1::StoreConfig,
        e2_resolve::Camera,
        tree64_pool::{PAGE_BYTES, PoolConfig},
    },
    scene::METERS_PER_VOXEL,
};

pub const CLASSES: [u8; 256] = [0; 256];
pub const TREE: PoolConfig = PoolConfig {
    node: 16 * PAGE_BYTES,
    brick_header: 8 * PAGE_BYTES,
    brick_payload: [8 * PAGE_BYTES; 3],
};
pub const STORE: StoreConfig = StoreConfig {
    logical: 64,
    slots: 12,
    blocks: 8,
};
pub const BOARD: IVec3 = IVec3::new(-8, 0, 0);
pub const RAMP: IVec3 = IVec3::new(-1, 0, 0);
pub const SPOT: IVec3 = IVec3::new(-5, 4, 0);
pub const SPILL_WITNESS: IVec3 = IVec3::new(-14, 10, 2);
pub const INLINE: IVec3 = IVec3::new(2, 2, 0);
pub const BOARD_KEY: [i32; 3] = [-1, 0, 0];
pub const INLINE_KEY: [i32; 3] = [0, 0, 0];
const SPILL_MATERIAL: u8 = 73;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    AllZero,
    All255,
    MixedSpot,
    Restored,
    MixedRamp,
}

impl Phase {
    pub const fn bottom_summary(self) -> Option<u8> {
        match self {
            Self::AllZero => Some(0),
            Self::All255 | Self::Restored => Some(255),
            Self::MixedSpot | Self::MixedRamp => None,
        }
    }

    pub const fn ramp_material(self) -> u8 {
        match self {
            Self::AllZero | Self::MixedRamp => 0,
            _ => 255,
        }
    }
}

pub struct Revision {
    pub phase: Phase,
    pub source: Arc<ModelVersion>,
    pub color_only_cells: usize,
}

pub fn board_cells() -> impl ExactSizeIterator<Item = IVec3> {
    (0..64).map(|i| BOARD + IVec3::new(i % 8, i / 8, 0))
}

fn board_symbol(at: IVec3, material: u8) -> Symbol {
    let shape = if at == RAMP {
        Shape::RampUpXPos
    } else {
        Shape::Full
    };
    Symbol::new(shape.as_u8(), material)
}

fn cube(material: u8) -> Symbol {
    Symbol::new(Shape::Full.as_u8(), material)
}

fn revise(
    model: &mut VoxelModel,
    phase: Phase,
    writes: impl IntoIterator<Item = (IVec3, Symbol)>,
    color_only_cells: usize,
) -> Result<Revision> {
    let mut edit = model.begin_edit();
    for (at, value) in writes {
        edit.set(at, value)
            .map_err(|e| format!("R4 authority {phase:?}: {at:?}={value:?}: {e:?}"))?;
    }
    edit.publish();
    Ok(Revision {
        phase,
        source: model.snapshot(),
        color_only_cells,
    })
}

pub fn revisions() -> Result<[Revision; 5]> {
    let mut model = VoxelModel::empty();
    let zero = revise(
        &mut model,
        Phase::AllZero,
        board_cells()
            .map(|at| (at, board_symbol(at, 0)))
            .chain([(INLINE, cube(0)), (SPILL_WITNESS, cube(SPILL_MATERIAL))]),
        0,
    )?;
    let opaque = revise(
        &mut model,
        Phase::All255,
        board_cells()
            .map(|at| (at, board_symbol(at, 255)))
            .chain([(INLINE, cube(255))]),
        65,
    )?;
    let spot = revise(&mut model, Phase::MixedSpot, [(SPOT, cube(0))], 1)?;
    let restored = revise(&mut model, Phase::Restored, [(SPOT, cube(255))], 1)?;
    let ramp = revise(
        &mut model,
        Phase::MixedRamp,
        [(RAMP, board_symbol(RAMP, 0))],
        1,
    )?;
    Ok([zero, opaque, spot, restored, ramp])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Bottom,
    Ramp,
}

impl View {
    pub fn camera(self) -> Camera {
        let (target, delta) = match self {
            Self::Bottom => (DVec3::new(-3.77, 4.13, 0.0), DVec3::new(0.0, 0.0, -15.3)),
            Self::Ramp => (
                DVec3::new(-1.47, 0.58, 0.48),
                DVec3::new(2.17, -4.72, 10.08),
            ),
        };
        Camera {
            eye: (target + delta) * METERS_PER_VOXEL,
            forward: -delta.normalize(),
            up: DVec3::Y,
            near: 0.025,
            far: 32.0,
            fov_y: 55_f64.to_radians(),
            width: 161,
            height: 127,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_tape_has_only_same_class_color_changes_after_boot() {
        let revs = revisions().unwrap();
        for rev in &revs {
            for at in board_cells().chain([INLINE, SPILL_WITNESS]) {
                assert!(!rev.source.symbol_at(at).is_air());
            }
            assert_eq!(
                rev.source.symbol_at(RAMP).material(),
                rev.phase.ramp_material()
            );
        }
        for pair in revs.windows(2) {
            let [a, b] = pair else { unreachable!() };
            assert_eq!(b.source.version(), a.source.version() + 1);
            let mut changed = 0;
            for at in board_cells().chain([INLINE, SPILL_WITNESS]) {
                let old = a.source.symbol_at(at);
                let new = b.source.symbol_at(at);
                assert_eq!(old.shape(), new.shape());
                assert_eq!(
                    CLASSES[old.material() as usize],
                    CLASSES[new.material() as usize]
                );
                changed += usize::from(old != new);
            }
            assert_eq!(changed, b.color_only_cells);
        }
    }

    #[test]
    fn camera_targets_are_inside_the_intended_view() {
        for (view, points) in [
            (View::Bottom, [BOARD, RAMP, SPOT, INLINE].as_slice()),
            (View::Ramp, [RAMP].as_slice()),
        ] {
            let c = view.camera();
            for &at in points {
                let (x, y, _) = c
                    .project((at.as_dvec3() + DVec3::splat(0.5)) * METERS_PER_VOXEL)
                    .unwrap();
                assert!(
                    (0.0..f64::from(c.width)).contains(&x),
                    "{view:?} {at:?}: x={x}"
                );
                assert!(
                    (0.0..f64::from(c.height)).contains(&y),
                    "{view:?} {at:?}: y={y}"
                );
            }
        }
    }
}

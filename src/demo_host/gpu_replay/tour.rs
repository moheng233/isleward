//! Deterministic 40 m/s flight. Identity and committed cuts outlive each materialization.
use super::{
    Camera, DEFAULT_SEED, DVec3, DemoWorld, GameResult, ISLAND_ID, LogicalEntityId, RigidPose,
    SHIP_INDEX, fail, loading::SECOND,
};
use crate::demo::{TICK_SECONDS, island::CRUISE_SPEED_MPS};
use glam::{DQuat, IVec3};
use std::f64::consts::TAU;
use voxel::{Symbol, VoxelModel};

pub(super) const THIRD: LogicalEntityId = LogicalEntityId(10_004);
pub(super) const IDS: [LogicalEntityId; 3] = [ISLAND_ID, SECOND, THIRD];
const FIRST: u64 = 1260;
const LEG: u64 = 1320;
const LAP: u64 = LEG * 3;
pub(super) const END: u64 = FIRST + 2 * LAP + 60;
// The ship hides the right half of the platform 30 ticks before the centre.
// Capture just before/after each cut and approach the final platform at the same phase.
pub(super) const CAPTURES: &[u64] = &[185, 1199, 1201, 2519, 3839, 5159, 5161, 9119];
const STEP: f64 = CRUISE_SPEED_MPS * TICK_SECONDS;
const RADIUS: f64 = STEP * LAP as f64 / TAU;
pub(super) const A: DVec3 = DVec3::new(0., FIRST as f64 * STEP, -32.);

fn orbit(angle: f64) -> DVec3 {
    DVec3::new(1. - angle.cos(), angle.sin(), 0.) * RADIUS
}

pub(super) fn location(id: LogicalEntityId) -> (DVec3, u32) {
    let index = IDS.iter().position(|&i| i == id).expect("tour island");
    (
        A + orbit(index as f64 * TAU / 3.),
        DEFAULT_SEED + 211 * index as u32,
    )
}

pub(super) fn fly(world: &mut DemoWorld, camera: &mut Camera, tick: u64) -> GameResult {
    let angle = (tick.saturating_sub(FIRST) % LAP) as f64 * TAU / LAP as f64;
    let pos = world.origin + DVec3::Y * (tick.min(FIRST) as f64 * STEP) + orbit(angle);
    let rotation = DQuat::from_rotation_z(-angle);
    world.entities[SHIP_INDEX].pose =
        RigidPose::new(pos, rotation).map_err(|e| fail(format_args!("tour pose: {e:?}")))?;
    // Blend from the authored last harbor view, then follow the ship around the circuit.
    let t = ((tick - super::LAST_TICK) as f64 / 60.).min(1.);
    let t = t * t * (3. - 2. * t);
    camera.position = camera
        .position
        .lerp(pos + rotation * DVec3::new(-6., -9., 18.), t);
    camera.yaw += t * (14_f64.atan2(6.) - angle - camera.yaw);
    camera.pitch += t * (-1.12 - camera.pitch);
    Ok(())
}

pub(super) fn request(tick: u64) -> Option<LogicalEntityId> {
    if tick == 30 {
        return Some(ISLAND_ID);
    }
    let elapsed = tick.checked_sub(FIRST)?;
    (elapsed < LAP * 2 && elapsed.is_multiple_of(LEG))
        .then(|| IDS[(elapsed / LEG + 1) as usize % 3])
}

/// Every sub-box must have all eight corners outside a common clip plane.
/// D1 occupies [-256,256] × [-192,192] × [-8,7] metres relative to its anchor.
pub(super) fn outside(camera: &Camera, anchor: DVec3) -> bool {
    let matrix = camera.view_projection().expect("fixed projection");
    let relative = anchor - camera.position;
    if separated(matrix, relative, 256., 192.) {
        return true;
    }
    // At grazing angles opposite ends can fail different planes (e.g. C at tick 515).
    // Tile only the analytic bounds; no geometry readback or missing-cell assumptions.
    (0..8).all(|x| {
        (0..6).all(|y| {
            let offset = DVec3::new(f64::from(x * 64 - 224), f64::from(y * 64 - 160), 0.);
            separated(matrix, relative + offset, 32., 32.)
        })
    })
}

fn separated(matrix: glam::DMat4, center: DVec3, half_x: f64, half_y: f64) -> bool {
    let mut common = 0x3f;
    for x in [-half_x, half_x] {
        for y in [-half_y, half_y] {
            for z in [-8., 7.] {
                let p = matrix * (center + DVec3::new(x, y, z)).extend(1.);
                let planes = [p.w + p.x, p.w - p.x, p.w + p.y, p.w - p.y, p.z, p.w - p.z];
                common &= planes
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (i, &d)| mask | (i32::from(d < 0.) << i));
            }
        }
    }
    common != 0
}

// Replay accepted platform cuts, never the original gameplay commands or rewards.
#[derive(Clone, Debug)]
struct Cut {
    base: u64,
    min: IVec3,
    max: IVec3,
}

#[derive(Default, Clone, Debug)]
pub(super) struct Journal(Vec<Cut>);

impl Journal {
    pub fn revision(&self) -> u64 {
        self.0.len() as u64 + 1
    }

    pub fn due(&self, tick: u64) -> bool {
        self.0.len() < 2 && tick == FIRST - 60 + self.0.len() as u64 * LAP
    }

    pub fn excavate(&mut self, model: &mut VoxelModel) -> Result<(), &'static str> {
        let x = *[-24, 8].get(self.0.len()).ok_or("unexpected excavation")?;
        self.cut(model, IVec3::new(x, -32, 20), IVec3::new(x + 15, 31, 23))
    }

    pub fn cut(
        &mut self,
        model: &mut VoxelModel,
        min: IVec3,
        max: IVec3,
    ) -> Result<(), &'static str> {
        let cut = Cut {
            base: self.revision(),
            min,
            max,
        };
        cut.apply(model)?;
        self.0.push(cut);
        Ok(())
    }

    pub fn restore(&self, model: &mut VoxelModel) -> Result<(), &'static str> {
        for cut in &self.0 {
            cut.apply(model)?;
        }
        if model.version() != self.revision() {
            return Err("wrong restored island version");
        }
        Ok(())
    }
}

impl Cut {
    fn apply(&self, model: &mut VoxelModel) -> Result<(), &'static str> {
        if model.version() != self.base {
            return Err("stale island revision");
        }
        if !self.min.cmple(self.max).all()
            || !self.min.cmpge(IVec3::new(-64, -48, 20)).all()
            || !self.max.cmple(IVec3::new(63, 47, 23)).all()
        {
            return Err("cut outside platform");
        }
        let mut edit = model.begin_edit();
        for x in self.min.x..=self.max.x {
            for y in self.min.y..=self.max.y {
                for z in self.min.z..=self.max.z {
                    let p = IVec3::new(x, y, z);
                    if edit.get(p) != Symbol::new(1, 23) {
                        return Err("unexpected platform material");
                    }
                }
            }
        }
        edit.fill(self.min, self.max, Symbol::AIR)
            .map_err(|_| "invalid cut")?;
        edit.publish();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_covers_the_whole_box_and_rejects_the_grazing_false_positive() {
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(2560, 1440);
        camera.position = DVec3::new(-6., 515. * STEP - 9., 18.);
        camera.pitch = -1.12;
        camera.yaw = 14_f64.atan2(6.);
        let c = location(THIRD).0;
        assert!(!separated(
            camera.view_projection().unwrap(),
            c - camera.position,
            256.,
            192.
        ));
        assert!(outside(&camera, c));
        for x in [-255., 0., 255.] {
            for y in [-191., 0., 191.] {
                let anchor = camera.position + camera.forward() * 60. - DVec3::new(x, y, 0.);
                assert!(!outside(&camera, anchor));
            }
        }
    }

    fn platform() -> VoxelModel {
        let mut m = VoxelModel::empty();
        let mut e = m.begin_edit();
        e.fill(
            IVec3::new(-64, -48, 20),
            IVec3::new(63, 47, 23),
            Symbol::new(1, 23),
        )
        .unwrap();
        e.publish();
        m
    }

    #[test]
    fn two_returns_preserve_every_cut_and_untouched_platform_cell() {
        let mut journal = Journal::default();
        let mut m = platform();
        for cuts in 1..=2 {
            journal.excavate(&mut m).unwrap();
            drop(m);
            m = platform();
            journal.restore(&mut m).unwrap();
            assert_eq!(m.version(), 1 + cuts);
            assert_eq!(m.occupied_voxels(), 128 * 96 * 4 - cuts * 4096);
            for x in -64..64 {
                for y in -48..48 {
                    let cut = ((-24..-8).contains(&x) || (cuts == 2 && (8..24).contains(&x)))
                        && (-32..32).contains(&y);
                    for z in 20..24 {
                        assert_eq!(
                            m.symbol_at(IVec3::new(x, y, z)),
                            if cut { Symbol::AIR } else { Symbol::new(1, 23) }
                        );
                    }
                }
            }
            assert_eq!(journal.restore(&mut m), Err("stale island revision"));
        }
    }

    #[test]
    fn restored_journal_accepts_an_independent_cut_and_rejects_overlap_or_out_of_bounds() {
        let mut log = Journal::default();
        let mut m = platform();
        log.excavate(&mut m).unwrap();
        log.excavate(&mut m).unwrap();
        m = platform();
        log.restore(&mut m).unwrap();
        let lo = IVec3::new(-8, -8, 20);
        let hi = IVec3::new(7, 7, 23);
        log.cut(&mut m, lo, hi).unwrap();
        assert!(log.cut(&mut m, lo, hi).is_err());
        assert!(log.cut(&mut m, lo, hi.with_z(24)).is_err());
        assert_eq!((log.revision(), m.version()), (4, 4));
        let mut again = platform();
        log.restore(&mut again).unwrap();
        assert_eq!(again.occupied_voxels(), 128 * 96 * 4 - 2 * 4096 - 1024);
        assert_eq!(again.symbol_at(hi), Symbol::AIR);
        assert_eq!(again.symbol_at(hi + IVec3::Y), Symbol::new(1, 23));
    }

    #[test]
    fn incompatible_material_does_not_commit_a_partial_excavation() {
        let mut m = VoxelModel::empty();
        let mut edit = m.begin_edit();
        edit.fill(
            IVec3::new(-24, -32, 20),
            IVec3::new(-9, 31, 23),
            Symbol::new(1, 23),
        )
        .unwrap();
        edit.set(IVec3::new(-9, 31, 23), Symbol::new(1, 22))
            .unwrap();
        edit.publish();
        let mut log = Journal::default();
        assert_eq!(log.excavate(&mut m), Err("unexpected platform material"));
        assert_eq!(
            (log.revision(), m.version(), m.occupied_voxels()),
            (1, 1, 4096)
        );
    }
}

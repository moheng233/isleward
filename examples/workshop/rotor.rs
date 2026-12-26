use super::{
    Command, Driver, GameResult, Hit, HitTarget, IVec3, KeyCode, SpatialSnapshot, Tool, Workshop,
};
use crate::logic::{RotorCommand, RotorState, mechanisms::MAX_RPM};

fn disc_cell(cell: IVec3) -> bool {
    cell.z == 0 && (0..4).contains(&cell.x) && (0..4).contains(&cell.y)
}

pub(super) fn aimed(state: &SpatialSnapshot, target: HitTarget) -> Option<RotorState> {
    match target {
        HitTarget::Part(key) => state.rotor(key),
        HitTarget::Voxel { cell, .. } if disc_cell(cell) => state.rotor_head(),
        _ => None,
    }
}

pub(super) fn as_part<'a>(
    states: &'a [SpatialSnapshot],
    (state, hit): (&'a SpatialSnapshot, Hit),
) -> Option<(&'a SpatialSnapshot, Hit)> {
    let HitTarget::Voxel { cell, .. } = hit.target else {
        return Some((state, hit));
    };
    let Some(rotor) = state.rotor_head().filter(|_| disc_cell(cell)) else {
        return Some((state, hit));
    };
    let index = states.binary_search_by_key(&rotor.base, |s| s.id).ok()?;
    let base = &states[index];
    if base.rotor(rotor.key)?.head != state.id {
        return None;
    }
    Some((
        base,
        Hit {
            target: HitTarget::Part(rotor.key),
            ..hit
        },
    ))
}

pub(super) enum Action {
    Power,
    Reverse,
    Adjust(i16),
    Zero,
}

impl Action {
    pub(super) fn key(key: KeyCode, repeat: bool) -> Option<Self> {
        match key {
            KeyCode::KeyM if !repeat => Some(Self::Power),
            KeyCode::KeyN if !repeat => Some(Self::Reverse),
            KeyCode::ArrowLeft => Some(Self::Adjust(-1)),
            KeyCode::ArrowRight => Some(Self::Adjust(1)),
            KeyCode::Digit0 if !repeat => Some(Self::Zero),
            _ => None,
        }
    }

    fn apply(self, (powered, target): (bool, i16)) -> (bool, i16) {
        match self {
            Self::Power => (!powered, target),
            Self::Reverse => (powered, -target),
            Self::Adjust(delta) => (powered, (target + delta).clamp(-MAX_RPM, MAX_RPM)),
            Self::Zero => (powered, 0),
        }
    }

    fn command(self, rotor: RotorState, pending: Option<RotorState>) -> Option<RotorCommand> {
        // 同一逻辑刻的后续按键须叠加在已入队目标上，读数始终取自权威快照。
        let previous = pending
            .filter(|p| p.head == rotor.head && p.base == rotor.base && p.key == rotor.key)
            .unwrap_or(rotor);
        let current = (previous.powered, previous.target_rpm);
        let (powered, target_rpm) = self.apply(current);
        ((powered, target_rpm) != current).then_some(RotorCommand {
            base: rotor.base,
            key: rotor.key,
            powered,
            target_rpm,
        })
    }
}

fn can_control(tool: Tool, captured: bool, busy: bool) -> bool {
    captured && !busy && matches!(tool, Tool::Hand | Tool::Build)
}

impl Workshop {
    pub(super) fn build_hit(&self) -> Option<(&SpatialSnapshot, Hit)> {
        let picked = self.hit()?;
        if self.brush.tool == Tool::Build && self.brush.removing {
            return as_part(&self.states, picked);
        }
        Some(picked)
    }

    pub(super) fn rotor_enabled(&self) -> bool {
        can_control(
            self.brush.tool,
            self.captured,
            self.library.is_some()
                || self.inspector.settings
                || self.brush.dragging()
                || self.part_pressed(),
        )
    }

    pub(super) fn control_rotor(&mut self, action: Action) -> GameResult {
        let Some(rotor) = self.hit().and_then(|(state, hit)| aimed(state, hit.target)) else {
            return Ok(());
        };
        let Some(command) = action.command(rotor, self.pending_rotor) else {
            return Ok(());
        };
        if self.submit_object(Command::Rotor(command))? && matches!(self.driver, Driver::Live(_)) {
            self.pending_rotor = Some(RotorState {
                powered: command.powered,
                target_rpm: command.target_rpm,
                ..rotor
            });
        }
        Ok(())
    }

    pub(super) fn reconcile_rotor(&mut self, states: &[SpatialSnapshot]) {
        let Some(pending) = self.pending_rotor else {
            return;
        };
        let published = states
            .binary_search_by_key(&pending.base, |s| s.id)
            .ok()
            .and_then(|i| states[i].rotor(pending.key));
        if published.is_none_or(|r| {
            r.head != pending.head
                || (r.powered == pending.powered && r.target_rpm == pending.target_rpm)
        }) {
            self.pending_rotor = None;
        }
    }

    pub(super) fn rotor_hint(
        &self,
        state: &SpatialSnapshot,
        hit: Option<Hit>,
        hint: Option<String>,
    ) -> Option<String> {
        if !self.rotor_enabled() {
            return hint;
        }
        let Some(r) = hit.and_then(|h| aimed(state, h.target)) else {
            return hint;
        };
        let power = if r.powered { "通电" } else { "断电" };
        let mut text = format!(
            "旋转轴  {power}    实际 {:.1} rpm    目标 {} rpm    功率 {:.0} W    轴载 {:.0} N\nM 开关    N 反向    ← → 调速    0 归零",
            r.rpm, r.target_rpm, r.power_w, r.load_n,
        );
        if let Some(note) = hint {
            text.push('\n');
            text.push_str(&note);
        } else if state.id == r.head {
            text.push_str(if self.brush.tool == Tool::Build {
                "    右键在盘面搭建"
            } else {
                "    B 在盘面搭建"
            });
        }
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::super::fittings::{Catalog, Kind, PartTool};
    use super::*;
    use crate::{
        logic::{LogicWorld, Outcome, Pose, StructureCommand, pick},
        placement::{Action as Edit, Change},
    };
    use KeyCode::*;
    use glam::DVec3;
    use voxel::{Symbol, VoxelModel};

    fn commit(world: &mut LogicWorld, order: StructureCommand) {
        let due = world.next_tick() + order.action.duration();
        let report = world.step_commands([order.into()]).unwrap();
        let tx = report.accepted[0].as_ref().unwrap().transaction.unwrap();
        world.advance_before(due).unwrap();
        let done = world.step([]).unwrap();
        assert!(matches!(done.outcomes.as_slice(), [Outcome::Committed(id, _)] if *id == tx));
    }

    fn mounted() -> (LogicWorld, RotorState) {
        let mut world = LogicWorld::default();
        let mut deck = VoxelModel::empty();
        let mut edit = deck.begin_edit();
        edit.set(IVec3::ZERO, Symbol::cube(7)).unwrap();
        edit.publish();
        let base = world.spawn(deck, Pose::IDENTITY).unwrap();
        world.enable_island(base, IVec3::ZERO, DVec3::ZERO).unwrap();
        let tool = PartTool::default().for_kind(Kind::Rotor);
        let states = world.snapshots();
        let (support, hit) =
            pick::pick_scene(&states, DVec3::new(0.0625, 0.0625, 2.), -DVec3::Z, 16.).unwrap();
        let install = tool
            .aim(&Catalog::native(), support, hit.target, false)
            .unwrap();
        commit(&mut world, install.command.unwrap());
        let rotor = world
            .snapshots()
            .iter()
            .find_map(SpatialSnapshot::rotor_head)
            .unwrap();
        assert_eq!(rotor.base, base);
        (world, rotor)
    }

    fn from_above(states: &[SpatialSnapshot], cell: IVec3) -> (&SpatialSnapshot, Hit) {
        let head = states.iter().find(|s| s.rotor_head().is_some()).unwrap();
        let local = cell.as_dvec3() + DVec3::new(0.5, 0.5, 16.);
        pick::pick_scene(
            states,
            head.pose.point(local / 8.),
            head.pose.rotation * -DVec3::Z,
            16.,
        )
        .unwrap()
    }

    #[test]
    fn seat_and_disk_issue_commands_for_the_same_rotor_before_the_next_snapshot() {
        let (mut world, rotor) = mounted();
        let states = world.snapshots();
        let (seat, hit) =
            pick::pick_scene(&states, DVec3::new(2., 0.0625, 0.1875), -DVec3::X, 16.).unwrap();
        assert_eq!(hit.target, HitTarget::Part(rotor.key));
        let (disk, top) = from_above(&states, IVec3::new(1, 1, 0));
        assert_eq!(disk.id, rotor.head);
        let fixed = aimed(seat, hit.target).unwrap();
        let moving = aimed(disk, top.target).unwrap();
        assert_eq!(fixed, moving);
        let mut pending = None;
        let mut commands = Vec::new();
        for (target, key) in [(fixed, KeyM), (moving, ArrowRight), (fixed, KeyN)] {
            let c = Action::key(key, false)
                .unwrap()
                .command(target, pending)
                .unwrap();
            assert_eq!((c.base, c.key), (rotor.base, rotor.key));
            pending = Some(RotorState {
                powered: c.powered,
                target_rpm: c.target_rpm,
                ..target
            });
            commands.push(Command::Rotor(c));
        }
        let report = world.step_commands(commands).unwrap();
        assert_eq!(report.accepted.len(), 3);
        assert!(
            report
                .accepted
                .iter()
                .all(|r| r.as_ref().is_ok_and(|a| a.count == 1))
        );
        let running = world.snapshot(rotor.head).unwrap().rotor_head().unwrap();
        assert_eq!((running.powered, running.target_rpm), (true, -16));
        assert!(running.rpm < 0. && running.power_w > 0. && running.load_n > 0.);
        assert_eq!(aimed(disk, top.target), Some(rotor));
    }

    #[test]
    fn disk_is_buildable_and_sampled_as_a_whole_without_capturing_the_payload() {
        let (mut world, rotor) = mounted();
        let states = world.snapshots();
        let (disk, hit) = from_above(&states, IVec3::new(1, 1, 0));
        let HitTarget::Voxel { cell, normal } = hit.target else {
            panic!("{hit:?}")
        };
        assert_eq!(
            (disk.id, cell, normal),
            (rotor.head, IVec3::new(1, 1, 0), IVec3::Z)
        );
        let payload = cell + normal;
        commit(
            &mut world,
            StructureCommand {
                target: disk.id,
                action: Edit::Place,
                voxels: vec![Change {
                    cell: payload,
                    before: Symbol::AIR,
                    after: Symbol::cube(7),
                }],
                remove: vec![],
                install: vec![],
            },
        );
        let states = world.snapshots();
        let (disk, top) = from_above(&states, payload);
        assert!(matches!(top.target, HitTarget::Voxel {cell, ..} if cell == payload));
        assert!(aimed(disk, top.target).is_none());
        let (own, same) = as_part(&states, (disk, top)).unwrap();
        assert_eq!((own.id, same), (rotor.head, top));
        let native = from_above(&states, IVec3::new(2, 2, 0));
        let (fixed, mapped) = as_part(&states, native).unwrap();
        assert_eq!(
            (fixed.id, mapped.target),
            (rotor.base, HitTarget::Part(rotor.key))
        );
        assert_eq!(mapped.distance, native.1.distance);
        let mut sample = PartTool::default();
        let catalog = Catalog::native();
        assert!(sample.sample(&catalog, fixed.parts.get(rotor.key).unwrap()));
        assert_eq!(sample.selected, Kind::Rotor);
        let remove = sample
            .aim(&catalog, fixed, mapped.target, true)
            .unwrap()
            .command
            .unwrap();
        assert_eq!(
            (remove.action, remove.target),
            (Edit::Dismantle, rotor.base)
        );
        assert_eq!(remove.remove, [rotor.key]);
        commit(&mut world, remove);
        assert!(
            world
                .snapshot(rotor.base)
                .unwrap()
                .rotor(rotor.key)
                .is_none()
        );
        let released = world.snapshot(rotor.head).unwrap();
        assert!(released.rotor_head().is_none());
        assert_eq!(released.voxels.symbol_at(payload), Symbol::cube(7));
        assert!(as_part(&world.snapshots(), native).is_none());
    }

    #[test]
    fn direct_mounts_block_removal_on_both_ends_until_the_top_part_is_removed() {
        let (mut world, first) = mounted();
        let catalog = Catalog::native();
        let tool = PartTool::default().for_kind(Kind::Rotor);
        let initial = world.snapshots();
        let (disc, hit) = from_above(&initial, IVec3::new(1, 1, 0));
        commit(
            &mut world,
            tool.aim(&catalog, disc, hit.target, false)
                .unwrap()
                .command
                .unwrap(),
        );
        let mounted = world.snapshots();
        let bottom = &mounted[0];
        let top = mounted.iter().find(|s| s.id == first.head).unwrap();
        let second = top.parts.iter().next().unwrap().key();
        for target in [(bottom, HitTarget::Part(first.key)), {
            let (owner, hit) = as_part(&mounted, (top, hit)).unwrap();
            (owner, hit.target)
        }] {
            let aim = tool.aim(&catalog, target.0, target.1, true).unwrap();
            assert!(aim.command.is_err());
            assert!(
                aim.guidance
                    .label
                    .unwrap()
                    .contains("请先拆除直接安装在转盘上的部件")
            );
        }
        let remove = tool
            .aim(&catalog, top, HitTarget::Part(second), true)
            .unwrap();
        commit(&mut world, remove.command.unwrap());
        let state = world.snapshot(first.base).unwrap();
        let remove = tool
            .aim(&catalog, &state, HitTarget::Part(first.key), true)
            .unwrap();
        commit(&mut world, remove.command.unwrap());
        assert_eq!(world.snapshots().len(), 1);
        assert!(world.snapshot(first.base).unwrap().parts.is_empty());
    }

    #[test]
    fn only_original_disc_cells_belong_to_the_rotor() {
        let mut owned = Vec::new();
        for x in -1..=4 {
            for y in -1..=4 {
                for z in -1..=1 {
                    let cell = IVec3::new(x, y, z);
                    if disc_cell(cell) {
                        owned.push(cell);
                    }
                }
            }
        }
        assert_eq!(owned.len(), 16);
        assert!(
            owned
                .iter()
                .all(|p| p.z == 0 && (0..4).contains(&p.x) && (0..4).contains(&p.y))
        );
    }

    #[test]
    fn tool_switching_and_construction_keys_stay_available() {
        for key in [
            KeyQ, KeyE, KeyB, KeyF, KeyR, KeyX, KeyG, KeyV, Tab, Space, Escape,
        ] {
            assert!(Action::key(key, false).is_none(), "{key:?}");
        }
        for key in [KeyM, KeyN, Digit0] {
            assert!(Action::key(key, true).is_none());
        }
        for key in [ArrowLeft, ArrowRight] {
            assert!(Action::key(key, true).is_some());
        }
        assert!(can_control(Tool::Hand, true, false));
        assert!(can_control(Tool::Build, true, false));
        assert!(!can_control(Tool::Gravity, true, false));
        assert!(!can_control(Tool::Weld, true, false));
        assert!(!can_control(Tool::Hand, false, false));
        assert!(!can_control(Tool::Build, true, true));
    }

    #[test]
    fn power_and_speed_controls_are_independent_and_bounded() {
        let mut drive = (false, 15);
        for (key, expected) in [
            (ArrowRight, (false, 16)),
            (KeyM, (true, 16)),
            (KeyN, (true, -16)),
            (ArrowLeft, (true, -17)),
            (KeyM, (false, -17)),
            (KeyN, (false, 17)),
            (Digit0, (false, 0)),
            (KeyM, (true, 0)),
        ] {
            drive = Action::key(key, false).unwrap().apply(drive);
            assert_eq!(drive, expected);
        }
        for (key, expected) in [(ArrowLeft, -30), (ArrowRight, 30)] {
            for _ in 0..100 {
                drive = Action::key(key, true).unwrap().apply(drive);
            }
            assert_eq!(drive, (true, expected));
        }
    }
}

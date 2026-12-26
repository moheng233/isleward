use super::{
    Command, Driver, GameResult, Hit, HitTarget, KeyCode, SpatialId, SpatialSnapshot, Tool,
    Workshop,
};
use crate::logic::{RotorCommand, RotorState, mechanisms::MAX_RPM};

pub(super) fn aimed(state: &SpatialSnapshot, target: HitTarget) -> Option<RotorState> {
    match target {
        HitTarget::Part(key) => state.rotor(key),
        HitTarget::Voxel { cell, .. } if RotorState::disk_cell(cell) => state.rotor_head(),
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
    let Some(rotor) = state.rotor_head().filter(|_| RotorState::disk_cell(cell)) else {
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum EditSetting {
    Power(bool),
    Reverse(bool),
    Adjust(i16),
    Speed(i16),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum MenuAction {
    Edit(EditSetting),
    Apply,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Settings {
    pub live: RotorState,
    initial: RotorCommand,
    pub powered: bool,
    pub reverse: bool,
    pub speed: i16,
    pub queue_full: bool,
}

impl Settings {
    fn open(live: RotorState, pending: Option<(SpatialId, RotorCommand)>) -> Self {
        let initial = pending
            .filter(|(head, c)| *head == live.head && c.base == live.base && c.key == live.key)
            .map(|(_, c)| c)
            .unwrap_or(RotorCommand {
                base: live.base,
                key: live.key,
                powered: live.powered,
                target_rpm: live.target_rpm,
            });
        Self {
            live,
            initial,
            powered: initial.powered,
            reverse: initial.target_rpm < 0,
            speed: initial.target_rpm.abs(),
            queue_full: false,
        }
    }

    fn edit(&mut self, edit: EditSetting) {
        self.queue_full = false;
        match edit {
            EditSetting::Power(on) => self.powered = on,
            EditSetting::Reverse(reverse) => self.reverse = reverse,
            EditSetting::Adjust(delta) => self.speed = (self.speed + delta).clamp(0, MAX_RPM),
            EditSetting::Speed(speed) => self.speed = speed.clamp(0, MAX_RPM),
        }
    }

    pub(super) fn target(self) -> i16 {
        if self.reverse {
            -self.speed
        } else {
            self.speed
        }
    }

    pub(super) fn command(self) -> Option<RotorCommand> {
        let command = RotorCommand {
            powered: self.powered,
            target_rpm: self.target(),
            ..self.initial
        };
        (command != self.initial).then_some(command)
    }

    fn refresh(&mut self, states: &[SpatialSnapshot]) -> bool {
        let Some(live) = published(states, self.live.head, self.initial) else {
            return false;
        };
        self.live = live;
        true
    }
}

fn published(
    states: &[SpatialSnapshot],
    head: SpatialId,
    command: RotorCommand,
) -> Option<RotorState> {
    let i = states.binary_search_by_key(&command.base, |s| s.id).ok()?;
    states[i].rotor(command.key).filter(|r| r.head == head)
}

fn opens_settings(key: KeyCode, repeat: bool) -> bool {
    !repeat && key == KeyCode::KeyE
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

    pub(super) fn rotor_key(&mut self, key: KeyCode, repeat: bool) -> GameResult<bool> {
        if self.rotor_menu.is_some() {
            if key == KeyCode::Escape && !repeat {
                self.rotor_action(MenuAction::Cancel)?;
            }
            return Ok(true);
        }
        if !opens_settings(key, repeat) || !self.rotor_enabled() {
            return Ok(false);
        }
        let Some(target) = self.hit().and_then(|(s, h)| aimed(s, h.target)) else {
            return Ok(false);
        };
        self.grab(false)?;
        self.rotor_menu = Some(Settings::open(target, self.pending_rotor));
        self.refresh_overlay()?;
        Ok(true)
    }

    pub(super) fn rotor_action(&mut self, action: MenuAction) -> GameResult {
        let Some(menu) = &mut self.rotor_menu else {
            return Ok(());
        };
        match action {
            MenuAction::Edit(edit) => {
                menu.edit(edit);
                return self.refresh_overlay();
            }
            MenuAction::Apply => {
                if let Some(command) = menu.command() {
                    let head = menu.live.head;
                    if !self.submit_object(Command::Rotor(command))? {
                        if let Some(menu) = &mut self.rotor_menu {
                            menu.queue_full = true;
                        }
                        return Ok(());
                    }
                    if matches!(self.driver, Driver::Live(_)) {
                        self.pending_rotor = Some((head, command));
                    }
                }
            }
            MenuAction::Cancel => (),
        }
        self.rotor_menu = None;
        self.grab(true)
    }

    pub(super) fn reconcile_rotor(&mut self, states: &[SpatialSnapshot]) -> GameResult {
        if let Some((head, c)) = self.pending_rotor
            && published(states, head, c)
                .is_none_or(|r| r.powered == c.powered && r.target_rpm == c.target_rpm)
        {
            self.pending_rotor = None;
        }
        if self.rotor_menu.as_mut().is_some_and(|m| !m.refresh(states)) {
            self.rotor_action(MenuAction::Cancel)?;
            self.notice = Some((self.tick + 90, "旋转轴已拆除或移位，设置已取消"));
        }
        Ok(())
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
    use glam::IVec3;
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
    fn seat_and_disk_edit_one_rotor_without_publishing_until_apply() {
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
        let mut menu = Settings::open(fixed, None);
        assert_eq!(menu, Settings::open(moving, None));
        assert!(menu.command().is_none());
        menu.edit(EditSetting::Power(true));
        menu.edit(EditSetting::Adjust(1));
        menu.edit(EditSetting::Reverse(true));
        assert_eq!(
            world.snapshot(rotor.head).unwrap().rotor_head(),
            Some(rotor)
        );
        let c = menu.command().unwrap();
        assert_eq!((c.base, c.key), (rotor.base, rotor.key));
        assert_eq!((c.powered, c.target_rpm), (true, -16));
        let queued = Settings::open(moving, Some((moving.head, c)));
        assert!(queued.command().is_none());
        assert_eq!(queued.target(), -16);
        assert_eq!(queued.live, fixed);
        assert_eq!(
            Settings::open(moving, Some((moving.base, c))),
            Settings::open(moving, None)
        );
        let report = world.step_commands([Command::Rotor(c)]).unwrap();
        assert_eq!(report.accepted.len(), 1);
        assert_eq!(report.accepted[0].as_ref().unwrap().count, 1);
        let running = world.snapshot(rotor.head).unwrap().rotor_head().unwrap();
        assert_eq!((running.powered, running.target_rpm), (true, -16));
        assert!(running.rpm < 0. && running.power_w > 0. && running.load_n > 0.);
        assert_eq!(aimed(disk, top.target), Some(rotor));
        menu.edit(EditSetting::Speed(24));
        assert!(menu.refresh(&world.snapshots()));
        assert_eq!(menu.live, running);
        assert_eq!(menu.target(), -24);
    }

    #[test]
    fn reopen_before_publication_composes_three_applications_in_order() {
        let (mut world, axis) = mounted();
        let states = world.snapshots();
        let seat = world.snapshot(axis.base).unwrap().rotor(axis.key).unwrap();
        let (disk, hit) = from_above(&states, IVec3::new(1, 1, 0));
        let top = aimed(disk, hit.target).unwrap();
        let mut pending = None;
        let mut commands = Vec::new();
        for (target, edit) in [
            (seat, EditSetting::Power(true)),
            (top, EditSetting::Adjust(1)),
            (seat, EditSetting::Reverse(true)),
        ] {
            let mut menu = Settings::open(target, pending);
            assert_eq!(menu.live, axis);
            menu.edit(edit);
            let c = menu.command().unwrap();
            assert_eq!((c.base, c.key), (axis.base, axis.key));
            pending = Some((target.head, c));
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
        let actual = world.snapshot(axis.head).unwrap().rotor_head().unwrap();
        assert_eq!((actual.powered, actual.target_rpm), (true, -16));
        assert!(actual.rpm < 0. && actual.power_w > 0. && actual.load_n > 0.);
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
        let mut menu = Settings::open(rotor, None);
        menu.edit(EditSetting::Power(true));
        assert!(menu.refresh(&states));
        commit(&mut world, remove);
        assert!(!menu.refresh(&world.snapshots()));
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
                    if RotorState::disk_cell(cell) {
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
            KeyQ, KeyB, KeyF, KeyR, KeyX, KeyG, KeyV, Tab, Space, Escape, KeyM, KeyN, Digit0,
            ArrowLeft, ArrowRight,
        ] {
            assert!(!opens_settings(key, false), "{key:?}");
            assert!(!opens_settings(key, true), "{key:?}");
        }
        assert!(opens_settings(KeyE, false));
        assert!(!opens_settings(KeyE, true));
        assert!(can_control(Tool::Hand, true, false));
        assert!(can_control(Tool::Build, true, false));
        assert!(!can_control(Tool::Gravity, true, false));
        assert!(!can_control(Tool::Weld, true, false));
        assert!(!can_control(Tool::Hand, false, false));
        assert!(!can_control(Tool::Build, true, true));
    }

    #[test]
    fn power_and_speed_controls_are_independent_and_bounded() {
        use EditSetting::{Adjust, Power, Reverse, Speed};
        let (_, rotor) = mounted();
        let mut menu = Settings::open(rotor, None);
        for (edit, expected) in [
            (Adjust(1), (false, 16)),
            (Power(true), (true, 16)),
            (Reverse(true), (true, -16)),
            (Adjust(1), (true, -17)),
            (Power(false), (false, -17)),
            (Reverse(false), (false, 17)),
            (Speed(0), (false, 0)),
            (Power(true), (true, 0)),
            (Reverse(true), (true, 0)),
            (Adjust(1), (true, -1)),
        ] {
            menu.edit(edit);
            assert_eq!((menu.powered, menu.target()), expected);
        }
        for (reverse, expected) in [(true, -30), (false, 30)] {
            menu.edit(Reverse(reverse));
            for _ in 0..100 {
                menu.edit(Adjust(1));
            }
            assert_eq!((menu.powered, menu.target()), (true, expected));
            for _ in 0..100 {
                menu.edit(Adjust(-1));
            }
            assert_eq!((menu.powered, menu.target()), (true, 0));
        }
    }
}

use super::*;
use crate::logic::{
    Command, Outcome, TransactionId,
    weld::{WeldCommand, WeldError, WeldFace, WeldPreview},
};
use isleward_render::{
    PartIntent, PartPreview,
    preview::{Ghost, PlacementGrid, Selection as Outline, VoxelPreview},
};
use std::collections::VecDeque;

pub(super) enum Submitted {
    Travel,
    Helm,
    Edit(Option<&'static str>),
}

#[derive(Default)]
pub(super) struct Feedback {
    submitted: VecDeque<Submitted>,
    pending: Vec<TransactionId>,
}

impl Feedback {
    pub fn send(
        &mut self,
        live: &mut Realtime<Vec<SpatialSnapshot>>,
        command: impl Into<Command>,
    ) -> Result<bool, String> {
        let command = command.into();
        let message = match command {
            Command::Travel { .. } => Submitted::Travel,
            Command::Helm(_) => Submitted::Helm,
            Command::Weld(_) => Submitted::Edit(Some("正在焊接")),
            Command::Object(crate::logic::ObjectCommand::Copy { .. }) => {
                Submitted::Edit(Some("已放置副本"))
            }
            Command::Object(crate::logic::ObjectCommand::Delete { .. }) => {
                Submitted::Edit(Some("已删除整个结构"))
            }
            _ => Submitted::Edit(None),
        };
        let queued = live.submit(command)?;
        if queued {
            self.submitted.push_back(message);
        }
        Ok(queued)
    }

    pub fn receive(&mut self, id: Option<TransactionId>) -> Submitted {
        let message = self.submitted.pop_front().expect("receipt without command");
        if matches!(message, Submitted::Edit(Some(_))) {
            self.pending.extend(id);
        }
        message
    }

    pub fn settle(&mut self, outcomes: &[Outcome]) -> Option<&'static str> {
        let mut notice = None;
        for outcome in outcomes {
            let (ticket, message) = match outcome {
                Outcome::Committed(id, _) => (id, "焊接完成，已合并为一个实体"),
                Outcome::Cancelled(id) => (id, "焊接已取消"),
                Outcome::Rejected(id, _) => (id, "焊接位置受阻或结构已变更，未合并"),
            };
            if let Some(i) = self.pending.iter().position(|t| t == ticket) {
                self.pending.swap_remove(i);
                notice = Some(message);
            }
        }
        notice
    }

    pub fn advance(
        &mut self,
        world: &mut LogicWorld,
        tick: u64,
    ) -> GameResult<Option<&'static str>> {
        let mut notice = None;
        world
            .advance_before_with(tick, |r| {
                notice = self.settle(&r.outcomes).or(notice);
            })
            .map_err(BootError::Generic)?;
        Ok(notice)
    }

    pub fn replay(&mut self, id: TransactionId) {
        self.pending.push(id);
    }
}

pub(super) struct Selection {
    pub source: WeldFace,
    pub turns: u8,
    preview: Option<WeldPreview>,
}

pub(super) struct Aim {
    face: Option<WeldFace>,
    action: Result<Action, &'static str>,
}

#[derive(Clone, Copy)]
enum Action {
    Pick(WeldFace),
    Join(WeldCommand),
}

fn reason(error: WeldError) -> &'static str {
    match error {
        WeldError::SameEntity => "已选中源面，请瞄准另一个实体",
        WeldError::Stale => "结构已变更，请重新选面",
        WeldError::FixedSource => "固定岛只能作为目标，请先选择独立结构",
        WeldError::Busy => "源结构正在施工",
        WeldError::Face => "接触面不足，请旋转或更换贴合面",
        WeldError::Bounds => "焊接超出网格范围",
        WeldError::Occupied => "体素或部件重叠，请旋转或移开",
        WeldError::Reserved => "目标位置已被预留",
        WeldError::Obstructed => "玩家或其他实体挡住了焊接位置",
    }
}

impl Selection {
    fn state<'a>(&self, states: &'a [SpatialSnapshot]) -> Result<&'a SpatialSnapshot, WeldError> {
        let source = states
            .iter()
            .find(|s| s.id == self.source.entity)
            .ok_or(WeldError::Stale)?;
        self.source.check_source(source)?;
        Ok(source)
    }

    pub fn valid_in(&self, states: &[SpatialSnapshot]) -> bool {
        self.state(states).is_ok()
    }

    fn align(
        &mut self,
        states: &[SpatialSnapshot],
        target: &SpatialSnapshot,
        face: WeldFace,
    ) -> Result<Action, WeldError> {
        let command = WeldCommand {
            source: self.source,
            target: face,
            turns: self.turns,
        };
        let source = self.state(states)?;
        if self.preview.as_ref().is_none_or(|p| p.command() != command) {
            self.preview = Some(command.preview(source, target)?);
        }
        self.preview.as_ref().unwrap().check(source, target)?;
        Ok(Action::Join(command))
    }
}

impl Aim {
    pub fn message(&self) -> &'static str {
        match self.action {
            Ok(Action::Pick(_)) => "右键选择这个面，移动整件结构",
            Ok(Action::Join(_)) => "可以焊接，右键确认合并",
            Err(text) => text,
        }
    }

    pub fn present<'a>(
        &self,
        selection: Option<&'a Selection>,
        target: &SpatialSnapshot,
        layer: &mut VoxelPreview<'_>,
        grid: &mut Option<PlacementGrid>,
    ) -> Option<PartPreview<'a>> {
        let hit = self.face.filter(|face| face.entity == target.id)?;
        let blocked = self.action.is_err();
        let selected = selection.is_some_and(|s| s.source.entity == hit.entity);
        let color = if selected || matches!(self.action, Ok(Action::Pick(_))) {
            [1., 0.62, 0.055]
        } else if blocked {
            [1., 0.055, 0.015]
        } else {
            [0.015, 1., 0.68]
        };
        let cell = if selected {
            selection?.source.cell
        } else {
            hit.cell
        };
        layer.selection = Some(Outline {
            min: cell,
            max: cell,
            color,
        });
        if selected {
            return None;
        }
        let (_, face) = brush::mounting_face(hit.normal)?;
        let anchor = hit.cell.checked_add(hit.normal)?;
        if !blocked || selection.is_some() {
            *grid = Some(PlacementGrid {
                pose: target.pose,
                cell: anchor,
                face,
            });
        }
        let preview = selection?
            .preview
            .as_ref()
            .filter(|p| p.command().target == hit)?;
        layer.ghosts.extend(preview.voxels().iter().map(|change| {
            let mut tint = color;
            if !blocked
                && let Some((mat, _)) = MATERIALS
                    .iter()
                    .find(|(mat, _)| mat.slot == change.after.material())
            {
                tint = std::array::from_fn(|i| 0.45 * color[i] + 0.55 * mat.color[i]);
            }
            Ghost {
                cell: change.cell,
                shape: change.after.state().geometry(),
                color: tint,
            }
        }));
        let intent = if blocked {
            PartIntent::Blocked
        } else {
            PartIntent::Place
        };
        let mut part = PartPreview::frames(target.pose, &[], intent)
            .with_instances(target.id, preview.parts());
        part.anchor = Some(anchor);
        Some(part)
    }
}

impl Workshop {
    pub(super) fn weld_aim(&mut self) -> Aim {
        let mut face = None;
        let action = (|| {
            if self.debug_camera {
                return Err("按 F4 返回玩家视角");
            }
            let (state, hit) = pick::pick_scene(
                &self.states,
                self.camera.position,
                self.camera.forward(),
                16.,
            )
            .ok_or("请瞄准 16 m 内的体素面")?;
            let HitTarget::Voxel { cell, normal } = hit.target else {
                return Err("请瞄准体素面，而不是部件");
            };
            // The normal for a slope in the brush picker is a mounting hint, not the hit plane.
            let (origin, dir) = state
                .pose
                .local_ray(self.camera.position, self.camera.forward());
            let point = (origin + dir * hit.distance) * 8. - cell.as_dvec3() - DVec3::splat(0.5);
            if (point.dot(normal.as_dvec3()) - 0.5).abs() > 1e-6 {
                return Err("请瞄准与网格对齐的体素面");
            }
            let hit = WeldFace::new(state, cell, normal);
            face = Some(hit);
            if let Some(weld) = &mut self.weld {
                weld.align(&self.states, state, hit).map_err(reason)
            } else {
                hit.check_source(state).map_err(reason)?;
                Ok(Action::Pick(hit))
            }
        })();
        Aim { face, action }
    }

    pub(super) fn turn_weld(&mut self) {
        if let Some(weld) = &mut self.weld {
            weld.turns = (weld.turns + 1) % 4;
            weld.preview = None;
            self.notice = None;
        }
    }

    pub(super) fn cancel_weld(&mut self) {
        if self.weld.take().is_some() {
            self.notice = Some((self.tick + 30, "已取消选面"));
        }
    }

    pub(super) fn select_weld(&mut self) -> GameResult {
        self.notice = None;
        match self.weld_aim().action {
            Err(_) => return Ok(()),
            Ok(Action::Pick(source)) => {
                self.weld = Some(Selection {
                    source,
                    turns: 0,
                    preview: None,
                });
            }
            Ok(Action::Join(weld)) => {
                let command = Command::Weld(weld);
                if matches!(self.driver, Driver::Live(_)) {
                    if !self.send_live(command, 65)? {
                        return Ok(());
                    }
                    self.notice = Some((self.tick + 30, "等待确认焊接"));
                } else {
                    self.weld = None;
                    self.replay_tick(self.tick, Some(command))?;
                    self.notice = Some((self.tick + super::Action::Place.duration(), "正在焊接"));
                }
                self.weld = None;
            }
        }
        Ok(())
    }
}

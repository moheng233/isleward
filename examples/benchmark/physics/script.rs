use glam::{DVec3, IVec3};
use isleward::{
    logic::{
        Command, Control, EditCommand, LogicWorld, Outcome, PartRef, Pose, SpatialId,
        SpatialSnapshot, StructureCommand, TransactionId,
    },
    part::{PartId, PartType, Placement},
    placement::Action,
    scenes::yard,
};
use isleward_bench::Result;
use voxel::{Orientation, Symbol};

const CARGO: IVec3 = IVec3::new(-1, 5, 5);
const LEFT: i32 = -6;
const RIGHT: i32 = 12;
const CUT: i32 = 9;
const RELEASE: usize = 188;
const LANDED: usize = RELEASE + 60;
const STOP: usize = LANDED + 49;
const ABOARD: usize = STOP + 25;
pub(super) const ROUND: usize = ABOARD + 2 + Action::Dismantle.duration() as usize;

fn cells(x0: i32, x1: i32, z0: i32, z1: i32) -> impl Iterator<Item = IVec3> {
    (x0..=x1)
        .flat_map(move |x| (-9..=9).flat_map(move |y| (z0..=z1).map(move |z| IVec3::new(x, y, z))))
}

fn brush(target: SpatialId, action: Action, x0: i32, x1: i32, beam: bool) -> Command {
    let (lo, hi, material) = if beam { (0, 2, 31) } else { (3, 4, 25) };
    EditCommand {
        target,
        action,
        material: if action == Action::Place {
            Symbol::cube(material)
        } else {
            Symbol::AIR
        },
        cells: cells(x0, x1, lo, hi).collect(),
    }
    .into()
}

struct Pending {
    tx: TransactionId,
    due: usize,
    count: usize,
    revision: u64,
    event: &'static str,
}

pub(super) struct Script {
    world: LogicWorld,
    island: SpatialId,
    velocity: DVec3,
    cargo: Option<PartRef>,
    platform: Option<SpatialId>,
    pending: Option<Pending>,
    pub states: Vec<SpatialSnapshot>,
    pub event: &'static str,
    pub committed: usize,
}

impl Script {
    pub fn new(velocity: DVec3) -> Result<Self> {
        let mut world = LogicWorld::default();
        let island = world.spawn(yard::deck(), Pose::IDENTITY)?;
        world.enable_island(island, IVec3::NEG_Z, velocity)?;
        world.spawn_player(DVec3::new(0.3, -3.75, 0.))?;
        let states = world.snapshots();
        Ok(Self {
            world,
            island,
            velocity,
            cargo: None,
            platform: None,
            pending: None,
            states,
            event: "warmup",
            committed: 0,
        })
    }

    fn input(&mut self, tick: usize) -> Option<(&'static str, Command)> {
        let id = self.island;
        match tick {
            3 => Some(("beam_a", brush(id, Action::Place, LEFT, LEFT, true))),
            34 => Some(("beam_b", brush(id, Action::Place, RIGHT, RIGHT, true))),
            65 => Some(("table", brush(id, Action::Place, LEFT, RIGHT, false))),
            96 => Some((
                "cargo",
                StructureCommand {
                    target: id,
                    action: Action::Place,
                    voxels: vec![],
                    remove: vec![],
                    install: vec![
                        Placement::new(
                            PartType::native(PartId::Cargo),
                            CARGO,
                            Orientation::default(),
                        )
                        .supported_by(CARGO - IVec3::Z),
                    ],
                }
                .into(),
            )),
            127 => Some(("cut_a", brush(id, Action::Dismantle, LEFT, LEFT, true))),
            158 => Some(("release", brush(id, Action::Dismantle, RIGHT, RIGHT, true))),
            t if t == LANDED + 1 || t == STOP + 1 => {
                self.world.control(Control {
                    direction: if t == LANDED + 1 {
                        DVec3::Y
                    } else {
                        DVec3::ZERO
                    },
                    run: false,
                    jump: false,
                });
                None
            }
            t if t == ABOARD + 1 => Some((
                "recut",
                brush(self.platform.unwrap(), Action::Dismantle, CUT, CUT, false),
            )),
            _ => None,
        }
    }

    pub fn advance(&mut self, tick: usize) -> Result<()> {
        let input = self.input(tick);
        let order = input.as_ref().map(|(event, c)| {
            let (id, action, count) = match c {
                Command::Brush(c) => (c.target, c.action, c.cells.len()),
                Command::Structure(c) => (c.target, c.action, c.install.len()),
                Command::Weld(_)
                | Command::Cancel(_)
                | Command::Rotor(_)
                | Command::Helm(_)
                | Command::Object(_)
                | Command::Travel { .. } => {
                    unreachable!("物理基准只发送笔刷与结构事务")
                }
            };
            let revision = self
                .states
                .iter()
                .find(|s| s.id == id)
                .unwrap()
                .structure_revision
                + 1;
            (*event, tick + action.duration() as usize, count, revision)
        });
        let mut report = self.world.step_commands(input.map(|(_, c)| c))?;
        if report.tick != tick as u64 || report.accepted.len() != usize::from(order.is_some()) {
            return Err(format!("第 {tick} 刻回执错位").into());
        }
        if let Some((event, due, count, revision)) = order {
            let receipt = report.accepted.pop().unwrap()?;
            if receipt.count != count || self.pending.is_some() {
                return Err(
                    format!("{event} 部分受理或重叠提交：{}/{count}", receipt.count).into(),
                );
            }
            self.pending = Some(Pending {
                tx: receipt.transaction.ok_or("缺少事务身份")?,
                due,
                count,
                revision,
                event,
            });
        }
        self.committed = report.committed;
        self.event = match tick {
            LANDED => "landed",
            ABOARD => "aboard",
            _ => "none",
        };
        if self.pending.as_ref().is_some_and(|p| p.due == tick) {
            let p = self.pending.take().unwrap();
            if report.committed != p.count
                || report.outcomes != [Outcome::Committed(p.tx, p.revision)]
            {
                return Err(format!("{} 到期结算不符：{:?}", p.event, report.outcomes).into());
            }
            self.event = p.event;
        } else if report.committed != 0 || !report.outcomes.is_empty() {
            return Err(format!("第 {tick} 刻出现意外提交").into());
        }
        self.states = self.world.snapshots();
        if self.event == "cargo" {
            self.cargo = Some(
                self.world
                    .attachments(self.island)
                    .unwrap()
                    .next()
                    .ok_or("货箱未安装")?
                    .0,
            );
        }
        if tick == RELEASE {
            self.platform = Some(self.states.get(1).ok_or("末梁拆除未分裂")?.id);
        }
        Ok(())
    }

    pub fn verify(&self, tick: usize) -> Result<()> {
        let states = &self.states;
        let n = 1 + usize::from(tick >= RELEASE) + usize::from(tick == ROUND - 1);
        if states.len() != n
            || states[0].id != self.island
            || states.iter().any(|s| {
                s.tick != tick as u64
                    || s.family != self.island
                    || s.family_size() != n
                    || s.rejected != 0
            })
        {
            return Err(format!("第 {tick} 刻结构发布组不完整").into());
        }
        let player = states[0].player.ok_or("角色丢失")?;
        let owner = self.platform.unwrap_or(self.island);
        let support = player.support.map(|s| s.body);
        if (2..=LANDED).contains(&tick) && support != Some(self.island.get())
            || tick >= ABOARD && support != Some(owner.get())
        {
            return Err(format!("第 {tick} 刻支撑错误：{player:?}").into());
        }
        if let Some(old) = self.cargo {
            let part = self
                .world
                .part_ref(owner, old.key())
                .and_then(|r| self.world.part(r));
            if part.and_then(|p| p.support()) != Some(CARGO - IVec3::Z)
                || states.iter().map(|s| s.parts.len()).sum::<usize>() != 1
                || (tick >= RELEASE && self.world.part(old).is_some())
            {
                return Err(format!("第 {tick} 刻货箱身份或挂接错误").into());
            }
        }
        if tick >= RELEASE {
            let platform = &states[1];
            let offset = platform.pose.translation - states[0].pose.translation;
            if platform.id != owner
                || (tick == RELEASE
                    && !(platform.linear.z < 0.
                        && platform.linear.truncate() == self.velocity.truncate()))
                || (tick == RELEASE + 10 && !(-0.375..-0.1).contains(&offset.z))
                || (tick == LANDED
                    && !(offset.abs_diff_eq(-0.375 * DVec3::Z, 1e-5)
                        && platform.sleeping
                        && platform.linear == self.velocity))
            {
                return Err(
                    format!("第 {tick} 刻悬台轨迹错误：{offset:?} {:?}", platform.linear).into(),
                );
            }
        }
        if tick == RELEASE || tick == ROUND - 1 {
            for cell in cells(LEFT, RIGHT, 3, 4) {
                let owner = if tick == RELEASE || cell.x < CUT {
                    Some(1)
                } else if cell.x > CUT {
                    Some(2)
                } else {
                    None
                };
                if states
                    .iter()
                    .enumerate()
                    .any(|(i, s)| !s.voxels.symbol_at(cell).is_air() != (owner == Some(i)))
                {
                    return Err(format!("第 {tick} 刻台面归属错误：{cell:?}").into());
                }
            }
        }
        Ok(())
    }
}

#[test]
fn both_decks_commit_on_the_same_ticks() -> Result<()> {
    for velocity in [DVec3::ZERO, DVec3::new(0.75, 0.25, 0.)] {
        let mut script = Script::new(velocity)?;
        let mut commits = vec![];
        let mut on_table = false;
        for tick in 0..ROUND {
            script.advance(tick)?;
            script.verify(tick)?;
            if tick > LANDED {
                let p = script.states[0].player.unwrap();
                let relative = script.states[0].pose.local(p.feet);
                assert!(relative.z <= 0.25 + 1e-5, "overshot at {tick}: {p:?}");
                let aboard = p.support.map(|s| s.body) == script.platform.map(SpatialId::get);
                assert!(!on_table || aboard, "lost support at {tick}: {p:?}");
                on_table = aboard;
            }
            if script.committed > 0 {
                commits.push((tick, script.committed));
            }
        }
        assert_eq!(
            commits,
            [
                (33, 57),
                (64, 57),
                (95, 722),
                (126, 1),
                (157, 57),
                (188, 57),
                (353, 38)
            ]
        );
    }
    Ok(())
}

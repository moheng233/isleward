use glam::{DVec3, IVec3};
use isleward_logic::logic::pick::{HitTarget, pick_scene};
use isleward_logic::{
    logic::{
        Character, Command, CommandReport, Control, EditCommand, LogicWorld, Outcome, PartRef,
        Pose, SpatialId, SpatialSnapshot, StructureCommand,
    },
    part::{PartId, PartType, Placement},
    placement::Action,
};
use isleward_physics::{CELL, DT};
use std::time::Instant;
use voxel::{Orientation, Symbol, VoxelModel};

const STONE: Symbol = Symbol::cube(31);
const CARGO: IVec3 = IVec3::new(18, 13, 5);
const START: DVec3 = DVec3::new(0.625, 1.0, 0.25);
const CUT: IVec3 = IVec3::new(24, 13, 4);
const STRIP: IVec3 = IVec3::new(25, 13, 4);
const BOTTOM: DVec3 = DVec3::new(18.5, 13.5, 3.);

#[derive(Debug, PartialEq)]
struct BodyState {
    id: u64,
    revision: u64,
    pose: Pose,
    linear: DVec3,
    angular: DVec3,
    sleeping: bool,
    cargo: bool,
    cells: [Symbol; 5],
}

#[derive(Debug, PartialEq)]
struct Frame {
    tick: u64,
    player: Character,
    bodies: Vec<BodyState>,
}

fn capture(states: &[SpatialSnapshot], island: SpatialId) -> Frame {
    let tick = states[0].tick;
    let player = states[0].player.unwrap();
    let bodies: Vec<_> = states
        .iter()
        .map(|s| {
            assert_eq!((s.tick, s.family, s.player), (tick, island, Some(player)));
            assert_eq!(s.rejected, 0);
            assert_eq!(
                s.parts.len(),
                usize::from(s.parts.occupant(CARGO).is_some())
            );
            BodyState {
                id: s.id.get(),
                revision: s.structure_revision,
                pose: s.pose,
                linear: s.linear,
                angular: s.angular,
                sleeping: s.sleeping,
                cargo: !s.parts.is_empty(),
                cells: [
                    IVec3::new(10, 5, 2),
                    IVec3::new(10, 21, 2),
                    CARGO - IVec3::Z,
                    CUT,
                    STRIP,
                ]
                .map(|c| s.voxels.symbol_at(c)),
            }
        })
        .collect();
    assert_eq!(states[0].id, island);
    if tick < 246 {
        let relative = states[0].pose.local(player.feet);
        assert!(
            (relative - START).length() < 0.001,
            "站立漂移 tick={tick} relative={relative:?} velocity={:?}",
            player.velocity
        );
        assert_eq!(
            player.support.map(|s| s.body),
            Some(island.get()),
            "失去岛面支撑 tick={tick}"
        );
    }
    let platform = usize::from(tick >= 185);
    let strip = platform + usize::from(tick >= 330);
    assert_eq!(bodies.len(), strip + 1, "实体数 tick={tick}");
    for (i, body) in bodies.iter().enumerate() {
        assert_eq!(body.cargo, tick >= 123 && i == platform);
        let occupied = [
            i == 0 && (30..154).contains(&tick),
            i == 0 && (61..185).contains(&tick),
            i == platform && tick >= 92,
            i == platform && (92..330).contains(&tick),
            i == strip && tick >= 92,
        ];
        assert_eq!(
            body.cells,
            occupied.map(|v| if v { STONE } else { Symbol::AIR }),
            "局部结构 tick={tick} body={i}"
        );
    }
    Frame {
        tick,
        player,
        bodies,
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Every,
    Half,
    Delayed,
    Batch,
}

struct Replay<'a> {
    world: LogicWorld,
    island: SpatialId,
    mode: Mode,
    emit: bool,
    diagnostic: bool,
    reference: &'a [Frame],
    samples: Vec<u128>,
    trace: Vec<Frame>,
    pending: Vec<Vec<SpatialSnapshot>>,
    commits: Vec<u64>,
}

impl Replay<'_> {
    fn observe(&mut self) {
        let tick = self.world.next_tick() - 1;
        if matches!(self.mode, Mode::Half) && tick % 2 != 0 {
            assert_eq!(
                self.world.player(),
                Some(self.reference[tick as usize].player)
            );
            return;
        }
        let states = self.world.snapshots();
        assert_eq!(states[0].tick, tick);
        assert_eq!(states[0].player, self.world.player());
        let frame = capture(&states, self.island);
        if self.diagnostic && states.len() > 1 {
            let base = &states[0];
            let deck = &states[1];
            let delta = deck.pose.point(BOTTOM * CELL) - base.pose.point(BOTTOM * CELL);
            let feet = deck.pose.local(frame.player.feet);
            println!(
                "phase=trace tick={tick} dz={:.7} speed={:.7} spin={:.7} support={} local_x={:.5} local_y={:.5} gap={:.7}",
                delta.z,
                (deck.linear - base.linear).length(),
                deck.angular.length(),
                frame.player.support.map_or(0, |s| s.body),
                feet.x,
                feet.y,
                feet.z - 5. * CELL
            );
        }
        if !self.reference.is_empty() {
            assert_eq!(frame, self.reference[tick as usize], "权威轨迹 tick={tick}");
        }
        if matches!(self.mode, Mode::Delayed) {
            self.pending.push(states);
            if tick % 17 == 0 {
                self.consume();
            }
        }
        self.trace.push(frame);
    }

    fn consume(&mut self) {
        for states in self.pending.drain(..) {
            let tick = states[0].tick as usize;
            assert_eq!(
                capture(&states, self.island),
                self.reference[tick],
                "延迟快照被回写"
            );
        }
    }

    fn tick(&mut self, command: Option<Command>) -> Result<CommandReport, String> {
        let tick = self.world.next_tick();
        let start = Instant::now();
        let report = self.world.step_commands(command)?;
        self.samples.push(start.elapsed().as_nanos());
        assert_eq!(report.tick, tick);
        self.observe();
        Ok(report)
    }

    fn wait(&mut self, ticks: u64) -> Result<(), String> {
        let end = self.world.next_tick() + ticks;
        while self.world.next_tick() < end {
            if matches!(self.mode, Mode::Batch) {
                let until = (self.world.next_tick() + 7).min(end);
                self.world.advance_before(until)?;
                assert_eq!(self.world.next_tick(), until);
                self.observe();
            } else {
                let report = self.tick(None)?;
                assert_eq!(report.committed, 0);
                assert!(report.outcomes.is_empty());
            }
        }
        Ok(())
    }

    fn phase(&mut self, name: &str) {
        if self.emit {
            self.samples.sort_unstable();
            let n = self.samples.len();
            let p = |q: usize| self.samples[(n * q).div_ceil(100) - 1];
            let frame = self.trace.last().unwrap();
            let body = &frame.bodies[usize::from(frame.bodies.len() > 1)];
            let feet = frame.player.feet - frame.bodies[0].pose.translation;
            println!(
                "phase={name} moving={} tick={} ticks={n} elapsed_ns={} p50_ns={} p95_ns={} p99_ns={} bodies={} body={} support={} feet={:.5},{:.5},{:.5} player_speed={:.6} dz={:.6} relative_speed={:.6} spin={:.6}",
                frame.bodies[0].linear != DVec3::ZERO,
                frame.tick,
                self.samples.iter().sum::<u128>(),
                p(50),
                p(95),
                p(99),
                frame.bodies.len(),
                body.id,
                frame.player.support.map_or(0, |s| s.body),
                feet.x,
                feet.y,
                feet.z,
                (frame.player.velocity - frame.bodies[0].linear).length(),
                body.pose.translation.z,
                (body.linear - frame.bodies[0].linear).length(),
                body.angular.length()
            );
        }
        self.samples.clear();
    }

    fn edit(&mut self, name: &str, command: Command) -> Result<(), String> {
        let (id, action, count) = match &command {
            Command::Brush(c) => (c.target, c.action, c.cells.len()),
            Command::Structure(c) => (c.target, c.action, c.install.len()),
            Command::Object(_)
            | Command::Weld(_)
            | Command::Rotor(_)
            | Command::Helm(_)
            | Command::Travel { .. }
            | Command::Cancel(_) => {
                return Err(format!("{name} 回放编辑步骤仅支持体素笔刷和部件安装"));
            }
        };
        let revision = self.world.snapshot(id).unwrap().structure_revision;
        let due = self.world.next_tick() + action.duration();
        let report = self.tick(Some(command))?;
        assert_eq!(report.accepted.len(), 1);
        assert!(report.outcomes.is_empty() && report.committed == 0);
        let accepted = report.accepted.into_iter().next().unwrap()?;
        assert_eq!(accepted.count, count, "{name} 部分受理");
        let tx = accepted.transaction.unwrap();
        self.wait(action.duration() - 1)?;
        let old = self.world.snapshot(id).unwrap();
        assert_eq!(old.structure_revision, revision);
        assert_eq!(old.transaction(tx).unwrap().due(), due);
        let settled = self.tick(None)?;
        assert_eq!(settled.tick, due);
        assert_eq!(
            settled.outcomes,
            [Outcome::Committed(tx, revision + 1)],
            "{name}"
        );
        assert_eq!(settled.committed, count, "{name}");
        self.commits.push(settled.tick);
        self.phase(name);
        Ok(())
    }

    fn brush(
        &mut self,
        name: &str,
        target: SpatialId,
        action: Action,
        cells: Vec<IVec3>,
    ) -> Result<(), String> {
        self.edit(
            name,
            EditCommand {
                target,
                action,
                material: if action == Action::Place {
                    STONE
                } else {
                    Symbol::AIR
                },
                cells,
            }
            .into(),
        )
    }

    fn support(&self, body: SpatialId) {
        let player = self.world.player().unwrap();
        assert_eq!(
            player.support.map(|s| s.body),
            Some(body.get()),
            "{player:?}"
        );
    }

    fn owner(&self, target: SpatialId, old: PartRef) {
        let states = self.world.snapshots();
        assert_eq!(states.iter().map(|s| s.parts.len()).sum::<usize>(), 1);
        let new = self.world.part_ref(target, old.key()).unwrap();
        assert_eq!(
            self.world.part(new).unwrap().support(),
            Some(CARGO - IVec3::Z)
        );
        assert!(self.world.part(old).is_none());
    }
}

fn beam(y: i32) -> Vec<IVec3> {
    (7..21).map(|x| IVec3::new(x, y, 2)).collect()
}
fn deck(xs: std::ops::Range<i32>) -> Vec<IVec3> {
    xs.flat_map(|x| (5..22).flat_map(move |y| [IVec3::new(x, y, 3), IVec3::new(x, y, 4)]))
        .collect()
}

fn assert_deck(states: &[SpatialSnapshot], recut: bool) {
    for cell in deck(10..27) {
        let expected = if !recut || cell.x < CUT.x {
            Some(1)
        } else if cell.x > CUT.x {
            Some(2)
        } else {
            None
        };
        for (i, state) in states.iter().enumerate() {
            let symbol = if expected == Some(i) {
                STONE
            } else {
                Symbol::AIR
            };
            assert_eq!(
                state.voxels.symbol_at(cell),
                symbol,
                "台面归属 {cell:?} body={i}"
            );
        }
    }
}

fn run(velocity: DVec3, mode: Mode, reference: &[Frame], emit: bool) -> Result<Vec<Frame>, String> {
    let start = Instant::now();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(IVec3::ZERO, IVec3::new(31, 31, 1), STONE)
        .map_err(|e| format!("{e:?}"))?;
    edit.publish();
    let mut world = LogicWorld::default();
    let island = world.spawn(model, Pose::IDENTITY)?;
    world.enable_island(island, IVec3::ZERO, velocity)?;
    world.spawn_player(START)?;
    if emit {
        println!(
            "phase=build moving={} elapsed_ns={}",
            velocity != DVec3::ZERO,
            start.elapsed().as_nanos()
        );
    }
    let mut r = Replay {
        world,
        island,
        mode,
        emit,
        diagnostic: emit && std::env::var_os("PHYSICS_TRACE").is_some(),
        reference,
        samples: vec![],
        trace: vec![],
        pending: vec![],
        commits: vec![],
    };
    r.brush("beam_a", island, Action::Place, beam(5))?;
    r.brush("beam_b", island, Action::Place, beam(21))?;
    r.brush("deck", island, Action::Place, deck(10..27))?;
    let cargo = Placement::new(
        PartType::native(PartId::Cargo),
        CARGO,
        Orientation::default(),
    )
    .supported_by(CARGO - IVec3::Z);
    r.edit(
        "cargo",
        StructureCommand {
            target: island,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install: vec![cargo],
        }
        .into(),
    )?;
    let old = r.world.attachments(island).unwrap().next().unwrap().0;
    r.brush("cut_a", island, Action::Dismantle, beam(5))?;
    assert_eq!(r.world.snapshots().len(), 1);
    assert!(r.world.part(old).is_some());
    r.support(island);
    r.brush("cut_b", island, Action::Dismantle, beam(21))?;
    let states = r.world.snapshots();
    assert_eq!(states.len(), 2);
    assert_deck(&states, false);
    let platform = states[1].id;
    assert_ne!(platform, island);
    r.owner(platform, old);
    assert_eq!(states[1].linear.truncate(), velocity.truncate());
    assert!(states[1].linear.z < 0.0);
    assert!(
        (states[0].pose.translation - velocity * DT * r.world.next_tick() as f64).length() < 1e-8
    );
    assert!((r.world.player().unwrap().feet - states[0].pose.translation - START).length() < 0.001);
    r.wait(60)?;
    r.phase("land");
    let landed = r.world.snapshot(platform).unwrap();
    let base = r.world.snapshot(island).unwrap();
    let center = BOTTOM * CELL;
    let offset = landed.pose.point(center) - base.pose.point(center);
    assert!(
        (offset + DVec3::Z * CELL).length() < 0.002,
        "落地偏移 {offset:?}"
    );
    assert!((landed.linear - velocity).length() < 0.01 && landed.angular.length() < 0.01);
    assert!(landed.pose.rotation.angle_between(base.pose.rotation) < 0.002);
    r.support(island);
    r.world.control(Control {
        direction: DVec3::X,
        run: false,
        jump: false,
    });
    r.wait(24)?;
    r.phase("walk");
    r.world.control(Control::default());
    r.wait(30)?;
    r.phase("brake");
    r.support(platform);
    let player = r.world.player().unwrap();
    let feet = r.world.snapshot(platform).unwrap().pose.local(player.feet);
    assert!(
        (1.65..2.9).contains(&feet.x) && (feet.z - 5. * CELL).abs() < 0.005,
        "脚点 {feet:?}"
    );
    assert!((player.velocity - velocity).length() < 0.05);
    let scene = r.world.snapshots();
    let aim = IVec3::new(CUT.x, 8, CUT.z);
    let top = scene[1]
        .pose
        .point((aim.as_dvec3() + DVec3::new(0.5, 0.5, 1.)) * CELL);
    let (target, hit) = pick_scene(&scene, player.eye(), top - player.eye(), 4.).expect("切口可达");
    assert_eq!(target.id, platform);
    assert_eq!(
        hit.target,
        HitTarget::Voxel {
            cell: aim,
            normal: IVec3::Z
        }
    );
    r.brush(
        "recut",
        target.id,
        Action::Dismantle,
        deck(aim.x..aim.x + 1),
    )?;
    assert_eq!(target.voxels.symbol_at(aim), STONE);
    r.support(platform);
    r.owner(platform, old);
    let final_states = r.world.snapshots();
    assert_eq!(final_states.len(), 3);
    assert_deck(&final_states, true);
    assert_eq!(r.commits, [30, 61, 92, 123, 154, 185, 330]);
    r.consume();
    Ok(r.trace)
}

pub fn verify(moving: bool, emit: bool) -> Result<(), String> {
    let velocity = if moving {
        DVec3::new(0.75, 0.25, 0.)
    } else {
        DVec3::ZERO
    };
    let reference = run(velocity, Mode::Every, &[], emit)?;
    for mode in [Mode::Half, Mode::Delayed, Mode::Batch] {
        let trace = run(velocity, mode, &reference, false)?;
        assert_eq!(reference.last(), trace.last());
        if matches!(mode, Mode::Delayed) {
            assert_eq!(reference, trace);
        }
    }
    if emit {
        println!(
            "phase=verified moving={moving} ticks={} snapshot_stride=2 snapshot_delay=17 advance_stride=7",
            reference.len()
        );
    }
    Ok(())
}

#[cfg(not(test))]
fn main() -> Result<(), String> {
    for moving in [false, true] {
        verify(moving, true)?;
    }
    Ok(())
}

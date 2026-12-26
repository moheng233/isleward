use glam::{DQuat, DVec3, IVec3};
use isleward::{
    logic::{
        Control, LogicWorld, ObjectCommand, ObjectCopy, Pose, StructureCommand, WorkshopControl,
        realtime::Realtime,
    },
    part::{PartId, PartType},
    placement::Action,
    scenes::{forest, yard},
};
use std::{
    collections::VecDeque,
    thread,
    time::{Duration, Instant},
};

const PERIOD: usize = 15;
const COUNT: usize = 25;
const LAST: usize = (COUNT - 1) * PERIOD;
const END: usize = LAST + 180;

fn command(sample: ObjectCopy, i: usize, origin: DVec3, aligned: bool) -> ObjectCommand {
    let phase = i as f64 * 2.4;
    let turn = if aligned { 0. } else { 0.31 * i as f64 };
    let pose = Pose {
        translation: origin + DVec3::new(0.92 * phase.cos(), 0.79 * phase.sin(), 5.2),
        rotation: DQuat::from_rotation_z(turn),
    };
    ObjectCommand::Copy { sample, pose }
}

fn summary(stage: &str, times: &[f64]) {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let p = |k: usize| sorted[(n * k).div_ceil(100) - 1];
    let total = times.iter().sum::<f64>();
    let slow = times.iter().filter(|&&ms| ms > 1000. / 60.).count();
    println!(
        "{stage} ticks={n} total_ms={total:.2} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} max_ms={:.3} over_budget={slow} ticks_per_second={:.1}",
        p(50),
        p(95),
        p(99),
        p(100),
        n as f64 * 1000. / total
    );
}

enum Live {
    DuringDrop,
    AfterDrop,
}

fn live(
    world: LogicWorld,
    sample: ObjectCopy,
    origin: DVec3,
    aligned: bool,
    phase: Live,
) -> Result<(), String> {
    let (initial, tail) = match phase {
        Live::DuringDrop => (0, LAST as u64),
        Live::AfterDrop => (COUNT, 0),
    };
    let extra = [(60, -DVec3::X), (90, DVec3::X), (120, -DVec3::X)];
    let mut placing = (initial..COUNT)
        .map(|i| (i * PERIOD) as u64)
        .chain(extra.map(|(at, _)| tail + at))
        .peekable();
    let flight = [(LAST as u64 - 6, DVec3::X), (LAST as u64 + 6, DVec3::ZERO)];
    let mut actions = flight
        .into_iter()
        .filter(|_| initial == 0)
        .chain(
            extra
                .into_iter()
                .flat_map(|(at, v)| [(tail + at, v), (tail + at + 12, DVec3::ZERO)]),
        )
        .peekable();
    let first = world.next_tick();
    let mut host = Realtime::start_scene(world);
    let start = Instant::now();
    let mut movement = VecDeque::<(DVec3, u64, Instant)>::new();
    let mut requests = VecDeque::<(u64, Instant)>::new();
    let mut copies = initial;
    let mut accepted = 0;
    let mut late = 0;
    loop {
        if start.elapsed() > Duration::from_secs(30) {
            return Err("实时落箱超时".into());
        }
        let Some(update) = host.poll()? else {
            thread::sleep(Duration::from_millis(1));
            continue;
        };
        let state = &update.snapshot[0];
        let tick = state.tick - first;
        let player = state.player.unwrap();
        if let Some(&(v, at, sent)) = movement.front()
            && player.velocity == v
        {
            println!(
                "live movement={v:?} ticks={} ms={:.2}",
                tick - at,
                sent.elapsed().as_secs_f64() * 1000.
            );
            movement.pop_front();
        }
        for receipt in update.receipts {
            assert_eq!(receipt.accepted?, 1);
            let (at, sent) = requests.pop_front().unwrap();
            println!(
                "live copy={} ticks={} ms={:.2}",
                initial + accepted + 1,
                receipt.tick - first - at,
                sent.elapsed().as_secs_f64() * 1000.
            );
            accepted += 1;
        }
        assert_eq!(update.snapshot.len(), initial + 2 + accepted);
        let sent = Instant::now();
        if let Some((at, direction)) = actions.next_if(|(at, _)| tick >= *at) {
            late = late.max(tick - at);
            host.workshop_control(WorkshopControl {
                movement: Control {
                    direction,
                    ..Control::default()
                },
                ..WorkshopControl::default()
            })?;
            movement.push_back((3.5 * direction, tick, sent));
        }
        if let Some(at) = placing.next_if(|&at| tick >= at) {
            late = late.max(tick - at);
            assert!(host.submit(command(sample, copies, origin, aligned))?);
            requests.push_back((tick, sent));
            copies += 1;
        }
        if tick >= tail + 180 {
            println!(
                "live ticks={tick} ups={:.2} accepted={accepted} pending_inputs={} max_schedule_lag={late}",
                tick as f64 / start.elapsed().as_secs_f64(),
                movement.len() + requests.len()
            );
            if initial + accepted != COUNT + extra.len()
                || actions.peek().is_some()
                || placing.peek().is_some()
                || !requests.is_empty()
                || !movement.is_empty()
                || !player.flying()
                || player.velocity != DVec3::ZERO
            {
                return Err("实时移动、松键或复制未完成".into());
            }
            return Ok(());
        }
    }
}

fn main() -> Result<(), String> {
    let trace = std::env::args().any(|a| a == "--trace");
    let states = std::env::args().any(|a| a == "--states");
    let aligned = std::env::args().any(|a| a == "--aligned");
    let during = std::env::args().any(|a| a == "--live-drop");
    let after = std::env::args().any(|a| a == "--live");
    if during && (after || trace || states) {
        return Err("--live-drop 只与 --aligned 组合，离线轨迹请单独运行".into());
    }
    let mut world = LogicWorld::default();
    let terrain = yard::forest();
    let install = forest::island(&PartType::native(PartId::Oak), &terrain.snapshot())?;
    let origin = forest::CENTER.as_dvec3() / 8.;
    let target = world.spawn(
        terrain,
        Pose {
            translation: origin,
            ..Pose::IDENTITY
        },
    )?;
    forest::settle_all(
        &mut world,
        vec![StructureCommand {
            target,
            install,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
        }],
    )?;
    world.enable_island(target, IVec3::NEG_Z, DVec3::ZERO)?;
    let source = world.spawn_rigid(
        yard::practice_crate()?,
        Pose {
            translation: origin + DVec3::new(-2., -6., 0.8),
            ..Pose::IDENTITY
        },
        DVec3::ZERO,
    )?;
    world.spawn_player(origin + DVec3::new(-2., -7., 7.))?;
    for tick in 0..60 {
        world.workshop_control(WorkshopControl {
            movement: Control {
                jump: tick == 0 || tick == 2,
                ..Control::default()
            },
            ..WorkshopControl::default()
        });
        world.step([])?;
    }
    let player = world.player().unwrap();
    assert!(player.flying());
    let state = world.snapshot(source).unwrap();
    assert_eq!(state.free_mass, Some(196.09375));
    let sample = ObjectCopy::pick(
        &world.snapshots(),
        state.pose.point(0.375 * DVec3::Z) - player.eye(),
    )?;
    assert_eq!(sample.target(), source);
    if during {
        return live(world, sample, origin, aligned, Live::DuringDrop);
    }
    let mut times = Vec::with_capacity(END);
    let mut copies = 0;
    for tick in 0..END {
        let moving = (LAST - 6..LAST + 6).contains(&tick);
        let direction = if moving { DVec3::X } else { DVec3::ZERO };
        let placing = tick <= LAST && tick % PERIOD == 0;
        let cmd = placing.then(|| command(sample, tick / PERIOD, origin, aligned).into());
        let start = Instant::now();
        world.workshop_control(WorkshopControl {
            movement: Control {
                direction,
                ..Control::default()
            },
            ..WorkshopControl::default()
        });
        let report = world.step_commands(cmd)?;
        let published = world.snapshots();
        let ms = start.elapsed().as_secs_f64() * 1000.;
        times.push(ms);
        if placing {
            let accepted = report.accepted[0]
                .as_ref()
                .map_err(|e| format!("tick {tick}: {e}"))?;
            assert_eq!(accepted.count, 1);
            copies += 1;
        }
        assert_eq!(published.len(), copies + 2);
        assert_eq!(published[0].player.unwrap().velocity, direction * 3.5);
        if states {
            for (i, s) in published.iter().enumerate() {
                eprintln!(
                    "{tick} {i} {:?} {:?} {:?} {}",
                    s.pose, s.linear, s.angular, s.sleeping
                );
            }
        }
        if trace {
            let sleeping = published.iter().filter(|s| s.sleeping).count();
            println!("tick={tick} copies={copies} sleeping={sleeping} ms={ms:.4}");
        }
    }
    assert_eq!(copies, COUNT);
    assert!((world.player().unwrap().feet - player.feet - 0.7 * DVec3::X).length() < 1e-10);
    summary("drop", &times[..LAST]);
    summary("move", &times[LAST - 6..LAST + 6]);
    summary("tail", &times[LAST..]);
    summary("all", &times);
    if after {
        live(world, sample, origin, aligned, Live::AfterDrop)?;
    }
    Ok(())
}

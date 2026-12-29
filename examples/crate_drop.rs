use glam::{DQuat, DVec3, IVec3};
use isleward::{
    logic::{
        Control, LogicWorld, ObjectCommand, ObjectCopy, Pose, SpatialId, SpatialSnapshot,
        StructureCommand, WorkshopControl, realtime::Realtime,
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
const WINDOW: usize = 600;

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

#[derive(Default)]
struct SleepWindow {
    previous: Vec<(SpatialId, bool)>,
    centers: Vec<DVec3>,
    since: Option<u64>,
    wakeups: usize,
    tail_wakeups: usize,
    awake: usize,
    peak_awake: usize,
    active_ticks: usize,
    max_net_m: f64,
}

impl SleepWindow {
    fn observe(&mut self, states: &[SpatialSnapshot], source: SpatialId, remaining: usize) {
        let copies = states
            .iter()
            .filter(|s| s.free_mass.is_some() && s.id != source);
        if self.previous.is_empty() {
            self.previous
                .extend(copies.clone().map(|s| (s.id, s.sleeping)));
            assert_eq!(self.previous.len(), states.len() - 2);
        }
        self.awake = 0;
        let mut wakes = 0;
        for (i, s) in copies.enumerate() {
            let (id, slept) = &mut self.previous[i];
            assert_eq!(*id, s.id);
            wakes += usize::from(*slept && !s.sleeping);
            *slept = s.sleeping;
            self.awake += usize::from(!s.sleeping);
            if remaining == WINDOW {
                self.centers.push(s.debug_body_state().unwrap().center());
            } else if remaining == 0 {
                let net = self.centers[i].distance(s.debug_body_state().unwrap().center());
                self.max_net_m = self.max_net_m.max(net);
            }
        }
        if self.awake == 0 {
            self.since.get_or_insert(states[0].tick);
        } else {
            self.since = None;
        }
        self.wakeups += wakes;
        if remaining < WINDOW {
            self.tail_wakeups += wakes;
            self.peak_awake = self.peak_awake.max(self.awake);
            self.active_ticks += usize::from(self.awake != 0);
        }
    }
}

fn main() -> Result<(), String> {
    let (mut trace, mut states, mut aligned, mut during, mut after) =
        (false, false, false, false, false);
    let (mut sleep, mut ticks, mut contacts, mut require_sleep) = (None, None, false, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--trace" => trace = true,
            "--states" => states = true,
            "--aligned" => aligned = true,
            "--live-drop" => during = true,
            "--live" => after = true,
            "--contacts" => contacts = true,
            "--require-sleep" => require_sleep = true,
            "--sleep" | "--ticks" => {
                let n = args
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("{arg} 需要正整数"))?;
                let field = if arg == "--sleep" {
                    &mut sleep
                } else {
                    &mut ticks
                };
                if field.replace(n).is_some() {
                    return Err(format!("重复选项 {arg}"));
                }
            }
            _ => return Err(format!("未知选项 {arg}")),
        }
    }
    if sleep.is_none() && (ticks.is_some() || contacts || require_sleep) {
        return Err("--ticks、--contacts、--require-sleep 需配合 --sleep N".into());
    }
    if sleep.is_some() && (during || after) {
        return Err("--sleep N 不与实时模式组合".into());
    }
    if during && (after || trace || states) {
        return Err("--live-drop 只与 --aligned 组合，离线轨迹请单独运行".into());
    }
    let count = sleep.unwrap_or(COUNT);
    let end = if sleep.is_some() {
        ticks.unwrap_or(6030)
    } else {
        END
    };
    if sleep.is_some() && (end <= WINDOW || count - 1 > (end - 1 - WINDOW) / PERIOD) {
        return Err(format!("--ticks 必须在最后一次复制后至少保留 {WINDOW} 刻"));
    }
    let last = (count - 1) * PERIOD;
    let flight = last.saturating_sub(6)..last.saturating_sub(6) + 12;
    let mut times = Vec::new();
    times
        .try_reserve_exact(end)
        .map_err(|e| format!("测量刻数过大: {e}"))?;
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
    if contacts {
        world.set_contact_debug(true);
    }
    let first_tick = world.next_tick();
    let mut window = SleepWindow::default();
    let mut copies = 0;
    for tick in 0..end {
        let moving = flight.contains(&tick);
        let direction = if moving { DVec3::X } else { DVec3::ZERO };
        let placing = tick <= last && tick % PERIOD == 0;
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
        if sleep.is_some() && tick >= last {
            window.observe(&published, source, end - tick - 1);
        }
        if states {
            for (i, s) in published.iter().enumerate() {
                eprintln!(
                    "{tick} {i} {:?} {:?} {:?} {}",
                    s.pose, s.linear, s.angular, s.sleeping
                );
            }
        }
        if trace {
            let sleeping = published
                .iter()
                .filter(|s| {
                    s.sleeping && (sleep.is_none() || (s.free_mass.is_some() && s.id != source))
                })
                .count();
            println!("tick={tick} copies={copies} sleeping={sleeping} ms={ms:.4}");
        }
    }
    assert_eq!(copies, count);
    assert!((world.player().unwrap().feet - player.feet - 0.7 * DVec3::X).length() < 1e-10);
    if last > 0 {
        summary("drop", &times[..last]);
    }
    summary("move", &times[flight]);
    summary("tail", &times[last..]);
    summary("all", &times);
    if sleep.is_some() {
        summary("sleep_tail", &times[end - WINDOW..]);
        let final_tick = world.next_tick() - 1;
        let tail_origin_tick = final_tick - WINDOW as u64;
        let since = window
            .since
            .map_or_else(|| "none".to_string(), |t| t.to_string());
        println!(
            "sleep copies={count} aligned={aligned} contacts={contacts} first_tick={first_tick} final_tick={final_tick} awake={} all_asleep_since={since} wakeups={} tail_ticks={WINDOW} tail_origin_tick={tail_origin_tick} tail_peak_awake={} tail_active_ticks={} tail_wakeups={} tail_max_net_m={:.12e}",
            window.awake,
            window.wakeups,
            window.peak_awake,
            window.active_ticks,
            window.tail_wakeups,
            window.max_net_m
        );
        if require_sleep && window.active_ticks != 0 {
            return Err(format!(
                "末段 {WINDOW} 刻中有 {} 刻未全睡",
                window.active_ticks
            ));
        }
    }
    if after {
        live(world, sample, origin, aligned, Live::AfterDrop)?;
    }
    Ok(())
}

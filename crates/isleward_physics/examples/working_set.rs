use bootstarp_tasks::{TaskExecutor, TaskLimits, TaskScheduler};
use glam::DVec3;
use isleward_physics::{Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase};
use std::{hint::black_box, time::Instant};

const CASES: [&str; 6] = [
    "drop100",
    "stack1000",
    "wake10",
    "sparse10000",
    "convoy10000",
    "remote",
];
const WARMUP: usize = 4;
const TICKS: usize = 24;
const GRAVITY: DVec3 = DVec3::new(0., 0., -9.81);
const KG: f64 = 1000.;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let case = args.next().unwrap_or_else(|| "all".into());
    let rounds = args
        .next()
        .map_or(Ok(5), |n| n.parse::<usize>())
        .map_err(|e| e.to_string())?;
    let workers = args
        .next()
        .map_or(Ok(0), |s| s.parse::<usize>())
        .map_err(|e| e.to_string())?;
    if case == "--help" {
        println!(
            "working_set [all|场景名] [重复轮数，默认 5] [任务池线程数，默认 0 串行]\n\
             每轮重建，{HZ} Hz 预热 {WARMUP} 刻，连续采样 {TICKS} 刻。\n\
             drop100：100 箱从离地 0.125–0.35 m 开始自由下落，预热后仍在空中。\n\
             stack1000：250 座四层塔共用只读地板，首刻核对逐层承压，之后核对休眠与位姿。\n\
             wake10：预热同 stack1000，再向前 10 座各投 1 箱，净高 0.125 m，偏心 0.5 m，水平初速 1.25 m/s。\n\
             sparse10000 / convoy10000：无重力，间距 4 m，水平初速分别为 0 / 80 m/s。\n\
             remote：预热同 stack1000，每采样刻只重置远处三体，80 m/s 弹丸撞箱再撞墙。\n\
             同场景两版先比 input（采样前状态），再比 trace（逐刻累积）：按数组顺序混合 ID、休眠位、位姿与线/角速度的原始浮点位。\n\
             时间为最近秩分位数。工作量为采样刻总和，peak_sweeps 取最大值，last_ 只计每刻末次宽相查询。"
        );
        return Ok(());
    }
    if !(1..=10_000).contains(&rounds)
        || workers > 64
        || args.next().is_some()
        || (case != "all" && !CASES.contains(&case.as_str()))
    {
        return Err(format!(
            "用法：working_set [all|场景名] [重复轮数 1..10000] [线程数 0..64]  {CASES:?}"
        ));
    }
    let scheduler = (workers != 0)
        .then(|| {
            TaskScheduler::new(TaskLimits {
                workers,
                background_workers: workers / 2,
                ..TaskLimits::default()
            })
        })
        .transpose()?;
    let executor = scheduler.as_ref().map(TaskScheduler::executor);
    for name in CASES {
        if case == "all" || name == case {
            measure(name, rounds, executor.as_ref())?;
        }
    }
    Ok(())
}

fn cube(id: usize, center: DVec3, half: DVec3, kg: f64, gravity: DVec3) -> Body {
    Body {
        id: id as u64,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-half, half, kg),
        colliders: [Collider::cuboid(-half, half)].into(),
        gravity,
        prescribed: kg == 0.,
        sleeping: false,
    }
}

fn grid(i: usize, width: usize) -> DVec3 {
    DVec3::new((i % width) as f64, (i / width) as f64, 0.)
}

fn tower(i: usize) -> DVec3 {
    grid(i / 4, 10) * 3. + DVec3::Z * (0.5 + (i % 4) as f64)
}

fn at_rest(b: &Body, position: DVec3) {
    assert!(
        b.sleeping && b.linear == DVec3::ZERO && b.angular == DVec3::ZERO,
        "未静止：{b:?}"
    );
    assert_eq!(b.pose.translation, position, "漂移：{}", b.id);
    assert_eq!(b.pose.rotation, Pose::IDENTITY.rotation);
}

fn prepare(name: &str, broad: &mut BroadPhase) -> Result<Vec<Body>, String> {
    if matches!(name, "sparse10000" | "convoy10000") {
        let mut bodies: Vec<_> = (0..10_000)
            .map(|i| {
                let mut b = cube(
                    i + 1,
                    grid(i, 100) * 4.,
                    DVec3::splat(0.375),
                    1.,
                    DVec3::ZERO,
                );
                if name == "convoy10000" {
                    b.linear.x = 80.;
                }
                b
            })
            .collect();
        for _ in 0..WARMUP {
            broad.step(&mut bodies, DT)?;
        }
        return Ok(bodies);
    }

    let mut bodies = vec![cube(
        0,
        -0.5 * DVec3::Z,
        DVec3::new(80., 80., 0.5),
        0.,
        DVec3::ZERO,
    )];
    if name == "drop100" {
        for i in 0..100 {
            let center = grid(i, 10) * 3. + DVec3::Z * (0.625 + (i % 10) as f64 * 0.025);
            bodies.push(cube(i + 1, center, DVec3::splat(0.5), KG, GRAVITY));
        }
        for _ in 0..WARMUP {
            broad.step(&mut bodies, DT)?;
        }
        return Ok(bodies);
    }

    for i in 0..1000 {
        bodies.push(cube(i + 1, tower(i), DVec3::splat(0.5), KG, GRAVITY));
    }
    let mut loads = [0.; 1000];
    for c in broad.step_with_diagnostics(&mut bodies, DT)? {
        let i = c.second as usize - 1;
        assert_eq!(c.first, if i % 4 == 0 { 0 } else { i as u64 });
        loads[i] += c.normal.z * c.normal_impulse + c.friction_impulse.z;
    }
    for (i, load) in loads.into_iter().enumerate() {
        let weight = -GRAVITY.z * KG * DT * (4 - i % 4) as f64;
        assert!(
            (load - weight).abs() < 1e-7,
            "第 {} 箱支撑冲量 {load} != {weight}",
            i + 1
        );
    }
    for _ in 1..WARMUP {
        broad.step(&mut bodies, DT)?;
        for (i, b) in bodies[1..].iter().enumerate() {
            at_rest(b, tower(i));
        }
    }
    if name == "wake10" {
        for i in 0..10 {
            let center = tower(i * 4 + 3) + DVec3::new(0.5, 0., 1.125);
            let mut b = cube(1001 + i, center, DVec3::splat(0.5), KG, GRAVITY);
            b.linear.x = 1.25;
            bodies.push(b);
        }
    }
    if name == "remote" {
        for (i, x) in [-1.1, 0., 1.1].into_iter().enumerate() {
            let kg = if i == 2 { 0. } else { 1. };
            bodies.push(cube(
                1001 + i,
                DVec3::new(x, 200., 0.),
                DVec3::splat(0.375),
                kg,
                DVec3::ZERO,
            ));
        }
        bodies[1001].linear.x = 80.;
    }
    Ok(bodies)
}

fn fingerprint(mut hash: u64, bodies: &[Body]) -> u64 {
    for b in bodies {
        let values = b
            .pose
            .translation
            .to_array()
            .into_iter()
            .chain(b.pose.rotation.to_array())
            .chain(b.linear.to_array())
            .chain(b.angular.to_array());
        for word in [b.id, b.sleeping as u64]
            .into_iter()
            .chain(values.map(f64::to_bits))
        {
            hash = (hash ^ word).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn verify(name: &str, bodies: &[Body], tick: usize, woken: &mut [bool; 10]) {
    if matches!(name, "sparse10000" | "convoy10000") {
        let speed = if name == "convoy10000" { 80. } else { 0. };
        let velocity = speed * DVec3::X;
        for (i, b) in bodies.iter().enumerate() {
            let expected = grid(i, 100) * 4. + velocity * (DT * (tick + WARMUP) as f64);
            assert!(
                b.pose.translation.distance(expected) < 1e-10
                    && b.linear == velocity
                    && b.angular == DVec3::ZERO
            );
        }
        return;
    }
    if name == "drop100" {
        for b in &bodies[1..] {
            if tick == 1 {
                assert!(!b.sleeping && b.linear.z < 0. && b.center().z > 0.5);
            }
            if tick == TICKS {
                assert!(
                    b.sleeping && (b.center().z - 0.5).abs() < 1e-5,
                    "未落地：{b:?}"
                );
            }
        }
        return;
    }
    let first_quiet = if name == "wake10" { 40 } else { 0 };
    for i in first_quiet..1000 {
        at_rest(&bodies[1 + i], tower(i));
    }
    if name == "wake10" {
        for (i, woke) in woken.iter_mut().enumerate() {
            let load = &bodies[1001 + i];
            let top = &bodies[4 * i + 4];
            if tick == 1 {
                assert!(load.linear.z < 0. && load.center().z > 4.5);
                at_rest(top, tower(4 * i + 3));
            }
            *woke |= !top.sleeping
                && top.linear.length() > 1e-7
                && load.linear.z > GRAVITY.z * DT * tick as f64 + 1e-7;
            if tick == TICKS {
                assert!(*woke, "第 {i} 座未被落箱唤醒");
            }
        }
    }
    if name == "remote" {
        for (b, x) in bodies[1001..].iter().zip([-0.4, 0.35, 1.1]) {
            assert!(
                (b.center().x - x).abs() < 1e-6 && b.linear.length() < 1e-6,
                "远场连撞异常：{b:?}"
            );
        }
    }
}

fn measure(name: &str, rounds: usize, executor: Option<&TaskExecutor>) -> Result<(), String> {
    let workers = executor.map_or(0, |e| e.limits().workers);
    let mut reused = 0;
    let mut fixed = 0;
    let mut cached_end = 0;
    let mut common = 0;
    let (mut groups, mut tasks, mut retries, mut local_body_steps) = (0, 0, 0, 0);
    let mut ns = Vec::with_capacity(TICKS * rounds);
    let (mut contacts, mut sweeps, mut peak_sweeps) = (0, 0, 0);
    let (mut last_candidates, mut last_world_node_tests, mut sleeping) = (0, 0, 0);
    let mut reference = None;
    for _ in 0..rounds {
        let mut broad = BroadPhase::default();
        broad.set_executor(executor.cloned());
        let mut bodies = prepare(name, &mut broad)?;
        let remote = (name == "remote").then(|| bodies[1001..].to_vec());
        let input = fingerprint(0xcbf29ce484222325, &bodies);
        let mut trace = input;
        let mut woken = [false; 10];
        for tick in 1..=TICKS {
            if let Some(strike) = &remote {
                bodies[1001..].clone_from_slice(strike);
            }
            let start = Instant::now();
            broad.step(black_box(&mut bodies), DT)?;
            ns.push(start.elapsed().as_nanos());

            let work = broad.step_stats();
            let local = broad.island_stats();
            common += usize::from(local.common_translation);
            reused += local.restored_rows;
            fixed += local.fixed_rows;
            cached_end += local.cached_end_pairs;
            groups += local.groups;
            tasks += local.tasks;
            retries += local.retries;
            local_body_steps += local.local_body_steps;
            contacts += work.contact_queries;
            sweeps += work.sweep_queries;
            peak_sweeps = peak_sweeps.max(work.sweep_queries);
            last_candidates += broad.stats().candidates;
            last_world_node_tests += broad.stats().world_node_tests;
            sleeping += bodies.iter().filter(|b| b.sleeping).count();
            verify(name, &bodies, tick, &mut woken);
            trace = fingerprint(trace, &bodies);
        }
        let state = (
            input,
            trace,
            bodies.len(),
            bodies.iter().filter(|b| !b.prescribed).count(),
        );
        assert_eq!(*reference.get_or_insert(state), state, "{name} 重放不一致");
    }
    let (input, trace, bodies, dynamic) = reference.unwrap();
    ns.sort_unstable();
    let samples = ns.len();
    let percentile = |p: usize| ns[(p * samples).div_ceil(100) - 1];
    println!(
        "{{\"case\":\"{name}\",\"hz\":{HZ},\"bodies\":{bodies},\"dynamic\":{dynamic},\"warmup\":{WARMUP},\"ticks\":{TICKS},\"rounds\":{rounds},\"samples\":{samples},\
        \"input\":\"{input:016x}\",\"trace\":\"{trace:016x}\",\"contact_queries\":{contacts},\"sweep_queries\":{sweeps},\"peak_sweeps\":{peak_sweeps},\"sleeping_body_ticks\":{sleeping},\
        \"workers\":{workers},\"tasks\":{tasks},\"groups\":{groups},\"retries\":{retries},\"local_body_steps\":{local_body_steps},\"restored_rows\":{reused},\"fixed_rows\":{fixed},\"cached_end_pairs\":{cached_end},\
        \"common_translation_ticks\":{common},\"last_candidates\":{last_candidates},\"last_world_node_tests\":{last_world_node_tests},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"max_ns\":{}}}",
        percentile(50),
        percentile(95),
        percentile(99),
        percentile(100)
    );
    Ok(())
}

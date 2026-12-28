use bootstarp_tasks::{TaskExecutor, TaskLimits, TaskScheduler};
use glam::DVec3;
use isleward_physics::{Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase};
use std::{hint::black_box, time::Instant};

const CASES: [&str; 9] = [
    "drop100",
    "stack1000",
    "wake10",
    "wake10_8192",
    "sparse10000",
    "convoy10000",
    "split8192",
    "remote",
    "pads1024",
];
const WARMUP: usize = 4;
const QUIET_TICKS: usize = (HZ / 2) as usize;
const TOWER_WARMUP: usize = QUIET_TICKS + 1;
const LARGE_WARMUP: usize = 64;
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
            "working_set [all|场景名] [重复轮数，默认 5] [宿主线程数，默认 0 使用独立池，1 为单线程]\n\
             每轮重建，{HZ} Hz，塔群预热 {TOWER_WARMUP} 刻，其他场景预热 {WARMUP} 刻，连续采样 {TICKS} 刻。\n\
             drop100：100 箱从离地 0.125–0.35 m 开始自由下落，预热后仍在空中，采样后另核对休眠。\n\
             stack1000：250 座四层塔共用只读地板，首刻核对逐层承压，再核对静止等待期与休眠。\n\
             wake10：预热同 stack1000，再向前 10 座各投 1 箱，净高 0.125 m，偏心 0.5 m，水平初速 1.25 m/s。\n\
             wake10_8192：同样投 10 箱，背景增至 2048 座塔共 8192 箱，预热 {LARGE_WARMUP} 刻。\n\
             sparse10000 / convoy10000：无重力，间距 4 m，水平初速分别为 0 / 80 m/s。\n\
             split8192：同 convoy10000，改为 8192 箱且首箱减速至 79 m/s。\n\
             remote：预热同 stack1000，每采样刻只重置远处三体，80 m/s 弹丸撞箱再撞墙。\n\
             pads1024：1024 箱各由独立双垫支撑，每采样刻用竖直速度增量确认仍承压。\n\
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

fn stationary(b: &Body, position: DVec3, sleeping: bool) {
    assert!(
        b.sleeping == sleeping && b.linear == DVec3::ZERO && b.angular == DVec3::ZERO,
        "未静止：{b:?}"
    );
    assert_eq!(b.pose.translation, position, "漂移：{}", b.id);
    assert_eq!(b.pose.rotation, Pose::IDENTITY.rotation);
}

fn tower_boxes(name: &str) -> usize {
    if name == "wake10_8192" { 8192 } else { 1000 }
}

fn prepare(name: &str, warmup: usize, broad: &mut BroadPhase) -> Result<Vec<Body>, String> {
    if name == "pads1024" {
        let half = DVec3::splat(0.5);
        let mut pad = cube(0, DVec3::ZERO, half, 0., DVec3::ZERO);
        pad.colliders = [
            Collider::cuboid(-half, DVec3::new(-0.125, 0.5, 0.5)),
            Collider::cuboid(DVec3::new(0.125, -0.5, -0.5), half),
        ]
        .into();
        let mut bodies = Vec::with_capacity(2048);
        for i in 0..1024 {
            let center = grid(i, 32) * 3.;
            pad.id = (2 * i) as u64;
            pad.pose.translation = center;
            bodies.push(pad.clone());
            bodies.push(cube(2 * i + 1, center + DVec3::Z, half, KG, GRAVITY));
        }
        for _ in 0..warmup {
            broad.step(&mut bodies, DT)?;
        }
        return Ok(bodies);
    }
    if matches!(name, "sparse10000" | "convoy10000" | "split8192") {
        let count = if name == "split8192" { 8192 } else { 10_000 };
        let mut bodies: Vec<_> = (0..count)
            .map(|i| {
                let mut b = cube(
                    i + 1,
                    grid(i, 100) * 4.,
                    DVec3::splat(0.375),
                    1.,
                    DVec3::ZERO,
                );
                if name != "sparse10000" {
                    b.linear.x = 80.;
                }
                b
            })
            .collect();
        if name == "split8192" {
            bodies[0].linear.x -= 1.;
        }
        for _ in 0..warmup {
            broad.step(&mut bodies, DT)?;
        }
        return Ok(bodies);
    }

    let large = name == "wake10_8192";
    let mut bodies = vec![cube(
        0,
        -0.5 * DVec3::Z,
        DVec3::new(80., if large { 650. } else { 80. }, 0.5),
        0.,
        DVec3::ZERO,
    )];
    if name == "drop100" {
        for i in 0..100 {
            let center = grid(i, 10) * 3. + DVec3::Z * (0.625 + (i % 10) as f64 * 0.025);
            bodies.push(cube(i + 1, center, DVec3::splat(0.5), KG, GRAVITY));
        }
        for _ in 0..warmup {
            broad.step(&mut bodies, DT)?;
        }
        return Ok(bodies);
    }

    let count = tower_boxes(name);
    for i in 0..count {
        bodies.push(cube(i + 1, tower(i), DVec3::splat(0.5), KG, GRAVITY));
    }
    let mut loads = vec![0.; count];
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
    for tick in 1..=warmup {
        if tick > 1 {
            broad.step(&mut bodies, DT)?;
        }
        for (i, b) in bodies[1..].iter().enumerate() {
            stationary(b, tower(i), tick >= TOWER_WARMUP);
        }
    }
    if matches!(name, "wake10" | "wake10_8192") {
        let first = if large { 10001 } else { 1001 };
        for i in 0..10 {
            let center = tower(i * 4 + 3) + DVec3::new(0.5, 0., 1.125);
            let mut b = cube(first + i, center, DVec3::splat(0.5), KG, GRAVITY);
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
    if matches!(name, "sparse10000" | "convoy10000" | "split8192") {
        for (i, b) in bodies.iter().enumerate() {
            let speed = match (name, i) {
                ("sparse10000", _) => 0.,
                ("split8192", 0) => 79.,
                _ => 80.,
            };
            let velocity = speed * DVec3::X;
            let expected = grid(i, 100) * 4. + velocity * (DT * (tick + WARMUP) as f64);
            assert!(
                b.pose.translation.distance(expected) < 1e-10
                    && b.linear == velocity
                    && b.angular == DVec3::ZERO
                    && !b.sleeping
                    && b.pose.rotation == Pose::IDENTITY.rotation
            );
        }
        return;
    }
    if name == "drop100" {
        for (i, b) in bodies[1..].iter().enumerate() {
            if tick == 1 {
                assert!(!b.sleeping && b.linear.z < 0. && b.center().z > 0.5);
            }
            if tick >= TICKS {
                assert!(
                    b.center().distance(grid(i, 10) * 3. + DVec3::Z * 0.5) < 1e-5
                        && b.linear.length() < 1e-8
                        && b.angular.length() < 1e-8,
                    "未落地：{b:?}"
                );
            }
            if tick + WARMUP <= QUIET_TICKS {
                assert!(!b.sleeping, "提前休眠：{b:?}");
            }
            if tick == TICKS + QUIET_TICKS {
                assert!(b.sleeping, "未休眠：{b:?}");
            }
        }
        return;
    }
    let wake = matches!(name, "wake10" | "wake10_8192");
    let count = tower_boxes(name);
    let first_quiet = if wake { 40 } else { 0 };
    for i in first_quiet..count {
        stationary(&bodies[1 + i], tower(i), true);
    }
    if wake {
        for (i, woke) in woken.iter_mut().enumerate() {
            let load = &bodies[count + 1 + i];
            let top = &bodies[4 * i + 4];
            if tick == 1 {
                assert!(load.linear.z < 0. && load.center().z > 4.5);
                stationary(top, tower(4 * i + 3), true);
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
    let warmup = match name {
        "wake10_8192" => LARGE_WARMUP,
        "stack1000" | "wake10" | "remote" => TOWER_WARMUP,
        _ => WARMUP,
    };
    let workers = executor.map_or(0, |e| e.limits().workers);
    let mut reused = 0;
    let mut fixed = 0;
    let mut isolated = 0;
    let mut common = 0;
    let (mut groups, mut tasks, mut retries, mut local_body_steps) = (0, 0, 0, 0);
    let mut ns = Vec::with_capacity(TICKS * rounds);
    let (mut contacts, mut sweeps, mut peak_sweeps) = (0, 0, 0);
    let (mut last_candidates, mut last_world_node_tests, mut sleeping) = (0, 0, 0);
    let mut reference = None;
    for _ in 0..rounds {
        let mut broad = BroadPhase::default();
        broad.set_executor(executor.cloned());
        let mut bodies = prepare(name, warmup, &mut broad)?;
        let remote = (name == "remote").then(|| bodies[1001..].to_vec());
        let input = fingerprint(0xcbf29ce484222325, &bodies);
        let mut trace = input;
        let mut woken = [false; 10];
        let mut vertical = (name == "pads1024").then(|| {
            bodies
                .iter()
                .skip(1)
                .step_by(2)
                .map(|b| b.linear.z)
                .collect::<Vec<_>>()
        });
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
            isolated += local.isolated_substeps;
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
            if let Some(previous) = &mut vertical {
                for (b, velocity) in bodies.iter().skip(1).step_by(2).zip(previous) {
                    assert!(
                        !b.sleeping && b.linear.z - *velocity > GRAVITY.z * DT,
                        "{tick} {b:?}"
                    );
                    *velocity = b.linear.z;
                }
            } else {
                verify(name, &bodies, tick, &mut woken);
            }
            trace = fingerprint(trace, &bodies);
        }
        let state = (
            input,
            trace,
            bodies.len(),
            bodies.iter().filter(|b| !b.prescribed).count(),
        );
        assert_eq!(*reference.get_or_insert(state), state, "{name} 重放不一致");
        if name == "drop100" {
            for tick in TICKS + 1..=TICKS + QUIET_TICKS {
                broad.step(&mut bodies, DT)?;
                verify(name, &bodies, tick, &mut woken);
            }
        }
    }
    let (input, trace, bodies, dynamic) = reference.unwrap();
    ns.sort_unstable();
    let samples = ns.len();
    let over_budget = ns
        .iter()
        .filter(|&&t| t * HZ as u128 > 1_000_000_000)
        .count();
    let percentile = |p: usize| ns[(p * samples).div_ceil(100) - 1];
    println!(
        "{{\"case\":\"{name}\",\"hz\":{HZ},\"bodies\":{bodies},\"dynamic\":{dynamic},\"warmup\":{warmup},\"ticks\":{TICKS},\"rounds\":{rounds},\"samples\":{samples},\
        \"input\":\"{input:016x}\",\"trace\":\"{trace:016x}\",\"contact_queries\":{contacts},\"sweep_queries\":{sweeps},\"peak_sweeps\":{peak_sweeps},\"sleeping_body_ticks\":{sleeping},\
        \"workers\":{workers},\"tasks\":{tasks},\"groups\":{groups},\"retries\":{retries},\"local_body_steps\":{local_body_steps},\"restored_rows\":{reused},\"fixed_rows\":{fixed},\
        \"common_translation_ticks\":{common},\"isolated_substeps\":{isolated},\"over_budget\":{over_budget},\"last_candidates\":{last_candidates},\"last_world_node_tests\":{last_world_node_tests},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"max_ns\":{}}}",
        percentile(50),
        percentile(95),
        percentile(99),
        percentile(100)
    );
    Ok(())
}

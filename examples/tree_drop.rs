use glam::{DQuat, DVec3, IVec3};
use isleward::{
    logic::{
        Control, LogicWorld, ObjectCommand, ObjectCopy, Pose, SmallStepConfig, SpatialSnapshot,
        StructureCommand, WorkshopControl, debug::Collider,
    },
    part::{PartId, PartType},
    placement::{Action, Change},
    scenes::{forest, yard},
};
use isleward_logic::material::GRASS;
use std::{f64::consts::FRAC_PI_2, time::Instant};
use voxel::Symbol;

fn setup(
    high: bool,
    solver: Option<SmallStepConfig>,
) -> Result<(LogicWorld, ObjectCopy, DVec3, DVec3), String> {
    let mut world = LogicWorld::default();
    world.set_small_steps(solver)?;
    let mut terrain = yard::forest();
    let origin = forest::CENTER.as_dvec3() / 8.;
    let install = forest::island(&PartType::native(PartId::Oak), &terrain.snapshot())?;
    if high {
        let foot = IVec3::new(32, 180, 0);
        let ground = terrain.snapshot();
        let z = (-12..=12)
            .rev()
            .find(|&z| !ground.symbol_at(foot.with_z(z)).is_air())
            .ok_or("高柱缺少地基")?;
        let mut edit = terrain.begin_edit();
        edit.fill(
            foot.with_z(z + 1),
            foot.with_z(671),
            ground.symbol_at(foot.with_z(z)),
        )
        .map_err(|e| format!("高柱: {e:?}"))?;
        edit.publish();
    }
    let ground = terrain.snapshot();
    let trees = install.len();
    let target = world.spawn(
        terrain,
        Pose {
            translation: origin,
            ..Pose::IDENTITY
        },
    )?;
    forest::settle(
        &mut world,
        StructureCommand {
            target,
            install,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
        },
    )?;
    world.enable_island(target, IVec3::NEG_Z, DVec3::ZERO)?;
    let (_, tree) = world
        .attachments(target)
        .unwrap()
        .min_by_key(|(_, t)| t.support().unwrap().length_squared())
        .ok_or("林岛没有树")?;
    let key = tree.key();
    let cfg = tree.tree_config().unwrap();
    let stem = tree.occupancy().next().unwrap();
    let z = stem.min.z - 1;
    let lo = stem.min.with_z(z);
    let hi = stem.max.with_z(z + 1);
    let base = (lo + hi).as_dvec3().with_z(2. * z as f64) / 16.;
    let cells = ((hi.x - lo.x) * (hi.y - lo.y)) as u64;
    let mut cut = Vec::new();
    for y in lo.y - 1..=hi.y {
        for x in lo.x - 1..=hi.x {
            let p = IVec3::new(x, y, z);
            let inside = (lo.x..hi.x).contains(&x) && (lo.y..hi.y).contains(&y);
            let cell = if inside {
                assert_eq!(ground.symbol_at(p), Symbol::cube(GRASS));
                p - IVec3::Z
            } else {
                p
            };
            let before = ground.symbol_at(cell);
            if !before.is_air() {
                cut.push(Change {
                    cell,
                    before,
                    after: Symbol::AIR,
                });
            }
        }
    }
    println!(
        "site trees={trees} lo={lo:?} hi={hi:?} base={base:?} cells={cells} cut={} cfg={cfg:?}",
        cut.len()
    );
    let removed = cut.len() as u64;
    forest::settle(
        &mut world,
        StructureCommand {
            target,
            install: vec![],
            action: Action::Dismantle,
            voxels: cut,
            remove: vec![],
        },
    )?;
    let states = world.snapshots();
    assert_eq!(states.len(), 2);
    let source = &states[1];
    assert_eq!(states[0].id, target);
    assert_eq!(states[0].parts.iter().count(), trees - 1);
    assert_eq!(
        states[0].voxels.occupied_voxels() + cells + removed,
        ground.occupied_voxels()
    );
    assert_eq!(source.voxels.occupied_voxels(), cells);
    assert_eq!(source.parts.iter().count(), 1);
    assert_eq!(source.parts.iter().next().unwrap().key(), key);
    for y in lo.y..hi.y {
        for x in lo.x..hi.x {
            let cell = IVec3::new(x, y, z);
            assert_eq!(source.voxels.symbol_at(cell), ground.symbol_at(cell));
            assert!(states[0].voxels.symbol_at(cell).is_air());
        }
    }
    let body = source.debug_body().unwrap();
    println!(
        "detached kg={} center={:?} raw={} solved={} colliders={:?}",
        body.mass,
        body.center - origin,
        body.raw.len(),
        body.solved().count(),
        body.raw
    );
    let id = source.id;
    let player = origin + base * 0.8 + DVec3::Z * 7.;
    drop(states);
    world.spawn_player(player)?;
    for t in 0..60 {
        world.workshop_control(WorkshopControl {
            movement: Control {
                jump: t == 0 || t == 2,
                ..Control::default()
            },
            ..WorkshopControl::default()
        });
        world.step([])?;
    }
    let player = world.player().unwrap();
    assert!(player.flying());
    let state = world.snapshot(id).unwrap();
    println!(
        "warm sleeping={} pose={:?} eye={:?}",
        state.sleeping,
        state.pose,
        player.eye() - origin
    );
    let sample = ObjectCopy::pick(
        &world.snapshots(),
        state.pose.point(base + DVec3::Z * 0.4) - player.eye(),
    )?;
    assert_eq!(sample.target(), id);
    let surface = (0..10)
        .rev()
        .find(|&z| !ground.symbol_at(IVec3::Z * z).is_air())
        .unwrap();
    let site = origin + DVec3::Z * (surface + 1) as f64 / 8.;
    let ceiling = (ground.aabb().unwrap().max.z + 1) as f64 / 8. + 16.;
    println!(
        "picked local={:?} site={site:?} ceiling={ceiling}",
        sample.local_point()
    );
    Ok((world, sample, base, site))
}

fn extent(shapes: &[Collider], pose: Pose) -> (f64, f64) {
    let z = pose.rotation.conjugate() * DVec3::Z;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for s in shapes {
        let h = (s.max - s.min).dot(z.abs()) * 0.5;
        let c = (s.max + s.min).dot(z) * 0.5 + pose.translation.z;
        min = min.min(c - h);
        max = max.max(c + h);
    }
    (min, max)
}

fn audit(t: usize, states: &[SpatialSnapshot]) {
    let index = |id| states.iter().position(|s| s.id == id).unwrap();
    if let Some(frame) = states[0].debug_contacts() {
        assert_eq!(frame.tick, states[0].tick);
        println!(
            "frame {t} {} {} {} {}",
            frame.events.len(),
            frame.final_contacts.len(),
            frame.truncated as u8,
            frame.source_tick
        );
        for c in &frame.final_contacts {
            println!(
                "edge {t} {} {} {} {} {} {}",
                index(c.first),
                index(c.second),
                c.normal.z,
                c.normal_impulse,
                c.supporting as u8,
                c.penetration
            );
        }
    }
}

fn impulses(t: usize, states: &[SpatialSnapshot], world: &LogicWorld, site: DVec3) {
    if t == 0 {
        for (i, state) in states[..2].iter().enumerate() {
            let body = state.debug_body().unwrap();
            let origin = if i == 0 {
                assert_eq!(state.pose.rotation, DQuat::IDENTITY);
                site - state.pose.translation
            } else {
                state.pose.local(body.center)
            };
            for (shape, _) in body.solved() {
                assert!(shape.hull.is_none());
                let lo = shape.min - origin;
                let hi = shape.max - origin;
                println!(
                    "box {i} {} {} {} {} {} {}",
                    lo.x, lo.y, lo.z, hi.x, hi.y, hi.z
                );
            }
        }
    }
    let source = &states[1];
    let p = source.debug_body().unwrap().center - site;
    let q = source.pose.rotation;
    println!(
        "source {t} {} {} {} {} {} {} {}",
        p.x, p.y, p.z, q.x, q.y, q.z, q.w
    );
    let index = |id| states.iter().position(|s| s.id.get() == id).unwrap();
    let mut loads = std::collections::BTreeMap::new();
    for c in world.small_step_impulses().unwrap() {
        let pair = (c.first, c.second);
        *loads.entry(pair).or_insert(DVec3::ZERO) +=
            c.normal * c.normal_impulse + c.friction_impulse;
    }
    for ((a, b), j) in loads {
        println!(
            "impulse {t} {} {} {} {} {}",
            index(a),
            index(b),
            j.x,
            j.y,
            j.z
        );
    }
}

fn arguments() -> Result<(Vec<String>, Option<SmallStepConfig>), String> {
    let mut input = std::env::args().skip(1);
    let mut args = Vec::new();
    let mut legacy = false;
    let mut config: Option<SmallStepConfig> = None;
    while let Some(arg) = input.next() {
        match arg.as_str() {
            "--legacy" => legacy = true,
            "--small-steps" => {
                config.get_or_insert_default();
            }
            "--cold" => config.get_or_insert_default().warm_start = false,
            "--prediction-mm" | "--retention-mm" | "--arc-mm" => {
                let mm = input
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.)
                    .ok_or_else(|| format!("{arg} 需要正数"))?;
                let cfg = config.get_or_insert_default();
                let setting = match arg.as_str() {
                    "--prediction-mm" => &mut cfg.prediction_m,
                    "--retention-mm" => &mut cfg.retention_m,
                    _ => &mut cfg.contact_arc_m,
                };
                *setting = mm * 0.001;
            }
            "--substeps" | "--iterations" => {
                let n = input
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("{arg} 需要正整数"))?;
                let cfg = config.get_or_insert_default();
                if arg == "--substeps" {
                    cfg.substeps = n;
                } else {
                    cfg.iterations = n;
                }
            }
            _ if arg.starts_with("--") => return Err(format!("未知选项 {arg}")),
            _ => args.push(arg),
        }
    }
    if legacy && config.is_some() {
        return Err("--legacy 与子步参数不能同时使用".into());
    }
    Ok((args, (!legacy).then(|| config.unwrap_or_default())))
}

fn summary(times: &mut [u128]) {
    times.sort_unstable();
    let n = times.len();
    let ms = |pct: usize| times[(n * pct).div_ceil(100) - 1] as f64 / 1e6;
    let over_budget = times.iter().filter(|&&ns| ns > 1_000_000_000 / 60).count();
    let over_8ms = times.iter().filter(|&&ns| ns > 8_000_000).count();
    println!(
        "tail ticks={n} p50_ms={:.6} p95_ms={:.6} p99_ms={:.6} max_ms={:.6} over_budget={over_budget} over_8ms={over_8ms}",
        ms(50),
        ms(95),
        ms(99),
        ms(100)
    );
}

fn main() -> Result<(), String> {
    let (args, solver) = arguments()?;
    let parse = |i: usize, fallback: usize| -> Result<usize, String> {
        args.get(i).map_or(Ok(fallback), |x| {
            x.parse().map_err(|_| format!("无效参数 {x}"))
        })
    };
    let mode = args.first().map(String::as_str).unwrap_or("tower");
    let count = parse(1, 5)?;
    let period = parse(2, 15)?;
    let tail = parse(3, 180)?;
    let output = args.get(4).map(String::as_str);
    let capture = output == Some("audit");
    let states = output.is_some();
    if !matches!(mode, "fixed" | "tower" | "flat" | "cross" | "high")
        || count == 0
        || period == 0
        || tail == 0
        || !matches!(output, None | Some("states" | "audit" | "impulses"))
        || args.len() > 5
    {
        return Err("tree_drop fixed|tower|flat|cross|high N period tail [states|audit|impulses] [--legacy | [--substeps N] [--iterations N] [--prediction-mm D] [--retention-mm D] [--arc-mm D] [--cold]]".into());
    }
    let small_steps = solver.is_some();
    if !small_steps && output == Some("impulses") {
        return Err("--legacy 仅支持 states 或 audit 记录".into());
    }
    let last = (count - 1).checked_mul(period).ok_or("投放时长溢出")?;
    let end = last.checked_add(tail).ok_or("统计时长溢出")?;
    let (mut world, sample, base, site) = setup(mode == "high", solver)?;
    let source = world.snapshot(sample.target()).unwrap();
    let body = source.debug_body().unwrap();
    let shapes = body.raw.to_vec();
    let center = source.pose.local(body.center);
    let mass = body.mass;
    let first = world.next_tick();
    let cells = source.voxels.occupied_voxels();
    let config = source.parts.iter().next().unwrap().tree_config().unwrap();
    drop(source);
    world.set_contact_debug(capture);
    if let Some(cfg) = solver {
        println!(
            "solver small_steps substeps={} iterations={} warm_start={} prediction_m={} retention_m={} contact_arc_m={}",
            cfg.substeps,
            cfg.iterations,
            cfg.warm_start,
            cfg.prediction_m,
            cfg.retention_m,
            cfg.contact_arc_m
        );
    } else {
        println!("solver legacy");
    }
    let mut times = Vec::new();
    let mut peak_height = 0_f64;
    let mut top = site.z;
    let mut copies = 0;
    let mut rejected = 0;
    for t in 0..end {
        let placing = t <= last && t % period == 0;
        let mut pick = sample;
        if mode == "high" && placing && copies > 0 {
            let view = world.snapshots();
            let eye = world.player().unwrap().eye();
            pick = ObjectCopy::pick(&view, view.last().unwrap().pose.point(center) - eye)
                .map_err(|e| format!("tick={t} copies={copies} pick: {e}"))?;
            let slot = view.iter().position(|s| s.id == pick.target()).unwrap();
            assert!(slot >= 2);
            println!("repick {t} {slot} {}", eye.z);
        }
        let mut pose = Pose::IDENTITY;
        let cmd = placing.then(|| {
            let flat = matches!(mode, "flat" | "cross");
            if flat {
                let turn = if mode == "cross" {
                    ((t / period) % 4) as f64 * FRAC_PI_2
                } else {
                    0.
                };
                pose.rotation = DQuat::from_rotation_z(turn) * DQuat::from_rotation_y(FRAC_PI_2);
            }
            let point = if flat { center } else { base };
            pose.translation = site - pose.rotation * point;
            let z = if mode == "fixed" {
                site.z + 5.2
            } else {
                top + 0.125
            };
            pose.translation.z += z - extent(&shapes, pose).0;
            ObjectCommand::Copy { sample: pick, pose }.into()
        });
        let climb = mode == "high" && t < last && world.player().unwrap().eye().z < top + 9.;
        let start = Instant::now();
        world.workshop_control(WorkshopControl {
            movement: Control {
                run: climb,
                ..Control::default()
            },
            jump_held: climb,
            ..WorkshopControl::default()
        });
        let report = world.step_commands(cmd).map_err(|e| {
            format!(
                "mode={mode} tick={t} world_tick={} copies={copies} placing={placing}: {e}",
                first + t as u64
            )
        })?;
        let published = world.snapshots();
        let ns = start.elapsed().as_nanos();
        if t >= last {
            times.push(ns);
        }
        if small_steps {
            let stats = world.small_step_stats().ok_or("缺少小步求解统计")?;
            println!(
                "small_steps {t} reused_balance={} contacts={} solves={} warm_rows={} cached_rows={} impacts={} boundaries={} repeat_boundaries={} deferred={} sweeps={} refined_groups={} residual_groups={} max_penetration_m={} max_normal_error_mps={}",
                stats.reused_balance as u8,
                stats.contacts,
                stats.solves,
                stats.warm_rows,
                stats.cached_rows,
                stats.impacts,
                stats.boundaries,
                stats.repeat_boundaries,
                stats.deferred,
                stats.sweeps,
                stats.refined_groups,
                stats.residual_groups,
                stats.max_penetration_m,
                stats.max_normal_error_mps
            );
        }
        if placing {
            match &report.accepted[0] {
                Ok(a) => {
                    assert_eq!(a.count, 1);
                    copies += 1;
                    let s = published.last().unwrap();
                    let b = s.debug_body().unwrap();
                    assert_eq!(s.voxels.occupied_voxels(), cells);
                    assert_eq!(s.parts.iter().count(), 1);
                    assert_eq!(s.parts.iter().next().unwrap().tree_config(), Some(config));
                    assert_eq!(s.free_mass, Some(mass));
                    assert_eq!(b.raw, shapes);
                    println!(
                        "add {t} {copies} {} {} {}",
                        extent(&shapes, pose).0,
                        pose.point(center).z,
                        b.gravity.z
                    );
                }
                Err(e) => {
                    rejected += 1;
                    println!("reject {t} {} {e}", t / period + 1);
                }
            }
        }
        assert_eq!(published.len(), copies + 2);
        let mut rest = 0;
        let mut upright = 0;
        let mut free = 0;
        let mut max_offset = 0_f64;
        let mut max_speed = 0_f64;
        top = site.z;
        for (i, s) in published.iter().enumerate().skip(2) {
            let z = extent(&shapes, s.pose).1;
            top = top.max(z);
            rest += s.sleeping as usize;
            upright += ((s.pose.rotation * DVec3::Z).z > 0.9961946980917455) as usize;
            let g = s.debug_body().unwrap().gravity.z;
            free += (g == 0.) as usize;
            if t + 1 == end {
                let p = s.pose.point(center) - site;
                max_offset = max_offset.max(p.x.hypot(p.y));
                max_speed = max_speed.max(s.linear.length());
            }
            if states {
                let p = s.pose.point(center) - site;
                eprintln!(
                    "{t} {i} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {g}",
                    p.x,
                    p.y,
                    p.z,
                    s.pose.rotation.x,
                    s.pose.rotation.y,
                    s.pose.rotation.z,
                    s.pose.rotation.w,
                    s.linear.x,
                    s.linear.y,
                    s.linear.z,
                    s.angular.x,
                    s.angular.y,
                    s.angular.z,
                    s.sleeping as u8
                );
            }
        }
        if capture {
            audit(t, &published);
        } else if output == Some("impulses") {
            impulses(t, &published, &world, site);
        }
        println!(
            "tick {t} {copies} {rest} {upright} {free} {} {ns}",
            top - site.z
        );
        peak_height = peak_height.max(top - site.z);
        if t + 1 == end {
            println!(
                "result copies={copies} rejected={rejected} asleep={rest} upright={upright} zero_g={free} height_m={} peak_height_m={peak_height} max_offset_m={max_offset} max_speed_mps={max_speed}",
                top - site.z
            );
        }
    }
    summary(&mut times);
    println!("end {mode} {count} {period} {tail} {copies} {rejected}");
    Ok(())
}

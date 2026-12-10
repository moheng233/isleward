use super::metrics::{PhasedStages, TickTimings, resident_bytes};
use super::*;
use std::time::{Duration, Instant};

#[derive(Default)]
struct Measurements {
    stages: PhasedStages,
    main_elapsed: Duration,
    stable_window_resets: u64,
    pacing_wait: Duration,
    observation_elapsed: Duration,
    first_published: Option<Duration>,
    first_visible: Option<Duration>,
    first_converged: Option<Duration>,
    rss_max: Option<u64>,
    visible_samples: u64,
}

fn seconds(value: Option<Duration>) -> String {
    value
        .map(|v| format!("{:.6}", v.as_secs_f64()))
        .unwrap_or_else(|| "not_observed".into())
}

fn snapshot(demo: &Demo, elapsed: Duration, ticks: u64) {
    let stats = demo.scheduler.stats();
    let limits = demo.scheduler.limits();
    let wall = elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
    println!(
        "progress wall_seconds={wall:.6} ticks={ticks} simulation_seconds={:.6} converged={} dirty={} queued={} inflight={} desired_cells={} dispatched={} completed={} published_groups={} dispatch_per_second={:.3} completed_per_second={:.3} published_groups_per_second={:.3} blocked={:?}",
        demo.logic.simulation_time,
        demo.is_converged(),
        stats.dirty,
        stats.queued,
        stats.in_flight,
        stats.desired_cells,
        stats.dispatched,
        stats.completed,
        demo.publication.committed_groups,
        stats.dispatched as f64 / wall,
        stats.completed as f64 / wall,
        demo.publication.committed_groups as f64 / wall,
        demo.budget_blocked
    );
    println!("demo_diagnostics={:?}", demo.diagnostics());
    println!("scheduler_stats={stats:?} worker_timing=cumulative_worker_stage_not_host_latency");
    print_configuration(demo);
    println!(
        "budget usage_snapshot_bytes={} usage_scratch_bytes={} usage_result_bytes={} usage_result_slots={} limits={limits:?} frame_dispatches={} frame_commit_groups={} foreground={:?}",
        stats.snapshot_bytes,
        stats.scratch_bytes,
        stats.result_bytes,
        stats.result_slots,
        demo.frame_budget.dispatches,
        demo.frame_budget.commit_groups,
        demo.foreground_limits
    );
}

fn published_cells(demo: &Demo) -> usize {
    demo.handles
        .iter()
        .filter_map(|&handle| demo.render.instances.get(handle).ok())
        .filter_map(|instance| instance.geometry)
        .filter_map(|geometry| demo.render.geometry(geometry))
        .map(|geometry| geometry.cells.len())
        .sum()
}

pub(super) fn run(options: &RunOptions, origin: DVec3) -> GameResult {
    println!(
        "verification mode={} camera={:?} pacing={} timeout_seconds={:.6} stable_seconds={:.6} smoke_ticks={} gpu=not_run headless_ticks_are_gpu_frames=false cpu_timing=host_main_stage_wall_elapsed_including_internal_waits_excluding_pacing_rss_stdout worker_capture_preparation=async_see_scheduler_stats camera_priority=requested camera_priority_ordering=not_runtime_verified histogram_memory=bounded rss=sampled_not_true_peak",
        if options.until_converged {
            "until_converged"
        } else {
            "smoke"
        },
        options.camera,
        if options.pace_60hz {
            "60hz_wall_deadline"
        } else {
            "unpaced"
        },
        options.timeout.as_secs_f64(),
        options.stable.as_secs_f64(),
        options.frames.unwrap_or(600)
    );
    let generation_start = Instant::now();
    let world = island::world(DEFAULT_SEED, origin);
    let generation = generation_start.elapsed();
    let actual_blocks: u64 = world
        .entities
        .iter()
        .map(|e| u64::from(e.model.occupied_blocks()))
        .sum();
    println!(
        "world_generation_wall_seconds={:.6} entities={} total_nonempty_blocks={actual_blocks} island_nonempty_blocks={} expected_user_reference_blocks=20742 reference_matches={} island_voxels={:?} island_meters=512x384x15 aircraft=4",
        generation.as_secs_f64(),
        world.entities.len(),
        world.entities[0].model.occupied_blocks(),
        world.entities[0].model.occupied_blocks() == 20742,
        island::ISLAND_SIZE.to_array()
    );
    for entity in &world.entities {
        println!(
            "model entity={} version={} nonempty_blocks={} size_voxels={:?}",
            entity.identity.0,
            entity.model.version(),
            entity.model.occupied_blocks(),
            entity.spec.size.to_array()
        );
    }
    // Loading clock intentionally starts AFTER world generation, before render/task setup.
    let load_start = Instant::now();
    let mut demo = Demo::from_island_world(world).map_err(scene_error)?;
    println!(
        "host_setup_wall_seconds={:.6}",
        load_start.elapsed().as_secs_f64()
    );
    let mut camera = island::camera(origin);
    let mut measurements = Measurements {
        rss_max: resident_bytes(),
        ..Measurements::default()
    };
    let mut stable_since: Option<Instant> = None;
    let mut ticks = 0u64;
    let mut next_observation = Duration::from_secs(1);
    let mut next_paced_tick = load_start;
    let period = Duration::from_secs_f64(TICK_SECONDS);
    let mut pace_misses = 0u64;
    let mut config_printed = false;

    let outcome: GameResult = (|| {
        loop {
            if load_start.elapsed() >= options.timeout {
                return Err(BootError::Generic(format!(
                    "headless wall timeout after {:.6}s; stable_observed_seconds={:.6} required={:.6}; see final scheduler/budget/model diagnostics",
                    load_start.elapsed().as_secs_f64(),
                    stable_since.map_or(0.0, |t| t.elapsed().as_secs_f64()),
                    options.stable.as_secs_f64()
                )));
            }
            ticks += 1;
            let main_start = Instant::now();
            let mut timing = TickTimings::default();
            // In unpaced mode this is a deterministic script clock, NEVER wall time.
            let simulation_time = ticks as f64 * TICK_SECONDS;
            let stage = Instant::now();
            island::evaluate_scheduled(&mut demo.logic, &demo.tasks.executor(), simulation_time)
                .map_err(|error| scene_error(VoxelSceneError::TaskFailed(error)))?;
            if options.camera == CameraMode::Moving {
                island::replay_camera(&mut camera, origin, simulation_time);
            }
            timing.logic = stage.elapsed();
            let dirty_during_stable = stable_since.is_some() && !demo.is_converged();
            let stage = Instant::now();
            let requests = demo
                .extract_with_camera(Some(&camera))
                .map_err(scene_error)?;
            timing.extract = stage.elapsed();
            let stage = Instant::now();
            demo.update_builds(&requests, Some(&camera), BuildDeadline::Deferred)
                .map_err(scene_error)?;
            timing.update = stage.elapsed();
            let stage = Instant::now();
            let mut visible = 0usize;
            let view_projection = camera
                .view_projection()
                .ok_or_else(|| BootError::Generic("headless camera has zero viewport".into()))?;
            for &handle in &demo.handles {
                visible += demo
                    .render
                    .visible_cells(handle, camera.position, view_projection)
                    .map_err(scene_error)?
                    .len();
            }
            timing.cull = stage.elapsed();
            measurements.visible_samples =
                measurements.visible_samples.saturating_add(visible as u64);
            let has_published =
                measurements.first_published.is_none() && published_cells(&demo) > 0;
            let converged = demo.is_converged();
            timing.main = main_start.elapsed();
            measurements.main_elapsed += timing.main;
            measurements.stages.record(timing, converged);
            let now = Instant::now();
            let elapsed = now.duration_since(load_start);
            if has_published {
                measurements.first_published = Some(elapsed);
            }
            if measurements.first_visible.is_none() && visible > 0 {
                measurements.first_visible = Some(elapsed);
            }
            if stable_since.is_some() && (dirty_during_stable || !converged) {
                stable_since = None;
                measurements.stable_window_resets += 1;
            }
            if converged {
                measurements.first_converged.get_or_insert(elapsed);
                stable_since.get_or_insert(now);
            } else {
                stable_since = None;
            }
            // Check timeout again after synchronous stages: a long stage cannot pass late.
            if elapsed >= options.timeout {
                return Err(BootError::Generic(format!(
                    "headless wall timeout after stage, elapsed={:.6}s converged={converged}",
                    elapsed.as_secs_f64()
                )));
            }
            if !config_printed && !requests.is_empty() {
                let observation = Instant::now();
                println!(
                    "extract camera_priority=requested camera_priority_ordering=not_runtime_verified config={:?}",
                    requests[0].config()
                );
                config_printed = true;
                measurements.observation_elapsed += observation.elapsed();
            }
            if elapsed >= next_observation {
                let observation = Instant::now();
                snapshot(&demo, elapsed, ticks);
                if let Some(rss) = resident_bytes() {
                    measurements.rss_max = Some(measurements.rss_max.unwrap_or(0).max(rss));
                }
                next_observation = elapsed + Duration::from_secs(1);
                measurements.observation_elapsed += observation.elapsed();
            }
            if load_start.elapsed() >= options.timeout {
                return Err(BootError::Generic(
                    "headless wall timeout after observation".into(),
                ));
            }
            if options.until_converged {
                if stable_since.is_some_and(|start| now.duration_since(start) >= options.stable) {
                    break;
                }
            } else if ticks >= options.frames.unwrap_or(600) {
                break;
            }
            if options.pace_60hz {
                next_paced_tick += period;
                let now = Instant::now();
                if next_paced_tick > now {
                    let remaining_deadline = options.timeout.saturating_sub(load_start.elapsed());
                    let wait = Instant::now();
                    std::thread::sleep((next_paced_tick - now).min(remaining_deadline));
                    measurements.pacing_wait += wait.elapsed();
                } else {
                    pace_misses += 1;
                    // Do not generate a burst of catch-up ticks after an overrun.
                    next_paced_tick = now;
                }
            }
        }
        Ok(())
    })();
    let elapsed = load_start.elapsed();
    if let Some(rss) = resident_bytes() {
        measurements.rss_max = Some(measurements.rss_max.unwrap_or(0).max(rss));
    }
    snapshot(&demo, elapsed, ticks);
    println!(
        "verification_result={} convergence_certified={} wall_loading_seconds={:.6} world_generation_wall_seconds={:.6} first_published_wall_seconds={} first_visible_wall_seconds={} first_full_convergence_wall_seconds={} stable_observed_seconds={:.6} actual_published_cells={} visible_cell_samples={} pacing_overruns={} sampled_max_rss_bytes={} gpu=not_run gpu_frame_latency=not_measured",
        if outcome.is_err() {
            "failed"
        } else if options.until_converged {
            "converged"
        } else {
            "smoke_completed"
        },
        outcome.is_ok() && options.until_converged,
        elapsed.as_secs_f64(),
        generation.as_secs_f64(),
        seconds(measurements.first_published),
        seconds(measurements.first_visible),
        seconds(measurements.first_converged),
        stable_since.map_or(0.0, |start| elapsed
            .saturating_sub(start.duration_since(load_start))
            .as_secs_f64()),
        published_cells(&demo),
        measurements.visible_samples,
        pace_misses,
        measurements
            .rss_max
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unavailable".into())
    );
    measurements.stages.print();
    println!(
        "stable_window_resets={} host_elapsed main_stage_wall_seconds={:.6} pacing_sleep_wall_seconds={:.6} periodic_rss_stdout_wall_seconds={:.6} internal_worker_wait=included_in_main_not_separately_instrumented unclassified_wall=setup_and_loop_overhead gpu=not_run",
        measurements.stable_window_resets,
        measurements.main_elapsed.as_secs_f64(),
        measurements.pacing_wait.as_secs_f64(),
        measurements.observation_elapsed.as_secs_f64()
    );
    // Human-readable supplementary state only. No correctness decision parses this text.
    println!("final\n{}", demo.report());
    outcome
}

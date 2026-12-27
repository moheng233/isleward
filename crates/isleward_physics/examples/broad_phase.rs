#[path = "broad_phase/cases.rs"]
mod cases;

use cases::Scene;
use isleward_physics::{
    Body, DT,
    broad_phase::{BroadPhase, Stats, StepStats},
    solver::small_steps::SmallStepConfig,
};
use std::{hint::black_box, time::Instant};

const WARMUP: usize = 10;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "all".into());
    let samples = args
        .next()
        .map_or(Ok(100), |n| n.parse::<usize>())
        .map_err(|e| e.to_string())?;
    if !(1..=100_000).contains(&samples) || args.next().is_some() {
        return Err("用法：broad_phase [场景名|all] [采样数 1..100000]".into());
    }
    if name == "all" {
        for case in cases::NAMES {
            measure(case, samples)?;
        }
    } else {
        measure(&name, samples)?;
    }
    Ok(())
}

fn measure(name: &str, samples: usize) -> Result<(), String> {
    let mut scene = Scene::new(name)?;
    let mut linear = BroadPhase::default();
    let mut indexed = BroadPhase::bp2();
    let mut timed = BroadPhase::default();
    let mut diagnostics = BroadPhase::bp2();
    let mut spatial_step = BroadPhase::bp2();
    let mut timed_step = BroadPhase::default();
    for tick in 0..=WARMUP + samples {
        scene.set_tick(tick);
        let bodies = &scene.bodies;
        let start = Instant::now();
        let reference = black_box(linear.pairs_linear(bodies, DT));
        let linear_ns = start.elapsed().as_nanos();

        let query = |tree: &mut BroadPhase, expected: usize| {
            let start = Instant::now();
            tree.sync(bodies, DT);
            let updated = Instant::now();
            let pairs = black_box(tree.query_pairs());
            let finished = Instant::now();
            assert_eq!(pairs.len(), expected, "{name} tick {tick}");
            if expected == scene.expected {
                assert_eq!(reference, pairs, "{name} tick {tick}");
            } else {
                assert_eq!(expected, 0, "{name} needs a partial time-window oracle");
            }
            #[cfg(feature = "bench-narrow")]
            let narrow = (name != "dense").then(|| {
                let start = Instant::now();
                let limit = isleward_physics::solver::audit::sweep_limit(bodies, pairs, DT);
                (start.elapsed().as_nanos(), limit)
            });
            #[cfg(not(feature = "bench-narrow"))]
            let narrow: Option<(u128, f64)> = None;
            (
                (updated - start).as_nanos(),
                (finished - updated).as_nanos(),
                narrow,
            )
        };
        let (bp2, bp3);
        if tick % 2 == 0 {
            bp2 = query(&mut indexed, scene.expected);
            bp3 = query(&mut timed, scene.timed_candidates());
        } else {
            bp3 = query(&mut timed, scene.timed_candidates());
            bp2 = query(&mut indexed, scene.expected);
        }
        assert_eq!(
            linear.root_pairs(),
            indexed.root_pairs(),
            "{name} tick {tick}"
        );
        let Stats {
            proxies,
            leaves,
            root_tests,
            world_node_tests,
            local_node_tests,
            leaf_tests,
            candidates,
            local_builds,
            inserts,
            removals,
            reinserts,
            ..
        } = indexed.stats();
        assert_eq!(candidates, scene.expected);
        let (update_ns, query_ns, narrow) = bp2;
        let (bp3_update_ns, bp3_query_ns, timed_narrow) = bp3;
        assert_eq!(
            narrow.map(|(_, t)| t),
            timed_narrow.map(|(_, t)| t),
            "{name} tick {tick}"
        );
        let step = measure_step(&scene, &mut diagnostics)?;
        let plain = compare_steps(&scene, &mut spatial_step, &mut timed_step, tick)?;
        if (1..=WARMUP).contains(&tick) {
            continue;
        }
        let sample = tick.saturating_sub(WARMUP);
        let roots = indexed.root_pairs().len();
        let bp2_ns = update_ns + query_ns;
        let bp3_ns = bp3_update_ns + bp3_query_ns;
        let narrow_fields = match (narrow, timed_narrow) {
            (Some((a, limit)), Some((b, _))) => {
                format!("\"bp2_narrow_ns\":{a},\"bp3_narrow_ns\":{b},\"sweep_limit_s\":{limit},")
            }
            _ => String::new(),
        };
        let bp3_roots = timed.root_pairs().len();
        let Stats {
            candidates: bp3_candidates,
            leaf_tests: bp3_leaf_tests,
            local_node_tests: bp3_local_node_tests,
            pruned_roots,
            pruned_nodes,
            pruned_leaves,
            ..
        } = timed.stats();
        let bp1_roots = linear.stats().root_tests;
        println!(
            "{{\"case\":\"{name}\",\"sample\":{sample},\"tick\":{tick},\
            \"proxies\":{proxies},\"leaves\":{leaves},\"bp1_roots\":{bp1_roots},\
            \"root_tests\":{root_tests},\"world_node_tests\":{world_node_tests},\
            \"roots\":{roots},\"local_node_tests\":{local_node_tests},\
            \"leaf_tests\":{leaf_tests},\"candidates\":{candidates},\
            \"local_builds\":{local_builds},\"inserts\":{inserts},\
            \"removals\":{removals},\"reinserts\":{reinserts},\
            \"bp1_ns\":{linear_ns},\"update_ns\":{update_ns},\
            \"query_ns\":{query_ns},\"bp2_ns\":{bp2_ns},\"bp3_update_ns\":{bp3_update_ns},\
            \"bp3_query_ns\":{bp3_query_ns},\"bp3_ns\":{bp3_ns},\"bp3_roots\":{bp3_roots},\
            \"bp3_local_node_tests\":{bp3_local_node_tests},\"bp3_leaf_tests\":{bp3_leaf_tests},\
            \"bp3_candidates\":{bp3_candidates},\"pruned_roots\":{pruned_roots},\
            \"pruned_nodes\":{pruned_nodes},\"pruned_leaves\":{pruned_leaves},{narrow_fields}{step},{plain}}}"
        );
    }
    Ok(())
}

fn compare_steps(
    scene: &Scene,
    old: &mut BroadPhase,
    new: &mut BroadPhase,
    tick: usize,
) -> Result<String, String> {
    if scene.name == "dense" {
        return Ok("\"bp2_plain_ns\":null,\"bp3_plain_ns\":null,\"bp3_sweep_queries\":null".into());
    }
    let measure = |tree: &mut BroadPhase, bodies: &mut [Body]| -> Result<u128, String> {
        let start = Instant::now();
        tree.step(black_box(bodies), DT)?;
        Ok(start.elapsed().as_nanos())
    };
    let mut a = scene.bodies.clone();
    let mut b = scene.bodies.clone();
    let (bp2, bp3);
    if tick % 2 == 0 {
        bp2 = measure(old, &mut a)?;
        bp3 = measure(new, &mut b)?;
    } else {
        bp3 = measure(new, &mut b)?;
        bp2 = measure(old, &mut a)?;
    }
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(
            (x.id, x.pose, x.linear, x.angular, x.sleeping),
            (y.id, y.pose, y.linear, y.angular, y.sleeping),
            "{} tick {tick}",
            scene.name
        );
    }
    let sweeps = new.step_stats().sweep_queries;
    Ok(format!(
        "\"bp2_plain_ns\":{bp2},\"bp3_plain_ns\":{bp3},\"bp3_sweep_queries\":{sweeps}"
    ))
}

fn measure_step(scene: &Scene, solver: &mut BroadPhase) -> Result<String, String> {
    if scene.name == "dense" {
        return Ok(
            "\"contacts\":null,\"step_ns\":null,\"contact_queries\":null,\"sweep_queries\":null"
                .into(),
        );
    }
    let mut bodies = scene.bodies.clone();
    let start = Instant::now();
    let hits = black_box(solver.step_with_diagnostics(&mut bodies, DT)?);
    let ns = start.elapsed().as_nanos();
    let StepStats {
        contact_queries,
        sweep_queries,
    } = solver.step_stats();
    let substeps = SmallStepConfig::default().substeps;
    let impacts = match scene.name {
        "wake" => 1,
        "chain" | "remote" => 2,
        _ => 0,
    };
    assert_eq!(sweep_queries, substeps + impacts, "{}", scene.name);
    if solver.island_stats().common_translation && hits.is_empty() {
        assert_eq!(contact_queries, 0, "{}", scene.name);
    } else {
        assert_eq!(contact_queries, sweep_queries, "{}", scene.name);
    }
    scene.verify_step(&bodies, &hits);
    let contacts = hits.len();
    Ok(format!(
        "\"contacts\":{contacts},\"step_ns\":{ns},\
        \"contact_queries\":{contact_queries},\"sweep_queries\":{sweep_queries}"
    ))
}

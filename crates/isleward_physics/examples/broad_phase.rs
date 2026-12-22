#[path = "broad_phase/cases.rs"]
mod cases;

use cases::Scene;
use isleward_physics::{
    DT,
    broad_phase::{BroadPhase, Stats, StepStats},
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
    let mut indexed = BroadPhase::default();
    let mut solver = BroadPhase::default();
    for tick in 0..=WARMUP + samples {
        scene.set_tick(tick);
        let bodies = &scene.bodies;
        let start = Instant::now();
        let reference = black_box(linear.pairs_linear(bodies, DT));
        let linear_ns = start.elapsed().as_nanos();

        let start = Instant::now();
        indexed.sync(bodies, DT);
        let updated = Instant::now();
        let pairs = black_box(indexed.query_pairs());
        let finished = Instant::now();
        let count = pairs.len();
        assert_eq!(count, scene.expected, "{name} tick {tick}");
        assert_eq!(reference, pairs, "{name} tick {tick}");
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
        assert_eq!(candidates, count);
        let step = measure_step(&scene, &mut solver)?;
        if (1..=WARMUP).contains(&tick) {
            continue;
        }
        let sample = tick.saturating_sub(WARMUP);
        let roots = indexed.root_pairs().len();
        let update_ns = (updated - start).as_nanos();
        let query_ns = (finished - updated).as_nanos();
        let bp2_ns = update_ns + query_ns;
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
            \"query_ns\":{query_ns},\"bp2_ns\":{bp2_ns},{step}}}"
        );
    }
    Ok(())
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
    assert_eq!(contact_queries, sweep_queries + 1);
    scene.verify_step(&bodies, &hits);
    let contacts = hits.len();
    Ok(format!(
        "\"contacts\":{contacts},\"step_ns\":{ns},\
        \"contact_queries\":{contact_queries},\"sweep_queries\":{sweep_queries}"
    ))
}

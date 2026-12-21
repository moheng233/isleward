use glam::{DVec3, IVec3};
use isleward_logic::{
    logic::{Health, HealthCheck, LogicWorld, Outcome, PartRef, Pose, SpatialId, StructureCommand},
    part::{PartId, PartType, Placement},
    placement::Action,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    env,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
use voxel::{Orientation, VoxelModel};

const SIDE: usize = 64;
const PER_ISLAND: usize = SIDE * SIDE;
const SPACING: i32 = 64;
const BATCH_TICKS: u64 = 65_536;
const IDLE_TICKS: usize = 1024;
const WARMUP_TICKS: usize = 256;
const MAX_DUE_TICKS: usize = 256;
const FULL: Health = Health {
    current: 100,
    limit: 100,
};
const ACTIVE: Health = Health {
    current: 70,
    limit: 100,
};

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static REQUESTED: AtomicUsize = AtomicUsize::new(0);

fn allocated(ptr: *mut u8, old: usize, new: usize) -> *mut u8 {
    if !ptr.is_null() {
        LIVE.fetch_add(new.wrapping_sub(old), Relaxed);
        REQUESTS.fetch_add(1, Relaxed);
        REQUESTED.fetch_add(new, Relaxed);
    }
    ptr
}

// 透传 System 的指针与布局；只记成功请求的字节，不估算 RSS。
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        allocated(unsafe { System.alloc(layout) }, 0, layout.size())
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        allocated(unsafe { System.alloc_zeroed(layout) }, 0, layout.size())
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        allocated(
            unsafe { System.realloc(ptr, layout, size) },
            layout.size(),
            size,
        )
    }
}

fn args() -> Result<(usize, usize, usize), String> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let usage = "用法：forest-logic <总株数> <活跃株数> [检查义务数]，要求总株数 > 0 且 检查义务数 ≤ 活跃株数 ≤ 总株数";
    let parse = |arg: &str| arg.parse::<usize>().map_err(|_| usage.to_owned());
    let (total, active, checks) = match args.as_slice() {
        [total, active] => (parse(total)?, parse(active)?, parse(active)?),
        [total, active, checks] => (parse(total)?, parse(active)?, parse(checks)?),
        _ => return Err(usage.into()),
    };
    if total == 0 || active > total || checks > active {
        return Err(usage.into());
    }
    Ok((total, active, checks))
}

fn cell(slot: usize) -> IVec3 {
    IVec3::new(
        (slot % SIDE) as i32 * SPACING,
        (slot / SIDE) as i32 * SPACING,
        0,
    )
}

fn active_slot(n: usize, total: usize, active: usize) -> usize {
    (n as u128 * total as u128 / active as u128) as usize
}

fn commit(world: &mut LogicWorld, command: StructureCommand, count: usize, revision: u64) {
    let due = world.next_tick() + command.action.duration();
    let accepted = world.step_commands([command.into()]).expect("发出结构命令");
    assert_eq!(accepted.accepted.len(), 1);
    assert!(accepted.outcomes.is_empty());
    assert_eq!(accepted.committed, 0);
    let acceptance = accepted.accepted[0].as_ref().expect("受理结构命令");
    assert_eq!(acceptance.count, count);
    let transaction = acceptance.transaction.expect("结构事务身份");
    world.advance_before(due).expect("推进至结构事务到期前");
    let settled = world.step([]).expect("结算结构事务");
    assert_eq!(settled.tick, due);
    assert_eq!(settled.committed, count);
    assert_eq!(
        settled.outcomes,
        [Outcome::Committed(transaction, revision)]
    );
    assert!(settled.health_checks.is_empty());
}

fn assert_health(actual: Health, expected: Health, target: PartRef) {
    assert_eq!(
        (actual.current, actual.limit),
        (expected.current, expected.limit),
        "生命值不符：{target:?}"
    );
}

fn assert_counts(world: &LogicWorld, health_rows: usize, checks: usize) {
    let counts = world.state_counts();
    assert_eq!(
        (counts.health_rows, counts.checks, counts.editing),
        (health_rows, checks, 0)
    );
}

fn visit_forest(
    world: &LogicWorld,
    islands: &[SpatialId],
    oak: PartType,
    total: usize,
    mut visit: impl FnMut(usize, PartRef),
) {
    let orientation = Orientation::default();
    let origin = oak
        .definition()
        .place(IVec3::ZERO, orientation)
        .unwrap()
        .origin();
    for (island, &id) in islands.iter().enumerate() {
        let offset = island * PER_ISLAND;
        let count = PER_ISLAND.min(total - offset);
        let snapshot = world.snapshot(id).expect("岛屿快照");
        assert_eq!(snapshot.parts.len(), count);
        assert_eq!(snapshot.structure_revision, 1);
        assert!(snapshot.part_candidate.is_none());
        let mut positions = [false; PER_ISLAND];
        let mut seen = 0;
        for (target, part) in world.attachments(id).expect("岛屿挂接关系") {
            assert_eq!(target.parent(), id);
            assert_eq!(target.key(), part.key());
            assert!(part.kind().same_definition(&oak));
            assert_eq!(part.attachment().orientation(), orientation);
            let point = part.attachment().origin() - origin;
            assert!((0..SIDE as i32 * SPACING).contains(&point.x));
            assert!((0..SIDE as i32 * SPACING).contains(&point.y));
            let slot =
                point.y as usize / SPACING as usize * SIDE + point.x as usize / SPACING as usize;
            assert!(slot < count);
            assert_eq!(point, cell(slot));
            assert!(
                !std::mem::replace(&mut positions[slot], true),
                "重复网格位置：{id:?}/{slot}"
            );
            for found in [world.part(target), snapshot.parts.get(target.key())] {
                let found = found.expect("按安装身份读取橡树");
                assert_eq!(found.key(), part.key());
                assert_eq!(found.attachment(), part.attachment());
            }
            visit(offset + slot, target);
            seen += 1;
        }
        assert_eq!(seen, count);
    }
}

fn verify_values(
    world: &LogicWorld,
    islands: &[SpatialId],
    oak: PartType,
    identities: &[PartRef],
    active: usize,
) {
    visit_forest(world, islands, oak, identities.len(), |slot, target| {
        assert_eq!(target, identities[slot]);
        let rank = (slot as u128 * active as u128).div_ceil(identities.len() as u128) as usize;
        let expected = if rank < active && active_slot(rank, identities.len(), active) == slot {
            ACTIVE
        } else {
            FULL
        };
        assert_health(
            world.health(target).expect("读取森林生命值"),
            expected,
            target,
        );
    });
}

// One clock pair for the entire batch: a single idle tick may be shorter than clock resolution.
fn idle_batch(world: &mut LogicWorld) {
    let first = world.next_tick();
    let requests = REQUESTS.load(Relaxed);
    let start = Instant::now();
    for tick in first..first + BATCH_TICKS {
        let report = world.step([]).expect("推进空闲刻");
        assert_eq!(report.tick, tick);
        assert_eq!((report.committed, report.visited_structures), (0, 0));
        assert!(report.accepted.is_empty() && report.outcomes.is_empty());
        assert!(report.health_checks.is_empty());
    }
    let ns = start.elapsed().as_nanos();
    let calls = REQUESTS.load(Relaxed).wrapping_sub(requests);
    assert_eq!(calls, 0, "空闲推进不应分配内存");
    println!("phase=idle_batch ticks={BATCH_TICKS} elapsed_ns={ns} alloc_calls={calls}");
}

fn sample(world: &mut LogicWorld, phase: &str, ticks: usize, expected: &[HealthCheck]) {
    let mut samples = Vec::with_capacity(ticks);
    let requests = REQUESTS.load(Relaxed);
    let requested = REQUESTED.load(Relaxed);
    let live = LIVE.load(Relaxed);
    let start_tick = world.next_tick();
    let mut visited = 0;
    let mut consumed = 0;
    for tick in start_tick..start_tick + ticks as u64 {
        let start = Instant::now();
        let report = world.step([]).expect("推进无编辑的权威刻");
        samples.push(start.elapsed().as_nanos());
        assert_eq!(report.tick, tick);
        assert_eq!(report.committed, 0);
        assert!(report.accepted.is_empty() && report.outcomes.is_empty());
        visited += report.visited_structures;
        for (check, health) in report.health_checks {
            let scheduled = *expected.get(consumed).expect("多余的到期检查");
            assert_eq!(check, scheduled);
            assert_eq!(check.due(), tick);
            assert_health(health, ACTIVE, check.target());
            consumed += 1;
        }
        assert!(
            expected
                .get(consumed)
                .is_none_or(|check| check.due() > tick),
            "缺少到期检查：tick={tick}"
        );
    }
    assert_eq!(consumed, expected.len());
    assert_eq!(visited, 0, "空闲结构不应进入结算");
    let calls = REQUESTS.load(Relaxed).wrapping_sub(requests);
    let bytes = REQUESTED.load(Relaxed).wrapping_sub(requested);
    let live_delta = LIVE.load(Relaxed) as i128 - live as i128;
    if expected.is_empty() {
        assert_eq!((calls, bytes, live_delta), (0, 0, 0));
    }
    samples.sort_unstable();
    let percentile = |p: usize| samples[(samples.len() * p).div_ceil(100) - 1];
    println!(
        "phase={phase} ticks={ticks} p50_ns={} p95_ns={} p99_ns={} visited_structures={visited} health_checks={consumed} alloc_calls={calls} alloc_requested_bytes={bytes} live_delta_bytes={live_delta}",
        percentile(50),
        percentile(95),
        percentile(99)
    );
}

fn verify_replacement(world: &mut LogicWorld, old: PartRef, oak: PartType) {
    let due = world.next_tick() + Action::Place.duration() + 1;
    world.set_health(old, ACTIVE).expect("重装前写入旧树生命值");
    world
        .schedule_health_check(old, due)
        .expect("重装前登记旧树检查");
    assert_counts(world, 1, 1);
    commit(
        world,
        StructureCommand {
            target: old.parent(),
            action: Action::Place,
            voxels: vec![],
            remove: vec![old.key()],
            install: vec![Placement::new(oak, cell(0), Orientation::default())],
        },
        2,
        2,
    );
    assert_counts(world, 0, 0);
    assert!(world.part(old).is_none() && world.health(old).is_err());
    assert!(world.set_health(old, ACTIVE).is_err());
    assert!(world.schedule_health_check(old, due).is_err());
    let origin = oak
        .definition()
        .place(cell(0), Orientation::default())
        .unwrap();
    let (new, _) = world
        .attachments(old.parent())
        .unwrap()
        .find(|(_, part)| part.attachment() == origin)
        .expect("查找原位新树");
    assert_ne!(new.key(), old.key());
    assert_health(world.health(new).expect("读取原位新树生命值"), FULL, new);
    let report = world.step([]).expect("经过旧树应到期的刻");
    assert_eq!(report.tick, due);
    assert!(report.health_checks.is_empty());
    assert_counts(world, 0, 0);
}

fn run(total: usize, active: usize, check_count: usize) {
    let oak = PartType::native(PartId::Oak);
    let base = Placement::new(oak, cell(0), Orientation::default())
        .resolve()
        .unwrap()
        .extent();
    assert!((base.max - base.min).x <= SPACING && (base.max - base.min).y <= SPACING);
    let mut islands = Vec::with_capacity(total.div_ceil(PER_ISLAND));
    let baseline = LIVE.load(Relaxed);
    let build = Instant::now();
    let mut world = LogicWorld::default();
    for offset in (0..total).step_by(PER_ISLAND) {
        let island = islands.len();
        let pitch_m = (SIDE as f64 + 1.) * f64::from(SPACING) / 8.;
        let pose = Pose {
            translation: DVec3::new(
                (island % SIDE) as f64 * pitch_m,
                (island / SIDE) as f64 * pitch_m,
                0.,
            ),
            ..Pose::IDENTITY
        };
        let id = world.spawn(VoxelModel::empty(), pose).expect("创建岛屿");
        let count = PER_ISLAND.min(total - offset);
        commit(
            &mut world,
            StructureCommand {
                target: id,
                action: Action::Place,
                voxels: vec![],
                remove: vec![],
                install: (0..count)
                    .map(|slot| Placement::new(oak, cell(slot), Orientation::default()))
                    .collect(),
            },
            count,
            1,
        );
        islands.push(id);
    }
    let build_ns = build.elapsed().as_nanos();
    let static_live_bytes = LIVE.load(Relaxed) as i128 - baseline as i128;
    println!(
        "phase=build trees={total} active={active} checks={check_count} islands={} elapsed_ns={build_ns} static_live_bytes={static_live_bytes}",
        islands.len()
    );

    assert_counts(&world, 0, 0);
    let mut identities = vec![None; total];
    visit_forest(&world, &islands, oak, total, |slot, target| {
        identities[slot] = Some(target);
        assert_health(
            world.health(target).expect("读取静态树生命值"),
            FULL,
            target,
        );
    });
    let identities: Vec<_> = identities
        .into_iter()
        .map(|id| id.expect("缺少网格身份"))
        .collect();
    let mut keys: Vec<_> = identities.iter().map(|id| id.key()).collect();
    keys.sort_unstable();
    assert!(
        keys.windows(2).all(|pair| pair[0] != pair[1]),
        "重复安装身份"
    );
    drop(keys);
    sample(&mut world, "warmup", WARMUP_TICKS, &[]);

    let mut expected = Vec::with_capacity(check_count);
    let baseline = LIVE.load(Relaxed);
    let setup = Instant::now();
    for n in 0..active {
        let target = identities[active_slot(n, total, active)];
        world.set_health(target, ACTIVE).expect("写入活跃树生命值");
    }
    let health_live = LIVE.load(Relaxed);
    let first_due = world.next_tick() + BATCH_TICKS + IDLE_TICKS as u64;
    let waves = MAX_DUE_TICKS.min(check_count);
    for n in 0..check_count {
        let target = identities[active_slot(active_slot(n, active, check_count), total, active)];
        let due = first_due + (waves - 1 - n % waves) as u64;
        let check = world
            .schedule_health_check(target, due)
            .expect("登记检查义务");
        assert_eq!((check.target(), check.due()), (target, due));
        expected.push(check);
    }
    let setup_ns = setup.elapsed().as_nanos();
    let checks_live = LIVE.load(Relaxed);
    println!(
        "phase=sparse_setup elapsed_ns={setup_ns} health_live_delta_bytes={} checks_live_delta_bytes={}",
        health_live as i128 - baseline as i128,
        checks_live as i128 - health_live as i128
    );
    expected.sort_by_key(|check| check.due());
    assert_counts(&world, active, check_count);
    verify_values(&world, &islands, oak, &identities, active);

    let rebuild = Instant::now();
    world.rebuild_indexes();
    let rebuild_ns = rebuild.elapsed().as_nanos();
    assert_counts(&world, active, check_count);
    verify_values(&world, &islands, oak, &identities, active);
    println!("phase=rebuild elapsed_ns={rebuild_ns}");

    idle_batch(&mut world);
    sample(&mut world, "idle", IDLE_TICKS, &[]);
    assert_counts(&world, active, check_count);
    if waves > 0 {
        sample(&mut world, "due", waves, &expected);
    }
    assert_counts(&world, active, 0);
    verify_values(&world, &islands, oak, &identities, active);
    for n in 0..active {
        world
            .set_health(identities[active_slot(n, total, active)], FULL)
            .expect("写回默认生命值");
    }
    assert_counts(&world, 0, 0);
    verify_values(&world, &islands, oak, &identities, 0);
    verify_replacement(&mut world, identities[0], oak);
    println!(
        "phase=verified trees={total} active={active} checks={check_count} remaining_health_rows=0 remaining_checks=0"
    );
}

fn main() {
    let (total, active, checks) = args().unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });
    run(total, active, checks);
}

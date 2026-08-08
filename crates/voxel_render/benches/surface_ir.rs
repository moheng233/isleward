//! Phase 0 基准护栏（Criterion）：体素 → 条带 IR → 平面合并 全链路耗时基线。
//!
//! 量化「体素 → 条带 IR → 平面合并」全链路各阶段耗时，作为后续优化的
//! 回归对照基线。三类负载 + 分段计时（criterion 统计驱动）：
//!
//! - `full_generation`：8×8 区块区域（256³）全量构建（多材质墙 + 斜坡模板），
//!   逐阶段计时：build_stripes / rebuild_dirty_lines / plane_surfaces /
//!   pack_plane_segment / expand_plane / merge_plane（两模式各一）；
//! - `local_edits`：已构建区域上连续单点随机编辑 + 增量重建（每 100 次一轮）；
//! - `sparse`：90% 空块区域（中心少量体素）全量构建，观察空平面跳过。
//!
//! 运行（criterion 自动以 release profile 编译运行）：
//!
//! ```text
//! cargo bench -p voxel_render --bench surface_ir
//! ```
//!
//! 采样配置：`sample_size` 10、预热 500ms、测量 2s（全量构建单段 ~110ms，
//! 默认 100 次采样太慢）；如需调整直接修改本文件顶部常量。
//!
//! 注意：bench 文件是独立 crate，只能访问 voxel_render 的公共 API
//! （`pack_plane_segment` 经 `voxel_render::cpu::cache` 完整路径）。

use std::sync::Arc;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkGroup, Criterion, measurement::WallTime};
use voxel::surface_ir::{merge_plane, MergeMode, RecordWords};
use voxel::{I3, ModelVersion, RegionKey, Symbol, VoxelModel};
use voxel_render::cpu::cache::pack_plane_segment;
use voxel_render::cpu::{
    build_render_dirty_journal, build_stripes, expand_plane, full_stripe_tasks, BuildToken,
    CpuStripeCache, PlaneSource, PlaneSurface, StripeSourceArena, StripeTask,
};

/// 采样数（命令行可覆盖）。
const SAMPLE_SIZE: usize = 10;
/// 预热时间。
const WARM_UP: Duration = Duration::from_millis(500);
/// 测量时间。
const MEASUREMENT: Duration = Duration::from_secs(2);
/// 局部编辑负载：每轮 = 100 次编辑 + 增量重建。
const EDITS_PER_ROUND: usize = 100;

/// 一次全量管线：快照 → 全量条带任务 → 缓存行重建 → 平面表面 → 竞技场段。
///
/// `sources` 由 `plane_surfaces` 输出逐个 `insert_plane_surface` 发布（顺序 =
/// `(family, layer)` 升序）。供全量负载各阶段重复采样复用。
struct FullBuildPipeline {
    cache: CpuStripeCache,
    arena: StripeSourceArena<RecordWords>,
    region: RegionKey,
    tasks: Vec<StripeTask>,
    surfaces: Vec<PlaneSurface>,
    sources: Vec<PlaneSource>,
}

/// 构造一次全量管线（内部 `expect`：基准护栏，失败即环境/数据非法）。
fn build_pipeline(
    snapshot: Arc<ModelVersion>,
    region: RegionKey,
    source_id: u64,
) -> FullBuildPipeline {
    let token = BuildToken {
        source_id,
        target_revision: snapshot.version(),
        dependency_revision: 0,
        build_epoch: 0,
    };
    let tasks = full_stripe_tasks(Arc::clone(&snapshot), token);
    let mut cache = CpuStripeCache::new();
    cache
        .rebuild_dirty_lines(tasks.clone())
        .expect("全量条带缓存重建失败");
    let surfaces = cache.plane_surfaces(region);
    let revision = cache.baked_revision();
    let mut arena: StripeSourceArena<RecordWords> = StripeSourceArena::new();
    let sources: Vec<PlaneSource> = surfaces
        .iter()
        .map(|surface| arena.insert_plane_surface(surface, region, revision))
        .collect();
    FullBuildPipeline {
        cache,
        arena,
        region,
        tasks,
        surfaces,
        sources,
    }
}

/// 负载 A / C 共用的全量构建链路分段计时：
/// ①`build_stripes`（逐任务）②`rebuild_dirty_lines` ③`plane_surfaces`
/// ④`pack_plane_segment` ⑤`expand_plane` ⑥`merge_plane`（两模式各一）。
///
/// 各 `bench_function` 闭包只读 `pipeline`（`rebuild_dirty_lines` 用独立空
/// 缓存，同任务重复重建幂等；`expand_plane`/`merge_plane` 只读 arena）。
fn bench_pipeline_stages(group: &mut BenchmarkGroup<'_, WallTime>, pipeline: &FullBuildPipeline) {
    // ① 条带构建（逐任务，full_stripe_tasks 已生成；纯函数，可重复）。
    group.bench_function("build_stripes", |b| {
        b.iter(|| {
            for task in &pipeline.tasks {
                std::hint::black_box(build_stripes(task.clone()).expect("条带构建失败"));
            }
        });
    });

    // ② 缓存行重建（独立空缓存，每轮幂等重建同一批任务）。
    group.bench_function("rebuild_dirty_lines", |b| {
        let mut cache = CpuStripeCache::new();
        b.iter(|| {
            cache
                .rebuild_dirty_lines(pipeline.tasks.clone())
                .expect("缓存行重建失败");
        });
    });

    // ③ 平面表面收集（只读缓存）。
    group.bench_function("plane_surfaces", |b| {
        b.iter(|| {
            let surfaces = pipeline.cache.plane_surfaces(pipeline.region);
            std::hint::black_box(surfaces.len());
        });
    });

    // ④ 平面段打包（遍历 plane_surfaces 输出；只读）。
    group.bench_function("pack_plane_segment", |b| {
        b.iter(|| {
            for surface in &pipeline.surfaces {
                std::hint::black_box(pack_plane_segment(surface));
            }
        });
    });

    // ⑤ 平面展开（逐 PlaneSource；只读竞技场，无副作用）。
    group.bench_function("expand_plane", |b| {
        b.iter(|| {
            for source in &pipeline.sources {
                let expanded = expand_plane(&pipeline.arena, source).expect("平面展开失败");
                std::hint::black_box(expanded.grid.keys.len());
            }
        });
    });

    // ⑥ 平面合并，两模式各一（每次合并前先展开；展开无副作用只读，
    // 该段包含一次展开 + 一次合并，两模式相对差异可比）。
    group.bench_function("merge_plane_run_merge", |b| {
        b.iter(|| {
            for source in &pipeline.sources {
                let expanded = expand_plane(&pipeline.arena, source).expect("平面展开失败");
                std::hint::black_box(merge_plane(&expanded.grid, MergeMode::RunMerge));
            }
        });
    });

    group.bench_function("merge_plane_canonical_greedy", |b| {
        b.iter(|| {
            for source in &pipeline.sources {
                let expanded = expand_plane(&pipeline.arena, source).expect("平面展开失败");
                std::hint::black_box(merge_plane(&expanded.grid, MergeMode::CanonicalGreedy));
            }
        });
    });
}

/// 负载 A：8×8 区块区域（256³）全量构建：多材质墙 + 斜坡模板。
fn full_generation(c: &mut Criterion) {
    let mut model = VoxelModel::with_history_capacity(64);
    {
        let mut e = model.begin_edit();
        // 4 层高墙，z 方向每 32 体素一个材质带（x 全宽），覆盖全部 64 区块。
        for layer in 0..4 {
            for band in 0..8 {
                let material = ((layer * 3 + band) % 8) as u8 + 1;
                let z0 = band * 32;
                e.fill(
                    I3::new(0, layer, z0),
                    I3::new(255, layer, z0 + 31),
                    Symbol::new(1, material),
                )
                .expect("fill 墙失败");
            }
        }
        // 散布斜坡（shape 2）与支撑完整格，触发模板池路径。
        for (x, z) in [(64, 64), (128, 128), (192, 192), (40, 224), (224, 40)] {
            e.set(I3::new(x, 4, z), Symbol::new(2, 12)).expect("set 斜坡失败");
            e.set(I3::new(x + 1, 4, z), Symbol::new(1, 12))
                .expect("set 支撑方块失败");
        }
        e.publish();
    }
    let region = RegionKey::encode(I3::new(0, 0, 0));
    let snapshot = model.snapshot();
    let pipeline = build_pipeline(Arc::clone(&snapshot), region, 1);
    println!(
        "full_generation: 版本 {} | 非空区块 {} | 非空体素 {} | plane_surfaces {} | 模板 {}",
        snapshot.version(),
        snapshot.occupied_blocks(),
        snapshot.occupied_voxels(),
        pipeline.surfaces.len(),
        pipeline.cache.templates_for_region(region).len(),
    );

    let mut group = c.benchmark_group("full_generation");
    group.sample_size(SAMPLE_SIZE);
    group.warm_up_time(WARM_UP);
    group.measurement_time(MEASUREMENT);
    bench_pipeline_stages(&mut group, &pipeline);
    group.finish();
}

/// 负载 B：已构建区域上连续单点随机编辑 + 增量重建。
///
/// 固定种子 LCG（oracle.rs 测试同款 xorshift 变体），每轮 100 次
/// `set`+发布+`build_render_dirty_journal`+`cache.rebuild_journal` 增量重建。
/// 状态（model/cache/prev/rng）在 `b.iter` 循环内持续演化，测量稳态增量成本。
fn local_edits(c: &mut Criterion) {
    let mut model = VoxelModel::with_history_capacity(64);
    {
        let mut e = model.begin_edit();
        // 8 层多材质墙（z 分带），保证 64 区块全非空。
        for layer in 0..8 {
            for band in 0..8 {
                let material = ((layer + band) % 8) as u8 + 1;
                let z0 = band * 32;
                e.fill(
                    I3::new(0, layer, z0),
                    I3::new(255, layer, z0 + 31),
                    Symbol::new(1, material),
                )
                .expect("fill 墙失败");
            }
        }
        e.publish();
    }

    // 初始全量缓存（结算到初始版本）。
    let mut prev = model.snapshot();
    let mut cache = CpuStripeCache::new();
    {
        let token = BuildToken {
            source_id: 2,
            target_revision: prev.version(),
            dependency_revision: 0,
            build_epoch: 0,
        };
        cache
            .rebuild_dirty_lines(full_stripe_tasks(Arc::clone(&prev), token))
            .expect("初始全量缓存失败");
    }

    // 稳定 LCG（oracle.rs 测试同款）：u64 异或移位。
    let mut rng: u64 = 12345;

    let mut group = c.benchmark_group("local_edits");
    group.sample_size(SAMPLE_SIZE);
    group.warm_up_time(WARM_UP);
    group.measurement_time(MEASUREMENT);

    group.bench_function("local_edits_x100", |b| {
        b.iter(|| {
            for _ in 0..EDITS_PER_ROUND {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let x = (rng % 256) as i32;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let y = (rng % 16) as i32;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let z = (rng % 256) as i32;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // 材质限定 1..=8（与初始墙一致）：SymbolTable ≤32 槽，criterion
                // 长时运行下全 256 材质会随机装满单区块槽位触发 TableFull。
                let material = (rng & 0x7) as u8 + 1;
                let mut e = model.begin_edit();
                e.set(I3::new(x, y, z), Symbol::new(1, material))
                    .expect("set 失败");
                e.publish();
                let snap = model.snapshot();
                let journal =
                    build_render_dirty_journal(&model, Some(prev.as_ref()), Arc::clone(&snap), 2);
                cache
                    .rebuild_journal(&journal, Arc::clone(&snap))
                    .expect("增量重建失败");
                prev = snap;
            }
        });
    });

    group.finish();
    println!(
        "local_edits: 结束版本 {}，缓存结算版本 {}",
        model.version(),
        cache.baked_revision()
    );
}

/// 负载 C：90% 空块区域（中心 32³ 体素 + 斜坡）全量构建，观察空平面跳过。
fn sparse(c: &mut Criterion) {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        // 中心实心块（32³，恰一个区块）＋ 三个斜坡/支撑：其余 63 区块全空。
        e.fill(I3::new(112, 112, 112), I3::new(143, 143, 143), Symbol::new(1, 3))
            .expect("fill 中心块失败");
        e.set(I3::new(144, 112, 112), Symbol::new(2, 5)).expect("set 斜坡失败");
        e.set(I3::new(112, 144, 112), Symbol::new(2, 6)).expect("set 斜坡失败");
        e.set(I3::new(112, 112, 144), Symbol::new(1, 7)).expect("set 支撑方块失败");
        e.publish();
    }
    let region = RegionKey::encode(I3::new(0, 0, 0));
    let snapshot = model.snapshot();
    let pipeline = build_pipeline(Arc::clone(&snapshot), region, 3);
    println!(
        "sparse: 版本 {} | 非空区块 {} | 非空体素 {} | plane_surfaces {}（空平面被跳过）",
        snapshot.version(),
        snapshot.occupied_blocks(),
        snapshot.occupied_voxels(),
        pipeline.surfaces.len(),
    );

    let mut group = c.benchmark_group("sparse");
    group.sample_size(SAMPLE_SIZE);
    group.warm_up_time(WARM_UP);
    group.measurement_time(MEASUREMENT);
    bench_pipeline_stages(&mut group, &pipeline);
    group.finish();
}

criterion_group!(
    benches,
    full_generation,
    local_edits,
    sparse,
);
criterion_main!(benches);

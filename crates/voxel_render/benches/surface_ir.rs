//! Phase A 基准护栏（Criterion）：体素 → 脏日志 → 直接矩形 → 区域面片 全链路耗时基线。
//!
//! 量化「体素 → `RenderDirtyJournal` → 直接矩形（`CpuRectCache`）→ 区域面片
//! （`region_surface`）→ oracle 全量对照」全链路各阶段耗时，作为后续优化的
//! 回归对照基线。三类负载 + profile 参数化（criterion group 名含 profile）+ 分段计时：
//!
//! - `full_generation`：8×8 区块区域（256³）全量构建（多材质墙 + 斜坡模板），
//!   逐阶段计时：journal / rebuild_full / region_surface / oracle；
//! - `local_edits`：已构建区域上连续单点随机编辑 + 增量重建（每 100 次一轮）；
//! - `sparse`：90% 空块区域（中心少量体素）全量构建，观察空平面跳过。
//!
//! 每个场景按 `MergeProfile`（Profile256 + Profile32）参数化，group 名格式
//! `场景/profile256`、`场景/profile32`。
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
//! （`CpuRectCache` / `build_render_dirty_journal` / `build_region_surface`
//! 经 `voxel_render::cpu` 完整路径）。

use std::sync::Arc;
use std::time::Duration;

use criterion::{
    BenchmarkGroup, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use voxel::surface_ir::MergeMode;
use voxel::{I3, MergeProfile, ModelVersion, Symbol, VoxelModel};
use voxel_render::cpu::{CpuRectCache, build_region_surface, build_render_dirty_journal};

/// 采样数（命令行可覆盖）。
const SAMPLE_SIZE: usize = 10;
/// 预热时间。
const WARM_UP: Duration = Duration::from_millis(500);
/// 测量时间。
const MEASUREMENT: Duration = Duration::from_secs(2);
/// 局部编辑负载：每轮 = 100 次编辑 + 增量重建。
const EDITS_PER_ROUND: usize = 100;
/// 局部编辑负载：setup 先跑 8 轮增量，让缓存积累增量历史到稳态版本。
const STEADY_STATE_ROUNDS: usize = 8;
/// profile 参数化档位（至少 Profile256 + Profile32）。
const PROFILES: [MergeProfile; 2] = [MergeProfile::Profile256, MergeProfile::Profile32];

/// profile → group 名段。
fn profile_name(profile: MergeProfile) -> &'static str {
    match profile {
        MergeProfile::Profile256 => "profile256",
        MergeProfile::Profile32 => "profile32",
        MergeProfile::Profile64 => "profile64",
        MergeProfile::Profile128 => "profile128",
    }
}

/// 一次全量管线的分段计时：①`build_render_dirty_journal` ②`rebuild_journal`
/// （全量重建；独立空缓存，每轮幂等重建同一 journal）③`region_surface` 结算
/// （canonicalize；只读预建缓存）④oracle `build_region_surface` 全量对照构建。
///
/// `region` 为 merge 区域（区块坐标按 `profile.region_shift()` 右移）。
fn bench_full_pipeline_stages(
    group: &mut BenchmarkGroup<'_, WallTime>,
    model: &VoxelModel,
    profile: MergeProfile,
    region: I3,
    source_id: u64,
) {
    let snapshot = model.snapshot();
    let journal = build_render_dirty_journal(model, None, Arc::clone(&snapshot), source_id);

    // ① 脏日志构建（previous=None → 全量任务枚举；纯函数，可重复）。
    group.bench_function("journal", |b| {
        b.iter(|| {
            let j = build_render_dirty_journal(model, None, Arc::clone(&snapshot), source_id);
            std::hint::black_box(j.changes.len());
        });
    });

    // ② 全量重建（独立空缓存，每轮清空后按 journal 全量重建）。
    group.bench_function("rebuild_full", |b| {
        b.iter(|| {
            let mut cache = CpuRectCache::new(profile);
            cache
                .rebuild_journal(&journal, &snapshot)
                .expect("全量重建失败");
        });
    });

    // ③ 区域面片结算（canonicalize；只读预建缓存）。
    let mut cache = CpuRectCache::new(profile);
    cache
        .rebuild_journal(&journal, &snapshot)
        .expect("区域面片缓存构建失败");
    group.bench_function("region_surface", |b| {
        b.iter(|| {
            let surface = cache.region_surface(region);
            std::hint::black_box(surface.faces.len() + surface.templates.len());
        });
    });

    // ④ oracle 全量对照构建（每次独立全量，与 ② 同构但输出规范面片）。
    group.bench_function("oracle", |b| {
        b.iter(|| {
            let surface =
                build_region_surface(&snapshot, profile, region, MergeMode::CanonicalGreedy)
                    .expect("oracle 全量构建失败");
            std::hint::black_box(surface.faces.len() + surface.templates.len());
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
            e.set(I3::new(x, 4, z), Symbol::new(2, 12))
                .expect("set 斜坡失败");
            e.set(I3::new(x + 1, 4, z), Symbol::new(1, 12))
                .expect("set 支撑方块失败");
        }
        e.publish();
    }
    let snapshot = model.snapshot();
    println!(
        "full_generation: 版本 {} | 非空区块 {} | 非空体素 {}",
        snapshot.version(),
        snapshot.occupied_blocks(),
        snapshot.occupied_voxels(),
    );

    // 墙自原点铺满：merge 区域 (0,0,0)（两档 profile 下都覆盖墙体）。
    let region = I3::new(0, 0, 0);
    for profile in PROFILES {
        let mut group = c.benchmark_group(format!("full_generation/{}", profile_name(profile)));
        group.sample_size(SAMPLE_SIZE);
        group.warm_up_time(WARM_UP);
        group.measurement_time(MEASUREMENT);
        bench_full_pipeline_stages(&mut group, &model, profile, region, 1);
        group.finish();
    }
}

/// 一轮局部编辑：`EDITS_PER_ROUND` 次单点随机编辑 → 发布 → journal →
/// 增量重建。状态（model/prev/cache/rng）持续演化，测量稳态增量成本。
fn edit_round(
    model: &mut VoxelModel,
    prev: &mut Arc<ModelVersion>,
    cache: &mut CpuRectCache,
    rng: &mut u64,
) {
    let mut r = *rng;
    for _ in 0..EDITS_PER_ROUND {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        let x = (r % 256) as i32;
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        let y = (r % 16) as i32;
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        let z = (r % 256) as i32;
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        // 材质限定 1..=8（与初始墙一致）：SymbolTable ≤32 槽，criterion
        // 长时运行下全 256 材质会随机装满单区块槽位触发 TableFull。
        let material = (r & 0x7) as u8 + 1;
        let mut e = model.begin_edit();
        e.set(I3::new(x, y, z), Symbol::new(1, material))
            .expect("set 失败");
        e.publish();
        let snap = model.snapshot();
        let journal = build_render_dirty_journal(model, Some(prev.as_ref()), Arc::clone(&snap), 2);
        cache
            .rebuild_journal(&journal, &snap)
            .expect("增量重建失败");
        *prev = snap;
    }
    *rng = r;
}

/// 负载 B：已构建区域上连续单点随机编辑 + 增量重建。
///
/// 固定种子 LCG（oracle.rs 测试同款 xorshift 变体），每轮 100 次
/// `set`+发布+`build_render_dirty_journal`+`cache.rebuild_journal` 增量重建。
/// 状态（model/cache/prev/rng）在 `b.iter` 循环内持续演化，测量稳态增量成本；
/// 结算段用 setup 推进到稳态版本的缓存克隆（只读测量，不参与演化）。
fn local_edits(c: &mut Criterion) {
    for profile in PROFILES {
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
        let mut cache = CpuRectCache::new(profile);
        {
            let journal = build_render_dirty_journal(&model, None, Arc::clone(&prev), 2);
            cache
                .rebuild_journal(&journal, &prev)
                .expect("初始全量缓存失败");
        }

        // 稳定 LCG（oracle.rs 测试同款）：u64 异或移位。
        let mut rng: u64 = 12345;
        // setup：先跑稳态轮数，让缓存积累增量历史（测量前的稳态成本）。
        for _ in 0..STEADY_STATE_ROUNDS {
            edit_round(&mut model, &mut prev, &mut cache, &mut rng);
        }
        // 结算段使用稳态缓存的克隆（region_surface 只读，不参与演化）。
        let settle_cache = cache.clone();
        let region = I3::new(0, 0, 0);

        let mut group = c.benchmark_group(format!("local_edits/{}", profile_name(profile)));
        group.sample_size(SAMPLE_SIZE);
        group.warm_up_time(WARM_UP);
        group.measurement_time(MEASUREMENT);

        // ①+② 增量路径：每轮 100 次编辑 → journal → 增量重建（状态持续演化）。
        group.bench_function("incremental_x100", |b| {
            b.iter(|| edit_round(&mut model, &mut prev, &mut cache, &mut rng));
        });

        // ③ 区域面片结算（canonicalize；只读稳态缓存）。
        group.bench_function("region_surface", |b| {
            b.iter(|| {
                let surface = settle_cache.region_surface(region);
                std::hint::black_box(surface.faces.len() + surface.templates.len());
            });
        });

        group.finish();
        println!(
            "local_edits/{}: 结束版本 {}，结算版本 {}",
            profile_name(profile),
            model.version(),
            settle_cache.target_revision,
        );
    }
}

/// 负载 C：90% 空块区域（中心 32³ 体素 + 斜坡）全量构建，观察空平面跳过。
fn sparse(c: &mut Criterion) {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        // 中心实心块（32³，恰一个区块）＋ 三个斜坡/支撑：其余 63 区块全空。
        e.fill(
            I3::new(112, 112, 112),
            I3::new(143, 143, 143),
            Symbol::new(1, 3),
        )
        .expect("fill 中心块失败");
        e.set(I3::new(144, 112, 112), Symbol::new(2, 5))
            .expect("set 斜坡失败");
        e.set(I3::new(112, 144, 112), Symbol::new(2, 6))
            .expect("set 斜坡失败");
        e.set(I3::new(112, 112, 144), Symbol::new(1, 7))
            .expect("set 支撑方块失败");
        e.publish();
    }
    let snapshot = model.snapshot();
    println!(
        "sparse: 版本 {} | 非空区块 {} | 非空体素 {}",
        snapshot.version(),
        snapshot.occupied_blocks(),
        snapshot.occupied_voxels(),
    );

    for profile in PROFILES {
        // 中心块所在区块 (3,3,3) 按 profile 求 merge 区域（Profile256 下落到
        // 原点区域；Profile32 下区域 = 区块自身）。
        let region = I3::new(3, 3, 3) >> I3::splat(profile.region_shift() as i32);
        let mut group = c.benchmark_group(format!("sparse/{}", profile_name(profile)));
        group.sample_size(SAMPLE_SIZE);
        group.warm_up_time(WARM_UP);
        group.measurement_time(MEASUREMENT);
        bench_full_pipeline_stages(&mut group, &model, profile, region, 3);
        group.finish();
    }
}

criterion_group!(benches, full_generation, local_edits, sparse,);
criterion_main!(benches);

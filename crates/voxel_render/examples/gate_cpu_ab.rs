//! 同一已发布闸架快照的单线程 CPU A/B，无 Device/Queue、线程池与文件 I/O。
//! `cargo build --release --locked --offline -p voxel_render --example gate_cpu_ab`
//! `target/release/examples/gate_cpu_ab mesh|tree WARMUP SAMPLES`
//!
//! closed_full/open_full 都从空几何缓存开始；edit_open 从本轮真实安装的闭闸产物开始。
//! run=warmup 与 run=sample 分开；首轮不是“冷 OS 缓存”，后续首建也不是缓存命中。
//! elapsed_ns：已发布 ModelVersion → 可消费的 CPU 产物；with_logic_ns 对编辑另含
//! begin_edit/fill/publish。两者均直接读单调时钟，不含下游 GPU 及计时外的产物校验。
//! release_ns 单列就绪后的局部输入/计划或旧树镜像回收；旧脏 MeshCell 由产品安装
//! 同步替换，其释放在 install_ns 中。夹具构造、空 Scene 注册和最终实例析构不计入。
use std::{fmt::Display, hint::black_box, sync::Arc, time::Instant};

use glam::IVec3;
use voxel::{ModelVersion, VoxelModel};

#[allow(dead_code)]
#[path = "tree64_preview/fixture.rs"]
mod fixture;
#[path = "gate_cpu_ab/mesh.rs"]
mod mesh;
#[path = "gate_cpu_ab/tree.rs"]
mod tree;

#[derive(Clone, Copy)]
struct Start {
    logic: Instant,
    published: Instant,
}

impl Start {
    fn full() -> Self {
        let now = Instant::now();
        Self {
            logic: now,
            published: now,
        }
    }
}

struct Clocks {
    start: Start,
    captured: Instant,
    localized: Instant,
    planned: Instant,
    built: Instant,
    ready: Instant,
    released: Instant,
}

impl Display for Clocks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ns = |end: Instant, start: Instant| end.duration_since(start).as_nanos();
        write!(
            f,
            "elapsed_ns={} with_logic_ns={} with_release_ns={} with_logic_release_ns={} \
            logic_ns={} capture_ns={} localize_ns={} plan_ns={} build_ns={} install_ns={} release_ns={}",
            ns(self.ready, self.start.published),
            ns(self.ready, self.start.logic),
            ns(self.released, self.start.published),
            ns(self.released, self.start.logic),
            ns(self.start.published, self.start.logic),
            ns(self.captured, self.start.published),
            ns(self.localized, self.captured),
            ns(self.planned, self.localized),
            ns(self.built, self.planned),
            ns(self.ready, self.built),
            ns(self.released, self.ready)
        )
    }
}

struct Measurement<D> {
    clocks: Clocks,
    detail: D,
}

trait Backend: Default {
    const NAME: &'static str;
    type Detail: Display;
    fn prepare(
        &mut self,
        model: &VoxelModel,
        from: Option<u64>,
        start: Start,
    ) -> Measurement<Self::Detail>;
    fn check_open_against(&self, full_open: &Self);
}

// 覆盖有符号 AABB 和其中 *每一格* 的 raw Symbol，供独立进程交叉核对输入。
// 不使用随机播种的 HashMap，且不纳入计时或编译前预扫描。
fn signature(snapshot: &ModelVersion) -> u64 {
    let aabb = snapshot.aabb().expect("闸架应非空");
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut byte = |b| h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    for n in aabb.min.to_array().into_iter().chain(aabb.max.to_array()) {
        n.to_le_bytes().into_iter().for_each(&mut byte);
    }
    for z in aabb.min.z..=aabb.max.z {
        for y in aabb.min.y..=aabb.max.y {
            for x in aabb.min.x..=aabb.max.x {
                snapshot
                    .symbol_at(IVec3::new(x, y, z))
                    .0
                    .to_le_bytes()
                    .into_iter()
                    .for_each(&mut byte);
            }
        }
    }
    h
}

fn run<B: Backend>(warmup: usize, samples: usize) {
    let base = fixture::gate();
    let closed = base.snapshot();
    assert_eq!((closed.version(), closed.occupied_voxels()), (1, 2871));
    assert_eq!(voxel_render::scene::CELL_EDGE, 32);
    let total = warmup.checked_add(samples).expect("样本数溢出");
    let mode = B::NAME;
    println!(
        "gate_cpu_meta mode={mode} warmup={warmup} samples={samples} lanes=1 gpu=0 \
        cell_edge=32 edit_voxels=120 timing=monotonic_wall_ns debug_assertions={}",
        cfg!(debug_assertions)
    );
    for iteration in 0..total {
        let mut model = base.clone(); // 复制写者/日志；current Arc 与已发布 v1 **同一对象**。
        assert!(Arc::ptr_eq(&closed, &model.snapshot()));
        let mut live = B::default();
        let initial = live.prepare(&model, None, Start::full());

        let logic = Instant::now();
        fixture::remove_panel(black_box(&mut model));
        let published = Instant::now();
        let edit = live.prepare(&model, Some(closed.version()), Start { logic, published });

        let open = model.snapshot();
        // 与热更新消费完全相同的 v2，但不给此分支任何旧几何或预生成结果。
        let mut fresh = B::default();
        let open_full = fresh.prepare(&model, None, Start::full());
        assert!(Arc::ptr_eq(&open, &model.snapshot()));
        live.check_open_against(&fresh);

        assert_eq!(open.version(), closed.version() + 1);
        assert_eq!(open.journal().source_revision, closed.version());
        assert_eq!(closed.occupied_voxels() - open.occupied_voxels(), 15 * 8);
        for x in -7..=7 {
            for z in 1..=8 {
                let p = IVec3::new(x, 1, z);
                assert!(!closed.symbol_at(p).is_air() && open.symbol_at(p).is_air());
            }
        }
        let closed_hash = signature(&closed);
        let open_hash = signature(&open);
        assert_ne!(closed_hash, open_hash);
        let (run, sample) = if iteration < warmup {
            ("warmup", iteration)
        } else {
            ("sample", iteration - warmup)
        };
        for (phase, src, hash, measurement) in [
            ("closed_full", &closed, closed_hash, initial),
            ("edit_open", &open, open_hash, edit),
            ("open_full", &open, open_hash, open_full),
        ] {
            println!(
                "gate_cpu_sample mode={mode} run={run} sample={sample} iteration={iteration} \
                phase={phase} rev={} occupied={} source_blocks={} journal_blocks={} source_fnv64={hash:016x} {} {}",
                src.version(),
                src.occupied_voxels(),
                src.occupied_blocks(),
                src.dirty_count(),
                measurement.clocks,
                measurement.detail
            );
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let bad = || -> ! {
        eprintln!("用法：gate_cpu_ab mesh|tree WARMUP SAMPLES（WARMUP ≥ 0，SAMPLES ≥ 1）");
        std::process::exit(2)
    };
    let [mode, warm, measured] = args.as_slice() else {
        bad()
    };
    let warmup = warm.parse().unwrap_or_else(|_| bad());
    let samples = measured
        .parse()
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or_else(|| bad());
    match mode.as_str() {
        "mesh" => run::<mesh::Mesh>(warmup, samples),
        "tree" => run::<tree::Tree>(warmup, samples),
        _ => bad(),
    }
}

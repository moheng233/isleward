//! 固定真实旧世界、逐进程 CPU 存储 A/B。协议、命令与计量限制见同名目录 README。
#[path = "storage16_ab/corpus.rs"]
mod corpus;
#[path = "storage16_ab/heap.rs"]
mod heap;

use corpus::{
    BASIS, Commands, Corpus, ENTITIES, NAMES, Request, SCANS, SEED, probe_source, run_scan, word,
    xyz,
};
use glam::DVec3;
use std::collections::VecDeque;
use std::hint::black_box;
use std::io::{self, BufWriter, Write};
use std::sync::Arc;
use std::time::Instant;
use voxel::storage16::{Diff16, EditMetrics16, Entity16, LeafLayout, Snapshot16};
use voxel::{I3, ModelVersion, Symbol, VoxelModel};

struct Args {
    layout: String,
    retain: usize,
    rounds: usize,
    warmup: usize,
    scans: usize,
}
impl Args {
    fn parse() -> Result<Self, String> {
        let mut a = Self {
            layout: String::new(),
            retain: 3,
            rounds: 120,
            warmup: 2,
            scans: 5,
        };
        let mut it = std::env::args().skip(1);
        while let Some(key) = it.next() {
            if key == "--help" || key == "-h" {
                println!(
                    "storage16_ab --layout legacy|dense|sparse [--retain 1|3|6] [--rounds 120] [--warmup 2] [--scan-reps 5]\n固定种子 24301、真实岛及四架飞机；一进程一配置，stdout 为 JSONL。"
                );
                std::process::exit(0);
            }
            let v = it.next().ok_or_else(|| format!("{key} 缺少参数"))?;
            let n = || {
                v.parse::<usize>()
                    .map_err(|_| format!("{key} 需要非负整数"))
            };
            match key.as_str() {
                "--layout" => a.layout = v,
                "--retain" => a.retain = n()?,
                "--rounds" => a.rounds = n()?,
                "--warmup" => a.warmup = n()?,
                "--scan-reps" => a.scans = n()?,
                _ => return Err(format!("未知参数 {key}")),
            }
        }
        if !matches!(a.layout.as_str(), "legacy" | "dense" | "sparse")
            || ![1, 3, 6].contains(&a.retain)
            || !(1..=4096).contains(&a.rounds)
            || a.warmup > 256
            || !(1..=1024).contains(&a.scans)
            || (a.rounds + a.warmup) * 4 < a.retain
        {
            return Err("无效配置：指定 --layout；retain=1/3/6；rounds=1..4096，warmup=0..256，scan-reps=1..1024，且需能填满保留队列".into());
        }
        Ok(a)
    }
}

fn entity(i: usize) -> Entity16 {
    Entity16 {
        id: i as u64 + 1,
        generation: 1,
    }
}

trait Read: Clone {
    fn read(&self, p: I3) -> Symbol;
    fn version(&self) -> u64;
}
impl Read for Arc<ModelVersion> {
    #[inline]
    fn read(&self, p: I3) -> Symbol {
        self.symbol_at(p)
    }
    fn version(&self) -> u64 {
        self.as_ref().version()
    }
}
impl Read for Snapshot16 {
    #[inline]
    fn read(&self, p: I3) -> Symbol {
        self.get(p)
    }
    fn version(&self) -> u64 {
        self.revision()
    }
}

struct Receipt {
    write_ns: u64,
    total_ns: u64,
    diff: Option<Diff16>,
    metrics: Option<EditMetrics16>,
}

trait Backend {
    type S: Read;
    fn roots(&self) -> [Self::S; ENTITIES];
    // t0 在仪器外部记录；t1 是新根已经替换、可供下一个读者获取的时刻。
    fn apply(&mut self, r: &Request, t0: Instant) -> Receipt;
    fn check(r: &Request, snap: &Self::S, diff: Option<Diff16>);
    fn retained(w: &mut impl Write, phase: &str, roots: &[Self::S]) -> io::Result<()>;
}

struct Legacy([VoxelModel; ENTITIES]);
impl Backend for Legacy {
    type S = Arc<ModelVersion>;
    fn roots(&self) -> [Self::S; ENTITIES] {
        self.0.each_ref().map(VoxelModel::snapshot)
    }
    fn apply(&mut self, r: &Request, t0: Instant) -> Receipt {
        let mut e = self.0[r.entity].begin_edit();
        r.cmds.apply32(&mut e);
        let wrote = Instant::now();
        e.publish();
        let published = Instant::now();
        Receipt {
            write_ns: wrote.duration_since(t0).as_nanos() as u64,
            total_ns: published.duration_since(t0).as_nanos() as u64,
            diff: None,
            metrics: None,
        }
    }
    fn check(r: &Request, s: &Self::S, _: Option<Diff16>) {
        assert_eq!(s.journal().source_revision, r.base);
        let mut dirty = s.dirty_blocks().map(|p| p.to_array()).collect::<Vec<_>>();
        dirty.sort_unstable();
        assert_eq!(dirty, r.dirty32, "旧模型脏块 tx={}", r.tx);
    }
    fn retained(w: &mut impl Write, phase: &str, roots: &[Self::S]) -> io::Result<()> {
        let (n, bytes) = corpus::legacy_leases(roots);
        writeln!(
            w,
            "{{\"type\":\"cold_retained\",\"phase\":\"{phase}\",\"world_roots\":{},\"legacy_unique_chunk_leases\":{n},\"legacy_chunk_lease_requested_bytes\":{bytes}}}",
            roots.len() / ENTITIES
        )
    }
}

struct Modern([Snapshot16; ENTITIES]);
impl Backend for Modern {
    type S = Snapshot16;
    fn roots(&self) -> [Self::S; ENTITIES] {
        self.0.clone()
    }
    fn apply(&mut self, r: &Request, t0: Instant) -> Receipt {
        let mut e = self.0[r.entity].begin_edit(r.tx);
        match &r.cmds {
            Commands::Set(writes) => {
                for &(p, s) in writes {
                    e.set(p, s);
                }
            }
            Commands::Fill(b, s) => e.fill(*b, *s),
        }
        let wrote = Instant::now();
        let p = e.publish();
        self.0[r.entity] = p.snapshot;
        let published = Instant::now();
        Receipt {
            write_ns: wrote.duration_since(t0).as_nanos() as u64,
            total_ns: published.duration_since(t0).as_nanos() as u64,
            diff: Some(p.diff),
            metrics: Some(p.metrics),
        }
    }
    fn check(r: &Request, _: &Self::S, diff: Option<Diff16>) {
        let d = diff.unwrap();
        let id = entity(r.entity);
        assert_eq!(
            (
                d.transaction_id,
                d.entity.id,
                d.entity.generation,
                d.base_revision,
                d.target_revision
            ),
            (r.tx, id.id, id.generation, r.base, r.target)
        );
        assert!(
            d.chunks
                .iter()
                .map(|e| (e.chunk.to_array(), e.dirty_brick_mask))
                .eq(r.dirty.iter().copied()),
            "净脏砖错位或未按 (x,y,z) 排序 tx={}",
            r.tx
        );
    }
    fn retained(w: &mut impl Write, phase: &str, roots: &[Self::S]) -> io::Result<()> {
        let a = Snapshot16::retained(roots);
        writeln!(
            w,
            "{{\"type\":\"cold_retained\",\"phase\":\"{phase}\",\"world_roots\":{},\"tree_allocations\":{},\"tree_requested_bytes\":{},\"tree_directory_allocations\":{},\"tree_directory_bytes\":{},\"tree_leaf_allocations\":{},\"tree_leaf_bytes\":{},\"mixed_payload_bytes\":{},\"uniform_symbol_bytes\":{}}}",
            roots.len() / ENTITIES,
            a.allocations,
            a.requested_bytes,
            a.directory_allocations,
            a.directory_bytes,
            a.leaf_allocations,
            a.leaf_bytes,
            a.mixed_payload_bytes,
            a.uniform_symbol_bytes
        )
    }
}

// 每个旧版是五个实体的一组不可变根。取被覆盖事务的整个坐标序列作见证；
// 在退休前验证其仍是请求 *前* 的内容，之后只对实际根 drop 计时。
type Held<S> = (usize, [S; ENTITIES]);
fn retire<S: Read>(held: Held<S>, c: &Corpus) -> (u64, u64, usize) {
    let (index, roots) = held;
    let r = &c.requests[index];
    assert_eq!(roots[r.entity].version(), r.base);
    assert_eq!(
        r.cmds.digest(|p| roots[r.entity].read(p)),
        r.old_hash,
        "被持有的旧快照受污染 tx={}",
        r.tx
    );
    let before = heap::live();
    let t = Instant::now();
    drop(roots);
    let ns = t.elapsed().as_nanos() as u64;
    (r.tx, ns, before - heap::live())
}

fn write_metrics(w: &mut impl Write, m: Option<&EditMetrics16>) -> io::Result<()> {
    match m {
        Some(m) => write!(
            w,
            "{{\"expand_ns\":{},\"seal_ns\":{},\"directory_ns\":{},\"expanded_chunks\":{},\"copied_payload_bytes\":{},\"workspace_bytes\":{},\"compared_bricks\":{},\"sealed_chunks\":{},\"sealed_payload_bytes\":{},\"packed_bytes\":{},\"root_copies\":{},\"sector_copies\":{},\"region_copies\":{}}}",
            m.expand_time.as_nanos(),
            m.seal_time.as_nanos(),
            m.directory_time.as_nanos(),
            m.expanded_chunks,
            m.copied_payload_bytes,
            m.workspace_bytes,
            m.compared_bricks,
            m.sealed_chunks,
            m.sealed_payload_bytes,
            m.packed_bytes,
            m.root_copies,
            m.sector_copies,
            m.region_copies
        ),
        None => write!(w, "null"),
    }
}

fn execute<B: Backend>(
    w: &mut impl Write,
    a: &Args,
    c: &Corpus,
    mut b: B,
    initial_owned: usize,
) -> io::Result<()> {
    // 所有长期存在的非存储输入/输出缓冲已分配。在 steady 点 diff 与临时校验对象已 drop。
    B::retained(w, "initial", &b.roots())?;
    let mut history: VecDeque<Held<B::S>> = VecDeque::with_capacity(a.retain);
    let mut times: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::with_capacity(a.rounds));
    let overhead = heap::live()
        .checked_sub(initial_owned)
        .expect("初始 store 所有权计量越界");
    writeln!(
        w,
        "{{\"type\":\"heap_baseline\",\"initial_store_requested_bytes\":{initial_owned},\"excluded_live_requested_bytes\":{overhead},\"process_live_requested_bytes\":{}}}",
        heap::live()
    )?;
    let mut steady_peak = 0;
    let mut request_peak = 0;
    let mut checked_old = 0;
    for (index, r) in c.requests.iter().enumerate() {
        let released = if history.len() == a.retain {
            checked_old += 1;
            Some(retire(history.pop_front().unwrap(), c))
        } else {
            None
        };
        let old = b.roots();
        assert_eq!(old[r.entity].version(), r.base);
        history.push_back((index, old));

        heap::reset_peak();
        let (a0, b0) = heap::totals();
        let t0 = Instant::now();
        let Receipt {
            write_ns,
            total_ns,
            diff,
            metrics,
        } = b.apply(r, t0);
        let (a1, b1) = heap::totals();
        let high = heap::peak() - overhead;

        let roots = b.roots();
        assert_eq!(roots[r.entity].version(), r.target);
        let got = r.cmds.digest(|p| roots[r.entity].read(p));
        assert_eq!(got, r.new_hash, "目标内容校验失败 tx={}", r.tx);
        B::check(r, &roots[r.entity], diff);
        drop(roots);
        let steady = heap::live() - overhead;
        let warmup = r.round < a.warmup;
        if !warmup {
            times[r.kind].push(total_ns);
            request_peak = request_peak.max(high);
            steady_peak = steady_peak.max(steady);
        }
        let phase = if warmup { "warmup" } else { "sample" };
        let dm = r
            .dirty
            .iter()
            .fold(BASIS, |h, (k, m)| word(xyz(h, I3::from_array(*k)), *m));
        let nbits: u32 = r.dirty.iter().map(|(_, m)| m.count_ones()).sum();
        write!(
            w,
            "{{\"type\":\"edit\",\"phase\":\"{phase}\",\"workload\":\"{}\",\"round\":{},\"tx\":{},\"entity_id\":{},\"base\":{},\"target\":{},\"input_hash\":\"{:016x}\",\"writes\":{},\"before_hash\":\"{:016x}\",\"content_hash\":\"{got:016x}\",\"oracle_dirty_hash\":\"{dm:016x}\",\"dirty_chunks16\":{},\"dirty_bricks\":{nbits},\"dirty_blocks32\":{},\"request_to_publish_ns\":{total_ns},\"begin_write_ns\":{write_ns},\"publish_ns\":{},\"alloc_calls\":{},\"alloc_requested_bytes\":{},\"retained_old\":{},\"steady_store_requested_bytes\":{steady},\"request_peak_store_requested_bytes\":{high},\"metrics16\":",
            NAMES[r.kind],
            r.round,
            r.tx,
            r.entity + 1,
            r.base,
            r.target,
            r.input_hash,
            r.writes,
            r.old_hash,
            r.dirty.len(),
            r.dirty32.len(),
            total_ns - write_ns,
            a1 - a0,
            b1 - b0,
            history.len()
        )?;
        write_metrics(w, metrics.as_ref())?;
        if let Some((tx, ns, bytes)) = released {
            writeln!(
                w,
                ",\"retired_before_request\":{{\"tx_being_preserved\":{tx},\"drop_ns\":{ns},\"released_bytes\":{bytes}}}}}"
            )?;
        } else {
            writeln!(w, ",\"retired_before_request\":null}}")?;
        }
    }
    assert_eq!(history.len(), a.retain);
    for (kind, ns) in times.iter_mut().enumerate() {
        ns.sort_unstable();
        let q = |pct: usize| ns[(ns.len() * pct).div_ceil(100) - 1];
        writeln!(
            w,
            "{{\"type\":\"latency\",\"workload\":\"{}\",\"samples\":{},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{}}}",
            NAMES[kind],
            ns.len(),
            q(50),
            q(95),
            q(99)
        )?;
    }
    let roots = b.roots();
    for rep in 0..a.scans {
        for (kind, &name) in SCANS.iter().enumerate() {
            let t = Instant::now();
            let (count, digest) = run_scan(kind, &c.neighbors, |i, p| roots[i].read(p));
            let digest = black_box(digest);
            let ns = t.elapsed().as_nanos();
            assert_eq!(
                (count, digest),
                c.scan_answers[kind],
                "扫描 {name} 与旧模型不同"
            );
            writeln!(
                w,
                "{{\"type\":\"scan\",\"workload\":\"{name}\",\"rep\":{rep},\"reads\":{count},\"ns\":{ns},\"content_hash\":\"{digest:016x}\"}}"
            )?;
        }
    }
    // 去重遍历只在冷路径，且校验/报告用的临时根不延迟任何退休样本。
    let mut all = Vec::with_capacity((history.len() + 1) * ENTITIES);
    all.extend(roots);
    for (_, old) in &history {
        all.extend(old.iter().cloned());
    }
    B::retained(w, "final_with_history", &all)?;
    drop(all);
    while let Some(old) = history.pop_front() {
        let (tx, ns, bytes) = retire(old, c);
        checked_old += 1;
        writeln!(
            w,
            "{{\"type\":\"drain\",\"tx_being_preserved\":{tx},\"drop_ns\":{ns},\"released_bytes\":{bytes}}}"
        )?;
    }
    assert_eq!(checked_old, c.requests.len());
    writeln!(
        w,
        "{{\"type\":\"complete\",\"verified_edits\":{},\"verified_retirements\":{checked_old},\"verified_scans\":{},\"initial_store_requested_bytes\":{initial_owned},\"steady_multiversion_peak_requested_bytes\":{steady_peak},\"request_transient_peak_requested_bytes\":{request_peak},\"corpus_input_hash\":\"{:016x}\"}}",
        c.requests.len(),
        a.scans * 2,
        c.input_hash
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Args::parse()?;
    let mut w = BufWriter::with_capacity(128 * 1024, io::stdout().lock());
    writeln!(
        w,
        "{{\"type\":\"config\",\"schema\":1,\"pid\":{},\"layout\":\"{}\",\"retain\":{},\"rounds\":{},\"warmup\":{},\"scan_reps\":{},\"seed\":{SEED},\"metered_system_allocator\":true,\"debug_assertions\":{}}}",
        std::process::id(),
        a.layout,
        a.retain,
        a.rounds,
        a.warmup,
        a.scans,
        cfg!(debug_assertions)
    )?;
    w.flush()?;
    let heap_before = heap::live();
    let start = Instant::now();
    let world = isleward::demo::island::world(SEED, DVec3::ZERO);
    assert_eq!(world.entities.len(), ENTITIES);
    let mut it = world.entities.into_iter().enumerate().map(|(i, e)| {
        assert_eq!(e.identity.0, i as u64 + 1);
        e.model
    });
    let source: [VoxelModel; ENTITIES] = std::array::from_fn(|_| it.next().unwrap());
    drop(it);
    let generation_ns = start.elapsed().as_nanos();
    let legacy_owned = heap::live() - heap_before;
    let blocks = source.each_ref().map(|m| m.occupied_blocks());
    let voxels = source.each_ref().map(|m| m.occupied_voxels());
    assert_eq!(blocks, [20742, 24, 24, 24, 24]);
    assert_eq!(voxels[0], 355311360);
    let hashes = source.each_ref().map(|m| {
        let s = m.snapshot();
        probe_source(&s, |p| s.symbol_at(p))
    });
    let t = Instant::now();
    let pre_corpus = heap::live();
    let corpus = Corpus::build(&source, a.warmup + a.rounds);
    let corpus_owned = heap::live() - pre_corpus;
    let oracle_ns = t.elapsed().as_nanos();
    writeln!(
        w,
        "{{\"type\":\"fixture\",\"old_blocks\":{blocks:?},\"occupied_voxels\":{voxels:?},\"generation_ns\":{generation_ns},\"oracle_ns\":{oracle_ns},\"legacy_source_requested_bytes\":{legacy_owned},\"corpus_requested_bytes\":{corpus_owned},\"probe_hashes_u64\":{hashes:?},\"corpus_input_hash\":\"{:016x}\"}}",
        corpus.input_hash
    )?;
    if a.layout == "legacy" {
        execute(&mut w, &a, &corpus, Legacy(source), legacy_owned)?;
    } else {
        let layout = if a.layout == "dense" {
            LeafLayout::DenseBrickMajor
        } else {
            LeafLayout::SparseBricks
        };
        let before = heap::live();
        let t = Instant::now();
        let roots = std::array::from_fn(|i| {
            Snapshot16::from_model(entity(i), layout, &source[i].snapshot())
        });
        let import_ns = t.elapsed().as_nanos();
        let initial_owned = heap::live() - before;
        for i in 0..ENTITIES {
            let old = source[i].snapshot();
            assert_eq!(roots[i].revision(), old.version());
            assert_eq!(probe_source(&old, |p| roots[i].get(p)), hashes[i]);
            let s = roots[i].census();
            assert_eq!(s.occupied_voxels as u64, voxels[i]);
            if i == 0 {
                // 静态参照来自独立岛体 census，不适用于含飞机的世界合计。
                assert_eq!(
                    (
                        s.sectors,
                        s.occupied_chunks,
                        s.uniform_chunks,
                        s.mixed_chunks,
                        s.mixed_bricks
                    ),
                    (316, 115664, 43044, 72620, 1513968)
                );
                let actual =
                    Snapshot16::retained(std::slice::from_ref(&roots[i])).mixed_payload_bytes;
                let expected = if layout == LeafLayout::DenseBrickMajor {
                    72620 * 8192
                } else {
                    1513968 * 128
                };
                assert_eq!(actual, expected, "岛体混合纯载荷，不含均质符号/目录");
                writeln!(
                    w,
                    "{{\"type\":\"island_payload\",\"mixed_payload_bytes\":{actual}}}"
                )?;
            }
            writeln!(
                w,
                "{{\"type\":\"census16\",\"entity_id\":{},\"sectors\":{},\"regions\":{},\"occupied_chunks\":{},\"uniform_chunks\":{},\"mixed_chunks\":{},\"mixed_bricks\":{},\"uniform_bricks\":{},\"occupied_voxels\":{}}}",
                i + 1,
                s.sectors,
                s.regions,
                s.occupied_chunks,
                s.uniform_chunks,
                s.mixed_chunks,
                s.mixed_bricks,
                s.uniform_bricks,
                s.occupied_voxels
            )?;
        }
        drop(source);
        writeln!(
            w,
            "{{\"type\":\"import\",\"import_ns\":{import_ns},\"source_dropped_before_measure\":true}}"
        )?;
        execute(&mut w, &a, &corpus, Modern(roots), initial_owned)?;
    }
    w.flush()?;
    Ok(())
}

//! Phase 4 切片四：headless 端到端 GPU 集成测试（G0-G6 vs CPU oracle）。
//!
//! 真实 GPU 上运行 `Mesher::encode_g0_to_g6` 的完整 G0-G6 管线，把结果
//! 读回并与 CPU oracle（`voxel::surface_ir::merge::merge_plane` /
//! `PlaneGrid`）做覆盖等价与逐记录比对。设备用 headless 方式创建
//! （无窗口 display handle，`compatible_surface: None`）。
//!
//! 运行：
//!
//! ```text
//! cargo test -p voxel_render --test gpu_mesher -- --nocapture
//! ```
//!
//! ## 用例矩阵（STATUS.md 切片四）
//!
//! 1. `gpu_expand_matches_cpu_plane_grid`：G0 展开的 plane_keys /
//!    coverage_words 与 CPU `PlaneGrid` 逐 cell 一致；
//! 2. `gpu_run_merge_matches_cpu_coverage`：G4 RunMerge 输出与 CPU
//!    `merge_plane(RunMerge)` 覆盖集合等价、逐记录一致；
//! 3. `gpu_order_is_stable_across_repeated_runs`：同输入跑两次完整管线，
//!    两次读回完全相等（V9 确定性）；
//! 4. `gpu_overflow_rejects_generation`：矩形数超过 `build_rect_capacity`
//!    时置 `overflow`，不裁剪几何、G4-G6 拒绝写入（不写越界）；
//! 5. `gpu_conflict_sets_diagnostic`：同一 cell 被重复写入时累计
//!    `conflict_count` 且保留首写（不后写覆盖）。
//!
//! 无 GPU adapter 时各用例打印 skip 原因并返回（capability skip，不计入
//! 逻辑通过）。

use std::collections::BTreeSet;
use std::sync::Mutex;

use voxel::model::{I3, RegionKey};
use voxel::surface_ir::codec::MergeKeyId;
use voxel::surface_ir::{
    merge_plane, MergeMode, PlaneGrid, RecordWords, SurfaceFamily, SurfaceRecord,
};
use voxel_render::cpu::cache::{CpuStripeCache, PlaneLineSource, PlaneSource, PlaneSurface};
use voxel_render::cpu::journal::BuildToken;
use voxel_render::cpu::source_arena::StripeSourceArena;
use voxel_render::gpu::abi::{EMPTY_KEY, GpuSourceSegment, MAX_PLANE_TASKS};
use voxel_render::gpu::mesher::{GpuReadback, Mesher, MesherConfig};
use voxel_render::gpu::source_heap::{SourceHeap, SourceHeapConfig, SourceUpload};
use voxel_render::gpu::workspace::{Workspace, WorkspaceConfig};

/// GPU 测试串行化：5 个用例并发时各自创建 device + 每次读回 ~70 MiB
/// staging，串行执行避免瞬时显存/内存峰值与驱动竞争。
static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

/// 测试区域（原点；`compute_column_block_mask` 要求 owner block 在 family
/// u 轴上的本地下标 ∈ [0, REGION_BLOCKS_AXIS)）。
const REGION: RegionKey = RegionKey::encode(I3::new(0, 0, 0));

/// 段描述：(start, width, key_id)。
type Segment = (u16, u16, u16);
/// 平面输入：行 → 段列表。
type PlaneRows = Vec<(u16, Vec<Segment>)>;

// ---------------------------------------------------------------------------
// 设备创建
// ---------------------------------------------------------------------------

/// Headless 创建设备与队列；无可用 adapter 时打印原因并返回 `None`
/// （capability skip，各用例据此跳过）。
fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: None,
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(adapter) => adapter,
        Err(e) => {
            eprintln!("[gpu_mesher] SKIP 原因：request_adapter 失败（无可用 GPU adapter）：{e:?}");
            return None;
        }
    };
    let info = adapter.get_info();
    eprintln!(
        "[gpu_mesher] adapter: {} (backend={:?}, device_type={:?})",
        info.name, info.backend, info.device_type
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::default(),
        required_limits: wgpu::Limits::default(),
        label: Some("voxel_render.gpu_mesher.device"),
        memory_hints: wgpu::MemoryHints::default(),
        experimental_features: wgpu::ExperimentalFeatures::default(),
        trace: Default::default(),
    }))
    .expect("request_device 失败（适配器存在但设备创建失败）");
    Some((device, queue))
}

// ---------------------------------------------------------------------------
// CPU 侧输入构造
// ---------------------------------------------------------------------------

/// 一条合法条带记录（`height` 恒 1，与 G0 展开校验一致）。
fn make_record(
    family: SurfaceFamily,
    layer: i16,
    row: u16,
    start: u16,
    width: u16,
    key: u16,
) -> RecordWords {
    SurfaceRecord {
        family,
        layer,
        row,
        start,
        width,
        height: 1,
        key: MergeKeyId(key),
    }
    .encode()
    .expect("测试记录必须可编码")
}

/// 由行段描述构造完整平面表面（行表与来源侧车索引对齐）。
fn surface_from_rows(
    family: SurfaceFamily,
    layer: i16,
    rows: &PlaneRows,
    revision: u64,
) -> PlaneSurface {
    let mut record_rows = Vec::with_capacity(rows.len());
    let mut line_sources = Vec::with_capacity(rows.len());
    for &(row, ref segs) in rows {
        let records: Vec<RecordWords> = segs
            .iter()
            .map(|&(start, width, key)| make_record(family, layer, row, start, width, key))
            .collect();
        line_sources.push(PlaneLineSource {
            owner_block: I3::new(0, 0, 0),
            row,
            record_count: records.len() as u16,
        });
        record_rows.push((row, records));
    }
    PlaneSurface {
        family,
        layer,
        rows: record_rows,
        line_sources,
        target_revision: revision,
    }
}

/// 由同一行段描述构造 CPU oracle 网格（逐 cell 展开，等价 G0 展开）。
fn grid_from_rows(family: SurfaceFamily, layer: i16, rows: &PlaneRows) -> PlaneGrid {
    let mut grid = PlaneGrid::new(family, layer);
    for &(row, ref segs) in rows {
        for &(start, width, key) in segs {
            for col in start..start + width {
                grid.set_cell(row, col, MergeKeyId(key))
                    .expect("测试输入单元格不得重复占用");
            }
        }
    }
    grid
}

// ---------------------------------------------------------------------------
// CPU 期望输出（oracle）
// ---------------------------------------------------------------------------

/// 期望的 plane_keys（行主序；cell = row*256 + col）。
fn expected_keys(grid: &PlaneGrid) -> Vec<u32> {
    (0..PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN)
        .map(|cell| {
            let row = (cell / PlaneGrid::AXIS_LEN) as u16;
            let col = (cell % PlaneGrid::AXIS_LEN) as u16;
            if grid.is_occupied(row, col) {
                grid.cell(row, col).expect("占用格必有键").0 as u32
            } else {
                EMPTY_KEY
            }
        })
        .collect()
}

/// 期望的 coverage_words（LSB-first：字 cell>>5、位 cell&31）。
fn expected_coverage(grid: &PlaneGrid) -> Vec<u32> {
    let mut words = vec![0u32; PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN / 32];
    for row in 0..PlaneGrid::AXIS_LEN as u16 {
        for col in 0..PlaneGrid::AXIS_LEN as u16 {
            if grid.is_occupied(row, col) {
                let cell = row as usize * PlaneGrid::AXIS_LEN + col as usize;
                words[cell / 32] |= 1 << (cell % 32);
            }
        }
    }
    words
}

/// 把记录栅格化为覆盖 cell 集合（半开区间 `[row,row+height)×[start,start+width)`）。
fn rasterize_cells(records: &[SurfaceRecord]) -> BTreeSet<(u16, u16)> {
    let mut cells = BTreeSet::new();
    for r in records {
        for row in r.row..r.row + r.height {
            for col in r.start..r.start + r.width {
                cells.insert((row, col));
            }
        }
    }
    cells
}

/// 把 GPU build_rects 有效前缀解码为 SurfaceRecord。
fn decode_gpu_rects(rb: &GpuReadback) -> Vec<SurfaceRecord> {
    rb.build_rects[0..rb.build_status.rect_count as usize]
        .iter()
        .map(|&w| SurfaceRecord::decode(w).expect("GPU 矩形必须可解码"))
        .collect()
}

// ---------------------------------------------------------------------------
// GPU 管线封装
// ---------------------------------------------------------------------------

/// 一次区域构建的 GPU 侧资源（heap + workspace + mesher）。
struct GpuHarness {
    heap: SourceHeap,
    workspace: Workspace,
    mesher: Mesher,
}

impl GpuHarness {
    fn new(device: &wgpu::Device, config: MesherConfig) -> Self {
        Self::with_heap_config(device, config, &SourceHeapConfig::default())
    }

    /// 用自定义源堆配置构造（本文件仅 `gpu_expand_matches_cpu_plane_grid`
    /// 的诊断版开启 `debug_copy_src`，以便读回 source_segments 描述符）。
    fn with_heap_config(
        device: &wgpu::Device,
        config: MesherConfig,
        heap_config: &SourceHeapConfig,
    ) -> Self {
        let heap = SourceHeap::new(device, heap_config).expect("SourceHeap::new 失败");
        let workspace =
            Workspace::new(device, &WorkspaceConfig::default()).expect("Workspace::new 失败");
        let mesher = Mesher::new(device, &heap, &workspace, &config).expect("Mesher::new 失败");
        Self {
            heap,
            workspace,
            mesher,
        }
    }

    /// 上传区域来源并跑完整 G0-G6。
    fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        arena: &StripeSourceArena<RecordWords>,
        cache: &CpuStripeCache,
        sources: &[PlaneSource],
        token: BuildToken,
    ) -> SourceUpload {
        let upload = self
            .heap
            .upload_region(queue, arena, cache, REGION, sources, token)
            .expect("upload_region 失败");
        encode_and_submit(device, queue, &self.mesher, &self.heap, &self.workspace, &upload);
        upload
    }

    /// 再跑一次完整 G0-G6（复用已上传的同一 upload）。
    fn rerun(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &SourceUpload,
    ) {
        encode_and_submit(device, queue, &self.mesher, &self.heap, &self.workspace, upload);
    }

    /// 同步读回全部输出（测试专用；正常帧路径禁止）。
    fn readback(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> GpuReadback {
        self.mesher.readback_for_test(device, queue, &self.workspace)
    }
}

/// 编码 G0-G6 并提交（mesher 内部已写入 plane_tasks/task_count/capacity）。
fn encode_and_submit(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesher: &Mesher,
    heap: &SourceHeap,
    workspace: &Workspace,
    upload: &SourceUpload,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_mesher.encoder"),
    });
    mesher.encode_g0_to_g6(&mut encoder, queue, heap, workspace, upload);
    queue.submit([encoder.finish()]);
}

// ---------------------------------------------------------------------------
// G0 诊断打印（DIAG-TEMP：定位 plane 0 全 EMPTY 的根因）
// ---------------------------------------------------------------------------
//
// 纯打印，不改任何合并/写入/CAS/断言逻辑。定位完成后随诊断一起移除。
// 不修改 expand.wgsl 的原因：G3_PREFIX_WGSL 无条件重写整个 BuildStatus
// struct（`build_status[0] = BuildStatus(acc, overflow, ...)`），借用
// build_status[1]（overflow）做计数会被 G3 覆盖；新增独立 atomic binding
// 会改 bind group layout。expand.wgsl 的全部防御分支已 atomicAdd
// conflict_count，读回 conflict_count + plane_tasks + source_segments +
// plane_stats + plane 0 键即可区分「没跑/段为空/校验失败/CAS 未写」。

/// 把 GPU buffer 整块读回为 `Vec<T>`（诊断用：读 source_segments 描述符）。
/// 要求源 buffer 带 `COPY_SRC`（本用例经 `SourceHeapConfig.debug_copy_src`
/// 开启）。mesher.rs 内部有同构私有实现，测试侧保留独立副本。
fn readback_diag<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
) -> Vec<T> {
    let size = source.size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_mesher.diag_readback_staging"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_mesher.diag_readback_encoder"),
    });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, .., |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("诊断读回 poll 失败（GPU 工作未完成）");
    let view = staging.get_mapped_range(..).expect("staging 必须已映射");
    let bytes: Vec<u8> = view[..].to_vec();
    drop(view);
    staging.unmap();
    assert_eq!(
        bytes.len() % std::mem::size_of::<T>(),
        0,
        "诊断读回字节数必须为元素大小的整数倍"
    );
    bytemuck::cast_slice(&bytes).to_vec()
}

/// 打印打包平面段的结构化摘要（expand.wgsl 逐段解析的输入布局）：
/// `[0]` header（lo=行数 N）、`[1..=N]` 行表（lo=记录池偏移，
/// hi=(row<<16)|count）、`[N+1..]` 记录池（见 `cpu::cache::pack_plane_segment`）。
fn describe_packed_segment(label: &str, data: &[RecordWords]) {
    let Some(header) = data.first() else {
        eprintln!("[gpu_mesher][diag]   {label}: 段为空（0 字）");
        return;
    };
    let row_count = header.lo & 0xFFFF;
    eprintln!(
        "[gpu_mesher][diag]   {label}: word_count={} header.lo=0x{:08x} row_count={row_count}",
        data.len(),
        header.lo
    );
    for (i, entry) in data.iter().enumerate().skip(1).take(row_count as usize) {
        eprintln!(
            "[gpu_mesher][diag]     行表[{i}]: lo=0x{:08x}（记录池偏移 {}） hi=0x{:08x}（row={} count={}）",
            entry.lo,
            entry.lo,
            entry.hi,
            entry.hi >> 16,
            entry.hi & 0xFFFF
        );
    }
    let record_start = 1 + row_count as usize;
    if data.len() > record_start {
        for (j, rec) in data[record_start..].iter().take(3).enumerate() {
            eprintln!(
                "[gpu_mesher][diag]     记录[{j}]: lo=0x{:08x} hi=0x{:08x}",
                rec.lo, rec.hi
            );
        }
    }
}

/// G0 诊断（DIAG-TEMP）：断言前打印 build_status / plane_stats / plane 0
/// 键 / plane_tasks / source_segments 描述符与 CPU 打包段摘要，用于区分
/// plane 0 全 EMPTY 是「expand 没跑 / 段为空 / 校验失败 / CAS 未写」中哪种。
#[allow(clippy::too_many_arguments)]
fn print_g0_diagnostics(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    harness: &GpuHarness,
    arena: &StripeSourceArena<RecordWords>,
    upload: &SourceUpload,
    rb: &GpuReadback,
) {
    let bs = rb.build_status;
    eprintln!(
        "[gpu_mesher][diag] build_status: rect_count={} overflow={} conflict_count={} build_epoch={}",
        bs.rect_count, bs.overflow, bs.conflict_count, bs.build_epoch
    );
    for (i, st) in rb.plane_stats.iter().enumerate() {
        eprintln!(
            "[gpu_mesher][diag] plane_stats[{i}]: density={} run_count={} material_switches={} merge_mode={}",
            st.density, st.run_count, st.material_switches, st.merge_mode
        );
    }
    let plane0_occupied = rb.plane_keys[..PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN]
        .iter()
        .filter(|&&k| k != EMPTY_KEY)
        .count();
    eprintln!(
        "[gpu_mesher][diag] plane 0（NegX）前 32 个 cell key = {:?}",
        &rb.plane_keys[..32]
    );
    eprintln!("[gpu_mesher][diag] plane 0（NegX）非 EMPTY cell 数 = {plane0_occupied}");
    // expand 的输入：平面任务。
    eprintln!(
        "[gpu_mesher][diag] upload.plane_tasks.len() = {}",
        upload.plane_tasks.len()
    );
    for (i, t) in upload.plane_tasks.iter().enumerate() {
        eprintln!(
            "[gpu_mesher][diag]   plane_tasks[{i}]: family={} layer_code={} segment_begin={} segment_count={} template_begin={} template_count={} plane_order={} build_epoch={}",
            t.family, t.layer_code, t.segment_begin, t.segment_count, t.template_begin,
            t.template_count, t.plane_order, t.build_epoch
        );
    }
    // GPU 实际收到的源段描述符（读回 source_segments buffer）。
    let segs = readback_diag::<GpuSourceSegment>(device, queue, harness.heap.source_segments());
    let seg_end = upload.segment_begin + upload.segment_count;
    eprintln!(
        "[gpu_mesher][diag] source_segments 读回（全局下标 [{}..{seg_end}），{} 项）",
        upload.segment_begin,
        upload.segment_count
    );
    for g in upload.segment_begin..seg_end {
        let s = &segs[g as usize];
        eprintln!(
            "[gpu_mesher][diag]   seg[{g}]: word_offset={} word_count={} column_block_mask=0x{:x} flags=0x{:x}",
            s.word_offset, s.word_count, s.column_block_mask, s.flags
        );
    }
    // CPU 侧打包段内容（expand 实际解析的数据）。
    for (i, seg_id) in upload.source_segment_ids.iter().enumerate() {
        match arena.get(*seg_id) {
            Some(seg) => describe_packed_segment(
                &format!("arena[{i}] seg_id={seg_id:?}"),
                &seg.data,
            ),
            None => eprintln!("[gpu_mesher][diag]   arena 找不到第 {i} 个 seg_id={seg_id:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 测试用例
// ---------------------------------------------------------------------------

/// G0 展开：两平面（排序后 [NegX, PosY]）的 plane_keys 与 coverage_words
/// 逐 cell 对照 CPU `PlaneGrid`。
#[test]
fn gpu_expand_matches_cpu_plane_grid() {
    let _guard = GPU_TEST_MUTEX.lock().unwrap();
    let Some((device, queue)) = test_device() else {
        eprintln!("[gpu_mesher] gpu_expand_matches_cpu_plane_grid: SKIP（无 GPU adapter）");
        return;
    };

    let revision = 1u64;
    // NegX(0,3) < PosY(3,5)，按 (family, layer) 排序后 plane 0 = NegX、plane 1 = PosY。
    let negx_rows: PlaneRows = vec![(1, vec![(5, 30, 4)])];
    let posy_rows: PlaneRows = vec![
        (2, vec![(10, 20, 1), (100, 5, 2)]),
        (8, vec![(0, 64, 3)]),
    ];

    let mut arena = StripeSourceArena::<RecordWords>::new();
    let mut cache = CpuStripeCache::new();
    cache.target_revision = revision;
    let token = BuildToken {
        source_id: 1,
        target_revision: revision,
        dependency_revision: 0,
        build_epoch: 0,
    };
    let sources = vec![
        arena.insert_plane_surface(
            &surface_from_rows(SurfaceFamily::PosY, 5, &posy_rows, revision),
            REGION,
            revision,
        ),
        arena.insert_plane_surface(
            &surface_from_rows(SurfaceFamily::NegX, 3, &negx_rows, revision),
            REGION,
            revision,
        ),
    ];

    // DIAG-TEMP：诊断版 harness 开启 `debug_copy_src`，允许读回
    // source_segments 描述符（其余 4 个测试用默认配置，不受影响）。
    let mut harness = GpuHarness::with_heap_config(
        &device,
        MesherConfig::default(),
        &SourceHeapConfig {
            debug_copy_src: true,
            ..SourceHeapConfig::default()
        },
    );
    // 捕获 upload（含 plane_tasks / source_segment_ids）供下方诊断打印。
    let upload = harness.run(&device, &queue, &arena, &cache, &sources, token);
    eprintln!("[gpu_mesher] gpu_expand_matches_cpu_plane_grid: G0-G6 提交完成，开始读回");
    let rb = harness.readback(&device, &queue);
    eprintln!("[gpu_mesher] gpu_expand_matches_cpu_plane_grid: 读回完成，开始断言");
    // DIAG-TEMP：定位 plane 0 全 EMPTY 根因（expand 没跑/段为空/校验失败/
    // CAS 未写）。纯打印，不改任何合并/写入/断言逻辑。
    print_g0_diagnostics(&device, &queue, &harness, &arena, &upload, &rb);

    let grid_negx = grid_from_rows(SurfaceFamily::NegX, 3, &negx_rows);
    let grid_posy = grid_from_rows(SurfaceFamily::PosY, 5, &posy_rows);
    let keys_negx = expected_keys(&grid_negx);
    let keys_posy = expected_keys(&grid_posy);
    let cov_negx = expected_coverage(&grid_negx);
    let cov_posy = expected_coverage(&grid_posy);
    eprintln!(
        "[gpu_mesher] gpu_expand_matches_cpu_plane_grid: CPU oracle 构造完成，开始逐断言"
    );

    // plane 0 = NegX，plane 1 = PosY（(family, layer) 规范排序）。
    assert_eq!(
        &rb.plane_keys[0..PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN],
        &keys_negx[..],
        "plane 0（NegX）面键网格与 CPU 不一致"
    );
    assert_eq!(
        &rb.plane_keys[PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN..2 * PlaneGrid::AXIS_LEN * PlaneGrid::AXIS_LEN],
        &keys_posy[..],
        "plane 1（PosY）面键网格与 CPU 不一致"
    );
    eprintln!(
        "[gpu_mesher] gpu_expand_matches_cpu_plane_grid: 断言通过：plane_keys 面键网格与 CPU 一致"
    );
    assert_eq!(
        &rb.coverage_words[0..2048],
        &cov_negx[..],
        "plane 0（NegX）覆盖位图与 CPU 不一致"
    );
    assert_eq!(
        &rb.coverage_words[2048..4096],
        &cov_posy[..],
        "plane 1（PosY）覆盖位图与 CPU 不一致"
    );
    eprintln!(
        "[gpu_mesher] gpu_expand_matches_cpu_plane_grid: 断言通过：coverage_words 覆盖位图与 CPU 一致"
    );

    // G1 密度与占用数一致（plane_stats 顺序 = plane_tasks 顺序）。
    let occupied_negx = grid_negx.keys.iter().filter(|&&k| k != MergeKeyId::EMPTY).count() as u32;
    let occupied_posy = grid_posy.keys.iter().filter(|&&k| k != MergeKeyId::EMPTY).count() as u32;
    assert_eq!(rb.plane_stats[0].density, occupied_negx);
    assert_eq!(rb.plane_stats[1].density, occupied_posy);
    eprintln!(
        "[gpu_mesher] gpu_expand_matches_cpu_plane_grid: 断言通过：G1 密度与占用数一致"
    );

    // 无冲突输入不应产生任何冲突/防御计数。
    assert_eq!(rb.build_status.conflict_count, 0);
    assert_eq!(rb.build_status.overflow, 0);
    eprintln!(
        "[gpu_mesher] gpu_expand_matches_cpu_plane_grid: 断言通过：无冲突无溢出"
    );
    eprintln!(
        "[gpu_mesher] gpu_expand_matches_cpu_plane_grid: PASS（2 planes，{} cells）",
        occupied_negx + occupied_posy
    );
}

/// G4 RunMerge：GPU build_rects 与 CPU `merge_plane(RunMerge)` 覆盖等价
/// 且逐记录一致（含纵向合并）。
#[test]
fn gpu_run_merge_matches_cpu_coverage() {
    let _guard = GPU_TEST_MUTEX.lock().unwrap();
    let Some((device, queue)) = test_device() else {
        eprintln!("[gpu_mesher] gpu_run_merge_matches_cpu_coverage: SKIP（无 GPU adapter）");
        return;
    };

    let revision = 1u64;
    // 覆盖：行内多段、纵向合并（同 start/key/width 连续行）、key 切换。
    let rows: PlaneRows = vec![
        (2, vec![(10, 20, 1), (100, 5, 2)]),
        (3, vec![(10, 20, 1), (100, 5, 2)]), // 与 row 2 纵向合并 → height 2
        (4, vec![(10, 20, 1), (50, 8, 1), (100, 5, 2)]), // 前两段继续合并，新增 (50,8,1)
        (6, vec![(10, 20, 2)]), // key 切换 → 新矩形
        (7, vec![(10, 20, 2), (200, 4, 3)]), // (10,20,2) 与 row 6 合并；(200,4,3) 新
    ];

    let mut arena = StripeSourceArena::<RecordWords>::new();
    let mut cache = CpuStripeCache::new();
    cache.target_revision = revision;
    let token = BuildToken {
        source_id: 1,
        target_revision: revision,
        dependency_revision: 0,
        build_epoch: 0,
    };
    let sources = vec![arena.insert_plane_surface(
        &surface_from_rows(SurfaceFamily::PosY, 5, &rows, revision),
        REGION,
        revision,
    )];

    let mut harness = GpuHarness::new(&device, MesherConfig::default());
    harness.run(&device, &queue, &arena, &cache, &sources, token);
    eprintln!("[gpu_mesher] gpu_run_merge_matches_cpu_coverage: G0-G6 提交完成，开始读回");
    let rb = harness.readback(&device, &queue);
    eprintln!("[gpu_mesher] gpu_run_merge_matches_cpu_coverage: 读回完成，开始断言");

    // CPU oracle：同网格 RunMerge。
    let grid = grid_from_rows(SurfaceFamily::PosY, 5, &rows);
    let cpu_records = merge_plane(&grid, MergeMode::RunMerge);
    let gpu_records = decode_gpu_rects(&rb);
    eprintln!(
        "[gpu_mesher] gpu_run_merge_matches_cpu_coverage: CPU oracle 与 GPU 解码完成"
    );

    assert_eq!(rb.build_status.overflow, 0);
    assert_eq!(rb.build_status.conflict_count, 0);
    assert_eq!(
        rb.build_status.rect_count as usize,
        cpu_records.len(),
        "GPU 矩形数必须等于 CPU oracle"
    );
    eprintln!(
        "[gpu_mesher] gpu_run_merge_matches_cpu_coverage: 断言通过：overflow/conflict_count/rect_count 与 CPU 一致"
    );
    assert_eq!(
        rasterize_cells(&gpu_records),
        rasterize_cells(&cpu_records),
        "GPU 与 CPU RunMerge 覆盖集合不等价"
    );
    eprintln!(
        "[gpu_mesher] gpu_run_merge_matches_cpu_coverage: 断言通过：覆盖集合等价"
    );
    // 更强：逐记录字段一致（G4 顺序 = (row, start) 升序 = CPU 输出顺序）。
    assert_eq!(
        gpu_records, cpu_records,
        "GPU 矩形与 CPU oracle 逐记录不一致"
    );
    eprintln!(
        "[gpu_mesher] gpu_run_merge_matches_cpu_coverage: 断言通过：逐记录一致"
    );
    // G5 族段：PosY 族（family=3）应包含全部矩形。
    assert_eq!(rb.family_segments[3].rect_count, rb.build_status.rect_count);
    assert_eq!(rb.family_segments[3].rect_begin, 0);
    eprintln!(
        "[gpu_mesher] gpu_run_merge_matches_cpu_coverage: 断言通过：G5 族段统计一致"
    );
    eprintln!(
        "[gpu_mesher] gpu_run_merge_matches_cpu_coverage: PASS（{} rects，覆盖等价）",
        cpu_records.len()
    );
}

/// V9 确定性：同输入两次完整 G0-G6 的读回完全相等。
#[test]
fn gpu_order_is_stable_across_repeated_runs() {
    let _guard = GPU_TEST_MUTEX.lock().unwrap();
    let Some((device, queue)) = test_device() else {
        eprintln!("[gpu_mesher] gpu_order_is_stable_across_repeated_runs: SKIP（无 GPU adapter）");
        return;
    };

    let revision = 1u64;
    let rows: PlaneRows = vec![
        (2, vec![(10, 20, 1), (100, 5, 2)]),
        (3, vec![(10, 20, 1), (100, 5, 2)]),
        (4, vec![(10, 20, 1), (50, 8, 1), (100, 5, 2)]),
        (6, vec![(10, 20, 2)]),
        (7, vec![(10, 20, 2), (200, 4, 3)]),
    ];

    let mut arena = StripeSourceArena::<RecordWords>::new();
    let mut cache = CpuStripeCache::new();
    cache.target_revision = revision;
    let token = BuildToken {
        source_id: 1,
        target_revision: revision,
        dependency_revision: 0,
        build_epoch: 0,
    };
    let sources = vec![arena.insert_plane_surface(
        &surface_from_rows(SurfaceFamily::PosY, 5, &rows, revision),
        REGION,
        revision,
    )];

    let mut harness = GpuHarness::new(&device, MesherConfig::default());
    let upload = harness.run(&device, &queue, &arena, &cache, &sources, token);
    eprintln!("[gpu_mesher] gpu_order_is_stable_across_repeated_runs: G0-G6 提交完成，开始第 1 次读回");
    let rb1 = harness.readback(&device, &queue);
    eprintln!("[gpu_mesher] gpu_order_is_stable_across_repeated_runs: 第 1 次读回完成，开始第 2 次重放");
    // 第二次完整重放（同一已上传来源）。
    harness.rerun(&device, &queue, &upload);
    eprintln!("[gpu_mesher] gpu_order_is_stable_across_repeated_runs: 重放提交完成，开始第 2 次读回");
    let rb2 = harness.readback(&device, &queue);
    eprintln!("[gpu_mesher] gpu_order_is_stable_across_repeated_runs: 第 2 次读回完成，开始断言");

    assert_eq!(rb1, rb2, "两次运行 G0-G6 读回必须完全相等（V9 确定性）");
    assert_eq!(rb1.build_status.overflow, 0);
    eprintln!(
        "[gpu_mesher] gpu_order_is_stable_across_repeated_runs: 断言通过：两次快照完全相等、无溢出"
    );
    eprintln!(
        "[gpu_mesher] gpu_order_is_stable_across_repeated_runs: PASS（2 runs，{}-byte snapshot 相等）",
        std::mem::size_of_val(&rb1.build_status) + rb1.build_rects.len() * 8
    );
}

/// V6 容量：矩形数超过 `build_rect_capacity` 时置 overflow、不裁剪几何、
/// G4-G6 拒绝写入（不写越界、不污染下游）。
#[test]
fn gpu_overflow_rejects_generation() {
    let _guard = GPU_TEST_MUTEX.lock().unwrap();
    let Some((device, queue)) = test_device() else {
        eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: SKIP（无 GPU adapter）");
        return;
    };

    let revision = 1u64;
    // 6 个矩形（3 行 × 2 段；行间 (start,key,width) 全不同，无纵向合并）。
    let rows: PlaneRows = vec![
        (1, vec![(0, 1, 1), (8, 1, 2)]),
        (3, vec![(16, 1, 3), (24, 1, 4)]),
        (5, vec![(32, 1, 5), (40, 1, 6)]),
    ];

    let mut arena = StripeSourceArena::<RecordWords>::new();
    let mut cache = CpuStripeCache::new();
    cache.target_revision = revision;
    let token = BuildToken {
        source_id: 1,
        target_revision: revision,
        dependency_revision: 0,
        build_epoch: 0,
    };
    let sources = vec![arena.insert_plane_surface(
        &surface_from_rows(SurfaceFamily::PosY, 5, &rows, revision),
        REGION,
        revision,
    )];

    // 同一 heap/workspace 上建两个 mesher：默认容量 vs 极小容量（4）。
    let mut heap =
        SourceHeap::new(&device, &SourceHeapConfig::default()).expect("SourceHeap::new 失败");
    let workspace =
        Workspace::new(&device, &WorkspaceConfig::default()).expect("Workspace::new 失败");
    let mesher_big = Mesher::new(&device, &heap, &workspace, &MesherConfig::default())
        .expect("Mesher::new(big) 失败");
    let small_config = MesherConfig {
        max_plane_tasks: MAX_PLANE_TASKS,
        build_rect_capacity: 4,
        family_count: 16,
    };
    let mesher_small =
        Mesher::new(&device, &heap, &workspace, &small_config).expect("Mesher::new(small) 失败");

    let upload = heap
        .upload_region(&queue, &arena, &cache, REGION, &sources, token)
        .expect("upload_region 失败");

    // 对照：默认容量下 6 个矩形全部提交。
    encode_and_submit(&device, &queue, &mesher_big, &heap, &workspace, &upload);
    eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: 大容量提交完成，开始读回");
    let rb_big = mesher_big.readback_for_test(&device, &queue, &workspace);
    eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: 大容量读回完成");
    assert_eq!(rb_big.build_status.overflow, 0);
    assert_eq!(rb_big.build_status.rect_count, 6);
    eprintln!(
        "[gpu_mesher] gpu_overflow_rejects_generation: 断言通过：大容量（overflow=0，rect_count=6）"
    );

    // 极小容量：overflow 置位、rect_count 不被裁剪。
    encode_and_submit(&device, &queue, &mesher_small, &heap, &workspace, &upload);
    eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: 小容量第 1 次提交完成，开始读回");
    let rb_small1 = mesher_small.readback_for_test(&device, &queue, &workspace);
    eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: 小容量第 1 次读回完成");
    assert_eq!(rb_small1.build_status.overflow, 1, "容量不足必须置 overflow");
    assert_eq!(
        rb_small1.build_status.rect_count, 6,
        "overflow 必须拒绝提交而非裁剪几何"
    );
    assert_eq!(
        rb_small1.plane_rect_counts[0], 6,
        "G2 计数不受容量影响"
    );
    eprintln!(
        "[gpu_mesher] gpu_overflow_rejects_generation: 断言通过：小容量第 1 次（overflow=1，rect_count 未裁剪）"
    );

    // G4/G5/G6 在 overflow 下拒绝写入：再跑一次，所有输出 buffer 内容不变
    //（不写越界、不污染）。若 G4 忽略 overflow 越界写，此断言失败或
    // 读回 poll 因 GPU 错误 panic。
    encode_and_submit(&device, &queue, &mesher_small, &heap, &workspace, &upload);
    eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: 小容量第 2 次提交完成，开始读回");
    let rb_small2 = mesher_small.readback_for_test(&device, &queue, &workspace);
    eprintln!("[gpu_mesher] gpu_overflow_rejects_generation: 小容量第 2 次读回完成，开始断言");
    assert_eq!(
        rb_small1.build_rects, rb_small2.build_rects,
        "overflow 下 G4 不得写入 build_rects"
    );
    assert_eq!(
        rb_small1.family_segments, rb_small2.family_segments,
        "overflow 下 G5 不得写入 family_segments"
    );
    assert_eq!(
        rb_small1.indirect_args, rb_small2.indirect_args,
        "overflow 下 G6 不得写入 indirect_args"
    );
    eprintln!(
        "[gpu_mesher] gpu_overflow_rejects_generation: 断言通过：overflow 下 G4/G5/G6 拒绝写入"
    );
    eprintln!(
        "[gpu_mesher] gpu_overflow_rejects_generation: PASS（rect_count=6 > capacity=4 → overflow=1，未裁剪）"
    );
}

/// 重复写入诊断：同一 cell 被两条记录覆盖时累计 conflict_count，且
/// plane_keys 保留首写（不后写覆盖）。
#[test]
fn gpu_conflict_sets_diagnostic() {
    let _guard = GPU_TEST_MUTEX.lock().unwrap();
    let Some((device, queue)) = test_device() else {
        eprintln!("[gpu_mesher] gpu_conflict_sets_diagnostic: SKIP（无 GPU adapter）");
        return;
    };

    let revision = 1u64;
    // row 4：记录 A 覆盖 col 10..14，记录 B 覆盖 col 12..16 → 冲突 cell 12、13。
    let rows: PlaneRows = vec![(4, vec![(10, 4, 1), (12, 4, 2)])];

    let mut arena = StripeSourceArena::<RecordWords>::new();
    let mut cache = CpuStripeCache::new();
    cache.target_revision = revision;
    let token = BuildToken {
        source_id: 1,
        target_revision: revision,
        dependency_revision: 0,
        build_epoch: 0,
    };
    let sources = vec![arena.insert_plane_surface(
        &surface_from_rows(SurfaceFamily::PosY, 5, &rows, revision),
        REGION,
        revision,
    )];

    let mut harness = GpuHarness::new(&device, MesherConfig::default());
    harness.run(&device, &queue, &arena, &cache, &sources, token);
    eprintln!("[gpu_mesher] gpu_conflict_sets_diagnostic: G0-G6 提交完成，开始读回");
    let rb = harness.readback(&device, &queue);
    eprintln!("[gpu_mesher] gpu_conflict_sets_diagnostic: 读回完成，开始断言");

    // CPU 对照：PlaneGrid 依序写入，AlreadyOccupied 次数 = 冲突数。
    let mut grid = PlaneGrid::new(SurfaceFamily::PosY, 5);
    let mut cpu_conflicts = 0;
    for &(start, width, key) in &[(10, 4, 1), (12, 4, 2)] {
        for col in start..start + width {
            if grid.set_cell(4, col, MergeKeyId(key)).is_err() {
                cpu_conflicts += 1;
            }
        }
    }
    eprintln!("[gpu_mesher] gpu_conflict_sets_diagnostic: CPU 对照构造完成");

    assert!(rb.build_status.conflict_count > 0, "重复写入必须累计冲突");
    assert_eq!(
        rb.build_status.conflict_count as usize, cpu_conflicts,
        "GPU 冲突数与 CPU PlaneGrid 冲突数必须一致"
    );
    eprintln!(
        "[gpu_mesher] gpu_conflict_sets_diagnostic: 断言通过：conflict_count 与 CPU 一致"
    );
    // 首写保留：col 12/13 键 = 1（记录 A 先写），col 14/15 键 = 2。
    let key_at = |col: usize| rb.plane_keys[4 * PlaneGrid::AXIS_LEN + col];
    assert_eq!(key_at(12), 1, "冲突 cell 必须保留首写（不后写覆盖）");
    assert_eq!(key_at(13), 1, "冲突 cell 必须保留首写（不后写覆盖）");
    assert_eq!(key_at(14), 2);
    assert_eq!(key_at(15), 2);
    eprintln!(
        "[gpu_mesher] gpu_conflict_sets_diagnostic: 断言通过：冲突 cell 保留首写"
    );
    // 覆盖位图对冲突 cell 已置位（首写时置位）。本用例只上传 1 个
    // PlaneSource（PosY），唯一平面是 plane 0，故读 plane 0 网格（无
    // 2048 = 1 × COVERAGE_WORDS 的 plane 偏移）。
    let cov_word = rb.coverage_words[(4 * 256 + 12) / 32];
    assert_ne!(cov_word & (1 << ((4 * 256 + 12) % 32)), 0);
    eprintln!(
        "[gpu_mesher] gpu_conflict_sets_diagnostic: 断言通过：冲突 cell 覆盖位图已置位"
    );
    eprintln!(
        "[gpu_mesher] gpu_conflict_sets_diagnostic: PASS（conflict_count={}，首写保留）",
        rb.build_status.conflict_count
    );
}

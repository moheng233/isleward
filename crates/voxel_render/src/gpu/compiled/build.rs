use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    time::{Duration, Instant},
};

use bootstarp_render::profile::{GpuBatch, GpuTrack, Pass};
use voxel::{I3, ModelVersion, surface_ir::codec::RenderClass};
use wgpu::{BufferUsages as U, util::DeviceExt};

use super::{
    Change, CompiledSceneError, InputMode, SceneStats, WorkspaceMode,
    draw::{BatchDraw, CompactBuffers, Draw, RECORD_BYTES},
    gather::Gather,
    input::{self, PageKey},
    packed::{self, PackedBatch},
};
use crate::{
    gpu::scene_shared::mesh::{
        Capacity, ChunkMeta, HALO_WORDS, MAX_QUADS, MAX_SLOPES, MeshBuffers, MeshCompiler,
        MeshScratch, MeshTimestampWrites,
    },
    scene::MaterialBuildRules,
};
use ticket::{MetadataTicket, SubmissionTicket};

mod bounds;
mod gate;
mod patch;
pub(super) use gate::Gate;
pub(super) use patch::patch_plan;
mod stream;
mod ticket;
use stream::Stream;
pub use stream::StreamPlan;

/// 存储槽仍为权威脏区单位；相邻槽合并成 GPU 绑定和绘制的宏页。
pub(super) const PAGE_SLOTS: [i32; 3] = [4, 4, 2];
const MAX_BATCH_CHUNKS: usize = 1024;
const WAVE_BYTES: u64 = 64 << 20;
const WORK_IN_FLIGHT_BYTES: u64 = 2 * WAVE_BYTES;
const MAX_WAVE_BATCHES: usize = 32;
const WAIT: Duration = Duration::from_secs(5);
const WORD_BYTES: u64 = size_of::<u32>() as u64;
const META_BYTES: u64 = size_of::<ChunkMeta>() as u64;
const ORIGIN_BYTES: u64 = size_of::<[i32; 4]>() as u64;
// 与 MeshCompiler::encode 的 64 个每块 slope lane 前缀相同；axis scratch
// 每块 MAX_QUADS 个 u32。批 params 为 4 u32。
const LANE_PREFIX_BYTES: u64 = 64 * WORD_BYTES;
const PARAM_BYTES: u64 = 4 * WORD_BYTES;

pub(super) type DrawPageKey = [i32; 3];
type JobKey = (u64, DrawPageKey);

#[derive(Default)]
pub(super) struct ResidentPage {
    index: Vec<patch::Part>,
    pub(super) batches: Vec<BatchDraw>,
    pub(super) chunks: usize,
    pub(super) quads: u64,
    pub(super) slopes: u64,
    pub(super) bytes: u64,
}

#[derive(Default)]
pub(super) struct PendingPage {
    pub(super) layout: Option<Vec<I3>>,
    pub(super) chunks: Vec<I3>,
    pub(super) resident: ResidentPage,
}

fn macro_page(page: PageKey) -> DrawPageKey {
    std::array::from_fn(|axis| page[axis].div_euclid(PAGE_SLOTS[axis]))
}

pub(super) fn plan(
    snapshot: &ModelVersion,
    dirty: Option<BTreeSet<PageKey>>,
) -> BTreeMap<DrawPageKey, PendingPage> {
    let mut pages = BTreeMap::<_, PendingPage>::new();
    if let Some(dirty) = dirty {
        for page in dirty.into_iter().map(macro_page).collect::<BTreeSet<_>>() {
            let [x, y, z] = std::array::from_fn(|axis| page[axis] * PAGE_SLOTS[axis]);
            let pending = pages.entry(page).or_default();
            for sx in x..x + PAGE_SLOTS[0] {
                for sy in y..y + PAGE_SLOTS[1] {
                    for sz in z..z + PAGE_SLOTS[2] {
                        pending
                            .chunks
                            .extend(input::page_chunks(snapshot, [sx, sy, sz]));
                    }
                }
            }
        }
    } else {
        for (page, chunks) in input::all_pages(snapshot) {
            if !chunks.is_empty() {
                pages
                    .entry(macro_page(page))
                    .or_default()
                    .chunks
                    .extend(chunks);
            }
        }
    }
    pages
}

pub(super) struct BuildContext<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) queue: &'a wgpu::Queue,
    pub(super) compiler: &'a MeshCompiler,
    pub(super) draw: &'a Draw,
    pub(super) stats: &'a mut SceneStats,
    pub(super) geometry_budget: u64,
}

pub(super) struct Workspace {
    pub(super) profile: GpuTrack,
    pub(super) precise: bool,
    batch_chunks: usize,
    max_binding: u64,
    input: BatchInput,
    edit_scratch: Option<EditScratch>,
    mode: WorkspaceMode,
    classes: [RenderClass; 256],
    wave_depth: usize,
    last_submission: u64,
    stream: Option<Stream>,
    compacts: VecDeque<InFlight<SubmissionTicket>>,
    trims: VecDeque<(u64, SubmissionTicket)>,
    gate_work: u64,
    /// 失败后最新的未确认提交。整段在途临时资源（含未发布 compact 输出）
    /// 由队列持有；确认此栅栏前不准入任何新波，不能按已释放的预算重试。
    isolated: Option<(u64, SubmissionTicket)>,
    #[cfg(test)]
    pub(super) force_capacity_fault: bool,
}

struct EditScratch {
    chunks: usize,
    mesh: MeshScratch,
    halo: wgpu::Buffer,
}

#[derive(Default)]
struct Build {
    waves: VecDeque<InFlight<SubmittedWave>>,
    candidate: BTreeMap<JobKey, ResidentPage>,
    geometry_bytes: u64,
}

struct InFlight<T> {
    // 只需比较本场景在同一队列上的提交顺序，不依赖 wgpu 的不透明索引。
    order: u64,
    work_bytes: u64,
    ticket: T,
}

impl Workspace {
    pub(super) fn new(
        device: &wgpu::Device,
        mode: InputMode,
        wave_depth: usize,
        workspace_mode: WorkspaceMode,
    ) -> Result<Self, CompiledSceneError> {
        if !(1..=2).contains(&wave_depth) {
            return Err(CompiledSceneError::new("compile wave depth must be 1 or 2"));
        }
        let limits = device.limits();
        let max_binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        // 编译器输出是随块数增长的最大单绑定；打包字和紧凑图元另按实际字节验证。
        let by_storage =
            (max_binding / (u64::from(MAX_SLOPES.max(MAX_QUADS)) * WORD_BYTES)) as usize;
        let batch_chunks = MAX_BATCH_CHUNKS
            .min(limits.max_compute_workgroups_per_dimension as usize)
            .min(by_storage);
        if batch_chunks == 0 {
            return Err(CompiledSceneError::new(
                "device cannot bind one Chunk8 batch's scratch/outputs",
            ));
        }
        Ok(Self {
            precise: false,
            profile: Default::default(),
            batch_chunks,
            max_binding,
            input: BatchInput::new(device, mode)?,
            edit_scratch: None,
            mode: workspace_mode,
            classes: MaterialBuildRules::default().classes,
            wave_depth,
            last_submission: 0,
            stream: None,
            compacts: VecDeque::new(),
            trims: VecDeque::new(),
            gate_work: 0,
            isolated: None,
            #[cfg(test)]
            force_capacity_fault: false,
        })
    }

    pub(super) fn compile(
        &mut self,
        mut ctx: BuildContext<'_>,
        changes: &BTreeMap<u64, Change>,
        entities: &BTreeMap<u64, super::ResidentEntity>,
    ) -> Result<BTreeMap<JobKey, ResidentPage>, CompiledSceneError> {
        let mut build = Build::default();
        if let Err(error) = self.compile_waves(&mut ctx, changes, &mut build) {
            self.isolate(build.waves);
            return Err(error);
        }
        if self.precise {
            let layouts = changes.iter().flat_map(|(&id, c)| {
                c.pages
                    .iter()
                    .filter_map(move |(&k, p)| p.layout.as_deref().map(|l| ((id, k), l)))
            });
            self.splice(&mut ctx, &mut build, entities, layouts)?;
        }
        Ok(build.candidate)
    }

    fn compile_waves(
        &mut self,
        ctx: &mut BuildContext<'_>,
        changes: &BTreeMap<u64, Change>,
        build: &mut Build,
    ) -> Result<(), CompiledSceneError> {
        let batch_chunks = self.batch_chunks;
        let batches = changes.iter().flat_map(|(&id, change)| {
            change.pages.iter().flat_map(move |(&key, page)| {
                page.chunks
                    .chunks(batch_chunks)
                    .filter(|_| page.layout.is_none())
                    .map(move |chunks| ((id, key), &*change.source, chunks))
            })
        });
        let sparse = changes
            .iter()
            .flat_map(|(&id, change)| {
                change
                    .pages
                    .iter()
                    .filter(|(_, p)| p.layout.is_some())
                    .flat_map(move |(&key, page)| {
                        page.chunks
                            .iter()
                            .map(move |&chunk| ((id, key), &*change.source, chunk))
                    })
            })
            .collect::<Vec<_>>();
        let dense = batches
            .map(|(key, snapshot, chunks)| self.recipe(key, snapshot, chunks))
            .collect::<Result<Vec<_>, _>>()?;
        let groups = sparse
            .chunks(batch_chunks.min(256))
            .map(|group| self.tiled_recipe(group))
            .collect::<Result<Vec<_>, _>>()?;
        let mut wave = Vec::with_capacity(MAX_WAVE_BATCHES);
        let mut bytes = 0;
        for (recipe, next) in dense.into_iter().chain(groups) {
            if bytes + next > WAVE_BYTES || wave.len() == MAX_WAVE_BATCHES {
                self.enqueue_wave(ctx, build, &wave, bytes)?;
                bytes = 0;
                wave.clear();
            }
            wave.push(recipe);
            bytes += next;
        }
        if !wave.is_empty() {
            self.enqueue_wave(ctx, build, &wave, bytes)?;
        }
        // 一组收口最多额外 poll 一次。单波沿用直接定向等待；compact 已在随后 draw 前提交。
        let mut may_poll = build.waves.len() > 1;
        while !build.waves.is_empty() {
            self.consume_front(ctx, build, &mut may_poll)?;
        }
        Ok(())
    }

    fn recipe<'a>(
        &self,
        key: JobKey,
        snapshot: &'a ModelVersion,
        chunks: &'a [I3],
    ) -> Result<(Recipe<'a>, u64), CompiledSceneError> {
        let packed_words = if self.input.is_packed() {
            packed::max_words(chunks)
        } else {
            0
        };
        if packed_words == usize::MAX {
            return Err(job_error(key, "invalid packed batch grid"));
        }
        let capacity = bounds::capacity(self.mode, snapshot, chunks, &self.classes);
        let next = work_bytes(chunks.len(), packed_words, capacity)
            + if self.precise {
                chunks.len() as u64 * META_BYTES
            } else {
                0
            };
        checked_work_bytes(next, 0).map_err(|error| job_error(key, error.0))?;
        Ok((
            Recipe {
                tiles: &[],
                key,
                snapshot,
                chunks,
                packed_words,
                capacity,
            },
            next,
        ))
    }

    fn enqueue_wave(
        &mut self,
        ctx: &mut BuildContext<'_>,
        build: &mut Build,
        recipes: &[Recipe<'_>],
        work_bytes: u64,
    ) -> Result<(), CompiledSceneError> {
        if let Some((_, ticket)) = &mut self.isolated {
            if !ticket.try_complete()
                && !(self.wave_depth == 2 && (poll(ctx)? || ticket.try_complete()))
            {
                wait_for(ctx, |device, deadline| ticket.wait(device, deadline))?;
            }
            self.isolated = None;
        }
        let mut may_poll = self.wave_depth == 2;
        let (slots, background) = self.stream_reservation();
        if build.waves.len() + slots == self.wave_depth {
            ctx.stats.wave_capacity_backoffs += 1;
            self.consume_front(ctx, build, &mut may_poll)?;
        }
        self.reap_completed_compacts();
        let mut in_flight = background + reserved_work(&build.waves, &self.compacts);
        if !fits_work(work_bytes, in_flight) {
            ctx.stats.work_budget_backoffs += 1;
            while !fits_work(work_bytes, in_flight) {
                // 只让出最早可推进的提交，不因更晚的 compact 栅栏而多等整串工作。
                match oldest_work(&build.waves, &self.compacts) {
                    Some(WorkKind::Compile) => self.consume_front(ctx, build, &mut may_poll)?,
                    Some(WorkKind::Compact) if std::mem::take(&mut may_poll) => {
                        self.poll_compacts(ctx)?;
                    }
                    Some(WorkKind::Compact) => {
                        let compact = self.compacts.front_mut().unwrap();
                        wait_for(ctx, |device, deadline| {
                            compact.ticket.wait(device, deadline)
                        })?;
                        self.compacts.pop_front();
                    }
                    None => unreachable!("a valid wave always fits by itself"),
                }
                in_flight = background + reserved_work(&build.waves, &self.compacts);
            }
        }
        self.submit_wave(ctx, build, recipes, work_bytes, in_flight)?;
        if self.wave_depth == 1 {
            self.consume_front(ctx, build, &mut false)?;
        }
        Ok(())
    }

    fn submit_wave(
        &mut self,
        ctx: &mut BuildContext<'_>,
        build: &mut Build,
        recipes: &[Recipe<'_>],
        work_bytes: u64,
        in_flight: u64,
    ) -> Result<(), CompiledSceneError> {
        let peak = checked_work_bytes(work_bytes, in_flight)?;
        ctx.stats.peak_work_bytes = ctx.stats.peak_work_bytes.max(peak);
        ctx.stats.last_compile_peak_work_bytes = ctx.stats.last_compile_peak_work_bytes.max(peak);

        let now = Instant::now();
        let pack_before = ctx.stats.cpu_pack_ns;
        ctx.stats.cpu_upload_encode_calls += 1;
        let encoded = self.encode_wave(ctx, recipes, false);
        let pack_ns = ctx.stats.cpu_pack_ns - pack_before;
        ctx.stats.cpu_upload_encode_ns += elapsed_ns(now).saturating_sub(pack_ns);
        let EncodedWave {
            mut commands,
            gpu,
            staging,
            jobs,
            chunks,
            uploaded,
            packed_payload_bytes,
        } = encoded?;
        gpu.seal(&mut commands);
        let batches = jobs.len();
        let metadata = submit(
            ctx,
            commands.finish(),
            "GPU compiler wave submission rejected",
            |_, index| {
                MetadataTicket::new(
                    staging,
                    index,
                    batches + if self.precise { chunks as usize } else { 0 },
                )
            },
        )?;
        build
            .waves
            .push_back(self.record_submission(work_bytes, SubmittedWave { jobs, metadata }));
        let high_water =
            build.waves.len() + self.stream_reservation().0 + usize::from(self.gate_work != 0);
        self.count_wave(
            ctx.stats,
            high_water as u64,
            batches,
            chunks,
            uploaded,
            packed_payload_bytes,
        );
        Ok(())
    }

    fn count_wave(
        &self,
        stats: &mut SceneStats,
        high_water: u64,
        batches: usize,
        chunks: u64,
        uploaded: u64,
        packed_payload_bytes: u64,
    ) {
        stats.peak_compile_waves_in_flight = stats.peak_compile_waves_in_flight.max(high_water);
        stats.last_compile_peak_waves_in_flight =
            stats.last_compile_peak_waves_in_flight.max(high_water);
        let batches = batches as u64;
        let gathers = if self.input.is_packed() { batches } else { 0 };
        stats.compile_waves += 1;
        stats.compile_batches += batches;
        stats.dispatches += gathers + 3 * batches;
        stats.gather_dispatches += gathers;
        stats.compiled_chunks += chunks;
        stats.input_bytes += uploaded;
        stats.packed_payload_bytes += packed_payload_bytes;
    }

    fn encode_wave(
        &mut self,
        ctx: &mut BuildContext<'_>,
        recipes: &[Recipe<'_>],
        gated: bool,
    ) -> Result<EncodedWave, CompiledSceneError> {
        bootstarp_render::profile_zone!("Compile.EncodeWave");
        bootstarp_render::profile_plot!("Compile batches / wave", recipes.len());
        // Packed 已由 max_words 验证所有键的坐标极值。
        #[cfg(any(test, feature = "benchmarks"))]
        if !self.input.is_packed() {
            for recipe in recipes {
                for &chunk in recipe.chunks {
                    Draw::chunk_origin(chunk.to_array())
                        .map_err(|error| job_error(recipe.key, error))?;
                }
            }
        }

        // Emit is the last reader on this queue. Compact still owns each batch's outputs.
        let largest = recipes.iter().map(Recipe::len).max().unwrap();
        let (mesh, gathered) =
            if let Some(saved) = self.edit_scratch.take().filter(|s| s.chunks == largest) {
                (saved.mesh, Some(saved.halo))
            } else {
                let mesh = ctx
                    .compiler
                    .scratch(largest as u32)
                    .map_err(|e| CompiledSceneError::new(e.to_string()))?;
                let halo = self.input.is_packed().then(|| {
                    buffer(
                        ctx.device,
                        "GPU scene wave halo",
                        largest as u64 * HALO_WORDS as u64 * WORD_BYTES,
                        U::STORAGE,
                    )
                });
                (mesh, halo)
            };
        let indexed = self.precise && !gated;
        let extra = if indexed {
            recipes.iter().map(Recipe::len).sum()
        } else {
            0
        };
        let staging = buffer(
            ctx.device,
            "GPU scene batch tails",
            (recipes.len() + extra) as u64 * META_BYTES,
            U::COPY_DST
                | if gated {
                    U::STORAGE | U::COPY_SRC
                } else {
                    U::MAP_READ
                },
        );
        let mut compile = encoder(ctx.device, "GPU scene compile wave");
        self.profile.collect(&mut compile);
        let mut gpu = self.profile.begin(ctx.device, ctx.queue, "Voxel compute");
        let mut pending = Vec::with_capacity(recipes.len());
        let mut uploaded = 0;
        let mut packed_payload_bytes = 0;
        let mut chunks = 0;
        for (index, recipe) in recipes.iter().enumerate() {
            let n = recipe.len() as u32;
            let now = Instant::now();
            ctx.stats.cpu_pack_calls += 1;
            let refill = {
                bootstarp_render::profile_zone!("Compile.Pack");
                self.input.refill(recipe, &self.classes)
            };
            ctx.stats.cpu_pack_ns += elapsed_ns(now);
            refill.map_err(|error| job_error(recipe.key, error.0))?;
            let InputBuffers {
                halo,
                origins,
                input_bytes,
                payload_bytes,
            } = self
                .input
                .encode(
                    ctx.device,
                    &mut compile,
                    recipe,
                    self.max_binding,
                    &mut gpu,
                    gathered.as_ref(),
                )
                .map_err(|error| job_error(recipe.key, error.0))?;
            let directory = buffer(
                ctx.device,
                "GPU scene Chunk8 directory",
                (u64::from(n) + 1) * META_BYTES,
                U::STORAGE | U::COPY_SRC,
            );
            let capacity = recipe.capacity;
            let quads = buffer(
                ctx.device,
                "GPU scene compiler quads",
                output_bytes(capacity.quads),
                U::STORAGE,
            );
            let slopes = buffer(
                ctx.device,
                "GPU scene compiler slopes",
                output_bytes(capacity.slopes),
                U::STORAGE,
            );
            // 测试仅压低逻辑容量以触发真实 GPU 批故障；不改变缓冲预算与分配。
            #[cfg(test)]
            let capacity = if self.force_capacity_fault {
                Capacity {
                    quads: 0,
                    ..capacity
                }
            } else {
                capacity
            };
            ctx.compiler
                .encode_batch(
                    &mut compile,
                    n,
                    capacity,
                    MeshBuffers::new(&halo, &directory, &quads, &slopes),
                    gpu.pair(Pass::Mesh)
                        .map(|(query_set, count_begin_index, emit_end_index)| {
                            MeshTimestampWrites {
                                query_set,
                                count_begin_index,
                                emit_end_index,
                            }
                        }),
                    Some(&mesh),
                )
                .map_err(|error| job_error(recipe.key, error))?;
            compile.copy_buffer_to_buffer(
                &directory,
                u64::from(n) * META_BYTES,
                &staging,
                index as u64 * META_BYTES,
                META_BYTES,
            );
            if indexed {
                compile.copy_buffer_to_buffer(
                    &directory,
                    0,
                    &staging,
                    (recipes.len() as u64 + chunks) * META_BYTES,
                    u64::from(n) * META_BYTES,
                );
            }
            uploaded += input_bytes;
            packed_payload_bytes += payload_bytes;
            chunks += u64::from(n);
            pending.push(RawGeometry {
                keys: if !indexed {
                    Vec::new()
                } else if recipe.tiles.is_empty() {
                    recipe.chunks.iter().map(|&c| (recipe.key, c)).collect()
                } else {
                    recipe.tiles.iter().map(|&(k, _, c)| (k, c)).collect()
                },
                tiled: !recipe.tiles.is_empty(),
                key: recipe.key,
                origins,
                directory,
                quads,
                slopes,
                n,
                capacity,
            });
        }
        // Retain only pooled edits, never the much larger full-load working set.
        if let Some(halo) = gathered
            && recipes.iter().all(|r| !r.tiles.is_empty())
        {
            self.edit_scratch = Some(EditScratch {
                chunks: largest,
                mesh,
                halo,
            });
        }
        Ok(EncodedWave {
            commands: compile,
            gpu,
            staging,
            jobs: pending,
            chunks,
            uploaded,
            packed_payload_bytes,
        })
    }

    fn consume_front(
        &mut self,
        ctx: &mut BuildContext<'_>,
        build: &mut Build,
        may_poll: &mut bool,
    ) -> Result<(), CompiledSceneError> {
        ctx.stats.cpu_consume_compact_calls += 1;
        // 出错时票据仍留在 FIFO，供 isolate 保守选择最后一个未退休的提交。
        let metadata = &mut build.waves.front_mut().unwrap().ticket.metadata;
        let mut totals = try_read(ctx.stats, metadata)?;
        if totals.is_none() && std::mem::take(may_poll) {
            self.poll_compacts(ctx)?;
            totals = try_read(ctx.stats, metadata)?;
        }
        let totals = if let Some(totals) = totals {
            totals
        } else {
            wait_for(ctx, |device, deadline| metadata.wait(device, deadline))?;
            try_read(ctx.stats, metadata)?.ok_or_else(|| {
                CompiledSceneError::new("missing GPU batch metadata after compilation wait")
            })?
        };
        self.finish_wave(ctx, build, totals)
    }

    fn finish_wave(
        &mut self,
        ctx: &mut BuildContext<'_>,
        build: &mut Build,
        totals: Vec<ChunkMeta>,
    ) -> Result<(), CompiledSceneError> {
        let wave = build.waves.pop_front().unwrap();
        // 如 A 编译 → B 编译 → A 紧凑化，消费 B 也还不能释放 A 紧凑化的输入。
        retire_through(&mut self.compacts, wave.order);
        let now = Instant::now();
        let compact = self.encode_compact(ctx, build, &wave.ticket.jobs, totals);
        ctx.stats.cpu_consume_compact_ns += elapsed_ns(now);
        if let Some(compact) = compact? {
            debug_assert!(compact.input_bytes <= wave.work_bytes);
            let ticket = submit(
                ctx,
                compact.commands,
                "GPU compact wave submission rejected",
                SubmissionTicket::after_submit,
            )?;
            let entry = self.record_submission(compact.input_bytes, ticket);
            self.compacts.push_back(entry);
            ctx.stats.compact_waves += 1;
            ctx.stats.dispatches += compact.dispatches;
        }
        Ok(())
    }

    fn encode_compact(
        &mut self,
        ctx: &mut BuildContext<'_>,
        build: &mut Build,
        jobs: &[RawGeometry],
        totals: Vec<ChunkMeta>,
    ) -> Result<Option<EncodedCompact>, CompiledSceneError> {
        bootstarp_render::profile_zone!("Compile.EncodeCompact");
        let mut base = ctx.stats.geometry_bytes;
        let mut next_bytes = base + build.geometry_bytes;
        for (job, &total) in jobs.iter().zip(&totals) {
            validate_tail(ctx.stats, job.key, job.capacity, total)?;
            let bytes = record_bytes(total);
            if bytes > self.max_binding {
                return Err(job_error(
                    job.key,
                    format!(
                        "{bytes} compact bytes exceed device binding limit {}",
                        self.max_binding
                    ),
                ));
            }
            next_bytes += bytes;
            if next_bytes > ctx.geometry_budget {
                return Err(job_error(
                    job.key,
                    format!(
                        "{next_bytes} resident plus candidate bytes exceed geometry budget {}",
                        ctx.geometry_budget
                    ),
                ));
            }
        }

        // 后台自身推进时已从 Workspace 取出，故此处只有前台能抢占。
        // 整波通过元数据校验且单独可装入后，才允许释放未发布的后台候选。
        if next_bytes + self.stream_bytes() > ctx.geometry_budget {
            self.preempt_stream();
        }
        // The caller already discounted trim and gate reservations from admission.
        // Only charge the live allocations (not future copies) to the high water.
        base += self.stream_bytes() + self.trim_bytes() + ctx.stats.gate_geometry_bytes;
        let mut compact = None;
        let mut gpu = self.profile.begin(ctx.device, ctx.queue, "Voxel compute");
        let mut compact_dispatches = 0;
        let mut compact_input_bytes = 0;
        let mut directory = &totals[jobs.len()..];
        for (job, &total) in jobs.iter().zip(&totals) {
            count_output(
                ctx.stats,
                job.n,
                total,
                job.quads.size() + job.slopes.size(),
            );
            let bytes = record_bytes(total);
            let records = (bytes != 0).then(|| {
                buffer(
                    ctx.device,
                    "GPU scene compact draw records",
                    bytes,
                    if self.precise {
                        U::STORAGE | U::COPY_SRC
                    } else {
                        U::STORAGE
                    },
                )
            });
            if self.precise {
                let (meta, rest) = directory.split_at(job.n as usize);
                directory = rest;
                patch::index(&mut build.candidate, job, meta, total, records.as_ref())?;
            } else {
                let page = build.candidate.entry(job.key).or_default();
                page.chunks += job.n as usize;
                page.quads += u64::from(total.quads);
                page.slopes += u64::from(total.slopes);
                page.bytes += bytes;
            }
            if bytes == 0 {
                continue;
            }
            let records = records.unwrap();
            build.geometry_bytes += records.size();
            ctx.stats.peak_geometry_bytes = ctx
                .stats
                .peak_geometry_bytes
                .max(base + build.geometry_bytes);
            let bindings = CompactBuffers {
                origins: job.origins.as_entire_buffer_binding(),
                directory: job.directory.as_entire_buffer_binding(),
                quads: job.quads.as_entire_buffer_binding(),
                slopes: job.slopes.as_entire_buffer_binding(),
                records: records.as_entire_buffer_binding(),
            };
            ctx.draw
                .compact_records(
                    compact.get_or_insert_with(|| encoder(ctx.device, "GPU scene compact wave")),
                    job.n,
                    total,
                    bindings,
                    false,
                    gpu.compute(Pass::Compact),
                )
                .map_err(|error| job_error(job.key, error))?;
            if !job.tiled {
                build.candidate.get_mut(&job.key).unwrap().batches.push(
                    ctx.draw
                        .bind_batch(records.as_entire_buffer_binding(), total)
                        .map_err(|error| job_error(job.key, error))?,
                );
            }
            compact_dispatches += 1;
            compact_input_bytes += job.origins.size()
                + job.directory.size()
                + job.quads.size()
                + job.slopes.size()
                + PARAM_BYTES;
        }
        Ok(compact.map(|mut commands| EncodedCompact {
            commands: {
                self.profile.collect(&mut commands);
                gpu.seal(&mut commands);
                commands.finish()
            },
            dispatches: compact_dispatches,
            input_bytes: compact_input_bytes,
        }))
    }

    fn record_submission<T>(&mut self, work_bytes: u64, ticket: T) -> InFlight<T> {
        self.last_submission += 1;
        InFlight {
            order: self.last_submission,
            work_bytes,
            ticket,
        }
    }

    fn reap_completed_compacts(&mut self) {
        if let Some(done) = self
            .compacts
            .iter()
            .rev()
            .find(|entry| entry.ticket.try_complete())
            .map(|entry| entry.order)
        {
            retire_through(&mut self.compacts, done);
        }
    }

    fn poll_compacts(&mut self, ctx: &mut BuildContext<'_>) -> Result<(), CompiledSceneError> {
        if poll(ctx)? {
            // QueueEmpty 覆盖调用前已提交的全部 compact；不释放仍供审批使用的编译输出。
            self.compacts.clear();
        } else {
            self.reap_completed_compacts();
        }
        Ok(())
    }

    fn poll_isolation(&mut self, ctx: &mut BuildContext<'_>) -> Result<bool, CompiledSceneError> {
        let Some((_, ticket)) = &mut self.isolated else {
            return Ok(true);
        };
        ticket.track(ctx.queue);
        if !ticket.try_complete() && !poll(ctx)? && !ticket.try_complete() {
            return Ok(false);
        }
        self.isolated = None;
        Ok(true)
    }

    fn isolate(&mut self, waves: VecDeque<InFlight<SubmittedWave>>) {
        let mut last = self
            .compacts
            .pop_back()
            .map(|entry| (entry.order, entry.ticket));
        self.compacts.clear();
        for wave in waves {
            // 取消每张票据的映射；即使不采用这张栅栏，也不能留下活跃映射。
            if let Some(ticket) = wave.ticket.metadata.discard()
                && last.as_ref().is_none_or(|(order, _)| *order < wave.order)
            {
                last = Some((wave.order, ticket));
            }
        }
        if let Some((order, ticket)) = last
            && self.isolated.as_ref().is_none_or(|(old, _)| *old < order)
        {
            self.isolated = Some((order, ticket));
        }
    }
}

struct EncodedWave {
    commands: wgpu::CommandEncoder,
    gpu: GpuBatch,
    staging: wgpu::Buffer,
    jobs: Vec<RawGeometry>,
    chunks: u64,
    uploaded: u64,
    packed_payload_bytes: u64,
}

struct SubmittedWave {
    jobs: Vec<RawGeometry>,
    metadata: MetadataTicket,
}

struct EncodedCompact {
    commands: wgpu::CommandBuffer,
    dispatches: u64,
    input_bytes: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum WorkKind {
    Compile,
    Compact,
}

fn oldest_work<T, U>(
    waves: &VecDeque<InFlight<T>>,
    compacts: &VecDeque<InFlight<U>>,
) -> Option<WorkKind> {
    match (waves.front(), compacts.front()) {
        (Some(wave), Some(compact)) if wave.order < compact.order => Some(WorkKind::Compile),
        (_, Some(_)) => Some(WorkKind::Compact),
        (Some(_), None) => Some(WorkKind::Compile),
        (None, None) => None,
    }
}

fn reserved_work<T, U>(waves: &VecDeque<InFlight<T>>, compacts: &VecDeque<InFlight<U>>) -> u64 {
    waves.iter().map(|entry| entry.work_bytes).sum::<u64>()
        + compacts.iter().map(|entry| entry.work_bytes).sum::<u64>()
}

fn retire_through<T>(compacts: &mut VecDeque<InFlight<T>>, completed: u64) {
    while compacts
        .front()
        .is_some_and(|entry| entry.order <= completed)
    {
        compacts.pop_front();
    }
}

struct Recipe<'a> {
    tiles: &'a [(JobKey, &'a ModelVersion, I3)],
    key: JobKey,
    snapshot: &'a ModelVersion,
    chunks: &'a [I3],
    /// 工作区预留上界，不是上传计数使用的实际字数。
    packed_words: usize,
    capacity: Capacity,
}

enum BatchInput {
    #[cfg(any(test, feature = "benchmarks"))]
    Raw(input::raw::RawBatch),
    Packed {
        batch: PackedBatch,
        gather: Gather,
    },
}

struct InputBuffers {
    halo: wgpu::Buffer,
    origins: wgpu::Buffer,
    input_bytes: u64,
    payload_bytes: u64,
}

impl BatchInput {
    fn new(device: &wgpu::Device, mode: InputMode) -> Result<Self, CompiledSceneError> {
        Ok(match mode {
            #[cfg(any(test, feature = "benchmarks"))]
            InputMode::Raw => Self::Raw(Default::default()),
            InputMode::Packed => Self::Packed {
                batch: PackedBatch::default(),
                gather: Gather::new(device)?,
            },
        })
    }

    fn is_packed(&self) -> bool {
        matches!(self, Self::Packed { .. })
    }

    fn refill(
        &mut self,
        recipe: &Recipe<'_>,
        classes: &[RenderClass; 256],
    ) -> Result<(), CompiledSceneError> {
        match self {
            #[cfg(any(test, feature = "benchmarks"))]
            Self::Raw(batch) => {
                batch.refill(recipe.snapshot, recipe.chunks, classes);
                Ok(())
            }
            Self::Packed { batch, .. } if !recipe.tiles.is_empty() => batch.tiled(
                recipe.tiles.iter().map(|&(_, s, c)| (s, c)),
                recipe.len(),
                classes,
            ),
            Self::Packed { batch, .. } => batch.refill(recipe.snapshot, recipe.chunks, classes),
        }
    }

    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        recipe: &Recipe<'_>,
        max_binding: u64,
        gpu: &mut GpuBatch,
        gathered: Option<&wgpu::Buffer>,
    ) -> Result<InputBuffers, CompiledSceneError> {
        let n = recipe.len();
        match self {
            #[cfg(any(test, feature = "benchmarks"))]
            Self::Raw(batch) => {
                if batch.halo.len() != n * HALO_WORDS || batch.origins.len() != n {
                    return Err(CompiledSceneError::new("missing raw halo/origin records"));
                }
                let halo = upload(device, "GPU scene raw halo", &batch.halo);
                let origins = upload(device, "GPU scene Node16 origins", &batch.origins);
                Ok(InputBuffers {
                    input_bytes: halo.size() + origins.size(),
                    payload_bytes: 0,
                    halo,
                    origins,
                })
            }
            Self::Packed { batch, gather } => {
                if batch.words.is_empty()
                    || batch.words.len() > recipe.packed_words
                    || batch.origins.len() != n
                {
                    return Err(CompiledSceneError::new(
                        "invalid packed words/origin length",
                    ));
                }
                let packed_bytes = batch.words.len() as u64 * WORD_BYTES;
                if packed_bytes > max_binding {
                    return Err(CompiledSceneError::new(format!(
                        "{packed_bytes} packed bytes exceed device binding limit {max_binding}"
                    )));
                }
                let words = upload(device, "GPU scene packed Brick4", &batch.words);
                let origins = upload(device, "GPU scene Node16 origins and tags", &batch.origins);
                let halo = gathered.expect("packed wave has a gather target");
                // 同一命令流直接把 Gather 的输出交给 Compiler，不引入中间读回。
                gather.encode(
                    encoder,
                    n as u32,
                    &words,
                    &origins,
                    halo,
                    gpu.compute(Pass::Gather),
                )?;
                Ok(InputBuffers {
                    input_bytes: words.size() + origins.size(),
                    payload_bytes: batch.payload_bytes(),
                    halo: halo.clone(),
                    origins,
                })
            }
        }
    }
}

struct RawGeometry {
    keys: Vec<(JobKey, I3)>,
    tiled: bool,
    key: JobKey,
    origins: wgpu::Buffer,
    directory: wgpu::Buffer,
    quads: wgpu::Buffer,
    slopes: wgpu::Buffer,
    n: u32,
    capacity: Capacity,
}

fn validate_tail(
    stats: &mut SceneStats,
    key: JobKey,
    capacity: Capacity,
    total: ChunkMeta,
) -> Result<(), CompiledSceneError> {
    if total.faults != 0 {
        stats.last_gpu_faults = total.faults;
        return Err(job_error(
            key,
            format!(
                "compiler fault {:#x}; quads {}, slopes {}",
                total.faults, total.quads, total.slopes
            ),
        ));
    }
    if total.quad_base != 0
        || total.slope_base != 0
        || total.quads > capacity.quads
        || total.slopes > capacity.slopes
    {
        return Err(job_error(key, "invalid GPU batch metadata"));
    }
    Ok(())
}

fn count_output(stats: &mut SceneStats, n: u32, total: ChunkMeta, reserved: u64) {
    let out = &mut stats.output;
    let count = total.quads + total.slopes;
    let bin = [0, n, 8 * n, 64 * n].partition_point(|&limit| limit < count);
    out.batches += 1;
    out.empty_batches += u64::from(count == 0);
    out.density_bins[bin] += 1;
    out.quads += u64::from(total.quads);
    out.slopes += u64::from(total.slopes);
    out.max_batch_primitives = out.max_batch_primitives.max(count);
    out.reserved_bytes += reserved;
}

fn record_bytes(total: ChunkMeta) -> u64 {
    (u64::from(total.quads) + u64::from(total.slopes)) * RECORD_BYTES
}

// WGSL 两条流均为必绑的 storage array，逻辑容量为零时仍要提供一个字。
fn output_bytes(words: u32) -> u64 {
    u64::from(words.max(1)) * WORD_BYTES
}

fn work_bytes(chunks: usize, packed_words: usize, capacity: Capacity) -> u64 {
    // Packed 仍要为 GPU 写出的 halo 预留全部原工作区，外加最坏情况的上传字。
    let base = chunks as u64
        * (HALO_WORDS as u64 * WORD_BYTES
            + ORIGIN_BYTES
            + META_BYTES
            + LANE_PREFIX_BYTES
            + u64::from(MAX_QUADS) * WORD_BYTES)
        + output_bytes(capacity.quads)
        + output_bytes(capacity.slopes)
        + 2 * META_BYTES
        + 2 * PARAM_BYTES;
    base.saturating_add((packed_words as u64).saturating_mul(WORD_BYTES))
}

fn checked_work_bytes(wave: u64, in_flight: u64) -> Result<u64, CompiledSceneError> {
    if wave > WAVE_BYTES {
        return Err(CompiledSceneError::new(format!(
            "{wave} work bytes exceed wave budget {WAVE_BYTES}"
        )));
    }
    let total = wave.saturating_add(in_flight);
    if total >= WORK_IN_FLIGHT_BYTES {
        return Err(CompiledSceneError::new(format!(
            "{total} wave plus in-flight bytes reach or exceed work budget {WORK_IN_FLIGHT_BYTES}"
        )));
    }
    Ok(total)
}

fn fits_work(wave: u64, in_flight: u64) -> bool {
    wave.saturating_add(in_flight) < WORK_IN_FLIGHT_BYTES
}

fn job_error(key: JobKey, message: impl std::fmt::Display) -> CompiledSceneError {
    CompiledSceneError::new(format!("entity {} page {:?}: {message}", key.0, key.1))
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: U) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn upload<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: U::STORAGE,
    })
}

fn encoder(device: &wgpu::Device, label: &str) -> wgpu::CommandEncoder {
    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn submit<T>(
    ctx: &mut BuildContext<'_>,
    commands: wgpu::CommandBuffer,
    rejected: &'static str,
    arm: impl FnOnce(&wgpu::Queue, wgpu::SubmissionIndex) -> T,
) -> Result<T, CompiledSceneError> {
    ctx.stats.cpu_submit_calls += 1;
    bootstarp_render::profile_zone!("Compile.Submit");
    let now = Instant::now();
    let result = ctx
        .queue
        .submit([commands])
        .map(|index| arm(ctx.queue, index));
    ctx.stats.cpu_submit_ns += elapsed_ns(now);
    result.ok_or_else(|| CompiledSceneError::new(rejected))
}

fn poll(ctx: &mut BuildContext<'_>) -> Result<bool, CompiledSceneError> {
    ctx.stats.compile_polls += 1;
    let now = Instant::now();
    let result = ticket::pump(ctx.device);
    ctx.stats.cpu_poll_ns += elapsed_ns(now);
    result
}

fn wait_for(
    ctx: &mut BuildContext<'_>,
    wait: impl FnOnce(&wgpu::Device, Instant) -> Result<(), CompiledSceneError>,
) -> Result<(), CompiledSceneError> {
    ctx.stats.compile_waits += 1;
    bootstarp_render::profile_zone!("Compile.Wait");
    let now = Instant::now();
    let result = wait(ctx.device, now + WAIT);
    ctx.stats.cpu_wait_ns += elapsed_ns(now);
    result
}

fn try_read(
    stats: &mut SceneStats,
    metadata: &mut MetadataTicket,
) -> Result<Option<Vec<ChunkMeta>>, CompiledSceneError> {
    let now = Instant::now();
    let result = metadata.try_take();
    stats.cpu_consume_compact_ns += elapsed_ns(now);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_capacity_keeps_both_minimum_bindings_and_full_scratch() {
        let storage = work_bytes(1, 0, Capacity::default());
        assert_eq!(storage, 4004 + 16 + 3 * 32 + 256 + 3072 * 4 + 2 * 16 + 8);
        assert_eq!(
            storage,
            work_bytes(
                1,
                0,
                Capacity {
                    quads: 1,
                    slopes: 1
                }
            )
        );
    }

    #[test]
    fn packed_wave_budget_covers_full_batch_and_sparse_extremes() {
        let mut chunks: Vec<_> = (0..MAX_BATCH_CHUNKS as i32)
            .map(|i| I3::new(i & 15, (i >> 4) & 15, i >> 8))
            .collect();
        let opposite_corner = I3::new(15, 15, 7);
        chunks[MAX_BATCH_CHUNKS - 1] = opposite_corner;
        let bricks = 34 * 34 * 18;
        let words = packed::max_words(&chunks);
        assert_eq!(words, 260 + 33 * bricks);
        let full = bounds::worst_case(MAX_BATCH_CHUNKS as u32);
        assert_eq!(work_bytes(MAX_BATCH_CHUNKS, 0, full), 63_131_744);
        let bytes = work_bytes(MAX_BATCH_CHUNKS, words, full);
        assert_eq!(bytes, 65_879_440);
        assert!(checked_work_bytes(bytes, 0).is_ok());

        // 稀疏批仍需按包围盒预留目录，但混合载荷最多只为实际访问的砖预留。
        let one = packed::max_words(&[I3::ZERO]);
        assert_eq!(one, 260 + 64 + 64 * 32);
        let far = packed::max_words(&[I3::ZERO, opposite_corner]);
        assert_eq!(far, 260 + bricks + 2 * 64 * 32);
    }

    #[test]
    fn wave_budget_and_in_flight_limits_have_distinct_boundaries() {
        assert_eq!(checked_work_bytes(WAVE_BYTES, 0).unwrap(), WAVE_BYTES);
        assert!(checked_work_bytes(WAVE_BYTES + 1, 0).is_err());
        assert_eq!(
            checked_work_bytes(WAVE_BYTES, WAVE_BYTES - 1).unwrap(),
            WORK_IN_FLIGHT_BYTES - 1
        );
        assert!(checked_work_bytes(WAVE_BYTES, WAVE_BYTES).is_err());
        assert!(checked_work_bytes(WAVE_BYTES, u64::MAX).is_err());
    }

    #[test]
    fn full_waves_defer_on_compact_budget_until_the_right_submission_retires() {
        fn submitted(order: u64, work_bytes: u64) -> InFlight<()> {
            InFlight {
                order,
                work_bytes,
                ticket: (),
            }
        }

        // Packed 满宏页波和实际紧凑化输入（完整目录和最大图元缓冲仍在使用）。
        let wave = 65_879_440;
        let compact = work_bytes(
            MAX_BATCH_CHUNKS,
            0,
            bounds::worst_case(MAX_BATCH_CHUNKS as u32),
        ) - MAX_BATCH_CHUNKS as u64
            * (HALO_WORDS as u64 * WORD_BYTES
                + LANE_PREFIX_BYTES
                + u64::from(MAX_QUADS) * WORD_BYTES)
            - META_BYTES
            - PARAM_BYTES;
        assert_eq!(compact, 46_186_544);

        let mut waves = VecDeque::from([submitted(1, wave), submitted(2, wave)]);
        let mut compacts = VecDeque::new();
        assert_eq!(reserved_work(&waves, &compacts), 131_758_880);
        assert!(fits_work(0, reserved_work(&waves, &compacts)));

        // A、B 编译先提交；然后消费 A 并提交 compact A。
        assert_eq!(waves.pop_front().unwrap().order, 1);
        compacts.push_back(submitted(3, compact));
        assert!(!fits_work(wave, reserved_work(&waves, &compacts)));
        assert_eq!(oldest_work(&waves, &compacts), Some(WorkKind::Compile));

        // B 编译回执不能退休随后才提交的 compact A。
        retire_through(&mut compacts, waves.pop_front().unwrap().order);
        assert_eq!(compacts.front().unwrap().order, 3);
        compacts.push_back(submitted(4, compact));
        assert_eq!(reserved_work(&waves, &compacts), 92_373_088);
        assert!(!fits_work(wave, reserved_work(&waves, &compacts)));
        assert_eq!(oldest_work(&waves, &compacts), Some(WorkKind::Compact));

        // 只等待 compact A 就能提交 C；随后等待 compact B，无需抢先消费 C，即可提交 D。
        retire_through(&mut compacts, 3);
        assert!(fits_work(wave, reserved_work(&waves, &compacts)));
        waves.push_back(submitted(5, wave));
        assert!(!fits_work(wave, reserved_work(&waves, &compacts)));
        assert_eq!(oldest_work(&waves, &compacts), Some(WorkKind::Compact));
        retire_through(&mut compacts, 4);
        assert!(fits_work(wave, reserved_work(&waves, &compacts)));
        waves.push_back(submitted(6, wave));
        assert_eq!(reserved_work(&waves, &compacts), 131_758_880);
    }
}

use super::super::Targets;
use super::*;
use std::sync::Arc;
use voxel::VoxelModel;

/// 可在任务池生成的不可变整实体或预备编辑计划。只索引源块，不生成表面。
pub struct StreamPlan {
    pub(in super::super) layout: Option<Vec<(DrawPageKey, Vec<I3>)>>,
    pub(in super::super) source: Arc<ModelVersion>,
    pub(in super::super) predecessor: Option<(u64, Arc<ModelVersion>)>,
    pub(in super::super) removed: Vec<DrawPageKey>,
    pages: Vec<(DrawPageKey, Vec<I3>)>,
}

impl StreamPlan {
    pub fn new(model: &VoxelModel) -> Self {
        let source = model.snapshot();
        let pages = plan(&source, None)
            .into_iter()
            .map(|(key, page)| (key, page.chunks))
            .collect();
        Self {
            layout: None,
            source,
            pages,
            predecessor: None,
            removed: Vec::new(),
        }
    }

    /// Only the exact CPU successor authorizes publication. A same-numbered
    /// sibling or a different entity cannot consume this incremental plan.
    pub fn for_edit(
        id: bootstarp_render::scene::LogicalEntityId,
        edit: &voxel::model::PreparedEdit,
    ) -> Self {
        let source = edit.candidate().clone();
        let mut pages = Vec::new();
        let mut removed = Vec::new();
        for (key, page) in plan(&source, Some(input::journal_pages(&source))) {
            if page.chunks.is_empty() {
                removed.push(key);
            } else {
                pages.push((key, page.chunks));
            }
        }
        Self {
            layout: None,
            source,
            pages,
            removed,
            predecessor: Some((id.0, edit.base().clone())),
        }
    }

    pub fn for_precise_edit(
        id: bootstarp_render::scene::LogicalEntityId,
        edit: &voxel::model::PreparedEdit,
    ) -> Self {
        let source = edit.candidate().clone();
        let mut pages = Vec::new();
        let mut removed = Vec::new();
        let mut layout = Vec::new();
        for (key, page) in patch_plan(edit.base(), &source) {
            let all = page.layout.unwrap();
            if all.is_empty() {
                removed.push(key);
            } else {
                layout.push((key, all));
            }
            if !page.chunks.is_empty() {
                pages.push((key, page.chunks));
            }
        }
        Self {
            source,
            pages,
            removed,
            layout: Some(layout),
            predecessor: Some((id.0, edit.base().clone())),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    page: usize,
    chunk: usize,
}

struct Progress {
    precise: bool,
    source: Arc<ModelVersion>,
    incremental: bool,
    withdrawn: bool,
    ready: bool,
    verified: Cursor,
    submitted: Cursor,
}

impl Progress {
    fn matches(&self, plan: &StreamPlan) -> bool {
        !self.withdrawn
            && self.precise == plan.layout.is_some()
            && self.incremental == plan.predecessor.is_some()
            && Arc::ptr_eq(&self.source, &plan.source)
    }
}

#[derive(Default)]
pub(super) struct Stream {
    entries: BTreeMap<u64, Progress>,
    build: Build,
}

fn admits_batch(used: u64, next: u64, yield_to_edit: bool) -> bool {
    // One indivisible batch must progress, but always reserve a full wave for the foreground.
    used + next < WAVE_BYTES && (!yield_to_edit || used == 0 || used + next <= WAVE_BYTES / 4)
}

#[test]
fn edit_yields_only_whole_batches_and_preserves_the_hard_limit() {
    let step = WAVE_BYTES / 4;
    assert!(admits_batch(0, step + 1, true));
    assert!(admits_batch(1, step - 1, true));
    assert!(!admits_batch(step, 1, true));
    assert!(admits_batch(step, 1, false));
    assert!(!admits_batch(0, WAVE_BYTES, true));
    assert!(!admits_batch(step, WAVE_BYTES - step, false));
}

type Completed = BTreeMap<u64, BTreeMap<DrawPageKey, ResidentPage>>;

// Deadline-ordered prefixes: later work must not dilute earlier demand.
// Only limit the number of recipes. Byte and in-flight admission remain strict.
fn paced_limit(prefixes: impl Iterator<Item = (u64, u64)>) -> usize {
    const RECEIPT_SLACK: u64 = 8;
    prefixes
        .map(|(batches, left)| batches.div_ceil(left.saturating_sub(RECEIPT_SLACK).max(1)))
        .max()
        .unwrap_or(0)
        .clamp(8, MAX_WAVE_BATCHES as u64) as usize
}

#[test]
fn pace_respects_urgent_prefix_and_hard_capacity() {
    assert_eq!(paced_limit([(200, 30)].into_iter()), 10);
    assert_eq!(paced_limit([(30, 10), (200, 60)].into_iter()), 15);
    assert_eq!(paced_limit([(50, 0)].into_iter()), 32);
    assert_eq!(paced_limit([(1, 60)].into_iter()), 8);
}

impl Workspace {
    pub(in super::super) fn retain_stream(&mut self, targets: &Targets<'_>) {
        let Some(stream) = &mut self.stream else {
            return;
        };
        for (id, entry) in &mut stream.entries {
            if !targets.get(id).is_some_and(|t| entry.matches(t.plan)) {
                entry.withdrawn = true;
                entry.ready = false;
            }
        }
        if stream.entries.values().all(|e| e.withdrawn) {
            let old = self.stream.take().unwrap();
            self.isolate(old.build.waves);
        }
    }

    pub(in super::super) fn stream_bytes(&self) -> u64 {
        self.stream.as_ref().map_or(0, |s| s.build.geometry_bytes)
    }

    pub(in super::super) fn stream_ready(&self, id: Option<u64>) -> bool {
        self.stream.as_ref().is_some_and(|s| match id {
            Some(id) => s.entries.get(&id).is_some_and(|e| e.ready),
            None => s.entries.values().any(|e| e.ready),
        })
    }

    pub(super) fn stream_reservation(&self) -> (usize, u64) {
        self.stream
            .as_ref()
            .and_then(|s| s.build.waves.front())
            .map_or((0, 0), |w| (1, w.work_bytes))
    }

    // 单槽前台准入：能读则先验收，避免连续编辑重复撤回同一波。仍未就绪时
    // 让出编译槽，保留已完成页，退役前仍占工作额度。此处绝不提交下一波。
    pub(in super::super) fn yield_slot(
        &mut self,
        mut ctx: BuildContext<'_>,
    ) -> Result<(), CompiledSceneError> {
        if self.wave_depth != 1 || self.stream.is_none() {
            return Ok(());
        }
        let mut stream = self.stream.take().unwrap();
        if let Err(error) = self.poll_stream(&mut ctx, &mut stream) {
            self.isolate(stream.build.waves);
            return Err(error);
        }
        if let Some(wave) = stream.build.waves.pop_front()
            && let Some(mut ticket) = wave.ticket.metadata.discard()
        {
            ticket.track(ctx.queue);
            let i = self.compacts.partition_point(|c| c.order < wave.order);
            self.compacts.insert(
                i,
                InFlight {
                    order: wave.order,
                    work_bytes: wave.work_bytes,
                    ticket,
                },
            );
        }
        for entry in stream.entries.values_mut() {
            entry.submitted = entry.verified;
        }
        self.stream = Some(stream);
        Ok(())
    }

    pub(super) fn preempt_stream(&mut self) {
        // 仅在读取了更晚提交的前台波后调用：被撤回的编译与紧凑化均已结束。
        if let Some(stream) = self.stream.take() {
            for wave in stream.build.waves {
                let _ = wave.ticket.metadata.discard();
            }
        }
    }

    pub(in super::super) fn advance(
        &mut self,
        mut ctx: BuildContext<'_>,
        targets: &Targets<'_>,
        entities: &BTreeMap<u64, super::super::ResidentEntity>,
        foreground: bool,
    ) -> Result<Completed, CompiledSceneError> {
        // 取出后，当前 build 的几何和临时字节不会作为另一事务的预留重复计入。
        let mut stream = self.stream.take().unwrap_or_default();
        let result = self.step(&mut ctx, &mut stream, targets, entities, foreground);
        if result.is_err() {
            self.isolate(stream.build.waves);
        } else if !stream.entries.is_empty() {
            self.stream = Some(stream);
        } else {
            debug_assert!(stream.build.waves.is_empty() && stream.build.candidate.is_empty());
        }
        result
    }

    fn poll_stream(
        &mut self,
        ctx: &mut BuildContext<'_>,
        stream: &mut Stream,
    ) -> Result<bool, CompiledSceneError> {
        if !self.poll_isolation(ctx)? {
            return Ok(false);
        }
        self.poll_compacts(ctx)?;
        let build = &mut stream.build;
        if let Some(wave) = build.waves.front_mut() {
            let Some(totals) = try_read(ctx.stats, &mut wave.ticket.metadata)? else {
                return Ok(false);
            };
            ctx.stats.cpu_consume_compact_calls += 1;
            self.finish_wave(ctx, build, totals)?;
            for entry in stream.entries.values_mut() {
                entry.verified = entry.submitted;
            }
        }
        Ok(true)
    }

    fn step(
        &mut self,
        ctx: &mut BuildContext<'_>,
        stream: &mut Stream,
        targets: &Targets<'_>,
        entities: &BTreeMap<u64, super::super::ResidentEntity>,
        foreground: bool,
    ) -> Result<Completed, CompiledSceneError> {
        let idle = self.poll_stream(ctx, stream)?;
        let build = &mut stream.build;
        // Do not reuse an (entity, page) key until the entire previous wave has
        // retired. A sibling snapshot can have the same revision and page keys.
        if idle {
            let old = stream.entries.len();
            stream.entries.retain(|_, e| !e.withdrawn);
            if old != stream.entries.len() {
                build.candidate.retain(|(id, _), p| {
                    let keep = stream.entries.contains_key(id);
                    if !keep {
                        build.geometry_bytes -= p.bytes;
                    }
                    keep
                });
            }
        }
        let mut completed = Completed::new();
        let mut pending = Vec::new();
        for (&id, t) in targets {
            let plan = t.plan;
            if !idle && !stream.entries.contains_key(&id) {
                continue;
            }
            let e = stream.entries.entry(id).or_insert_with(|| Progress {
                precise: plan.layout.is_some(),
                source: plan.source.clone(),
                incremental: plan.predecessor.is_some(),
                withdrawn: false,
                ready: false,
                verified: Cursor::default(),
                submitted: Cursor::default(),
            });
            if !e.matches(plan) {
                e.ready = false;
                continue;
            }
            if !e.ready && e.verified.page == plan.pages.len() {
                if let Some(layout) = &plan.layout {
                    self.splice(
                        ctx,
                        build,
                        entities,
                        layout.iter().map(|(key, c)| ((id, *key), c.as_slice())),
                    )?;
                }
                e.ready = true;
            }
            if !e.ready {
                if idle {
                    let remaining = if targets.len() > 1 {
                        plan.pages[e.verified.page..]
                            .iter()
                            .map(|(_, c)| c.len())
                            .sum::<usize>()
                            - e.verified.chunk
                    } else {
                        0
                    };
                    pending.push((t.deadline, std::cmp::Reverse(remaining), id));
                }
            } else if t.authorized {
                let mut pages = BTreeMap::new();
                for (key, chunks) in plan.layout.as_ref().unwrap_or(&plan.pages) {
                    let page = build
                        .candidate
                        .remove(&(id, *key))
                        .filter(|page| page.chunks == chunks.len())
                        .ok_or_else(|| job_error((id, *key), "incomplete stream page"))?;
                    build.geometry_bytes -= page.bytes;
                    ctx.geometry_budget -= page.bytes;
                    pages.insert(*key, page);
                }
                completed.insert(id, pages);
                stream.entries.remove(&id);
            }
        }
        if pending.is_empty() || (self.gate_work != 0 && self.wave_depth == 1) {
            return Ok(completed);
        }
        pending.sort_unstable();
        let yield_to_edit = foreground && targets[&pending[0].2].plan.predecessor.is_none();
        let limit = if targets[&pending[0].2].ticks_left.is_some() {
            let mut batches = 0;
            paced_limit(pending.iter().map(|&(_, _, id)| {
                let t = &targets[&id];
                let cursor = stream.entries[&id].verified;
                for (i, (_, chunks)) in t.plan.pages[cursor.page..].iter().enumerate() {
                    let start = if i == 0 { cursor.chunk } else { 0 };
                    batches += (chunks.len() - start).div_ceil(self.batch_chunks) as u64;
                }
                (batches, t.ticks_left.unwrap())
            }))
        } else {
            MAX_WAVE_BATCHES
        };
        let mut recipes = Vec::with_capacity(limit);
        let mut bytes = 0;
        let packed = matches!(self.input, BatchInput::Packed { .. });
        'wave: for (_, _, id) in pending {
            let plan = targets[&id].plan;
            let cursor = &mut stream.entries.get_mut(&id).unwrap().submitted;
            while let Some((key, chunks)) = plan.pages.get(cursor.page) {
                let end = (cursor.chunk + self.batch_chunks).min(chunks.len());
                let (recipe, next) =
                    self.recipe((id, *key), &plan.source, &chunks[cursor.chunk..end], packed)?;
                if !admits_batch(bytes, next, yield_to_edit) {
                    break 'wave;
                }
                bytes += next;
                recipes.push(recipe);
                cursor.chunk = end;
                if end == chunks.len() {
                    cursor.page += 1;
                    cursor.chunk = 0;
                }
                if recipes.len() == limit {
                    break 'wave;
                }
            }
        }
        if recipes.is_empty() {
            return Err(CompiledSceneError::new(
                "stream batch cannot reserve foreground slot",
            ));
        }
        let reserved = reserved_work(&build.waves, &self.compacts) + self.gate_work;
        if !fits_work(bytes, reserved) {
            ctx.stats.work_budget_backoffs += 1;
            for e in stream.entries.values_mut() {
                e.submitted = e.verified;
            }
            return Ok(completed);
        }
        self.submit_wave(ctx, build, &recipes, bytes, reserved)?;
        Ok(completed)
    }
}

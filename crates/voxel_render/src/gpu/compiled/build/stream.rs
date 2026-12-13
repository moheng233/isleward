use super::*;
use std::sync::Arc;
use voxel::VoxelModel;

/// 可在任务池生成的不可变整实体计划。只索引非空源块，不生成表面。
pub struct StreamPlan {
    pub(in super::super) source: Arc<ModelVersion>,
    pages: Vec<(DrawPageKey, Vec<I3>)>,
}

impl StreamPlan {
    pub fn new(model: &VoxelModel) -> Self {
        let source = model.snapshot();
        let pages = plan(&source, None)
            .into_iter()
            .map(|(key, page)| (key, page.chunks))
            .collect();
        Self { source, pages }
    }
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    page: usize,
    chunk: usize,
}

pub(super) struct Stream {
    id: u64,
    source: Arc<ModelVersion>,
    verified: Cursor,
    submitted: Cursor,
    build: Build,
}

impl Workspace {
    pub(in super::super) fn retain_stream(&mut self, request: Option<(u64, &StreamPlan)>) {
        if let Some(stream) = &self.stream
            && !request.is_some_and(|(id, plan)| {
                id == stream.id && Arc::ptr_eq(&plan.source, &stream.source)
            })
        {
            let old = self.stream.take().unwrap();
            self.isolate(old.build.waves);
        }
    }

    pub(in super::super) fn stream_bytes(&self) -> u64 {
        self.stream.as_ref().map_or(0, |s| s.build.geometry_bytes)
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
        id: u64,
        plan: &StreamPlan,
    ) -> Result<Option<BTreeMap<DrawPageKey, ResidentPage>>, CompiledSceneError> {
        // 取出后，当前 build 的几何和临时字节不会作为另一事务的预留重复计入。
        let mut stream = self.stream.take().unwrap_or_else(|| Stream {
            id,
            source: plan.source.clone(),
            verified: Cursor::default(),
            submitted: Cursor::default(),
            build: Build::default(),
        });
        match self.step(&mut ctx, &mut stream, plan) {
            Ok(false) => {
                self.stream = Some(stream);
                Ok(None)
            }
            Ok(true) => {
                let mut pages = BTreeMap::new();
                for (key, chunks) in &plan.pages {
                    let page = stream
                        .build
                        .candidate
                        .remove(&(id, *key))
                        .filter(|page| page.chunks == chunks.len())
                        .ok_or_else(|| job_error((id, *key), "incomplete stream page"))?;
                    pages.insert(*key, page);
                }
                debug_assert!(stream.build.candidate.is_empty());
                Ok(Some(pages))
            }
            Err(error) => {
                self.isolate(stream.build.waves);
                Err(error)
            }
        }
    }

    fn poll_stream(
        &mut self,
        ctx: &mut BuildContext<'_>,
        stream: &mut Stream,
    ) -> Result<bool, CompiledSceneError> {
        if let Some((_, ticket)) = &mut self.isolated {
            ticket.track(ctx.queue);
            if !ticket.try_complete() && !poll(ctx)? && !ticket.try_complete() {
                return Ok(false);
            }
            self.isolated = None;
        }
        self.poll_compacts(ctx)?;
        let build = &mut stream.build;
        if let Some(wave) = build.waves.front_mut() {
            let Some(totals) = try_read(ctx.stats, &mut wave.ticket.metadata)? else {
                return Ok(false);
            };
            ctx.stats.cpu_consume_compact_calls += 1;
            self.finish_wave(ctx, build, totals)?;
            stream.verified = stream.submitted;
        }
        Ok(true)
    }

    fn step(
        &mut self,
        ctx: &mut BuildContext<'_>,
        stream: &mut Stream,
        plan: &StreamPlan,
    ) -> Result<bool, CompiledSceneError> {
        if !self.poll_stream(ctx, stream)? {
            return Ok(false);
        }
        let build = &mut stream.build;
        let mut cursor = stream.verified;
        if cursor.page == plan.pages.len() {
            return Ok(true);
        }
        let mut recipes = Vec::with_capacity(MAX_WAVE_BATCHES);
        let mut bytes = 0;
        let packed = matches!(self.input, BatchInput::Packed { .. });
        while let Some((key, chunks)) = plan.pages.get(cursor.page) {
            let end = (cursor.chunk + self.batch_chunks).min(chunks.len());
            let (recipe, next) = self.recipe(
                (stream.id, *key),
                &plan.source,
                &chunks[cursor.chunk..end],
                packed,
            )?;
            // 严格给前台留一个完整 64 MiB 波，避免两个满波刚好触及排他上限。
            if bytes + next >= WAVE_BYTES {
                break;
            }
            bytes += next;
            recipes.push(recipe);
            cursor.chunk = end;
            if end == chunks.len() {
                cursor.page += 1;
                cursor.chunk = 0;
            }
            if recipes.len() == MAX_WAVE_BATCHES {
                break;
            }
        }
        if recipes.is_empty() {
            return Err(CompiledSceneError::new(
                "stream batch cannot reserve foreground slot",
            ));
        }
        if self.gate_work != 0 && self.wave_depth == 1 {
            return Ok(false);
        }
        let reserved = reserved_work(&build.waves, &self.compacts) + self.gate_work;
        if !fits_work(bytes, reserved) {
            ctx.stats.work_budget_backoffs += 1;
            return Ok(false);
        }
        self.submit_wave(ctx, build, &recipes, bytes, reserved)?;
        stream.submitted = cursor;
        Ok(false)
    }
}

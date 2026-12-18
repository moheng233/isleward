use super::super::{ResidentEntity, StreamTarget};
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

    pub fn for_precise_edit(
        id: bootstarp_render::scene::LogicalEntityId,
        edit: &voxel::model::PreparedEdit,
    ) -> Self {
        Self::for_successor(id, edit.base(), edit.candidate()).expect("prepared edit lineage")
    }

    pub fn for_successor(
        id: bootstarp_render::scene::LogicalEntityId,
        base: &Arc<ModelVersion>,
        source: &Arc<ModelVersion>,
    ) -> Option<Self> {
        if !source.follows(base) {
            return None;
        }
        let mut pages = Vec::new();
        let mut removed = Vec::new();
        let mut layout = Vec::new();
        for (key, page) in patch_plan(base, source) {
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
        Some(Self {
            source: source.clone(),
            pages,
            removed,
            layout: Some(layout),
            predecessor: Some((id.0, base.clone())),
        })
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
    patch: bool,
    ready: bool,
    cursor: Cursor,
    build: Build,
}

impl Stream {
    fn new(target: StreamTarget<'_>) -> Self {
        Self {
            id: target.id,
            source: target.plan.source.clone(),
            patch: target.plan.predecessor.is_some(),
            ready: false,
            cursor: Cursor::default(),
            build: Build::default(),
        }
    }

    fn matches(&self, target: StreamTarget<'_>) -> bool {
        self.id == target.id
            && self.patch == target.plan.predecessor.is_some()
            && Arc::ptr_eq(&self.source, &target.plan.source)
    }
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

impl Workspace {
    pub(in super::super) fn retain_stream(&mut self, target: Option<StreamTarget<'_>>) {
        if self
            .stream
            .as_ref()
            .is_some_and(|stream| !target.is_some_and(|t| stream.matches(t)))
        {
            let old = self.stream.take().unwrap();
            self.isolate(old.build.waves);
        }
    }

    pub(in super::super) fn stream_bytes(&self) -> u64 {
        self.stream.as_ref().map_or(0, |s| s.build.geometry_bytes)
    }

    pub(in super::super) fn stream_ready(&self, id: u64) -> bool {
        self.stream.as_ref().is_some_and(|s| s.id == id && s.ready)
    }

    pub(super) fn stream_reservation(&self) -> (usize, u64) {
        self.stream
            .as_ref()
            .and_then(|s| s.build.waves.front())
            .map_or((0, 0), |w| (1, w.work_bytes))
    }

    pub(super) fn preempt_stream(&mut self) {
        // 更晚的前台回执已证明被撤回的编译与紧凑化均已结束。
        if let Some(stream) = self.stream.take() {
            for wave in stream.build.waves {
                let _ = wave.ticket.metadata.discard();
            }
        }
    }

    pub(in super::super) fn advance(
        &mut self,
        mut ctx: BuildContext<'_>,
        target: StreamTarget<'_>,
        entities: &BTreeMap<u64, ResidentEntity>,
        foreground: bool,
    ) -> Result<Option<BTreeMap<DrawPageKey, ResidentPage>>, CompiledSceneError> {
        let mut stream = self.stream.take().unwrap_or_else(|| Stream::new(target));
        match self.step(&mut ctx, &mut stream, target, entities, foreground) {
            Ok(Some(pages)) => Ok(Some(pages)),
            Ok(None) => {
                self.stream = Some(stream);
                Ok(None)
            }
            Err(error) => {
                self.isolate(stream.build.waves);
                Err(error)
            }
        }
    }

    fn step(
        &mut self,
        ctx: &mut BuildContext<'_>,
        stream: &mut Stream,
        target: StreamTarget<'_>,
        entities: &BTreeMap<u64, ResidentEntity>,
        foreground: bool,
    ) -> Result<Option<BTreeMap<DrawPageKey, ResidentPage>>, CompiledSceneError> {
        if !self.poll_isolation(ctx)? {
            return Ok(None);
        }
        self.poll_compacts(ctx)?;
        let build = &mut stream.build;
        if let Some(wave) = build.waves.front_mut() {
            let Some(totals) = wave.ticket.metadata.try_take()? else {
                return Ok(None);
            };
            self.finish_wave(ctx, build, totals)?;
        }

        let StreamTarget {
            id,
            plan,
            authorized,
        } = target;
        if stream.cursor.page == plan.pages.len() {
            if !stream.ready {
                if let Some(layout) = &plan.layout {
                    self.splice(
                        ctx,
                        build,
                        entities,
                        layout.iter().map(|(key, c)| ((id, *key), c.as_slice())),
                    )?;
                }
                stream.ready = true;
            }
            if !authorized {
                return Ok(None);
            }
            let mut pages = BTreeMap::new();
            for (key, chunks) in plan.layout.as_ref().unwrap_or(&plan.pages) {
                let page = build
                    .candidate
                    .remove(&(id, *key))
                    .filter(|page| page.chunks == chunks.len())
                    .ok_or_else(|| job_error((id, *key), "incomplete stream page"))?;
                pages.insert(*key, page);
            }
            debug_assert!(build.waves.is_empty() && build.candidate.is_empty());
            return Ok(Some(pages));
        }

        let yield_to_edit = foreground && plan.predecessor.is_none();
        let mut cursor = stream.cursor;
        let mut recipes = Vec::with_capacity(MAX_WAVE_BATCHES);
        let mut bytes = 0;
        while let Some((key, chunks)) = plan.pages.get(cursor.page) {
            let end = (cursor.chunk + self.batch_chunks).min(chunks.len());
            let (recipe, next) =
                self.recipe((id, *key), &plan.source, &chunks[cursor.chunk..end])?;
            if !admits_batch(bytes, next, yield_to_edit) {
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
        let reserved = reserved_work(&build.waves, &self.compacts);
        if !fits_work(bytes, reserved) {
            return Ok(None);
        }
        self.submit_wave(ctx, build, &recipes, bytes, reserved)?;
        stream.cursor = cursor;
        Ok(None)
    }
}

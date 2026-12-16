//! Exact edits: pool small inputs, retain only per-chunk directories on the host,
//! then splice unchanged and changed ranges into immutable macro-page buffers.
use super::super::ResidentEntity;
use super::*;

pub(in super::super) fn patch_plan(
    base: &ModelVersion,
    next: &ModelVersion,
) -> BTreeMap<DrawPageKey, PendingPage> {
    let dirty = input::changed_chunks(base, next);
    let slots = dirty.iter().map(|c| c.map(|x| x.div_euclid(4))).collect();
    let mut pages = plan(next, Some(slots));
    for page in pages.values_mut() {
        let layout = std::mem::take(&mut page.chunks);
        page.chunks.extend(
            layout
                .iter()
                .copied()
                .filter(|c| dirty.contains(&c.to_array())),
        );
        page.layout = Some(layout);
    }
    pages
}

impl Recipe<'_> {
    pub(super) fn len(&self) -> usize {
        self.tiles.len().max(self.chunks.len())
    }
}

pub(super) struct Part {
    records: Option<wgpu::Buffer>,
    entries: Vec<(I3, [u32; 4])>, // first quad, count, first slope, count (absolute records)
}

fn segments(page: &ResidentPage) -> impl Iterator<Item = (I3, &Part, [u32; 4])> {
    page.index
        .iter()
        .flat_map(|part| part.entries.iter().map(move |&(c, r)| (c, part, r)))
}

pub(super) fn index(
    pages: &mut BTreeMap<JobKey, ResidentPage>,
    job: &RawGeometry,
    meta: &[ChunkMeta],
    total: ChunkMeta,
    records: Option<&wgpu::Buffer>,
) -> Result<(), CompiledSceneError> {
    let (mut q, mut s) = (0u32, 0u32);
    let mut previous = None;
    for (&(key, c), m) in job.keys.iter().zip(meta) {
        if m.faults != 0
            || m.quad_base != q
            || m.slope_base != s
            || m.quads > total.quads - q
            || m.slopes > total.slopes - s
        {
            return Err(job_error(key, "invalid Chunk8 directory prefix"));
        }
        let page = pages.entry(key).or_default();
        if previous != Some(key) {
            page.index.push(Part {
                records: records.cloned(),
                entries: Vec::new(),
            });
            previous = Some(key);
        }
        page.index
            .last_mut()
            .unwrap()
            .entries
            .push((c, [q, m.quads, total.quads + s, m.slopes]));
        q += m.quads;
        s += m.slopes;
        page.chunks += 1;
        page.quads += u64::from(m.quads);
        page.slopes += u64::from(m.slopes);
        page.bytes += record_bytes(*m);
    }
    if (q, s) != (total.quads, total.slopes) {
        return Err(job_error(job.key, "incomplete Chunk8 directory"));
    }
    Ok(())
}

impl Workspace {
    pub(in super::super) fn enable_precise(
        &mut self,
        empty: bool,
    ) -> Result<(), CompiledSceneError> {
        if !empty || self.stream.is_some() || !matches!(self.input, BatchInput::Packed { .. }) {
            return Err(CompiledSceneError::new(
                "precise edits require a fresh packed scene",
            ));
        }
        self.precise = true;
        Ok(())
    }
    pub(super) fn tiled_recipe<'a>(
        &self,
        tiles: &'a [(JobKey, &'a ModelVersion, I3)],
    ) -> Result<(Recipe<'a>, u64), CompiledSceneError> {
        let (key, snapshot, _) = tiles[0];
        let mut capacity = Capacity::default();
        for &(_, src, c) in tiles {
            let part = bounds::capacity(self.mode, src, &[c], &self.classes);
            capacity.quads += part.quads;
            capacity.slopes += part.slopes;
        }
        let n = tiles.len();
        let packed_words = packed::DIRECTORY_START + n.div_ceil(64) * 4096 + n * 64 * 32;
        let bytes = work_bytes(n, packed_words, capacity) + n as u64 * META_BYTES;
        checked_work_bytes(bytes, 0)?;
        Ok((
            Recipe {
                tiles,
                key,
                snapshot,
                chunks: &[],
                packed_words,
                capacity,
            },
            bytes,
        ))
    }

    pub(super) fn splice<'a>(
        &mut self,
        ctx: &mut BuildContext<'_>,
        build: &mut Build,
        entities: &BTreeMap<u64, ResidentEntity>,
        layouts: impl Iterator<Item = (JobKey, &'a [I3])>,
    ) -> Result<(), CompiledSceneError> {
        let mut commands = None;
        let mut retiring = 0;
        let reserve = ctx.stats.geometry_bytes + self.stream_bytes();
        for (key, layout) in layouts {
            if layout.is_empty() {
                continue;
            }
            let old = entities.get(&key.0).and_then(|e| e.pages.get(&key.1));
            let new = build.candidate.remove(&key).unwrap_or_default();
            // plan() fixes slot and Chunk8 order. Updates form a subsequence of the new layout;
            // unchanged chunks retain their relative order even across insertions and deletions.
            let mut prior = old.into_iter().flat_map(segments);
            let mut updates = segments(&new).peekable();
            let mut ordered = Vec::with_capacity(layout.len());
            let mut total = ChunkMeta::default();
            for c in layout {
                let (_, part, r) = updates
                    .next_if(|(chunk, ..)| chunk == c)
                    .or_else(|| prior.find(|(chunk, ..)| chunk == c))
                    .ok_or_else(|| job_error(key, "missing patch chunk"))?;
                total.quads += r[1];
                total.slopes += r[3];
                ordered.push((*c, part, r));
            }
            if updates.next().is_some() {
                return Err(job_error(key, "patch chunks outside target layout"));
            }
            let bytes = record_bytes(total);
            build.geometry_bytes += bytes;
            if bytes > self.max_binding || reserve + build.geometry_bytes > ctx.geometry_budget {
                return Err(job_error(
                    key,
                    "patch plus old geometry exceeds budget or binding",
                ));
            }
            let mut page = ResidentPage {
                chunks: layout.len(),
                quads: total.quads.into(),
                slopes: total.slopes.into(),
                bytes,
                ..Default::default()
            };
            let records = (bytes != 0).then(|| {
                buffer(
                    ctx.device,
                    "Chunk8 spliced macro page",
                    bytes,
                    U::STORAGE | U::COPY_SRC | U::COPY_DST,
                )
            });
            let mut entries = Vec::with_capacity(layout.len());
            let (mut q, mut s) = (0, total.quads);
            for &(c, _, r) in &ordered {
                entries.push((c, [q, r[1], s, r[3]]));
                q += r[1];
                s += r[3];
            }
            if let Some(dst) = &records {
                let enc = commands
                    .get_or_insert_with(|| encoder(ctx.device, "splice immutable Chunk8 segments"));
                for stream in [0, 2] {
                    let mut offset = if stream == 0 { 0 } else { total.quads };
                    let mut i = 0;
                    while i < ordered.len() {
                        let (_, part, r) = ordered[i];
                        i += 1;
                        let mut count = r[stream + 1];
                        while i < ordered.len()
                            && std::ptr::eq(part, ordered[i].1)
                            && r[stream] + count == ordered[i].2[stream]
                        {
                            count += ordered[i].2[stream + 1];
                            i += 1;
                        }
                        if count != 0 {
                            let src = part
                                .records
                                .as_ref()
                                .ok_or_else(|| job_error(key, "missing patch records"))?;
                            enc.copy_buffer_to_buffer(
                                src,
                                u64::from(r[stream]) * RECORD_BYTES,
                                dst,
                                u64::from(offset) * RECORD_BYTES,
                                u64::from(count) * RECORD_BYTES,
                            );
                            offset += count;
                        }
                    }
                }
                page.batches.push(
                    ctx.draw
                        .bind_batch(dst.as_entire_buffer_binding(), total)
                        .map_err(|e| job_error(key, e))?,
                );
            }
            page.index.push(Part { records, entries });
            retiring += new.bytes;
            build.candidate.insert(key, page);
        }
        ctx.stats.peak_geometry_bytes = ctx
            .stats
            .peak_geometry_bytes
            .max(reserve + build.geometry_bytes + self.trim_bytes());
        if let Some(commands) = commands {
            let ticket = submit(
                ctx,
                commands.finish(),
                "patch submission rejected",
                SubmissionTicket::after_submit,
            )?;
            if retiring > 0 {
                self.trims.push_back((retiring, ticket));
            }
        }
        build.geometry_bytes -= retiring;
        ctx.geometry_budget -= retiring;
        Ok(())
    }
}

#[test]
fn splicing_interleaved_insertions_replacements_and_removals_matches_full_gpu_rebuild() {
    use crate::gpu::{
        compiled::{GpuScene, SceneEntity},
        test_support::headless::HeadlessContext,
    };
    use bootstarp_render::scene::LogicalEntityId;
    use voxel::{Symbol, VoxelModel};

    let gpu = HeadlessContext::create().unwrap();
    let new_scene = || {
        let mut scene = GpuScene::new(&gpu.device).unwrap();
        scene.enable_precise_edits().unwrap();
        scene
    };
    let prepare = |scene: &mut GpuScene, model: &VoxelModel| {
        let entity = SceneEntity {
            id: LogicalEntityId(1),
            model,
            pose: Default::default(),
        };
        scene
            .prepare(
                &gpu.device,
                &gpu.queue,
                &[entity],
                glam::DVec3::ZERO,
                glam::DMat4::IDENTITY,
            )
            .unwrap();
    };
    let read = |scene: &GpuScene| {
        let page = &scene.entities[&1].pages[&[-1, 0, 0]];
        let [part] = page.index.as_slice() else {
            panic!("expected a single page part")
        };
        let buffer = part.records.as_ref().unwrap();
        (
            part.entries.clone(),
            gpu.read_back(buffer, buffer.size()).unwrap(),
        )
    };
    let mut scene = new_scene();
    let mut model = VoxelModel::empty();
    let cube = Symbol::cube(20);
    let slope = Symbol::from_geometry(2, 21);
    let at = |x, y| I3::new(x * 8 + 3, y * 8 + 3, 3);
    let mut edit = model.begin_edit();
    for x in [-16, -14, -13, -12, -8, -2] {
        edit.set(at(x, 0), cube).unwrap();
        edit.set(at(x, 1), slope).unwrap();
    }
    edit.publish();
    prepare(&mut scene, &model);
    for changes in [
        [
            (-16, 0, Symbol::AIR),
            (-15, 1, cube),
            (-12, 0, slope),
            (-3, 1, slope),
        ],
        [
            (-16, 0, slope),
            (-14, 1, cube),
            (-13, 0, Symbol::AIR),
            (-2, 1, cube),
        ],
    ] {
        let mut edit = model.begin_edit();
        for (x, y, sym) in changes {
            edit.set(at(x, y), sym).unwrap();
        }
        edit.publish();
        let before = scene.stats().compiled_chunks;
        prepare(&mut scene, &model);
        assert_eq!(scene.stats().compiled_chunks - before, 3);
        let mut full = new_scene();
        prepare(&mut full, &model);
        assert_eq!(read(&scene), read(&full));
    }
}

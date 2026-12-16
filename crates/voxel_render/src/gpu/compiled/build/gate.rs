//! One bounded incremental transaction. The device selects its entire draw set
//! before the CPU observes the decision. Never expose a partial page directory.
use super::super::{GateFallback, ResidentEntity};
use super::*;

struct Output {
    key: JobKey,
    n: u32,
    capacity: Capacity,
    records: wgpu::Buffer,
}

pub(in super::super) struct Gate {
    pub(in super::super) target: Option<(u64, std::sync::Weak<ModelVersion>)>,
    pub(in super::super) changes: BTreeMap<u64, Change>,
    pub(in super::super) draws: Vec<(u64, BatchDraw)>,
    pub(in super::super) bytes: u64,
    outputs: Vec<Output>,
    ticket: MetadataTicket,
    order: u64,
}

impl Workspace {
    pub(in super::super) fn trim_bytes(&self) -> u64 {
        self.trims.iter().map(|(n, _)| n).sum()
    }

    pub(in super::super) fn reap_trims(&mut self) {
        while self.trims.front().is_some_and(|(_, t)| t.try_complete()) {
            self.trims.pop_front();
        }
    }

    pub(in super::super) fn begin_gate(
        &mut self,
        mut ctx: BuildContext<'_>,
        changes: &mut BTreeMap<u64, Change>,
        entities: &BTreeMap<u64, ResidentEntity>,
        target: Option<(u64, std::sync::Weak<ModelVersion>)>,
    ) -> Result<Option<Gate>, CompiledSceneError> {
        let fallback = |stats: &mut SceneStats, reason| {
            stats.gate_fallback = Some(reason);
            Ok(None)
        };
        let (slots, background) = self.stream_reservation();
        if !self.poll_isolation(&mut ctx)? {
            return fallback(ctx.stats, GateFallback::Isolated);
        }
        if slots >= self.wave_depth {
            return fallback(ctx.stats, GateFallback::WaveDepth);
        }
        if changes.values().any(|c| c.replace) {
            return fallback(ctx.stats, GateFallback::Replacement);
        }
        let mut recipes = Vec::new();
        let mut old = Vec::new();
        let mut work = 0;
        let mut geometry = 0;
        let packed = matches!(self.input, BatchInput::Packed { .. });
        for (&id, change) in changes.iter() {
            for (&page, pending) in &change.pages {
                if let Some(previous) = entities[&id].pages.get(&page) {
                    old.extend(previous.batches.iter().map(|b| (id, b)));
                }
                for chunks in pending.chunks.chunks(self.batch_chunks) {
                    let (recipe, bytes) =
                        self.recipe((id, page), &change.source, chunks, packed)?;
                    let cap = recipe.capacity;
                    let records = u64::from(cap.quads + cap.slopes).max(1) * RECORD_BYTES;
                    if recipes.len() == MAX_WAVE_BATCHES {
                        return fallback(ctx.stats, GateFallback::BatchLimit);
                    }
                    if work + bytes > WAVE_BYTES {
                        return fallback(ctx.stats, GateFallback::WaveBytes);
                    }
                    if records > self.max_binding {
                        return fallback(ctx.stats, GateFallback::BindingLimit);
                    }
                    geometry += records;
                    work += bytes;
                    recipes.push(recipe);
                }
            }
        }
        if recipes.is_empty() {
            return fallback(ctx.stats, GateFallback::Empty);
        }
        let count = (recipes.len() + old.len()) as u64;
        // Existing work_bytes covers one tail copy and compact params per job.
        // Also charge capacities, four indirect commands, and the decision echo.
        let args_bytes = count * 64 + META_BYTES;
        work += count * 8 + args_bytes + (recipes.len() as u64 + 1) * META_BYTES;
        self.reap_completed_compacts();
        let reserved = background + self.compacts.iter().map(|c| c.work_bytes).sum::<u64>();
        let base = ctx.stats.geometry_bytes + self.stream_bytes() + self.trim_bytes();
        if work > WAVE_BYTES {
            return fallback(ctx.stats, GateFallback::WaveBytes);
        }
        if !fits_work(work, reserved) {
            return fallback(ctx.stats, GateFallback::WorkBudget);
        }
        if args_bytes > self.max_binding {
            return fallback(ctx.stats, GateFallback::BindingLimit);
        }
        if base + geometry * 2 > ctx.geometry_budget {
            return fallback(ctx.stats, GateFallback::GeometryBudget);
        }
        let now = Instant::now();
        let pack_before = ctx.stats.cpu_pack_ns;
        ctx.stats.cpu_upload_encode_calls += 1;
        let EncodedWave {
            mut commands,
            mut gpu,
            staging: tails,
            jobs,
            chunks,
            uploaded,
            packed_payload_bytes,
        } = self.encode_wave(&mut ctx, &recipes, true)?;
        let n = jobs.len();
        let args = buffer(
            ctx.device,
            "Foreground indirect draws",
            args_bytes,
            U::STORAGE | U::INDIRECT | U::COPY_SRC,
        );
        let mut limits = Vec::with_capacity(count as usize);
        let mut outputs = Vec::with_capacity(n);
        let mut draws = Vec::with_capacity(count as usize);
        for job in jobs {
            let cap = job.capacity;
            limits.push([cap.quads, cap.slopes]);
            let upper = ChunkMeta {
                quads: cap.quads,
                slopes: cap.slopes,
                ..Default::default()
            };
            let records = buffer(
                ctx.device,
                "Foreground bounded records",
                record_bytes(upper).max(RECORD_BYTES),
                U::STORAGE | U::COPY_SRC,
            );
            ctx.draw
                .compact_records(
                    &mut commands,
                    job.n,
                    upper,
                    CompactBuffers {
                        origins: job.origins.as_entire_buffer_binding(),
                        directory: job.directory.as_entire_buffer_binding(),
                        quads: job.quads.as_entire_buffer_binding(),
                        slopes: job.slopes.as_entire_buffer_binding(),
                        records: records.as_entire_buffer_binding(),
                    },
                    true,
                    gpu.compute(Pass::Compact),
                )
                .map_err(|e| job_error(job.key, e))?;
            let batch = ctx
                .draw
                .bind_batch(records.as_entire_buffer_binding(), upper)
                .map_err(|e| job_error(job.key, e))?;
            draws.push((job.key.0, batch.gated(&args, draws.len())));
            outputs.push(Output {
                key: job.key,
                n: job.n,
                capacity: cap,
                records,
            });
        }
        for (id, batch) in old {
            limits.push(batch.counts());
            draws.push((id, batch.gated(&args, draws.len())));
        }
        let limits = upload(
            ctx.device,
            "Foreground capacities and fallback counts",
            &limits,
        );
        ctx.draw.select_draws(
            &mut commands,
            &tails,
            &limits,
            &args,
            gpu.compute(Pass::Select),
        );
        let staging = buffer(
            ctx.device,
            "Foreground checked tails",
            tails.size() + META_BYTES,
            U::COPY_DST | U::MAP_READ,
        );
        commands.copy_buffer_to_buffer(&tails, 0, &staging, 0, tails.size());
        commands.copy_buffer_to_buffer(&args, count * 64, &staging, tails.size(), META_BYTES);
        gpu.seal(&mut commands);
        let commands = commands.finish();
        ctx.stats.cpu_upload_encode_ns +=
            elapsed_ns(now).saturating_sub(ctx.stats.cpu_pack_ns - pack_before);
        let ticket = submit(
            &mut ctx,
            commands,
            "foreground submission rejected",
            |_, index| MetadataTicket::new(staging, index, n + 1),
        )?;
        self.last_submission += 1;
        self.gate_work = work;
        let stats = ctx.stats;
        self.count_wave(
            stats,
            (slots + 1) as u64,
            n,
            chunks,
            uploaded,
            packed_payload_bytes,
        );
        stats.peak_work_bytes = stats.peak_work_bytes.max(reserved + work);
        stats.last_compile_peak_work_bytes = reserved + work;
        stats.peak_geometry_bytes = stats.peak_geometry_bytes.max(base + geometry);
        stats.dispatches += n as u64 + 1;
        stats.compact_waves += 1;
        stats.gate_submitted += 1;
        stats.gate_geometry_bytes = geometry;
        Ok(Some(Gate {
            target,
            changes: std::mem::take(changes),
            draws,
            bytes: geometry,
            outputs,
            ticket,
            order: self.last_submission,
        }))
    }

    pub(in super::super) fn settle_gate(
        &mut self,
        mut ctx: BuildContext<'_>,
        gate: &mut Gate,
        wait: bool,
    ) -> Result<bool, CompiledSceneError> {
        poll(&mut ctx)?;
        self.reap_trims();
        let totals = match try_read(ctx.stats, &mut gate.ticket)? {
            Some(t) => t,
            None if !wait => return Ok(false),
            None => {
                wait_for(&mut ctx, |device, deadline| {
                    gate.ticket.wait(device, deadline)
                })?;
                try_read(ctx.stats, &mut gate.ticket)?
                    .ok_or_else(|| CompiledSceneError::new("missing gate receipt"))?
            }
        };
        retire_through(&mut self.compacts, gate.order);
        let (decision, totals) = totals
            .split_last()
            .ok_or_else(|| CompiledSceneError::new("missing selection"))?;
        for (job, &total) in gate.outputs.iter().zip(totals) {
            validate_tail(ctx.stats, job.key, job.capacity, total)?;
        }
        if *decision
            != (ChunkMeta {
                quads: 1,
                slopes: gate.outputs.len() as u32,
                quad_base: gate.draws.len() as u32,
                ..Default::default()
            })
        {
            return Err(CompiledSceneError::new(
                "device rejected foreground draw selection",
            ));
        }
        let mut bytes = 0;
        let mut copy = encoder(ctx.device, "Tighten confirmed foreground records");
        for (job, &total) in gate.outputs.iter().zip(totals) {
            count_output(
                ctx.stats,
                job.n,
                total,
                output_bytes(job.capacity.quads) + output_bytes(job.capacity.slopes),
            );
            let (id, key) = job.key;
            let page = &mut gate
                .changes
                .get_mut(&id)
                .unwrap()
                .pages
                .get_mut(&key)
                .unwrap()
                .resident;
            page.chunks += job.n as usize;
            page.quads += u64::from(total.quads);
            page.slopes += u64::from(total.slopes);
            let size = record_bytes(total);
            if size == 0 {
                continue;
            }
            let tight = buffer(
                ctx.device,
                "Confirmed foreground records",
                size,
                U::STORAGE | U::COPY_DST,
            );
            copy.copy_buffer_to_buffer(&job.records, 0, &tight, 0, size);
            page.batches.push(
                ctx.draw
                    .bind_batch(tight.as_entire_buffer_binding(), total)
                    .map_err(|e| job_error(job.key, e))?,
            );
            page.bytes += size;
            bytes += size;
        }
        for (&id, change) in &gate.changes {
            for (&key, page) in &change.pages {
                if page.chunks.len() != page.resident.chunks {
                    return Err(job_error((id, key), "incomplete foreground page"));
                }
            }
        }
        if bytes != 0 {
            let peak = ctx.stats.geometry_bytes
                + self.stream_bytes()
                + self.trim_bytes()
                + gate.bytes
                + bytes;
            if peak > ctx.geometry_budget {
                return Err(CompiledSceneError::new("foreground copy budget exceeded"));
            }
            let ticket = submit(
                &mut ctx,
                copy.finish(),
                "foreground trim rejected",
                SubmissionTicket::after_submit,
            )?;
            self.trims.push_back((gate.bytes, ticket));
            ctx.stats.peak_geometry_bytes = ctx.stats.peak_geometry_bytes.max(peak);
        }
        self.gate_work = 0;
        ctx.stats.gate_confirmed += 1;
        Ok(true)
    }

    pub(in super::super) fn abandon_gate(&mut self, gate: Gate) {
        self.gate_work = 0;
        if let Some(ticket) = gate.ticket.discard()
            && self
                .isolated
                .as_ref()
                .is_none_or(|(order, _)| *order < gate.order)
        {
            self.isolated = Some((gate.order, ticket));
        }
    }
}

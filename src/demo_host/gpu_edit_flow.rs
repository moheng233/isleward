//! Two-slot edit measurement on the real window draw/submit/present path.
//! A revision selected for submission drives scheduling; a later pixel mapping can only verify it.
use super::{
    BASE_MATERIAL, BootError, Demo, EDIT_MATERIAL, GameResult, GpuOptions, ResidencyStats,
    SceneRenderer, Symbol, cpu_cell_revision, edit_fixture::EditFixture, failure, readback,
    scene_error,
};
use crate::demo::ForegroundEditTrace;
use bootstarp_render::wgpu;
use std::{
    collections::VecDeque,
    sync::mpsc::{self, Receiver, TryRecvError},
    time::{Duration, Instant},
};
use voxel_render::gpu::GBuffer;

const DEPTH: usize = 2;
const COPY_STRIDE: u64 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;
const MAX_CHOOSE_FRAMES: u64 = 120;
const BURST_EDITS: usize = 4;
const STEADY_FRAMES: u64 = 3;
const MAX_PROBES: usize = 4;

pub(super) struct FrameTimings {
    pub start: Instant,
    pub entered: Instant,
    pub logic: Instant,
    pub extract: Instant,
    pub builds: Instant,
    pub prepare: Instant,
    pub prepare_end: Instant,
    pub encode: Instant,
    pub submit_call: Instant,
    pub submitted: Instant,
    pub after_submit: Instant,
    pub presented: Option<(Instant, Instant)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Selection {
    Baseline,
    Old,
    FirstNew,
    Steady,
}

impl Selection {
    fn is_transition(self) -> bool {
        matches!(self, Self::Old | Self::FirstNew)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Old => "old",
            Self::FirstNew => "first_new",
            Self::Steady => "steady",
        }
    }
}

pub(super) struct Draw {
    number: u64,
    edit: usize,
    selection: Selection,
    prepared: Instant,
    cpu_revisions: [u64; MAX_PROBES],
    gpu_revisions: [u64; MAX_PROBES],
}

struct Edit {
    frame: u64,
    request: Instant,
    accepted: Instant,
    published: Instant,
    source_revision: u64,
    revision: u64,
    old_revisions: [u64; MAX_PROBES],
    old_material: u8,
    material: u8,
    trace: ForegroundEditTrace,
    first_frame: Option<u64>,
    prior_first_frame_pending: bool,
}

#[derive(Default)]
struct Reclaim {
    prior_frame: Option<u64>,
    poll_time: Duration,
    wait_time: Option<Duration>,
}

struct Frame {
    draw: Draw,
    times: FrameTimings,
    residency: ResidencyStats,
    cpu_geometry_bytes: u64,
    reclaim: Reclaim,
    pending_after_submit: usize,
    map_requested: Instant,
}

type MapResult = Result<(), wgpu::BufferAsyncError>;

struct Pending {
    frame: Frame,
    slot: usize,
    submission: wgpu::SubmissionIndex,
    callback: Receiver<(Instant, MapResult)>,
}

struct Verified {
    frame: Frame,
    rgba: [[u8; 4]; MAX_PROBES],
    callback_at: Instant,
    verified_at: Instant,
}

pub(super) struct PipelinedEditWindow {
    fixture: EditFixture,
    options: GpuOptions,
    epoch: Instant,
    buffers: [wgpu::Buffer; DEPTH],
    pending: VecDeque<Pending>,
    baseline_revisions: Option<[u64; MAX_PROBES]>,
    edits: Vec<Edit>,
    verified: Vec<Verified>,
    next_request: u64,
    submitted: usize,
    first_frame: Option<u64>,
    verified_edits: usize,
    overlapped_edits: usize,
    reclaim: Reclaim,
    peak_depth: usize,
    depth_waits: usize,
    depth_wait_total: Duration,
    final_drain_time: Option<Duration>,
    max_frames: u64,
}

impl PipelinedEditWindow {
    pub(super) fn new(
        device: &wgpu::Device,
        fixture: EditFixture,
        options: GpuOptions,
        epoch: Instant,
    ) -> Self {
        assert!((1..=MAX_PROBES).contains(&fixture.probes.len()));
        let buffers = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pipelined G-buffer probe readback slot"),
                size: COPY_STRIDE * fixture.probes.len() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            fixture,
            options,
            epoch,
            buffers,
            pending: VecDeque::with_capacity(DEPTH),
            baseline_revisions: None,
            edits: Vec::with_capacity(options.edits as usize),
            verified: Vec::with_capacity(1 + options.edits as usize * 2),
            next_request: 0,
            submitted: 0,
            first_frame: None,
            verified_edits: 0,
            overlapped_edits: 0,
            reclaim: Reclaim::default(),
            peak_depth: 0,
            depth_waits: 0,
            depth_wait_total: Duration::ZERO,
            final_drain_time: None,
            max_frames: 1 + u64::from(options.edits) * (MAX_CHOOSE_FRAMES + STEADY_FRAMES),
        }
    }

    fn remaining(&self) -> Duration {
        self.options.timeout.saturating_sub(self.epoch.elapsed())
    }

    pub(super) fn targets_settled(
        &self,
        demo: &Demo,
        renderer: &SceneRenderer,
    ) -> Result<bool, BootError> {
        let island = demo.handles[0];
        for probe in &self.fixture.probes {
            let cpu = cpu_cell_revision(demo, probe.cell)?;
            if cpu.is_none()
                || renderer.active_cell_revision(island, probe.cell) != cpu
                || !renderer.cell_is_visible(island, probe.cell)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn begin_frame(
        &mut self,
        device: &wgpu::Device,
        demo: &mut Demo,
        frame: u64,
    ) -> GameResult {
        let start = *self.first_frame.get_or_insert(frame);
        if frame != start + self.submitted as u64 || frame - start >= self.max_frames {
            return Err(failure(format!(
                "invalid or unbounded edit window frame: {frame}"
            )));
        }
        self.reclaim = Reclaim::default();
        if self.pending.len() == DEPTH {
            let prior = self.pending.front().expect("full staging ring");
            if prior.frame.draw.number + DEPTH as u64 != frame {
                return Err(failure("edit staging ring lost FIFO frame order"));
            }
            self.reclaim.prior_frame = Some(prior.frame.draw.number);
            let start = Instant::now();
            device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| failure(format!("nonblocking edit GPU poll failed: {e}")))?;
            self.reclaim.poll_time = start.elapsed();
            let mapped = match prior.callback.try_recv() {
                Ok(mapped) => mapped,
                Err(TryRecvError::Empty) => {
                    // Only the oldest *prior* submission; not a global queue wait, and
                    // the current frame has not been encoded or submitted yet.
                    let start = Instant::now();
                    readback::wait(device, prior.submission.clone(), self.remaining())?;
                    let waited = start.elapsed();
                    self.reclaim.wait_time = Some(waited);
                    self.depth_waits += 1;
                    self.depth_wait_total += waited;
                    Self::mapped(prior)?
                }
                Err(e) => return Err(failure(format!("edit readback callback disappeared: {e}"))),
            };
            self.complete_oldest(mapped)?;
        }
        if self.pending.len() >= DEPTH || self.remaining().is_zero() {
            return Err(failure(
                "edit staging ring full or deadline reached before draw",
            ));
        }
        if frame == self.next_request && self.edits.len() < self.options.edits as usize {
            self.apply_edit(demo, frame)?;
        }
        Ok(())
    }

    fn apply_edit(&mut self, demo: &mut Demo, frame: u64) -> GameResult {
        let old_revisions = match self.edits.last() {
            Some(edit) if edit.first_frame.is_some() => [edit.revision; MAX_PROBES],
            Some(_) => {
                return Err(failure(
                    "edit started before previous revision was selected",
                ));
            }
            None => self
                .baseline_revisions
                .ok_or_else(|| failure("edit started before baseline selection"))?,
        };
        let prior_first_frame_pending = self
            .edits
            .last()
            .and_then(|edit| edit.first_frame)
            .is_some_and(|number| {
                self.pending
                    .iter()
                    .any(|prior| prior.frame.draw.number == number)
            });
        let old_material = self
            .edits
            .last()
            .map_or(BASE_MATERIAL, |edit| edit.material);
        let material = if old_material == BASE_MATERIAL {
            EDIT_MATERIAL
        } else {
            BASE_MATERIAL
        };
        let entity = demo.handles[0];
        let model = &mut demo.logic.entities[0].model;
        let source_revision = model.version();
        if self
            .edits
            .last()
            .is_some_and(|edit| edit.revision != source_revision)
            || self
                .fixture
                .probes
                .iter()
                .any(|probe| model.symbol_at(probe.voxel) != Symbol::new(1, old_material))
        {
            return Err(failure(
                "edit logic did not retain the preceding fixture generation",
            ));
        }
        let request = Instant::now();
        let mut edit = model.begin_edit();
        edit.fill(self.fixture.min, self.fixture.max, Symbol::new(1, material))
            .map_err(|e| failure(format!("pipelined fixture edit rejected: {e:?}")))?;
        edit.publish();
        let accepted = Instant::now();
        let revision = model.version();
        if revision <= source_revision
            || self
                .fixture
                .probes
                .iter()
                .any(|probe| model.symbol_at(probe.voxel) != Symbol::new(1, material))
        {
            return Err(failure(
                "pipelined edit did not update the fixture generation and material",
            ));
        }
        let (publication, trace) = demo
            .apply_edit_profiled(entity, source_revision, self.options.foreground)
            .map_err(scene_error)?;
        let published = trace
            .published_at
            .ok_or_else(|| failure("pipelined edit did not publish a foreground cell batch"))?;
        if published < accepted
            || publication.revision != revision
            || publication.entity != entity
            || publication.cells.len() != self.fixture.probes.len()
            || self
                .fixture
                .probes
                .iter()
                .any(|probe| !publication.cells.contains(&probe.cell))
        {
            return Err(failure(format!(
                "edit publication did not match fixture: revision={revision} cpu_rev={} cpu_cells={:?}",
                publication.revision, publication.cells
            )));
        }
        self.edits.push(Edit {
            frame,
            request,
            accepted,
            published,
            source_revision,
            revision,
            old_revisions,
            old_material,
            material,
            trace,
            first_frame: None,
            prior_first_frame_pending,
        });
        self.overlapped_edits += prior_first_frame_pending as usize;
        self.next_request = 0; // A genuinely submitted replacement frame schedules the next edit.
        Ok(())
    }

    pub(super) fn observe_draw(
        &mut self,
        demo: &Demo,
        renderer: &SceneRenderer,
        number: u64,
    ) -> Result<Draw, BootError> {
        let entity = demo.handles[0];
        let edit = self.edits.len();
        if self.baseline_revisions.is_none()
            && !self
                .fixture
                .probes
                .iter()
                .any(|probe| probe.occluder_material.is_none())
        {
            return Err(failure("edit fixture has no unoccluded material probe"));
        }
        let mut old = 0;
        let mut new = 0;
        let mut cpu_revisions = [0; MAX_PROBES];
        let mut gpu_revisions = [0; MAX_PROBES];
        for (i, probe) in self.fixture.probes.iter().enumerate() {
            let cpu = cpu_cell_revision(demo, probe.cell)?.ok_or_else(|| {
                failure(format!(
                    "frame {number}: target cell {:?} missing CPU revision",
                    probe.cell
                ))
            })?;
            let gpu = renderer.active_cell_revision(entity, probe.cell);
            if !renderer.cell_is_visible(entity, probe.cell) {
                return Err(failure(format!(
                    "frame {number}: target cell {:?} missing from draw",
                    probe.cell
                )));
            }
            let gpu = gpu.ok_or_else(|| {
                failure(format!(
                    "frame {number}: target cell {:?} missing GPU revision",
                    probe.cell
                ))
            })?;
            cpu_revisions[i] = cpu;
            gpu_revisions[i] = gpu;
            if let Some(expected) = self.edits.last() {
                if cpu != expected.revision {
                    return Err(failure(format!(
                        "frame {number}: partial/stale CPU publication at {:?}: {cpu:?}, wanted {}",
                        probe.cell, expected.revision
                    )));
                }
                if gpu == expected.revision {
                    new += 1;
                } else if gpu == expected.old_revisions[i] && expected.first_frame.is_none() {
                    old += 1;
                } else {
                    return Err(failure(format!(
                        "frame {number}: unexpected GPU revision {gpu} at {:?}; old={} new={} first_frame={:?}",
                        probe.cell,
                        expected.old_revisions[i],
                        expected.revision,
                        expected.first_frame
                    )));
                }
            } else {
                if cpu != gpu || self.baseline_revisions.is_some() {
                    return Err(failure(format!(
                        "frame {number}: stale or duplicate baseline at {:?}: CPU={cpu:?} GPU={gpu}",
                        probe.cell
                    )));
                }
            }
        }
        let selection = if let Some(expected) = self.edits.last() {
            if expected.first_frame.is_none() && number - expected.frame >= MAX_CHOOSE_FRAMES {
                return Err(failure(format!(
                    "edit {edit} exceeded {MAX_CHOOSE_FRAMES} submitted frames without selecting new revision {}",
                    expected.revision
                )));
            }
            match (old, new) {
                (_, 0) => Selection::Old,
                (0, _) if expected.first_frame.is_some() => Selection::Steady,
                (0, _) => Selection::FirstNew,
                _ => {
                    return Err(failure(format!(
                        "frame {number}: edit {edit} mixed GPU generations, old_cells={old}, new_cells={new}"
                    )));
                }
            }
        } else {
            self.baseline_revisions = Some(gpu_revisions);
            Selection::Baseline
        };
        Ok(Draw {
            number,
            edit,
            selection,
            prepared: Instant::now(),
            cpu_revisions,
            gpu_revisions,
        })
    }

    pub(super) fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
    ) -> GameResult {
        let slot = self.submitted % DEPTH;
        if self.pending.iter().any(|pending| pending.slot == slot) {
            return Err(failure("cannot encode into an occupied edit readback slot"));
        }
        for (i, probe) in self.fixture.probes.iter().enumerate() {
            let [x, y] = probe.pixel;
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: target.color_textures()[0],
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.buffers[slot],
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * COPY_STRIDE,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        Ok(())
    }

    pub(super) fn record(
        &mut self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
        draw: Draw,
        times: FrameTimings,
        residency: ResidencyStats,
        cpu_geometry_bytes: u64,
    ) -> Result<bool, BootError> {
        let slot = self.submitted % DEPTH;
        if times.presented.is_none()
            || self.pending.len() >= DEPTH
            || self.pending.iter().any(|prior| prior.slot == slot)
        {
            return Err(failure(
                "edit draw lacks a real present or exceeded readback depth",
            ));
        }
        match draw.selection {
            Selection::Baseline => self.next_request = draw.number + 1,
            Selection::FirstNew => {
                self.edits[draw.edit - 1].first_frame = Some(draw.number);
                let gap = if draw.edit.is_multiple_of(BURST_EDITS)
                    || draw.edit == self.options.edits as usize
                {
                    STEADY_FRAMES
                } else {
                    0
                };
                self.next_request = draw.number + gap + 1;
            }
            _ => {}
        }
        let final_frame = draw.selection == Selection::Steady
            && draw.edit == self.options.edits as usize
            && draw.number + 1 == self.next_request;
        let (tx, callback) = mpsc::channel();
        let map_requested = Instant::now();
        self.buffers[slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send((Instant::now(), result));
            });
        self.submitted += 1;
        self.pending.push_back(Pending {
            frame: Frame {
                draw,
                times,
                residency,
                cpu_geometry_bytes,
                reclaim: std::mem::take(&mut self.reclaim),
                pending_after_submit: self.pending.len() + 1,
                map_requested,
            },
            slot,
            submission,
            callback,
        });
        self.peak_depth = self.peak_depth.max(self.pending.len());
        if final_frame {
            // The sole explicit drain. A wait on the last queue index also covers its
            // older predecessor, but validation is still performed in frame order.
            let start = Instant::now();
            let last = self.pending.back().expect("final submission queued");
            readback::wait(device, last.submission.clone(), self.remaining())?;
            self.final_drain_time = Some(start.elapsed());
            while let Some(prior) = self.pending.front() {
                self.complete_oldest(Self::mapped(prior)?)?;
            }
            if self.verified.len() != self.submitted
                || self.verified_edits != self.options.edits as usize
                || self.peak_depth != DEPTH
            {
                return Err(failure(
                    "edit window lost a frame/transaction or did not fill both readback slots",
                ));
            }
            let transitions = self.verified_edits - 1;
            let expected_overlaps = transitions - transitions / BURST_EDITS;
            if self.overlapped_edits != expected_overlaps {
                return Err(failure(format!(
                    "edit scheduling lost overlap: expected {expected_overlaps}, observed {}",
                    self.overlapped_edits
                )));
            }
        }
        Ok(final_frame)
    }

    fn mapped(prior: &Pending) -> Result<(Instant, MapResult), BootError> {
        prior.callback.try_recv().map_err(|e| {
            failure(format!(
                "after submission fence, missing mapping for frame {}: {e}",
                prior.frame.draw.number
            ))
        })
    }

    fn complete_oldest(&mut self, (callback_at, mapped): (Instant, MapResult)) -> GameResult {
        let pending = self
            .pending
            .pop_front()
            .ok_or_else(|| failure("missing oldest GPU readback"))?;
        let frame = pending.frame;
        let Draw {
            number,
            edit,
            selection,
            ..
        } = frame.draw;
        if number != self.first_frame.expect("frame started") + self.verified.len() as u64 {
            return Err(failure(format!(
                "out-of-order edit readback: frame={number}"
            )));
        }
        mapped.map_err(|e| failure(format!("frame {number}: edit staging mapping failed: {e}")))?;
        let buffer = &self.buffers[pending.slot];
        let bytes = buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|e| failure(format!("frame {number}: edit staging range failed: {e}")))?;
        let mut rgba = [[0; 4]; MAX_PROBES];
        for (i, value) in rgba.iter_mut().enumerate().take(self.fixture.probes.len()) {
            let offset = i * COPY_STRIDE as usize;
            value.copy_from_slice(&bytes[offset..offset + 4]);
        }
        drop(bytes);
        buffer.unmap();
        let material = match edit.checked_sub(1).map(|i| &self.edits[i]) {
            None => BASE_MATERIAL,
            Some(edit) if selection == Selection::Old => edit.old_material,
            Some(edit) => edit.material,
        };
        for (i, probe) in self.fixture.probes.iter().enumerate() {
            let expected = material_rgba(probe.occluder_material.unwrap_or(material));
            if rgba[i] != expected {
                return Err(failure(format!(
                    "frame {number} edit {edit}: {:?} cell={:?} pixel={:?} voxel={:?}: expected RGBA={expected:?}, read {:?}",
                    selection.label(),
                    probe.cell,
                    probe.pixel,
                    probe.voxel,
                    rgba[i]
                )));
            }
        }
        if selection == Selection::FirstNew {
            if edit != self.verified_edits + 1 || self.edits[edit - 1].first_frame != Some(number) {
                return Err(failure(format!(
                    "edit verification skipped a transaction: frame={number}, edit={edit}"
                )));
            }
            self.verified_edits += 1;
        }
        self.verified.push(Verified {
            frame,
            rgba,
            callback_at,
            verified_at: Instant::now(),
        });
        Ok(())
    }

    pub(super) fn verified_edits(&self) -> usize {
        self.verified_edits
    }

    pub(super) fn report(&self) {
        let fmt_optional = |n: Option<u128>| n.map_or_else(|| "none".into(), |n| n.to_string());
        let first = self.first_frame.expect("verified edit window");
        let min = self.fixture.min;
        let max = self.fixture.max;
        println!(
            "gpu_edit_flow_config flow=pipelined workload={:?} foreground={:?} render={}x{} depth={} burst_edits={} steady_frames={} max_choose_frames={} max_recorded_frames={} target_cells={} visible_edit_probes={} min={},{},{} max={},{},{} first_frame={} epoch=benchmark_start ns_source=monotonic present_is_scanout=false",
            self.options.edit_workload,
            self.options.foreground,
            self.options.width,
            self.options.height,
            DEPTH,
            BURST_EDITS,
            STEADY_FRAMES,
            MAX_CHOOSE_FRAMES,
            self.max_frames,
            self.fixture.probes.len(),
            self.fixture
                .probes
                .iter()
                .filter(|probe| probe.occluder_material.is_none())
                .count(),
            min.x,
            min.y,
            min.z,
            max.x,
            max.y,
            max.z,
            first,
        );
        let mut previous: Option<&Frame> = None;
        let mut all = Vec::new();
        let mut normal = Vec::new();
        let mut adjacent = Vec::new();
        let baseline_revisions = self.baseline_revisions.expect("verified baseline");
        for verified in &self.verified {
            let Frame {
                draw,
                times,
                residency,
                cpu_geometry_bytes,
                reclaim,
                pending_after_submit,
                map_requested,
            } = &verified.frame;
            let (present_call, present_return) = times.presented.expect("real window present");
            let is_adjacent = draw.selection.is_transition()
                || previous.is_some_and(|f| f.draw.selection.is_transition());
            let class = if draw.selection == Selection::Baseline {
                "baseline"
            } else if is_adjacent {
                "edit_adjacent"
            } else {
                "normal"
            };
            let interval_ns = previous.map(|last| (times.start - last.times.start).as_nanos());
            if let Some(interval) = interval_ns {
                all.push(interval);
                if is_adjacent {
                    adjacent.push(interval);
                } else {
                    normal.push(interval);
                }
            }
            previous = Some(&verified.frame);
            println!(
                "gpu_edit_flow_frame frame={} edit={} class={} selection={} frame_start_ns={} interval_ns={} acquire_end_ns={} logic_start_ns={} extract_start_ns={} builds_start_ns={} prepare_start_ns={} prepare_end_ns={} gpu_ready_ns={} encode_start_ns={} submit_call_ns={} submit_ns={} after_submit_ns={} present_call_ns={} present_return_ns={} map_request_ns={} map_callback_ns={} verified_ns={} depth_reclaim_frame={} depth_poll_ns={} depth_waited={} depth_wait_ns={} pending_after_submit={} gpu_active_bytes={} gpu_building_bytes={} gpu_retired_bytes={} gpu_arena_bytes={} gpu_arena_pages={} gpu_uniform_bytes={} cpu_geometry_bytes={} geometry_upload_bytes={} uniform_upload_bytes={} gpu_pending_entities={} gpu_blocked_entities={} gpu_active_cells={} gpu_visible_cells={}",
                draw.number,
                draw.edit,
                class,
                draw.selection.label(),
                self.ns(times.start),
                fmt_optional(interval_ns),
                self.ns(times.entered),
                self.ns(times.logic),
                self.ns(times.extract),
                self.ns(times.builds),
                self.ns(times.prepare),
                self.ns(times.prepare_end),
                self.ns(draw.prepared),
                self.ns(times.encode),
                self.ns(times.submit_call),
                self.ns(times.submitted),
                self.ns(times.after_submit),
                self.ns(present_call),
                self.ns(present_return),
                self.ns(*map_requested),
                self.ns(verified.callback_at),
                self.ns(verified.verified_at),
                fmt_optional(reclaim.prior_frame.map(u128::from)),
                reclaim.poll_time.as_nanos(),
                reclaim.wait_time.is_some(),
                reclaim.wait_time.unwrap_or_default().as_nanos(),
                pending_after_submit,
                residency.active_bytes,
                residency.building_bytes,
                residency.retired_bytes,
                residency.arena_bytes,
                residency.arena_pages,
                residency.resident_uniform_bytes,
                cpu_geometry_bytes,
                residency.uploaded_bytes_this_frame,
                residency.uniform_bytes_this_frame,
                residency.pending_entities,
                residency.blocked_entities,
                residency.active_cells,
                residency.visible_cells,
            );
            for (i, probe) in self.fixture.probes.iter().enumerate() {
                let (old_rev, new_rev, old_surface_material, new_surface_material) =
                    if draw.edit == 0 {
                        (
                            baseline_revisions[i],
                            baseline_revisions[i],
                            BASE_MATERIAL,
                            BASE_MATERIAL,
                        )
                    } else {
                        let edit = &self.edits[draw.edit - 1];
                        (
                            edit.old_revisions[i],
                            edit.revision,
                            edit.old_material,
                            edit.material,
                        )
                    };
                let c = probe.cell.0;
                let v = probe.voxel;
                let [x, y] = probe.pixel;
                let old_material = probe.occluder_material.unwrap_or(old_surface_material);
                let new_material = probe.occluder_material.unwrap_or(new_surface_material);
                let occluder = fmt_optional(probe.occluder_material.map(u128::from));
                let [_, _, _, material] = verified.rgba[i];
                let cpu_rev = draw.cpu_revisions[i];
                let chosen_rev = draw.gpu_revisions[i];
                let rgba = |value| u32::from_be_bytes(value);
                println!(
                    "gpu_edit_flow_probe frame={} edit={} cell={},{},{} pixel={x},{y} voxel={},{},{} old_rev={old_rev} new_rev={new_rev} cpu_rev={cpu_rev} chosen_rev={chosen_rev} old_surface_material={old_surface_material} new_surface_material={new_surface_material} old_material={old_material} new_material={new_material} material={material} occluder_material={occluder} projected_pixels={} unoccluded_pixels={} old_rgba={:08x} new_rgba={:08x} rgba={:08x}",
                    draw.number,
                    draw.edit,
                    c.x,
                    c.y,
                    c.z,
                    v.x,
                    v.y,
                    v.z,
                    probe.projected_pixels,
                    probe.unoccluded_pixels,
                    rgba(material_rgba(old_material)),
                    rgba(material_rgba(new_material)),
                    rgba(verified.rgba[i]),
                );
            }
        }
        for (index, edit) in self.edits.iter().enumerate() {
            let edit_index = index + 1;
            let frame = edit.first_frame.expect("verified edit");
            let verified = &self.verified[(frame - first) as usize];
            let draw = &verified.frame.draw;
            let times = &verified.frame.times;
            let (present_call, present_return) = times.presented.expect("real window present");
            println!(
                "gpu_edit_flow_edit edit={edit_index} target_cells={} request_frame={} first_frame={frame} frames_to_new_draw={} prior_first_frame_pending={} source_revision={} revision={} request_ns={} logic_accept_ns={} cpu_publish_ns={} gpu_ready_ns={} submit_ns={} present_call_ns={} present_return_ns={} verified_ns={} logic_accept_latency_ns={} cpu_publish_latency_ns={} gpu_ready_latency_ns={} submit_latency_ns={} present_call_latency_ns={} present_return_latency_ns={} validation_latency_ns={}",
                self.fixture.probes.len(),
                edit.frame,
                frame - edit.frame,
                edit.prior_first_frame_pending,
                edit.source_revision,
                edit.revision,
                self.ns(edit.request),
                self.ns(edit.accepted),
                self.ns(edit.published),
                self.ns(draw.prepared),
                self.ns(times.submitted),
                self.ns(present_call),
                self.ns(present_return),
                self.ns(verified.verified_at),
                (edit.accepted - edit.request).as_nanos(),
                (edit.published - edit.request).as_nanos(),
                (draw.prepared - edit.request).as_nanos(),
                (times.submitted - edit.request).as_nanos(),
                (present_call - edit.request).as_nanos(),
                (present_return - edit.request).as_nanos(),
                (verified.verified_at - edit.request).as_nanos(),
            );
            edit.trace.print_record("gpu_edit_flow", edit_index);
        }
        for (class, intervals) in [
            ("all", &mut all),
            ("normal", &mut normal),
            ("edit_adjacent", &mut adjacent),
        ] {
            intervals.sort_unstable();
            println!(
                "gpu_edit_flow_intervals class={class} count={} p50_interval_ns={} p95_interval_ns={} p99_interval_ns={} max_interval_ns={}",
                intervals.len(),
                fmt_optional(percentile(intervals, 50)),
                fmt_optional(percentile(intervals, 95)),
                fmt_optional(percentile(intervals, 99)),
                fmt_optional(intervals.last().copied()),
            );
        }
        let peak_gpu = |field: fn(&ResidencyStats) -> u64| {
            self.verified
                .iter()
                .map(|f| field(&f.frame.residency))
                .max()
                .unwrap_or(0)
        };
        let peak_foreground = |field: fn(&ForegroundEditTrace) -> usize| {
            self.edits
                .iter()
                .map(|edit| field(&edit.trace))
                .max()
                .unwrap_or(0)
        };
        println!(
            "gpu_edit_flow_summary status=passed frames={} edits={} readbacks={} readback_pixels={} peak_depth={} depth_reclaims={} depth_waits={} depth_wait_ns={} same_frame_waits=0 final_drains=1 final_drain_ns={} prior_first_frame_pending_edits={} p50_interval_ns={} p95_interval_ns={} p99_interval_ns={} staging_bytes={} peak_gpu_active_bytes={} peak_gpu_building_bytes={} peak_gpu_retired_bytes={} peak_gpu_arena_bytes={} peak_gpu_uniform_bytes={} peak_cpu_geometry_bytes={} peak_geometry_upload_bytes={} peak_uniform_upload_bytes={} peak_foreground_snapshot_bytes_estimated={} peak_foreground_scratch_bytes_estimated={} peak_foreground_result_bytes_estimated={} peak_foreground_result_owned_bytes={}",
            self.submitted,
            self.verified_edits,
            self.verified.len(),
            self.verified.len() * self.fixture.probes.len(),
            self.peak_depth,
            self.verified
                .iter()
                .filter(|f| f.frame.reclaim.prior_frame.is_some())
                .count(),
            self.depth_waits,
            self.depth_wait_total.as_nanos(),
            self.final_drain_time.expect("final drain").as_nanos(),
            self.edits
                .iter()
                .filter(|edit| edit.prior_first_frame_pending)
                .count(),
            fmt_optional(percentile(&all, 50)),
            fmt_optional(percentile(&all, 95)),
            fmt_optional(percentile(&all, 99)),
            COPY_STRIDE * self.fixture.probes.len() as u64 * DEPTH as u64,
            peak_gpu(|stats| stats.active_bytes),
            peak_gpu(|stats| stats.building_bytes),
            peak_gpu(|stats| stats.retired_bytes),
            peak_gpu(|stats| stats.arena_bytes),
            peak_gpu(|stats| stats.resident_uniform_bytes),
            self.verified
                .iter()
                .map(|f| f.frame.cpu_geometry_bytes)
                .max()
                .unwrap_or(0),
            peak_gpu(|stats| stats.uploaded_bytes_this_frame),
            peak_gpu(|stats| stats.uniform_bytes_this_frame),
            peak_foreground(|trace| trace.snapshot_bytes_estimated),
            peak_foreground(|trace| trace.peak_scratch_bytes_estimated),
            peak_foreground(|trace| trace.result_bytes_estimated),
            peak_foreground(|trace| trace.result.owned_capacity_bytes),
        );
    }

    fn ns(&self, at: Instant) -> u128 {
        at.duration_since(self.epoch).as_nanos()
    }
}

/// GBuffer attachment A is RGBA8Unorm; both draw shaders encode this exact hash and material ID.
fn material_rgba(material: u8) -> [u8; 4] {
    let [r, g, b, _] = u32::from(material)
        .wrapping_mul(2_654_435_761)
        .to_le_bytes();
    [r, g, b, material]
}

fn percentile(sorted: &[u128], percent: usize) -> Option<u128> {
    (!sorted.is_empty()).then(|| sorted[(sorted.len() * percent).div_ceil(100) - 1])
}

//! Bounded replay evidence. Collect samples in memory; encode JSONL only on exit.

use std::{
    fmt::{self, Display, Write as _},
    fs::{File, OpenOptions, create_dir_all},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

use bootstarp_render::{BootError, GameResult};
use voxel_render::gpu::scene::{BatchUniformLayout, PrepareProfile, ResidencyStats};

use crate::demo::{
    AsyncEditReport, DEFAULT_SEED, DeferredEditSnapshot, ImmediateEditOutcome, ImmediateEditReport,
    gs0::{
        EDIT_TICKS, HARBOR_SCENE_VERSION, HARBOR_SPEED_MPS, KEYFRAMES, LAST_TICK, SCENE_VERSION,
        scene_fingerprint,
    },
};

use super::{
    capture::{FORMAT, HEIGHT, WIDTH},
    gs0_stats::StatsSummary,
    gs0_timing::GpuTimingReport,
    options::Experiments,
};

const EVIDENCE_NAME: &str = "evidence.jsonl";

#[derive(Clone, Copy)]
pub(super) struct CellSample {
    pub coord: [i32; 3],
    pub cpu_revision: Option<u64>,
    pub gpu_revision: Option<u64>,
    pub in_gpu_draw_list: bool,
}

#[derive(Clone, Copy)]
pub(super) struct CpuActiveArtifactSample {
    pub revision: u64,
    pub config_revision: u64,
    pub empty: bool,
}

pub(super) struct CpuActiveCellSample {
    pub coord: [i32; 3],
    pub artifact: Option<CpuActiveArtifactSample>,
}

pub(super) struct AsyncEditSample {
    pub edit_revisions: Option<(u64, u64)>,
    pub report: AsyncEditReport,
    pub cpu_active_cells: [CpuActiveCellSample; 4],
}

impl AsyncEditSample {
    fn write(&self, out: &mut dyn Write) -> io::Result<()> {
        let (edit_source, edit_target) = self
            .edit_revisions
            .map_or((None, None), |(source, target)| {
                (Some(source), Some(target))
            });
        write!(
            out,
            "{{\"edit_source_revision\":{},\"edit_target_revision\":{},\"submitted\":",
            JsonOption(edit_source),
            JsonOption(edit_target),
        )?;
        if let Some(submission) = &self.report.submitted {
            write!(
                out,
                "{{\"source_revision\":{},\"target_revision\":{},\"closure_cells\":{}}}",
                submission.source_revision, submission.target_revision, submission.touched_cells,
            )?;
        } else {
            write!(out, "null")?;
        }
        write!(out, ",\"received\":")?;
        if let Some(received) = &self.report.received {
            let (outcome, reason) = match received.outcome {
                ImmediateEditOutcome::Published => ("published", None),
                ImmediateEditOutcome::Deferred(_) => ("fallback", Some(received.outcome.as_str())),
            };
            let submission = &received.submission;
            write!(
                out,
                "{{\"source_revision\":{},\"target_revision\":{},\"closure_cells\":{},\
                 \"outcome\":\"{outcome}\",\"reason\":{},\"queue_wall_ns\":{},\
                 \"localize_wall_ns\":{},\"plan_wall_ns\":{},\"build_wall_ns\":{}}}",
                submission.source_revision,
                submission.target_revision,
                submission.touched_cells,
                JsonOption(reason.map(Quoted)),
                JsonOption(received.queue_wall.map(|d| d.as_nanos())),
                JsonOption(received.localize_wall.map(|d| d.as_nanos())),
                JsonOption(received.plan_wall.map(|d| d.as_nanos())),
                JsonOption(received.build_wall.map(|d| d.as_nanos())),
            )?;
        } else {
            write!(out, "null")?;
        }
        let admission_fallback = self
            .report
            .fallback
            .map(|reason| Quoted(ImmediateEditOutcome::Deferred(reason).as_str()));
        write!(
            out,
            ",\"admission_fallback_reason\":{},\"in_flight_revision\":{},\
             \"host_wall_ns\":{},\"cpu_active_cells\":[",
            JsonOption(admission_fallback),
            JsonOption(self.report.in_flight_revision),
            self.report.host_wall.as_nanos(),
        )?;
        for (index, cell) in self.cpu_active_cells.iter().enumerate() {
            if index != 0 {
                write!(out, ",")?;
            }
            write!(
                out,
                "{{\"coord\":{:?},\"revision\":{},\"config_revision\":{},\"empty\":{}}}",
                cell.coord,
                JsonOption(cell.artifact.map(|a| a.revision)),
                JsonOption(cell.artifact.map(|a| a.config_revision)),
                JsonOption(cell.artifact.map(|a| a.empty)),
            )?;
        }
        write!(out, "]}}")
    }
}

pub(super) struct SurfaceSample {
    pub size: [u32; 2],
    pub acquire_ns: u128,
    pub present_call_ns: u128,
    pub skipped: u64,
}

#[cfg_attr(test, derive(Default))]
pub(super) struct FrameSample {
    pub tick: u64,
    pub logical_revision: u64,
    pub render_geometry_revision: Option<u64>,
    pub cells: Vec<CellSample>,
    pub cpu_committed_groups: u64,
    pub gpu: ResidencyStats,
    pub cumulative_uploaded_cells: u64,
    pub cumulative_upload_activations: u64,
    pub logic_ns: u128,
    pub logic_done_offset_ns: u128,
    pub mesh_update_ns: u128,
    pub prepare_ns: u128,
    pub encode_ns: u128,
    pub submit_ns: u128,
    pub after_submit_ns: u128,
    pub gpu_ns: Option<u64>,
    pub frame_interval_ns: Option<u128>,
    pub endpoint_offset_ns: u128,
    pub surface: Option<SurfaceSample>,
    pub capture_copy_ns: Option<u128>,
    pub enqueued_capture: Option<String>,
    pub draw_list_vehicles: Option<usize>,
    pub batch_uniforms: bool,
    pub immediate_edit: Option<ImmediateEditReport>,
    pub deferred_edit_snapshot: Option<DeferredEditSnapshot>,
    pub prepare_profile: Option<PrepareProfile>,
}

impl FrameSample {
    fn write(&self, out: &mut dyn Write, async_edit: Option<&AsyncEditSample>) -> io::Result<()> {
        let Self {
            tick,
            logical_revision,
            render_geometry_revision,
            cells,
            cpu_committed_groups,
            gpu,
            cumulative_uploaded_cells,
            cumulative_upload_activations,
            logic_ns,
            logic_done_offset_ns,
            mesh_update_ns,
            prepare_ns,
            encode_ns,
            submit_ns,
            after_submit_ns,
            gpu_ns,
            frame_interval_ns,
            endpoint_offset_ns,
            surface,
            capture_copy_ns,
            enqueued_capture,
            draw_list_vehicles,
            batch_uniforms,
            immediate_edit,
            deferred_edit_snapshot,
            prepare_profile,
        } = self;
        let endpoint = if surface.is_some() {
            "window_present_call_returned"
        } else {
            "offscreen_submit_accepted"
        };
        write!(
            out,
            "{{\"record\":\"frame\",\"frame\":{tick},\"tick\":{tick},\
             \"logical_revision\":{logical_revision},\"render_geometry_revision\":{},\
             \"cpu_committed_groups\":{cpu_committed_groups},\
             \"endpoint\":\"{endpoint}\",\"endpoint_offset_ns\":{endpoint_offset_ns},\
             \"frame_interval_ns\":{},\"cpu_logic_ns\":{logic_ns},\
             \"logic_done_offset_ns\":{logic_done_offset_ns},\
             \"cpu_mesh_update_ns\":{mesh_update_ns},\"cpu_prepare_ns\":{prepare_ns},\
             \"cpu_encode_ns\":{encode_ns},\"cpu_submit_ns\":{submit_ns},\
             \"cpu_after_submit_ns\":{after_submit_ns},\"gpu_elapsed_ns\":{},\
             \"capture_copy_cpu_ns\":{},\"capture_copy_enqueued\":{},\"surface\":",
            JsonOption(*render_geometry_revision),
            JsonOption(*frame_interval_ns),
            JsonOption(*gpu_ns),
            JsonOption(*capture_copy_ns),
            JsonOption(enqueued_capture.as_deref().map(Quoted)),
        )?;
        if let Some(surface) = surface {
            write!(
                out,
                "{{\"size_px\":{:?},\"cpu_acquire_ns\":{},\"cpu_present_call_ns\":{},\
                 \"skips_since_last_frame\":{}}}",
                surface.size, surface.acquire_ns, surface.present_call_ns, surface.skipped,
            )?;
        } else {
            write!(out, "null")?;
        }
        write!(
            out,
            ",\"gpu_residency\":{{\"geometry_upload_enqueued_bytes\":{},\
             \"uniform_upload_enqueued_bytes\":{},\"active_bytes\":{},\"building_bytes\":{},\
             \"retired_bytes\":{},\"arena_capacity_bytes\":{},\"arena_pages\":{},\
             \"arena_page_creations\":{},\"resident_uniform_bytes\":{},\"pending_entities\":{},\
             \"blocked_entities\":{},\"active_cells\":{},\"draw_list_cells\":{},\
             \"cumulative_uploaded_cells\":{cumulative_uploaded_cells},\
             \"cumulative_upload_activations\":{cumulative_upload_activations}",
            gpu.uploaded_bytes_this_frame,
            gpu.uniform_bytes_this_frame,
            gpu.active_bytes,
            gpu.building_bytes,
            gpu.retired_bytes,
            gpu.arena_bytes,
            gpu.arena_pages,
            gpu.arena_page_creations,
            gpu.resident_uniform_bytes,
            gpu.pending_entities,
            gpu.blocked_entities,
            gpu.active_cells,
            gpu.visible_cells,
        )?;
        if *batch_uniforms {
            write!(
                out,
                ",\"uniform_batch\":{{\"logical_writes\":{},\"queue_write_calls\":{},\
                 \"allocated_pages\":{},\"used_slots\":{},\"fallback_cells\":{},\"fallback_writes\":{}}}",
                gpu.uniform_writes_this_frame,
                gpu.uniform_write_calls_this_frame,
                gpu.uniform_batch_pages,
                gpu.uniform_batch_used_slots,
                gpu.uniform_pool_fallback_cells,
                gpu.uniform_pool_fallback_writes_this_frame,
            )?;
        }
        write!(out, "}},\"edited_cells\":[")?;
        for (index, cell) in cells.iter().enumerate() {
            if index != 0 {
                write!(out, ",")?;
            }
            write!(
                out,
                "{{\"coord\":{:?},\"cpu_published_revision\":{},\
                 \"gpu_active_revision\":{},\"in_gpu_draw_list\":{}}}",
                cell.coord,
                JsonOption(cell.cpu_revision),
                JsonOption(cell.gpu_revision),
                cell.in_gpu_draw_list,
            )?;
        }
        write!(out, "]")?;
        if let Some(vehicles) = draw_list_vehicles {
            write!(out, ",\"draw_list_vehicles\":{vehicles}")?;
        }
        if let Some(report) = immediate_edit {
            let (outcome, reason) = match report.outcome {
                ImmediateEditOutcome::Published => ("hit", None),
                ImmediateEditOutcome::Deferred(_) => {
                    ("fallback", Some(Quoted(report.outcome.as_str())))
                }
            };
            write!(
                out,
                ",\"immediate_edit\":{{\"outcome\":\"{outcome}\",\"reason\":{},\"accepted_cells\":{},\"host_wall_ns\":{}}}",
                JsonOption(reason),
                report.touched_cells,
                report.elapsed.as_nanos(),
            )?;
        }
        if let Some(DeferredEditSnapshot {
            phase,
            logical_revision,
            published_revision,
            target_revision,
            pending_next,
            oldest_demand_age,
            discovery_queued,
            discovering,
            preparing_pages,
            waiting_build_or_result_groups,
            waiting_dependency_groups,
            validation_or_publication_groups,
        }) = deferred_edit_snapshot
        {
            write!(
                out,
                ",\"deferred_edit_snapshot\":{{\"phase\":{},\"logical_revision\":{logical_revision},\
                 \"published_revision\":{},\"target_revision\":{},\"pending_next\":{pending_next},\
                 \"oldest_demand_age_ns\":{},\"discovery_queued\":{discovery_queued},\"discovering\":{discovering},\
                 \"preparing_pages\":{preparing_pages},\"waiting_build_or_result_groups\":{waiting_build_or_result_groups},\
                 \"waiting_dependency_groups\":{waiting_dependency_groups},\
                 \"validation_or_publication_groups\":{validation_or_publication_groups}}}",
                Quoted(phase.as_str()),
                JsonOption(*published_revision),
                JsonOption(*target_revision),
                JsonOption(oldest_demand_age.map(|age| age.as_nanos())),
            )?;
        }
        if let Some(PrepareProfile {
            residency_ns,
            frustum_traversal_ns,
            uniform_pack_ns,
            queue_write_ns,
            draw_list_ns,
            draw_sort_ns,
            uniform_writes,
            queue_write_calls,
            queue_write_bytes,
            traversed_cells,
            visible_cells,
        }) = prepare_profile
        {
            write!(
                out,
                ",\"prepare_profile\":{{\"residency_ns\":{residency_ns},\
                 \"frustum_traversal_ns\":{frustum_traversal_ns},\"uniform_pack_ns\":{uniform_pack_ns},\
                 \"queue_write_ns\":{queue_write_ns},\"draw_list_ns\":{draw_list_ns},\"draw_sort_ns\":{draw_sort_ns},\
                 \"uniform_writes\":{uniform_writes},\"queue_write_calls\":{queue_write_calls},\
                 \"queue_write_bytes\":{queue_write_bytes},\"traversed_cells\":{traversed_cells},\
                 \"visible_cells\":{visible_cells}}}"
            )?;
        }
        if let Some(async_edit) = async_edit {
            write!(out, ",\"async_edits\":")?;
            async_edit.write(out)?;
        }
        writeln!(out, "}}")
    }
}

pub(super) struct HarborLoad {
    pub fleet: usize,
    pub fingerprint: u64,
    pub entity_count: usize,
    pub initial_occupied_blocks: u64,
    pub initial_occupied_voxels: u64,
    pub meshcell_cells_per_entity_limit: usize,
    pub meshcell_page_watermarks_limit: usize,
    pub meshcell_empty_cells_limit: usize,
}

pub(super) struct RunStart<'a> {
    pub origin: [f64; 3],
    pub requested_frames: u64,
    pub adapter: &'a wgpu::AdapterInfo,
    pub features: wgpu::Features,
    pub window: Option<&'a wgpu::SurfaceConfiguration>,
    pub capture: bool,
    pub warmup_deadline_s: u64,
    pub harbor: Option<&'a HarborLoad>,
    pub gpu_timing: bool,
    pub experiments: Experiments,
    pub batch_uniform_layout: Option<BatchUniformLayout>,
}

impl RunStart<'_> {
    fn header(&self) -> String {
        let adapter = self.adapter;
        let mode = if self.window.is_some() {
            "window"
        } else {
            "offscreen"
        };
        let build = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        let (schema, replay, scene_version, fingerprint, timing_mode) = match self.harbor {
            Some(harbor) => (
                2,
                "GS0.2",
                HARBOR_SCENE_VERSION,
                harbor.fingerprint,
                if self.gpu_timing {
                    "requested"
                } else {
                    "disabled"
                },
            ),
            None => (
                1,
                "GS0.1",
                SCENE_VERSION,
                scene_fingerprint(),
                "not_measured",
            ),
        };
        let mut header = format!(
            "{{\"record\":\"run_start\",\"schema\":{schema},\"replay\":\"{replay}\",\"frontend\":\"MeshCell\",\
             \"seed\":{DEFAULT_SEED},\"scene_version\":{scene_version},\
             \"scene_fingerprint_fnv1a64\":\"{fingerprint:016x}\",\"package_version\":{},\"build\":\"{build}\",\
             \"origin_meters\":{:?},\"mode\":\"{mode}\",\"first_tick\":0,\"full_last_tick\":{LAST_TICK},\
             \"simulation_tick_hz\":60,\"maximum_wall_tick_hz\":60,\"catch_up\":false,\
             \"requested_frames\":{},\"warmup_deadline_s\":{},\
             \"output_px\":[{WIDTH},{HEIGHT}],\"output_format\":\"{FORMAT:?}\",\
             \"capture_enabled\":{},\"keyframe_ticks\":{KEYFRAMES:?},\
             \"gpu_timing\":\"{timing_mode}\",\"display_scanout\":\"not_measured\",\
             \"wall_offset_origin\":\"start_of_first_measured_logic_step\",\
             \"frame_interval_scope\":\"endpoint_to_endpoint_including_pacing_acquire_and_host_work\",\
             \"encode_scope\":\"command_encoder_through_finish_scene_resolve_and_optional_window_blit\",\
             \"capture_scope\":\"separate_copy_submission_after_endpoint; readback_after_sampling; exclude_capture_runs_from_performance_baseline\",\
             \"cell_revision_scope\":\"nonempty_artifact_revision_not_entity_revision; null_means_no_artifact; draw_list_is_not_pixel_visibility\",\
             \"arena_scope\":\"geometry_backing_buffer_capacity_not_physical_vram\",\
             \"device\":{{\"name\":{},\"backend\":\"{:?}\",\"type\":\"{:?}\",\
             \"vendor_id\":{},\"device_id\":{},\"driver\":{},\"driver_info\":{},\"features\":{}}},\
             \"surface\":",
            Quoted(env!("CARGO_PKG_VERSION")),
            self.origin,
            self.requested_frames,
            self.warmup_deadline_s,
            self.capture,
            Quoted(&adapter.name),
            adapter.backend,
            adapter.device_type,
            adapter.vendor,
            adapter.device,
            Quoted(&adapter.driver),
            Quoted(&adapter.driver_info),
            Quoted(&format!("{:?}", self.features)),
        );
        if let Some(window) = self.window {
            write!(
                header,
                "{{\"initial_size_px\":[{},{}],\"format\":\"{:?}\",\"present_mode\":\"{:?}\"}}",
                window.width, window.height, window.format, window.present_mode,
            )
            .unwrap();
        } else {
            header.push_str("null");
        }
        header.push_str(",\"edits\":[");
        for (index, &(tick, name)) in EDIT_TICKS.iter().enumerate() {
            let separator = if index == 0 { "" } else { "," };
            write!(
                header,
                "{separator}{{\"tick\":{tick},\"event\":{}}}",
                Quoted(name)
            )
            .unwrap();
        }
        header.push(']');
        if let Some(harbor) = self.harbor {
            let timing_scope = if self.window.is_some() {
                "scene_resolve_window_blit"
            } else {
                "scene_resolve"
            };
            write!(
                header,
                ",\"scene\":\"industrial_harbor\",\"fleet\":{},\"entity_count\":{},\
                 \"initial_occupied_blocks\":{},\"initial_occupied_voxels\":{},\
                 \"meshcell_cells_per_entity_limit\":{},\"meshcell_page_watermarks_limit\":{},\
                 \"meshcell_empty_cells_limit\":{},\
                 \"main_ship_velocity_mps\":[0,{HARBOR_SPEED_MPS},0],\
                 \"transport_velocity_mps\":[0,-{HARBOR_SPEED_MPS},0],\
                 \"main_ship_yaw_rate_rad_s\":0,\
                 \"draw_list_vehicles_scope\":\"distinct_render_handles_excluding_port; not_pixel_visibility\",\
                 \"gpu_timing_scope\":\"{timing_scope}\"",
                harbor.fleet,
                harbor.entity_count,
                harbor.initial_occupied_blocks,
                harbor.initial_occupied_voxels,
                harbor.meshcell_cells_per_entity_limit,
                harbor.meshcell_page_watermarks_limit,
                harbor.meshcell_empty_cells_limit,
            )
            .unwrap();
        }
        let Experiments {
            fast_edits,
            async_edits,
            profile_phases,
            batch_uniforms,
        } = self.experiments;
        if fast_edits || async_edits || profile_phases || batch_uniforms {
            write!(
                header,
                ",\"experiments\":{{\"fast_edits\":{fast_edits},\"profile_phases\":{profile_phases},\
                 \"batch_uniforms\":{batch_uniforms},\"diagnostic_only\":{profile_phases}"
            )
            .unwrap();
            if async_edits {
                header.push_str(concat!(
                    ",\"async_edits\":true",
                    ",\"async_edit_sample_scope\":\"receive_then_attempt_once_per_measured_tick_before_deferred_pump; cpu_active_cells_after_pump\"",
                    ",\"async_edit_time_scope\":\"host_wall_ns_is_handoff_call_only; cpu_mesh_update_ns_includes_handoff_pump_and_sample; queue_wall_ns_is_before_enqueue_to_worker_entry; localize_plan_build_are_worker_elapsed_wall_time_not_cpu_time\"",
                    ",\"async_edit_cell_scope\":\"closure_cells_counts_admitted_members_including_empty; cpu_active_cells_are_artifacts_including_empty; null_means_no_artifact\"",
                ));
            }
            if profile_phases {
                header.push_str(concat!(
                    ",\"deferred_sample_point\":\"after_deferred_pump\"",
                    ",\"prepare_time_scope\":\"sampled_host_wall_time_not_kernel_time\"",
                ));
            }
            if let Some(layout) = &self.batch_uniform_layout {
                write!(
                    header,
                    ",\"batch_uniform_layout\":{{\"record_bytes\":{},\"offset_alignment_bytes\":{},\
                     \"stride_bytes\":{},\"slots_per_page\":{},\"page_bytes\":{},\"max_pool_bytes\":{}}}",
                    layout.record_bytes,
                    layout.offset_alignment_bytes,
                    layout.stride_bytes,
                    layout.slots_per_page,
                    layout.page_bytes,
                    layout.max_pool_bytes,
                )
                .unwrap();
            }
            header.push('}');
        }
        header.push('}');
        header
    }
}

pub(super) struct HarborRunEnd<'a> {
    pub last_frame_converged: Option<bool>,
    pub stats: &'a StatsSummary,
    pub gpu_timing: Option<&'a GpuTimingReport>,
}

pub(super) struct AsyncEditEnd {
    pub in_flight_revision: Option<u64>,
}

pub(super) struct RunEnd<'a> {
    pub status: &'static str,
    pub error: Option<&'a str>,
    pub warmup_pumps: u64,
    pub warmup_ns: u128,
    pub initial_snapshot_ready: bool,
    pub surface_skips: u64,
    pub cpu_content_converged: bool,
    pub latest_cpu_publication_gpu_active_at_last_frame: Option<bool>,
    pub last_render_submission_completed: Option<bool>,
    pub capture_status: &'static str,
    pub capture_error: Option<&'a str>,
    pub async_edits: Option<AsyncEditEnd>,
    pub harbor: Option<HarborRunEnd<'a>>,
}

impl RunEnd<'_> {
    fn write(&self, out: &mut dyn Write, frames: &[FrameSample]) -> io::Result<()> {
        let captures = frames
            .iter()
            .filter(|f| f.enqueued_capture.is_some())
            .count();
        write!(
            out,
            "{{\"record\":\"run_end\",\"status\":{},\"error\":{},\"frames\":{},\"last_tick\":{},\
             \"initial_snapshot_ready\":{},\"warmup_pumps\":{},\"warmup_wall_ns\":{},\
             \"surface_skips\":{},\"cpu_content_converged_at_end\":{},\
             \"latest_cpu_publication_gpu_active_at_last_frame\":{},\
             \"last_render_submission_completed\":{},\
             \"capture_copies_enqueued\":{captures},\"capture_status\":{},\"capture_error\":{}",
            Quoted(self.status),
            JsonOption(self.error.map(Quoted)),
            frames.len(),
            JsonOption(frames.last().map(|f| f.tick)),
            self.initial_snapshot_ready,
            self.warmup_pumps,
            self.warmup_ns,
            self.surface_skips,
            self.cpu_content_converged,
            JsonOption(self.latest_cpu_publication_gpu_active_at_last_frame),
            JsonOption(self.last_render_submission_completed),
            Quoted(self.capture_status),
            JsonOption(self.capture_error.map(Quoted)),
        )?;
        if let Some(harbor) = &self.harbor {
            write!(
                out,
                ",\"last_frame_converged\":{},\"stats\":",
                JsonOption(harbor.last_frame_converged),
            )?;
            harbor.stats.write_json(out)?;
            write!(out, ",\"gpu_timing\":{}", JsonOption(harbor.gpu_timing))?;
        }
        if let Some(async_edits) = &self.async_edits {
            write!(
                out,
                ",\"async_edits\":{{\"in_flight_revision_at_end\":{}}}",
                JsonOption(async_edits.in_flight_revision),
            )?;
        }
        writeln!(out, "}}")
    }
}

pub(super) struct Evidence {
    output: JsonLines,
    header: String,
}

impl Evidence {
    pub fn new(directory: Option<&Path>, start: RunStart<'_>) -> GameResult<Self> {
        Ok(Self {
            output: JsonLines::reserve(directory, "GS0")?,
            header: start.header(),
        })
    }

    pub fn dump(
        self,
        frames: &[FrameSample],
        async_frames: Option<&[AsyncEditSample]>,
        end: RunEnd<'_>,
    ) -> GameResult {
        if async_frames.is_some_and(|samples| samples.len() < frames.len()) {
            return Err(BootError::Generic(
                "GS0 async evidence is missing a measured tick".into(),
            ));
        }
        self.output.dump(end.status, |out| {
            writeln!(out, "{}", self.header)?;
            for (index, frame) in frames.iter().enumerate() {
                // A failed render can leave a handoff sample without a frame endpoint.
                frame.write(out, async_frames.map(|samples| &samples[index]))?;
            }
            end.write(out, frames)
        })
    }
}

/// Shared no-overwrite sink. A frontend supplies its own header and records.
pub(super) struct JsonLines {
    file: Option<(PathBuf, File)>,
    label: &'static str,
}

impl JsonLines {
    pub fn reserve(directory: Option<&Path>, label: &'static str) -> GameResult<Self> {
        let file = if let Some(directory) = directory {
            create_dir_all(directory)?;
            let path = directory.join(EVIDENCE_NAME);
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| {
                    BootError::Generic(format!("{label} evidence {}: {e}", path.display()))
                })?;
            Some((path, file))
        } else {
            None
        };
        Ok(Self { file, label })
    }

    pub fn dump(
        self,
        status: &str,
        records: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> GameResult {
        let write = |out: &mut dyn Write| -> io::Result<()> {
            records(out)?;
            out.flush()
        };
        match self.file {
            Some((path, file)) => {
                write(&mut BufWriter::new(file)).map_err(|e| {
                    BootError::Generic(format!(
                        "{} write evidence {}: {e}",
                        self.label,
                        path.display()
                    ))
                })?;
                eprintln!("{} {status}: {}", self.label, path.display());
            }
            None => write(&mut BufWriter::new(io::stdout().lock()))?,
        }
        Ok(())
    }
}

pub(super) struct JsonOption<T>(pub Option<T>);

impl<T: Display> Display for JsonOption<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("null"),
        }
    }
}

pub(super) struct Quoted<'a>(pub &'a str);

impl Display for Quoted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_char('"')?;
        for ch in self.0.chars() {
            match ch {
                '"' => f.write_str("\\\"")?,
                '\\' => f.write_str("\\\\")?,
                '\u{0}'..='\u{1f}' => write!(f, "\\u{:04x}", ch as u32)?,
                _ => f.write_char(ch)?,
            }
        }
        f.write_char('"')
    }
}

#[cfg(test)]
mod tests {
    use super::super::gs0_stats::{EditLog, summarize};
    use super::*;
    use crate::demo::{
        AsyncEditReception, AsyncEditSubmission, DeferredEditPhase, ImmediateEditFallback,
    };
    use bootstarp_render::scene::RenderHandle;
    use std::time::Duration;

    fn frame_line(sample: &FrameSample) -> String {
        frame_line_with_async(sample, None)
    }

    fn frame_line_with_async(sample: &FrameSample, async_edit: Option<&AsyncEditSample>) -> String {
        let mut line = Vec::new();
        sample.write(&mut line, async_edit).unwrap();
        String::from_utf8(line).unwrap()
    }

    #[test]
    fn json_has_valid_string_escapes_and_explicit_absence() {
        assert_eq!(Quoted("中\"\\\n\0").to_string(), r#""中\"\\\u000a\u0000""#);
        assert_eq!(JsonOption::<u64>(None).to_string(), "null");
        assert_eq!(JsonOption(Some(false)).to_string(), "false");
    }

    #[test]
    fn legacy_header_has_no_harbor_fields_and_new_header_describes_actual_load() {
        let adapter = wgpu::AdapterInfo {
            name: "test \"device\"".into(),
            vendor: 0,
            device: 0,
            device_type: wgpu::DeviceType::Other,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Metal,
            subgroup_min_size: 4,
            subgroup_max_size: 32,
            transient_saves_memory: None,
            limit_bucket: None,
        };
        let mut start = RunStart {
            origin: [0.0; 3],
            requested_frames: 1,
            adapter: &adapter,
            features: wgpu::Features::empty(),
            window: None,
            capture: false,
            warmup_deadline_s: 120,
            harbor: None,
            gpu_timing: false,
            experiments: Experiments::default(),
            batch_uniform_layout: None,
        };
        let legacy = start.header();
        assert!(legacy.starts_with(r#"{"record":"run_start","schema":1,"replay":"GS0.1""#));
        assert!(legacy.contains(r#""gpu_timing":"not_measured""#));
        assert!(!legacy.contains(r#""fleet":"#));
        assert!(!legacy.contains(r#""experiments":"#));

        let load = HarborLoad {
            fleet: 10,
            fingerprint: 0x1234,
            entity_count: 11,
            initial_occupied_blocks: 6546,
            initial_occupied_voxels: 999_999,
            meshcell_cells_per_entity_limit: 8192,
            meshcell_page_watermarks_limit: 8192,
            meshcell_empty_cells_limit: 8192,
        };
        start.harbor = Some(&load);
        let control = start.header();
        assert!(control.contains(r#""gpu_timing":"disabled""#));
        assert!(!control.contains(r#""experiments":"#));
        start.gpu_timing = true;
        let timed = start.header();
        assert!(timed.starts_with(r#"{"record":"run_start","schema":2,"replay":"GS0.2""#));
        for fragment in [
            r#""scene":"industrial_harbor","fleet":10,"entity_count":11"#,
            r#""scene_fingerprint_fnv1a64":"0000000000001234""#,
            r#""output_px":[2560,1440]"#,
            r#""initial_occupied_blocks":6546,"initial_occupied_voxels":999999"#,
            r#""meshcell_cells_per_entity_limit":8192,"meshcell_page_watermarks_limit":8192,"meshcell_empty_cells_limit":8192"#,
            r#""main_ship_velocity_mps":[0,40,0],"transport_velocity_mps":[0,-40,0]"#,
            r#""gpu_timing":"requested""#,
        ] {
            assert!(timed.contains(fragment), "{fragment}");
        }
        assert!(timed.ends_with(r#""gpu_timing_scope":"scene_resolve"}"#));

        start.experiments.fast_edits = true;
        let fast = start.header();
        let fast_tail = concat!(
            r#","experiments":{"fast_edits":true,"profile_phases":false,"#,
            r#""batch_uniforms":false,"diagnostic_only":false}}"#,
        );
        assert_eq!(fast.strip_suffix(fast_tail), timed.strip_suffix('}'));

        start.gpu_timing = false;
        start.experiments.fast_edits = false;
        start.experiments.profile_phases = true;
        let profile = start.header();
        let diagnostic_tail = concat!(
            r#","experiments":{"fast_edits":false,"profile_phases":true,"#,
            r#""batch_uniforms":false,"diagnostic_only":true,"#,
            r#""deferred_sample_point":"after_deferred_pump","#,
            r#""prepare_time_scope":"sampled_host_wall_time_not_kernel_time"}}"#,
        );
        assert_eq!(
            profile.strip_suffix(diagnostic_tail),
            control.strip_suffix('}')
        );

        start.experiments = Experiments {
            batch_uniforms: true,
            ..Experiments::default()
        };
        start.batch_uniform_layout = Some(BatchUniformLayout {
            record_bytes: 144,
            offset_alignment_bytes: 256,
            stride_bytes: 256,
            slots_per_page: 128,
            page_bytes: 32768,
            max_pool_bytes: 4 * 1024 * 1024,
        });
        let batch_tail = concat!(
            r#","experiments":{"fast_edits":false,"profile_phases":false,"#,
            r#""batch_uniforms":true,"diagnostic_only":false,"batch_uniform_layout":{"#,
            r#""record_bytes":144,"offset_alignment_bytes":256,"stride_bytes":256,"#,
            r#""slots_per_page":128,"page_bytes":32768,"max_pool_bytes":4194304}}}"#,
        );
        assert_eq!(
            start.header().strip_suffix(batch_tail),
            control.strip_suffix('}')
        );

        start.experiments.async_edits = true;
        let asynchronous = start.header();
        assert!(
            asynchronous
                .contains(r#""batch_uniforms":true,"diagnostic_only":false,"async_edits":true"#)
        );
        assert!(asynchronous.contains("queue_wall_ns_is_before_enqueue_to_worker_entry"));
        assert!(asynchronous.contains("worker_elapsed_wall_time_not_cpu_time"));
        assert!(
            asynchronous.ends_with(
                r#""slots_per_page":128,"page_bytes":32768,"max_pool_bytes":4194304}}}"#
            )
        );
    }

    #[test]
    fn frame_and_run_end_extend_only_new_evidence_and_emit_explicit_absence() {
        let mut bytes = Vec::new();
        let mut sample = FrameSample::default();
        sample.write(&mut bytes, None).unwrap();
        let line = std::str::from_utf8(&bytes).unwrap();
        assert!(line.contains(r#""gpu_elapsed_ns":null"#));
        assert!(!line.contains("draw_list_vehicles"));

        sample.gpu_ns = Some(3120);
        sample.draw_list_vehicles = Some(0);
        bytes.clear();
        sample.write(&mut bytes, None).unwrap();
        let line = std::str::from_utf8(&bytes).unwrap();
        assert!(line.contains(r#""gpu_elapsed_ns":3120"#));
        assert!(
            line.trim_end()
                .ends_with(r#""edited_cells":[],"draw_list_vehicles":0}"#)
        );

        let mut end = RunEnd {
            status: "truncated",
            error: None,
            warmup_pumps: 1,
            warmup_ns: 5000,
            initial_snapshot_ready: true,
            surface_skips: 0,
            cpu_content_converged: true,
            latest_cpu_publication_gpu_active_at_last_frame: Some(true),
            last_render_submission_completed: Some(true),
            capture_status: "disabled",
            capture_error: None,
            async_edits: None,
            harbor: None,
        };
        bytes.clear();
        end.write(&mut bytes, std::slice::from_ref(&sample))
            .unwrap();
        let line = std::str::from_utf8(&bytes).unwrap();
        assert!(!line.contains(r#""stats":"#));
        assert!(line.trim_end().ends_with(r#""capture_error":null}"#));

        let stats = summarize(&[], &EditLog::default());
        end.harbor = Some(HarborRunEnd {
            last_frame_converged: Some(true),
            stats: &stats,
            gpu_timing: None,
        });
        bytes.clear();
        end.write(&mut bytes, std::slice::from_ref(&sample))
            .unwrap();
        let line = std::str::from_utf8(&bytes).unwrap();
        assert!(line.contains(r#""last_frame_converged":true,"stats":{"#));
        assert!(line.trim_end().ends_with(r#"},"gpu_timing":null}"#));

        end.cpu_content_converged = false;
        end.harbor.as_mut().unwrap().last_frame_converged = Some(false);
        end.async_edits = Some(AsyncEditEnd {
            in_flight_revision: Some(2),
        });
        sample.tick = 120;
        bytes.clear();
        end.write(&mut bytes, std::slice::from_ref(&sample))
            .unwrap();
        let line = std::str::from_utf8(&bytes).unwrap();
        assert!(line.contains(r#""status":"truncated""#));
        assert!(line.contains(r#""last_tick":120"#));
        assert!(line.contains(r#""cpu_content_converged_at_end":false"#));
        assert!(line.contains(r#""last_frame_converged":false"#));
        assert!(
            line.trim_end()
                .ends_with(r#""async_edits":{"in_flight_revision_at_end":2}}"#)
        );

        end.async_edits.as_mut().unwrap().in_flight_revision = None;
        bytes.clear();
        end.write(&mut bytes, std::slice::from_ref(&sample))
            .unwrap();
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .trim_end()
                .ends_with(r#""async_edits":{"in_flight_revision_at_end":null}}"#)
        );
    }

    fn async_frame_sample() -> AsyncEditSample {
        AsyncEditSample {
            edit_revisions: Some((1, 2)),
            report: AsyncEditReport {
                submitted: Some(AsyncEditSubmission {
                    entity: RenderHandle {
                        slot: 0,
                        generation: 0,
                    },
                    source_revision: 1,
                    target_revision: 2,
                    touched_cells: 4,
                }),
                received: None,
                fallback: None,
                in_flight_revision: Some(2),
                host_wall: Duration::from_nanos(16),
            },
            cpu_active_cells: std::array::from_fn(|index| CpuActiveCellSample {
                coord: [index as i32, 0, 0],
                artifact: (index != 3).then_some(CpuActiveArtifactSample {
                    revision: 1,
                    config_revision: 0,
                    empty: index == 2,
                }),
            }),
        }
    }

    #[test]
    fn async_submission_is_not_cpu_publication_and_preserves_old_frame_fields() {
        let frame = FrameSample {
            tick: 120,
            logical_revision: 2,
            render_geometry_revision: Some(1),
            mesh_update_ns: 20,
            ..FrameSample::default()
        };
        let old = frame_line(&frame);
        assert!(old.contains(r#""logical_revision":2,"render_geometry_revision":1"#));
        assert!(old.contains(r#""cpu_mesh_update_ns":20"#));
        let sample = async_frame_sample();
        let tail = concat!(
            r#","async_edits":{"edit_source_revision":1,"edit_target_revision":2,"#,
            r#""submitted":{"source_revision":1,"target_revision":2,"closure_cells":4},"#,
            r#""received":null,"admission_fallback_reason":null,"in_flight_revision":2,"#,
            r#""host_wall_ns":16,"cpu_active_cells":["#,
            r#"{"coord":[0, 0, 0],"revision":1,"config_revision":0,"empty":false},"#,
            r#"{"coord":[1, 0, 0],"revision":1,"config_revision":0,"empty":false},"#,
            r#"{"coord":[2, 0, 0],"revision":1,"config_revision":0,"empty":true},"#,
            r#"{"coord":[3, 0, 0],"revision":null,"config_revision":null,"empty":null}]}}"#,
        );
        assert_eq!(
            frame_line_with_async(&frame, Some(&sample))
                .trim_end()
                .strip_suffix(tail),
            old.strip_suffix("}\n"),
        );
    }

    #[test]
    fn async_reception_is_independent_of_current_tick_admission() {
        let frame = FrameSample {
            tick: 121,
            logical_revision: 2,
            render_geometry_revision: Some(2),
            ..FrameSample::default()
        };
        let mut sample = async_frame_sample();
        sample.edit_revisions = None;
        sample.report.in_flight_revision = None;
        let submission = sample.report.submitted.take().unwrap();
        sample.report.received = Some(AsyncEditReception {
            submission,
            outcome: ImmediateEditOutcome::Published,
            queue_wall: Some(Duration::from_nanos(9)),
            localize_wall: Some(Duration::from_nanos(11)),
            plan_wall: Some(Duration::from_nanos(13)),
            build_wall: Some(Duration::from_nanos(25)),
        });
        let idle = frame_line_with_async(&frame, Some(&sample));
        assert!(idle.contains(concat!(
            r#""edit_source_revision":null,"edit_target_revision":null,"submitted":null,"#,
            r#""received":{"source_revision":1,"target_revision":2,"closure_cells":4,"#,
            r#""outcome":"published","reason":null,"queue_wall_ns":9,"localize_wall_ns":11,"#,
            r#""plan_wall_ns":13,"build_wall_ns":25},"admission_fallback_reason":null,"in_flight_revision":null"#,
        )));

        sample.edit_revisions = Some((2, 3));
        sample.report.submitted = Some(AsyncEditSubmission {
            entity: sample.report.received.as_ref().unwrap().submission.entity,
            source_revision: 2,
            target_revision: 3,
            touched_cells: 2,
        });
        sample.report.in_flight_revision = Some(3);
        let overlapped = frame_line_with_async(&frame, Some(&sample));
        assert!(overlapped.contains(concat!(
            r#""edit_source_revision":2,"edit_target_revision":3,"#,
            r#""submitted":{"source_revision":2,"target_revision":3,"closure_cells":2},"#,
            r#""received":{"source_revision":1,"target_revision":2,"closure_cells":4,"#,
        )));
        assert!(overlapped.contains(r#""admission_fallback_reason":null,"in_flight_revision":3"#));

        sample.report.submitted = None;
        sample.report.in_flight_revision = None;
        sample.report.fallback = Some(ImmediateEditFallback::MissingBaseline);
        let received = sample.report.received.as_mut().unwrap();
        received.outcome =
            ImmediateEditOutcome::Deferred(ImmediateEditFallback::TargetRevisionMismatch);
        received.build_wall = None;
        let fallbacks = frame_line_with_async(&frame, Some(&sample));
        assert!(fallbacks.contains(concat!(
            r#""edit_source_revision":2,"edit_target_revision":3,"submitted":null,"#,
            r#""received":{"source_revision":1,"target_revision":2,"closure_cells":4,"#,
            r#""outcome":"fallback","reason":"target_revision_mismatch","queue_wall_ns":9,"#,
            r#""localize_wall_ns":11,"plan_wall_ns":13,"build_wall_ns":null},"#,
            r#""admission_fallback_reason":"missing_baseline","in_flight_revision":null"#,
        )));
    }

    #[test]
    fn experimental_frame_fields_leave_the_measured_endpoint_unchanged() {
        let mut sample = FrameSample {
            tick: 120,
            logical_revision: 4,
            endpoint_offset_ns: 150,
            mesh_update_ns: 33,
            surface: Some(SurfaceSample {
                size: [1280, 720],
                acquire_ns: 10,
                present_call_ns: 7,
                skipped: 0,
            }),
            ..FrameSample::default()
        };
        let control = frame_line(&sample);
        let original = control.strip_suffix("}\n").unwrap();
        assert!(
            original
                .contains(r#""endpoint":"window_present_call_returned","endpoint_offset_ns":150"#)
        );
        assert!(original.contains(r#""cpu_mesh_update_ns":33"#));

        sample.immediate_edit = Some(ImmediateEditReport {
            outcome: ImmediateEditOutcome::Published,
            touched_cells: 4,
            elapsed: Duration::from_nanos(14),
        });
        let hit_tail = r#","immediate_edit":{"outcome":"hit","reason":null,"accepted_cells":4,"host_wall_ns":14}}"#;
        assert_eq!(
            frame_line(&sample).trim_end().strip_suffix(hit_tail),
            Some(original)
        );

        sample.immediate_edit = Some(ImmediateEditReport {
            outcome: ImmediateEditOutcome::Deferred(ImmediateEditFallback::MissingBaseline),
            touched_cells: 0,
            elapsed: Duration::from_nanos(2),
        });
        sample.deferred_edit_snapshot = Some(DeferredEditSnapshot {
            phase: DeferredEditPhase::WaitingDependency,
            logical_revision: 4,
            published_revision: Some(2),
            target_revision: Some(3),
            pending_next: true,
            oldest_demand_age: Some(Duration::from_nanos(17)),
            discovery_queued: true,
            discovering: false,
            preparing_pages: 0,
            waiting_build_or_result_groups: 0,
            waiting_dependency_groups: 1,
            validation_or_publication_groups: 0,
        });
        sample.prepare_profile = Some(PrepareProfile {
            residency_ns: 1,
            frustum_traversal_ns: 2,
            uniform_pack_ns: 3,
            queue_write_ns: 4,
            draw_list_ns: 5,
            draw_sort_ns: 6,
            uniform_writes: 3,
            queue_write_calls: 3,
            queue_write_bytes: 432,
            traversed_cells: 7,
            visible_cells: 4,
        });
        let profile_tail = concat!(
            r#","immediate_edit":{"outcome":"fallback","reason":"missing_baseline","accepted_cells":0,"host_wall_ns":2}"#,
            r#","deferred_edit_snapshot":{"phase":"waiting_dependency","logical_revision":4,"published_revision":2,"#,
            r#""target_revision":3,"pending_next":true,"oldest_demand_age_ns":17,"discovery_queued":true,"#,
            r#""discovering":false,"preparing_pages":0,"waiting_build_or_result_groups":0,"#,
            r#""waiting_dependency_groups":1,"validation_or_publication_groups":0}"#,
            r#","prepare_profile":{"residency_ns":1,"frustum_traversal_ns":2,"uniform_pack_ns":3,"#,
            r#""queue_write_ns":4,"draw_list_ns":5,"draw_sort_ns":6,"uniform_writes":3,"queue_write_calls":3,"#,
            r#""queue_write_bytes":432,"traversed_cells":7,"visible_cells":4}}"#,
        );
        assert_eq!(
            frame_line(&sample).trim_end().strip_suffix(profile_tail),
            Some(original)
        );
    }

    #[test]
    fn batch_counts_do_not_replace_actual_transfer_and_resident_capacity() {
        let mut sample = FrameSample {
            gpu: ResidencyStats {
                uniform_bytes_this_frame: 544, // Two aligned slots (400 B) and one fallback (144 B).
                resident_uniform_bytes: 32912, // Full 32 KiB page and one fallback buffer.
                uniform_writes_this_frame: 3,
                uniform_write_calls_this_frame: 2,
                uniform_batch_pages: 1,
                uniform_batch_used_slots: 128,
                uniform_pool_fallback_cells: 1,
                uniform_pool_fallback_writes_this_frame: 1,
                ..ResidencyStats::default()
            },
            ..FrameSample::default()
        };
        let control = frame_line(&sample);
        sample.batch_uniforms = true;
        let batch = frame_line(&sample);
        let counts = concat!(
            r#","uniform_batch":{"logical_writes":3,"queue_write_calls":2,"allocated_pages":1,"#,
            r#""used_slots":128,"fallback_cells":1,"fallback_writes":1}"#,
        );
        assert!(batch.contains(counts));
        assert!(batch.contains(r#""uniform_upload_enqueued_bytes":544"#));
        assert!(batch.contains(r#""resident_uniform_bytes":32912"#));
        assert_eq!(batch.replacen(counts, "", 1), control);
    }
}

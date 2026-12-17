//! GPU-specific JSONL. Sample during replay; serialize only on exit.

use std::{
    fmt::{self, Display, Write as _},
    io::{self, Write},
};

use bootstarp_render::GameResult;
use voxel_render::gpu::{
    AntiAliasing, VoxelView,
    compiled::{InputMode, SceneStats},
};

use crate::demo::{
    DEFAULT_SEED,
    gs0::{EDIT_TICKS, HARBOR_SCENE_VERSION, SCENE_VERSION},
};

use super::{CapturePlan, JsonLines, RunOptions, Scenario, SurfaceSample, WARMUP_LIMIT, placement};
use crate::demo_host::{
    capture::{FORMAT, HEIGHT, WIDTH},
    gs0_evidence::{JsonOption, Quoted},
    gs0_timing::GpuTimingReport,
};

pub(super) struct Start(String);

impl Start {
    pub fn new(
        scenario: &Scenario,
        options: &RunOptions,
        requested_frames: u64,
        capture: CapturePlan,
        (adapter, features): (&wgpu::AdapterInfo, wgpu::Features),
        surface: Option<&wgpu::SurfaceConfiguration>,
        aa: AntiAliasing,
    ) -> Self {
        let world = &scenario.world;
        let ship = scenario.ship();
        let (replay, scene, scene_version) = if options.fleet.is_some() {
            ("GS0.2", "industrial_harbor", HARBOR_SCENE_VERSION)
        } else {
            ("GS0.1", "shipyard", SCENE_VERSION)
        };
        let build = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        let (mode, endpoint, gpu_scope) = if surface.is_some() {
            (
                "window",
                "present_call_return",
                "gbuffer_ssao_lighting_optional_aa_optional_overlay_through_window_blit",
            )
        } else {
            (
                "offscreen",
                "render_submit_return",
                "gbuffer_ssao_lighting_optional_aa_through_voxel_view_output_before_overlay",
            )
        };
        let ssao = VoxelView::DEFAULT_SSAO;
        let aa = aa.as_str();
        let gpu_input = options.gpu_input_name();
        let gpu_workspace = options.gpu_workspace_name();
        let gpu_gate = options.gpu_gate;
        let draw_mode = options.draw_mode.unwrap_or_default();
        let precise = options.precise;
        let stream_island = options.island != super::IslandMode::Off;
        let island_mode = options.island;
        let last_tick = options.last_tick();
        let island_offset = if island_mode.has_catalogue() {
            super::tour::A
        } else {
            super::ISLAND_OFFSET
        }
        .to_array();
        let input_upload_scope = match options.gpu_input {
            InputMode::Packed => {
                "submitted_packed_batch_words_and_node16_origins_only; includes_headers_brick_directory_256_entry_render_class_table_and_mixed_brick_payload; excludes_gpu_assembled_halos_poses_and_uniforms"
            }
            InputMode::Raw => {
                "submitted_cpu_assembled_raw_voxel_halos_and_node16_origins_only; excludes_poses_and_uniforms"
            }
        };
        let blocks: u64 = world
            .entities
            .iter()
            .map(|entity| u64::from(entity.model.occupied_blocks()))
            .sum();
        let voxels: u64 = world
            .entities
            .iter()
            .map(|entity| entity.model.occupied_voxels())
            .sum();
        let mut json = format!(
            "{{\"record\":\"run_start\",\"schema\":\"gs0-gpu-1\",\"frontend\":\"gpu_compiled\",\
             \"view\":\"workshop\",\"ssao\":{ssao},\"aa\":\"{aa}\",\"replay\":\"{replay}\",\"scene\":\"{scene}\",\"scene_version\":{scene_version},\
             \"draw_mode\":\"{draw_mode:?}\",\"scene_fingerprint_fnv1a64\":\"{:016x}\",\"seed\":{DEFAULT_SEED},\
             \"package_version\":{},\"build\":\"{build}\",\"origin_meters\":{:?},\
             \"entity_count\":{},\"fleet\":{},\"moving_craft\":{},\"main_ship_id\":{},\
             \"initial_logical_revision\":{},\"initial_occupied_blocks\":{blocks},\
             \"initial_occupied_voxels\":{voxels},\"precise_edits\":{precise},\
             \"gpu_gate\":{gpu_gate},\"stream_island\":{stream_island},\"island_offset_meters\":{island_offset:?},\"latest_geometry_published_scope\":\"foreground_draw_verified_at_dump; island_revision_is_separate\",\
             \"island_mode\":\"{island_mode:?}\",\"mode\":\"{mode}\",\"gpu_input\":\"{gpu_input}\",\"gpu_workspace\":\"{gpu_workspace}\",\"gpu_wave_depth\":{},\"first_tick\":0,\"full_last_tick\":{last_tick},\
             \"requested_frames\":{requested_frames},\"warmup_deadline_s\":{},\
             \"simulation_tick_hz\":60,\"maximum_wall_tick_hz\":60,\"catch_up\":false,\
             \"output_px\":[{WIDTH},{HEIGHT}],\"output_format\":\"{FORMAT:?}\",\
             \"capture_mode\":\"{}\",\"capture_ticks\":{:?},\"gpu_timing_requested\":{},\
             \"endpoint\":\"{endpoint}\",\"display_scanout\":\"not_measured\",\
             \"wall_offset_origin\":\"start_of_first_measured_logic_step\",\
             \"frame_interval_scope\":\"endpoint_to_endpoint_including_pacing_acquire_and_host_work\",\
             \"gpu_prepare_host_scope\":\"voxel_input_assembly_and_upload_gpu_compile_validation_publication_and_view_prepare; includes_synchronous_compile_waits\",\
             \"gpu_render_scope\":\"{gpu_scope}; excludes_compile_and_capture_copy\",\
             \"capture_scope\":\"after_endpoint_in_separate_copy_submission; readback_after_sampling\",\
             \"geometry_revision_scope\":\"published_source_revision_in_draw_snapshot; not_pixel_visibility_or_display_scanout\",\
             \"geometry_bytes_scope\":\"allocated_GPU_record_buffer_bytes; not_physical_vram\",\
             \"compiler_work_bytes_scope\":\"tracked_upper_bound_of_compiler_temporary_buffer_capacity; not_total_gpu_memory\",\
             \"compile_counters_scope\":\"cumulative_includes_warmup; frame_delta_covers_measured_frame_gpu_prepare_only\",\
             \"compile_host_scope\":\"host_wall_nanoseconds_and_call_counts; cumulative_includes_warmup_compile; frame_delta_covers_measured_prepare_only; excludes_draw_and_its_waits; not_device_time\",\
             \"compile_host_wait_scope\":\"explicit_blocking_wait_calls_only; excludes_nonblocking_poll\",\
             \"compile_host_submit_scope\":\"compile_and_compact_queue_submit_and_ticket_registration; calls_include_rejected_submissions\",\
             \"compile_backoffs_scope\":\"wave_capacity_backoffs_is_full_depth2_fifo_with_next_wave_pending; work_budget_backoffs_is_temporary_byte_reservation_pressure\",\
             \"compile_wave_peak_scope\":\"submitted_compile_tickets_not_yet_consumed_by_host_fifo; not_concurrent_device_execution\",\
             \"compile_prepare_peaks_scope\":\"observed_during_the_measured_prepare; zero_if_no_compile_wave_submitted; not_delta_of_run_high_water\",\
             \"compile_batches_scope\":\"submitted_compiler_batches_including_faulted_candidates\",\
             \"compile_waves_scope\":\"submitted_compile_waves; one_tail_sync_point_per_wave; excludes_draw_record_compaction_submissions\",\
             \"compile_dispatches_scope\":\"submitted_mesh_compilation_and_draw_record_compaction_dispatches; includes_gather_in_packed\",\
             \"compile_input_upload_scope\":\"{input_upload_scope}\",\
             \"compile_gather_dispatches_scope\":\"submitted_gpu_neighborhood_assembly_dispatches; subset_of_dispatches; zero_in_raw\",\
             \"compile_packed_payload_bytes_scope\":\"uploaded_mixed_brick_payload_only; excludes_headers_brick_directory_render_class_table_and_origins; zero_in_raw\",\
             \"device\":{{\"name\":{},\"backend\":\"{:?}\",\"type\":\"{:?}\",\
             \"vendor_id\":{},\"device_id\":{},\"driver\":{},\"driver_info\":{},\"features\":{}}},\
             \"surface\":",
            scenario.replay.scene_fingerprint(),
            Quoted(env!("CARGO_PKG_VERSION")),
            world.origin.to_array(),
            world.entities.len(),
            JsonOption(options.fleet),
            scenario.replay.fleet_size(),
            ship.identity.0,
            ship.model.version(),
            options.gpu_wave_depth,
            WARMUP_LIMIT.as_secs(),
            capture.name(),
            capture.ticks(),
            options.gpu_timing,
            Quoted(&adapter.name),
            adapter.backend,
            adapter.device_type,
            adapter.vendor,
            adapter.device,
            Quoted(&adapter.driver),
            Quoted(&adapter.driver_info),
            Quoted(&format!("{features:?}")),
        );
        if let Some(surface) = surface {
            write!(
                json,
                "{{\"initial_size_px\":[{},{}],\"format\":\"{:?}\",\"present_mode\":\"{:?}\"}}",
                surface.width, surface.height, surface.format, surface.present_mode,
            )
            .unwrap();
        } else {
            json.push_str("null");
        }
        if let Some(mode) = options.fleet_orders {
            write!(json, ",\"fleet_orders\":{{\"mode\":\"{mode:?}\",\"craft\":100,\"cells\":16,\"columns\":[\"id\",\"cpu\",\"gpu\",\"action\",\"due\",\"held\",\"commit\"]}},\"scripted_edits\":[{{\"tick\":90,\"event\":\"place_voxel\"}},{{\"tick\":150,\"event\":\"dismantle_voxel\"}},{{\"tick\":240,\"event\":\"place_voxel\"}},{{\"tick\":330,\"event\":\"destroy_voxel\"}}]}}").unwrap();
            return Self(json);
        }
        if let Some(route) = options.staged {
            use super::placement::{Action, CELL, DUE, REMOVE_START, START};
            write!(
                json,
                ",\"placement\":{{\"cell\":{:?},\"start\":{START},\"due\":{DUE}}}",
                CELL.to_array()
            )
            .unwrap();
            if route != Action::Place {
                write!(
                    json,
                    ",\"removal\":{{\"start\":{REMOVE_START},\"due\":{},\"event\":\"{}\"}}",
                    placement::final_tick(route),
                    placement::event(route)
                )
                .unwrap();
            }
            write!(
                json,
                ",\"scripted_edits\":[{{\"tick\":{DUE},\"event\":\"place_voxel\"}}"
            )
            .unwrap();
            if route != Action::Place {
                write!(
                    json,
                    ",{{\"tick\":{},\"event\":\"{}\"}}",
                    placement::final_tick(route),
                    placement::event(route)
                )
                .unwrap();
            }
            json.push_str("]}");
            return Self(json);
        }
        if let Some(p) = options.pressure {
            write!(json, ",\"pressure\":{{\"craft\":{},\"pattern\":\"{:?}\",\"first\":1,\"last\":{},\"voxels_per_craft\":16}},\"scripted_edits\":[]}}", p.count, p.pattern, super::pressure::ACTIVE).unwrap();
            return Self(json);
        }
        json.push_str(",\"scripted_edits\":[");
        for (index, &(tick, event)) in EDIT_TICKS.iter().enumerate() {
            if index != 0 {
                json.push(',');
            }
            write!(json, "{{\"tick\":{tick},\"event\":{}}}", Quoted(event)).unwrap();
        }
        json.push_str("]}");
        Self(json)
    }

    pub fn dump(self, output: JsonLines, frames: &[FrameSample], end: End<'_>) -> GameResult {
        output.dump(end.status, |out| self.write(out, frames, end))
    }

    fn write(&self, out: &mut dyn Write, frames: &[FrameSample], end: End<'_>) -> io::Result<()> {
        writeln!(out, "{}", self.0)?;
        for frame in frames {
            frame.write(out)?;
        }
        end.write(out, frames)
    }
}

#[derive(Clone, Copy)]
struct CompileCounters {
    batches: u64,
    dispatches: u64,
    input_upload_bytes: u64,
    chunks: u64,
    faults: u64,
    gather_dispatches: u64,
    packed_payload_bytes: u64,
    compile_waves: u64,
}

impl From<&SceneStats> for CompileCounters {
    fn from(stats: &SceneStats) -> Self {
        Self {
            batches: stats.compile_batches,
            dispatches: stats.dispatches,
            input_upload_bytes: stats.input_bytes,
            chunks: stats.compiled_chunks,
            faults: stats.faults,
            gather_dispatches: stats.gather_dispatches,
            packed_payload_bytes: stats.packed_payload_bytes,
            compile_waves: stats.compile_waves,
        }
    }
}

impl CompileCounters {
    fn since(self, before: Self) -> Self {
        Self {
            batches: self.batches - before.batches,
            dispatches: self.dispatches - before.dispatches,
            input_upload_bytes: self.input_upload_bytes - before.input_upload_bytes,
            chunks: self.chunks - before.chunks,
            faults: self.faults - before.faults,
            gather_dispatches: self.gather_dispatches - before.gather_dispatches,
            packed_payload_bytes: self.packed_payload_bytes - before.packed_payload_bytes,
            compile_waves: self.compile_waves - before.compile_waves,
        }
    }
}

impl Display for CompileCounters {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "{{\"batches\":{},\"dispatches\":{},\"input_upload_bytes\":{},\"chunks\":{},\"faults\":{},\
             \"gather_dispatches\":{},\"packed_payload_bytes\":{},\"compile_waves\":{}}}",
            self.batches,
            self.dispatches,
            self.input_upload_bytes,
            self.chunks,
            self.faults,
            self.gather_dispatches,
            self.packed_payload_bytes,
            self.compile_waves,
        )
    }
}

struct CompileHostSample<'a> {
    after: &'a SceneStats,
    before: Option<&'a SceneStats>,
}

impl Display for CompileHostSample<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value =
            |field: fn(&SceneStats) -> u64| field(self.after) - self.before.map_or(0, field);
        write!(
            out,
            "{{\"cpu_pack_ns\":{},\"cpu_pack_calls\":{},\
             \"cpu_upload_encode_ns\":{},\"cpu_upload_encode_calls\":{},\
             \"cpu_submit_ns\":{},\"cpu_submit_calls\":{},\
             \"cpu_poll_ns\":{},\"compile_polls\":{},\"cpu_wait_ns\":{},\"compile_waits\":{},\
             \"cpu_consume_compact_ns\":{},\"cpu_consume_compact_calls\":{},\
             \"compact_waves\":{},\"wave_capacity_backoffs\":{},\"work_budget_backoffs\":{}}}",
            value(|s| s.cpu_pack_ns),
            value(|s| s.cpu_pack_calls),
            value(|s| s.cpu_upload_encode_ns),
            value(|s| s.cpu_upload_encode_calls),
            value(|s| s.cpu_submit_ns),
            value(|s| s.cpu_submit_calls),
            value(|s| s.cpu_poll_ns),
            value(|s| s.compile_polls),
            value(|s| s.cpu_wait_ns),
            value(|s| s.compile_waits),
            value(|s| s.cpu_consume_compact_ns),
            value(|s| s.cpu_consume_compact_calls),
            value(|s| s.compact_waves),
            value(|s| s.wave_capacity_backoffs),
            value(|s| s.work_budget_backoffs),
        )
    }
}

struct CompilePreparePeaks {
    waves_in_flight: u64,
    work_bytes: u64,
}

impl Display for CompilePreparePeaks {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "{{\"compile_waves_in_flight\":{},\"work_bytes\":{}}}",
            self.waves_in_flight, self.work_bytes,
        )
    }
}

pub(in crate::demo_host) struct CompilePrepareSample<'a> {
    before: &'a SceneStats,
    after: &'a SceneStats,
}

impl<'a> CompilePrepareSample<'a> {
    pub fn new(before: &'a SceneStats, after: &'a SceneStats) -> Self {
        Self { before, after }
    }

    fn counters(&self) -> CompileCounters {
        CompileCounters::from(self.after).since(CompileCounters::from(self.before))
    }

    fn host(&self) -> CompileHostSample<'_> {
        CompileHostSample {
            after: self.after,
            before: Some(self.before),
        }
    }

    fn peaks(&self) -> CompilePreparePeaks {
        // A pose-only prepare retains the last build's snapshot in SceneStats.
        // Peaks are not monotonic counters; do not subtract the run maxima.
        if self.before.compile_waves == self.after.compile_waves {
            return CompilePreparePeaks {
                waves_in_flight: 0,
                work_bytes: 0,
            };
        }
        CompilePreparePeaks {
            waves_in_flight: self.after.last_compile_peak_waves_in_flight,
            work_bytes: self.after.last_compile_peak_work_bytes,
        }
    }
}

impl Display for CompilePrepareSample<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "{{\"compile_delta\":{},\"compile_host_delta\":{},\"compile_prepare_peaks\":{}}}",
            self.counters(),
            self.host(),
            self.peaks(),
        )
    }
}

struct SceneSample<'a>(&'a SceneStats);

impl Display for SceneSample<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.0;
        let output = stats.output;
        write!(
            out,
            "{{\"publication_count\":{},\"resident_entities\":{},\"resident_pages\":{},\
             \"resident_chunks\":{},\"quads\":{},\"template_triangles\":{},\"geometry_bytes\":{},\
             \"stream_waves\":{},\"stream_geometry_bytes\":{},\
             \"gate_submitted\":{},\"gate_confirmed\":{},\"gate_fallbacks\":{},\"gate_geometry_bytes\":{},\"trim_geometry_bytes\":{},\
             \"peak_geometry_bytes\":{},\"peak_work_bytes\":{},\"last_gpu_fault_bits\":{},\"cumulative_compile\":{},\
             \"peak_compile_waves_in_flight\":{},\"cumulative_compile_host\":{},\
             \"validated_output\":{{\"batches\":{},\"empty_batches\":{},\"density_bins\":{:?},\
             \"quads\":{},\"slopes\":{},\"reserved_bytes\":{},\"max_batch_primitives\":{}}}}}",
            stats.revision,
            stats.entities,
            stats.pages,
            stats.chunks,
            stats.quads,
            stats.slopes,
            stats.geometry_bytes,
            stats.stream_waves,
            stats.stream_geometry_bytes,
            stats.gate_submitted,
            stats.gate_confirmed,
            stats.gate_fallbacks,
            stats.gate_geometry_bytes,
            stats.trim_geometry_bytes,
            stats.peak_geometry_bytes,
            stats.peak_work_bytes,
            stats.last_gpu_faults,
            CompileCounters::from(stats),
            stats.peak_compile_waves_in_flight,
            CompileHostSample {
                after: stats,
                before: None,
            },
            output.batches,
            output.empty_batches,
            output.density_bins,
            output.quads,
            output.slopes,
            output.reserved_bytes,
            output.max_batch_primitives,
        )
    }
}

#[derive(Default)]
pub(super) struct ResourcePeaks {
    resident_pages: usize,
    resident_chunks: usize,
    active_geometry_bytes: u64,
}

impl ResourcePeaks {
    pub fn observe(&mut self, stats: &SceneStats) {
        self.resident_pages = self.resident_pages.max(stats.pages);
        self.resident_chunks = self.resident_chunks.max(stats.chunks);
        self.active_geometry_bytes = self.active_geometry_bytes.max(stats.geometry_bytes);
    }
}

impl Display for ResourcePeaks {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "{{\"resident_pages\":{},\"resident_chunks\":{},\"active_geometry_bytes\":{}}}",
            self.resident_pages, self.resident_chunks, self.active_geometry_bytes
        )
    }
}

pub(super) struct PlacementSample {
    pub occupied: bool,
    pub action: Option<super::placement::Action>,
    pub flash: f32,
    pub held: bool,
    pub syncing: bool,
}

pub(super) struct FrameSample {
    pub fleet_sample: Option<super::orders::Sample>,
    pub placement: Option<PlacementSample>,
    pub pressure: Option<(super::pressure::Sample, usize)>,
    pub island_revision: Option<u64>,
    pub second_revision: Option<u64>,
    pub load: super::loading::Sample,
    pub load_host_ns: u128,
    pub tick: u64,
    pub logical_revision: u64,
    pub ship_geometry_revision: Option<u64>,
    pub latest_geometry_published: bool,
    pub edit_event: Option<&'static str>,
    pub ship_position: [f64; 3],
    pub camera_position: [f64; 3],
    pub gpu: SceneStats,
    pub gpu_before_prepare: SceneStats,
    pub logic_ns: u128,
    pub logical_done_offset_ns: u128,
    pub gpu_prepare_host_ns: u128,
    pub encode_ns: u128,
    pub submit_ns: u128,
    pub gpu_ns: Option<u64>,
    pub surface: Option<SurfaceSample>,
    pub endpoint_offset_ns: u128,
    pub frame_interval_ns: Option<u128>,
    pub capture_copy_ns: Option<u128>,
    pub capture: Option<String>,
}

impl FrameSample {
    fn write(&self, out: &mut dyn Write) -> io::Result<()> {
        let compile = CompilePrepareSample::new(&self.gpu_before_prepare, &self.gpu);
        let tour = self.load.tour;
        let d = self.load.demand;
        write!(
            out,
            "{{\"record\":\"frame\",\"tick\":{},\"ship_logical_revision\":{},\"ship_geometry_revision\":{},\
             \"latest_geometry_published\":{},\"edit_event\":{},\"ship_position_meters\":{:?},\
             \"island_revision\":{},\"island_source_voxels\":{},\"island_generation_ns\":{},\"island_plan_ns\":{},\
             \"second_island_revision\":{},\"load\":{{\"request\":{},\"started\":{},\"cancelled\":{},\"retired\":{},\"ready\":{},\"compiling\":{},\"queued\":{},\"rejected\":{},\"host_ns\":{}}},\
             \"tour\":{{\"third_revision\":{},\"edit\":{},\"exit\":{},\"cpu_done\":{},\"gpu_done\":{},\"released\":{},\"retiring_bytes\":{},\"slots\":{},\"frustum_mask\":{}}},\
             \"demand\":{{\"velocity\":{:?},\"wanted\":{},\"keep\":{},\"exit\":{},\"target\":{},\"reserved_bytes\":{},\"ready_bytes\":{},\"limit_bytes\":{},\"cancelled_gpu_done\":{}}},\
             \"camera_position_meters\":{:?},\"gpu_scene\":{},\"compile_delta\":{},\
             \"compile_host_delta\":{},\"compile_prepare_peaks\":{},\
             \"logic_ns\":{},\"logical_done_offset_ns\":{},\"gpu_prepare_host_ns\":{},\
             \"encode_ns\":{},\"submit_ns\":{},\"gpu_render_ns\":{},\"endpoint_offset_ns\":{},\
             \"frame_interval_ns\":{},\"capture_copy_ns\":{},\"enqueued_capture\":{},\"surface\":",
            self.tick,
            self.logical_revision,
            JsonOption(self.ship_geometry_revision),
            self.latest_geometry_published,
            JsonOption(self.edit_event.map(Quoted)),
            self.ship_position,
            JsonOption(self.island_revision),
            JsonOption(self.load.source.map(|s| s.0)),
            JsonOption(self.load.source.map(|s| s.1)),
            JsonOption(self.load.source.map(|s| s.2)),
            JsonOption(self.second_revision),
            JsonOption(self.load.request),
            JsonOption(self.load.started),
            JsonOption(self.load.cancelled),
            JsonOption(self.load.retired),
            JsonOption(self.load.ready),
            JsonOption(self.load.compiling),
            JsonOption(self.load.queued),
            self.load.rejected,
            self.load_host_ns,
            JsonOption(tour.third),
            JsonOption(tour.edit),
            JsonOption(tour.exit),
            JsonOption(tour.cpu_done),
            JsonOption(tour.gpu_done),
            JsonOption(tour.released),
            tour.bytes,
            tour.slots,
            tour.visible,
            d.velocity,
            d.wanted,
            d.keep,
            d.exit,
            JsonOption(d.target),
            d.reserved,
            d.source,
            super::roam::LIMIT,
            JsonOption(d.cancelled_gpu_done),
            self.camera_position,
            SceneSample(&self.gpu),
            compile.counters(),
            compile.host(),
            compile.peaks(),
            self.logic_ns,
            self.logical_done_offset_ns,
            self.gpu_prepare_host_ns,
            self.encode_ns,
            self.submit_ns,
            JsonOption(self.gpu_ns),
            self.endpoint_offset_ns,
            JsonOption(self.frame_interval_ns),
            JsonOption(self.capture_copy_ns),
            JsonOption(self.capture.as_deref().map(Quoted)),
        )?;
        if let Some(surface) = &self.surface {
            write!(
                out,
                "{{\"size_px\":{:?},\"acquire_ns\":{},\"present_call_ns\":{},\"skipped_before_frame\":{}}}",
                surface.size, surface.acquire_ns, surface.present_call_ns, surface.skipped
            )?;
        } else {
            out.write_all(b"null")?;
        }
        if let Some(s) = &self.fleet_sample {
            write!(
                out,
                ",\"fleet_orders\":{{\"instances\":{},\"rows\":{:?}}}",
                s.instances, s.rows
            )?;
        }
        if let Some(p) = &self.placement {
            write!(
                out,
                ",\"placement\":{{\"occupied\":{},\"preview\":{},\"held\":{},\"syncing\":{},\"action\":{},\"flash\":{}}}",
                p.occupied,
                p.action.is_some(),
                p.held,
                p.syncing,
                JsonOption(p.action.map(|a| Quoted(placement::event(a)))),
                p.flash
            )?;
        }
        if let Some((p, pending)) = self.pressure {
            let before = self.gpu_before_prepare;
            let after = self.gpu;
            write!(
                out,
                ",\"pressure\":{{\"entities\":{},\"voxels\":{},\"affected_chunks\":{},\"unconfirmed_entities\":{},\"stream_chunks\":{},\"stream_batches\":{},\"fallback\":{}}}",
                p.entities,
                p.voxels,
                p.affected,
                pending,
                after.stream_chunks - before.stream_chunks,
                after.stream_batches - before.stream_batches,
                JsonOption(after.gate_fallback.map(|reason| format!("\"{reason:?}\"")))
            )?;
        }
        writeln!(out, "}}")
    }
}

pub(super) struct AppliedEdit {
    pub tick: u64,
    pub event: Option<&'static str>,
    pub previous_revision: u64,
    pub logical_revision: u64,
    pub logical_done_offset_ns: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EditEndpoint {
    tick: u64,
    revision: u64,
    offset_ns: u128,
}

struct Milestone {
    endpoint: EditEndpoint,
    elapsed_ticks: u64,
    elapsed_ns: u128,
}

impl Display for Milestone {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "{{\"tick\":{},\"ship_geometry_revision\":{},\"endpoint_offset_ns\":{},\
             \"ticks_after_edit\":{},\"ns_after_logic\":{}}}",
            self.endpoint.tick,
            self.endpoint.revision,
            self.endpoint.offset_ns,
            self.elapsed_ticks,
            self.elapsed_ns,
        )
    }
}

impl AppliedEdit {
    fn observe(
        &self,
        endpoints: impl Iterator<Item = EditEndpoint>,
    ) -> (Option<Milestone>, Option<Milestone>) {
        let eligible = endpoints
            .filter(|end| end.tick >= self.tick && end.offset_ns >= self.logical_done_offset_ns);
        let mut exact = None;
        let mut at_least = None;
        let milestone = |endpoint: EditEndpoint| Milestone {
            elapsed_ticks: endpoint.tick - self.tick,
            elapsed_ns: endpoint.offset_ns - self.logical_done_offset_ns,
            endpoint,
        };
        for end in eligible {
            if end.revision >= self.logical_revision && at_least.is_none() {
                at_least = Some(milestone(end));
            }
            if end.revision == self.logical_revision {
                exact = Some(milestone(end));
                break;
            }
        }
        (exact, at_least)
    }

    fn write(&self, out: &mut dyn Write, frames: &[FrameSample]) -> io::Result<()> {
        let (exact, at_least) = self.observe(frames.iter().filter_map(|frame| {
            Some(EditEndpoint {
                tick: frame.tick,
                revision: frame.ship_geometry_revision?,
                offset_ns: frame.endpoint_offset_ns,
            })
        }));
        write!(
            out,
            "{{\"tick\":{},\"event\":{},\"previous_logical_revision\":{},\"logical_revision\":{},\
             \"logical_done_offset_ns\":{},\"first_draw_endpoint_at_exact_revision\":{},\
             \"first_draw_endpoint_at_or_after_revision\":{}}}",
            self.tick,
            JsonOption(self.event.map(Quoted)),
            self.previous_revision,
            self.logical_revision,
            self.logical_done_offset_ns,
            JsonOption(exact),
            JsonOption(at_least),
        )
    }
}

pub(super) struct Warmup {
    pub attempts: u64,
    pub elapsed_ns: u128,
    pub ready: bool,
    pub gpu_scene: Option<SceneStats>,
}

impl Display for Warmup {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "{{\"attempts\":{},\"elapsed_ns\":{},\"initial_snapshot_ready\":{},\"gpu_scene\":{}}}",
            self.attempts,
            self.elapsed_ns,
            self.ready,
            JsonOption(self.gpu_scene.as_ref().map(SceneSample)),
        )
    }
}

pub(super) struct End<'a> {
    pub status: &'static str,
    pub error: Option<&'a str>,
    pub failure_stage: Option<&'static str>,
    pub incomplete_tick: Option<(u64, &'static str)>,
    pub warmup: Option<Warmup>,
    pub scene: Option<&'a SceneStats>,
    pub peaks: Option<&'a ResourcePeaks>,
    pub current_logical_revision: Option<u64>,
    pub current_ship_geometry_revision: Option<u64>,
    pub surface_skips: u64,
    pub last_submission_completed: Option<bool>,
    pub capture_status: &'static str,
    pub capture_error: Option<&'a str>,
    pub timing: Option<&'a GpuTimingReport>,
    pub edits: &'a [AppliedEdit],
}

impl<'a> End<'a> {
    pub fn setup_failure(error: &'a str, capture_enabled: bool) -> Self {
        Self {
            status: "failed",
            error: Some(error),
            failure_stage: Some("gpu_scene_initialization"),
            incomplete_tick: None,
            warmup: None,
            scene: None,
            peaks: None,
            current_logical_revision: None,
            current_ship_geometry_revision: None,
            surface_skips: 0,
            last_submission_completed: None,
            capture_status: if capture_enabled {
                "no_copies_enqueued"
            } else {
                "disabled"
            },
            capture_error: None,
            timing: None,
            edits: &[],
        }
    }

    fn write(&self, out: &mut dyn Write, frames: &[FrameSample]) -> io::Result<()> {
        let last = frames.last();
        write!(
            out,
            "{{\"record\":\"run_end\",\"status\":\"{}\",\"error\":{},\"failure_stage\":{},\
             \"incomplete_tick\":{},\"measured_frames\":{},\"last_tick\":{},\"warmup\":{},\
             \"surface_skips\":{},\"last_submission_completed\":{},\
             \"current_ship_logical_revision\":{},\"current_ship_geometry_revision\":{},\
             \"last_frame_latest_geometry_published\":{},\"final_gpu_scene\":{},\"observed_resident_peaks\":{},\
             \"capture_status\":\"{}\",\"capture_error\":{},\"gpu_timing\":{},\"applied_edits\":[",
            self.status,
            JsonOption(self.error.map(Quoted)),
            JsonOption(self.failure_stage.map(Quoted)),
            JsonOption(self.incomplete_tick.map(|(tick, _)| tick)),
            frames.len(),
            JsonOption(last.map(|frame| frame.tick)),
            JsonOption(self.warmup.as_ref()),
            self.surface_skips,
            JsonOption(self.last_submission_completed),
            JsonOption(self.current_logical_revision),
            JsonOption(self.current_ship_geometry_revision),
            JsonOption(last.map(|frame| frame.latest_geometry_published)),
            JsonOption(self.scene.map(SceneSample)),
            JsonOption(self.peaks),
            self.capture_status,
            JsonOption(self.capture_error.map(Quoted)),
            JsonOption(self.timing),
        )?;
        for (index, edit) in self.edits.iter().enumerate() {
            if index != 0 {
                out.write_all(b",")?;
            }
            edit.write(out, frames)?;
        }
        writeln!(out, "]}}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo::gs0::Replay;
    use glam::DVec3;

    #[test]
    fn jsonl_reports_input_mode_and_cumulative_and_per_frame_counters() {
        let (replay, world, camera) = Replay::new_world(DVec3::ZERO).unwrap();
        let scenario = Scenario {
            replay,
            world,
            camera,
        };
        let adapter = wgpu::AdapterInfo {
            name: "test device".into(),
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
        for (mode, scope, gather, payload, depth) in [
            (
                "packed",
                "submitted_packed_batch_words_and_node16_origins_only",
                1,
                192,
                "2",
            ),
            (
                "raw",
                "submitted_cpu_assembled_raw_voxel_halos_and_node16_origins_only",
                0,
                0,
                "1",
            ),
        ] {
            let options = RunOptions::parse(
                [
                    "--gs0",
                    "--offscreen",
                    "--gpu-input",
                    mode,
                    "--gpu-wave-depth",
                    depth,
                    "--aa",
                    "off",
                ]
                .into_iter()
                .map(str::to_owned),
            )
            .unwrap();
            let start = Start::new(
                &scenario,
                &options,
                1,
                CapturePlan::Disabled,
                (&adapter, wgpu::Features::empty()),
                None,
                AntiAliasing::Smaa,
            );
            assert!(start.0.contains("\"aa\":\"smaa\""));
            assert!(start.0.contains(
                "\"gpu_render_scope\":\"gbuffer_ssao_lighting_optional_aa_through_voxel_view_output_before_overlay; excludes_compile_and_capture_copy\""
            ));
            let before = SceneStats {
                compile_batches: 2,
                dispatches: 8 + 2 * gather,
                input_bytes: 8_192,
                compiled_chunks: 6,
                gather_dispatches: 2 * gather,
                packed_payload_bytes: 2 * payload,
                compile_waves: 1,
                peak_compile_waves_in_flight: 1,
                peak_work_bytes: 8_192,
                last_compile_peak_waves_in_flight: 1,
                last_compile_peak_work_bytes: 8_192,
                cpu_pack_ns: 100,
                cpu_pack_calls: 2,
                cpu_upload_encode_ns: 200,
                cpu_upload_encode_calls: 1,
                cpu_submit_ns: 300,
                cpu_submit_calls: 2,
                cpu_wait_ns: 500,
                compile_waits: 1,
                cpu_consume_compact_ns: 600,
                cpu_consume_compact_calls: 1,
                compact_waves: 1,
                ..SceneStats::default()
            };
            let gpu = SceneStats {
                compile_batches: 4,
                dispatches: 16 + 4 * gather,
                input_bytes: 16_384,
                compiled_chunks: 12,
                gather_dispatches: 4 * gather,
                packed_payload_bytes: 4 * payload,
                compile_waves: 2,
                // Neither cumulative maximum changes, but the measured prepare did work.
                last_compile_peak_work_bytes: 4_096,
                cpu_pack_ns: 110,
                cpu_pack_calls: 4,
                cpu_upload_encode_ns: 220,
                cpu_upload_encode_calls: 2,
                cpu_submit_ns: 330,
                cpu_submit_calls: 4,
                cpu_poll_ns: 40 * gather,
                compile_polls: gather,
                cpu_wait_ns: 550,
                compile_waits: 2,
                cpu_consume_compact_ns: 660,
                cpu_consume_compact_calls: 2,
                compact_waves: 2,
                work_budget_backoffs: 1,
                ..before
            };
            let frames = [FrameSample {
                tick: 0,
                fleet_sample: None,
                placement: None,
                pressure: None,
                island_revision: None,
                second_revision: None,
                load: Default::default(),
                load_host_ns: 0,
                logical_revision: 1,
                ship_geometry_revision: Some(1),
                latest_geometry_published: true,
                edit_event: None,
                ship_position: [0.0; 3],
                camera_position: [0.0; 3],
                gpu,
                gpu_before_prepare: before,
                logic_ns: 1,
                logical_done_offset_ns: 1,
                gpu_prepare_host_ns: 2,
                encode_ns: 3,
                submit_ns: 4,
                gpu_ns: None,
                surface: None,
                endpoint_offset_ns: 10,
                frame_interval_ns: None,
                capture_copy_ns: None,
                capture: None,
            }];
            let end = End {
                status: "truncated",
                error: None,
                failure_stage: None,
                incomplete_tick: None,
                warmup: Some(Warmup {
                    attempts: 1,
                    elapsed_ns: 20,
                    ready: true,
                    gpu_scene: Some(before),
                }),
                scene: Some(&gpu),
                peaks: None,
                current_logical_revision: Some(1),
                current_ship_geometry_revision: Some(1),
                surface_skips: 0,
                last_submission_completed: Some(true),
                capture_status: "disabled",
                capture_error: None,
                timing: None,
                edits: &[],
            };
            let mut out = Vec::new();
            start.write(&mut out, &frames, end).unwrap();
            let jsonl = String::from_utf8(out).unwrap();
            let mut lines = jsonl.lines();
            let header = lines.next().unwrap();
            assert!(header.starts_with(
                r#"{"record":"run_start","schema":"gs0-gpu-1","frontend":"gpu_compiled""#
            ));
            assert!(header.contains(&format!(r#""gpu_input":"{mode}""#)));
            assert!(header.contains(&format!(r#""gpu_wave_depth":{depth},"#)));
            assert!(header.contains("excludes_draw_and_its_waits; not_device_time"));
            assert!(header.contains(&format!(r#""compile_input_upload_scope":"{scope};"#)));
            assert_eq!(
                header.contains("256_entry_render_class_table"),
                mode == "packed"
            );
            assert!(header.contains(r#""compile_waves_scope":"submitted_compile_waves; one_tail_sync_point_per_wave; excludes_draw_record_compaction_submissions""#));
            assert!(header.contains(r#""compile_gather_dispatches_scope":"submitted_gpu_neighborhood_assembly_dispatches; subset_of_dispatches; zero_in_raw""#));
            assert!(header.contains(r#""compile_packed_payload_bytes_scope":"uploaded_mixed_brick_payload_only; excludes_headers_brick_directory_render_class_table_and_origins; zero_in_raw""#));

            let cumulative = format!(
                r#""cumulative_compile":{{"batches":4,"dispatches":{},"input_upload_bytes":16384,"chunks":12,"faults":0,"gather_dispatches":{},"packed_payload_bytes":{},"compile_waves":2}}"#,
                16 + 4 * gather,
                4 * gather,
                4 * payload,
            );
            let frame = lines.next().unwrap();
            assert!(frame.starts_with(r#"{"record":"frame","tick":0,"#));
            assert!(frame.contains(&cumulative));
            assert!(frame.contains(&format!(
                r#""compile_delta":{{"batches":2,"dispatches":{},"input_upload_bytes":8192,"chunks":6,"faults":0,"gather_dispatches":{},"packed_payload_bytes":{},"compile_waves":1}}"#,
                8 + 2 * gather,
                2 * gather,
                2 * payload,
            )));
            assert!(frame.contains(r#""peak_compile_waves_in_flight":1,"#));
            assert!(frame.contains(r#""peak_work_bytes":8192,"#));
            assert!(frame.contains(
                r#""compile_prepare_peaks":{"compile_waves_in_flight":1,"work_bytes":4096}"#
            ));
            assert!(frame.contains(&format!(
                concat!(
                    r#""compile_host_delta":{{"cpu_pack_ns":10,"cpu_pack_calls":2,"#,
                    r#""cpu_upload_encode_ns":20,"cpu_upload_encode_calls":1,"#,
                    r#""cpu_submit_ns":30,"cpu_submit_calls":2,"#,
                    r#""cpu_poll_ns":{},"compile_polls":{},"cpu_wait_ns":50,"compile_waits":1,"#,
                    r#""cpu_consume_compact_ns":60,"cpu_consume_compact_calls":1,"#,
                    r#""compact_waves":1,"wave_capacity_backoffs":0,"work_budget_backoffs":1}}"#,
                ),
                40 * gather,
                gather,
            )));
            assert!(frame.contains(r#""gpu_render_ns":null"#));
            let end = lines.next().unwrap();
            assert!(end.starts_with(r#"{"record":"run_end","status":"truncated","#));
            assert!(end.contains(r#""warmup":{"attempts":1,"elapsed_ns":20,"initial_snapshot_ready":true,"gpu_scene":{"#));
            assert!(
                end.contains(r#""cumulative_compile_host":{"cpu_pack_ns":100,"cpu_pack_calls":2,"#)
            );
            assert!(end.contains(r#""final_gpu_scene":{"#));
            assert!(end.contains(&cumulative));
            assert!(
                end.contains(r#""cumulative_compile_host":{"cpu_pack_ns":110,"cpu_pack_calls":4,"#)
            );
            assert_eq!(lines.next(), None);
        }
    }

    #[test]
    fn pose_only_prepare_has_no_compile_delta_or_frame_peaks() {
        let stats = SceneStats {
            compile_waves: 3,
            cpu_wait_ns: 100,
            compile_waits: 2,
            peak_compile_waves_in_flight: 2,
            peak_work_bytes: 8_192,
            last_compile_peak_waves_in_flight: 2,
            last_compile_peak_work_bytes: 8_192,
            ..SceneStats::default()
        };
        let sample = CompilePrepareSample::new(&stats, &stats).to_string();
        assert_eq!(
            sample,
            concat!(
                r#"{"compile_delta":{"batches":0,"dispatches":0,"input_upload_bytes":0,"chunks":0,"faults":0,"#,
                r#""gather_dispatches":0,"packed_payload_bytes":0,"compile_waves":0},"#,
                r#""compile_host_delta":{"cpu_pack_ns":0,"cpu_pack_calls":0,"#,
                r#""cpu_upload_encode_ns":0,"cpu_upload_encode_calls":0,"cpu_submit_ns":0,"cpu_submit_calls":0,"#,
                r#""cpu_poll_ns":0,"compile_polls":0,"cpu_wait_ns":0,"compile_waits":0,"#,
                r#""cpu_consume_compact_ns":0,"cpu_consume_compact_calls":0,"compact_waves":0,"#,
                r#""wave_capacity_backoffs":0,"work_budget_backoffs":0},"#,
                r#""compile_prepare_peaks":{"compile_waves_in_flight":0,"work_bytes":0}}"#,
            ),
        );
    }

    #[test]
    fn edit_endpoint_requires_time_order_and_distinguishes_a_skipped_revision() {
        let edit = AppliedEdit {
            tick: 120,
            event: Some("hole_open"),
            previous_revision: 1,
            logical_revision: 2,
            logical_done_offset_ns: 100,
        };
        let old = EditEndpoint {
            tick: 119,
            revision: 1,
            offset_ns: 90,
        };
        let exact = EditEndpoint {
            tick: 120,
            revision: 2,
            offset_ns: 101,
        };
        let newer = EditEndpoint {
            tick: 121,
            revision: 3,
            offset_ns: 200,
        };
        let (observed, at_least) = edit.observe([old, exact, newer].into_iter());
        assert_eq!(observed.unwrap().elapsed_ns, 1);
        assert_eq!(at_least.unwrap().endpoint, exact);
        let (observed, at_least) = edit.observe([old, newer].into_iter());
        assert!(observed.is_none());
        assert_eq!(at_least.unwrap().endpoint, newer);
        assert!(
            edit.observe(
                [EditEndpoint {
                    offset_ns: 99,
                    ..exact
                }]
                .into_iter()
            )
            .1
            .is_none()
        );
    }

    #[test]
    fn setup_failure_is_one_line_and_leaves_unobserved_values_null() {
        let mut out = Vec::new();
        End::setup_failure("message \"with newline\"\n", false)
            .write(&mut out, &[])
            .unwrap();
        let jsonl = String::from_utf8(out).unwrap();
        assert_eq!(jsonl.lines().count(), 1);
        assert!(jsonl.contains(r#""error":"message \"with newline\"\u000a""#));
        assert!(jsonl.contains(r#""current_ship_geometry_revision":null"#));
        assert!(jsonl.contains(r#""final_gpu_scene":null"#));
    }
}

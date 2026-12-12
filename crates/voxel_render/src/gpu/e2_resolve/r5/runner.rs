//! Native R5 experiment renderer. Uses B layout/projection/material lookup
//! through parent-module visibility. No legacy or production path is changed.

#[path = "cross/mod.rs"]
pub mod cross;

use super::{Asset, capture, gpu, protocol as abi, shader};
use crate::gpu::e2_m1::{MaterialMode, Resident};
use bootstarp_render::scene::RigidPose;
use std::fmt;

use super::super::{
    B, Camera, D, EdgeTable, Expansion, FrameImage, Renderer, S, T, Target, U, V, XYZ, all, bind,
    buffer, compute, init, layout, pass, pipeline_layout, raster_pipeline, storage,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    FullScan,
    PixelCompact,
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::FullScan => "full-scan",
            Self::PixelCompact => "pixel-compact",
        })
    }
}

#[derive(Clone, Copy)]
pub struct Instance<'a> {
    pub(super) version: abi::EntityVersion,
    pub(super) pose: RigidPose,
    pub(super) asset: &'a Asset,
}

impl Instance<'_> {
    pub fn version(&self) -> abi::EntityVersion {
        self.version
    }
    pub fn pose(&self) -> RigidPose {
        self.pose
    }
    fn resident(&self) -> &Resident {
        self.asset.resident()
    }
    fn edges(&self) -> &EdgeTable {
        self.asset.edges()
    }
    pub fn legacy_parts(&self) -> Result<(&Resident, &EdgeTable)> {
        if !self.asset.usable() {
            return Err("R5 blocked asset cannot redraw with old edges".into());
        }
        Ok((self.resident(), self.edges()))
    }
}

/// These knobs are only legal on explicit negative-test frames, never measurements.
#[derive(Clone, Copy, Debug, Default)]
pub struct Probe {
    pub ordinal_capacity: Option<u32>,
    pub job_capacity: Option<u32>,
    pub dispatch_limit: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub epoch: u64,
    pub mode: Mode,
    pub diagnostic: bool,
    /// Per-slot allocation cap, including R5 targets, map, cull and class backing.
    /// Retained scenes, assets, driver overhead and readback are accounted separately.
    pub budget: u64,
    pub probe: Option<Probe>,
}

pub struct Program<'a> {
    base: &'a Renderer,
    cull_layout: wgpu::BindGroupLayout,
    init: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    prefix: wgpu::ComputePipeline,
    seal: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    raster: wgpu::RenderPipeline,
    full: [wgpu::ComputePipeline; 2],
    jobs: [wgpu::ComputePipeline; 2],
    metadata_layout: wgpu::BindGroupLayout,
    metadata_markers: [wgpu::ComputePipeline; 2],
    class: gpu::Classifier,
}

impl<'a> Program<'a> {
    pub fn new(base: &'a Renderer) -> Result<Self> {
        let d = &base.device;
        let c = shader::cull_source(shader::B_CULL, false)?;
        let v = shader::raster_source(shader::B_RASTER, false)?;
        let r = shader::resolve_source(shader::B_RESOLVE, false)?;
        let class = gpu::native(gpu::Classifier::new(d, true))?;
        Ok(gpu::native(gpu::checked(d, || {
            let a = storage(true);
            let w = storage(false);
            let cull_layout = layout(d, "E2 R5 ordered cull", S::COMPUTE, &[a, a, w, w, U, w, U]);
            let lc = pipeline_layout(d, "E2 R5 cull", &[Some(&cull_layout)]);
            let ld = pipeline_layout(d, "E2 R5 B draw", &[Some(&base.draw_layout)]);
            let lr = pipeline_layout(d, "E2 R5 B production", &[Some(&base.resolve_layout)]);
            let la = pipeline_layout(
                d,
                "E2 R5 B source audit",
                &[Some(&base.resolve_layout), Some(&base.source_layout)],
            );
            let metadata_layout = layout(d, "E2 R5 metadata marker ABI", S::COMPUTE, &[a, w, U]);
            let lm = pipeline_layout(d, "E2 R5 metadata markers", &[Some(&metadata_layout)]);
            let c = super::super::shader(d, "E2 R5 N prefix", &c);
            let v = super::super::shader(d, "E2 R5 fixed B raster", &v);
            let r = super::super::shader(d, "E2 R5 fixed B material lookup", &r);
            let m =
                super::super::shader(d, "E2 R5 metadata consumers", include_str!("marker.wgsl"));
            Self {
                base,
                cull_layout,
                init: compute(d, &lc, &c, "r5_init"),
                count: compute(d, &lc, &c, "count"),
                prefix: compute(d, &lc, &c, "r5_prefix"),
                seal: compute(d, &lc, &c, "r5_seal"),
                emit: compute(d, &lc, &c, "emit"),
                raster: raster_pipeline(d, &ld, &v, "vs_main", "fs_main"),
                full: [compute(d, &lr, &r, "resolve"), compute(d, &la, &r, "audit")],
                jobs: [
                    compute(d, &lr, &r, "r5_jobs"),
                    compute(d, &la, &r, "r5_jobs_audit"),
                ],
                metadata_layout,
                metadata_markers: [
                    compute(d, &lm, &m, "compact_marker"),
                    compute(d, &lm, &m, "class_marker"),
                ],
                class,
            }
        }))?)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.base.device
    }

    pub fn prepare<'p, 's>(
        &'p self,
        camera: Camera,
        inputs: &[Instance<'s>],
        options: Options,
    ) -> Result<Frame<'p, 'a, 's>> {
        let prepare_start = std::time::Instant::now();
        let d = self.device();
        let count = u32::try_from(inputs.len())?;
        if !(1..=abi::MAX_ENTITIES).contains(&count) {
            return Err("R5 needs 1..=128 entities".into());
        }
        let mut order = [0usize; abi::MAX_ENTITIES as usize];
        let order = &mut order[..inputs.len()];
        for (i, x) in order.iter_mut().enumerate() {
            *x = i;
        }
        order.sort_unstable_by_key(|&i| inputs[i].version.stable_id);

        let mut ids = [None; abi::MAX_ENTITIES as usize];
        let mut total = 0u64;
        let mut identities = [0usize; abi::MAX_ENTITIES as usize];
        let identities = &mut identities[..inputs.len()];
        identities.copy_from_slice(order);
        identities.sort_unstable_by_key(|&i| inputs[i].version.geometry.resident_id);
        for w in identities.windows(2) {
            let (a, b) = (inputs[w[0]], inputs[w[1]]);
            if a.version.geometry.resident_id == b.version.geometry.resident_id
                && !std::ptr::eq(a.asset, b.asset)
            {
                return Err("R5 resource identity aliases a different generation".into());
            }
        }
        for (slot, &i) in order.iter().enumerate() {
            let x = &inputs[i];
            if !x.asset.usable()
                || x.resident().material_mode() != MaterialMode::Raw
                || x.version.geometry.revision != x.resident().revision()
                || x.edges().revision != x.resident().revision()
                || x.edges().config != x.resident().resolve_inputs().4
            {
                return Err("R5 needs same-generation fixed-B legacy Resident and edges".into());
            }
            ids[slot] = Some(x.version);
            total = total
                .checked_add(u64::try_from(x.edges().primitive_count)?)
                .ok_or("R5 primitive sum")?;
        }
        let mut versions = Vec::new();
        versions.try_reserve_exact(inputs.len())?;
        versions.extend(ids[..inputs.len()].iter().flatten().copied());
        let natural = u32::try_from(total.max(1))?;
        let probe = options.probe.unwrap_or_default();
        let mut caps = gpu::limits(d, options.budget);
        if let Some(limit) = probe.dispatch_limit {
            caps.max_groups = caps.max_groups.min(limit);
        }
        if probe
            .ordinal_capacity
            .is_some_and(|x| !(1..natural).contains(&x))
        {
            return Err("R5 probe ordinal cap must be a strict, positive reduction".into());
        }
        if options.mode == Mode::FullScan && probe.job_capacity.is_some() {
            return Err("R5 full-scan has no jobs capacity".into());
        }
        // The full-scan comparison allocates only common backing. Layout still
        // checks texture/dispatch limits and exact 8 B per ordinal.
        if options.mode == Mode::FullScan {
            caps.frame_and_class_budget = u64::MAX;
        }
        let plan = abi::Layout::new(
            abi::Request {
                width: camera.width,
                height: camera.height,
                entities: count,
                ordinal_capacity: probe.ordinal_capacity.unwrap_or(natural),
                reserve_r1_trailer: false,
                job_capacity: match options.mode {
                    Mode::FullScan => Some(0),
                    Mode::PixelCompact => probe.job_capacity,
                },
            },
            caps,
        )?;
        let roster = abi::Roster::new(options.epoch, plan, &versions)?;
        let mut params = Vec::new();
        params.try_reserve_exact(inputs.len())?;
        let d_limit = d.limits().max_compute_workgroups_per_dimension;
        let mut entity_bytes = 0u64;
        for (slot, &i) in order.iter().enumerate() {
            let x = &inputs[i];
            let n = x.resident().resolve_inputs().3;
            let p = camera.params(
                x.pose,
                Expansion::B,
                n,
                slot as u32,
                plan.ordinal_capacity(),
            )?;
            let scratch = 8 * (u64::from(n) + u64::from(n.div_ceil(64))).max(1);
            if scratch > caps.max_buffer_bytes.min(caps.max_storage_binding_bytes) {
                return Err("R5 cull scratch exceeds binding".into());
            }
            grid(n, d_limit)?;
            entity_bytes = entity_bytes
                .checked_add(scratch + std::mem::size_of_val(&p) as u64)
                .ok_or("R5 entity bytes")?;
            params.push((p, n, scratch));
        }
        let diag = options.diagnostic;
        let output_bpp = if diag { 28 } else { 12 };
        let class_bytes = if options.mode == Mode::PixelCompact {
            plan.total_buffer_bytes()
        } else {
            plan.frame_bytes()
        };
        let bytes = class_bytes
            + u64::from(plan.pixels()) * output_bpp
            + 16 * u64::from(count)
            + entity_bytes
            + 16
            + 4;
        if bytes > options.budget {
            return Err(format!("R5 frame slot budget: {bytes} > {}", options.budget).into());
        }
        let class = None;
        let mut entities = Vec::new();
        entities.try_reserve_exact(inputs.len())?;
        let mut frame = gpu::native(gpu::checked(d, || {
            let list = buffer(
                d,
                "E2 R5 map, entity spans and jobs",
                plan.frame_bytes(),
                B::STORAGE | B::COPY_SRC | B::COPY_DST,
            );
            let draw_args = buffer(
                d,
                "E2 R5 independent draw indirect",
                16 * u64::from(count),
                B::STORAGE | B::INDIRECT | B::COPY_SRC,
            );
            let vis_extra = T::RENDER_ATTACHMENT
                | if options.probe.is_some() {
                    T::COPY_DST
                } else {
                    T::empty()
                };
            let vis = Target::new(d, "E2 R5 winner visibility", camera, V, vis_extra);
            let depth = Target::new(d, "E2 R5 D32", camera, D, T::RENDER_ATTACHMENT);
            let resolved = Target::new(d, "E2 R5 packed M/N/E", camera, V, T::STORAGE_BINDING);
            let source =
                diag.then(|| Target::new(d, "E2 R5 source audit", camera, XYZ, T::STORAGE_BINDING));
            let source_group = source
                .as_ref()
                .map(|t| bind(d, "E2 R5 source", &self.base.source_layout, [view(t)]));
            let sink = buffer(d, "E2 R5 actual marker sink", 4, B::STORAGE | B::COPY_SRC);
            let marker = |t: &Target| {
                bind(
                    d,
                    "E2 R5 actual marker",
                    &self.base.marker_layout,
                    [view(t), sink.as_entire_binding()],
                )
            };
            let end = marker(&resolved);
            let raster_end = marker(&vis);
            let cull_config = init(
                d,
                "E2 R5 cull config",
                bytemuck::bytes_of(&plan.cull_words()),
                B::UNIFORM,
            );
            let metadata_end = bind(
                d,
                "E2 R5 live metadata",
                &self.metadata_layout,
                all(&[&list, &sink, &cull_config]),
            );
            let mut bindings = std::time::Duration::ZERO;
            for (&i, (p, n, size)) in order.iter().zip(params) {
                let x = &inputs[i];
                let (arena, micro, banks, _, _) = x.resident().resolve_inputs();
                let uniform = init(
                    d,
                    "E2 R5 camera/entity anchor",
                    bytemuck::bytes_of(&p),
                    B::UNIFORM,
                );
                let scratch = buffer(d, "E2 R5 cull scratch", size, B::STORAGE);
                let start = std::time::Instant::now();
                let cull = bind(
                    d,
                    "E2 R5 entity cull",
                    &self.cull_layout,
                    all(&[
                        arena,
                        micro,
                        &scratch,
                        &list,
                        &uniform,
                        &draw_args,
                        &cull_config,
                    ]),
                );
                let draw = bind(
                    d,
                    "E2 R5 entity fixed B",
                    &self.base.draw_layout,
                    all(&[
                        arena,
                        micro,
                        &list,
                        &uniform,
                        &self.base.templates,
                        &x.edges().buffer,
                    ]),
                );
                let read = all(&[
                    &banks[0],
                    &banks[1],
                    &banks[2],
                    &banks[3],
                    &banks[4],
                    arena,
                    micro,
                    &list,
                    &uniform,
                    &self.base.templates,
                ]);
                let resolve = bind(
                    d,
                    "E2 R5 entity Resolve",
                    &self.base.resolve_layout,
                    read.into_iter()
                        .chain([view(&vis), view(&depth), view(&resolved)]),
                );
                bindings += start.elapsed();
                entities.push(Entity {
                    cull,
                    draw,
                    resolve,
                    n,
                });
            }
            Frame {
                program: self,
                options,
                plan,
                roster,
                camera,
                entities,
                list,
                draw_args,
                vis,
                depth,
                resolved,
                source,
                source_group,
                class,
                end,
                raster_end,
                metadata_end,
                sink,
                bytes,
                d_limit,
                prepare_time: PrepareTime {
                    total: std::time::Duration::ZERO,
                    entity_bindings: bindings,
                },
                _assets: std::marker::PhantomData,
            }
        }))?;
        if frame.mode() == Mode::PixelCompact {
            frame.class = Some(gpu::native(gpu::Frame::new(
                d,
                &self.class,
                plan,
                options.budget,
                &frame.list,
                gpu::Targets {
                    visibility: &frame.vis.view,
                    output: &frame.resolved.view,
                    source: frame.source.as_ref().map(|x| &x.view),
                },
            ))?);
        }
        frame.prepare_time.total = prepare_start.elapsed();
        Ok(frame)
    }
}

fn view(t: &Target) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(&t.view)
}

fn grid(n: u32, limit: u32) -> Result<[u32; 2]> {
    if n == 0 {
        return Ok([0, 1]);
    }
    let x = n.min(limit);
    if x == 0 {
        return Err("R5 zero cull dispatch limit".into());
    }
    let y = n.div_ceil(x);
    if y > limit || u64::from(x) * u64::from(y) > u64::from(u32::MAX) {
        return Err("R5 cull dispatch limit".into());
    }
    Ok([x, y])
}

struct Entity {
    cull: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
    n: u32,
}

#[derive(Clone, Copy)]
pub struct PrepareTime {
    pub total: std::time::Duration,
    pub entity_bindings: std::time::Duration,
}

/// Both assets and prepared commands stay borrowed until queue submission.
pub struct Frame<'p, 'r, 's> {
    program: &'p Program<'r>,
    options: Options,
    plan: abi::Layout,
    roster: abi::Roster,
    camera: Camera,
    entities: Vec<Entity>,
    list: wgpu::Buffer,
    draw_args: wgpu::Buffer,
    vis: Target,
    depth: Target,
    resolved: Target,
    source: Option<Target>,
    source_group: Option<wgpu::BindGroup>,
    class: Option<gpu::Frame>,
    end: wgpu::BindGroup,
    raster_end: wgpu::BindGroup,
    metadata_end: wgpu::BindGroup,
    sink: wgpu::Buffer,
    bytes: u64,
    d_limit: u32,
    prepare_time: PrepareTime,
    _assets: std::marker::PhantomData<&'s Asset>,
}

impl<'p, 'r, 's> Frame<'p, 'r, 's> {
    pub fn plan(&self) -> abi::Layout {
        self.plan
    }
    pub fn roster(&self) -> &abi::Roster {
        &self.roster
    }
    pub fn mode(&self) -> Mode {
        self.options.mode
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn device(&self) -> &wgpu::Device {
        self.program.device()
    }
    pub fn prepare_time(&self) -> PrepareTime {
        self.prepare_time
    }

    fn encode_compact(&self, e: &mut wgpu::CommandEncoder) {
        let launch =
            |e: &mut wgpu::CommandEncoder, x: &Entity, p: &wgpu::ComputePipeline, count: u32| {
                if count == 0 {
                    return;
                }
                let w = count.min(self.d_limit);
                let mut c = pass(e, "E2 R5 N cull step", None);
                c.set_pipeline(p);
                c.set_bind_group(0, &x.cull, &[]);
                c.dispatch_workgroups(w, count.div_ceil(w), 1);
            };
        let p = self.program;
        launch(e, &self.entities[0], &p.init, 1);
        for x in &self.entities {
            launch(e, x, &p.count, x.n.div_ceil(64));
            launch(e, x, &p.prefix, 1);
        }
        launch(e, &self.entities[0], &p.seal, 1);
        for x in &self.entities {
            launch(e, x, &p.emit, x.n);
        }
    }

    fn encode_raster(&self, e: &mut wgpu::CommandEncoder) {
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("E2 R5 N fixed B shared visibility"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.vis.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(abi::SKY),
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&self.program.raster);
        for (i, x) in self.entities.iter().enumerate() {
            p.set_bind_group(0, &x.draw, &[]);
            p.draw_indirect(&self.draw_args, 16 * i as u64);
        }
    }

    fn encode_class(&self, e: &mut wgpu::CommandEncoder) -> Result<()> {
        if let Some(class) = &self.class {
            class.encode(&self.program.class, e)?;
        }
        Ok(())
    }

    fn encode_material(&self, e: &mut wgpu::CommandEncoder) {
        let mut p = pass(e, "E2 R5 B/Q46 material lookup", None);
        let diag = usize::from(self.source_group.is_some());
        let pipelines = if self.class.is_some() {
            &self.program.jobs
        } else {
            &self.program.full
        };
        p.set_pipeline(&pipelines[diag]);
        if let Some(s) = &self.source_group {
            p.set_bind_group(1, s, &[]);
        }
        let [w, h] = self.plan.screen_grid();
        for (i, x) in self.entities.iter().enumerate() {
            p.set_bind_group(0, &x.resolve, &[]);
            if let Some(class) = &self.class {
                p.dispatch_workgroups_indirect(class.indirect(), 16 * i as u64);
            } else {
                p.dispatch_workgroups(w, h, 1);
            }
        }
    }

    fn encode_resolve(&self, e: &mut wgpu::CommandEncoder) -> Result<()> {
        self.encode_class(e)?;
        self.encode_material(e);
        Ok(())
    }

    fn encode_joint(&self, e: &mut wgpu::CommandEncoder) -> Result<()> {
        self.encode_compact(e);
        self.encode_raster(e);
        self.encode_resolve(e)
    }

    fn marker(
        &self,
        e: &mut wgpu::CommandEncoder,
        stage: Stage,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut p = pass(e, "E2 R5 real terminal", stamp);
        match stage {
            Stage::Compact | Stage::Class => {
                p.set_pipeline(&self.program.metadata_markers[usize::from(stage == Stage::Class)]);
                p.set_bind_group(0, &self.metadata_end, &[]);
            }
            _ => {
                p.set_pipeline(&self.program.base.marker);
                p.set_bind_group(
                    0,
                    if stage == Stage::Raster {
                        &self.raster_end
                    } else {
                        &self.end
                    },
                    &[],
                );
            }
        }
        p.dispatch_workgroups(1, 1, 1);
    }

    pub fn read_marker(&self, q: &wgpu::Queue) -> Result<u32> {
        Ok(super::super::readback::read_buffer(self.device(), q, &self.sink, 4)?[0])
    }

    /// Cold readback of the actual marker inputs, not the sink. Use only after
    /// the completed producer batch; class job order is allowed to vary.
    pub fn read_terminal_words(&self, q: &wgpu::Queue, stage: Stage) -> Result<[u32; 6]> {
        match stage {
            Stage::Compact | Stage::Class => capture::terminal_directory(
                self.device(),
                q,
                self.plan,
                &self.list,
                stage == Stage::Class,
            ),
            _ => capture::terminal_texture(
                self.device(),
                q,
                self.camera,
                if stage == Stage::Raster {
                    &self.vis
                } else {
                    &self.resolved
                },
            ),
        }
    }

    fn begin_batch(&self, e: &mut wgpu::CommandEncoder) -> Result<()> {
        Ok(gpu::begin_batch(&self.list, e)?)
    }

    fn copy_batch_status(
        &self,
        e: &mut wgpu::CommandEncoder,
        to: &wgpu::Buffer,
        offset: u64,
    ) -> Result<()> {
        Ok(gpu::copy_batch_status(&self.list, to, offset, e)?)
    }

    pub fn read_image(&self, q: &wgpu::Queue) -> Result<FrameImage> {
        capture::image(
            self.device(),
            q,
            self.camera,
            [&self.vis, &self.depth, &self.resolved],
            self.source.as_ref(),
        )
    }

    pub fn read_directory(&self, q: &wgpu::Queue) -> Result<Directory> {
        capture::directory(self.device(), q, self.plan, &self.list, &self.draw_args)
    }

    pub fn read_class(&self, q: &wgpu::Queue) -> Result<ClassReadback> {
        let class = self
            .class
            .as_ref()
            .ok_or("R5 full-scan has no classification readback")?;
        capture::classification(self.device(), q, self.plan, &self.list, class.indirect())
    }

    fn encode_probe_visibility(&self, e: &mut wgpu::CommandEncoder, words: &[u32]) -> Result<()> {
        if self.options.probe.is_none() {
            return Err("R5 visibility injection is probe-only".into());
        }
        capture::write_probe(self.device(), e, self.camera, &self.vis, words)
    }

    /// To retain an earlier failed repeat without a synchronous read, copy its
    /// status/draw/dispatch words into an isolated buffer before later commands.
    fn copy_probe_status(
        &self,
        e: &mut wgpu::CommandEncoder,
        out: &wgpu::Buffer,
        offset: u64,
    ) -> Result<()> {
        if self.options.probe.is_none() {
            return Err("R5 probe capture is probe-only".into());
        }
        let class = self
            .class
            .as_ref()
            .ok_or("R5 probe requires classification")?;
        let size = 4 + self.draw_args.size() + class.indirect().size();
        if offset % 4 != 0
            || offset.checked_add(size).is_none_or(|x| x > out.size())
            || !out.usage().contains(B::COPY_DST)
        {
            return Err("R5 probe status copy range".into());
        }
        e.copy_buffer_to_buffer(
            &self.list,
            4 * u64::from(self.plan.class_base()),
            out,
            offset,
            Some(4),
        );
        e.copy_buffer_to_buffer(
            &self.draw_args,
            0,
            out,
            offset + 4,
            Some(self.draw_args.size()),
        );
        e.copy_buffer_to_buffer(
            class.indirect(),
            0,
            out,
            offset + 4 + self.draw_args.size(),
            Some(class.indirect().size()),
        );
        Ok(())
    }

    /// Benchmark/probe recording. Neither the encoder nor command buffer can
    /// escape the asset borrow; this path cannot construct a publishable frame.
    pub fn record(
        &self,
        q: &wgpu::Queue,
        label: &str,
        f: impl FnOnce(&mut Record<'_, 'p, 'r, 's>) -> Result<()>,
    ) -> Result<Submission> {
        let start = std::time::Instant::now();
        let mut enc = self
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        f(&mut Record {
            frame: self,
            e: &mut enc,
        })?;
        let commands = enc.finish();
        let before = std::time::Instant::now();
        let ticket = crate::gpu::submit_native(q, [commands], label)?;
        let after = std::time::Instant::now();
        let (tx, done) = std::sync::mpsc::sync_channel(1);
        q.on_submitted_work_done(move || {
            let _ = tx.send(std::time::Instant::now());
        });
        Ok(Submission {
            ticket,
            encode: before - start,
            before,
            after,
            done,
        })
    }

    /// The only GPU publication path. Owns a fresh status packet and encodes
    /// the complete work itself; accepts neither a user encoder nor a receipt.
    /// Once the earlier use is submitted, only immutable targets are retained.
    pub fn submit_for_publication(self, q: &wgpu::Queue) -> Result<Pending> {
        if self.options.probe.is_some() {
            return Err("R5 probes cannot be published".into());
        }
        let packet = self.submit_packet(q, COMPLETE)?;
        Ok(Pending {
            packet,
            image: Published {
                epoch: self.roster.epoch(),
                device: self.device().clone(),
                camera: self.camera,
                vis: self.vis,
                depth: self.depth,
                resolved: self.resolved,
                source: self.source,
                observed_marker: 0,
            },
        })
    }

    fn submit_packet(&self, q: &wgpu::Queue, stages: u32) -> Result<Packet> {
        let d = self.device();
        let epoch = self.roster.epoch();
        let mode = self.mode();
        let tokens: [[u32; 3]; 5] = std::array::from_fn(|i| phase_token(epoch, i));
        let (readback, ticket) = gpu::native(gpu::checked(d, || -> Result<_> {
            let readback = buffer(
                d,
                "E2 R5 submission-private receipt",
                PACKET_WORDS as u64 * 4,
                B::COPY_DST | B::MAP_READ,
            );
            let tokens = init(
                d,
                "E2 R5 staged receipt constants",
                bytemuck::cast_slice(&tokens),
                B::COPY_SRC,
            );
            let mut e = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 R5 complete candidate publication"),
            });
            self.begin_batch(&mut e)?;
            for (i, mask) in [COMPACT, RASTER, CLASS, MATERIAL, END]
                .into_iter()
                .enumerate()
            {
                if stages & mask == 0 || (mask == CLASS && mode == Mode::FullScan) {
                    continue;
                }
                match mask {
                    COMPACT => self.encode_compact(&mut e),
                    RASTER => self.encode_raster(&mut e),
                    CLASS => self.encode_class(&mut e)?,
                    MATERIAL => self.encode_material(&mut e),
                    END => self.marker(&mut e, Stage::Joint, None),
                    _ => unreachable!("R5 phase masks"),
                }
                // Evidence that this submission encoded the phase, not that its
                // shader produced the right words. Audit checks directory/pixels.
                e.copy_buffer_to_buffer(&tokens, 12 * i as u64, &readback, 12 * i as u64, Some(12));
            }
            e.copy_buffer_to_buffer(
                &self.list,
                4 * abi::CULL_STATUS as u64,
                &readback,
                4 * PHASE_WORDS as u64,
                Some(16),
            );
            e.copy_buffer_to_buffer(
                &self.list,
                4 * u64::from(self.plan.class_base()),
                &readback,
                4 * (PHASE_WORDS + 4) as u64,
                Some(20),
            );
            // Content-derived marker may validly be zero; observation only.
            e.copy_buffer_to_buffer(
                &self.sink,
                0,
                &readback,
                4 * (PACKET_WORDS - 1) as u64,
                Some(4),
            );
            let ticket = crate::gpu::submit_native(q, [e.finish()], "E2 R5 candidate publication")?;
            Ok((readback, ticket))
        }))??;
        Ok(Packet {
            device: d.clone(),
            readback,
            ticket,
            epoch,
            plan: self.plan,
            mode,
        })
    }

    /// Test a genuinely run successful packet followed by fresh submissions
    /// missing stages over the same previously successful storage.
    pub fn probe_publication(&self, q: &wgpu::Queue) -> Result<()> {
        if self.options.probe.is_none() || self.mode() != Mode::PixelCompact {
            return Err("R5 publication injection requires compact probe".into());
        }
        for mask in [
            0,
            COMPLETE ^ COMPACT,
            COMPLETE ^ RASTER,
            COMPLETE ^ CLASS,
            COMPLETE ^ MATERIAL,
            COMPLETE ^ END,
        ] {
            if mask != 0 {
                // Establish stale successful device state before each omission.
                self.submit_packet(q, COMPLETE)?.check()?;
            }
            let error = self
                .submit_packet(q, mask)?
                .check()
                .err()
                .ok_or("R5 wrongly accepted an incomplete chain")?;
            if error.to_string() != "R5 incomplete or stale submission phase receipt" {
                return Err(error);
            }
        }
        if self.submit_packet(q, 0)?.check().is_ok() {
            return Err("R5 accepted empty re-submit after a prior chain".into());
        }
        self.submit_packet(q, COMPLETE)?.check()?;
        if self.submit_packet(q, 0)?.check().is_ok() {
            return Err("R5 accepted empty re-submit after a prior success".into());
        }
        Ok(())
    }
}

const COMPACT: u32 = 1;
const RASTER: u32 = 2;
const CLASS: u32 = 4;
const MATERIAL: u32 = 8;
const END: u32 = 16;
const COMPLETE: u32 = 31;
const PHASE_WORDS: usize = 5 * 3;
const PACKET_WORDS: usize = PHASE_WORDS + 4 + 5 + 1;

fn phase_token(epoch: u64, i: usize) -> [u32; 3] {
    [0xe250_0001 + i as u32, epoch as u32, (epoch >> 32) as u32]
}

struct Packet {
    device: wgpu::Device,
    readback: wgpu::Buffer,
    ticket: wgpu::SubmissionIndex,
    epoch: u64,
    plan: abi::Layout,
    mode: Mode,
}

impl Packet {
    fn check(self) -> Result<u32> {
        let Self {
            device,
            readback,
            ticket,
            epoch,
            plan,
            mode,
        } = self;
        let words = capture::submitted(&device, &readback, ticket, capture::words)?;
        validate_packet(&words, epoch, plan, mode)
    }
}

fn validate_packet(words: &[u32], epoch: u64, plan: abi::Layout, mode: Mode) -> Result<u32> {
    if words.len() != PACKET_WORDS {
        return Err("R5 receipt length".into());
    }
    for (i, phase) in words[..PHASE_WORDS].chunks_exact(3).enumerate() {
        let expected = if mode == Mode::FullScan && i == 2 {
            [0; 3]
        } else {
            phase_token(epoch, i)
        };
        if phase != expected {
            return Err("R5 incomplete or stale submission phase receipt".into());
        }
    }
    let cull = &words[PHASE_WORDS..PHASE_WORDS + 4];
    abi::check_batch_status(1, &[cull[3]])?;
    if cull[0] != 0 || cull[1] > plan.ordinal_capacity() || cull[2] != plan.entities() {
        return Err(abi::Error::DeviceFault(abi::FAULT_CULL).into());
    }
    let class = &words[PHASE_WORDS + 4..PACKET_WORDS - 1];
    let compact = mode == Mode::PixelCompact;
    let expected = if compact { 0 } else { abi::UNARMED };
    if class[0] != expected {
        if class[0] == 0 {
            return Err("R5 full-scan receipt unexpectedly armed classification".into());
        }
        return Err(abi::Error::DeviceFault(class[0]).into());
    }
    if class[1] > plan.job_capacity()
        || class[2] != plan.entities()
        || class[3] != plan.job_capacity()
        || class[4] != if compact { 2 } else { 0 }
    {
        return Err("R5 receipt classification envelope".into());
    }
    Ok(words[PACKET_WORDS - 1])
}

/// One queue submission with private receipt, already enqueued on creation.
/// It intentionally has no reference to old drawable Resident resources.
pub struct Pending {
    packet: Packet,
    image: Published,
}

impl Pending {
    pub fn confirm(mut self) -> Result<Published> {
        self.image.observed_marker = self.packet.check()?;
        Ok(self.image)
    }
}

/// Confirmed immutable output. No command API; stale output can be displayed
/// but not used to submit old draws after an in-place edit.
pub struct Published {
    epoch: u64,
    device: wgpu::Device,
    camera: Camera,
    vis: Target,
    depth: Target,
    resolved: Target,
    source: Option<Target>,
    observed_marker: u32,
}

impl Published {
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Merely observed in this submission; independent CPU audit compares it.
    pub fn observed_marker(&self) -> u32 {
        self.observed_marker
    }
    pub fn read(&self, q: &wgpu::Queue) -> Result<FrameImage> {
        capture::image(
            &self.device,
            q,
            self.camera,
            [&self.vis, &self.depth, &self.resolved],
            self.source.as_ref(),
        )
    }
    pub fn replace(&mut self, new: Self) -> Result<Self> {
        if new.epoch <= self.epoch {
            return Err("R5 publication epoch did not increase".into());
        }
        Ok(std::mem::replace(self, new))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stage {
    Compact,
    Raster,
    Class,
    Material,
    PostRaster,
    Joint,
}

pub struct Record<'x, 'p, 'r, 's> {
    frame: &'x Frame<'p, 'r, 's>,
    e: &'x mut wgpu::CommandEncoder,
}

impl Record<'_, '_, '_, '_> {
    pub fn reset_batch(&mut self) -> Result<()> {
        self.frame.begin_batch(self.e)
    }
    pub fn work(&mut self, stage: Stage) -> Result<()> {
        match stage {
            Stage::Compact => {
                self.frame.encode_compact(self.e);
                Ok(())
            }
            Stage::Raster => {
                self.frame.encode_raster(self.e);
                Ok(())
            }
            Stage::Class => self.frame.encode_class(self.e),
            Stage::Material => {
                self.frame.encode_material(self.e);
                Ok(())
            }
            Stage::PostRaster => self.frame.encode_resolve(self.e),
            Stage::Joint => self.frame.encode_joint(self.e),
        }
    }
    pub fn marker(&mut self, stage: Stage, stamp: Option<(&wgpu::QuerySet, u32)>) {
        self.frame.marker(self.e, stage, stamp);
    }
    pub fn probe_visibility(&mut self, words: &[u32]) -> Result<()> {
        self.frame.encode_probe_visibility(self.e, words)
    }
    pub fn probe_status(&mut self, to: &wgpu::Buffer, offset: u64) -> Result<()> {
        self.frame.copy_probe_status(self.e, to, offset)
    }
}

pub struct Submission {
    pub ticket: wgpu::SubmissionIndex,
    pub encode: std::time::Duration,
    pub before: std::time::Instant,
    pub after: std::time::Instant,
    done: std::sync::mpsc::Receiver<std::time::Instant>,
}

pub struct Observation {
    pub completed: std::time::Instant,
    pub encode: std::time::Duration,
    pub submit: std::time::Duration,
    pub from_start: std::time::Duration,
    pub from_return: std::time::Duration,
}

impl Submission {
    pub fn wait(self, device: &wgpu::Device) -> Result<Observation> {
        const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(self.ticket),
            timeout: Some(TIMEOUT),
        })?;
        let done = self.done.recv_timeout(TIMEOUT)?;
        Ok(Observation {
            completed: done,
            encode: self.encode,
            submit: self
                .after
                .checked_duration_since(self.before)
                .ok_or("R5 reversed submit clock")?,
            from_start: done
                .checked_duration_since(self.before)
                .ok_or("R5 reversed callback clock")?,
            from_return: done
                .checked_duration_since(self.after)
                .ok_or("R5 callback preceded registration")?,
        })
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct Directory {
    pub ends: abi::Ranges,
    pub draws: Vec<[u32; 4]>,
    pub entries: Vec<[u32; 2]>,
}

pub struct ClassReadback {
    pub header: [u32; 16],
    pub tail: Vec<u32>,
    pub args: Vec<u32>,
}

impl ClassReadback {
    pub fn decode(&self, l: abi::Layout) -> Result<abi::Decoded<'_>> {
        Ok(abi::decode_device(l, &self.header, &self.tail, &self.args)?)
    }
}

pub fn batch_words(q: &wgpu::Queue, slots: &[&Frame<'_, '_, '_>]) -> Result<Vec<u32>> {
    let first = slots.first().ok_or("R5 empty batch slots")?;
    let d = first.device();
    capture::capture(
        d,
        q,
        4 * slots.len() as u64,
        |e, to| {
            for (i, slot) in slots.iter().enumerate() {
                slot.copy_batch_status(e, to, 4 * i as u64)?;
            }
            Ok(())
        },
        capture::words,
    )
}

pub fn read_audit_words(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u32>> {
    Ok(super::super::readback::read_buffer(
        d,
        q,
        buffer,
        buffer.size(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> abi::Layout {
        abi::Layout::new(
            abi::Request {
                width: 17,
                height: 19,
                entities: 2,
                ordinal_capacity: 12,
                reserve_r1_trailer: false,
                job_capacity: None,
            },
            abi::Limits {
                max_buffer_bytes: 64 << 10,
                max_storage_binding_bytes: 64 << 10,
                max_texture_side: 64,
                max_groups: 65_535,
                max_group_size_x: 128,
                max_group_size_y: 8,
                max_group_invocations: 128,
                max_group_storage_bytes: 16 << 10,
                frame_and_class_budget: 64 << 10,
            },
        )
        .unwrap()
    }

    #[test]
    fn publication_receipt_fails_closed_and_marker_is_observation() {
        let (p, epoch) = (plan(), (1u64 << 47) | 1);
        let mut words = [0; PACKET_WORDS];
        assert!(validate_packet(&words, epoch, p, Mode::PixelCompact).is_err());
        for (i, stage) in words[..PHASE_WORDS].chunks_exact_mut(3).enumerate() {
            stage.copy_from_slice(&phase_token(epoch, i));
        }
        words[PHASE_WORDS..].copy_from_slice(&[0, 6, 2, 0, 0, 0, 2, 323, 2, 0]);
        assert_eq!(
            validate_packet(&words, epoch, p, Mode::PixelCompact).unwrap(),
            0
        );
        assert!(validate_packet(&words, epoch - 1, p, Mode::PixelCompact).is_err());
        for i in 0..5 {
            let mut missing = words;
            missing[i * 3..i * 3 + 3].fill(0);
            assert!(validate_packet(&missing, epoch, p, Mode::PixelCompact).is_err());
        }
        words[PHASE_WORDS + 3] = abi::FAULT_CAPACITY;
        assert!(validate_packet(&words, epoch, p, Mode::PixelCompact).is_err());
    }
}

//! Isolated two-entity R1 × R5 runner. Register only as a child of `runner`
//! (`#[path = "cross/mod.rs"] pub mod cross;`) after integration approval.
//! The registered fixed-B N runner is deliberately left untouched.

mod bridge;
mod fault;
mod witness;

use super::{
    B, Camera, D, Entity, Expansion, Frame, FrameImage, Instance, MaterialMode, Mode, Options,
    PrepareTime, Renderer, Result, S, Stage, Submission, T, Target, U, V, XYZ, abi, all, bind,
    buffer, capture, compute, gpu, grid, init, layout, pass, pipeline_layout, raster_pipeline,
    shader, storage, view,
};
use crate::gpu::e2_resolve::{self, SparseDrawList, sparse};
use std::time::Instant;

pub use fault::probe_r1_sticky;
pub use witness::{Counters, Health, Terminal};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Arm {
    FixedFull = 0,
    SparseFull = 1,
    FixedPixel = 2,
    SparsePixel = 3,
}

impl Arm {
    pub const ALL: [Self; 4] = [
        Self::FixedFull,
        Self::SparseFull,
        Self::FixedPixel,
        Self::SparsePixel,
    ];

    pub const fn tag(self) -> &'static str {
        match self {
            Self::FixedFull => "fixed-full",
            Self::SparseFull => "sparse-full",
            Self::FixedPixel => "fixed-pixel",
            Self::SparsePixel => "sparse-pixel",
        }
    }

    pub const fn sparse(self) -> bool {
        matches!(self, Self::SparseFull | Self::SparsePixel)
    }

    pub const fn mode(self) -> Mode {
        match self {
            Self::FixedFull | Self::SparseFull => Mode::FullScan,
            Self::FixedPixel | Self::SparsePixel => Mode::PixelCompact,
        }
    }
}

pub struct Program<'r> {
    inner: super::Program<'r>,
    sparse_marker_layout: wgpu::BindGroupLayout,
    sparse_marker: wgpu::ComputePipeline,
}

impl<'r> Program<'r> {
    pub fn new(base: &'r Renderer) -> Result<Self> {
        let d = &base.device;
        let c = bridge::source(
            shader::B_CULL,
            d.limits().max_compute_workgroups_per_dimension,
        )?;
        let v = shader::raster_source(shader::B_RASTER, true)?;
        let r = shader::resolve_source(shader::B_RESOLVE, true)?;
        let class = gpu::native(gpu::Classifier::new(d, true))?;
        Ok(gpu::native(gpu::checked(d, || {
            let a = storage(true);
            let w = storage(false);
            let cull_layout = layout(d, "R1×R5 cross N cull", S::COMPUTE, &[a, a, w, w, U, w, U]);
            let lc = pipeline_layout(d, "R1×R5 cross cull", &[Some(&cull_layout)]);
            let ld = pipeline_layout(d, "R1×R5 cross fixed draw", &[Some(&base.draw_layout)]);
            let lr = pipeline_layout(d, "R1×R5 cross Q46", &[Some(&base.resolve_layout)]);
            let la = pipeline_layout(
                d,
                "R1×R5 cross Q46 audit",
                &[Some(&base.resolve_layout), Some(&base.source_layout)],
            );
            let metadata_layout = layout(d, "R1×R5 cross metadata", S::COMPUTE, &[a, w, U]);
            let lm = pipeline_layout(d, "R1×R5 cross metadata", &[Some(&metadata_layout)]);
            let sparse_marker_layout = layout(
                d,
                "R1×R5 cross original sparse terminal",
                S::COMPUTE,
                &[a, a, a, w],
            );
            let ls = pipeline_layout(
                d,
                "R1×R5 cross original sparse terminal",
                &[Some(&sparse_marker_layout)],
            );
            let c = e2_resolve::shader(d, "R1×R5 cross ordinal producer", &c);
            let v = e2_resolve::shader(d, "R1×R5 cross fixed B", &v);
            let r = e2_resolve::shader(d, "R1×R5 cross Q46 lookup", &r);
            let m = e2_resolve::shader(d, "R1×R5 cross metadata", include_str!("../marker.wgsl"));
            let s = e2_resolve::shader(d, "R1×R5 cross original sparse marker", sparse::MARKER);
            // Warm up the original sparse pipeline factory only once, outside all arms.
            base.r1();
            Self {
                inner: super::Program {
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
                },
                sparse_marker_layout,
                sparse_marker: compute(d, &ls, &s, "sparse_prepared"),
            }
        }))?)
    }

    pub fn prepare<'p, 's>(
        &'p self,
        camera: Camera,
        inputs: &[Instance<'s>; 2],
        arm: Arm,
        options: Options,
    ) -> Result<CrossFrame<'p, 'r, 's>> {
        let start = Instant::now();
        let d = self.inner.device();
        let base = self.inner.base;
        if options.mode != arm.mode() || inputs[0].version.stable_id >= inputs[1].version.stable_id
        {
            return Err("R5 cross arm mode or frozen entity order".into());
        }
        if inputs[0].version.geometry.resident_id == inputs[1].version.geometry.resident_id
            && !std::ptr::eq(inputs[0].asset, inputs[1].asset)
        {
            return Err("R5 cross two assets share a Resident identity".into());
        }
        let parts = [inputs[0].legacy_parts()?, inputs[1].legacy_parts()?];
        let versions = [inputs[0].version(), inputs[1].version()];
        let published =
            parts.map(|(_, e)| (e.primitive_count as u64, e.stats.quads, e.stats.b_enabled));
        let natural = u32::try_from(
            published[0]
                .0
                .checked_add(published[1].0)
                .ok_or("R5 cross primitive sum")?
                .max(1),
        )?;
        let probe = options.probe.unwrap_or_default();
        if probe
            .ordinal_capacity
            .is_some_and(|n| !(1..natural).contains(&n))
            || (arm.mode() == Mode::FullScan && probe.job_capacity.is_some())
        {
            return Err("R5 cross invalid probe capacity".into());
        }
        let mut caps = gpu::limits(d, options.budget);
        if let Some(limit) = probe.dispatch_limit {
            caps.max_groups = caps.max_groups.min(limit);
        }
        let d_limit = d.limits().max_compute_workgroups_per_dimension;
        let c = probe.ordinal_capacity.unwrap_or(natural);
        // Same legal geometry domain on all arms, even when only Fixed is selected.
        bridge::validate_capacity(c, d_limit)?;
        let bound = caps.max_buffer_bytes.min(caps.max_storage_binding_bytes);
        let sparse_sizes = if arm.sparse() {
            Some(bridge::SparseSizes::new(c, published, bound, d_limit)?)
        } else {
            None
        };
        if arm.mode() == Mode::FullScan {
            caps.frame_and_class_budget = u64::MAX;
        }
        let plan = abi::Layout::new(
            abi::Request {
                width: camera.width,
                height: camera.height,
                entities: 2,
                ordinal_capacity: c,
                reserve_r1_trailer: true,
                job_capacity: if arm.mode() == Mode::FullScan {
                    Some(0)
                } else {
                    probe.job_capacity
                },
            },
            caps,
        )?;
        if 4 * u64::from(plan.class_base()) != sparse::dispatch_at(c) + 16 {
            return Err("R5 cross R1 dispatch trailer offset drift".into());
        }
        let roster = abi::Roster::new(options.epoch, plan, &versions)?;
        let mut params = Vec::new();
        params.try_reserve_exact(2)?;
        let mut entities = Vec::new();
        entities.try_reserve_exact(2)?;
        let mut entity_bytes = 0u64;
        for (i, (x, (resident, edges))) in inputs.iter().zip(parts).enumerate() {
            let (.., n, config) = resident.resolve_inputs();
            if resident.material_mode() != MaterialMode::Raw
                || edges.config != config
                || resident.revision() != versions[i].geometry.revision
                || edges.revision != resident.revision()
            {
                return Err(
                    "R5 cross requires original B/Q46, same-generation asset and edge table".into(),
                );
            }
            let p = camera.params(x.pose(), Expansion::B, n, i as u32, c)?;
            let scratch = 8 * (u64::from(n) + u64::from(n.div_ceil(64))).max(1);
            if scratch > bound {
                return Err("R5 cross cull scratch limit".into());
            }
            grid(n, d_limit)?;
            entity_bytes = entity_bytes
                .checked_add(scratch + std::mem::size_of_val(&p) as u64)
                .ok_or("R5 cross entity bytes")?;
            params.push((p, n, scratch));
        }
        let bytes = (if arm.mode() == Mode::PixelCompact {
            plan.total_buffer_bytes()
        } else {
            plan.frame_bytes()
        }) + u64::from(plan.pixels()) * (if options.diagnostic { 28 } else { 12 })
            + 32
            + entity_bytes
            + 16
            + 4
            + sparse_sizes.map_or(0, bridge::SparseSizes::total);
        if bytes > options.budget {
            return Err(format!("R5 cross slot budget: {bytes} > {}", options.budget).into());
        }
        let (mut frame, sparse_data) = gpu::native(gpu::checked(d, || -> Result<_> {
            let list = buffer(
                d,
                "R1×R5 cross single ordinal map + trailer",
                plan.frame_bytes(),
                B::STORAGE | B::INDIRECT | B::COPY_SRC | B::COPY_DST,
            );
            let draw_args = buffer(
                d,
                "R1×R5 cross fixed draw",
                32,
                B::STORAGE | B::INDIRECT | B::COPY_SRC,
            );
            let resources = if arm.sparse() {
                Some(sparse::Resources::new(
                    d,
                    base.r1(),
                    &list,
                    parts.map(|(_, edges)| edges),
                    c,
                )?)
            } else {
                None
            };
            if let (Some(r), Some(s)) = (&resources, sparse_sizes) {
                if r.args.size() != s.args || r.triangles.size() != s.triangles {
                    return Err("R5 cross R1 allocation drift".into());
                }
            }
            let probe_vis = options
                .probe
                .is_some()
                .then_some(T::COPY_DST)
                .unwrap_or(T::empty());
            let vis = Target::new(
                d,
                "R1×R5 cross V",
                camera,
                V,
                T::RENDER_ATTACHMENT | probe_vis,
            );
            let depth = Target::new(d, "R1×R5 cross D32", camera, D, T::RENDER_ATTACHMENT);
            let resolved = Target::new(d, "R1×R5 cross M", camera, V, T::STORAGE_BINDING);
            let source = options
                .diagnostic
                .then(|| Target::new(d, "R1×R5 cross source", camera, XYZ, T::STORAGE_BINDING));
            let source_group = source
                .as_ref()
                .map(|t| bind(d, "R1×R5 cross source", &base.source_layout, [view(t)]));
            let sink = buffer(d, "R1×R5 cross terminal sink", 4, B::STORAGE | B::COPY_SRC);
            let marker = |t: &Target| {
                bind(
                    d,
                    "R1×R5 cross terminal image",
                    &base.marker_layout,
                    [view(t), sink.as_entire_binding()],
                )
            };
            let end = marker(&resolved);
            let raster_end = marker(&vis);
            let cull_cfg = init(
                d,
                "R1×R5 cross cull cfg",
                bytemuck::bytes_of(&plan.cull_words()),
                B::UNIFORM,
            );
            let metadata_end = bind(
                d,
                "R1×R5 cross metadata terminal",
                &self.inner.metadata_layout,
                all(&[&list, &sink, &cull_cfg]),
            );
            let mut binding = std::time::Duration::ZERO;
            for ((resident, edges), (p, n, size)) in parts.into_iter().zip(params) {
                let (arena, micro, banks, ..) = resident.resolve_inputs();
                let uniform = init(d, "R1×R5 cross Params", bytemuck::bytes_of(&p), B::UNIFORM);
                let scratch = buffer(d, "R1×R5 cross per-entity cull", size, B::STORAGE);
                let now = Instant::now();
                let cull = bind(
                    d,
                    "R1×R5 cross cull entity",
                    &self.inner.cull_layout,
                    all(&[
                        arena, micro, &scratch, &list, &uniform, &draw_args, &cull_cfg,
                    ]),
                );
                let mut draw_words = all(&[
                    arena,
                    micro,
                    &list,
                    &uniform,
                    &base.templates,
                    &edges.buffer,
                ]);
                let draw_layout = if let Some(r) = &resources {
                    draw_words.push(r.triangles.as_entire_binding());
                    &base.r1().draw_layout
                } else {
                    &base.draw_layout
                };
                let draw = bind(d, "R1×R5 cross draw entity", draw_layout, draw_words);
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
                    &base.templates,
                ]);
                let resolve = bind(
                    d,
                    "R1×R5 cross Resolve entity",
                    &base.resolve_layout,
                    read.into_iter()
                        .chain([view(&vis), view(&depth), view(&resolved)]),
                );
                binding += now.elapsed();
                entities.push(Entity {
                    cull,
                    draw,
                    resolve,
                    n,
                });
            }
            let sparse_data = resources.map(|r| {
                let now = Instant::now();
                let marker = bind(
                    d,
                    "R1×R5 cross sparse terminal",
                    &self.sparse_marker_layout,
                    all(&[&list, &r.args, &r.triangles, &sink]),
                );
                binding += now.elapsed();
                Sparse {
                    resources: r,
                    marker,
                }
            });
            Ok((
                Frame {
                    program: &self.inner,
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
                    class: None,
                    end,
                    raster_end,
                    metadata_end,
                    sink,
                    bytes,
                    d_limit,
                    prepare_time: PrepareTime {
                        total: std::time::Duration::ZERO,
                        entity_bindings: binding,
                    },
                    _assets: std::marker::PhantomData,
                },
                sparse_data,
            ))
        }))??;
        if arm.mode() == Mode::PixelCompact {
            frame.class = Some(gpu::native(gpu::Frame::new(
                d,
                &self.inner.class,
                plan,
                options.budget,
                &frame.list,
                gpu::Targets {
                    visibility: &frame.vis.view,
                    output: &frame.resolved.view,
                    source: frame.source.as_ref().map(|s| &s.view),
                },
            ))?);
        }
        frame.prepare_time.total = start.elapsed();
        Ok(CrossFrame {
            p: self,
            frame,
            sparse: sparse_data,
        })
    }
}

struct Sparse {
    resources: sparse::Resources,
    marker: wgpu::BindGroup,
}

pub struct CrossFrame<'p, 'r, 's> {
    p: &'p Program<'r>,
    frame: Frame<'p, 'r, 's>,
    sparse: Option<Sparse>,
}

impl<'p, 'r, 's> CrossFrame<'p, 'r, 's> {
    pub fn arm(&self) -> Arm {
        Arm::ALL[usize::from(self.sparse.is_some())
            + 2 * usize::from(self.frame.mode() == Mode::PixelCompact)]
    }
    pub fn mode(&self) -> Mode {
        self.frame.mode()
    }
    pub fn prepare_time(&self) -> PrepareTime {
        self.frame.prepare_time()
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.frame.allocated_bytes()
    }

    fn compact(&self, e: &mut wgpu::CommandEncoder) {
        self.frame.encode_compact(e);
        if let Some(s) = &self.sparse {
            s.resources.encode(
                e,
                self.p.inner.base.r1(),
                &self.frame.list,
                self.frame.plan.ordinal_capacity(),
            );
        }
    }

    fn raster(&self, e: &mut wgpu::CommandEncoder) {
        let Some(s) = &self.sparse else {
            return self.frame.encode_raster(e);
        };
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("R1×R5 cross original sparse B draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.frame.vis.view,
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
                view: &self.frame.depth.view,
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
        p.set_pipeline(&self.p.inner.base.r1().draw);
        for (i, x) in self.frame.entities.iter().enumerate() {
            p.set_bind_group(0, &x.draw, &[]);
            p.draw_indirect(&s.resources.args, 16 * i as u64);
        }
    }

    pub fn record(
        &self,
        q: &wgpu::Queue,
        label: &str,
        fill: impl FnOnce(&mut Record<'_, 'p, 'r, 's>) -> Result<()>,
    ) -> Result<Submission> {
        let start = Instant::now();
        let mut e = self
            .frame
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        fill(&mut Record { x: self, e: &mut e })?;
        let cmd = e.finish();
        let before = Instant::now();
        let ticket = crate::gpu::submit_native(q, [cmd], label)?;
        let after = Instant::now();
        let (tx, done) = std::sync::mpsc::sync_channel(1);
        q.on_submitted_work_done(move || {
            let _ = tx.send(Instant::now());
        });
        Ok(Submission {
            ticket,
            encode: before.duration_since(start),
            before,
            after,
            done,
        })
    }

    /// Private chain always re-runs geometry → visibility → classification → Q46.
    /// No raw encoder or candidate image escapes the renderer before validation.
    pub fn audit(&self, q: &wgpu::Queue) -> Result<Audited> {
        self.record(q, "R1×R5 cross correctness", |e| {
            e.reset_batch()?;
            e.work(Stage::Joint)?;
            e.marker(Stage::Joint, None);
            Ok(())
        })?
        .wait(self.frame.device())?;
        self.read_health(q)?.check()?;
        self.read_terminal(q, Stage::Joint)?.check()?;
        let directory = self.frame.read_directory(q)?;
        self.check_bridge(q, &directory)?;
        let image = self.frame.read_image(q)?;
        let foreground = image.vis.iter().filter(|&&v| v != abi::SKY).count();
        if self.mode() == Mode::PixelCompact {
            let raw = self.frame.read_class(q)?;
            let actual = raw.decode(self.frame.plan)?;
            if actual.ranges != directory.ends {
                return Err("R5 cross class ownership differs from the raster directory".into());
            }
            abi::verify_device(
                self.frame.plan,
                &directory.ends,
                &image.vis,
                0,
                &actual.segments,
                actual.jobs,
            )?;
        }
        let triangles = self
            .sparse
            .as_ref()
            .map(|s| s.resources.read(self.frame.device(), q))
            .transpose()?;
        Ok(Audited {
            directory,
            image,
            triangles,
            foreground,
        })
    }
}

pub struct Audited {
    pub directory: super::Directory,
    pub image: FrameImage,
    pub triangles: Option<SparseDrawList>,
    pub foreground: usize,
}

pub struct Record<'e, 'p, 'r, 's> {
    x: &'e CrossFrame<'p, 'r, 's>,
    e: &'e mut wgpu::CommandEncoder,
}

impl Record<'_, '_, '_, '_> {
    pub fn reset_batch(&mut self) -> Result<()> {
        // Only R5 batch status is cleared. R1 sticky spans the whole Frame.
        self.x.frame.begin_batch(self.e)
    }

    pub fn work(&mut self, stage: Stage) -> Result<()> {
        match stage {
            Stage::Compact => self.x.compact(self.e),
            Stage::Raster => self.x.raster(self.e),
            Stage::Class => self.x.frame.encode_class(self.e)?,
            Stage::Material => self.x.frame.encode_material(self.e),
            Stage::PostRaster => self.x.frame.encode_resolve(self.e)?,
            Stage::Joint => {
                self.x.compact(self.e);
                self.x.raster(self.e);
                self.x.frame.encode_resolve(self.e)?;
            }
        }
        Ok(())
    }

    pub fn marker(&mut self, stage: Stage, stamp: Option<(&wgpu::QuerySet, u32)>) {
        if let (Stage::Compact, Some(s)) = (stage, &self.x.sparse) {
            let mut p = pass(self.e, "R1×R5 cross original sparse terminal", stamp);
            p.set_pipeline(&self.x.p.sparse_marker);
            p.set_bind_group(0, &s.marker, &[]);
            p.dispatch_workgroups(1, 1, 1);
        } else {
            self.x.frame.marker(self.e, stage, stamp);
        }
    }
}

#[cfg(test)]
mod tests;

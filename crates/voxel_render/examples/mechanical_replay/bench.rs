use crate::{
    Frontend, Result, Upload,
    audit::{self, Readout},
    cli::{Mode, Options},
    logic::Logic,
    mesh,
    targets::{Lighting, Targets},
    timing::{self, Clock},
    tree,
    view::{self, OFFSET, mix},
    workload,
};
use bootstarp_render::OffscreenDevice;
use std::{
    sync::{Arc, OnceLock},
    time::Instant,
};

pub struct Bench {
    pub opt: Options,
    g: OffscreenDevice,
    models: Vec<voxel::VoxelModel>,
    logic: Logic,
    path: Box<dyn Frontend>,
    tape: Option<crate::tape::Tape>,
    light: Lighting,
    targets: [Targets; 2],
    clock: Option<Clock>,
    inflight: [Option<wgpu::SubmissionIndex>; 2],
    rows: Vec<Row>,
    i: u32,
    digest: u64,
    origin: Instant,
    finished: bool,
}
struct Row {
    phase: &'static str,
    rev: u64,
    motion: u64,
    view: u64,
    event: u64,
    bricks: u32,
    removed: u32,
    placed: u32,
    replaced: u32,
    slopes: u32,
    bytes: u64,
    units: u32,
    draws: [u32; 4],
    eyes: [f64; 3],
    forward: [f64; 3],
    digest: u64,
    start: Instant,
    edit_start: Instant,
    submit: Instant,
    done: Arc<OnceLock<Instant>>,
    present: Option<(Instant, Instant)>,
    ns: [u128; 6],
}
impl Bench {
    pub fn new(
        g: OffscreenDevice,
        opt: Options,
        surface: Option<wgpu::TextureFormat>,
    ) -> Result<Self> {
        let limits = g.device.limits();
        if [opt.w, opt.h, opt.shadow]
            .into_iter()
            .any(|x| x > limits.max_texture_dimension_2d)
        {
            return Err("回放尺寸超过真实设备限制".into());
        }
        let world = workload::World::new(opt.seed)?;
        if world.models.len() != 31 {
            return Err("场景必须有31个实体".into());
        }
        let initial = world.initial_hash();
        let tape = crate::tape::Tape::new(&opt, &world.models)?;
        let occupancy: u64 = world
            .models
            .iter()
            .map(voxel::VoxelModel::occupied_voxels)
            .sum();
        let path = match opt.path.as_str() {
            "mesh" => mesh::create(&g, &world.models)?,
            p => tree::create(&g, &world.models, p == "tree-tight")?,
        };
        let light = Lighting::new(&g.device, surface);
        let targets = std::array::from_fn(|_| Targets::new(&g.device, &opt, &light));
        let clock = if opt.mode == Mode::Gpu {
            Some(Clock::new(&g, opt.total())?)
        } else {
            None
        };
        let sub = g
            .queue
            .submit([])
            .ok_or("replay upload submission failed")?;
        timing::wait(&g, sub)?;
        if let Some(p) = &opt.capture {
            std::fs::create_dir(p)?;
        }
        println!("device {:?}", g.adapter_info);
        println!(
            "setup schema=1 path={} mode={} seed={} size={}x{} shadow={} cascades=3 entities=31 fps_logic=60 period={} frames={} warmup={} edit_every=3 interval_rule=i_mod_3_eq_2 surface={} present_size={}x{} inflight=2 initial={initial:016x} occupied={occupancy} gbuffer=RGBA8_RGBA16F_D32 shadow_format=D32 PCF=2x2 shadow_source=frontend_each_frame csm_split_lambda=0.55 timestamp_period_ns={} marker=executed_end_to_end resolve_after_producer=true",
            opt.path,
            opt.mode.name(),
            opt.seed,
            opt.w,
            opt.h,
            opt.shadow,
            opt.period,
            opt.frames,
            opt.warmup,
            if opt.window { "fifo" } else { "offscreen" },
            if opt.window { opt.present.0 } else { 0 },
            if opt.window { opt.present.1 } else { 0 },
            clock.as_ref().map_or(0., |c| c.period)
        );
        let total = opt.total();
        let models = world.models.clone();
        let logic = Logic::spawn(world)?;
        Ok(Self {
            opt,
            g,
            models,
            logic,
            path,
            tape,
            light,
            targets,
            clock,
            inflight: [None, None],
            rows: Vec::with_capacity(total as usize),
            i: 0,
            digest: initial,
            origin: Instant::now(),
            finished: false,
        })
    }
    pub fn done(&self) -> bool {
        self.i == self.opt.total()
    }
    pub fn frame(&mut self, start: Instant, surface: Option<&wgpu::TextureView>) -> Result<()> {
        let i = self.i;
        let slot = (i % 2) as usize;
        let t = &self.targets[slot];
        let g = &self.g;
        if surface.is_some() != self.opt.window || self.done() {
            return Err("回放帧/表面契约错误".into());
        }
        let edit_start = Instant::now();
        self.logic.request(i)?; // 在双缓冲槽限流之前报时，不能从编辑延迟中剔除这段排队。
        let aw = Instant::now();
        if let Some(old) = self.inflight[slot].take() {
            timing::wait(g, old)?;
        }
        let input = Instant::now();
        let motion = workload::motion(i, self.opt.period);
        let (edit, logic_end) = match self.logic.install(i, &mut self.models)? {
            Some((e, t)) => (Some(e), t),
            None => (None, edit_start),
        };
        if edit.is_some() != (i % 3 == 2) {
            return Err("编辑节拍丢失".into());
        }
        let bounds = view::scene_bounds(&motion, &self.models)?;
        let (views, splits) = view::views(&motion, bounds, self.opt.w, self.opt.h, self.opt.shadow);
        let vh = view::hash_views(&views, splits);
        let mut mh = motion.hash;
        // 额外从实际喂给前端的全部 pose/相机值取指纹，不能只核对 phase 名称或帧号。
        for v in motion
            .eye
            .to_array()
            .into_iter()
            .chain(motion.forward.to_array())
            .chain(motion.up.to_array())
            .chain(motion.poses.iter().flat_map(|p| {
                p.translation()
                    .to_array()
                    .into_iter()
                    .chain(p.rotation().to_array())
            }))
        {
            mh = mix(mh, &v.to_le_bytes());
        }
        let audit = self.opt.mode == Mode::Audit && audit::checkpoint(i, &self.opt);
        let old = if audit && edit.is_some() {
            self.path.prepare(g, &motion.poses, &views)?;
            t.write(g, &views, splits);
            let mut e = g.device.create_command_encoder(&Default::default());
            for v in [1, 2, 3, 0] {
                t.geometry(&mut e, self.path.as_ref(), v);
            }
            t.resolve(&mut e, &self.light);
            let sub = g
                .queue
                .submit([e.finish()])
                .ok_or("replay audit draw submission failed")?;
            timing::wait(g, sub)?;
            Some(Readout::get(g, t)?)
        } else {
            None
        };
        let t0 = Instant::now();
        let up = if let Some(ev) = &edit {
            if !(10..=30).contains(&ev.bricks)
                || ev.removed == 0
                || ev.placed == 0
                || ev.slopes == 0
                || ev.entities.is_empty()
            {
                return Err("实际编辑不满足体素/坡/净脏砖门槛".into());
            }
            self.path.update(g, &self.models, &ev.entities)?
        } else {
            Upload::default()
        };
        let ready = Instant::now();
        if edit.is_some() && (up.bytes == 0 || up.units == 0) {
            return Err("发生内容编辑但没有新几何上传".into());
        }
        let revisions = self.path.revisions();
        if revisions.len() != 31
            || revisions
                .iter()
                .zip(&self.models)
                .any(|(&a, b)| a != b.version())
        {
            return Err(format!("GPU 来源修订不齐：frame={i}").into());
        }
        let rev = revisions
            .iter()
            .fold(OFFSET, |h, v| mix(h, &v.to_le_bytes()));
        if let Some(tape) = &mut self.tape {
            tape.frame(i, &motion, &views, splits, edit.as_ref(), revisions);
        }
        self.path.prepare(g, &motion.poses, &views)?;
        t.write(g, &views, splits);
        let prepared = Instant::now();
        let mut e = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three cascades then primary then real shadow resolve"),
            });
        let mut draws = [0; 4];
        let mark = |e: &mut wgpu::CommandEncoder, k| {
            if let Some(c) = &self.clock {
                c.mark(e, i, k)
            }
        };
        mark(&mut e, 0);
        for (k, v) in [1usize, 2, 3, 0].into_iter().enumerate() {
            draws[v] = t.geometry(&mut e, self.path.as_ref(), v);
            mark(&mut e, k as u32 + 1);
        }
        t.resolve(&mut e, &self.light);
        mark(&mut e, 5);
        mark(&mut e, 6);
        if let Some(s) = surface {
            t.blit(&mut e, &self.light, s);
        }
        let cb = e.finish();
        let before_submit = Instant::now();
        let sub = g.queue.submit([cb]);
        let submit = Instant::now();
        let sub = sub.ok_or("replay frame submission failed")?;
        let done = Arc::new(OnceLock::new());
        let set = Arc::clone(&done);
        g.queue.on_submitted_work_done(move || {
            let _ = set.set(Instant::now());
        });
        self.inflight[slot] = Some(sub);
        if audit {
            let read = Readout::get(g, t)?;
            let quarter = self.opt.period / 4;
            read.inspect(
                i,
                motion.phase,
                self.opt.capture.as_deref(),
                i >= self.opt.warmup && i % quarter == quarter / 2,
            )?;
            if let Some(old) = old {
                read.compare_old(&old, i)?;
            }
        }
        let (event, bricks, removed, placed, replaced, slopes) =
            edit.as_ref().map_or((0, 0, 0, 0, 0, 0), |e| {
                (e.hash, e.bricks, e.removed, e.placed, e.replaced, e.slopes)
            });
        for x in [u64::from(i), mh, vh, rev, event] {
            self.digest = mix(self.digest, &x.to_le_bytes());
        }
        self.rows.push(Row {
            phase: motion.phase,
            rev,
            motion: mh,
            view: vh,
            event,
            bricks,
            removed,
            placed,
            replaced,
            slopes,
            bytes: up.bytes,
            units: up.units,
            draws,
            eyes: motion.eye.to_array(),
            forward: motion.forward.to_array(),
            digest: self.digest,
            start,
            edit_start,
            submit,
            done,
            present: None,
            ns: [
                (input - aw).as_nanos(),
                (logic_end - edit_start).as_nanos(),
                (ready - t0).as_nanos(),
                (prepared - ready).as_nanos(),
                (before_submit - prepared).as_nanos(),
                (submit - before_submit).as_nanos(),
            ],
        });
        self.i += 1;
        Ok(())
    }
    pub fn presented(&mut self, call: Instant, ret: Instant) {
        self.rows.last_mut().expect("submitted frame").present = Some((call, ret));
    }
    pub fn finish(&mut self) -> Result<()> {
        if self.finished || !self.done() {
            return Err("回放未完整结束".into());
        }
        self.finished = true;
        let total = self.rows.len();
        let last = (total - 1) % 2;
        timing::wait(
            &self.g,
            self.inflight[last]
                .take()
                .ok_or("missing last submission")?,
        )?;
        let end = Instant::now();
        self.logic.close()?;
        let ticks = self
            .clock
            .as_ref()
            .map(|c| c.collect(&self.g))
            .transpose()?;
        for (j, r) in self.rows.iter().enumerate() {
            let finished = *r.done.get().ok_or("未收到队列完成回调")?;
            let next = self.rows.get(j + 1).map(|r| r.start);
            let ns = |a: Instant, b: Instant| {
                b.checked_duration_since(a)
                    .ok_or("非单调时钟")
                    .map(|d| d.as_nanos())
            };
            let show = |v: Option<u128>| v.map_or_else(|| "na".into(), |n| n.to_string());
            let present = r
                .present
                .map(|(call, _)| ns(r.edit_start, call))
                .transpose()?;
            if self.opt.window != present.is_some() {
                return Err("缺少真实 present".into());
            }
            let [wait, logic, build, prepare, encode, submit] = r.ns;
            let format3 = |v: [f64; 3]| format!("{:.8},{:.8},{:.8}", v[0], v[1], v[2]);
            println!(
                "frame i={j} sample={} phase={} motion={:016x} views={:016x} versions={:016x} event={:016x} digest={:016x} bricks={} removed={} placed={} replaced={} slopes={} upload={} units={} draws={},{},{},{} eye={} forward={} start_ns={} interval_ns={} wait_ns={wait} logic_ns={logic} rebuild_upload_ns={build} prepare_ns={prepare} encode_ns={encode} submit_ns={submit} request_ns={} submitted_ns={} gpu_done_observed_ns={} edit_to_submit_ns={} edit_to_done_ns={} edit_to_present_call_ns={} present_call_ns={} present_return_ns={}",
                u32::from(j >= self.opt.warmup as usize),
                r.phase,
                r.motion,
                r.view,
                r.rev,
                r.event,
                r.digest,
                r.bricks,
                r.removed,
                r.placed,
                r.replaced,
                r.slopes,
                r.bytes,
                r.units,
                r.draws[0],
                r.draws[1],
                r.draws[2],
                r.draws[3],
                format3(r.eyes),
                format3(r.forward),
                ns(self.origin, r.start)?,
                show(next.map(|n| ns(r.start, n)).transpose()?),
                ns(self.origin, r.edit_start)?,
                ns(self.origin, r.submit)?,
                ns(self.origin, finished)?,
                show(
                    (r.bricks > 0)
                        .then(|| ns(r.edit_start, r.submit))
                        .transpose()?
                ),
                show(
                    (r.bricks > 0)
                        .then(|| ns(r.edit_start, finished))
                        .transpose()?
                ),
                show(present.filter(|_| r.bricks > 0)),
                show(r.present.map(|(c, _)| ns(self.origin, c)).transpose()?),
                show(r.present.map(|(_, ret)| ns(self.origin, ret)).transpose()?)
            );
            if let Some(v) = &ticks {
                let t = v[j];
                println!(
                    "gpu i={j} ticks={},{},{},{},{},{},{}",
                    t[0], t[1], t[2], t[3], t[4], t[5], t[6]
                );
            }
        }
        if let Some(tape) = &self.tape {
            tape.finish()?;
        }
        println!(
            "result=passed frames={} measured={} edits={} digest={:016x} measured_window_ns={} through_last_gpu=true with_fifo_present={}",
            total,
            self.opt.frames,
            self.rows.iter().filter(|r| r.bricks != 0).count(),
            self.digest,
            (end - self.rows[self.opt.warmup as usize].start).as_nanos(),
            self.opt.window
        );
        Ok(())
    }
}

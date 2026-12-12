//! R1-only GPU work list. The frozen visibility map and Resolve ABI do not
//! encode any of these fields; the list is consumed only by the vertex stage.
use super::{B, CULL, DRAW, EdgeTable, Error, Result, S, U, all, bind, buffer, compute, init};
use super::{layout, pass, pipeline_layout, raster_pipeline, readback, shader, storage};

pub(super) const COMPACT: &str = include_str!("sparse.wgsl");
pub(super) const MARKER: &str = include_str!("compact_marker.wgsl");
const ORDINAL_CAP: u32 = 1 << 28;
const MAX_TRIANGLES: u64 = u32::MAX as u64 / 3;
const DRAW_WORDS: u64 = 11;

/// Actual GPU vertex stream, in draw order and grouped by complete triangles.
/// The two indirect records are `(vertex_count, instance_count, first_vertex,
/// first_instance)`. These are submission counts, not statistics queries.
#[derive(Debug, PartialEq, Eq)]
pub struct SparseDrawList {
    pub commands: [[u32; 4]; 2],
    tokens: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterTriangle {
    pub ordinal: u32,
    /// Original local triangle in the fixed draw: 0..2 base, 2..10 skirts.
    pub local: u8,
}

impl SparseDrawList {
    pub fn triangles(&self) -> impl ExactSizeIterator<Item = RasterTriangle> + '_ {
        self.tokens.iter().map(|&token| RasterTriangle {
            ordinal: token >> 4,
            local: (token & 15) as u8,
        })
    }
}

pub(super) const fn dispatch_at(cap: u32) -> u64 {
    64 + 8 * cap as u64
}

fn published_triangles(primitives: u64, quads: u64, edges: u64) -> Result<u64> {
    if quads > primitives || edges > quads.saturating_mul(4) {
        return Err(Error::new("R1 published edge/primitive counts disagree"));
    }
    primitives
        .checked_add(quads)
        .zip(edges.checked_mul(2))
        .and_then(|(base, strips)| base.checked_add(strips))
        .ok_or_else(|| Error::new("R1 published triangle count overflow"))
}

#[derive(Debug)]
struct Sizes {
    plan: u64,
    triangles: u64,
}

fn sizes(cap: u32, triangles: u64, binding: u64, grid_limit: u32) -> Result<Sizes> {
    if cap == 0 || cap > ORDINAL_CAP {
        return Err(Error::new("R1 sparse draw exceeds 28-bit token ordinal"));
    }
    if triangles > MAX_TRIANGLES {
        return Err(Error::new("R1 sparse indirect vertex count exceeds u32"));
    }
    let groups = cap.div_ceil(64);
    if groups.min(1024) > grid_limit || groups.div_ceil(1024) > grid_limit {
        return Err(Error::new(
            "R1 sparse indirect dispatch grid exceeds device limits",
        ));
    }
    let plan = 4 * (u64::from(cap) + u64::from(groups));
    let triangles = 4 * triangles.max(1);
    if [plan, triangles, dispatch_at(cap) + 16, 4 * DRAW_WORDS]
        .into_iter()
        .any(|size| size > binding)
    {
        return Err(Error::new(
            "R1 sparse buffers exceed device binding/buffer limits",
        ));
    }
    Ok(Sizes { plan, triangles })
}

fn command_words(raw: &[u32], tri_capacity: u64) -> Result<([[u32; 4]; 2], u32)> {
    let commands = [raw[0..4].try_into().unwrap(), raw[4..8].try_into().unwrap()];
    let [[v0, inst0, first0, base0], [v1, inst1, first1, base1]] = commands;
    let n = raw[9];
    if raw[8] != 0
        || raw[10] != 0
        || u64::from(n) > tri_capacity
        || v0 % 3 != 0
        || v1 % 3 != 0
        || inst0 != u32::from(v0 != 0)
        || inst1 != u32::from(v1 != 0)
        || [first0, base0, base1] != [0; 3]
        || first1 != v0
        || v0
            .checked_add(v1)
            .zip(n.checked_mul(3))
            .is_none_or(|(v, expected)| v != expected)
    {
        return Err(Error::new(format!("R1 invalid sparse draw args {raw:?}")));
    }
    Ok((commands, n))
}

pub(super) struct Pipelines {
    pub(super) frame_prefix: wgpu::ComputePipeline,
    pub(super) draw_layout: wgpu::BindGroupLayout,
    pub(super) draw: wgpu::RenderPipeline,
    compact_layout: wgpu::BindGroupLayout,
    count: wgpu::ComputePipeline,
    prefix: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
}

impl Pipelines {
    pub(super) fn new(dev: &wgpu::Device, cull_layout: &wgpu::BindGroupLayout) -> Self {
        let r = storage(true);
        let w = storage(false);
        let cull = shader(
            dev,
            "E2 R1 standard frame prefix with dispatch trailer",
            CULL,
        );
        let cull_pipeline = pipeline_layout(dev, "E2 R1 cull", &[Some(cull_layout)]);
        let frame_prefix = compute(dev, &cull_pipeline, &cull, "prefix_sparse");
        let draw_layout = layout(
            dev,
            "E2 R1 vertex pulling ABI",
            S::VERTEX,
            &[r, r, r, U, U, r, r],
        );
        let draw_pipeline = pipeline_layout(dev, "E2 R1 draw", &[Some(&draw_layout)]);
        let d = shader(dev, "E2 R1 packed vertex pulling", DRAW);
        let draw = raster_pipeline(dev, &draw_pipeline, &d, "vs_sparse", "fs_main");

        let compact_layout = layout(
            dev,
            "E2 R1 sparse frame ABI",
            S::COMPUTE,
            &[r, r, r, w, w, w, U],
        );
        let compact_pipeline =
            pipeline_layout(dev, "E2 R1 sparse prefix", &[Some(&compact_layout)]);
        let c = shader(dev, "E2 R1 count, prefix and ordered emission", COMPACT);
        Self {
            frame_prefix,
            draw_layout,
            draw,
            compact_layout,
            count: compute(dev, &compact_pipeline, &c, "count_triangles"),
            prefix: compute(dev, &compact_pipeline, &c, "prefix_triangles"),
            emit: compute(dev, &compact_pipeline, &c, "emit_triangles"),
        }
    }
}

pub(super) struct Markers {
    marker_layout: wgpu::BindGroupLayout,
    fixed_marker: wgpu::ComputePipeline,
    sparse_marker: wgpu::ComputePipeline,
}

impl Markers {
    pub(super) fn new(dev: &wgpu::Device) -> Self {
        let r = storage(true);
        let w = storage(false);
        let marker_layout = layout(
            dev,
            "E2 preparation consumer ABI",
            S::COMPUTE,
            &[r, r, r, w],
        );
        let marker_pipeline =
            pipeline_layout(dev, "E2 preparation consumers", &[Some(&marker_layout)]);
        let m = shader(dev, "E2 real preparation consumers", MARKER);
        Self {
            marker_layout,
            fixed_marker: compute(dev, &marker_pipeline, &m, "fixed_prepared"),
            sparse_marker: compute(dev, &marker_pipeline, &m, "sparse_prepared"),
        }
    }

    pub(super) fn marker_bind(&self, frame: &super::Frame<'_>) -> wgpu::BindGroup {
        let (draw, triangles) = frame
            .sparse
            .as_ref()
            .map_or((&frame.list, &frame.list), |f| (&f.args, &f.triangles));
        bind(
            &frame.r.device,
            "E2 real preparation consumer inputs",
            &self.marker_layout,
            all(&[&frame.list, draw, triangles, &frame.sink]),
        )
    }

    pub(super) fn marker(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bind: &wgpu::BindGroup,
        sparse: bool,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let mut p = pass(enc, "E2 preparation consumer", stamp);
        p.set_pipeline(if sparse {
            &self.sparse_marker
        } else {
            &self.fixed_marker
        });
        p.set_bind_group(0, bind, &[]);
        p.dispatch_workgroups(1, 1, 1);
    }
}

pub(super) struct Resources {
    pub(super) args: wgpu::Buffer,
    pub(super) triangles: wgpu::Buffer,
    compact: wgpu::BindGroup,
}

impl Resources {
    pub(super) fn new(
        dev: &wgpu::Device,
        pipes: &Pipelines,
        list: &wgpu::Buffer,
        edges: [&EdgeTable; 2],
        cap: u32,
    ) -> Result<Self> {
        let published = edges.iter().try_fold(0u64, |sum, e| {
            let tris =
                published_triangles(e.primitive_count as u64, e.stats.quads, e.stats.b_enabled)?;
            sum.checked_add(tris)
                .ok_or_else(|| Error::new("R1 combined sparse triangle count overflow"))
        })?;
        let limits = dev.limits();
        let size = sizes(
            cap,
            published,
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
            limits.max_compute_workgroups_per_dimension,
        )?;
        Ok(Self::allocate(
            dev,
            pipes,
            list,
            edges.map(|e| &e.buffer),
            edges.map(|e| e.arena_words()),
            size,
        ))
    }

    fn allocate(
        dev: &wgpu::Device,
        pipes: &Pipelines,
        list: &wgpu::Buffer,
        edges: [&wgpu::Buffer; 2],
        arena_words: [u32; 2],
        size: Sizes,
    ) -> Self {
        let plan = buffer(
            dev,
            "E2 R1 per-ordinal mask/prefix and group counts",
            size.plan,
            B::STORAGE,
        );
        let args = buffer(
            dev,
            "E2 R1 indirect draws and status",
            4 * DRAW_WORDS,
            B::STORAGE | B::INDIRECT | B::COPY_SRC,
        );
        let triangles = buffer(
            dev,
            "E2 R1 ordered triangle stream",
            size.triangles,
            B::STORAGE | B::COPY_SRC,
        );
        let bases = init(
            dev,
            "E2 R1 edge flags bank offsets",
            bytemuck::cast_slice(&[arena_words[0], arena_words[1], 0, 0]),
            B::UNIFORM,
        );
        let compact = bind(
            dev,
            "E2 R1 sparse preparation inputs/outputs",
            &pipes.compact_layout,
            all(&[list, edges[0], edges[1], &plan, &args, &triangles, &bases]),
        );
        Self {
            args,
            triangles,
            compact,
        }
    }

    pub(super) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pipes: &Pipelines,
        frame: &wgpu::Buffer,
        cap: u32,
    ) {
        for (pipe, indirect) in [
            (&pipes.count, true),
            (&pipes.prefix, false),
            (&pipes.emit, true),
        ] {
            let mut p = pass(enc, "E2 R1 stable triangle prefix step", None);
            p.set_pipeline(pipe);
            p.set_bind_group(0, &self.compact, &[]);
            if indirect {
                p.dispatch_workgroups_indirect(frame, dispatch_at(cap));
            } else {
                p.dispatch_workgroups(1, 1, 1);
            }
        }
    }

    pub(super) fn read(&self, dev: &wgpu::Device, q: &wgpu::Queue) -> Result<SparseDrawList> {
        let (commands, n) = self.read_commands(dev, q)?;
        let tokens = if n == 0 {
            vec![]
        } else {
            readback::read_buffer(dev, q, &self.triangles, 4 * u64::from(n))?
        };
        Ok(SparseDrawList { commands, tokens })
    }

    pub(super) fn read_commands(
        &self,
        dev: &wgpu::Device,
        q: &wgpu::Queue,
    ) -> Result<([[u32; 4]; 2], u32)> {
        let raw = readback::read_buffer(dev, q, &self.args, 4 * DRAW_WORDS)?;
        command_words(&raw, self.triangles.size() / 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_rejects_token_vertex_binding_and_grid_overflow() {
        assert!(sizes(ORDINAL_CAP, MAX_TRIANGLES, u64::MAX, 65535).is_ok());
        assert!(sizes(ORDINAL_CAP + 1, 1, u64::MAX, 65535).is_err());
        assert!(sizes(1, MAX_TRIANGLES + 1, u64::MAX, 65535).is_err());
        assert!(sizes(1, 2, dispatch_at(1) + 15, 65535).is_err());
        assert!(sizes(1024 * 64, 2, u64::MAX, 1023).is_err());
        assert_eq!(sizes(1, 0, u64::MAX, 65535).unwrap().triangles, 4);
        assert_eq!(published_triangles(6, 4, 3).unwrap(), 16);
        assert!(published_triangles(6, 4, 17).is_err());
        assert!(published_triangles(u64::MAX, u64::MAX, u64::MAX).is_err());
    }

    #[test]
    fn validates_both_indirect_ranges_and_rejects_wrap() {
        let okay = [6, 1, 0, 0, 9, 1, 6, 0, 0, 5, 0];
        assert_eq!(command_words(&okay, 5).unwrap().1, 5);
        assert!(command_words(&okay, 4).is_err());
        assert!(command_words(&[0; 11], 1).is_ok());
        let mut bad = okay;
        bad[6] = 3;
        assert!(command_words(&bad, 5).is_err());
        let mut sticky = okay;
        sticky[10] = 1;
        assert!(command_words(&sticky, 5).is_err());
        let overflow = [
            u32::MAX,
            1,
            0,
            0,
            3,
            1,
            u32::MAX,
            0,
            0,
            MAX_TRIANGLES as u32 + 1,
            0,
        ];
        assert!(command_words(&overflow, MAX_TRIANGLES + 1).is_err());
        let tokens = SparseDrawList {
            commands: [[3, 1, 0, 0], [0, 0, 3, 0]],
            tokens: vec![((ORDINAL_CAP - 1) << 4) | 9],
        };
        assert_eq!(
            tokens.triangles().next(),
            Some(RasterTriangle {
                ordinal: ORDINAL_CAP - 1,
                local: 9
            })
        );
    }

    #[test]
    #[ignore = "explicit release Vulkan run; requires GPU exclusivity"]
    fn vulkan_sparse_boundaries() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
        const MICRO: u32 = 1 << 31;
        const SLOPE: u32 = 1 << 30;
        let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
        assert_eq!(g.adapter_info.backend, wgpu::Backend::Vulkan);
        println!(
            "R1 boundary device={:?} release={}",
            g.adapter_info,
            !cfg!(debug_assertions)
        );
        let (dev, q) = (&g.device, &g.queue);
        let renderer = super::super::Renderer::new(dev)?;
        let pipes = renderer.r1();
        let markers = Markers::new(dev);
        let edge_mask = |e: usize, micro: bool, a: u32| {
            a as u8 ^ if e == 0 { 0 } else { 15 } ^ if micro { 5 } else { 0 }
        };
        let edges = [0, 1].map(|e| {
            let mut bytes = [0u8; 32];
            for (i, byte) in bytes.iter_mut().enumerate() {
                let b = edge_mask(e, i >= 16, (i & 15) as u32);
                *byte = (b << 4) | (b ^ 15);
            }
            init(dev, "R1 test distinct A/B edge masks", &bytes, B::STORAGE)
        });
        let check = |n: u32,
                     split: u32,
                     grid_x: Option<u32>,
                     exhaust: bool|
         -> std::result::Result<(), Box<dyn std::error::Error>> {
            let cap = n.max(1);
            let control = dispatch_at(cap) as usize / 4;
            let mut raw = vec![0u32; control + 4];
            raw[1] = split;
            raw[5] = n - split;
            raw[9] = n;
            let groups = n.div_ceil(64);
            let height = groups.div_ceil(1024).max(1);
            let width = grid_x.unwrap_or_else(|| groups.div_ceil(height));
            assert!(width * height >= groups);
            raw[control..control + 3].copy_from_slice(&[width, height, 1]);
            let mut expected: [Vec<RasterTriangle>; 2] = Default::default();
            for i in 0..n {
                let slope = i.is_multiple_of(7);
                let micro = i % 3 == 1;
                let addr = (i + 5) % 16;
                let ent = usize::from(i >= split);
                let at = 16 + 2 * i as usize;
                raw[at] = if slope { SLOPE } else { 0 };
                raw[at + 1] = addr | if micro { MICRO } else { 0 };
                let mask = edge_mask(ent, micro, addr);
                for local in 0..10 {
                    let present = if slope {
                        local == 0
                    } else {
                        local < 2 || mask & (1 << ((local - 2) / 2)) != 0
                    };
                    if present {
                        expected[ent].push(RasterTriangle { ordinal: i, local });
                    }
                }
            }
            let map = init(
                dev,
                "R1 test frame and indirect grid",
                bytemuck::cast_slice(&raw),
                B::STORAGE | B::INDIRECT | B::COPY_DST,
            );
            let capacity = if exhaust {
                1
            } else {
                expected.iter().map(|v| v.len() as u64).sum()
            };
            let size = sizes(cap, capacity, u64::MAX, 65535)?;
            let res = Resources::allocate(dev, pipes, &map, edges.each_ref(), [16; 2], size);
            let run = || -> std::result::Result<(), Box<dyn std::error::Error>> {
                let mut enc = dev.create_command_encoder(&Default::default());
                res.encode(&mut enc, pipes, &map, cap);
                crate::gpu::submit_native(q, [enc.finish()], "R1 sparse test")?;
                dev.poll(wgpu::PollType::wait_indefinitely())?;
                Ok(())
            };
            run()?;
            if exhaust {
                let got = readback::read_buffer(dev, q, &res.args, 4 * DRAW_WORDS)?;
                assert_eq!(got, [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]);
                raw[1] = 1;
                raw[5] = 0;
                raw[9] = 1;
                q.write_buffer(&map, 0, bytemuck::cast_slice(&raw));
                run()?;
                let got = readback::read_buffer(dev, q, &res.args, 4 * DRAW_WORDS)?;
                assert_eq!(got, [3, 1, 0, 0, 0, 0, 3, 0, 0, 1, 1]);
                assert!(res.read_commands(dev, q).is_err());
            } else {
                let got = res.read(dev, q)?;
                assert!(got.triangles().eq(expected.iter().flatten().copied()));
                let [v0, v1] = expected.map(|v| 3 * v.len() as u32);
                assert_eq!(
                    got.commands,
                    [
                        [v0, u32::from(v0 != 0), 0, 0],
                        [v1, u32::from(v1 != 0), v0, 0]
                    ]
                );
                if n == 1 {
                    // A nonzero address distinguishes a robust OOB/trailer read.
                    let fixed = init(
                        dev,
                        "R1 marker compact fixed cap=1",
                        bytemuck::cast_slice(&raw[..control]),
                        B::STORAGE,
                    );
                    let sink = buffer(dev, "R1 test marker output", 4, B::STORAGE | B::COPY_SRC);
                    for (sparse, files, expected) in [
                        (
                            false,
                            [&fixed, &fixed, &fixed, &sink],
                            (31 * split + 17) ^ raw[17],
                        ),
                        (
                            true,
                            [&map, &res.args, &res.triangles, &sink],
                            (31 * split + 17) ^ raw[17] ^ v0 ^ v1,
                        ),
                    ] {
                        let bind =
                            bind(dev, "R1 cap=1 marker", &markers.marker_layout, all(&files));
                        let mut enc = dev.create_command_encoder(&Default::default());
                        markers.marker(&mut enc, &bind, sparse, None);
                        crate::gpu::submit_native(q, [enc.finish()], "R1 marker test")?;
                        assert_eq!(readback::read_buffer(dev, q, &sink, 4)?, [expected]);
                    }
                }
            }
            println!(
                "R1 boundary n={n} split={split} grid={width}x{height} exhausted={exhaust}"
            );
            Ok(())
        };
        for (n, split) in [
            (0, 0),
            (1, 0),
            (1, 1),
            (63, 0),
            (63, 63),
            (64, 63),
            (65, 64),
            (65, 65),
            (65_537, 65_536),
        ] {
            check(n, split, None, false)?;
        }
        // A fixed-width launch leaves 1023 empty groups after the partial second row.
        check(65_537, 65_536, Some(1024), false)?;
        check(65, 63, None, true)?;
        Ok(())
    }
}

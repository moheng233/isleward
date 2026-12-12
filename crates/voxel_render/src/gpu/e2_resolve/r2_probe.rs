//! Non-timed GPU correctness probe. Do not benchmark this host-assisted path:
//! every frame reads the B prefix, builds/uploads R2 tokens plus masks, then
//! reads every audit vertex back. The GPU still pulls all geometry from M1.

use super::{
    B, Camera, DrawList, EdgeTable, Error, Expansion, Frame, FrameImage, KIND_SLOPE, Primitive,
    Renderer, Result, S, SKY, U, all, bind, buffer, compute, decode_map, init, layout, pass,
    pipeline_layout,
    r2::{RasterToken, Triangulation, sparse_vertex_count},
    raster_pipeline, readback, shader, storage,
};
use crate::gpu::e2_m1::{Resident, Snapshot};
use bootstarp_render::scene::RigidPose;

const SOURCE: &str = include_str!("r2_probe.wgsl");
const LANES: u32 = 64;
const AUDIT_WRITTEN: u32 = 0x2000_0000;

pub struct Input<'a> {
    pub camera: Camera,
    pub residents: [&'a Resident; 2],
    pub snapshots: [&'a Snapshot; 2],
    pub poses: [RigidPose; 2],
    pub edges: [&'a EdgeTable; 2],
    pub diagnostic: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    pub base_triangles: [u32; 2],
    pub triangles: [u32; 2],
    pub split_primitives: [u32; 2],
    pub vertices_verified: u32,
    pub mask_bytes: u64,
    pub token_bytes: u64,
    pub gpu_vertex_fnv64: u64,
}

pub struct Capture {
    pub list: DrawList,
    pub primitives: Vec<Primitive>,
    pub image: FrameImage,
    pub stream: Stream,
}

pub struct Probe<'a> {
    renderer: &'a Renderer,
    inputs: wgpu::BindGroupLayout,
    verify_io: wgpu::BindGroupLayout,
    draw: wgpu::RenderPipeline,
    verify: wgpu::ComputePipeline,
}

impl<'a> Probe<'a> {
    pub fn new(renderer: &'a Renderer) -> Result<Self> {
        let d = &renderer.device;
        let limits = d.limits();
        if limits.max_storage_buffers_per_shader_stage < 6
            || limits.max_uniform_buffers_per_shader_stage < 3
            || limits.max_bindings_per_bind_group < 7
            || limits.max_bind_groups < 2
            || limits.max_compute_workgroup_size_x < LANES
            || limits.max_compute_invocations_per_workgroup < LANES
            || limits.max_compute_workgroups_per_dimension == 0
        {
            return Err(Error::new("device does not meet R2 probe stage limits"));
        }
        let ro = storage(true);
        let inputs = layout(
            d,
            "R2 pull inputs",
            S::VERTEX | S::COMPUTE,
            &[ro, ro, ro, U, U, ro, ro],
        );
        let verify_io = layout(
            d,
            "R2 audit readback layout",
            S::COMPUTE,
            &[storage(false), U],
        );
        let draw_layout = pipeline_layout(d, "R2 pull layout", &[Some(&inputs)]);
        let verify_layout =
            pipeline_layout(d, "R2 verify layout", &[Some(&inputs), Some(&verify_io)]);
        let src = shader(d, "R2 exact subdivision", SOURCE);
        Ok(Self {
            renderer,
            inputs,
            verify_io,
            draw: raster_pipeline(d, &draw_layout, &src, "vs_r2", "fs_r2"),
            verify: compute(d, &verify_layout, &src, "verify_pull"),
        })
    }

    /// `triangulate` binds each decoded B ordinal against the same publication.
    /// Both the raster and verification compute use the independent GPU pull;
    /// compare its integer-rebased XYZ and packed V ID against the CPU emitter.
    /// This is deliberately not Frame::encode_joint or a timing API.
    pub fn capture<E: std::fmt::Display>(
        &self,
        q: &wgpu::Queue,
        input: Input<'_>,
        mut triangulate: impl FnMut(Primitive) -> std::result::Result<Triangulation, E>,
    ) -> Result<Capture> {
        let d = &self.renderer.device;
        let limits = d.limits();
        let Input {
            camera,
            residents,
            snapshots,
            poses,
            edges,
            diagnostic,
        } = input;
        for (res, snap) in residents.iter().zip(snapshots) {
            if res.revision() != snap.revision {
                return Err(Error::new("stale R2 snapshot"));
            }
        }
        let published = edges[0]
            .primitive_count
            .checked_add(edges[1].primitive_count)
            .ok_or_else(|| Error::new("R2 published primitive count overflow"))?;
        if sparse_vertex_count(published, 0).is_none() {
            return Err(Error::new("R2 published ordinal capacity exhausted"));
        }
        // Keep the actual B Fixed header, the original entity dispatch, and
        // its Resolve bind groups. Only do not encode B's hardware raster.
        // compact's expansion only changes the indirect nvert header field;
        // resolve.wgsl does not read base.w. Our pull never reads that field.
        let frame =
            self.renderer
                .prepare(camera, residents, poses, edges, Expansion::B, diagnostic)?;
        let mut e = d.create_command_encoder(&Default::default());
        frame.encode_compact(&mut e);
        crate::gpu::submit_native(q, [e.finish()], "R2 compact probe")?;
        let list = frame.draw_list(q)?;
        let configs = residents.map(|r| r.resolve_inputs().4);
        let primitives = decode_map(configs, snapshots, &list.header, &list.entries)?;

        let mut plans = Vec::with_capacity(primitives.len());
        let mut base = [0_u32; 2];
        let mut triangles = [0_u64; 2];
        let mut split = [0_u32; 2];
        for (ordinal, &p) in primitives.iter().enumerate() {
            let own = usize::from(ordinal >= list.header[1] as usize);
            let t = triangulate(p).map_err(|e| Error::new(format!("R2 ordinal {ordinal}: {e}")))?;
            let n = u32::from(t.triangle_count());
            let minimum = if p.slope { 1 } else { 2 };
            if p.entity as usize != own
                || t.primitive().source != p.source().to_array()
                || n < minimum
                || (p.slope && n != 1)
            {
                return Err(Error::new(format!(
                    "R2 triangle cannot bind B ordinal {ordinal}"
                )));
            }
            base[own] += minimum;
            split[own] += u32::from(n > minimum);
            triangles[own] += u64::from(n);
            plans.push(t);
        }
        let vertices = sparse_vertex_count(published, triangles.iter().sum())
            .ok_or_else(|| Error::new("R2 vertex count exceeds indirect draw ABI"))?;
        let first = u32::try_from(triangles[0] * 3)
            .map_err(|_| Error::new("R2 entity interval overflow"))?;
        let spans = [[0_u32, first, 0, 0], [first, vertices - first, 0, 0]];
        let args = [[first, 1_u32, 0, 0], [vertices - first, 1, first, 0]];
        let mask_bytes = 4 * primitives.len() as u64;
        let token_bytes = 4 * u64::from(vertices / 3);
        let verify_bytes = 16 * u64::from(vertices);
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if mask_bytes.max(4).max(token_bytes).max(verify_bytes.max(16)) > binding_limit {
            return Err(Error::new(format!(
                "R2 probe binding capacity: masks={mask_bytes} tokens={token_bytes} audit={verify_bytes} limit={binding_limit}"
            )));
        }
        let max_groups = limits.max_compute_workgroups_per_dimension;
        let dispatch = spans.map(|s| {
            let n = s[1].div_ceil(LANES);
            let x = n.min(max_groups).max(1);
            [x, n.div_ceil(x)]
        });
        if dispatch.iter().any(|&[x, y]| {
            y > max_groups || u64::from(x) * u64::from(y) * u64::from(LANES) > 1_u64 << 32
        }) {
            return Err(Error::new(
                "R2 audit dispatch exceeds two-dimensional device limits",
            ));
        }

        let masks: Vec<_> = plans.iter().map(|t| t.masks().word()).collect();
        let mut tokens = Vec::with_capacity((vertices / 3) as usize);
        for (ordinal, t) in plans.iter().enumerate() {
            let ordinal =
                u32::try_from(ordinal).map_err(|_| Error::new("R2 frame ordinal overflow"))?;
            let tagged = t
                .tagged(ordinal)
                .ok_or_else(|| Error::new("R2 ordinal cannot pack into token"))?;
            tokens.extend(tagged.map(|(token, _)| token.word()));
        }
        if tokens.len() as u64 != triangles.iter().sum::<u64>() {
            return Err(Error::new("R2 emitted triangle/indirect count mismatch"));
        }
        let words = |label: &str, inline: &[u32]| {
            let data = if inline.is_empty() { &[0][..] } else { inline };
            init(d, label, bytemuck::cast_slice(data), B::STORAGE)
        };
        let mask_buffer = words("R2 ordinal-ordered masks (audit upload)", &masks);
        let token_buffer = words("R2 emitted tokens (audit upload)", &tokens);
        let indirect = init(
            d,
            "R2 indirect draw intervals",
            bytemuck::cast_slice(&args),
            B::INDIRECT,
        );
        let checked = buffer(
            d,
            "R2 audited XYZ and V IDs",
            verify_bytes.max(16),
            B::STORAGE | B::COPY_SRC,
        );

        let pull = |i: usize| -> Result<(wgpu::BindGroup, [i32; 4])> {
            let (arena, micro, _, n, _) = residents[i].resolve_inputs();
            let p = camera.params(poses[i], Expansion::Off, n, i as u32, frame.cap)?;
            let params = init(
                d,
                "R2 exact integer rebase parameters",
                bytemuck::bytes_of(&p),
                B::UNIFORM,
            );
            let group = bind(
                d,
                "R2 pull entity",
                &self.inputs,
                all(&[
                    arena,
                    micro,
                    &frame.list,
                    &params,
                    &self.renderer.templates,
                    &mask_buffer,
                    &token_buffer,
                ]),
            );
            Ok((group, p.base))
        };
        let pull = [pull(0)?, pull(1)?];
        let mut e = d.create_command_encoder(&Default::default());
        for i in 0..2 {
            if spans[i][1] == 0 {
                continue;
            }
            let params = init(
                d,
                "R2 audit interval",
                bytemuck::bytes_of(&spans[i]),
                B::UNIFORM,
            );
            let verify = bind(
                d,
                "R2 audit entity output",
                &self.verify_io,
                all(&[&checked, &params]),
            );
            let mut c = pass(&mut e, "R2 verify GPU exact-grid pull", None);
            c.set_pipeline(&self.verify);
            c.set_bind_group(0, &pull[i].0, &[]);
            c.set_bind_group(1, &verify, &[]);
            c.dispatch_workgroups(dispatch[i][0], dispatch[i][1], 1);
        }
        self.encode_raster(&frame, &mut e, [&pull[0].0, &pull[1].0], &indirect);
        frame.encode_resolve(&mut e);
        crate::gpu::submit_native(q, [e.finish()], "R2 raster and resolve probe")?;
        let gpu = if vertices != 0 {
            readback::read_buffer(d, q, &checked, verify_bytes)?
        } else {
            Vec::new()
        };
        let hash = verify_vertices(&gpu, &tokens, &plans, &primitives, [pull[0].1, pull[1].1])?;
        let image = frame.read(q)?;
        Ok(Capture {
            list,
            primitives,
            image,
            stream: Stream {
                base_triangles: base,
                triangles: [first / 3, (vertices - first) / 3],
                split_primitives: split,
                vertices_verified: vertices,
                mask_bytes,
                token_bytes,
                gpu_vertex_fnv64: hash,
            },
        })
    }

    fn encode_raster(
        &self,
        frame: &Frame<'_>,
        e: &mut wgpu::CommandEncoder,
        inputs: [&wgpu::BindGroup; 2],
        args: &wgpu::Buffer,
    ) {
        // Same attachments, clears, fixed-function state, entity ordering and
        // Resolve input ABI as B. B's original method is not changed.
        let mut raster = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("R2 exact-grid raster (correctness only)"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &frame.vis.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(SKY),
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &frame.depth.view,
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
        raster.set_pipeline(&self.draw);
        for (entity, group) in inputs.into_iter().enumerate() {
            raster.set_bind_group(0, group, &[]);
            raster.draw_indirect(args, 16 * entity as u64);
        }
    }
}

fn verify_vertices(
    gpu: &[u32],
    tokens: &[u32],
    plans: &[Triangulation],
    primitives: &[Primitive],
    rebased: [[i32; 4]; 2],
) -> Result<u64> {
    if gpu.len() as u64 != tokens.len() as u64 * 12 {
        return Err(Error::new("invalid R2 audit vertex readback length"));
    }
    let (mut hash, mut v) = (0xcbf2_9ce4_8422_2325_u64, 0_usize);
    for (ordinal, (p, t)) in primitives.iter().zip(plans).enumerate() {
        let anchor = rebased[p.entity as usize];
        let id = ordinal as u32 | if p.slope { KIND_SLOPE } else { 0 };
        for local in 0..t.triangle_count() {
            let token = tokens
                .get(v / 3)
                .and_then(|&word| RasterToken::from_word(word));
            if token != RasterToken::new(ordinal as u32, local) {
                return Err(Error::new(format!(
                    "R2 unstable token order: ordinal {ordinal} local {local}"
                )));
            }
            let triangle = t
                .absolute_triangle_at(local)
                .ok_or_else(|| Error::new("missing R2 CPU vertex"))?;
            for world in triangle {
                let mut expected = [0_u32; 4];
                for axis in 0..3 {
                    expected[axis] = world[axis]
                        .checked_sub(anchor[axis])
                        .ok_or_else(|| Error::new("R2 world minus rebase exceeds i32"))?
                        as u32;
                }
                expected[3] = id | AUDIT_WRITTEN;
                let actual = gpu
                    .get(4 * v..4 * (v + 1))
                    .ok_or_else(|| Error::new("missing GPU R2 vertex"))?;
                if actual != expected {
                    return Err(Error::new(format!(
                        "R2 GPU pull mismatch: v={v} ordinal={ordinal} local={local} cpu={expected:08x?} gpu={actual:08x?}"
                    )));
                }
                for byte in actual.iter().copied().flat_map(u32::to_le_bytes) {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                }
                v += 1;
            }
        }
    }
    if v * 4 != gpu.len() {
        return Err(Error::new("R2 GPU pull contains unclaimed vertices"));
    }
    Ok(hash)
}

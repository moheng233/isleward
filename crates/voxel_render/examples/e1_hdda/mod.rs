#[path = "../mechanical_replay/tree/camera.rs"]
mod camera;
pub mod cull;
#[allow(dead_code)]
#[path = "../../src/gpu/tree64/image.rs"]
mod image;
pub mod probe;
mod shader;
mod storage;
#[cfg(test)]
mod tests;

use crate::{Frontend, Result, Upload, View};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use bytemuck::{Pod, Zeroable};
use std::time::Instant;
use voxel::VoxelModel;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Scene {
    meta: [u32; 4],
    rect: [[i32; 4]; 32],
}

pub(super) struct Hdda {
    pool: storage::Pool,
    versions: Vec<u64>,
    frames: wgpu::Buffer,
    scenes: wgpu::Buffer,
    group: wgpu::BindGroup,
    pipe: Vec<wgpu::RenderPipeline>,
    probe: Option<wgpu::RenderPipeline>,
    stride: usize,
    frame_data: Vec<camera::Frame>,
    scene_data: Vec<u8>,
    cull: bool,
    seen: Vec<[u8; 5]>,
    extra_edit: Vec<(u64, u64)>,
    cpu_edit: Vec<[u64; 3]>,
    cpu_rect: Vec<u64>,
}
pub(super) fn create(g: &OffscreenDevice, m: &[VoxelModel], _: bool) -> Result<Box<dyn Frontend>> {
    Ok(Box::new(Hdda::new(
        g,
        m,
        *crate::CULL.get().ok_or("E1 mode missing")?,
        false,
    )?))
}
impl Hdda {
    fn new(g: &OffscreenDevice, m: &[VoxelModel], cull: bool, probe: bool) -> Result<Self> {
        let pool = storage::Pool::new(g, m, probe)?;
        let d = &g.device;
        let bindings = shader::bindings(d);
        let pipe = shader::pipelines(d, &bindings, false);
        let p = if probe {
            shader::pipelines(d, &bindings, true).pop()
        } else {
            None
        };
        let stride = size_of::<Scene>()
            .next_multiple_of(d.limits().min_uniform_buffer_offset_alignment as usize);
        let camera_bytes = m.len() * 4 * size_of::<camera::Frame>();
        if camera_bytes as u64 > d.limits().max_storage_buffer_binding_size
            || size_of::<Scene>() as u64 > d.limits().max_uniform_buffer_binding_size
        {
            return Err("E1 view data exceeds device limits".into());
        }
        let make = |label, bytes, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frames = make(
            "E1 four view/entity frames",
            camera_bytes as _,
            wgpu::BufferUsages::STORAGE,
        );
        let scenes = make(
            "E1 conservative projected entities",
            (stride * 4) as _,
            wgpu::BufferUsages::UNIFORM,
        );
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E1 stable readonly slots"),
            layout: &bindings,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &scenes,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<Scene>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frames.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pool.buf[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pool.buf[1].as_entire_binding(),
                },
            ],
        });
        eprintln!(
            "e1_views entity_camera_bytes_per_prepare={camera_bytes} extra_view_directory_bytes_per_prepare={} storage_buffers_per_stage=3 tile_shared_bytes=0",
            4 * stride
        );
        Ok(Self {
            pool,
            versions: m.iter().map(VoxelModel::version).collect(),
            frames,
            scenes,
            group,
            pipe,
            probe: p,
            stride,
            frame_data: vec![camera::Frame::zeroed(); m.len() * 4],
            scene_data: vec![0; stride * 4],
            cull,
            seen: Vec::with_capacity(1300),
            extra_edit: Vec::with_capacity(400),
            cpu_edit: Vec::new(),
            cpu_rect: Vec::new(),
        })
    }
    fn bind<'a>(&'a self, p: &mut wgpu::RenderPass<'a>, v: usize, pipe: &'a wgpu::RenderPipeline) {
        p.set_pipeline(pipe);
        p.set_bind_group(0, &self.group, &[(v * self.stride) as u32]);
        p.draw(0..3, 0..1);
    }
}
impl Frontend for Hdda {
    fn update(&mut self, g: &OffscreenDevice, m: &[VoxelModel], dirty: &[usize]) -> Result<Upload> {
        if m.len() != self.versions.len() {
            return Err("E1 entity count changed".into());
        }
        let mut touched = vec![false; m.len()];
        for &i in dirty {
            if i >= m.len() || touched[i] {
                return Err(format!("invalid/duplicate entity {i}").into());
            }
            touched[i] = true;
        }
        let mut stage = Vec::new();
        let diagnostic = self.probe.is_some();
        for (i, (model, &old)) in m.iter().zip(&self.versions).enumerate() {
            let rev = model.version();
            if rev < old || (rev != old && !touched[i]) {
                return Err("E1 unannounced or regressing revision".into());
            }
            if rev != old {
                let part = storage::Part::compile(model, self.pool.limit, diagnostic)?;
                self.pool.admit(i, &part)?;
                stage.push((i, part));
            }
        }
        let mut out = Upload {
            bytes: 0,
            units: stage.len() as u32,
        };
        let mut directory = 0u64;
        let mut cpu = [0u64; 3];
        for (i, p) in stage {
            cpu[0] += p.cpu_ns[0];
            cpu[1] += p.cpu_ns[1];
            let queue = diagnostic.then(Instant::now);
            out.bytes += self.pool.upload(g, i, &p);
            if let Some(t) = queue {
                cpu[2] += t.elapsed().as_nanos() as u64;
            }
            self.versions[i] = p.rev();
            directory += u64::from(self.pool.slots[i].geometry.roots) * 16;
        }
        self.extra_edit.push((u64::from(out.units) * 32, directory));
        if diagnostic {
            self.cpu_edit.push(cpu);
        }
        Ok(out)
    }
    fn prepare(
        &mut self,
        g: &OffscreenDevice,
        poses: &[RigidPose],
        views: &[View; 4],
    ) -> Result<()> {
        let n = self.versions.len();
        if poses.len() != n
            || views[0].ortho_height.is_some()
            || views[1..].iter().any(|v| v.ortho_height.is_none())
        {
            return Err("E1 expected main + three orthographic CSM".into());
        }
        let mut row = [0u8; 5];
        let diagnostic = self.probe.is_some();
        let mut rect_ns = 0u64;
        row[0] = self
            .pool
            .slots
            .iter()
            .filter(|s| s.bounds.is_some())
            .count() as u8;
        for (v, view) in views.iter().enumerate() {
            let mut s = Scene::zeroed();
            s.meta[1] = (v * n) as u32;
            for (i, (&pose, slot)) in poses.iter().zip(&self.pool.slots).enumerate() {
                let mut f = camera::frame(view, pose, i as u32, &slot.geometry)?;
                f.bases = slot.bases;
                self.frame_data[v * n + i] = f;
                if let Some(b) = slot.bounds {
                    let start = diagnostic.then(Instant::now);
                    let projection = cull::project(b, pose, view);
                    if let Some(t) = start {
                        rect_ns += t.elapsed().as_nanos() as u64;
                    }
                    if !self.cull || projection.visible {
                        s.meta[0] |= 1 << i;
                        s.rect[i] = projection.rect;
                    }
                }
            }
            row[v + 1] = s.meta[0].count_ones() as u8;
            let at = v * self.stride;
            self.scene_data[at..at + size_of::<Scene>()].copy_from_slice(bytemuck::bytes_of(&s));
        }
        g.queue.write_buffer(&self.scenes, 0, &self.scene_data);
        g.queue
            .write_buffer(&self.frames, 0, bytemuck::cast_slice(&self.frame_data));
        self.seen.push(row);
        if diagnostic {
            self.cpu_rect.push(rect_ns);
        }
        Ok(())
    }
    fn draw<'a>(&'a self, p: &mut wgpu::RenderPass<'a>, v: usize) -> u32 {
        self.bind(p, v, &self.pipe[usize::from(v != 0)]);
        1
    }
    fn revisions(&self) -> &[u64] {
        &self.versions
    }
}
impl Drop for Hdda {
    fn drop(&mut self) {
        // Emit after the timed frame loop. `prepare` includes explicit old draws in audit.
        for (i, r) in self.seen.iter().enumerate() {
            println!(
                "e1_cull prepare={i} before={} after={},{},{},{}",
                r[0], r[1], r[2], r[3], r[4]
            );
        }
        for (i, (b, d)) in self.extra_edit.iter().enumerate() {
            println!("e1_edit sequence={i} extra_bounds_uploaded={b} root_directory_uploaded={d}");
        }
        for (i, c) in self.cpu_edit.iter().enumerate() {
            println!(
                "e1_update_cpu sequence={i} image_ns={} bounds_ns={} upload_slots_ns={}",
                c[0], c[1], c[2]
            );
        }
        for (i, c) in self.cpu_rect.iter().enumerate() {
            println!("e1_prepare_cpu sequence={i} projection_ns={c}");
        }
    }
}

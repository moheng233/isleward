//! 两条实际树前端。每实体使用同一发布版本的冻结 TreeImage、载荷和 paths；
//! 两者都直接做形状/DDA 求交，tight 只另附包围盒收缩和无视点先验的闭面缓存。
use crate::{Frontend, Result, Upload, View};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use voxel::VoxelModel;

#[path = "tree/camera.rs"]
mod camera;
#[allow(dead_code)]
#[path = "../../src/gpu/tree64/image.rs"]
mod image;
#[path = "../gate_dda_rca/mask.rs"]
mod mask;
#[path = "tree/shader.rs"]
mod shader;
#[path = "tree/storage.rs"]
mod storage;
#[cfg(test)]
#[path = "tree/tests.rs"]
mod tests;
#[path = "../gate_dda_rca/tight.rs"]
mod tight;

struct Tree {
    layouts: wgpu::BindGroupLayout,
    pipelines: [wgpu::RenderPipeline; 2],
    cameras: wgpu::Buffer,
    camera_stride: usize,
    camera_staging: Vec<u8>,
    live: Vec<storage::Resident>,
    revisions: Vec<u64>,
    tight: bool,
    cap: u64,
}

pub(super) fn create(
    g: &OffscreenDevice,
    models: &[VoxelModel],
    tight: bool,
) -> Result<Box<dyn Frontend>> {
    if models.is_empty() {
        return Err("tree: empty entity list".into());
    }
    let d = &g.device;
    let cap = storage::limit(d)?;
    let layouts = shader::bindings(d, tight);
    let pipelines = shader::pipelines(d, &layouts, tight);
    let camera_stride = size_of::<camera::Frame>()
        .next_multiple_of(d.limits().min_uniform_buffer_offset_alignment as usize);
    let size = models
        .len()
        .checked_mul(4)
        .and_then(|n| n.checked_mul(camera_stride))
        .filter(|&s| s <= u32::MAX as usize && s as u64 <= d.limits().max_buffer_size)
        .ok_or("tree: camera dynamic offset outside supported range")?;
    let cameras = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("replay: disjoint per-view/per-entity tree uniforms"),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut live = Vec::with_capacity(models.len());
    let mut revisions = Vec::with_capacity(models.len());
    let mut bytes = 0u64;
    for m in models {
        let part = storage::Compiled::new(&m.snapshot(), tight, cap)?;
        let (resident, uploaded) = storage::Resident::new(g, &layouts, &cameras, &part, cap);
        live.push(resident);
        revisions.push(part.revision());
        bytes += uploaded;
    }
    eprintln!(
        "tree_setup candidate={} full_entity_trees={} geometry_upload_bytes={} uniform_upload_bytes_per_frame={} pool_limit_per_entity_binding_bytes={cap}",
        if tight { "tree-tight" } else { "tree" },
        live.len(),
        bytes,
        size
    );
    Ok(Box::new(Tree {
        layouts,
        pipelines,
        cameras,
        camera_stride,
        camera_staging: vec![0; size],
        live,
        revisions,
        tight,
        cap,
    }))
}

/// 验证整组目标，不允许漏报变更、倒退或重复单位；无实际版本更新的 dirty 不计费。
fn changes(models: &[VoxelModel], revisions: &[u64], dirty: &[usize]) -> Result<Vec<usize>> {
    if models.len() != revisions.len() {
        return Err("tree: entity count changed".into());
    }
    let mut requested = vec![false; models.len()];
    for &i in dirty {
        let bit = requested
            .get_mut(i)
            .ok_or("tree: dirty entity out of range")?;
        if *bit {
            return Err(format!("tree: duplicate dirty entity {i}").into());
        }
        *bit = true;
    }
    let mut result = Vec::with_capacity(dirty.len());
    for (i, (m, &previous)) in models.iter().zip(revisions).enumerate() {
        let target = m.version();
        if target < previous || (target != previous && !requested[i]) {
            return Err(format!(
                "tree: incomplete/regressing generation at entity {i}: {previous}->{target}"
            )
            .into());
        }
        if target != previous {
            result.push(i);
        }
    }
    Ok(result)
}

impl Frontend for Tree {
    fn update(
        &mut self,
        g: &OffscreenDevice,
        models: &[VoxelModel],
        dirty: &[usize],
    ) -> Result<Upload> {
        // 先完成整组所有可失败的编译和 admission，然后才安排 GPU 写入并切换整组元数据。
        let mut ready = Vec::new();
        for i in changes(models, &self.revisions, dirty)? {
            ready.push((
                i,
                storage::Compiled::new(&models[i].snapshot(), self.tight, self.cap)?,
            ));
        }
        let units = ready.len() as u32;
        let mut bytes = 0;
        for (i, part) in ready {
            bytes += self.live[i].replace(g, &self.layouts, &self.cameras, &part, self.cap);
            self.revisions[i] = part.revision();
        }
        Ok(Upload { bytes, units })
    }

    fn prepare(
        &mut self,
        g: &OffscreenDevice,
        poses: &[RigidPose],
        views: &[View; 4],
    ) -> Result<()> {
        if poses.len() != self.live.len()
            || views[0].ortho_height.is_some()
            || views[1..].iter().any(|v| v.ortho_height.is_none())
        {
            return Err(
                "tree: expected one pose/entity and perspective + 3 orthographic views".into(),
            );
        }
        let n = self.live.len();
        for (v, view) in views.iter().enumerate() {
            for (i, (e, &pose)) in self.live.iter().zip(poses).enumerate() {
                let u = camera::frame(view, pose, i as u32, &e.geometry)?;
                let offset = (v * n + i) * self.camera_stride;
                self.camera_staging[offset..offset + size_of::<camera::Frame>()]
                    .copy_from_slice(bytemuck::bytes_of(&u));
            }
        }
        // 所有 4*n 切片都是本帧的最终数据；四个 pass 之间没有队列写入。
        g.queue.write_buffer(&self.cameras, 0, &self.camera_staging);
        Ok(())
    }

    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, v: usize) -> u32 {
        assert!(v < 4);
        pass.set_pipeline(&self.pipelines[usize::from(v != 0)]);
        let mut draws = 0;
        for (i, e) in self.live.iter().enumerate() {
            if e.geometry.proxies == 0 {
                continue;
            }
            let offset = ((v * self.live.len() + i) * self.camera_stride) as u32;
            pass.set_bind_group(0, &e.group, &[offset]);
            pass.draw(0..36, 0..e.geometry.proxies);
            draws += 1;
        }
        draws
    }

    fn revisions(&self) -> &[u64] {
        &self.revisions
    }
}

//! 矩形级 Compute 剔除 + 间接绘制参数生成（Phase F）。
//!
//! 消费 Phase C 的 [`GpuEntityBuffers`]（`rect_buffer`/`key_table_buffer`）与
//! Phase D 的帧 uniform（80B，与 [`crate::gpu::draw_rect::RectDrawPipeline::create_frame_uniform_buffer`]
//! 同构），以 `cull.wgsl` 做矩形级剔除（视锥 + 背面 + 渲染类 + 退化防御），
//! 产出紧凑可见列表（`visible_buffer`）与 [`DrawIndirectArgs`]（`indirect_buffer`），
//! 供 [`RectDrawPipeline::draw_indirect`] 提交。
//!
//! 剔除规则（与 `cull.wgsl` 同步，禁止分叉）：
//!   1. family ≤ 5（轴向 6 族；斜面族退化，与 rect_pull 防御一致）
//!   2. reserved == 0（位段保留位防御）
//!   3. 渲染类不透明：`RenderClass::Blend`（= 2）剔除，Opaque/Masked 保留
//!   4. 背面剔除：`dot(camera_pos - aabb_center, normal) > 0`（相机在法线正侧）
//!   5. AABB 视锥测试（保守 p-vertex 逐平面）
//!
//! 可见性顺序说明：单 workgroup 内 atomic 追加，`visible_ids` 顺序依赖
//! atomic 完成顺序（同一 device/queue 重复执行实测确定，跨实现不保证）。
//! Phase H 如需跨平台字节一致可改两阶段前缀和。本阶段测试按「集合一致 +
//! count 一致」断言（对读回 id 排序后与 CPU 参考逐集合比较）。
//!
//! CPU 参考剔除实现（纯数组数学）位于本模块 `#[cfg(test)]` 测试模块内，
//! 供 headless 测试对照（生产代码不引入 glam）。

use crate::gpu::entity_buffers::GpuEntityBuffers;
use crate::shader::CULL_WGSL_SRC;

/// 矩形剔除管线：`GpuEntityBuffers`（矩形 + key 表）+ 帧 uniform → 可见列表
/// + 间接参数。
///
/// 管线/布局/着色器是设备级资源，可跨实体共享；每帧用
/// [`RectCullPipeline::create_frame_buffers`] 申请帧缓冲（可见列表 + 间接
/// 参数 + 参数 uniform），[`RectCullPipeline::create_bind_group`] 组装绑定，
/// 再在 compute pass 中 [`RectCullPipeline::run`] 执行。
pub struct RectCullPipeline {
    /// Compute 管线（`cs_main`，`@workgroup_size(256)`）。
    pipeline: wgpu::ComputePipeline,
    /// group0 显式布局（供 bind group 复用；与 cull.wgsl 绑定槽位一致）。
    bind_group_layout: wgpu::BindGroupLayout,
}

/// 单帧剔除缓冲组：可见列表 + 间接参数 + 参数 uniform。
///
/// `visible_buffer`/`indirect_buffer` 由 GPU 侧 cull 写入，测试经
/// `HeadlessContext::read_back` 读回断言；`indirect_buffer` usage 含
/// `INDIRECT`，可直接交给 [`RectDrawPipeline::draw_indirect`]。
pub struct RectCullFrame {
    /// 可见矩形下标列表（`STORAGE | COPY_SRC`；容量 `capacity` 条 u32）。
    /// 前 `instance_count` 条为有效可见 id，顺序依赖 atomic 完成顺序。
    pub visible_buffer: wgpu::Buffer,
    /// 间接绘制参数（`STORAGE | INDIRECT | COPY_SRC`，[`DrawIndirectArgs`] 16B）。
    pub indirect_buffer: wgpu::Buffer,
    /// Cull 参数（16B uniform：`rect_count` + pad），由 [`RectCullFrame::set_rect_count`]
    /// 每帧上传。
    params_buffer: wgpu::Buffer,
    /// visible_buffer 容量（矩形数上限，语义值；size 0 的 storage 绑定有坑，
    /// 实际 buffer 尺寸按 `max(1)` 创建）。
    ///
    /// 生产路径只按容量创建 buffer、不读该字段（读回断言在 `#[cfg(test)]`
    /// 测试模块内）；`#[cfg_attr]` 标注表明「持有即用途」，与
    /// `gbuffer.rs::Attachments` 同模式。
    #[cfg_attr(not(test), allow(dead_code))]
    capacity: u32,
}

impl RectCullPipeline {
    /// 创建矩形剔除管线（着色器/布局/管线一次成型，可跨实体复用）。
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cull shader"),
            source: wgpu::ShaderSource::Wgsl(CULL_WGSL_SRC.into()),
        });

        // group0 固定布局（与 cull.wgsl 绑定槽位一一对应）：
        //   binding 0 = frame uniform（COMPUTE）
        //   binding 1 = rects storage（read-only，COMPUTE）
        //   binding 2 = key_table storage（read-only，COMPUTE）
        //   binding 3 = visible_ids storage（read_write，COMPUTE）
        //   binding 4 = indirect_args storage（read_write，COMPUTE）
        //   binding 5 = params uniform（COMPUTE）
        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cull group0"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    /// 创建单帧剔除缓冲组（可见列表 + 间接参数 + 参数 uniform）。
    ///
    /// `max_rects` 为可见列表容量上限（矩形数）。`visible_buffer` 实际尺寸
    /// 按 `max(1)` 创建（wgpu 校验禁止绑定 size 0 的 storage buffer，即便
    /// 空实体也要有非零尺寸；`capacity` 语义值仍为 `max_rects`）。
    pub fn create_frame_buffers(device: &wgpu::Device, max_rects: u32) -> RectCullFrame {
        let visible_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull visible ids"),
            size: max_rects.max(1) as u64 * std::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull indirect args"),
            size: std::mem::size_of::<crate::gpu::abi::DrawIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull params"),
            // 16B（rect_count + 3 pad），uniform struct 对齐要求。
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        RectCullFrame {
            visible_buffer,
            indirect_buffer,
            params_buffer,
            capacity: max_rects,
        }
    }

    /// 创建帧级 bind group：binding0 = frame uniform、binding1 = rects、
    /// binding2 = key_table（后两者来自 [`GpuEntityBuffers`]）、binding3/4/5 =
    /// 帧剔除缓冲（来自 [`RectCullFrame`]）。
    ///
    /// 注意：空实体（`rect_count == 0`）的 `rect_buffer`/`key_table_buffer`
    /// 为 size 0（`GpuEntityBuffers::build` 合法上游状态），wgpu 校验禁止
    /// 绑定 size 0 的 storage buffer——调用方须保证 `entity` 非空，或按
    /// 测试约定为 binding1/2 提供非空占位 buffer（见本模块测试）。
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        frame_uniform_buf: &wgpu::Buffer,
        entity: &GpuEntityBuffers,
        frame: &RectCullFrame,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull frame bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: entity.rect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: entity.key_table_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: frame.visible_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: frame.indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: frame.params_buffer.as_entire_binding(),
                },
            ],
        })
    }

    /// 执行剔除：`dispatch_workgroups(1, 1, 1)`（单 workgroup 256 线程，
    /// 每线程按 256 步进处理多个矩形）。
    ///
    /// `rect_count` 为本次剔除的矩形数，**须与先前经
    /// [`RectCullFrame::set_rect_count`] 上传到 params uniform 的值一致**（
    /// shader 以 params 为准遍历，本参数保留供调用方文档化约定与未来断言；
    /// 不一致的后果由调用方承担）。`rect_count == 0` 时 dispatch 照跑——
    /// shader 内 gid0 仍写 indirect args 为 `{6, 0, 0, 0}`，保证 indirect
    /// buffer 永远有效（空实体可安全交给
    /// [`RectDrawPipeline::draw_indirect`]，instance_count=0 为空操作）。
    pub fn run<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        bind_group: &'a wgpu::BindGroup,
        rect_count: u32,
    ) {
        let _ = rect_count;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

impl RectCullFrame {
    /// 上传 `rect_count` 到 params uniform（16B：`[rect_count, 0, 0, 0]`）。
    ///
    /// 须在包含 cull 的 command encoder 提交前调用（`queue.write_buffer` 与
    /// 后续 compute 同队列顺序执行），且该值与后续
    /// [`RectCullPipeline::run`] 传入的 `rect_count` 参数保持一致（shader 以
    /// params 为准遍历，不一致的后果由调用方承担）。
    pub fn set_rect_count(&mut self, queue: &wgpu::Queue, rect_count: u32) {
        let params: [u32; 4] = [rect_count, 0, 0, 0];
        queue.write_buffer(&self.params_buffer, 0, bytemuck::cast_slice(&params));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{BuildToken, CpuTemplateMesh};
    use crate::gpu::abi::DrawIndirectArgs;
    use crate::gpu::draw_rect::RectDrawPipeline;
    use crate::gpu::gbuffer::{GBuffer, GBUFFER_FORMAT_DEPTH};
    use crate::gpu::test_support::headless::HeadlessContext;
    use voxel::surface_ir::codec::{
        KeyTable, MergeKey, MergeKeyId, RecordWords, RenderClass, SurfaceRecord,
    };
    use voxel::surface_ir::SurfaceFamily;
    use voxel::MergeProfile;

    /// 六轴向族（cull 只处理 family ≤ 5）。
    const AXIAL_FAMILIES: [SurfaceFamily; 6] = [
        SurfaceFamily::NegX,
        SurfaceFamily::PosX,
        SurfaceFamily::NegY,
        SurfaceFamily::PosY,
        SurfaceFamily::NegZ,
        SurfaceFamily::PosZ,
    ];

    /// 无 GPU 环境跳过并打印原因（headless 基建的降级约定）。
    fn headless_or_skip() -> Option<HeadlessContext> {
        match HeadlessContext::create() {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                eprintln!(
                    "[cull] 跳过测试：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                None
            }
        }
    }

    /// 测试用合并键（material + render_class 可配，其余字段取最小合法值）。
    fn sample_key(material: u8, render_class: RenderClass) -> MergeKey {
        MergeKey {
            material,
            render_class,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        }
    }

    /// 编码一批逻辑矩形（Profile256，全量区域域）。
    fn rects_words(rects: &[SurfaceRecord]) -> Vec<RecordWords> {
        rects
            .iter()
            .map(|r| r.encode(MergeProfile::Profile256).expect("测试记录必须可编码"))
            .collect()
    }

    /// 由已编码字节（含手工污染 reserved 位等场景）与键表直接上传实体缓冲。
    fn build_entity_words(
        ctx: &HeadlessContext,
        words: &[RecordWords],
        keys: &[MergeKey],
    ) -> GpuEntityBuffers {
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let template = CpuTemplateMesh::default();
        let token = BuildToken {
            source_id: 1,
            target_revision: 1,
            dependency_revision: 0,
            build_epoch: 0,
        };
        GpuEntityBuffers::build(&ctx.device, &ctx.queue, words, &template, &key_table, token)
    }

    /// 键表的 GPU 序列化（CPU 参考实现消费同型数据，保证对照同源）。
    fn gpu_keys(keys: &[MergeKey]) -> Vec<crate::gpu::entity_buffers::GpuMergeKey> {
        keys.iter()
            .copied()
            .map(crate::gpu::entity_buffers::GpuMergeKey::from_merge_key)
            .collect()
    }

    /// 反向深度正交投影（wgpu 30 clip 深度域 [0,1]；与 draw_rect 测试同式）。
    fn reverse_z_ortho(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> glam::Mat4 {
        glam::Mat4::from_cols_array(&[
            2.0 / (right - left),
            0.0,
            0.0,
            0.0,
            0.0,
            2.0 / (top - bottom),
            0.0,
            0.0,
            0.0,
            0.0,
            1.0 / (far - near),
            0.0,
            -(right + left) / (right - left),
            -(top + bottom) / (top - bottom),
            far / (far - near),
            1.0,
        ])
    }

    /// 族视图：相机置于族法线方向（距区域 16 体素层中心 33~63 处）垂直注视，
    /// 正交投影覆盖世界 [0,32]²（视图空间 [-16,16]²）。返回 `(view_proj, camera_pos)`，
    /// **camera_pos 为相机真实位置（eye）**——背面剔除须用相机位置而非
    /// 注视点（draw_rect 测试的同名 helper 返回注视点 [16,16,16] 仅供其自身
    /// 断言，cull 侧不可复用，故此处独立实现）。
    fn family_view_proj(family: SurfaceFamily) -> ([[f32; 4]; 4], [f32; 4]) {
        let eye = match family {
            SurfaceFamily::NegX => glam::Vec3::new(-32.0, 16.0, 16.0),
            SurfaceFamily::PosX => glam::Vec3::new(64.0, 16.0, 16.0),
            SurfaceFamily::NegY => glam::Vec3::new(16.0, -32.0, 16.0),
            SurfaceFamily::PosY => glam::Vec3::new(16.0, 64.0, 16.0),
            SurfaceFamily::NegZ => glam::Vec3::new(16.0, 16.0, -32.0),
            SurfaceFamily::PosZ => glam::Vec3::new(16.0, 16.0, 64.0),
            _ => unreachable!("仅轴向族"),
        };
        // 视线与法线平行的相机不能以法线轴作 up（退化为零向量）。
        let up = match family {
            SurfaceFamily::NegY | SurfaceFamily::PosY => glam::Vec3::Z,
            _ => glam::Vec3::Y,
        };
        let view = glam::camera::rh::view::look_at_mat4(eye, glam::Vec3::new(16.0, 16.0, 16.0), up);
        let proj = reverse_z_ortho(-16.0, 16.0, -16.0, 16.0, 0.1, 100.0);
        let view_proj = proj * view;
        (view_proj.to_cols_array_2d(), [eye.x, eye.y, eye.z, 1.0])
    }

    /// 族法线相反的族（背面剔除测试用：`family_view_proj(f)` 相机看
    /// `opposite(f)` 矩形必为背面）。
    fn opposite(family: SurfaceFamily) -> SurfaceFamily {
        match family {
            SurfaceFamily::NegX => SurfaceFamily::PosX,
            SurfaceFamily::PosX => SurfaceFamily::NegX,
            SurfaceFamily::NegY => SurfaceFamily::PosY,
            SurfaceFamily::PosY => SurfaceFamily::NegY,
            SurfaceFamily::NegZ => SurfaceFamily::PosZ,
            SurfaceFamily::PosZ => SurfaceFamily::NegZ,
            _ => unreachable!("仅轴向族"),
        }
    }

    // -----------------------------------------------------------------------
    // CPU 参考剔除（纯数组数学，不引 glam；与 cull.wgsl 逐字镜像）
    // -----------------------------------------------------------------------

    /// 视锥平面（cull.wgsl 模块头推导）：[left, right, bottom, top, near, far]。
    ///
    /// `vp` 为列主序 `[[f32; 4]; 4]`（与 frame uniform 字节布局一致）；
    /// 行向量 `row_i = (vp[0][i], vp[1][i], vp[2][i], vp[3][i])`。反向深度域
    /// [0,1]：near（z_ndc≤1）= row3-row2、far（z_ndc≥0）= row2（与 OpenGL
    /// [-1,1] 域不同，勿按 OpenGL 惯例推导）。
    fn frustum_planes(vp: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
        let row = |i: usize| [vp[0][i], vp[1][i], vp[2][i], vp[3][i]];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);
        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        [
            add(r0, r3), // left
            sub(r3, r0), // right
            add(r1, r3), // bottom
            sub(r3, r1), // top
            sub(r3, r2), // near（z_ndc ≤ 1）
            r2,          // far（z_ndc ≥ 0）
        ]
    }

    /// 单矩形剔除判定（cull.wgsl `rect_visible` 的纯数组镜像）。
    fn rect_visible_cpu(
        rec: &RecordWords,
        planes: &[[f32; 4]; 6],
        camera_pos: [f32; 3],
        keys: &[crate::gpu::entity_buffers::GpuMergeKey],
        family_params: &[[u32; 4]; 14],
    ) -> bool {
        // --- 位段解码（与 cull.wgsl 逐字一致） ---
        let family = rec.lo & 0xF;
        let layer_code = (rec.lo >> 4) & 0x3FF;
        let row = (rec.lo >> 14) & 0xFF;
        let start = (rec.lo >> 22) & 0xFF;
        let wm1 = ((rec.lo >> 30) & 0x3) | ((rec.hi & 0x3F) << 2);
        let hm1 = (rec.hi >> 6) & 0xFF;
        let key_id = (rec.hi >> 14) & 0xFFFF;
        let reserved = (rec.hi >> 30) & 0x3;

        // 规则 1/2：斜面族与保留位污染拒绝。
        if family > 5 || reserved != 0 {
            return false;
        }
        // 规则 3：渲染类剔除（RenderClass::Blend = 2）。
        let render_class = (keys[key_id as usize].packed_low >> 8) & 0xFF;
        if render_class == 2 {
            return false;
        }

        // --- 几何重建（与 cull.wgsl rect_visible 同式） ---
        let param = family_params[family as usize];
        let packed = param[0];
        let normal_axis = packed & 0x3;
        let u_axis = (packed >> 2) & 0x3;
        let v_axis = (packed >> 4) & 0x3;
        let is_pos = (packed >> 6) & 0x1;
        // layer_bias（轴向族 = 0；u32 位模式 bitcast<i32>，0 即 0）。
        let layer = layer_code as i32 + param[1] as i32;
        let u0 = start as i32;
        let v0 = row as i32;
        let width = wm1 as i32 + 1;
        let height = hm1 as i32 + 1;

        let axis_vec = |axis: u32| -> [f32; 3] {
            match axis {
                0 => [1.0, 0.0, 0.0],
                1 => [0.0, 1.0, 0.0],
                _ => [0.0, 0.0, 1.0],
            }
        };
        let scale = |v: [f32; 3], s: f32| [v[0] * s, v[1] * s, v[2] * s];
        let add3 = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

        let origin = add3(
            add3(
                scale(axis_vec(normal_axis), layer as f32),
                scale(axis_vec(u_axis), u0 as f32),
            ),
            scale(axis_vec(v_axis), v0 as f32),
        );
        let corner = add3(
            add3(origin, scale(axis_vec(u_axis), width as f32)),
            scale(axis_vec(v_axis), height as f32),
        );

        let aabb_min = [
            origin[0].min(corner[0]),
            origin[1].min(corner[1]),
            origin[2].min(corner[2]),
        ];
        let aabb_max = [
            origin[0].max(corner[0]),
            origin[1].max(corner[1]),
            origin[2].max(corner[2]),
        ];
        let aabb_center = [
            (aabb_min[0] + aabb_max[0]) * 0.5,
            (aabb_min[1] + aabb_max[1]) * 0.5,
            (aabb_min[2] + aabb_max[2]) * 0.5,
        ];

        // 法线 = axis_vec(normal_axis) * (±1)；不涉及 flip。
        let normal = scale(axis_vec(normal_axis), if is_pos == 1 { 1.0 } else { -1.0 });

        // 规则 4：背面剔除（相机在法线正侧才可见；==0 贴面剔除）。
        let to_camera = [
            camera_pos[0] - aabb_center[0],
            camera_pos[1] - aabb_center[1],
            camera_pos[2] - aabb_center[2],
        ];
        if to_camera[0] * normal[0] + to_camera[1] * normal[1] + to_camera[2] * normal[2] <= 0.0 {
            return false;
        }

        // 规则 5：AABB 视锥测试（保守 p-vertex）。
        for plane in planes {
            let corner_p = [
                if plane[0] > 0.0 { aabb_max[0] } else { aabb_min[0] },
                if plane[1] > 0.0 { aabb_max[1] } else { aabb_min[1] },
                if plane[2] > 0.0 { aabb_max[2] } else { aabb_min[2] },
            ];
            if plane[0] * corner_p[0] + plane[1] * corner_p[1] + plane[2] * corner_p[2] + plane[3]
                < 0.0
            {
                return false;
            }
        }
        true
    }

    /// CPU 参考剔除：返回可见矩形下标列表（升序，与输入序一致）。
    fn cull_rects_cpu(
        rects: &[RecordWords],
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 3],
        keys: &[crate::gpu::entity_buffers::GpuMergeKey],
    ) -> Vec<u32> {
        // 与 cull.wgsl FAMILY_PARAMS 逐字一致（.x 打包 normal/u/v/is_pos）。
        const FAMILY_PARAMS: [[u32; 4]; 14] = [
            [36, 0, 0, 0],   // 0  NegX
            [100, 0, 1, 0],  // 1  PosX
            [33, 0, 1, 0],   // 2  NegY
            [97, 0, 0, 0],   // 3  PosY
            [18, 0, 0, 0],   // 4  NegZ
            [82, 0, 1, 0],   // 5  PosZ
            [18, 0, 0, 0],   // 6  占位
            [18, 0, 0, 0],   // 7  占位
            [18, 0, 0, 0],   // 8  占位
            [18, 0, 0, 0],   // 9  占位
            [18, 0, 0, 0],   // 10 占位
            [18, 0, 0, 0],   // 11 占位
            [18, 0, 0, 0],   // 12 占位
            [18, 0, 0, 0],   // 13 占位
        ];
        let planes = frustum_planes(view_proj);
        rects
            .iter()
            .enumerate()
            .filter(|&(_, rec)| rect_visible_cpu(rec, &planes, camera_pos, keys, &FAMILY_PARAMS))
            .map(|(i, _)| i as u32)
            .collect()
    }

    // -----------------------------------------------------------------------
    // GPU 侧测试基建
    // -----------------------------------------------------------------------

    /// 执行 cull（上传 params → compute pass → 提交）。
    fn run_cull(
        ctx: &HeadlessContext,
        pipeline: &RectCullPipeline,
        bind_group: &wgpu::BindGroup,
        frame: &mut RectCullFrame,
        rect_count: u32,
    ) {
        frame.set_rect_count(&ctx.queue, rect_count);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull test pass"),
                timestamp_writes: None,
            });
            pipeline.run(&mut pass, bind_group, rect_count);
        }
        ctx.queue.submit([encoder.finish()]);
    }

    /// 读回 cull 结果：`(visible_ids 前 instance_count 条, DrawIndirectArgs)`。
    fn read_cull_result(
        ctx: &HeadlessContext,
        frame: &RectCullFrame,
    ) -> (Vec<u32>, DrawIndirectArgs) {
        let args_bytes = ctx
            .read_back(&frame.indirect_buffer, 16)
            .expect("读回 indirect args 必须成功");
        let args: &[DrawIndirectArgs] = bytemuck::cast_slice(&args_bytes);
        let n = args[0].instance_count as usize;
        let ids_bytes = ctx
            .read_back(
                &frame.visible_buffer,
                frame.capacity.max(1) as u64 * std::mem::size_of::<u32>() as u64,
            )
            .expect("读回 visible ids 必须成功");
        let ids: &[u32] = bytemuck::cast_slice(&ids_bytes);
        (ids[..n].to_vec(), args[0])
    }

    /// 执行 cull 并与 CPU 参考对照：断言 GPU 可见集合（排序后）== CPU 参考、
    /// args == {6, n, 0, 0}。返回 (排序后的 GPU ids, args)。
    ///
    /// 测试专用 helper，参数为对照所需全部输入；`#[allow]` 抑制
    /// too_many_arguments（8/7，超出默认阈值——测试 fixture 语义优先，
    /// 不为此引入聚合参数结构体）。
    #[allow(clippy::too_many_arguments)]
    fn assert_cull_matches_cpu_reference(
        ctx: &HeadlessContext,
        pipeline: &RectCullPipeline,
        bind_group: &wgpu::BindGroup,
        frame: &mut RectCullFrame,
        words: &[RecordWords],
        view_proj: [[f32; 4]; 4],
        camera_pos: [f32; 3],
        keys: &[crate::gpu::entity_buffers::GpuMergeKey],
    ) -> (Vec<u32>, DrawIndirectArgs) {
        run_cull(ctx, pipeline, bind_group, frame, words.len() as u32);
        let (mut gpu_ids, args) = read_cull_result(ctx, frame);
        let mut cpu_ids = cull_rects_cpu(words, view_proj, camera_pos, keys);
        gpu_ids.sort_unstable();
        cpu_ids.sort_unstable();
        assert_eq!(
            gpu_ids, cpu_ids,
            "GPU 可见集合必须与 CPU 参考一致（排序后逐集合断言）"
        );
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: gpu_ids.len() as u32,
                first_vertex: 0,
                first_instance: 0,
            },
            "indirect args 必须为 {{6, 可见数, 0, 0}}"
        );
        (gpu_ids, args)
    }

    // -----------------------------------------------------------------------
    // 视锥平面符号手算验证（纯 CPU，无 GPU）
    // -----------------------------------------------------------------------

    /// 手算验证视锥平面推导（cull.wgsl 模块头）：PosY 相机 (16,64,16) 垂直
    /// 俯视 + 反向深度正交（near=0.1/far=100 → 世界 y 可视 [-36, 63.9]）。
    ///
    /// 锥内点 (16,1,16) 六平面全部 dot ≥ 0；六类锥外点各自被对应平面拒绝
    /// （near：世界 y>63.9 即 z_ndc>1；far：世界 y<-36 即 z_ndc<0；top：世界
    /// z>32；bottom：世界 z<0；left：世界 x<0；right：世界 x>32）。这些数值
    /// 在实现前已逐项手算核对（见 Phase F 会话记忆），此处落为回归测试。
    #[test]
    fn frustum_plane_sign_hand_verified() {
        let (view_proj, _camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let planes = frustum_planes(view_proj);

        let dot = |p: &[f32; 4], v: [f32; 4]| p[0] * v[0] + p[1] * v[1] + p[2] * v[2] + p[3] * v[3];

        // 锥内点：全部平面 dot >= 0。
        let inside = [16.0, 1.0, 16.0, 1.0];
        for (idx, p) in planes.iter().enumerate() {
            assert!(
                dot(p, inside) >= 0.0,
                "锥内点 (16,1,16) 在平面 {idx}（{p:?}）必须内侧：dot={}",
                dot(p, inside)
            );
        }

        // 锥外点逐平面拒绝（left=planes[0]、right=planes[1]、bottom=planes[2]、
        // top=planes[3]、near=planes[4]、far=planes[5]）。
        //
        // 注意 left/right 的标签：相机沿 -Y 看时视图空间 x 轴 = -世界 X（
        // right 向量 = (-1,0,0)），故 left 平面（x_ndc < -1）拒绝**世界 x>32**、
        // right 平面（x_ndc > 1）拒绝**世界 x<0**——与直觉相反，须以手算为准。
        let cases: [(usize, &str, [f32; 4]); 6] = [
            (0, "left（世界 x>32，视图 x_ndc<-1）", [33.0, 1.0, 16.0, 1.0]),
            (1, "right（世界 x<0，视图 x_ndc>1）", [-1.0, 1.0, 16.0, 1.0]),
            (2, "bottom（世界 z<0）", [16.0, 1.0, -1.0, 1.0]),
            (3, "top（世界 z>32）", [16.0, 1.0, 64.0, 1.0]),
            (4, "near（z_ndc>1，世界 y>63.9）", [16.0, 63.95, 16.0, 1.0]),
            (5, "far（z_ndc<0，世界 y<-36）", [16.0, -37.0, 16.0, 1.0]),
        ];
        for (idx, label, p) in cases {
            assert!(
                dot(&planes[idx], p) < 0.0,
                "{label} 必须被平面 {idx} 拒绝（dot={}）",
                dot(&planes[idx], p)
            );
        }
    }

    // -----------------------------------------------------------------------
    // 单场景剔除
    // -----------------------------------------------------------------------

    /// 全保留：视锥内 + 法线朝相机的单个矩形 → visible {0}、args {6,1,0,0}。
    #[test]
    fn cull_keeps_single_visible_rect() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 0,
            start: 0,
            width: 32,
            height: 32,
            key: MergeKeyId(0),
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let words = rects_words(&[rect]);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids, vec![0]);
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }
        );
    }

    /// 全剔除（视锥外）：z=64（>32）的 PosY 矩形 → 空、args {6,0,0,0}。
    #[test]
    fn cull_rejects_rect_outside_frustum() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 64,
            start: 0,
            width: 8,
            height: 8,
            key: MergeKeyId(0),
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let words = rects_words(&[rect]);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert!(ids.is_empty(), "视锥外矩形必须全部剔除：{ids:?}");
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }
        );
    }

    /// 背面剔除：六族各取正/背两面——法线朝相机的矩形保留，法线相反的族
    /// 矩形（同一相机下）剔除。
    #[test]
    fn cull_backface_per_family() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let pipeline = RectCullPipeline::new(&ctx.device);
        for family in AXIAL_FAMILIES {
            let (view_proj, camera_pos) = family_view_proj(family);
            let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
            let cam = [camera_pos[0], camera_pos[1], camera_pos[2]];

            // 正面：同族 layer=1 全屏矩形（法线朝相机）→ 保留。
            let front = SurfaceRecord {
                family,
                layer: 1,
                row: 0,
                start: 0,
                width: 32,
                height: 32,
                key: MergeKeyId(0),
            };
            let words = rects_words(&[front]);
            let entity = build_entity_words(&ctx, &words, &keys);
            let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
            let bg = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);
            let (ids, _) = assert_cull_matches_cpu_reference(
                &ctx,
                &pipeline,
                &bg,
                &mut frame,
                &words,
                view_proj,
                cam,
                &gpu_keys(&keys),
            );
            assert_eq!(ids, vec![0], "{family:?} 法线朝相机的矩形必须可见");

            // 背面：法线相反的族（相机仍在 family 法线侧）→ 剔除。
            let back = SurfaceRecord {
                family: opposite(family),
                layer: 1,
                row: 0,
                start: 0,
                width: 32,
                height: 32,
                key: MergeKeyId(0),
            };
            let words2 = rects_words(&[back]);
            let entity2 = build_entity_words(&ctx, &words2, &keys);
            let bg2 = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity2, &frame);
            let (ids2, args2) = assert_cull_matches_cpu_reference(
                &ctx,
                &pipeline,
                &bg2,
                &mut frame,
                &words2,
                view_proj,
                cam,
                &gpu_keys(&keys),
            );
            assert!(
                ids2.is_empty(),
                "{family:?} 相机下 {opp:?}（法线背对相机）必须被背面剔除：{ids2:?}",
                opp = opposite(family)
            );
            assert_eq!(args2.instance_count, 0);
        }
    }

    /// 渲染类剔除：Blend（透明）剔除，Opaque/Masked 保留。
    #[test]
    fn cull_rejects_blend_keeps_opaque_masked() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [
            sample_key(2, RenderClass::Opaque),
            sample_key(3, RenderClass::Masked),
            sample_key(4, RenderClass::Blend),
        ];
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let id = |k: MergeKey| key_table.id(k).expect("key 必须在表内");
        let rects = [
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 0,
                width: 16,
                height: 16,
                key: id(keys[0]),
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 16,
                width: 16,
                height: 16,
                key: id(keys[1]),
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 32,
                width: 16,
                height: 16,
                key: id(keys[2]),
            },
        ];
        let words = rects_words(&rects);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, _) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids, vec![0, 1], "Opaque/Masked 保留、Blend 剔除：{ids:?}");
    }

    /// family>5（斜面占位）拒绝。
    #[test]
    fn cull_rejects_family_gt_five() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        // family=7（SlopeUpXNeg 合法编码但 cull 按 family>5 退化拒绝）。
        let rect = SurfaceRecord {
            family: SurfaceFamily::SlopeUpXNeg,
            layer: 1,
            row: 0,
            start: 0,
            width: 16,
            height: 16,
            key: MergeKeyId(0),
        };
        let words = rects_words(&[rect]);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert!(ids.is_empty(), "family>5 必须拒绝：{ids:?}");
        assert_eq!(args.instance_count, 0);
    }

    /// 保留位污染（hi bit30）拒绝。
    #[test]
    fn cull_rejects_reserved_bits() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let clean = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 0,
            start: 0,
            width: 16,
            height: 16,
            key: MergeKeyId(0),
        }
        .encode(MergeProfile::Profile256)
        .expect("合法记录必须可编码");
        let polluted = RecordWords {
            lo: clean.lo,
            hi: clean.hi | (1 << 30),
        };
        let words = vec![polluted];
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert!(ids.is_empty(), "reserved≠0 必须拒绝：{ids:?}");
        assert_eq!(args.instance_count, 0);
    }

    /// layer 位段非 1 值（layer=37）：AABB 正确重建（y=37 仍在视锥
    /// [-36, 63.9] 内且法线朝相机 → 可见）。
    #[test]
    fn cull_layer_37_rect_aabb_correct() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 37,
            row: 0,
            start: 0,
            width: 16,
            height: 16,
            key: MergeKeyId(0),
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let words = rects_words(&[rect]);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, _) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids, vec![0], "layer=37 矩形（视锥内）必须可见");
    }

    /// wm1=0（1 体素宽）矩形：宽度解码正确，可见。
    #[test]
    fn cull_one_voxel_wide_rect() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 16,
            start: 16,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let words = rects_words(&[rect]);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, _) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids, vec![0], "1 体素宽矩形必须可见");
    }

    /// key_id 非零（多键表）：key_table[key_id] 查表正确，可见。
    #[test]
    fn cull_nonzero_key_id_multi_key_table() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [
            sample_key(2, RenderClass::Opaque),
            sample_key(3, RenderClass::Opaque),
        ];
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let rect = SurfaceRecord {
            family: SurfaceFamily::PosY,
            layer: 1,
            row: 0,
            start: 0,
            width: 16,
            height: 16,
            key: key_table.id(keys[1]).expect("key 必须在表内"),
        };
        assert_ne!(rect.key, MergeKeyId(0), "测试前提：key_id 非零");
        let words = rects_words(&[rect]);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, _) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids, vec![0], "key_id 非零矩形必须可见");
    }

    /// 混合场景（部分可见）：可见 {0,1}、其余被各类规则剔除；GPU 集合与
    /// CPU 参考一致 + args 正确。
    #[test]
    fn cull_mixed_scene_matches_cpu_reference() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [
            sample_key(2, RenderClass::Opaque),
            sample_key(3, RenderClass::Blend),
        ];
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let id = |k: MergeKey| key_table.id(k).expect("key 必须在表内");
        let rects = [
            // r0 可见：PosY layer=1 全屏。
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 0,
                width: 32,
                height: 32,
                key: id(keys[0]),
            },
            // r1 可见：PosY 小块（在 r0 内）。
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 4,
                start: 4,
                width: 8,
                height: 8,
                key: id(keys[0]),
            },
            // r2 视锥外（z=64 > 32）。
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 64,
                start: 0,
                width: 8,
                height: 8,
                key: id(keys[0]),
            },
            // r3 背面（NegY 法线 -Y，相机在 +Y）。
            SurfaceRecord {
                family: SurfaceFamily::NegY,
                layer: 1,
                row: 0,
                start: 0,
                width: 8,
                height: 8,
                key: id(keys[0]),
            },
            // r4 Blend 渲染类剔除。
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 8,
                start: 8,
                width: 8,
                height: 8,
                key: id(keys[1]),
            },
            // r5 family>5（斜面占位）拒绝。
            SurfaceRecord {
                family: SurfaceFamily::SlopeUpXNeg,
                layer: 1,
                row: 0,
                start: 0,
                width: 8,
                height: 8,
                key: id(keys[0]),
            },
        ];
        let words = rects_words(&rects);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids, vec![0, 1], "混合场景可见集合必须为 {{0,1}}：{ids:?}");
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 2,
                first_vertex: 0,
                first_instance: 0,
            }
        );
    }

    /// rect_count=0（空实体）：cull 仍写 indirect args {6,0,0,0}。
    ///
    /// 空实体的 `rect_buffer`/`key_table_buffer` 为 size 0，wgpu 校验禁止
    /// 绑定——沿用 draw_rect 测试的 dummy 占位模式（binding1/2 绑非空
    /// dummy），shader 因 rect_count=0 不读取矩形。
    #[test]
    fn cull_zero_rect_count_writes_empty_args() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [sample_key(2, RenderClass::Opaque)];
        let entity = build_entity_words(&ctx, &[], &keys);
        assert_eq!(entity.rect_count, 0);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);

        let dummy = ctx.create_storage_buffer("cull empty dummy", &[0u8; 16]);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull empty bind group"),
            layout: &pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: frame.visible_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: frame.indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: frame.params_buffer.as_entire_binding(),
                },
            ],
        });

        run_cull(&ctx, &pipeline, &bind_group, &mut frame, 0);
        let (ids, args) = read_cull_result(&ctx, &frame);
        assert!(ids.is_empty());
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }
        );
    }

    /// 超过单 workgroup 容量（>256 矩形）：每线程步进处理多个矩形，集合与
    /// CPU 参考一致。
    #[test]
    fn cull_many_rects_strided_loop() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // 320 个 1×1 体素矩形（20×16 网格，覆盖世界 x∈[0,20)、z∈[0,16)，
        // 全部落在视锥 [0,32]² 内且法线朝相机 → 全部可见）。
        let mut rects = Vec::new();
        for gy in 0..16u32 {
            for gx in 0..20u32 {
                rects.push(SurfaceRecord {
                    family: SurfaceFamily::PosY,
                    layer: 1,
                    row: gy as u16,
                    start: gx as u16,
                    width: 1,
                    height: 1,
                    key: MergeKeyId(0),
                });
            }
        }
        assert_eq!(rects.len(), 320, "测试前提：320 个矩形 > 256 线程");
        let keys = [sample_key(2, RenderClass::Opaque)];
        let words = rects_words(&rects);
        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 512);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        assert_eq!(ids.len(), 320, "全部在视锥内的矩形必须可见");
        assert_eq!(args.instance_count, 320);
    }

    /// 确定性伪随机场景：GPU 可见集合与 CPU 参考一致（覆盖多种规则组合）。
    #[test]
    fn cull_and_cpu_reference_randomized() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // 确定性 LCG（无 rand 依赖）。
        let mut rng: u64 = 0x5EED_2026_FACE_F001;
        let mut next = move |n: u32| -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng % u64::from(n)) as u32
        };

        let keys = [
            sample_key(2, RenderClass::Opaque),
            sample_key(3, RenderClass::Masked),
            sample_key(4, RenderClass::Blend),
        ];
        let key_table = KeyTable::canonicalize(keys.iter().copied());

        // 128 个随机矩形：族/层/行/列/宽高随机，约 1/6 为 Blend、1/12 为
        // 斜面占位（family 6..=8）。
        let mut rects = Vec::new();
        for _ in 0..128 {
            let family = if next(12) == 0 {
                // 斜面占位（family 6..12）。
                match next(3) {
                    0 => SurfaceFamily::SlopeUpXNeg,
                    1 => SurfaceFamily::SlopeUpXPos,
                    _ => SurfaceFamily::SlopeDownYPos,
                }
            } else {
                AXIAL_FAMILIES[(next(6)) as usize]
            };
            let key = if next(6) == 0 { keys[2] } else { keys[next(2) as usize] };
            rects.push(SurfaceRecord {
                family,
                layer: (next(48) + 1) as i16,
                row: next(48) as u16,
                start: next(48) as u16,
                width: (next(16) + 1) as u16,
                height: (next(16) + 1) as u16,
                key: key_table.id(key).expect("key 必须在表内"),
            });
        }
        // 混入 3 条保留位污染记录（PosY，位置随机）。注意 `SurfaceRecord::decode`
        // 会拒绝 reserved≠0（ReservedBitsNonZero），故直接构造 `RecordWords`。
        let mut words = rects_words(&rects);
        for _ in 0..3 {
            let clean = SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: (next(48) + 1) as i16,
                row: next(48) as u16,
                start: next(48) as u16,
                width: (next(16) + 1) as u16,
                height: (next(16) + 1) as u16,
                key: MergeKeyId(0),
            }
            .encode(MergeProfile::Profile256)
            .expect("合法记录必须可编码");
            words.push(RecordWords {
                lo: clean.lo,
                hi: clean.hi | (1 << 30),
            });
        }

        let entity = build_entity_words(&ctx, &words, &keys);
        let pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut frame = RectCullPipeline::create_frame_buffers(&ctx.device, 256);
        let bind_group = pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &frame);

        let (gpu_ids, args) = assert_cull_matches_cpu_reference(
            &ctx,
            &pipeline,
            &bind_group,
            &mut frame,
            &words,
            view_proj,
            [camera_pos[0], camera_pos[1], camera_pos[2]],
            &gpu_keys(&keys),
        );
        // CPU 参考同一来源，集合必一致（assert_cull_matches_cpu_reference
        // 已断言）；此处额外断言至少部分可见、部分剔除（非全有/全无）。
        assert!(
            !gpu_ids.is_empty() && gpu_ids.len() < words.len(),
            "随机场景应有部分可见部分剔除：visible={} 总={}",
            gpu_ids.len(),
            words.len()
        );
        assert_eq!(args.instance_count, gpu_ids.len() as u32);
    }

    // -----------------------------------------------------------------------
    // 端到端：cull + indirect draw 与 direct draw 逐像素一致
    // -----------------------------------------------------------------------

    /// 查询设备是否支持深度纹理读回（`DEPTH_TEXTURE_AND_BUFFER_COPIES`）。
    ///
    /// llvmpipe/GL 等软件后端不支持该 downlevel flag，`copy_texture_to_buffer`
    /// 读回深度会触发 validation error。headless 基建只暴露 device，此处按
    /// headless.rs 同式重新请求 adapter 查询（仅测试用，成本一次）。
    fn supports_depth_texture_copy() -> bool {
        pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    compatible_surface: None,
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
            {
                Ok(adapter) => adapter
                    .get_downlevel_capabilities()
                    .flags
                    .contains(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES),
                Err(_) => false,
            }
        })
    }

    /// 读回三张 color 附件 + 独立 depth 纹理（GBuffer 缺 `depth_texture()`
    /// 访问器——Phase D 遗留；本测试以同格式同 clear 约定的独立深度纹理
    /// 读回，不改 gbuffer.rs）。
    ///
    /// `depth` 读回仅在设备支持 `DEPTH_TEXTURE_AND_BUFFER_COPIES` 时执行
    /// （`Some`）；否则为 `None`（调用方打印降级原因并跳过 depth 断言）。
    struct GbufferReadback {
        a: Vec<u8>,
        b: Vec<u8>,
        c: Vec<u8>,
        depth: Option<Vec<u8>>,
    }

    fn read_gbuffer(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        depth_tex: &wgpu::Texture,
    ) -> GbufferReadback {
        let size = gb.size();
        let mut r = GbufferReadback {
            a: ctx
                .read_back_texture(gb.color_textures()[0], size, 4)
                .expect("读回附件 A 必须成功"),
            b: ctx
                .read_back_texture(gb.color_textures()[1], size, 8)
                .expect("读回附件 B 必须成功"),
            c: ctx
                .read_back_texture(gb.color_textures()[2], size, 4)
                .expect("读回附件 C 必须成功"),
            depth: None,
        };
        r.a.truncate((size.width * size.height * 4) as usize);
        r.b.truncate((size.width * size.height * 8) as usize);
        r.c.truncate((size.width * size.height * 4) as usize);
        if supports_depth_texture_copy() {
            let mut d = ctx
                .read_back_texture(depth_tex, size, 4)
                .expect("读回深度附件必须成功");
            d.truncate((size.width * size.height * 4) as usize);
            r.depth = Some(d);
        }
        r
    }

    /// 同一场景 direct draw 与 cull+indirect draw 的 GBuffer A/B/C + 深度
    /// 附件逐像素一致；被剔除矩形（背面/视锥外）不写深度（区域深度为
    /// clear 0.0），可见矩形区域深度 > 0。
    #[test]
    fn indirect_draw_matches_direct_draw() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        // 场景（PosY 相机，eye=(16,64,16)，反向深度正交近/远 = 世界
        // y∈[-36,63.9]，可视 x/z∈[0,32]）：
        //   r0 可见：PosY layer=1 row=8..24 start=8..24（16×16 → 屏幕中间
        //     32×32 像素）。
        //   r1 背面：NegY layer=1（法线 -Y，相机在 +Y）→ cull 剔除 + 光栅化
        //     cull_mode=Back 剔除。
        //   r2 视锥外：PosY layer=1 row=60（z=60 > 32）→ cull 剔除 + 裁剪。
        let rects = [
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 8,
                start: 8,
                width: 16,
                height: 16,
                key: MergeKeyId(0),
            },
            SurfaceRecord {
                family: SurfaceFamily::NegY,
                layer: 1,
                row: 8,
                start: 8,
                width: 8,
                height: 8,
                key: MergeKeyId(0),
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 60,
                start: 0,
                width: 8,
                height: 8,
                key: MergeKeyId(0),
            },
        ];
        let keys = [sample_key(2, RenderClass::Opaque)];
        let words = rects_words(&rects);
        let entity = build_entity_words(&ctx, &words, &keys);
        let draw_pipeline = RectDrawPipeline::new(&ctx.device);
        let cull_pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        // 两条路径各自的 draw bind group：direct 用恒等可见列表（画全部
        // 矩形）；indirect 用 cull 产出的 visible_buffer（实例重映射，只画
        // 可见矩形）——Phase F 遗留缺口①修复后两者语义均正确，逐像素一致。
        let direct_visible = RectDrawPipeline::create_identity_visible_buffer(
            &ctx.device,
            &ctx.queue,
            entity.rect_count,
        );
        let direct_bind =
            draw_pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &direct_visible);
        let mut cull_frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let cull_bind = cull_pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &cull_frame);
        let indirect_bind = draw_pipeline
            .create_bind_group(&ctx.device, &frame_buf, &entity, &cull_frame.visible_buffer);

        // cull：可见集合 {0} + args {6,1,0,0}。
        run_cull(&ctx, &cull_pipeline, &cull_bind, &mut cull_frame, words.len() as u32);
        let (ids, args) = read_cull_result(&ctx, &cull_frame);
        assert_eq!(ids, vec![0], "端到端场景可见集合必须为 {{0}}：{ids:?}");
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }
        );

        // 独立深度纹理（同 GBuffer depth 格式与 clear 约定；GBuffer 无
        // depth_texture() 访问器，Phase D 遗留缺口，见模块测试注释）。
        let size = wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        };
        let depth_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cull e2e depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: GBUFFER_FORMAT_DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_attach = || wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        };

        let gb = GBuffer::new(&ctx.device, 64, 64);

        // direct pass（direct draw，draw 内部按 rect_count 画全部 3 条）。
        {
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("cull e2e direct pass"),
                    color_attachments: &color_attachments,
                    depth_stencil_attachment: Some(depth_attach()),
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    multiview_mask: None,
                });
                draw_pipeline.draw(&mut pass, &direct_bind, &entity);
            }
            ctx.queue.submit([encoder.finish()]);
        }
        let direct = read_gbuffer(&ctx, &gb, &depth_tex);

        // indirect pass（cull 生成的 indirect args，仅 r0 被画）。
        {
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("cull e2e indirect pass"),
                    color_attachments: &color_attachments,
                    depth_stencil_attachment: Some(depth_attach()),
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    multiview_mask: None,
                });
                draw_pipeline.draw_indirect(&mut pass, &indirect_bind, &cull_frame.indirect_buffer, 0);
            }
            ctx.queue.submit([encoder.finish()]);
        }
        let indirect = read_gbuffer(&ctx, &gb, &depth_tex);

        // A/B/C 逐像素一致。
        assert_eq!(direct.a, indirect.a, "附件 A 逐像素必须一致");
        assert_eq!(direct.b, indirect.b, "附件 B 逐像素必须一致");
        assert_eq!(direct.c, indirect.c, "附件 C 逐像素必须一致");

        // depth 附件读回（llvmpipe 等软件后端不支持
        // DEPTH_TEXTURE_AND_BUFFER_COPIES 时降级：打印原因并跳过 depth
        // 断言，color 断言不受影响；有能力的设备上逐像素一致 + 被剔矩形
        // 未写深度）。
        match (&direct.depth, &indirect.depth) {
            (Some(dd), Some(id)) => {
                assert_eq!(dd, id, "深度附件逐像素必须一致");

                // 被剔除矩形确实未写深度：可见矩形（屏幕中间 32×32 像素）
                // 深度 > 0，其余区域深度 == 0.0（clear）。r1/r2 若被渲染写
                // 深度，区域外将出现非零深度（r1 背面会被 cull_mode=Back
                // 剔除不写，r2 视锥外被裁剪不写——与 cull 剔除一致）。
                let depth: &[f32] = bytemuck::cast_slice(dd);
                for y in 0..size.height {
                    for x in 0..size.width {
                        let d = depth[(y * size.width + x) as usize];
                        let inside = (16..48).contains(&x) && (16..48).contains(&y);
                        if inside {
                            assert!(
                                d > 0.0,
                                "可见矩形区域 ({x},{y}) 必须写深度（反向深度 > 0）：{d}"
                            );
                        } else {
                            assert_eq!(
                                d, 0.0,
                                "被剔除矩形区域 ({x},{y}) 必须为 clear 深度 0.0：{d}"
                            );
                        }
                    }
                }
            }
            _ => {
                eprintln!(
                    "[cull] 跳过 depth 读回断言：设备不支持 DEPTH_TEXTURE_AND_BUFFER_COPIES \
（llvmpipe/GL 软件后端）——depth 一致性与「被剔矩形未写深度」仅在有能力 \
的设备上断言；color 附件一致性已断言"
                );
            }
        }
    }

    /// 材质哈希色（rect_pull.wgsl `hash_color` 的 Rust 同式复算，8bit 量化；
    /// 与 draw_rect 测试 helper 同式）。
    fn hash_rgb(material: u32) -> [u8; 3] {
        let h = material.wrapping_mul(2654435761);
        [
            (h & 0xFF) as u8,
            ((h >> 8) & 0xFF) as u8,
            ((h >> 16) & 0xFF) as u8,
        ]
    }

    /// 渲染一帧 indirect 矩形绘制：clear → `draw_indirect`（bind group 已含
    /// 重映射表）→ submit（读回附件 A 断言前调用）。
    fn render_indirect_rects(
        ctx: &HeadlessContext,
        gb: &GBuffer,
        pipeline: &RectDrawPipeline,
        bind_group: &wgpu::BindGroup,
        indirect_buffer: &wgpu::Buffer,
    ) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let color_attachments = gb.color_attachments(wgpu::Color::BLACK);
            let depth_attachment = gb.depth_attachment();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cull e2e indirect pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: Some(depth_attachment),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pipeline.draw_indirect(&mut pass, bind_group, indirect_buffer, 0);
        }
        ctx.queue.submit([encoder.finish()]);
    }

    /// Phase F 遗留缺口①回归：**非前缀**可见集合下 indirect draw 必须按
    /// `visible_ids` 重映射绘制，不得以 `instance_index` 直接索引 `rects[]`。
    ///
    /// 场景（PosY 相机俯视，可视 x/z∈[0,32]）构造**中间可见、两端剔除**：
    ///   r0 = PosY 16×16（屏幕 x∈[0,32) y∈[0,32)），key=Blend → cull 按渲染
    ///     类剔除；但 rect_pull 无渲染类防御，光栅化路径**会**写像素（修复
    ///     前错位绘制的理想探针）。
    ///   r1 = PosY 16×16（屏幕 x∈[32,64) y∈[0,32)），key=Opaque → 可见。
    ///   r2 = PosY 16×16（屏幕 x∈[0,32) y∈[32,64)），key=Blend → cull 剔除。
    /// cull 产出 visible_ids=[1]、args={6,1,0,0}——可见集合 {1} 非前缀。
    ///
    /// 断言：indirect draw 后附件 A 只有 r1 区域（material=2 哈希色 + alpha=2）
    /// 被写，r0/r2 区域及全屏其余全 clear。修复前 `rects[instance_index]`
    /// 会绘制 `rects[0]`（r0，material=3 哈希色）→ r0 区域出现非 clear 像素，
    /// 本测试必须失败；修复后经 `visible_ids` 重映射只画 r1 → 通过。
    #[test]
    fn indirect_draw_remaps_to_visible_ids_non_prefix() {
        let Some(ctx) = headless_or_skip() else {
            return;
        };
        let keys = [
            sample_key(2, RenderClass::Opaque),
            sample_key(3, RenderClass::Blend),
        ];
        let key_table = KeyTable::canonicalize(keys.iter().copied());
        let id = |k: MergeKey| key_table.id(k).expect("key 必须在表内");
        let rects = [
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 0,
                width: 16,
                height: 16,
                key: id(keys[1]), // r0：Blend，cull 剔除
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 0,
                start: 16,
                width: 16,
                height: 16,
                key: id(keys[0]), // r1：Opaque，可见
            },
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 1,
                row: 16,
                start: 0,
                width: 16,
                height: 16,
                key: id(keys[1]), // r2：Blend，cull 剔除
            },
        ];
        let words = rects_words(&rects);
        let entity = build_entity_words(&ctx, &words, &keys);
        let draw_pipeline = RectDrawPipeline::new(&ctx.device);
        let cull_pipeline = RectCullPipeline::new(&ctx.device);
        let (view_proj, camera_pos) = family_view_proj(SurfaceFamily::PosY);
        let frame_buf = RectDrawPipeline::create_frame_uniform_buffer(&ctx.device, view_proj, camera_pos);
        let mut cull_frame = RectCullPipeline::create_frame_buffers(&ctx.device, 16);
        let cull_bind = cull_pipeline.create_bind_group(&ctx.device, &frame_buf, &entity, &cull_frame);
        // indirect 路径的 draw bind group：visible_ids = cull 产出的
        // visible_buffer（实例重映射的关键接线）。
        let indirect_bind = draw_pipeline
            .create_bind_group(&ctx.device, &frame_buf, &entity, &cull_frame.visible_buffer);

        // cull：可见集合 {1}（非前缀）+ args {6,1,0,0}。
        run_cull(&ctx, &cull_pipeline, &cull_bind, &mut cull_frame, words.len() as u32);
        let (ids, args) = read_cull_result(&ctx, &cull_frame);
        let mut sorted_ids = ids.clone();
        sorted_ids.sort_unstable();
        assert_eq!(sorted_ids, vec![1], "非前缀场景可见集合必须为 {{1}}：{ids:?}");
        assert_eq!(
            args,
            DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }
        );

        let gb = GBuffer::new(&ctx.device, 64, 64);
        render_indirect_rects(&ctx, &gb, &draw_pipeline, &indirect_bind, &cull_frame.indirect_buffer);

        // 附件 A 逐像素断言：只有 r1 区域被写（material=2 哈希色 + alpha=2），
        // r0/r2 及全屏其余为 clear（r0/r2 被 cull 剔除，不得有任何像素）。
        let size = gb.size();
        let a = ctx
            .read_back_texture(gb.color_textures()[0], size, 4)
            .expect("读回附件 A 必须成功");
        // TEMP DEBUG
        {
            let nonzero: Vec<(u32, u32, [u8; 4])> = a
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter(|(_, px)| **px != [0, 0, 0, 255])
                .map(|(i, px)| {
                    (
                        (i as u32) % size.width,
                        (i as u32) / size.width,
                        *px,
                    )
                })
                .take(16)
                .collect();
            eprintln!("[debug] visible_ids buffer readback: {ids:?}");
            eprintln!("[debug] 附件A 前 16 个非零像素 (x, y, px): {nonzero:?}");
            eprintln!(
                "[debug] 非零像素总数: {}",
                a.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| **px != [0, 0, 0, 255])
                    .count()
            );
            let rect_bytes = ctx
                .read_back(&entity.rect_buffer, words.len() as u64 * 8)
                .expect("读回 rects buffer");
            let rect_words_back: &[RecordWords] = bytemuck::cast_slice(&rect_bytes);
            eprintln!("[debug] words 上传: {:?}", words);
            eprintln!("[debug] rects buffer 读回: {:?}", rect_words_back);
        }
        let [r, g, b] = hash_rgb(2);
        let mut r1_count = 0usize;
        for y in 0..size.height {
            for x in 0..size.width {
                let px = &a[(y * size.width + x) as usize * 4..][..4];
                let in_r1 = (32..64).contains(&x) && (0..32).contains(&y);
                if in_r1 {
                    r1_count += 1;
                    assert_eq!(
                        px,
                        &[r, g, b, 2],
                        "可见矩形 r1 区域 ({x},{y}) 必须为 material=2 哈希色"
                    );
                } else {
                    assert_eq!(
                        px,
                        &[0, 0, 0, 255],
                        "被剔除矩形区域 ({x},{y}) 必须为 clear（非前缀集合下 \
只绘制 visible_ids 指定的矩形）"
                    );
                }
            }
        }
        assert_eq!(r1_count, 32 * 32, "可见矩形 r1 覆盖面积必须恰好 32×32 像素");
    }
}

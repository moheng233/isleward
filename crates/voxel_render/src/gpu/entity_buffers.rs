//! 每实体 GPU buffer 管理（Phase C 第三切片，收官）：四类缓冲 +
//! active/building 双缓冲 + [`BuildToken`] 交换。
//!
//! ## 缓冲区清单（PLAN §9.2）
//!
//! | 字段 | 用途 | 内容 |
//! |---|---|---|
//! | [`GpuEntityBuffers::rect_buffer`] | `STORAGE + COPY_DST + COPY_SRC` | 矩形记录（[`RecordWords`]，8B/条） |
//! | [`GpuEntityBuffers::template_vbo`] | `VERTEX + COPY_DST` | 模板顶点（[`GpuTemplateVertex`]，36B/顶点） |
//! | [`GpuEntityBuffers::template_ibo`] | `INDEX + COPY_DST` | 三角形索引（`u32`） |
//! | [`GpuEntityBuffers::key_table_buffer`] | `STORAGE + COPY_DST` | 合并键表（[`GpuMergeKey`]，16B/键） |
//!
//! 构建入口 [`GpuEntityBuffers::build`] 一次性接收 CPU 侧组装结果（矩形由
//! `CpuRegionSurface.faces` 的 `SurfaceRecord::encode(profile)` 转换而来、
//! 模板为 [`CpuTemplateMesh`]、key 表为 [`KeyTable`]），上传统一走
//! `queue.write_buffer`（**不用** `create_buffer_init`，满足 `STORAGE +
//! COPY_DST + COPY_SRC` 用途约定；`rect_buffer` 的 `COPY_SRC` 供测试
//! 读回断言——矩形记录是最小 8B POD，无替代读回路径）。
//!
//! ## 双缓冲与提交（PLAN §13.1/§13.3）
//!
//! - [`EntityRenderState.building`] 只被「构建/上传」写；[`active`]
//!   （[`EntityRenderState::active`]）只被渲染消费。
//! - [`EntityRenderState::commit_building`] 按 [`BuildToken`] 逐字段比对：
//!   `source_id`/`dependency_revision`/`build_epoch` 必须与调用方期望的
//!   **当前 source 状态**全等（第 1、2 条提交前提——构建完成无溢出、源段
//!   已上传——由调用方保证），且 `target_revision` 不得低于当前 `active`
//!   （版本倒退防御）。全部通过才把 `building` 原子交换为 `active`，旧
//!   `active` **返回调用方**进入延迟回收；任一不匹配拒绝并保留原
//!   `active`。
//!
//! ## Retired 回收钩子（Phase D/F 交接点）
//!
//! 本阶段只落地 [`RetiredQueue`] 数据结构与语义注释：`commit_building`
//! 返回的旧 active 由调用方 `push` 到队列并关联提交其最后使用的
//! `SubmissionId`，待 `poll` 到该序号完成后 `reclaim` 统一 drop。
//! 真实 submission 驱动在 Phase D/F 接 `source_arena` 时由
//! `RenderScheduler` 落地（PLAN §13.3 第 4 条）。

use voxel::surface_ir::RecordWords;
use voxel::surface_ir::codec::{KeyTable, MergeKey};

use crate::cpu::template_mesh::{CpuTemplateMesh, TemplateVertex};
use crate::cpu::{BuildToken, SubmissionId};
use crate::gpu::abi::GpuTemplateVertex;

/// GPU 侧合并键（[`KeyTable`] 的序列化形态，16B/键）。
///
/// `voxel::MergeKey` 保持零渲染依赖（不派生 `bytemuck`）；本类型是本模块
/// 的私有 POD 序列化：`packed_low` 打包四个 8 位字段，三个 16 位标志各自
/// 占一个 u32。Phase D 的剔除/矩形解码 shader 须按同一布局消费（本阶段
/// 只锁定上传字节确定性，不做 shader 消费）。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMergeKey {
    /// `material | render_class << 8 | family_variant << 16 | uv_mode << 24`。
    pub packed_low: u32,
    /// `uv_flags`（零扩展）。
    pub uv_flags: u32,
    /// `geometry_flags`（零扩展）。
    pub geometry_flags: u32,
    /// `sample_flags`（零扩展）。
    pub sample_flags: u32,
}

impl GpuMergeKey {
    /// 确定性打包（字段零扩展，无信息损失）。
    #[inline]
    pub fn from_merge_key(key: MergeKey) -> Self {
        Self {
            packed_low: u32::from(key.material)
                | (u32::from(key.render_class as u8) << 8)
                | (u32::from(key.family_variant) << 16)
                | (u32::from(key.uv_mode) << 24),
            uv_flags: u32::from(key.uv_flags),
            geometry_flags: u32::from(key.geometry_flags),
            sample_flags: u32::from(key.sample_flags),
        }
    }
}

const _: () = {
    // 完全限定路径（const 块内不用 use 导入宏，避免歧义，同 abi.rs）。
    assert!(std::mem::size_of::<GpuMergeKey>() == 16);
    assert!(std::mem::align_of::<GpuMergeKey>() == 4);
    assert!(std::mem::offset_of!(GpuMergeKey, packed_low) == 0);
    assert!(std::mem::offset_of!(GpuMergeKey, uv_flags) == 4);
    assert!(std::mem::offset_of!(GpuMergeKey, geometry_flags) == 8);
    assert!(std::mem::offset_of!(GpuMergeKey, sample_flags) == 12);
};

/// 每实体 GPU buffer 组（PLAN §13.2）：矩形 + 模板 VBO/IBO + key 表。
///
/// 由 [`GpuEntityBuffers::build`] 从 CPU 侧结果一次性创建上传，按
/// active/building 双缓冲在 [`EntityRenderState`] 中流转。
#[derive(Debug)]
pub struct GpuEntityBuffers {
    /// 矩形记录缓冲（`STORAGE + COPY_DST + COPY_SRC`；`rect_count` 条 × 8B）。
    /// `COPY_SRC` 供 headless 测试读回断言（见 cull.rs 的
    /// `indirect_draw_remaps_to_visible_ids_non_prefix` 回归场景）。
    pub rect_buffer: wgpu::Buffer,
    /// 模板顶点缓冲（`VERTEX + COPY_DST`；[`GpuTemplateVertex`] 序列）。
    pub template_vbo: wgpu::Buffer,
    /// 模板索引缓冲（`INDEX + COPY_DST`；`u32` 三角形索引）。
    pub template_ibo: wgpu::Buffer,
    /// 合并键表缓冲（`STORAGE + COPY_DST`；[`GpuMergeKey`] 序列）。
    pub key_table_buffer: wgpu::Buffer,
    /// 矩形条数（`rect_buffer` 逻辑元素数）。
    pub rect_count: u32,
    /// 模板索引数（`template_ibo` 逻辑元素数；顶点数 = 索引数，无退化）。
    pub template_index_count: u32,
    /// 构建令牌（提交时逐字段比对，PLAN §6.3/§13.3）。
    pub token: BuildToken,
}

impl GpuEntityBuffers {
    /// 构建并上传全部四类缓冲（一次性 `queue.write_buffer`）。
    ///
    /// - `rects`：矩形记录（调用方已由 `CpuRegionSurface.faces` 的
    ///   `SurfaceRecord::encode(profile)` 转换，即 [`RecordWords`] POD）。
    /// - `template`：模板网格（顶点按 [`GpuTemplateVertex`] 布局转换）。
    /// - `key_table`：规范合并键表（序列化为 [`GpuMergeKey`]）。
    ///
    /// 空输入（0 矩形 / 0 模板 / 空键表）产出 size 0 缓冲，计数为 0——
    /// 空实体合法，提交/渲染侧按计数跳过。
    pub fn build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rects: &[RecordWords],
        template: &CpuTemplateMesh,
        key_table: &KeyTable,
        token: BuildToken,
    ) -> Self {
        debug_assert!(rects.len() <= u32::MAX as usize, "矩形数超出 u32 计数空间");
        debug_assert!(
            template.indices.len() <= u32::MAX as usize,
            "模板索引数超出 u32 计数空间"
        );

        let rect_buffer = create_and_fill(
            device,
            queue,
            "entity rect records",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            bytemuck::cast_slice(rects),
        );
        let gpu_vertices = gpu_template_vertices(&template.vertices);
        let template_vbo = create_and_fill(
            device,
            queue,
            "entity template vertices",
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&gpu_vertices),
        );
        let template_ibo = create_and_fill(
            device,
            queue,
            "entity template indices",
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&template.indices),
        );
        let gpu_keys: Vec<GpuMergeKey> = key_table
            .keys
            .iter()
            .copied()
            .map(GpuMergeKey::from_merge_key)
            .collect();
        let key_table_buffer = create_and_fill(
            device,
            queue,
            "entity merge key table",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&gpu_keys),
        );

        Self {
            rect_buffer,
            template_vbo,
            template_ibo,
            key_table_buffer,
            rect_count: rects.len() as u32,
            template_index_count: template.indices.len() as u32,
            token,
        }
    }
}

/// 创建 `usage` 缓冲区并用 `queue.write_buffer` 上传（空数据跳过上传）。
fn create_and_fill(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    usage: wgpu::BufferUsages,
    data: &[u8],
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: data.len() as u64,
        usage,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buffer, 0, data);
    }
    buffer
}

/// 模板顶点 → GPU 布局（[`GpuTemplateVertex`]，`material` u8 → u32 零扩展）。
fn gpu_template_vertices(vertices: &[TemplateVertex]) -> Vec<GpuTemplateVertex> {
    vertices.iter().map(GpuTemplateVertex::from).collect()
}

/// LOD 层级（本阶段仅枚举占位；选择执行在 Phase D/F 的 RenderScheduler）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LodLevel {
    /// 全分辨率矩形 + 模板三角形。
    Lod0,
    /// 降采样后矩形化（PLAN §10.1；本阶段未落地）。
    Lod1,
}

/// 实体渲染状态机状态（PLAN §13.1）。
///
/// Phase C 只实现 `Absent`（初始）与 `Active`（提交成功）；`Placeholder`/
/// `CpuBuilding`/`GpuUploading`/`StaleRebuilding` 由 MeshScheduler /
/// RenderScheduler（Phase D/F）驱动。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntityRenderStateKind {
    /// 未注册/未开始。
    Absent,
    /// 流式加载占位（包围盒/空）。
    Placeholder,
    /// MeshScheduler 后台生成矩形/模板中。
    CpuBuilding,
    /// RenderScheduler 上传 buffer 中。
    GpuUploading,
    /// 可渲染（active 双缓冲就绪）。
    Active,
    /// 编辑触发重建。
    StaleRebuilding,
}

/// 每实体渲染状态：active/building 双缓冲 + 状态机 + LOD（PLAN §13.2）。
///
/// `active` 供渲染消费，`building` 只被构建/上传写；`commit_building` 是
/// 两者间唯一的交换通道（单线程手动调度下原子）。
#[derive(Debug)]
pub struct EntityRenderState {
    /// 当前可渲染代（渲染只读）。
    pub active: Option<GpuEntityBuffers>,
    /// 构建中的下一代（只被构建/上传写）。
    pub building: Option<GpuEntityBuffers>,
    /// 状态机状态（PLAN §13.1）。
    pub state: EntityRenderStateKind,
    /// LOD 层级。
    pub lod_level: LodLevel,
}

impl Default for EntityRenderState {
    fn default() -> Self {
        Self {
            active: None,
            building: None,
            state: EntityRenderStateKind::Absent,
            lod_level: LodLevel::Lod0,
        }
    }
}

impl EntityRenderState {
    /// 初始状态（`Absent`，无双缓冲）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 提交 `building` → `active`（PLAN §13.3 提交规则）。
    ///
    /// 三个期望参数是调用方持有的**当前 source 状态**（RenderScheduler 的
    /// journal token）：`source_id`/`dependency_revision`/`build_epoch` 必须
    /// 与 `building.token` 逐字段全等；`target_revision` 采用单调性防御——
    /// 有 `active` 时不得低于其 `target_revision`（版本倒退的旧代不可回退
    /// 为「新」active）。全部通过才交换，`state` 置 [`Active`]
    /// （[`EntityRenderStateKind::Active`]）。
    ///
    /// 返回：`Ok(Some(旧 active))` 表示提交成功且旧代被替换——旧代必须由
    /// 调用方进入 [`RetiredQueue`] 按 submission 序号延迟回收；`Ok(None)`
    /// 表示首代提交（此前无 active）。`Err` 表示拒绝，`active` 保持原样、
    /// `building` 保留（调用方决定重试或 drop 作废）。
    pub fn commit_building(
        &mut self,
        expected_source_id: u64,
        expected_dependency_revision: u64,
        expected_build_epoch: u64,
    ) -> Result<Option<GpuEntityBuffers>, CommitError> {
        let token = match &self.building {
            Some(building) => building.token,
            None => return Err(CommitError::NoBuilding),
        };
        if token.source_id != expected_source_id {
            return Err(CommitError::TokenMismatch {
                field: TokenField::SourceId,
            });
        }
        if token.dependency_revision != expected_dependency_revision {
            return Err(CommitError::TokenMismatch {
                field: TokenField::DependencyRevision,
            });
        }
        if token.build_epoch != expected_build_epoch {
            return Err(CommitError::TokenMismatch {
                field: TokenField::BuildEpoch,
            });
        }
        if let Some(active) = &self.active
            && token.target_revision < active.token.target_revision
        {
            return Err(CommitError::StaleTarget {
                active_revision: active.token.target_revision,
                building_revision: token.target_revision,
            });
        }
        // 交换（已确认 building 存在）：building → active，旧 active 返回。
        let building = self.building.take().expect("building 已确认存在");
        let retired = self.active.replace(building);
        self.state = EntityRenderStateKind::Active;
        Ok(retired)
    }
}

/// 提交失败原因（PLAN §13.3：任一不匹配即拒绝，保留原 active）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CommitError {
    /// 无 `building` 可提交。
    NoBuilding,
    /// [`BuildToken`] 三字段与调用方期望不匹配（具体字段见 [`TokenField`]）。
    TokenMismatch {
        /// 不匹配的字段。
        field: TokenField,
    },
    /// 版本倒退：`building.target_revision` 低于当前 `active` 的版本。
    StaleTarget {
        /// 当前 active 的 target_revision。
        active_revision: u64,
        /// building 的 target_revision。
        building_revision: u64,
    },
}

/// [`CommitError::TokenMismatch`] 中不匹配的令牌字段。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TokenField {
    /// `source_id`（模型仓库实例标识）。
    SourceId,
    /// `dependency_revision`（依赖基准版本）。
    DependencyRevision,
    /// `build_epoch`（连续编辑合并纪元）。
    BuildEpoch,
}

/// 旧代 buffer 的延迟回收队列（PLAN §13.3 第 4 条的数据结构落点）。
///
/// `wgpu::Buffer` 自身带 GPU 引用计数，drop 后底层资源会在最后一次引用
/// 它的 submission 完成后自动释放；本队列提供**显式** `SubmissionId`
/// 回收语义，与 [`crate::cpu::StripeSourceArena`] 的 `retire_after` 对齐：
///
/// - 调用方在提交使用旧代的那一帧时 `push(retire_after, 旧代)`；
/// - 渲染帧 `poll` 到 `completed` 后 `reclaim(completed)`，返回的 buffer
///   可安全 drop（其所在 submission 已排空）。
///
/// 真实 submission 驱动由 Phase D/F 的 RenderScheduler 接 `source_arena`
/// 时落地；本阶段只提供数据结构与语义。
#[derive(Debug)]
pub struct RetiredQueue<T> {
    /// `(回收触发序号, 待回收组)`；`reclaim` 只取出 `id <= completed` 的组。
    pending: Vec<(SubmissionId, Vec<T>)>,
}

impl<T> Default for RetiredQueue<T> {
    fn default() -> Self {
        // 手动实现：derive 会给 `T: Default` 加约束，本结构不需要。
        Self {
            pending: Vec::new(),
        }
    }
}

impl<T> RetiredQueue<T> {
    /// 空队列。
    pub fn new() -> Self {
        Self::default()
    }

    /// 挂入一组待回收 buffer（`retire_after` 完成后方可回收）。
    pub fn push(&mut self, retire_after: SubmissionId, buffers: Vec<T>) {
        if !buffers.is_empty() {
            self.pending.push((retire_after, buffers));
        }
    }

    /// 回收所有 `retire_after <= completed` 的组，返回其 buffer 供调用方
    /// drop（未到期的保留）。
    pub fn reclaim(&mut self, completed: SubmissionId) -> Vec<T> {
        let mut reclaimed = Vec::new();
        let pending = std::mem::take(&mut self.pending);
        let mut keep = Vec::with_capacity(pending.len());
        for (retire_after, mut buffers) in pending {
            if retire_after <= completed {
                reclaimed.append(&mut buffers);
            } else {
                keep.push((retire_after, buffers));
            }
        }
        self.pending = keep;
        reclaimed
    }

    /// 待回收组数。
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// 是否空。
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::test_support::headless::HeadlessContext;
    use voxel::MergeProfile;
    use voxel::surface_ir::SurfaceFamily;
    use voxel::surface_ir::codec::{MergeKeyId, RenderClass, SurfaceRecord};

    /// 构造 BuildToken（测试助手）。
    fn token(source_id: u64, target: u64, dep: u64, epoch: u64) -> BuildToken {
        BuildToken {
            source_id,
            target_revision: target,
            dependency_revision: dep,
            build_epoch: epoch,
        }
    }

    /// 构造 `vertex_count` 顶点的模板网格（索引与顶点同数，无退化假设）。
    fn sample_template(vertex_count: usize) -> CpuTemplateMesh {
        let vertices = (0..vertex_count)
            .map(|i| TemplateVertex {
                position: [i as f32, i as f32 * 0.5, 1.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.25, 0.75],
                material: (i % 65536) as u16,
            })
            .collect();
        let indices = (0..vertex_count).map(|i| i as u32).collect();
        CpuTemplateMesh { vertices, indices }
    }

    /// 构造非空规范键表（覆盖 Opaque/Blend 与高低 16 位标志）。
    fn sample_key_table() -> KeyTable {
        KeyTable {
            keys: vec![
                MergeKey {
                    material: 3,
                    render_class: RenderClass::Opaque,
                    family_variant: 1,
                    uv_mode: 0,
                    uv_flags: 0x0123,
                    geometry_flags: 0x4567,
                    sample_flags: 0x89AB,
                },
                MergeKey {
                    material: 7,
                    render_class: RenderClass::Blend,
                    family_variant: 0,
                    uv_mode: 2,
                    uv_flags: 0,
                    geometry_flags: 0,
                    sample_flags: 0xFFFF,
                },
            ],
        }
    }

    /// 用空数据构建（token 是提交语义测试的重点）。
    fn build_empty(ctx: &HeadlessContext, tok: BuildToken) -> GpuEntityBuffers {
        GpuEntityBuffers::build(
            &ctx.device,
            &ctx.queue,
            &[],
            &CpuTemplateMesh::default(),
            &KeyTable::default(),
            tok,
        )
    }

    /// `GpuMergeKey` 布局与打包确定性（纯 CPU，无需 GPU）。
    #[test]
    fn gpu_merge_key_serialization_locks_layout() {
        assert_eq!(std::mem::size_of::<GpuMergeKey>(), 16);
        assert_eq!(std::mem::align_of::<GpuMergeKey>(), 4);
        assert_eq!(std::mem::offset_of!(GpuMergeKey, packed_low), 0);
        assert_eq!(std::mem::offset_of!(GpuMergeKey, uv_flags), 4);
        assert_eq!(std::mem::offset_of!(GpuMergeKey, geometry_flags), 8);
        assert_eq!(std::mem::offset_of!(GpuMergeKey, sample_flags), 12);

        // RenderClass::Blend = 2：material | render_class<<8 | variant<<16 | uv_mode<<24。
        let key = MergeKey {
            material: 0xAB,
            render_class: RenderClass::Blend,
            family_variant: 0xCD,
            uv_mode: 0xEF,
            uv_flags: 0x1234,
            geometry_flags: 0x5678,
            sample_flags: 0x9ABC,
        };
        let gpu = GpuMergeKey::from_merge_key(key);
        assert_eq!(gpu.packed_low, 0xEFCD02AB);
        assert_eq!(gpu.uv_flags, 0x1234);
        assert_eq!(gpu.geometry_flags, 0x5678);
        assert_eq!(gpu.sample_flags, 0x9ABC);
    }

    /// 模板顶点 → GPU 布局转换逐字段锁定（上传路径的字节来源）。
    #[test]
    fn template_vertex_conversion_locks_fields() {
        let v = TemplateVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.25, 0.75],
            material: 200,
        };
        let gpu = GpuTemplateVertex::from(&v);
        assert_eq!(gpu.position, [1.0, 2.0, 3.0]);
        assert_eq!(gpu.normal, [0.0, 0.0, 1.0]);
        assert_eq!(gpu.uv, [0.25, 0.75]);
        assert_eq!(gpu.material, 200);
        // material u8 → u32 零扩展，36B 布局由 abi.rs 锁定。
        assert_eq!(std::mem::size_of::<GpuTemplateVertex>(), 36);
    }

    /// 真实 device：四类缓冲的用途位与大小（含矩形 8B/条、顶点 36B/个、
    /// key 16B/键）及计数/令牌。
    #[test]
    fn build_sets_usages_sizes_and_counts() {
        let ctx = match HeadlessContext::create() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!(
                    "[entity_buffers] 跳过 build 用途/大小断言：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                return;
            }
        };

        let rects = [
            RecordWords { lo: 1, hi: 2 },
            RecordWords { lo: 3, hi: 4 },
            RecordWords { lo: 5, hi: 6 },
        ];
        let template = sample_template(3);
        let key_table = sample_key_table();
        let tok = token(7, 42, 41, 3);
        let bufs =
            GpuEntityBuffers::build(&ctx.device, &ctx.queue, &rects, &template, &key_table, tok);

        assert_eq!(bufs.rect_count, 3);
        assert_eq!(bufs.rect_buffer.size(), 3 * 8);
        assert_eq!(
            bufs.rect_buffer.usage(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
        );
        assert_eq!(bufs.template_vbo.size(), 3 * 36);
        assert_eq!(
            bufs.template_vbo.usage(),
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
        );
        assert_eq!(bufs.template_index_count, 3);
        assert_eq!(bufs.template_ibo.size(), 3 * 4);
        assert_eq!(
            bufs.template_ibo.usage(),
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST
        );
        assert_eq!(bufs.key_table_buffer.size(), 2 * 16);
        assert_eq!(
            bufs.key_table_buffer.usage(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
        );
        assert_eq!(bufs.token, tok);
    }

    /// 空实体（0 矩形 / 0 模板 / 空键表）：size 0 缓冲与零计数合法。
    #[test]
    fn empty_entity_builds_zero_sized_buffers() {
        let ctx = match HeadlessContext::create() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!(
                    "[entity_buffers] 跳过空实体边界：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                return;
            }
        };

        let bufs = build_empty(&ctx, token(1, 2, 1, 0));
        assert_eq!(bufs.rect_buffer.size(), 0);
        assert_eq!(bufs.template_vbo.size(), 0);
        assert_eq!(bufs.template_ibo.size(), 0);
        assert_eq!(bufs.key_table_buffer.size(), 0);
        assert_eq!(bufs.rect_count, 0);
        assert_eq!(bufs.template_index_count, 0);
        assert_eq!(bufs.token, token(1, 2, 1, 0));
    }

    /// 逐字拷贝 WGSL：`dst[i] = src[i]`（u32 视图，无对齐风险）。
    const WGSL_COPY_U32: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    dst[id.x] = src[id.x];
}
"#;

    /// 真实 device 读回：`SurfaceRecord::encode(profile)` → [`RecordWords`]
    /// → `write_buffer` 上传 → compute 拷出 → `map_async` 读回 → 逐字断言。
    /// 证明上传路径字节与 CPU 侧记录编码完全一致。
    #[test]
    fn rect_payload_roundtrip_readback() {
        let ctx = match HeadlessContext::create() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!(
                    "[entity_buffers] 跳过真实 device 读回：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                return;
            }
        };

        let profile = MergeProfile::Profile32;
        let records = [
            SurfaceRecord {
                family: SurfaceFamily::PosX,
                layer: 0,
                row: 0,
                start: 0,
                width: 4,
                height: 4,
                key: MergeKeyId(3),
            },
            SurfaceRecord {
                family: SurfaceFamily::NegY,
                layer: 5,
                row: 2,
                start: 1,
                width: 2,
                height: 1,
                key: MergeKeyId(1),
            },
            SurfaceRecord {
                family: SurfaceFamily::PosZ,
                layer: 31,
                row: 7,
                start: 6,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            },
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 1,
                row: 3,
                start: 9,
                width: 8,
                height: 5,
                key: MergeKeyId(2),
            },
        ];
        let rects: Vec<RecordWords> = records
            .iter()
            .map(|r| r.encode(profile).expect("编码必须合法"))
            .collect();
        let bufs = GpuEntityBuffers::build(
            &ctx.device,
            &ctx.queue,
            &rects,
            &CpuTemplateMesh::default(),
            &KeyTable::default(),
            token(1, 2, 1, 0),
        );

        let word_count = (rects.len() * 2) as u32;
        let dst_bytes = vec![0u8; word_count as usize * 4];
        let dst = ctx.create_storage_buffer("entity rect readback dst", &dst_bytes);

        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rect copy shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_COPY_U32.into()),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rect copy pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rect copy bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bufs.rect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rect copy pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            // word_count = 8 ≤ 64（一个 workgroup 全覆盖）。
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.submit([encoder.finish()]);

        let bytes = ctx
            .read_back(&dst, word_count as u64 * 4)
            .expect("读回必须成功");
        let read_back: &[RecordWords] = bytemuck::cast_slice(&bytes);
        assert_eq!(
            read_back,
            rects.as_slice(),
            "矩形记录逐字读回必须与输入一致"
        );
    }

    /// token 匹配时 building 原子交换为 active，旧 active 返回待回收。
    #[test]
    fn commit_building_swaps_and_retires_old_active() {
        let ctx = match HeadlessContext::create() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!(
                    "[entity_buffers] 跳过提交交换：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                return;
            }
        };

        let mut state = EntityRenderState::new();
        assert_eq!(state.state, EntityRenderStateKind::Absent);
        assert!(state.active.is_none());
        assert!(state.building.is_none());

        let active_tok = token(7, 10, 9, 1);
        let building_tok = token(7, 42, 41, 3);
        state.active = Some(build_empty(&ctx, active_tok));
        state.building = Some(build_empty(&ctx, building_tok));
        state.lod_level = LodLevel::Lod1;

        let retired = state.commit_building(7, 41, 3).expect("令牌匹配应提交成功");
        assert_eq!(state.state, EntityRenderStateKind::Active);
        assert_eq!(state.active.as_ref().unwrap().token, building_tok);
        assert!(state.building.is_none(), "交换后 building 必须清空");
        let retired = retired.expect("替换掉旧 active，返回供回收");
        assert_eq!(retired.token, active_tok);
    }

    /// token 不匹配逐字段各造一例 + 版本倒退：全部拒绝且 active 原样保留。
    #[test]
    fn commit_building_rejects_each_field_mismatch() {
        let ctx = match HeadlessContext::create() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!(
                    "[entity_buffers] 跳过令牌不匹配：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                return;
            }
        };

        let active_tok = token(7, 42, 41, 3);
        let mut state = EntityRenderState::new();
        state.active = Some(build_empty(&ctx, active_tok));

        // source_id 不匹配。
        state.building = Some(build_empty(&ctx, token(99, 50, 41, 3)));
        assert!(matches!(
            state.commit_building(7, 41, 3),
            Err(CommitError::TokenMismatch {
                field: TokenField::SourceId
            })
        ));

        // dependency_revision 不匹配。
        state.building = Some(build_empty(&ctx, token(7, 50, 99, 3)));
        assert!(matches!(
            state.commit_building(7, 41, 3),
            Err(CommitError::TokenMismatch {
                field: TokenField::DependencyRevision
            })
        ));

        // build_epoch 不匹配。
        state.building = Some(build_empty(&ctx, token(7, 50, 41, 99)));
        assert!(matches!(
            state.commit_building(7, 41, 3),
            Err(CommitError::TokenMismatch {
                field: TokenField::BuildEpoch
            })
        ));

        // 版本倒退：source/dep/epoch 全匹配，但 target 10 < active 的 42。
        state.building = Some(build_empty(&ctx, token(7, 10, 41, 3)));
        assert!(matches!(
            state.commit_building(7, 41, 3),
            Err(CommitError::StaleTarget {
                active_revision: 42,
                building_revision: 10
            })
        ));

        // 全程 active 未被替换。
        assert_eq!(state.active.as_ref().unwrap().token, active_tok);
        assert!(state.building.is_some(), "拒绝时 building 保留供调用方决定");
    }

    /// 无 building 提交被拒（无需 GPU）。
    #[test]
    fn commit_building_without_building_rejected() {
        let mut state = EntityRenderState::new();
        assert!(matches!(
            state.commit_building(1, 1, 0),
            Err(CommitError::NoBuilding)
        ));
        assert_eq!(state.state, EntityRenderStateKind::Absent);
    }

    /// RetiredQueue 按 submission 完成序号延迟回收（纯 CPU 泛型语义）。
    #[test]
    fn retired_queue_reclaims_by_submission_id() {
        let mut q = RetiredQueue::<u32>::new();
        assert!(q.is_empty());
        q.push(SubmissionId(5), vec![1, 2]);
        q.push(SubmissionId(3), vec![3]);
        q.push(SubmissionId(10), vec![4]);
        assert_eq!(q.len(), 3);

        // 完成 3：只回收 ≤3 的组，其余保留。
        assert_eq!(q.reclaim(SubmissionId(3)), vec![3]);
        assert_eq!(q.len(), 2);

        // 完成 6：回收 [1,2]（≤6），10 未到期。
        assert_eq!(q.reclaim(SubmissionId(6)), vec![1, 2]);
        assert_eq!(q.len(), 1);

        // 完成 10：队列清空。
        assert_eq!(q.reclaim(SubmissionId(10)), vec![4]);
        assert!(q.is_empty());

        // 空 push 不产生组。
        q.push(SubmissionId(0), Vec::<u32>::new());
        assert!(q.is_empty());
    }
}

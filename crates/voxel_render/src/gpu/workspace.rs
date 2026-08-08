//! GPU 面键网格 / 覆盖位图 / 计数 scratch（PLAN §9.2 工作波次复用）。
//!
//! 本模块落地 Phase 4 切片三的**工作区**：G0-G6 全程复用的 GPU STORAGE
//! scratch，全部由 `Workspace` 创建并在工作波次间复用（下次构建先清空再
//! 重写，不重建 buffer）。
//!
//! ## 资源清单（对应 PLAN §9.2 缓冲区清单中间 4 行）
//!
//! | 缓冲 | 大小 | 说明 |
//! |---|---|---|
//! | [`Workspace::plane_keys`] | `MAX_PLANE_TASKS × PLANE_CELL_COUNT × 4B` | 每平面独立面键网格（u32，EMPTY=0xFFFF） |
//! | [`Workspace::coverage_words`] | `MAX_PLANE_TASKS × COVERAGE_WORDS × 4B` | 每平面独立覆盖位图（u32，LSB-first） |
//! | [`Workspace::plane_stats`] | `MAX_PLANE_TASKS × 16B` | G1 输出（`GpuPlaneStats`） |
//! | [`Workspace::plane_rect_counts`] | `MAX_PLANE_TASKS × 4B` | G2 输出（每 plane 矩形数） |
//! | [`Workspace::prefix_offsets`] | `(MAX_PLANE_TASKS + 1) × 4B` | G3 输出（每 plane 起始偏移 + 末尾总数） |
//! | [`Workspace::build_status`] | `16B` | 全局构建状态（`GpuBuildStatus`） |
//!
//! 全部 `STORAGE | COPY_SRC`：STORAGE 供计算着色器读写；COPY_SRC 供
//! headless 读回测试经 `copy_buffer_to_buffer` 拷入 staging 后 map（正式
//! 路径不使用 COPY_SRC，仅调试/测试用，PLAN §9.2 允许调试追加）。
//!
//! ## 每平面独立网格（切片三设计决策）
//!
//! `plane_keys` / `coverage_words` 按**每平面独立**固定容量分配：plane `p`
//! 的网格起始 = `p × PLANE_CELL_COUNT`（coverage 同理 `× COVERAGE_WORDS`）。
//! G0 展开写 `plane_keys[p*65536 + cell]`，G1/G2/G4 按 plane 索引读自己的
//! 网格，互不干扰。容量 = [`MAX_PLANE_TASKS`](crate::gpu::abi::MAX_PLANE_TASKS)，
//! 清空按固定容量执行（G0 无 task_count binding）。

use crate::gpu::abi::{COVERAGE_WORDS, MAX_PLANE_TASKS, PLANE_KEY_COUNT};

/// 工作区配置（固定容量，不自动扩容）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceConfig {
    /// 最大平面任务数（固定容量；面键网格/覆盖位图按此分配每平面网格）。
    pub max_plane_tasks: u32,
}

impl Default for WorkspaceConfig {
    /// 默认容量 = [`MAX_PLANE_TASKS`](crate::gpu::abi::MAX_PLANE_TASKS)（256），
    /// 与 expand.wgsl 硬编码 `MAX_PLANE_TASKS` 保持一致。
    fn default() -> Self {
        Self {
            max_plane_tasks: MAX_PLANE_TASKS,
        }
    }
}

/// 工作区缓冲字节尺寸（[`validate_config`] 的结果）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceSizes {
    /// 面键网格字节数。
    pub plane_keys_bytes: u64,
    /// 覆盖位图字节数。
    pub coverage_bytes: u64,
    /// 每 plane 统计字节数。
    pub plane_stats_bytes: u64,
    /// 每 plane 矩形计数字节数。
    pub rect_counts_bytes: u64,
    /// 前缀偏移字节数（多 1 项容纳总数）。
    pub prefix_bytes: u64,
    /// 构建状态字节数（恒 1 个 `GpuBuildStatus`）。
    pub status_bytes: u64,
}

/// 工作区配置错误（结构化；不 panic、不截断）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkspaceError {
    /// 最大平面任务数为 0（面键网格无容量）。
    EmptyPlaneCapacity { max_plane_tasks: u32 },
    /// 单缓冲字节超过 `max_storage_buffer_binding_size`。
    BufferTooLarge {
        resource: &'static str,
        bytes: u64,
        limit: u64,
    },
}

/// 校验配置并计算缓冲字节尺寸（对照设备 limits）。
pub fn validate_config(
    config: &WorkspaceConfig,
    limits: &wgpu::Limits,
) -> Result<WorkspaceSizes, WorkspaceError> {
    if config.max_plane_tasks == 0 {
        return Err(WorkspaceError::EmptyPlaneCapacity {
            max_plane_tasks: config.max_plane_tasks,
        });
    }
    let cap = u64::from(config.max_plane_tasks);
    let plane_keys_bytes = cap * u64::from(PLANE_KEY_COUNT) * 4;
    let coverage_bytes = cap * u64::from(COVERAGE_WORDS) * 4;
    let plane_stats_bytes = cap * 16;
    let rect_counts_bytes = cap * 4;
    let prefix_bytes = (cap + 1) * 4;
    let status_bytes = 16;
    let max_binding = limits.max_storage_buffer_binding_size;
    for (resource, bytes) in [
        ("plane_keys", plane_keys_bytes),
        ("coverage_words", coverage_bytes),
        ("plane_stats", plane_stats_bytes),
        ("plane_rect_counts", rect_counts_bytes),
        ("prefix_offsets", prefix_bytes),
        ("build_status", status_bytes),
    ] {
        if bytes > max_binding {
            return Err(WorkspaceError::BufferTooLarge {
                resource,
                bytes,
                limit: max_binding,
            });
        }
    }
    Ok(WorkspaceSizes {
        plane_keys_bytes,
        coverage_bytes,
        plane_stats_bytes,
        rect_counts_bytes,
        prefix_bytes,
        status_bytes,
    })
}

/// GPU 工作区：G0-G6 共享的 STORAGE scratch（工作波次复用）。
pub struct Workspace {
    /// 面键网格（`array<u32>`，元素 = key_id，EMPTY = 0xFFFF）。
    plane_keys: wgpu::Buffer,
    /// 覆盖位图（`array<u32>`，LSB-first：字 `cell>>5`、位 `cell&31`）。
    coverage_words: wgpu::Buffer,
    /// 每 plane 复杂度统计（G1 输出，`GpuPlaneStats`）。
    plane_stats: wgpu::Buffer,
    /// 每 plane 矩形计数（G2 输出，u32）。
    plane_rect_counts: wgpu::Buffer,
    /// 前缀偏移（G3 输出，u32；`[count]` 项 = 总矩形数）。
    prefix_offsets: wgpu::Buffer,
    /// 全局构建状态（`GpuBuildStatus`，单元素）。
    build_status: wgpu::Buffer,
    /// 工作区容量（缓冲总字节）。
    sizes: WorkspaceSizes,
}

impl Workspace {
    /// 创建工作区（校验容量与设备 limits；失败返回结构化错误）。
    pub fn new(device: &wgpu::Device, config: &WorkspaceConfig) -> Result<Self, WorkspaceError> {
        let sizes = validate_config(config, &device.limits())?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let create = |label: &'static str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            plane_keys: create("voxel_render.workspace.plane_keys", sizes.plane_keys_bytes),
            coverage_words: create(
                "voxel_render.workspace.coverage_words",
                sizes.coverage_bytes,
            ),
            plane_stats: create("voxel_render.workspace.plane_stats", sizes.plane_stats_bytes),
            plane_rect_counts: create(
                "voxel_render.workspace.plane_rect_counts",
                sizes.rect_counts_bytes,
            ),
            prefix_offsets: create(
                "voxel_render.workspace.prefix_offsets",
                sizes.prefix_bytes,
            ),
            build_status: create("voxel_render.workspace.build_status", sizes.status_bytes),
            sizes,
        })
    }

    /// 缓冲尺寸（校验结果）。
    pub fn sizes(&self) -> &WorkspaceSizes {
        &self.sizes
    }

    /// 面键网格（G0 写 / G1/G2/G4 读）。
    pub fn plane_keys(&self) -> &wgpu::Buffer {
        &self.plane_keys
    }

    /// 覆盖位图（G0 写；headless 读回验证 G0 展开用）。
    pub fn coverage_words(&self) -> &wgpu::Buffer {
        &self.coverage_words
    }

    /// 每 plane 统计（G1 写）。
    pub fn plane_stats(&self) -> &wgpu::Buffer {
        &self.plane_stats
    }

    /// 每 plane 矩形计数（G2 写）。
    pub fn plane_rect_counts(&self) -> &wgpu::Buffer {
        &self.plane_rect_counts
    }

    /// 前缀偏移（G3 写；`[task_count]` 项 = 总矩形数）。
    pub fn prefix_offsets(&self) -> &wgpu::Buffer {
        &self.prefix_offsets
    }

    /// 全局构建状态（G0 重置 / G3 写 rect_count+overflow / G4-G6 读）。
    pub fn build_status(&self) -> &wgpu::Buffer {
        &self.build_status
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // `PLANE_CELL_COUNT` 仅测试断言用（父模块非测试路径不引用），显式引入。
    use crate::gpu::abi::PLANE_CELL_COUNT;

    fn limits() -> wgpu::Limits {
        wgpu::Limits::default()
    }

    #[test]
    fn validate_default_config_against_default_limits() {
        let sizes = validate_config(&WorkspaceConfig::default(), &limits()).expect("默认配置合法");
        // plane_keys = 256 × 65536 × 4B = 64 MiB；其余容量随 max_plane_tasks 推导。
        assert_eq!(
            sizes.plane_keys_bytes,
            u64::from(MAX_PLANE_TASKS) * u64::from(PLANE_KEY_COUNT) * 4
        );
        assert_eq!(
            sizes.coverage_bytes,
            u64::from(MAX_PLANE_TASKS) * u64::from(COVERAGE_WORDS) * 4
        );
        assert_eq!(
            sizes.prefix_bytes,
            (u64::from(MAX_PLANE_TASKS) + 1) * 4
        );
        assert_eq!(sizes.status_bytes, 16);
    }

    #[test]
    fn zero_capacity_is_rejected() {
        let err = validate_config(
            &WorkspaceConfig {
                max_plane_tasks: 0,
            },
            &limits(),
        )
        .expect_err("零容量必须拒绝");
        assert!(matches!(err, WorkspaceError::EmptyPlaneCapacity { .. }));
    }

    #[test]
    fn plane_key_capacity_matches_wgsl_constant() {
        // expand.wgsl 硬编码 `const MAX_PLANE_TASKS = 256u` 与 abi 常量必须一致，
        // 否则 g0_clear 清空范围与 Workspace 分配不一致。
        assert_eq!(MAX_PLANE_TASKS, 256);
    }

    #[test]
    fn geometry_constants_are_consistent() {
        // 单平面网格 = REGION_VOXELS² = PLANE_CELL_COUNT = PLANE_KEY_COUNT。
        assert_eq!(PLANE_KEY_COUNT, PLANE_CELL_COUNT);
        assert_eq!(PLANE_CELL_COUNT, 65536);
    }
}

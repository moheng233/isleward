//! WGSL 着色器：单文件源，编译时 `include_str!` 嵌入。
//!
//! 着色器源在 [`WGSL_SRC`]（`src/shaders/voxel.wgsl`）。固定启用三个特性
//! （对应 stb 的 `STBVOX_CONFIG_*` 编译开关，本 crate 直接硬编码启用）：
//!
//! - **lighting_simple**：单点光源光照，需 group 0 binding 9 的 `light_source` uniform。
//! - **fog_smoothstep**：smoothstep 雾，参数读 `ambient.a[3]`，无额外 binding。
//! - **merged_table**：三静态表合并为单 storage（规避 storage 数受限后端，如 ggez=2）：
//!   binding 3 为 `table: array<vec4f, 256>`，`[0..64]=texgen`、`[64..128]=color_table`、
//!   `[128..256]=texscale`；binding 4/5 不再使用。
//!
//! 顶点着色器 [`VS_ENTRY`] 与两个片元入口 [`FS_ENTRY`] / [`FS_ALPHA_ONLY_ENTRY`]
//! 共存于同一模块，上层按 `entry_point` 分别建管线即可。
//!
//! ## Bind Group 布局（与 [`crate::uniforms`] 一致）
//!
//! | group | binding | 资源 | 更新频率 |
//! |---|---|---|---|---|
//! | 0 | 0 | 帧 uniform（view_proj + camera_pos） | 每帧 |
//! | 0 | 1 | 环境光/雾（4×vec4） | 每帧/常量 |
//! | 0 | 2 | 法线表（32×vec4） | 常量 |
//! | 0 | 3 | 合并表（256×vec4：texgen+color_table+texscale） | 常量 |
//! | 0 | 6 | 纹理数组 #1 | 常量 |
//! | 0 | 7 | 纹理数组 #2 | 常量 |
//! | 0 | 8 | 采样器 | 常量 |
//! | 0 | 9 | 单点光源（2×vec4） | 常量 |
//! | 1 | 0 | mesh transform（3×vec4） | 每 mesh |
//!
//! ## 顶点输入布局（对应 stb mode 0，32 字节/quad）
//!
//! `@location(0) attr_vertex: u32` + `@location(1) attr_face: u32`，
//! 顶点缓冲步长 8 字节；面字在 4 个顶点中重复交错，配合共享索引缓冲
//! （[`crate::encode::quad_index_buffer`]）以 triangle list 渲染。
//!
//! ## edge clamp 修复（Phase 1.5 #7）
//!
//! 纹理坐标由世界位置投影生成，落在整数边界（u/v == 1.0）时 wrap 采样会绕回。
//! 两个片元入口统一做片元侧修复：`fract` 后向面中心收缩 [`EDGE_CLAMP_EPSILON`]。
//! MSAA 适配：用 `textureSample` 隐式梯度采样（MSAA 下良定义），不显式传 dpdx/dpdy。

/// 着色器源（`src/shaders/voxel.wgsl`），编译时嵌入。
pub const WGSL_SRC: &str = include_str!("shaders/voxel.wgsl");

/// edge clamp 收缩量：fract 后 UV 向面中心收缩的距离（纹素的一小部分）。
///
/// [0,1) 映射到 [ε, 1-ε]，消除整数边界（u/v == 1.0 → 0.0）的 wrap 绕回。
/// 必须与 [`WGSL_SRC`] 中的同名 const（0.001953125）同步。
pub const EDGE_CLAMP_EPSILON: f32 = 1.0 / 512.0;

/// 顶点着色器入口名。
pub const VS_ENTRY: &str = "vs_main";
/// textured 片元入口名。
pub const FS_ENTRY: &str = "fs_main";
/// alpha-only 片元入口名（深度预渲染 pass 的 alpha 测试）。
pub const FS_ALPHA_ONLY_ENTRY: &str = "fs_alpha_only";

// ---------------------------------------------------------------------------
// Phase D 切片 D1：矩形 Vertex Pulling 着色器（rect_pull.wgsl）
// ---------------------------------------------------------------------------

/// 矩形 Vertex Pulling 着色器源（`src/shaders/rect_pull.wgsl`），编译时嵌入。
///
/// Phase D 切片 D1：**无顶点缓冲**，`@builtin(instance_index)` 定位
/// `voxel::surface_ir::RecordWords` 矩形记录（8B/条，STREAM 级语义）、
/// `@builtin(vertex_index)` 0..5 生成两个三角形；键表消费 `GpuMergeKey`
/// （16B/条，见 `crate::gpu::entity_buffers`）。绑定布局（group 0）：
/// binding 0 = frame uniform（沿用既有 80B 布局）、binding 1 = rects storage、
/// binding 2 = key_table storage。输出 GBuffer 三附件：albedo（材质哈希色 +
/// material/255）、世界法线、fract(平面内局部 UV) 确定性占位。
pub const RECT_PULL_WGSL_SRC: &str = include_str!("shaders/rect_pull.wgsl");

// ---------------------------------------------------------------------------
// Phase E：模板三角形渲染着色器（template_mesh.wgsl）
// ---------------------------------------------------------------------------

/// 模板三角形着色器源（`src/shaders/template_mesh.wgsl`），编译时嵌入。
///
/// Phase E：**顶点缓冲 + 索引缓冲**绘制 CPU 预展开的模板网格（
/// [`crate::gpu::abi::GpuTemplateVertex`] 36B/顶点 + u32 索引），与 rect
/// 路径同一份 GBuffer 三附件语义。绑定布局（group 0）：binding 0 = frame
/// uniform（沿用既有 80B 布局）、binding 1 = key_table storage；顶点 material
/// 是 key 表下标，VS 查表得真实材质号（与 rect_pull.wgsl 的
/// `key_table[key_id].packed_low & 0xFF` 同构）。输出 albedo（材质哈希色 +
/// material/255）、世界法线、fract(切向投影 UV) 确定性占位。
pub const TEMPLATE_MESH_WGSL_SRC: &str = include_str!("shaders/template_mesh.wgsl");

// ---------------------------------------------------------------------------
// Phase F：矩形级 Compute 剔除着色器（cull.wgsl）
// ---------------------------------------------------------------------------

/// 矩形级 Compute 剔除着色器源（`src/shaders/cull.wgsl`），编译时嵌入。
///
/// Phase F：消费 `RecordWords` 矩形记录 + `GpuMergeKey` 键表 + 帧 uniform
/// （80B），做矩形级剔除（视锥 + 背面 + 渲染类 Blend 剔除 + family>5/
/// reserved≠0 退化防御），产出紧凑可见列表（`visible_ids`）与间接绘制参数
/// （[`crate::gpu::abi::DrawIndirectArgs`]）。绑定布局（group 0）：binding 0 =
/// frame uniform、binding 1 = rects storage（read）、binding 2 = key_table
/// storage（read）、binding 3 = visible_ids storage（read_write）、binding 4 =
/// indirect_args storage（read_write）、binding 5 = params uniform（rect_count）。
/// 位段解码与族参数表与 rect_pull.wgsl 逐字一致（禁止分叉）。
pub const CULL_WGSL_SRC: &str = include_str!("shaders/cull.wgsl");

/// 全部 WGSL 模块（名称, 源）。naga 校验测试遍历本表；新增着色器源
/// （include_str! 嵌入）时须同步登记。
pub const WGSL_MODULES: &[(&str, &str)] = &[
    ("voxel", WGSL_SRC),
    ("rect_pull", RECT_PULL_WGSL_SRC),
    ("template_mesh", TEMPLATE_MESH_WGSL_SRC),
    ("cull", CULL_WGSL_SRC),
];

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // WGSL 着色器语法与语义校验（naga）
    // -----------------------------------------------------------------------

    /// 全部 WGSL 模块（[`WGSL_MODULES`]）都必须能通过 naga 的完整 WGSL 校验
    /// （语法 + 类型 + 能力集）。新增着色器模块时在 [`WGSL_MODULES`] 登记即
    /// 自动纳入校验。
    #[test]
    fn all_wgsl_modules_validate_with_naga() {
        for &(name, src) in WGSL_MODULES {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name}: WGSL 语法错误\n{e:?}"));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: WGSL 语义校验失败\n{e:?}"));
        }
    }
}

//! 绑定布局描述表，对应 C 的 `stbvox_get_uniform_info` / `stbvox_uniforms`。
//!
//! 以常量表形式描述每个着色器资源：WGSL 绑定名、group/binding 槽位、类型、
//! 元素数与默认值。上层 wgpu 渲染层据此创建 `BindGroupLayout` 与填充默认数据。
//!
//! ## 与 stb 的差异
//!
//! - stb 的大表（texscale/color_table/texgen）在 GLSL 中可选 uniform 数组或
//!   texture buffer；WGSL 中统一改为 **read-only storage buffer**（避免 vec3
//!   对齐问题，且不受 uniform 尺寸限制）。
//! - stb 的 `transform`/`ambient`/`camera_pos` 仍是 uniform buffer（每 mesh/每帧更新）。
//! - stb 的 `facearray`（mode 1 的 face texture buffer）不存在于 mode 0，故无此项。

use crate::tables;

/// 资源类型（对应 C 的 `STBVOX_UNIFORM_TYPE_*`，适配 wgpu 概念）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindingKind {
    /// uniform buffer
    Uniform,
    /// read-only storage buffer
    StorageRead,
    /// 2D 纹理数组
    Texture2dArray,
    /// 采样器
    Sampler,
}

/// 单个着色器资源的布局描述。
#[derive(Clone, Copy, Debug)]
pub struct BindingInfo {
    /// WGSL 变量名
    pub name: &'static str,
    /// bind group 组号
    pub group: u32,
    /// binding 槽位
    pub binding: u32,
    /// 资源类型
    pub kind: BindingKind,
    /// 元素数（标量/数组长度；纹理/采样器为 1）
    pub count: usize,
    /// 每项字节数（vec4=16）
    pub bytes_per_elem: usize,
    /// 默认值（f32 切片，按 count × bytes_per_elem/4 解释）；None 表示无默认
    pub default: Option<&'static [f32]>,
}

/// 全部绑定布局。对应 C 的 `stbvox_uniforms[]`。
///
/// group 0 = per-frame（相机 + 光照/雾 + 静态表 + 纹理）；
/// group 1 = per-mesh（transform）。
///
/// 默认值不由本表承载，改用下方 `*_default()` 访问器返回定长数组，
/// 调用方按 `&[[f32; 4]]` 扁平上传即可。
pub const BINDINGS: &[BindingInfo] = &[
    BindingInfo {
        name: "frame",
        group: 0,
        binding: 0,
        kind: BindingKind::Uniform,
        count: 5, // mat4x4 (4 vec4) + camera_pos (1 vec4)
        bytes_per_elem: 16,
        default: None,
    },
    BindingInfo {
        name: "ambient",
        group: 0,
        binding: 1,
        kind: BindingKind::Uniform,
        count: 4,
        bytes_per_elem: 16,
        default: None, // 由 ambient_default() 提供
    },
    BindingInfo {
        name: "normal_table",
        group: 0,
        binding: 2,
        kind: BindingKind::StorageRead,
        count: 32,
        bytes_per_elem: 16,
        default: None, // 由 normals_default() 提供
    },
    BindingInfo {
        name: "texgen",
        group: 0,
        binding: 3,
        kind: BindingKind::StorageRead,
        count: 64,
        bytes_per_elem: 16,
        default: None, // 由 texgen_default() 提供
    },
    BindingInfo {
        name: "color_table",
        group: 0,
        binding: 4,
        kind: BindingKind::StorageRead,
        count: 64,
        bytes_per_elem: 16,
        default: None, // 由 palette_default() 提供
    },
    BindingInfo {
        name: "texscale",
        group: 0,
        binding: 5,
        kind: BindingKind::StorageRead,
        count: 128,
        bytes_per_elem: 16,
        default: None, // 由 texscale_default() 提供
    },
    BindingInfo {
        name: "tex_array1",
        group: 0,
        binding: 6,
        kind: BindingKind::Texture2dArray,
        count: 1,
        bytes_per_elem: 0,
        default: None,
    },
    BindingInfo {
        name: "tex_array2",
        group: 0,
        binding: 7,
        kind: BindingKind::Texture2dArray,
        count: 1,
        bytes_per_elem: 0,
        default: None,
    },
    BindingInfo {
        name: "tex_sampler",
        group: 0,
        binding: 8,
        kind: BindingKind::Sampler,
        count: 1,
        bytes_per_elem: 0,
        default: None,
    },
    BindingInfo {
        name: "transform",
        group: 1,
        binding: 0,
        kind: BindingKind::Uniform,
        count: 3,
        bytes_per_elem: 16,
        default: None,
    },
];

/// 可选资源：单点光源（启用 [`crate::shader::LIGHTING_SIMPLE_WGSL`] 时需要）。
pub const LIGHT_SOURCE_BINDING: BindingInfo = BindingInfo {
    name: "light_source",
    group: 0,
    binding: 9,
    kind: BindingKind::Uniform,
    count: 2,
    bytes_per_elem: 16,
    default: None,
};

// ---------------------------------------------------------------------------
// 默认值访问器（vec3 升 vec4，w=0）
// ---------------------------------------------------------------------------

/// 环境光/雾默认值（4×vec4），直接引用 [`tables::DEFAULT_AMBIENT`]。
pub fn ambient_default() -> [[f32; 4]; 4] {
    tables::DEFAULT_AMBIENT
}

/// 法线表默认值（32×vec4，w=0）。vec3 → vec4 升维。
pub fn normals_default() -> [[f32; 4]; 32] {
    let mut out = [[0.0f32; 4]; 32];
    let mut i = 0;
    while i < 32 {
        out[i][0] = tables::NORMALS[i][0];
        out[i][1] = tables::NORMALS[i][1];
        out[i][2] = tables::NORMALS[i][2];
        i += 1;
    }
    out
}

/// texgen 表默认值（64×vec4，w=0）。前 32 项为 S，后 32 项为 T。
pub fn texgen_default() -> [[f32; 4]; 64] {
    let mut out = [[0.0f32; 4]; 64];
    let mut i = 0;
    while i < 32 {
        out[i][0] = tables::TEXGEN_S[i][0];
        out[i][1] = tables::TEXGEN_S[i][1];
        out[i][2] = tables::TEXGEN_S[i][2];
        out[32 + i][0] = tables::TEXGEN_T[i][0];
        out[32 + i][1] = tables::TEXGEN_T[i][1];
        out[32 + i][2] = tables::TEXGEN_T[i][2];
        i += 1;
    }
    out
}

/// 调色板默认值（64×vec4）。
pub fn palette_default() -> [[f32; 4]; 64] {
    tables::DEFAULT_PALETTE
}

/// 纹理缩放默认值（128×vec4）。
pub fn texscale_default() -> [[f32; 4]; 128] {
    tables::DEFAULT_TEXSCALE
}

/// transform 默认值（3×vec4：scale=(1,1,0.5)、translate=(0,0,0)、texcoord=(0,0,0)）。
pub fn transform_default() -> [[f32; 4]; 3] {
    [[1.0, 1.0, 0.5, 0.0], [0.0; 4], [0.0; 4]]
}

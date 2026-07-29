//! WGSL 着色器源码（字符串常量），翻译自 stb_voxel_render.h 内嵌的 GLSL。
//!
//! 本 crate 不编译这些字符串；上层 wgpu 渲染层直接 `create_shader_module`。
//! 单元测试用 naga 做语法解析与验证，保证导出即合法。
//!
//! ## Bind Group 布局（与 [`crate::uniforms`] 一致）
//!
//! | group | binding | 资源 | WGSL 声明 | 更新频率 |
//! |---|---|---|---|---|
//! | 0 | 0 | 帧 uniform（view_proj + camera_pos） | `var<uniform> frame: FrameUniforms` | 每帧 |
//! | 0 | 1 | 环境光/雾（4×vec4） | `var<uniform> ambient: AmbientUniforms` | 每帧/常量 |
//! | 0 | 2 | 法线表（32×vec4，w 未用） | `var<storage, read> normal_table` | 常量 |
//! | 0 | 3 | texgen 表（64×vec4） | `var<storage, read> texgen` | 常量 |
//! | 0 | 4 | 调色板（64×vec4） | `var<storage, read> color_table` | 常量 |
//! | 0 | 5 | 纹理缩放（128×vec4） | `var<storage, read> texscale` | 常量 |
//! | 0 | 6 | 纹理数组 #1 | `texture_2d_array<f32>` | 常量 |
//! | 0 | 7 | 纹理数组 #2 | `texture_2d_array<f32>` | 常量 |
//! | 0 | 8 | 采样器 | `sampler` | 常量 |
//! | 1 | 0 | mesh transform（3×vec4） | `var<uniform> transform: TransformUniforms` | 每 mesh |
//!
//! ## 可选特性片段
//!
//! [`LIGHTING_SIMPLE_WGSL`] 与 [`FOG_SMOOTHSTEP_WGSL`] 是两个可拼接片段。
//! 由于 WGSL 无预处理器，采用「文本拼接」方式：基础着色器在函数体内通过
//! `compute_lighting` / `compute_fog` 的前向声明调用；需要特性时，把对应片段
//! **追加到基础源码末尾**即可（WGSL 允许函数在使用后定义）。
//!
//! ## 顶点输入布局（对应 stb mode 0，32 字节/quad）
//!
//! `@location(0) attr_vertex: u32` + `@location(1) attr_face: u32`，
//! 顶点缓冲步长 8 字节；面字在 4 个顶点中重复交错，配合共享索引缓冲
//! （[`crate::encode::quad_index_buffer`]）以 triangle list 渲染。//!
//! ## edge clamp 修复（Phase 1.5 #7）
//!
//! stb 已知缺陷：纹理坐标由世界位置投影生成，落在整数边界（u/v == 1.0）时
//! wrap 采样会绕回到 0，面边缘出现一条错误采样。stb 的 `@TODO` 曾提议顶点
//! 着色器把 UV 向面中心偏移再取模，但 v0.89 从未实现（顶点 32bit 位布局已占满，
//! 无处存放偏移方向）。本 crate 采用**片元侧等价修复**，位布局不变：
//!
//! 1. 采样前对 UV 做 `fract`（stb 的 EDGE_CLAMP 宏路径）；
//! 2. 向面中心收缩一个 [`EDGE_CLAMP_EPSILON`]，把 [0,1) 映射到 [ε, 1-ε]，
//!    边界像素不再绕回纹理另一侧；
//! 3. 用 `textureSampleGrad` 显式传入**未 fract 坐标**的导数，
//!    避免 fract 在整数边界处导数跳变导致 mip 选级错误。
//!
//! 两个片元着色器（textured / alpha-only）的 texgen 段保持一致。
/// 顶点着色器（对应 C 的 `stbvox_vertex_program`，FACE_ATTRIBUTE 模式）。
pub const VERTEX_WGSL: &str = r#"
// 翻译自 stb_voxel_render.h 的 stbvox_vertex_program（mode 0 / FACE_ATTRIBUTE）

struct FrameUniforms {
    view_proj: mat4x4f,
    camera_pos: vec4f,  // .w 保留给任意调试用途
};

struct TransformUniforms {
    // [0] = mesh-to-object 缩放（z 恒为 0.5，半格精度）
    // [1] = mesh-to-object 平移（chunk 全局原点）
    // [2] = 纹理投影平移（全局坐标 mod 256，避免浮点精度问题）
    t: array<vec4f, 3>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(2) var<storage, read> normal_table: array<vec4f, 32>;
@group(1) @binding(0) var<uniform> transform: TransformUniforms;

struct VertexOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) @interpolate(flat) facedata: vec4u,
    @location(1) voxelspace_pos: vec3f,
    @location(2) vnormal: vec3f,
    @location(3) texlerp: f32,
    @location(4) amb_occ: f32,
};

@vertex
fn vs_main(
    @location(0) attr_vertex: u32,
    @location(1) attr_face: u32,
) -> VertexOutput {
    var out: VertexOutput;
    let facedata = unpack4xU8(attr_face);

    // 解包顶点字（与 Rust encode::VertexWord 位布局一致）
    let offset = vec3f(
        f32(attr_vertex & 127u),          // a[0..6]   x
        f32((attr_vertex >> 7u) & 127u),  // a[7..13]  y
        f32((attr_vertex >> 14u) & 511u), // a[14..22] z（半格）
    );
    out.amb_occ = f32((attr_vertex >> 23u) & 63u) / 63.0; // a[23..28]
    out.texlerp = f32(attr_vertex >> 29u) / 7.0;          // a[29..31]

    out.vnormal = normal_table[(facedata.w >> 2u) & 31u].xyz;
    out.voxelspace_pos = offset * transform.t[0].xyz;      // mesh-to-object scale
    let position = out.voxelspace_pos + transform.t[1].xyz; // mesh-to-object translate

    out.clip_pos = frame.view_proj * vec4f(position, 1.0);
    out.facedata = facedata;
    return out;
}
"#;

/// edge clamp 收缩量：fract 后 UV 向面中心收缩的距离（纹素的一小部分）。
///
/// [0,1) 映射到 [ε, 1-ε]，消除整数边界（u/v == 1.0 → 0.0）的 wrap 绕回。
/// 该常数必须与 [`FRAGMENT_WGSL_TEMPLATE`] / [`FRAGMENT_ALPHA_ONLY_WGSL`]
/// 中的同名 const 同步。
pub const EDGE_CLAMP_EPSILON: f32 = 1.0 / 512.0;

/// 片元着色器主体模板（对应 C 的 `stbvox_fragment_program`，textured 路径）。
///
/// 包含占位符 `{{LIGHTING_IMPL}}` 与 `{{FOG_IMPL}}`：
/// 用 [`DEFAULT_LIGHTING_WGSL`] / [`LIGHTING_SIMPLE_WGSL`] 和
/// [`DEFAULT_FOG_WGSL`] / [`FOG_SMOOTHSTEP_WGSL`] 文本替换后即为完整 WGSL。
/// 便捷函数 [`combine_fragment`] 完成该替换。
pub const FRAGMENT_WGSL_TEMPLATE: &str = r#"
// 翻译自 stb_voxel_render.h 的 stbvox_fragment_program（textured 路径）

struct FrameUniforms {
    view_proj: mat4x4f,
    camera_pos: vec4f,
};

struct TransformUniforms {
    t: array<vec4f, 3>,
};

struct AmbientUniforms {
    // [0].xyz 平行光方向（取反）；[1].rgb 平行光颜色；[2].rgb 恒定环境色；
    // [3].rgb 雾色；[3].a 最远雾距平方的倒数
    a: array<vec4f, 4>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> ambient: AmbientUniforms;
@group(0) @binding(3) var<storage, read> texgen: array<vec4f, 64>;
@group(0) @binding(4) var<storage, read> color_table: array<vec4f, 64>;
@group(0) @binding(5) var<storage, read> texscale: array<vec4f, 128>;
@group(0) @binding(6) var tex_array1: texture_2d_array<f32>;
@group(0) @binding(7) var tex_array2: texture_2d_array<f32>;
@group(0) @binding(8) var tex_sampler: sampler;
@group(1) @binding(0) var<uniform> transform: TransformUniforms;

// 可选特性钩子实现（由占位符替换注入；含额外声明的片段也在此注入，位于 fs_main 之前）
{{LIGHTING_IMPL}}

{{FOG_IMPL}}

// edge clamp 收缩量（与 Rust shader::EDGE_CLAMP_EPSILON 同步）
const EDGE_CLAMP_EPSILON: f32 = 0.001953125;

struct VertexOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) @interpolate(flat) facedata: vec4u,
    @location(1) voxelspace_pos: vec3f,
    @location(2) vnormal: vec3f,
    @location(3) texlerp: f32,
    @location(4) amb_occ: f32,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    var albedo: vec3f;

    // 解包面数据
    let tex1_id = in.facedata.x;
    let tex2_id = in.facedata.y;
    let color_id = in.facedata.z;
    let texprojid = in.facedata.w & 31u;

    let texgen_s = texgen[texprojid].xyz;
    let texgen_t = texgen[texprojid + 32u].xyz;
    let tex1_scale = texscale[tex1_id & 127u].x;
    var color = color_table[color_id & 63u];
    let tex2_props = texscale[tex2_id & 127u];

    let tex2_scale = tex2_props.y;
    let texblend_mode = tex2_props.z != 0.0;

    // 纹理坐标由世界位置投影生成（不存储在顶点中）
    let texturespace_pos = in.voxelspace_pos + transform.t[2].xyz;
    let texcoord = vec2f(dot(texturespace_pos, texgen_s), dot(texturespace_pos, texgen_t));
    let texcoord_1 = tex1_scale * texcoord;
    let texcoord_2 = tex2_scale * texcoord;

    // edge clamp 修复（#7）：fract 后向面中心收缩 ε，消除整数边界 wrap 绕回；
    // 显式传未 fract 坐标导数，避免 fract 边界处 mip 选级错误。
    let uv1 = fract(texcoord_1) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);
    let uv2 = fract(texcoord_2) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);

    var tex1 = textureSampleGrad(tex_array1, tex_sampler, uv1, i32(tex1_id), dpdx(texcoord_1), dpdy(texcoord_1));
    var tex2 = textureSampleGrad(tex_array2, tex_sampler, uv2, i32(tex2_id), dpdx(texcoord_2), dpdy(texcoord_2));

    let emissive = color.a > 1.0;
    color.a = min(color.a, 1.0);

    // 调色板染色
    if (color_id & 64u) != 0u { tex1 = tex1 * color; }
    var fragment_alpha = tex1.a;
    if (color_id & 128u) != 0u { tex2 = tex2 * color; }
    tex2.a = tex2.a * in.texlerp;

    if texblend_mode {
        // multiply 模式（细节纹理）：额外 ×2.0，均值 0.5 的细节图可保持亮度
        albedo = tex1.rgb * mix(vec3f(1.0, 1.0, 1.0), 2.0 * tex2.rgb, tex2.a);
    } else {
        // alpha 合成模式（贴花）
        albedo = mix(tex1.rgb, tex2.rgb, tex2.a);
        fragment_alpha = tex1.a * (1.0 - tex2.a) + tex2.a;
    }

    let normal = in.vnormal;
    var ambient_color = dot(normal, ambient.a[0].xyz) * ambient.a[1].xyz + ambient.a[2].xyz;
    ambient_color = clamp(ambient_color, vec3f(0.0), vec3f(1.0));
    ambient_color = ambient_color * in.amb_occ;

    var lit_color: vec3f;
    if !emissive {
        lit_color = compute_lighting(in.voxelspace_pos + transform.t[1].xyz, normal, albedo, ambient_color);
    } else {
        lit_color = albedo;
    }

    let dist = in.voxelspace_pos + (transform.t[1].xyz - frame.camera_pos.xyz);
    lit_color = compute_fog(lit_color, dist, fragment_alpha);

    return vec4f(lit_color, fragment_alpha);
}
"#;

/// alpha-only 片元着色器（对应 C 的 `stbvox_fragment_program_alpha_only`）。
/// 用于深度预渲染 pass 的 alpha 测试。
pub const FRAGMENT_ALPHA_ONLY_WGSL: &str = r#"
// 翻译自 stb_voxel_render.h 的 stbvox_fragment_program_alpha_only

struct TransformUniforms {
    t: array<vec4f, 3>,
};

@group(0) @binding(3) var<storage, read> texgen: array<vec4f, 64>;
@group(0) @binding(4) var<storage, read> color_table: array<vec4f, 64>;
@group(0) @binding(5) var<storage, read> texscale: array<vec4f, 128>;
@group(0) @binding(6) var tex_array1: texture_2d_array<f32>;
@group(0) @binding(7) var tex_array2: texture_2d_array<f32>;
@group(0) @binding(8) var tex_sampler: sampler;
@group(1) @binding(0) var<uniform> transform: TransformUniforms;

// edge clamp 收缩量（与 Rust shader::EDGE_CLAMP_EPSILON 同步）
const EDGE_CLAMP_EPSILON: f32 = 0.001953125;

struct VertexOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) @interpolate(flat) facedata: vec4u,
    @location(1) voxelspace_pos: vec3f,
    @location(3) texlerp: f32,
};

@fragment
fn fs_alpha_only(in: VertexOutput) -> @location(0) vec4f {
    let tex1_id = in.facedata.x;
    let tex2_id = in.facedata.y;
    let color_id = in.facedata.z;
    let texprojid = in.facedata.w & 31u;

    let texgen_s = texgen[texprojid].xyz;
    let texgen_t = texgen[texprojid + 32u].xyz;
    let tex1_scale = texscale[tex1_id & 127u].x;
    var color = color_table[color_id & 63u];
    let tex2_props = texscale[tex2_id & 127u];

    let tex2_scale = tex2_props.y;
    let texblend_mode = (tex2_props.z != 0.0) && ((in.facedata.w & 128u) != 0u);
    color.a = min(color.a, 1.0);

    let texturespace_pos = in.voxelspace_pos + transform.t[2].xyz;
    let texcoord = vec2f(dot(texturespace_pos, texgen_s), dot(texturespace_pos, texgen_t));
    let texcoord_1 = tex1_scale * texcoord;
    let texcoord_2 = tex2_scale * texcoord;

    // edge clamp 修复（#7）：与 FRAGMENT_WGSL_TEMPLATE 保持一致
    let uv1 = fract(texcoord_1) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);
    let uv2 = fract(texcoord_2) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);

    var tex1 = textureSampleGrad(tex_array1, tex_sampler, uv1, i32(tex1_id), dpdx(texcoord_1), dpdy(texcoord_1));
    if (color_id & 64u) != 0u { tex1.a = tex1.a * color.a; }
    var fragment_alpha = tex1.a;

    if !texblend_mode {
        var tex2 = textureSampleGrad(tex_array2, tex_sampler, uv2, i32(tex2_id), dpdx(texcoord_2), dpdy(texcoord_2));
        tex2.a = tex2.a * in.texlerp;
        if (color_id & 128u) != 0u { tex2 = tex2 * color.a; }
        fragment_alpha = tex1.a * (1.0 - tex2.a) + tex2.a;
    }

    return vec4f(0.0, 0.0, 0.0, fragment_alpha);
}
"#;

// ---------------------------------------------------------------------------
// 可拼接特性片段（追加到 FRAGMENT_WGSL 末尾即可启用）
// ---------------------------------------------------------------------------

/// 默认光照实现：无点光源，仅半兰伯特环境光 × AO。
/// 用于替换 [`FRAGMENT_WGSL_TEMPLATE`] 中的 `{{LIGHTING_IMPL}}`。
pub const DEFAULT_LIGHTING_WGSL: &str = r#"
// 默认光照：仅环境光（对应 C 中未定义 CONFIG_LIGHTING* 时的行为）
fn compute_lighting(pos: vec3f, norm: vec3f, albedo: vec3f, ambient: vec3f) -> vec3f {
    return albedo * ambient;
}
"#;

/// 单点光源光照（对应 C 的 `STBVOX_CONFIG_LIGHTING_SIMPLE`）。
///
/// **必须在基础模板之前使用**（WGSL 声明顺序：struct → 全局 var → 函数）。
/// 便捷函数 [`combine_fragment`] 已按正确顺序组装。
/// 需要在 group 0 binding 9 绑定 `light_source` uniform（[0]=位置，[1]=颜色）。
pub const LIGHTING_SIMPLE_WGSL: &str = r#"
// 单点光源光照（对应 C 的 STBVOX_CONFIG_LIGHTING_SIMPLE）
// 使用前提：group 0 binding 9 绑定 light_source uniform
struct LightSourceUniforms {
    // [0].xyz = 光源位置；[1].rgb = 光源颜色
    ls: array<vec4f, 2>,
};
@group(0) @binding(9) var<uniform> light_source: LightSourceUniforms;

fn compute_lighting(pos: vec3f, norm: vec3f, albedo: vec3f, ambient: vec3f) -> vec3f {
    let light_dir = light_source.ls[0].xyz - pos;
    let lambert = dot(light_dir, norm) / dot(light_dir, light_dir);
    let diffuse = clamp(light_source.ls[1].rgb * clamp(lambert, 0.0, 1.0), vec3f(0.0), vec3f(1.0));
    return (diffuse + ambient) * albedo;
}
"#;

/// 默认雾实现：无雾。用于替换 [`FRAGMENT_WGSL_TEMPLATE`] 中的 `{{FOG_IMPL}}`。
pub const DEFAULT_FOG_WGSL: &str = r#"
// 默认雾：无雾（对应 C 中未定义 CONFIG_FOG* 时的行为）
fn compute_fog(color: vec3f, relative_pos: vec3f, fragment_alpha: f32) -> vec3f {
    return color;
}
"#;

/// smoothstep 雾（对应 C 的 `STBVOX_CONFIG_FOG_SMOOTHSTEP`）。
/// 雾参数读取 `ambient.a[3]`（rgb=雾色，a=雾距平方倒数），无需额外 binding。
pub const FOG_SMOOTHSTEP_WGSL: &str = r#"
// smoothstep 雾（对应 C 的 STBVOX_CONFIG_FOG_SMOOTHSTEP）
fn compute_fog(color: vec3f, relative_pos: vec3f, fragment_alpha: f32) -> vec3f {
    var f = dot(relative_pos, relative_pos) * ambient.a[3].w;
    f = clamp(f, 0.0, 1.0);
    f = 3.0 * f * f - 2.0 * f * f * f; // smoothstep
    return mix(color, ambient.a[3].rgb, f);
}
"#;

/// 组合完整片元着色器源码。
///
/// 把 [`FRAGMENT_WGSL_TEMPLATE`] 中的 `{{LIGHTING_IMPL}}` / `{{FOG_IMPL}}`
/// 占位符分别替换为传入的实现。占位符位于模板声明区（`VertexOutput` 之后、
/// `fs_main` 之前），因此 `LIGHTING_SIMPLE_WGSL` 这类含额外 struct/var 声明的
/// 片段插入后即满足 WGSL "声明先于使用" 的要求。
pub fn combine_fragment(lighting: &str, fog: &str) -> String {
    FRAGMENT_WGSL_TEMPLATE
        .replace("{{LIGHTING_IMPL}}", lighting)
        .replace("{{FOG_IMPL}}", fog)
}

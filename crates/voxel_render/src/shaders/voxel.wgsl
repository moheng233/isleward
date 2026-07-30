// ============================================================================
// voxel_render 体素着色器（单文件，编译时 include_str! 嵌入）
//
// 翻译自 stb_voxel_render.h v0.89 内嵌 GLSL：
//   - vs_main            对应 stbvox_vertex_program（mode 0 / FACE_ATTRIBUTE）
//   - fs_main            对应 stbvox_fragment_program（textured 路径）
//   - fs_alpha_only      对应 stbvox_fragment_program_alpha_only（深度预渲染 alpha 测试）
//
// 固定启用特性：
//   - lighting_simple  单点光源光照（对应 C 的 STBVOX_CONFIG_LIGHTING_SIMPLE）
//   - fog_smoothstep   smoothstep 雾（对应 C 的 STBVOX_CONFIG_FOG_SMOOTHSTEP）
//   - merged_table     三静态表合并为单 storage（规避 storage 数受限后端，如 ggez=2）：
//                      table[0..64]=texgen、[64..128]=color_table、[128..256]=texscale
//
// 顶点着色器 vs_main 与两个片元入口共存于同一模块，上层按 entry_point 分别建管线。
// alpha-only 与 fs_main 共存：VertexOutput 带全字段，fs_alpha_only 忽略法线/AO，
// 只做 alpha 测试所需的 texgen 采样。
//
// MSAA 适配：片元采样用 textureSample 隐式梯度（MSAA 下良定义），
// 不用显式梯度采样 / 屏幕空间导数原语（MSAA 下跨采样边界导数不连续）。
// ============================================================================

// ----------------------------------------------------------------------------
// 公共 uniform / 资源声明
// ----------------------------------------------------------------------------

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

struct AmbientUniforms {
    // [0].xyz 平行光方向（取反）；[1].rgb 平行光颜色；[2].rgb 恒定环境色；
    // [3].rgb 雾色；[3].a 最远雾距平方的倒数
    a: array<vec4f, 4>,
};

// 单点光源（lighting_simple）：[0].xyz = 光源位置；[1].rgb = 光源颜色
struct LightSourceUniforms {
    ls: array<vec4f, 2>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> ambient: AmbientUniforms;
@group(0) @binding(2) var<storage, read> normal_table: array<vec4f, 32>;
// merged_table：三表合并为单 storage（[0..64]=texgen、[64..128]=color_table、[128..256]=texscale）
@group(0) @binding(3) var<storage, read> table: array<vec4f, 256>;
@group(0) @binding(6) var tex_array1: texture_2d_array<f32>;
@group(0) @binding(7) var tex_array2: texture_2d_array<f32>;
@group(0) @binding(8) var tex_sampler: sampler;
@group(0) @binding(9) var<uniform> light_source: LightSourceUniforms;
@group(1) @binding(0) var<uniform> transform: TransformUniforms;

// ----------------------------------------------------------------------------
// 顶点着色器公共 varying
// ----------------------------------------------------------------------------

struct VertexOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) @interpolate(flat) facedata: vec4u,
    @location(1) voxelspace_pos: vec3f,
    @location(2) vnormal: vec3f,
    @location(3) texlerp: f32,
    @location(4) amb_occ: f32,
};

// ----------------------------------------------------------------------------
// 顶点着色器（两入口共用）
// ----------------------------------------------------------------------------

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

// edge clamp 收缩量（与 Rust shader::EDGE_CLAMP_EPSILON 同步）
const EDGE_CLAMP_EPSILON: f32 = 0.001953125;

// ----------------------------------------------------------------------------
// 光照：单点光源（lighting_simple），声明先于 fs_main 使用
// ----------------------------------------------------------------------------

fn compute_lighting(pos: vec3f, norm: vec3f, albedo: vec3f, ambient: vec3f) -> vec3f {
    let light_dir = light_source.ls[0].xyz - pos;
    let lambert = dot(light_dir, norm) / dot(light_dir, light_dir);
    let diffuse = clamp(light_source.ls[1].rgb * clamp(lambert, 0.0, 1.0), vec3f(0.0), vec3f(1.0));
    return (diffuse + ambient) * albedo;
}

// ----------------------------------------------------------------------------
// 雾：smoothstep（fog_smoothstep），参数读 ambient.a[3]
// ----------------------------------------------------------------------------

fn compute_fog(color: vec3f, relative_pos: vec3f, fragment_alpha: f32) -> vec3f {
    var f = dot(relative_pos, relative_pos) * ambient.a[3].w;
    f = clamp(f, 0.0, 1.0);
    f = 3.0 * f * f - 2.0 * f * f * f; // smoothstep
    return mix(color, ambient.a[3].rgb, f);
}

// ----------------------------------------------------------------------------
// 片元主体：textured 路径（merged_table：三表查 table，texgen 偏移 0、
// color_table 偏移 64、texscale 偏移 128）
// ----------------------------------------------------------------------------

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    var albedo: vec3f;

    // 解包面数据
    let tex1_id = in.facedata.x;
    let tex2_id = in.facedata.y;
    let color_id = in.facedata.z;
    let texprojid = in.facedata.w & 31u;

    let texgen_s = table[texprojid].xyz;
    let texgen_t = table[texprojid + 32u].xyz;
    let tex1_scale = table[128u + (tex1_id & 127u)].x;
    var color = table[64u + (color_id & 63u)];
    let tex2_props = table[128u + (tex2_id & 127u)];

    let tex2_scale = tex2_props.y;
    let texblend_mode = tex2_props.z != 0.0;

    // 纹理坐标由世界位置投影生成（不存储在顶点中）
    let texturespace_pos = in.voxelspace_pos + transform.t[2].xyz;
    let texcoord = vec2f(dot(texturespace_pos, texgen_s), dot(texturespace_pos, texgen_t));
    let texcoord_1 = tex1_scale * texcoord;
    let texcoord_2 = tex2_scale * texcoord;

    // edge clamp 修复（#7）：fract 后向面中心收缩 ε，消除整数边界 wrap 绕回。
    // MSAA 适配：改用 textureSample 隐式梯度（MSAA 下良定义），不再显式传屏幕空间导数。
    let uv1 = fract(texcoord_1) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);
    let uv2 = fract(texcoord_2) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);

    var tex1 = textureSample(tex_array1, tex_sampler, uv1, i32(tex1_id));
    var tex2 = textureSample(tex_array2, tex_sampler, uv2, i32(tex2_id));

    // 镂空贴图 alpha 测试：tex1 近乎全透明的纹素直接丢弃，
    // 使 crossed_pair 植物/树叶等的透明孔真正镂空（不透明管线 alpha 被忽略，必须 discard）。
    // 阈值 0.5 兼顾三线性过滤的边缘过渡；dirt/stone 等不透明纹素不受影响。
    if tex1.a == 0 {
        discard;
    }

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

// ----------------------------------------------------------------------------
// 片元主体：alpha-only 路径（深度预渲染 pass 的 alpha 测试）
// 不算光照/雾/染色，只输出 alpha（RGB 恒 0）。与 fs_main 共存，忽略 vnormal/amb_occ。
// ----------------------------------------------------------------------------

@fragment
fn fs_alpha_only(in: VertexOutput) -> @location(0) vec4f {
    let tex1_id = in.facedata.x;
    let tex2_id = in.facedata.y;
    let color_id = in.facedata.z;
    let texprojid = in.facedata.w & 31u;

    let texgen_s = table[texprojid].xyz;
    let texgen_t = table[texprojid + 32u].xyz;
    let tex1_scale = table[128u + (tex1_id & 127u)].x;
    var color = table[64u + (color_id & 63u)];
    let tex2_props = table[128u + (tex2_id & 127u)];

    let tex2_scale = tex2_props.y;
    let texblend_mode = (tex2_props.z != 0.0) && ((in.facedata.w & 128u) != 0u);
    color.a = min(color.a, 1.0);

    let texturespace_pos = in.voxelspace_pos + transform.t[2].xyz;
    let texcoord = vec2f(dot(texturespace_pos, texgen_s), dot(texturespace_pos, texgen_t));
    let texcoord_1 = tex1_scale * texcoord;
    let texcoord_2 = tex2_scale * texcoord;

    // edge clamp 修复（#7）：与 textured 路径保持一致；textureSample 隐式梯度（MSAA 安全）
    let uv1 = fract(texcoord_1) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);
    let uv2 = fract(texcoord_2) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON) + vec2f(EDGE_CLAMP_EPSILON);

    var tex1 = textureSample(tex_array1, tex_sampler, uv1, i32(tex1_id));
    if (color_id & 64u) != 0u { tex1.a = tex1.a * color.a; }
    var fragment_alpha = tex1.a;

    if !texblend_mode {
        var tex2 = textureSample(tex_array2, tex_sampler, uv2, i32(tex2_id));
        tex2.a = tex2.a * in.texlerp;
        if (color_id & 128u) != 0u { tex2 = tex2 * color.a; }
        fragment_alpha = tex1.a * (1.0 - tex2.a) + tex2.a;
    }

    return vec4f(0.0, 0.0, 0.0, fragment_alpha);
}

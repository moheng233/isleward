// ============================================================================
// template_mesh.wgsl —— Phase E：模板三角形 → GBuffer 三附件
//
// 消费 Phase B 预展开的模板网格（GpuTemplateVertex，36B/顶点，见 gpu/abi.rs）
// 与规范合并键表（GpuMergeKey，16B/键，见 gpu/entity_buffers.rs）：
//   - 顶点缓冲（槽 0，Vertex 步进）直接读 position/normal/uv/material；
//   - 顶点 material 是 **key 表下标**（MergeKeyId 低 8 位），VS 经 key_table
//     查真实材质号（与 rect_pull.wgsl 同构——Phase B 固定键空间契约：测试
//     key 表 id == 材质号，真实场景也经 key 表对齐 rect 路径）。
//
// 绑定布局（group 0，与 rect_pull.wgsl 的 frame/key_table 槽位约定一致）：
//   binding 0  var<uniform> frame            帧 uniform（沿用，80B）
//   binding 1  var<storage, read> key_table  合并键表序列（16B/键）
//
// GBuffer 三附件（与 rect_pull.wgsl 同构）：
//   @location(0) albedo = 材质哈希色.rgb + material/255.a
//   @location(1) normal = 世界法线.xyz + 0
//   @location(2) aux    = fract(切向投影 UV).xy + (0, 1)
//
// 无 discard/valid 防御：模板几何由 CPU 预展开保证非退化（build_template_mesh
// 逐三角形过滤，SHAPE_TEMPLATES 构建期已剔除零面积三角形），不消费
// rect_pull.wgsl 的 64 位记录位段（本模块无 rects binding）。
// ============================================================================

// ----------------------------------------------------------------------------
// 资源声明
// ----------------------------------------------------------------------------

// 帧 uniform：与 voxel.wgsl / rect_pull.wgsl 的 FrameUniforms 布局一致
// （mat4x4 80B 对齐，列主序）。
struct FrameUniforms {
    view_proj: mat4x4f,
    camera_pos: vec4f, // .w 保留给任意调试用途
    local_to_world: mat4x4f,
};

// GPU 合并键（GpuMergeKey）：16B/键，打包见 gpu/entity_buffers.rs。
struct GpuMergeKey {
    // bit7:0 material、bit15:8 render_class、bit23:16 family_variant、bit31:24 uv_mode
    packed_low: u32,
    uv_flags: u32,
    geometry_flags: u32,
    sample_flags: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> key_table: array<GpuMergeKey>;

// ----------------------------------------------------------------------------
// 工具函数
// ----------------------------------------------------------------------------

// 材质号 → 确定性颜色（黄金比例哈希；headless 读回断言用，与 rect_pull.wgsl
// 同式，u32 乘法 wrapping 语义）。
fn hash_color(material: u32) -> vec3f {
    let h = material * 2654435761u;
    let r = f32(h & 0xFFu) / 255.0;
    let g = f32((h >> 8u) & 0xFFu) / 255.0;
    let b = f32((h >> 16u) & 0xFFu) / 255.0;
    return vec3f(r, g, b);
}

// ----------------------------------------------------------------------------
// 顶点 / 片元入口
// ----------------------------------------------------------------------------

struct VsOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) normal: vec3f, // 世界法线（三顶点常数，插值不改变）
    @location(1) uv: vec2f,     // 切向投影 UV
    @location(2) material: f32, // 真实材质号（0..255，f32 精确整数）
};

struct GBufferOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
    @location(2) aux: vec4f,
};

@vertex
fn vs_main(
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) material: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = frame.view_proj * frame.local_to_world * vec4f(position, 1.0);
    out.normal = normalize((frame.local_to_world * vec4f(normal, 0.0)).xyz);
    out.uv = uv;
    // 顶点 material 是 key 表下标；查表得真实材质号（packed_low 低 8 位）。
    out.material = f32(key_table[material].packed_low & 0xFFu);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> GBufferOut {
    // material 为同一三角形三顶点一致的常数插值，f32 可精确表示 0..255 整数。
    let material = u32(in.material);
    var out: GBufferOut;
    out.albedo = vec4f(hash_color(material), in.material / 255.0);
    out.normal = vec4f(in.normal, 0.0);
    out.aux = vec4f(fract(in.uv), 0.0, 1.0);
    return out;
}

// ----------------------------------------------------------------------------
// 线框调试入口（TemplateDrawPipeline::wireframe）
// ----------------------------------------------------------------------------

// 模板三角形线框：`PolygonMode::Line` + `cull_mode: None` 下仅光栅化边像素，
// 所有三角形边（含半格对角线）全保留。附件 A 输出固定亮品红（与 draw_rect
// 矩形线框的亮黄区分），附件 B/C 写占位零。线框管线 `depth_write_enabled:
// false` + `depth_compare: Greater` 叠加在填充 pass 之上（带正 depth bias，
// 见 draw_template.rs：同一几何的边像素深度略增，不被严格 Greater 淘汰）。
// VsOut 的 normal/uv 插值数据本入口不消费（调试纯色输出）。
@fragment
fn fs_wireframe(in: VsOut) -> GBufferOut {
    var out: GBufferOut;
    out.albedo = vec4f(1.0, 0.0, 1.0, 1.0);
    out.normal = vec4f(0.0);
    out.aux = vec4f(0.0);
    return out;
}

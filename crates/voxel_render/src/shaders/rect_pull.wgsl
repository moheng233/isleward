// ============================================================================
// rect_pull.wgsl —— Phase D 切片 D1：矩形 Vertex Pulling → GBuffer 三附件
//
// 直接消费 voxel::surface_ir 的 64 位矩形记录（RecordWords，8B/条）与规范
// 合并键表（GpuMergeKey，16B/条），**无顶点缓冲**：
//   - @builtin(vertex_index)   0..5，每矩形两个三角形（6 顶点）
//   - @builtin(instance_index) 经 visible_ids 重映射定位矩形
//     （Phase F 遗留缺口①修复）：第 i 个绘制实例消费
//     rects[visible_ids[i]]——indirect 路径（draw_indirect 消费 cull 产出的
//     DrawIndirectArgs）可见集合不必是连续前缀，被剔除矩形不会错位。
//     兼容 direct 路径仍可传恒等列表；共享几何页由 vs_direct 直接索引。
//
// 绑定布局（group 0，与既有 voxel.wgsl 的 group 0 槽位约定兼容）：
//   binding 0  var<uniform> frame            帧 uniform（沿用，80B）
//   binding 1  var<storage, read> rects      矩形记录序列（8B/条）
//   binding 2  var<storage, read> key_table  合并键表序列（16B/条）
//   binding 3  var<storage, read> visible_ids 实例→矩形下标重映射表（4B/条）
//
// GBuffer 三附件（Phase D 无延迟光照，片元做程序化 albedo）：
//   @location(0) albedo = 材质哈希色.rgb + material/255.a
//   @location(1) normal = 世界法线.xyz + 0
//   @location(2) aux    = fract(平面内局部 UV).xy + (0, 1)
//
// 位段解码与族参数表与 voxel::surface_ir 权威实现（codec.rs / family.rs）
// 同步；任何位段/族参数的改动必须先核对那两处。
// ============================================================================

// ----------------------------------------------------------------------------
// 资源声明
// ----------------------------------------------------------------------------

// 帧 uniform：与 voxel.wgsl 的 FrameUniforms 布局一致（mat4x4 80B 对齐）。
struct FrameUniforms {
    view_proj: mat4x4f,
    camera_pos: vec4f, // .w 保留给任意调试用途
    local_to_world: mat4x4f,
};

// 64 位表面记录（voxel::surface_ir::RecordWords）：8B POD，小端，位段 LSB 偏移。
struct RecordWords {
    lo: u32,
    hi: u32,
};

// GPU 合并键（GpuMergeKey）：16B/条，打包见 gpu/entity_buffers.rs。
struct GpuMergeKey {
    // bit7:0 material、bit15:8 render_class、bit23:16 family_variant、bit31:24 uv_mode
    packed_low: u32,
    uv_flags: u32,
    geometry_flags: u32,
    sample_flags: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> rects: array<RecordWords>;
@group(0) @binding(2) var<storage, read> key_table: array<GpuMergeKey>;
// 实例→矩形下标重映射表：`rects[visible_ids[instance_index]]`。length 须 ≥
// 实际绘制实例数（indirect 路径 = indirect_args.instance_count ≤ 容量；
// direct 路径 = rect_count，恒等列表）。
@group(0) @binding(3) var<storage, read> visible_ids: array<u32>;

// ----------------------------------------------------------------------------
// 族参数表（14 族，与 family.rs FAMILY_MAPPINGS 同步）
// ----------------------------------------------------------------------------

// 每项打包为 vec4u：
//   .x  bit0-1 normal_axis、bit2-3 u_axis、bit4-5 v_axis、bit6 is_pos
//   .y  layer_bias（u32 位模式；轴向族 = 0，有符号偏置经 bitcast<i32> 解释）
//   .z  corner 绕序翻转标志（1 = 选 CORNERS_NEG，0 = 选 CORNERS_POS）
//   .w 保留（0）
//
// 轴向 6 族（family.rs 权威）：
//   family   normal   u_axis  v_axis  is_pos   .x 打包值   .z flip
//   0 NegX   -X (0)   Y (1)   Z (2)   0        36  = 0 | 1<<2 | 2<<4      0
//   1 PosX   +X (0)   Y (1)   Z (2)   1        100 = 36 | 1<<6            1
//   2 NegY   -Y (1)   X (0)   Z (2)   0        33  = 1 | 0 | 2<<4         1
//   3 PosY   +Y (1)   X (0)   Z (2)   1        97  = 33 | 1<<6            0
//   4 NegZ   -Z (2)   X (0)   Y (1)   0        18  = 2 | 0 | 1<<4         0
//   5 PosZ   +Z (2)   X (0)   Y (1)   1        82  = 18 | 1<<6            1
//
// `.z` flip 的取值由逐族 NDC 手算裁决（Phase D 切片 D3，front_face=Cw +
// cull_mode=Back）：六族从法线侧看必须为 NDC 顺时针（正面）。对每族把
// CORNERS_POS 首三角的三顶点经「法线方向垂直注视 + 正交投影」推到 NDC，
// 算 2D 叉积：cross2d < 0 为 CW。实测基线见 draw_rect.rs 六族测试；
// flip=1 的族 {1,2,5}（PosX/NegY/PosZ，POS 表原序为 CCW）经 CORNERS_NEG
// 翻转后为 CW；{0,3,4}（NegX/PosY/NegZ）POS 表原序即为 CW 不翻转。
//
// 斜面 6..13 为占位（Phase 1 续期由模板几何决定精确参数），与 family.rs
// 占位一致：normal=Z、u=X、v=Y、is_pos=0、flip=0。
const FAMILY_PARAMS: array<vec4u, 14> = array<vec4u, 14>(
    vec4u(36u, 0u, 0u, 0u),   // 0  NegX  POS 原序 CW
    vec4u(100u, 0u, 1u, 0u),  // 1  PosX  POS→NEG 翻转
    vec4u(33u, 0u, 1u, 0u),   // 2  NegY  POS→NEG 翻转
    vec4u(97u, 0u, 0u, 0u),   // 3  PosY  POS 原序 CW
    vec4u(18u, 0u, 0u, 0u),   // 4  NegZ  POS 原序 CW
    vec4u(82u, 0u, 1u, 0u),   // 5  PosZ  POS→NEG 翻转
    vec4u(18u, 0u, 0u, 0u),   // 6  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 7  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 8  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 9  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 10 斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 11 斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 12 斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 13 斜面占位
);

// 每顶点 {u 乘子, v 乘子}，vi 0..5：
//   tri1 = (O, O+U, O+U+V)、tri2 = (O, O+U+V, O+V)
// `flip`（FAMILY_PARAMS.z）== 0 用 CORNERS_POS（负方向族原序即为正面）；
// == 1 用 CORNERS_NEG（正方向族交换每三角形后两顶点翻转绕序），保证六族
// 从法线侧看均为 NDC 顺时针（front_face=Cw 正面）。
const CORNERS_POS: array<vec2u, 6> = array<vec2u, 6>(
    vec2u(0u, 0u), // O
    vec2u(1u, 0u), // O+U
    vec2u(1u, 1u), // O+U+V
    vec2u(0u, 0u), // O
    vec2u(1u, 1u), // O+U+V
    vec2u(0u, 1u), // O+V
);
const CORNERS_NEG: array<vec2u, 6> = array<vec2u, 6>(
    vec2u(0u, 0u), // O
    vec2u(0u, 1u), // O+V
    vec2u(1u, 1u), // O+U+V
    vec2u(0u, 0u), // O
    vec2u(1u, 1u), // O+U+V
    vec2u(1u, 0u), // O+U
);

// ----------------------------------------------------------------------------
// 工具函数
// ----------------------------------------------------------------------------

// 轴单位向量：0=X、1=Y、2=Z（与 voxel consts AXIS_X/AXIS_Y/AXIS_Z 一致）。
fn axis_vec(axis: u32) -> vec3f {
    var v = vec3f(0.0, 0.0, 0.0);
    if axis == 0u {
        v = vec3f(1.0, 0.0, 0.0);
    } else if axis == 1u {
        v = vec3f(0.0, 1.0, 0.0);
    } else {
        v = vec3f(0.0, 0.0, 1.0);
    }
    return v;
}

// 材质号 → 确定性颜色（黄金比例哈希；headless 读回断言用）。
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
    @location(0) normal: vec4f,   // .xyz = 世界法线；.w 保留
    @location(1) local_uv: vec4f, // .xy = 平面内局部 UV；.z = layer；.w 保留
    @location(2) material: f32,   // material（0..255，f32 精确整数）
    @location(3) valid: f32,      // 1 = 有效；0 = 退化（斜面族 / 保留位污染）
};

struct GBufferOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
    @location(2) aux: vec4f,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> VsOut {
    return rect_vertex(vi, visible_ids[ii]);
}

@vertex
fn vs_direct(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> VsOut {
    return rect_vertex(vi, ii);
}

fn rect_vertex(vi: u32, rect_index: u32) -> VsOut {
    var out: VsOut;
    out.normal = vec4f(0.0, 0.0, 0.0, 0.0);
    out.local_uv = vec4f(0.0, 0.0, 0.0, 0.0);
    out.material = 0.0;

    let rec = rects[rect_index];

    // --- 位段解码（LSB 偏移，codec.rs 权威） ---
    let family = rec.lo & 0xFu;
    let layer_code = (rec.lo >> 4u) & 0x3FFu;
    let row = (rec.lo >> 14u) & 0xFFu;
    let start = (rec.lo >> 22u) & 0xFFu;
    // width_minus_one 跨字：lo bit30-31 | hi bit0-5
    let wm1 = ((rec.lo >> 30u) & 0x3u) | ((rec.hi & 0x3Fu) << 2u);
    let hm1 = (rec.hi >> 6u) & 0xFFu;
    let key_id = (rec.hi >> 14u) & 0xFFFFu;
    let reserved = (rec.hi >> 30u) & 0x3u;

    // --- 防御：斜面族（>5）与保留位污染 → 退化顶点（片元 discard 双保险） ---
    if family > 5u || reserved != 0u {
        out.clip_pos = vec4f(0.0, 0.0, 0.0, 0.0); // w=0，裁剪/光栅化外
        out.valid = 0.0;
        return out;
    }

    let param = FAMILY_PARAMS[family];
    let packed = param.x;
    let normal_axis = packed & 0x3u;
    let u_axis = (packed >> 2u) & 0x3u;
    let v_axis = (packed >> 4u) & 0x3u;
    let is_pos = (packed >> 6u) & 0x1u;
    // 绕序裁决（front_face=Cw）：flip=0 的族 {0,3,4}（NegX/PosY/NegZ，POS
    // 原序即为 CW 正面）；flip=1 的族 {1,2,5}（PosX/NegY/PosZ）选 CORNERS_NEG
    // 翻转。保证六族从法线侧看均为 NDC 顺时针正面。注意 flip 与正负方向
    // 并非一一对应（族 2 NegY 为负方向却 flip=1、族 3 PosY 为正方向却
    // flip=0），取值只认逐族 NDC 手算裁决，不得按正负方向推断。
    let flip = param.z == 1u;

    // 层 = layer_code + layer_bias（轴向族 bias = 0）。
    let layer = i32(layer_code) + bitcast<i32>(param.y);
    let u0 = i32(start);
    let v0 = i32(row);
    let width = i32(wm1) + 1;
    let height = i32(hm1) + 1;

    // --- 区域局部四角重建 ---
    // 原点 O[normal_axis] = layer、O[u_axis] = u0、O[v_axis] = v0；
    // U 沿 u_axis 长 width、V 沿 v_axis 长 height。
    let corner = select(CORNERS_POS[vi], CORNERS_NEG[vi], flip);
    let pos = axis_vec(normal_axis) * f32(layer)
        + axis_vec(u_axis) * f32(u0 + i32(corner.x) * width)
        + axis_vec(v_axis) * f32(v0 + i32(corner.y) * height);

    let normal_sign = select(-1.0, 1.0, is_pos == 1u);

    out.clip_pos = frame.view_proj * frame.local_to_world * vec4f(pos, 1.0);
    out.normal = vec4f(normalize((frame.local_to_world * vec4f(axis_vec(normal_axis) * normal_sign, 0.0)).xyz), 0.0);
    out.local_uv = vec4f(
        f32(u0) + f32(corner.x) * f32(width),
        f32(v0) + f32(corner.y) * f32(height),
        f32(layer),
        0.0,
    );
    out.material = f32(key_table[key_id].packed_low & 0xFFu);
    out.valid = 1.0;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> GBufferOut {
    if in.valid < 0.5 {
        discard;
    }
    // material 为同一实例三顶点一致的常数插值，f32 可精确表示 0..255 整数。
    let material = u32(in.material);
    var out: GBufferOut;
    out.albedo = vec4f(hash_color(material), in.material / 255.0);
    out.normal = vec4f(in.normal.xyz, 0.0);
    out.aux = vec4f(fract(in.local_uv.xy), 0.0, 1.0);
    return out;
}

// ----------------------------------------------------------------------------
// 矩形线框调试入口（RectDrawPipeline::wireframe）
// ----------------------------------------------------------------------------

// 矩形线框：`PolygonMode::Line` + `cull_mode: None` 下仅光栅化边像素，所有
// 三角形边（含矩形对角线）全保留。附件 A 输出固定亮黄（与 draw_template
// 模板线框的品红区分），附件 B/C 写占位零。线框管线 `depth_write_enabled:
// false` + `depth_compare: GreaterEqual`（无 bias，深度裁决定稿，见
// draw_rect.rs）叠加在填充 pass 之上：线框与填充共面（同深度），
// `GreaterEqual` 使相等深度通过——矩形边与对角线（真实几何边）在叠加视图
// 里全部保留。被剔除矩形经 binding3 visible_ids 实例重映射天然不进入本入口
// （indirect 路径只对可见 id 发实例）。VsOut 的 normal/uv 插值数据本入口
// 不消费（调试纯色输出）。
@fragment
fn fs_wireframe(in: VsOut) -> GBufferOut {
    // 与 fs_main 双保险一致：退化顶点（valid==0，w=0 裁剪外）的片元直接
    // discard，不产出线框像素（防御性；正常矩形 valid==1 不受影响）。
    if in.valid < 0.5 {
        discard;
    }
    var out: GBufferOut;
    out.albedo = vec4f(1.0, 1.0, 0.0, 1.0);
    out.normal = vec4f(0.0);
    out.aux = vec4f(0.0);
    return out;
}

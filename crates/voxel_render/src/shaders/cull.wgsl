// ============================================================================
// cull.wgsl —— Phase F：矩形级 Compute 剔除 + 间接绘制参数生成
//
// 消费 voxel::surface_ir 的 64 位矩形记录（RecordWords，8B/条）与规范合并
// 键表（GpuMergeKey，16B/条），产出：
//   - visible_ids：可见矩形下标紧凑列表（array<u32>，追加顺序依赖 atomic
//     竞争，见下「可见性顺序说明」）
//   - indirect_args：DrawIndirectArgs{vertex_count=6, instance_count, 0, 0}
//     （6 顶点/矩形与 rect_pull.wgsl 的 `draw(0..6)` 一致）
//
// 剔除规则（全部满足才可见）：
//   1. family ≤ 5（轴向 6 族；斜面族 >5 退化，与 rect_pull.wgsl 防御一致）
//   2. reserved == 0（位段保留位，rect_pull.wgsl 同款防御）
//   3. 渲染类不透明：render_class == 2（RenderClass::Blend，透明混合）剔除，
//      Opaque(0)/Masked(1) 保留——语义与 voxel::surface_ir::codec::RenderClass
//      锁定（v2 Phase I 透明 pass 接管 Blend 前，先按不透明路径剔除；若后续
//      新增渲染类取值，在此常量注释登记语义后扩展）
//   4. 背面剔除：dot(camera_pos - aabb_center, normal) > 0——相机在法线正侧
//      才可见；==0 侧面贴面零面积投影不产片元，剔除等价
//   5. AABB 视锥测试（保守 p-vertex：逐平面取「最靠内侧角点」，角点全在
//      平面外侧才剔除）
//
// 位段解码与族参数表与 rect_pull.wgsl 逐字一致（禁止分叉）：任何位段/族
// 参数的改动必须先核对 codec.rs / family.rs / rect_pull.wgsl 三处。
//
// 视锥平面推导（反向深度域，clip z ∈ [0,1]；数值手算验证见 cull.rs 测试
// `frustum_plane_sign_hand_verified`）：
//   记 m 为列主序 mat4x4f（与 Rust 侧 view_proj 列主序逐字节一致），
//   row_i = vec4f(m[0][i], m[1][i], m[2][i], m[3][i])。clip = m * pos，
//   clip.w = dot(row3, pos)。可见域：
//     x_ndc ∈ [-1,1] → clip.x ≥ -w → row0+row3 ≥ 0（left）
//                     → clip.x ≤  w → row3-row0 ≥ 0（right）
//     y_ndc ∈ [-1,1] → row1+row3 ≥ 0（bottom）、row3-row1 ≥ 0（top）
//     z_ndc ∈ [0,1]（反向深度，近=1 远=0）
//                     → z_ndc ≤ 1 → clip.z ≤ w → row3-row2 ≥ 0（near）
//                     → z_ndc ≥ 0 → clip.z ≥ 0 → row2 ≥ 0（far）
//   注意：反向深度域下 near/far 与 OpenGL [-1,1] 域的 near=row2+row3、
//   far=row3-row2 **不同**，本文件按上面推导锁定（勿按 OpenGL 惯例写）。
//
// 可见性顺序说明：单 workgroup 内 atomic 追加，visible_ids 顺序依赖 atomic
// 完成顺序（同 device/queue 重复执行实测确定，跨实现不保证）。Phase H 如需
// 跨平台字节一致可改两阶段前缀和（先逐线程本地计数 → workgroupBarrier →
// 前缀分配）。本阶段测试按「集合一致 + count 一致」断言。
// ============================================================================

// ----------------------------------------------------------------------------
// 资源声明
// ----------------------------------------------------------------------------

// 帧 uniform：与 rect_pull.wgsl 的 FrameUniforms 布局一致（80B，列主序）。
struct FrameUniforms {
    view_proj: mat4x4f,
    camera_pos: vec4f, // .xyz = 相机世界位置（背面剔除用）；.w 保留
};

// 64 位表面记录（voxel::surface_ir::RecordWords）：8B POD，小端。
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

// 间接绘制参数（abi.rs DrawIndirectArgs 同序 16B）。
struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

// Cull 参数（16B uniform）：rect_count 供遍历；余 pad 保证 16B 对齐。
struct CullParams {
    rect_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> rects: array<RecordWords>;
@group(0) @binding(2) var<storage, read> key_table: array<GpuMergeKey>;
@group(0) @binding(3) var<storage, read_write> visible_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect_args: DrawIndirectArgs;
@group(0) @binding(5) var<uniform> params: CullParams;

// ----------------------------------------------------------------------------
// 族参数表（14 族，与 rect_pull.wgsl FAMILY_PARAMS 逐字一致）
// ----------------------------------------------------------------------------

// 每项打包为 vec4u：.x bit0-1 normal_axis / bit2-3 u_axis / bit4-5 v_axis /
// bit6 is_pos；.y layer_bias（轴向族 = 0）；.z flip（本 shader 不消费——
// flip 只影响顶点绕序（光栅化正面），与几何法线/背面剔除无关）；.w 保留。
const FAMILY_PARAMS: array<vec4u, 14> = array<vec4u, 14>(
    vec4u(36u, 0u, 0u, 0u),   // 0  NegX  normal=-X u=Y v=Z
    vec4u(100u, 0u, 1u, 0u),  // 1  PosX  normal=+X u=Y v=Z
    vec4u(33u, 0u, 1u, 0u),   // 2  NegY  normal=-Y u=X v=Z
    vec4u(97u, 0u, 0u, 0u),   // 3  PosY  normal=+Y u=X v=Z
    vec4u(18u, 0u, 0u, 0u),   // 4  NegZ  normal=-Z u=X v=Y
    vec4u(82u, 0u, 1u, 0u),   // 5  PosZ  normal=+Z u=X v=Y
    vec4u(18u, 0u, 0u, 0u),   // 6  斜面占位（family>5 拒绝，此处参数不被消费）
    vec4u(18u, 0u, 0u, 0u),   // 7  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 8  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 9  斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 10 斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 11 斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 12 斜面占位
    vec4u(18u, 0u, 0u, 0u),   // 13 斜面占位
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

// 渲染类剔除阈值：RenderClass::Blend = 2（voxel::surface_ir::codec 权威）。
const RENDER_CLASS_BLEND: u32 = 2u;

// AABB 保守视锥测试：对六个平面逐平面取「最靠内侧角点」（p-vertex），若
// 任一平面下 p-vertex 也在外侧（dot < 0），整个 AABB 在平面外 → 剔除。
fn aabb_in_frustum(aabb_min: vec3f, aabb_max: vec3f) -> bool {
    let m = frame.view_proj;
    // 行向量 row_i = (m[0][i], m[1][i], m[2][i], m[3][i])；平面见模块头推导。
    // left/right/bottom/top = 行主序 x/y 边界；near（z_ndc≤1）= row3-row2；
    // far（z_ndc≥0）= row2。内测 = dot(plane.xyz, pos) + plane.w >= 0。
    let left = vec4f(m[0].x + m[0].w, m[1].x + m[1].w, m[2].x + m[2].w, m[3].x + m[3].w);
    let right = vec4f(m[0].w - m[0].x, m[1].w - m[1].x, m[2].w - m[2].x, m[3].w - m[3].x);
    let bottom = vec4f(m[0].y + m[0].w, m[1].y + m[1].w, m[2].y + m[2].w, m[3].y + m[3].w);
    let top = vec4f(m[0].w - m[0].y, m[1].w - m[1].y, m[2].w - m[2].y, m[3].w - m[3].y);
    let near = vec4f(m[0].w - m[0].z, m[1].w - m[1].z, m[2].w - m[2].z, m[3].w - m[3].z);
    let far = vec4f(m[0].z, m[1].z, m[2].z, m[3].z);

    var planes = array<vec4f, 6>(left, right, bottom, top, near, far);
    for (var p = 0u; p < 6u; p++) {
        let plane = planes[p];
        var corner = vec3f(0.0, 0.0, 0.0);
        if plane.x > 0.0 {
            corner.x = aabb_max.x;
        } else {
            corner.x = aabb_min.x;
        }
        if plane.y > 0.0 {
            corner.y = aabb_max.y;
        } else {
            corner.y = aabb_min.y;
        }
        if plane.z > 0.0 {
            corner.z = aabb_max.z;
        } else {
            corner.z = aabb_min.z;
        }
        if dot(plane.xyz, corner) + plane.w < 0.0 {
            return false;
        }
    }
    return true;
}

// 单矩形剔除判定：五条规则全部满足才可见。
fn rect_visible(i: u32) -> bool {
    let rec = rects[i];

    // --- 位段解码（LSB 偏移，codec.rs 权威；与 rect_pull.wgsl 逐字一致） ---
    let family = rec.lo & 0xFu;
    let layer_code = (rec.lo >> 4u) & 0x3FFu;
    let row = (rec.lo >> 14u) & 0xFFu;
    let start = (rec.lo >> 22u) & 0xFFu;
    // width_minus_one 跨字：lo bit30-31 | hi bit0-5
    let wm1 = ((rec.lo >> 30u) & 0x3u) | ((rec.hi & 0x3Fu) << 2u);
    let hm1 = (rec.hi >> 6u) & 0xFFu;
    let key_id = (rec.hi >> 14u) & 0xFFFFu;
    let reserved = (rec.hi >> 30u) & 0x3u;

    // --- 规则 1/2：斜面族与保留位污染拒绝（与 rect_pull 防御一致） ---
    if family > 5u || reserved != 0u {
        return false;
    }

    // --- 规则 3：渲染类剔除（Blend 透明剔除，Opaque/Masked 保留） ---
    let render_class = (key_table[key_id].packed_low >> 8u) & 0xFFu;
    if render_class == RENDER_CLASS_BLEND {
        return false;
    }

    // --- 几何重建（与 rect_pull.wgsl vs_main 同式） ---
    let param = FAMILY_PARAMS[family];
    let packed = param.x;
    let normal_axis = packed & 0x3u;
    let u_axis = (packed >> 2u) & 0x3u;
    let v_axis = (packed >> 4u) & 0x3u;
    let is_pos = (packed >> 6u) & 0x1u;

    // 层 = layer_code + layer_bias（轴向族 bias = 0）。
    let layer = i32(layer_code) + bitcast<i32>(param.y);
    let u0 = i32(start);
    let v0 = i32(row);
    let width = i32(wm1) + 1;
    let height = i32(hm1) + 1;

    // 区域局部坐标：origin 与对角落点（u 方向跨 width、v 方向跨 height）。
    let origin = axis_vec(normal_axis) * f32(layer)
        + axis_vec(u_axis) * f32(u0)
        + axis_vec(v_axis) * f32(v0);
    let corner = origin + axis_vec(u_axis) * f32(width) + axis_vec(v_axis) * f32(height);

    // AABB（法线轴退化为片——矩形无限薄；视锥测试仍正确）。
    let aabb_min = min(origin, corner);
    let aabb_max = max(origin, corner);
    let aabb_center = (aabb_min + aabb_max) * 0.5;

    // 法线 = axis_vec(normal_axis) * (±1)。注意：不涉及 flip——flip 只影响
    // 顶点绕序（光栅化正面），与几何法线/背面剔除无关（不可按正负推断）。
    let normal = axis_vec(normal_axis) * select(-1.0, 1.0, is_pos == 1u);

    // --- 规则 4：背面剔除（相机在法线正侧才可见；==0 贴面零面积剔除） ---
    if dot(frame.camera_pos.xyz - aabb_center, normal) <= 0.0 {
        return false;
    }

    // --- 规则 5：AABB 视锥测试（保守 p-vertex） ---
    if !aabb_in_frustum(aabb_min, aabb_max) {
        return false;
    }

    return true;
}

// ----------------------------------------------------------------------------
// Compute 入口
// ----------------------------------------------------------------------------

// workgroup 共享计数器：可见矩形追加槽位。dispatch 恒为 (1,1,1)（单 workgroup
// 256 线程），本计数器只在单 workgroup 内共享，无需跨 workgroup 语义。
var<workgroup> counter: atomic<u32>;

@compute @workgroup_size(256)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
    // 计数器初始化（线程 0；dispatch 单 workgroup 时 gid.x==0 仅线程 0）。
    if gid.x == 0u {
        atomicStore(&counter, 0u);
    }
    workgroupBarrier();

    // 每线程按 256 步进处理多个矩形；可见者 atomic 追加到 visible_ids。
    let rect_count = params.rect_count;
    var i = gid.x;
    while i < rect_count {
        if rect_visible(i) {
            let slot = atomicAdd(&counter, 1u);
            visible_ids[slot] = i;
        }
        i += 256u;
    }

    // 全部线程完成可见性判定后，线程 0 汇总写间接参数。rect_count==0 时
    // 循环不执行，本分支仍写 {6,0,0,0}——保证 indirect buffer 永远有效。
    workgroupBarrier();
    if gid.x == 0u {
        let n = atomicLoad(&counter);
        indirect_args.vertex_count = 6u;
        indirect_args.instance_count = n;
        indirect_args.first_vertex = 0u;
        indirect_args.first_instance = 0u;
    }
}

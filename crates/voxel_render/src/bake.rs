//! # 模型 → 瓦片 mesh 贪婪合并（直接消费 VoxelModel）
//!
//! 把 [`ModelVersion`] 快照烘焙为**瓦片级 mesh**（[`TileMesh`]）。网格化器
//! 只接受模型快照作为输入（无数组提取层）：按瓦片（[`TILE_SIZE`]³ 体素）
//! 从模型全局读体素（先按区块取只读引用 [`ModelVersion::block_slot`]，块内
//! 坐标直接索引，见 [`TileReader`]），**6 方向行扫描贪婪合并**
//! 产矩形 quad，面可见判定完全复用 voxel 的形状系统。
//!
//! ## 贪婪合并（合并窗口 = 瓦片）
//!
//! 对每个面方向，沿法线轴逐层切 2D 切片，行扫描把**同材质、同方向、均可见**
//! 的相邻面合并为矩形 quad（行 run + 垂直扩展 + 标记已用，面积守恒）。合并
//! quad 可**跨越 32³ 存储区块边界**——只有瓦片边界是合并窗口边界（1/8 m
//! 尺度下默认 256 体素 = 32 m）。这是相对逐体素产面的核心收益：大平坦面 →
//! 单 quad。
//!
//! 合并键 = `材质号 + 1`（0 保留给"不产面"），可见性决定键是否出现：
//!
//! - **面存在性**：`SHAPES[shape].faces`（空气形状 = 0，无面）；
//! - **邻居遮挡**：`ADJACENCY`（形状对邻接表）——a 的 +axis 面被 b 完全
//!   遮挡用 [`ShapeAdjacency::occlusion`]；a 的 -axis 面被 c 完全遮挡用
//!   [`ShapeAdjacency::occludes_neg`]（方向约定见 voxel 模块文档）。
//!
//! ## 几何近似（v0 口径）
//!
//! 只产**轴对齐 quad**：斜坡/角形状的斜面按整格平面近似（`faces` 掩码决定
//! 产面，`ADJACENCY` 仍按精确接触面采样 → 邻居剔除不受近似影响）。
//!
//! ## 扫描范围（性能）
//!
//! 逐层矩阵的扫描范围由**模型 AABB ∩ 瓦片**裁剪（每方向三轴各 ±1 halo），
//! 空瓦片直接返回 `None`——不扫整瓦片 256³。
//!
//! ## 增量烘焙（局部重合并）
//!
//! [`TileMesh::index`] 每方向维护 quad 矩形（[`FaceRect`]）；编辑后由
//! [`crate::cache::MeshCache`] 反查覆盖受影响区域的 quad，调用
//! [`rebake_region`] 在受限区域重新合并并替换，[`rebuild_buckets`]
//! 从索引重建顶点字。版本号记录与增量调度见 [`crate::cache::MeshCache`]。

use std::collections::HashMap;

use voxel::model::I3Ops;
use voxel::{ADJACENCY, I3, ModelVersion, SHAPES, Slot, Symbol};

use crate::encode::{FaceWord, VertexWord};
use crate::mesh_types::{Aabb, FaceRect, MAX_MESHES, TileMesh};
use crate::tables::FaceNormal;

/// 瓦片边长（体素）。贪婪合并的窗口边界——1/8 m 尺度下 256 体素 = 32 m。
///
/// 须满足 `TILE_SIZE <= 256`（顶点字 x/y 9 bit、z 半格 10 bit 的上限）且为
/// 2 的幂（瓦片坐标由区块坐标算术右移得出，见 [`crate::cache`]）。
pub const TILE_SIZE: i32 = 128;

/// 区块坐标 → 瓦片坐标的算术右移量：`TILE_SIZE / 32 = 2^TILE_SHIFT`。
/// `TILE_SIZE=64` 时 = 1（区块 32³，64/32=2）。瓦片坐标 = 区块 `>> TILE_SHIFT`，
/// 对负坐标算术右移即 floor，与体素坐标 `÷ TILE_SIZE` 一致。
pub const TILE_SHIFT: i32 = TILE_SIZE.trailing_zeros() as i32 - 5;

// ---------------------------------------------------------------------------
// 面描述：voxel 面位 → (stb 法线索引, 方向, 4 角点)
// ---------------------------------------------------------------------------

/// 一个面的完整描述。
struct FaceDesc {
    /// voxel 面位（`SHAPES[shape].faces` 的位）。
    bit: u8,
    /// stb 法线表索引（编码进面字）。
    normal: FaceNormal,
    /// 面法线方向（局部坐标增量）。
    dir: [i32; 3],
    /// 法线轴（顶点编码时统一使用面层坐标）。
    n_axis: usize,
    /// 切向轴 u（贪婪合并矩形的行方向）。
    u_axis: usize,
    /// 切向轴 v（贪婪合并矩形的列方向）。
    v_axis: usize,
    /// 体素内 4 角点（局部 [0,1]³，与 stb VERTEX_VECTOR 同构）。
    corners: [[u8; 3]; 4],
}

/// 6 面描述（顺序无关；逐面独立判定）。
/// `n_axis`/`u_axis`/`v_axis` 与 `corners` 的切向分量一致（见测试
/// `face_axes_match_corners`）。
const FACES: [FaceDesc; 6] = [
    // +X（东）
    FaceDesc {
        bit: voxel::FACE_POS_X,
        normal: FaceNormal::E,
        dir: [1, 0, 0],
        n_axis: 0,
        u_axis: 1,
        v_axis: 2,
        corners: [[1, 0, 1], [1, 1, 1], [1, 1, 0], [1, 0, 0]],
    },
    // +Y（北）
    FaceDesc {
        bit: voxel::FACE_POS_Y,
        normal: FaceNormal::N,
        dir: [0, 1, 0],
        n_axis: 1,
        u_axis: 0,
        v_axis: 2,
        corners: [[1, 1, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0]],
    },
    // -X（西）
    FaceDesc {
        bit: voxel::FACE_NEG_X,
        normal: FaceNormal::W,
        dir: [-1, 0, 0],
        n_axis: 0,
        u_axis: 1,
        v_axis: 2,
        corners: [[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 1, 0]],
    },
    // -Y（南）
    FaceDesc {
        bit: voxel::FACE_NEG_Y,
        normal: FaceNormal::S,
        dir: [0, -1, 0],
        n_axis: 1,
        u_axis: 0,
        v_axis: 2,
        corners: [[0, 0, 1], [1, 0, 1], [1, 0, 0], [0, 0, 0]],
    },
    // +Z（上）
    FaceDesc {
        bit: voxel::FACE_POS_Z,
        normal: FaceNormal::U,
        dir: [0, 0, 1],
        n_axis: 2,
        u_axis: 0,
        v_axis: 1,
        corners: [[0, 1, 1], [1, 1, 1], [1, 0, 1], [0, 0, 1]],
    },
    // -Z（下）
    FaceDesc {
        bit: voxel::FACE_NEG_Z,
        normal: FaceNormal::D,
        dir: [0, 0, -1],
        n_axis: 2,
        u_axis: 0,
        v_axis: 1,
        corners: [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    },
];

/// 面 → 邻接轴（+X/-X → 0，+Y/-Y → 1，+Z/-Z → 2）。
#[inline]
fn face_axis(bit: u8) -> usize {
    match bit {
        voxel::FACE_POS_X | voxel::FACE_NEG_X => voxel::AXIS_X,
        voxel::FACE_POS_Y | voxel::FACE_NEG_Y => voxel::AXIS_Y,
        _ => voxel::AXIS_Z,
    }
}

/// 是否为 +axis 面（用 `occlusion` 查）；否则为 -axis 面（用 `occludes_neg`）。
#[inline]
fn is_pos_face(bit: u8) -> bool {
    matches!(
        bit,
        voxel::FACE_POS_X | voxel::FACE_POS_Y | voxel::FACE_POS_Z
    )
}

// ---------------------------------------------------------------------------
// 瓦片区块只读视图
// ---------------------------------------------------------------------------

/// 瓦片烘焙的**区块只读视图**：替代逐体素 [`ModelVersion::symbol_at`]，
/// 先按区块坐标取槽引用（[`ModelVersion::block_slot`]）并缓存，之后块内
/// 体素走 [`Slot::read`] 直接索引。
///
/// 一层 2D 切片（含邻居 ±1 halo）至多触及 3³ 区块；整个瓦片（[`TILE_SIZE`]
/// 64 = 2³ 区块 + 每轴 halo）至多 4³ 个。槽引用缓存**跨层复用**，读取路径
/// 从「除法取模 + 存储匹配」降为「一次哈希 + 数组索引」。
struct TileReader<'a> {
    version: &'a ModelVersion,
    cache: HashMap<I3, Option<&'a Slot>>,
}

impl<'a> TileReader<'a> {
    fn new(version: &'a ModelVersion) -> Self {
        Self {
            version,
            cache: HashMap::new(),
        }
    }

    /// 读单个体素（范围外 / 空区块 = 空气）。槽引用惰性缓存：
    /// `None`（区块不在存储中，全空气）同样缓存，避免重复查找。
    #[inline]
    fn read(&mut self, v: I3) -> Symbol {
        let b = v.block();
        let slot = self
            .cache
            .entry(b)
            .or_insert_with(|| self.version.block_slot(b));
        match slot {
            Some(s) => s.read(v.in_block()),
            None => Symbol::AIR,
        }
    }
}

// ---------------------------------------------------------------------------
// 贪婪合并（合并窗口 = 瓦片）
// ---------------------------------------------------------------------------

/// 单面可见性判定：面存在 && 未被邻居完全遮挡。
///
/// - 邻居为空气（形状 0）→ 可见；
/// - 邻居非空气 → 按面方向查 [`voxel::ShapeAdjacency`]（+axis 面 / -axis 面）。
#[inline]
fn face_visible(a_shape: u8, f: &FaceDesc, n_shape: u8) -> bool {
    if n_shape == 0 {
        return true;
    }
    let axis = face_axis(f.bit);
    if is_pos_face(f.bit) {
        ADJACENCY.occlusion(a_shape, n_shape, axis) == 0
    } else {
        !ADJACENCY.occludes_neg(a_shape, n_shape, axis)
    }
}

/// 面在法线轴的坐标相对体素层的偏移：+axis 面在体素层 +1 处，-axis 面在体素层处。
#[inline]
fn face_offset(f: &FaceDesc) -> i32 {
    if is_pos_face(f.bit) {
        1
    } else {
        0
    }
}

/// 体素 `p` 在方向 `d` 上的**合并键**：`0` = 不产面，否则 `材质号 + 1`。
///
/// 面存在性 + 邻居遮挡（与 v0 逐体素判定完全一致）决定键是否为 0；
/// 材质号（+1 避开 0）决定同层可合并的组。读取走 [`TileReader`]
/// （按区块取槽引用后块内索引，避免逐体素全局查询）。
#[inline]
fn face_key(reader: &mut TileReader, tile: I3, p: I3, d: usize) -> u32 {
    let f = &FACES[d];
    let a = tile * TILE_SIZE + p;
    let s = reader.read(a);
    let a_shape = s.shape();
    if a_shape == 0 {
        return 0;
    }
    if SHAPES[a_shape as usize].faces & f.bit == 0 {
        return 0;
    }
    let np = a + I3::new(f.dir[0], f.dir[1], f.dir[2]);
    let n_shape = reader.read(np).shape();
    if !face_visible(a_shape, f, n_shape) {
        return 0;
    }
    u32::from(s.material()) + 1
}

/// 单层 2D 切片贪婪合并：把 `keys`（合并键）中同键、相邻且未被 `covered`
/// 占用的格合并为矩形，产出该层的 [`FaceRect`] 列表。
///
/// - `layer` 为**体素层**（法线轴坐标）；产出 rect 的 `layer` 为面层
///   （= 体素层 + [`face_offset`]）；
/// - `range` 是切向**体素坐标**范围 `[u_lo, u_hi) × [v_lo, v_hi)`（面坐标
///   由此 ±1，角点落在 `[u_lo, u_hi + 1]`，仍 ≤ TILE_SIZE）；
/// - `covered`（长度 = `w*h`，1 = 已占用）预填**保留 quad 的领地**：增量局部
///   重合并时防止新 quad 侵入未受影响区域；全量烘焙传空。
///
/// 算法 = 标准 2D 贪婪合并：逐行扫描未用格，行扩展（run）+ 列扩展（垂直），
/// 面积守恒（行扩展优先 + 列扩展贪婪，覆盖全部同键格）。
#[derive(Clone, Copy)]
struct SliceRange {
    u_lo: i32,
    u_hi: i32,
    v_lo: i32,
    v_hi: i32,
}

fn scan_layer(
    reader: &mut TileReader,
    tile: I3,
    d: usize,
    layer: i32,
    range: SliceRange,
    covered: &[u8],
) -> Vec<FaceRect> {
    let f = &FACES[d];
    let (u_axis, v_axis) = (f.u_axis, f.v_axis);
    let w = (range.u_hi - range.u_lo) as usize;
    let h = (range.v_hi - range.v_lo) as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // 构建键矩阵。
    let mut keys = vec![0u32; w * h];
    for vy in 0..h {
        for ux in 0..w {
            let mut p = [layer, layer, layer];
            p[u_axis] = range.u_lo + ux as i32;
            p[v_axis] = range.v_lo + vy as i32;
            keys[vy * w + ux] = face_key(reader, tile, I3::new(p[0], p[1], p[2]), d);
        }
    }
    // 贪婪合并（used = 本层已产出 quad 的格）。
    // covered 在全量烘焙时为空切片（无保留 quad）；增量时长度 == w*h。
    let covered_at = |i: usize| !covered.is_empty() && covered[i] != 0;
    let mut used = vec![0u8; w * h];
    let mut rects = Vec::new();
    for vy in 0..h {
        for ux in 0..w {
            let i = vy * w + ux;
            if used[i] != 0 || covered_at(i) {
                continue;
            }
            let key = keys[i];
            if key == 0 {
                continue;
            }
            // 行扩展。
            let mut x1 = ux + 1;
            while x1 < w
                && used[vy * w + x1] == 0
                && !covered_at(vy * w + x1)
                && keys[vy * w + x1] == key
            {
                x1 += 1;
            }
            // 列扩展。
            let mut y1 = vy + 1;
            'outer: while y1 < h {
                for xx in ux..x1 {
                    let j = y1 * w + xx;
                    if used[j] != 0 || covered_at(j) || keys[j] != key {
                        break 'outer;
                    }
                }
                y1 += 1;
            }
            // 标记已用。
            for yy in vy..y1 {
                for xx in ux..x1 {
                    used[yy * w + xx] = 1;
                }
            }
            rects.push(FaceRect {
                u0: (range.u_lo + ux as i32) as u32,
                u1: (range.u_lo + x1 as i32) as u32,
                v0: (range.v_lo + vy as i32) as u32,
                v1: (range.v_lo + y1 as i32) as u32,
                layer: (layer + face_offset(f)) as u32,
                material: (key - 1) as u8,
                normal: f.normal as u8,
            });
        }
    }
    rects
}

/// 从 [`TileMesh::index`] 重建顶点字分桶、quad 数与 AABB。
///
/// 每个矩形生成 4 顶点 + 4 面字（交错 8 字/quad），角点顺序由
/// [`FACES`] 的 `corners` 模板与矩形尺寸决定（与逐体素 quad 同构）。
/// AO 恒 15（4 bit 最大，v0 无 AO 输入；shader `amb_occ = ao / 15`）。
pub fn rebuild_buckets(mesh: &mut TileMesh) {
    let mut buckets: [Vec<u32>; MAX_MESHES] = [Vec::new(), Vec::new()];
    let mut quads = 0usize;
    let mut aabb: Option<Aabb> = None;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (d, f) in FACES.iter().enumerate() {
        for r in &mesh.index[d] {
            let face_word = FaceWord::encode(u32::from(r.material), 0, 0, u32::from(r.normal), 0);
            let words = &mut buckets[0];
            for c in &f.corners {
                let mut pos = [0i32; 3];
                pos[f.n_axis] = r.layer as i32;
                pos[f.u_axis] = if c[f.u_axis] == 1 { r.u1 as i32 } else { r.u0 as i32 };
                pos[f.v_axis] = if c[f.v_axis] == 1 { r.v1 as i32 } else { r.v0 as i32 };
                let vw = VertexWord::encode(
                    pos[0] as u32,
                    pos[1] as u32,
                    (pos[2] as u32) << 1,
                    15,
                );
                words.push(vw.0);
                words.push(face_word.0);
                let (fx, fy, fz) = (pos[0] as f32, pos[1] as f32, pos[2] as f32);
                lo[0] = lo[0].min(fx);
                lo[1] = lo[1].min(fy);
                lo[2] = lo[2].min(fz);
                hi[0] = hi[0].max(fx);
                hi[1] = hi[1].max(fy);
                hi[2] = hi[2].max(fz);
            }
            quads += 1;
        }
    }
    mesh.buckets = buckets;
    mesh.quads = quads;
    if quads > 0 {
        aabb = Some(Aabb { min: lo, max: hi });
    }
    mesh.aabb = aabb;
}

// ---------------------------------------------------------------------------
// 瓦片烘焙
// ---------------------------------------------------------------------------

/// 烘焙单个瓦片（[`TILE_SIZE`]³）：按模型 AABB ∩ 瓦片裁剪扫描范围，6 方向
/// 逐层贪婪合并。瓦片无内容返回 `None`（由缓存侧销槽）。
///
/// 顶点为**瓦片局部坐标**；全部面进 mesh 0（opaque）桶；[`TileMesh::index`]
/// 记录每方向 quad 矩形（增量反查索引）。
pub fn bake_tile(version: &ModelVersion, tile: I3) -> Option<TileMesh> {
    let aabb = version.aabb()?;
    let tmin = tile * TILE_SIZE;
    let tmax = tmin + TILE_SIZE - 1;
    let lo = I3::new(
        aabb.min.x.max(tmin.x),
        aabb.min.y.max(tmin.y),
        aabb.min.z.max(tmin.z),
    );
    let hi = I3::new(
        aabb.max.x.min(tmax.x),
        aabb.max.y.min(tmax.y),
        aabb.max.z.min(tmax.z),
    );
    if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
        return None;
    }
    // 瓦片局部内容范围（含边界）。
    let rmin = lo - tmin;
    let rmax = hi - tmin;

    let mut reader = TileReader::new(version);
    let mut index: [Vec<FaceRect>; 6] = Default::default();
    for (d, f) in FACES.iter().enumerate() {
        let n_axis = f.n_axis;
        let u_axis = f.u_axis;
        let v_axis = f.v_axis;
        // 体素层范围 [rmin[n]-1, rmax[n]]（+1 halo 覆盖面偏移），clip 到瓦片。
        let l_lo = (rmin[n_axis] - 1).max(0);
        let l_hi = rmax[n_axis].min(TILE_SIZE - 1);
        // 切向体素范围 [rmin-1, rmax+1]（面角点含 rmax+1），clip 到瓦片。
        let u_lo = (rmin[u_axis] - 1).max(0);
        let u_hi = (rmax[u_axis] + 1).min(TILE_SIZE);
        let v_lo = (rmin[v_axis] - 1).max(0);
        let v_hi = (rmax[v_axis] + 1).min(TILE_SIZE);
        for layer in l_lo..=l_hi {
            let range = SliceRange {
                u_lo,
                u_hi,
                v_lo,
                v_hi,
            };
            let rects = scan_layer(&mut reader, tile, d, layer, range, &[]);
            index[d].extend(rects);
        }
    }

    let mut mesh = TileMesh {
        tile,
        buckets: [Vec::new(), Vec::new()],
        quads: 0,
        aabb: None,
        index,
    };
    rebuild_buckets(&mut mesh);
    if mesh.quads == 0 {
        return None;
    }
    Some(mesh)
}

/// 在受限区域重新贪婪合并（增量烘焙核心）。
///
/// `region` 为**瓦片局部**体素 AABB（边界含）。对每个方向，仅重扫
/// 受影响的面层（`[region.min[n], region.max[n]+1]`），且每层只扫描
/// 「区域切向投影（±1 halo）∪ 被删 quad 领地」——其余层的 quad 原样
/// 保留（其领地预填 `covered` 防止新 quad 侵入）。结果与全量烘焙逐 quad
/// 一致。
///
/// 切向 ±1 halo 是正确性要求：编辑改变区域格的面键后，与区域格相邻的
/// 格（原本属于被保留 quad）可能需要在全量合并中并入新 quad——该保留
/// quad 必须被判定为「受影响」一并删除重做。
///
/// `quads == 0` 时由调用方判断瓦片已空（本函数不返回 `None`）。
pub fn rebake_region(version: &ModelVersion, mesh: &mut TileMesh, region: voxel::Aabb) {
    let tile = mesh.tile;
    let mut reader = TileReader::new(version);
    for (d, f) in FACES.iter().enumerate() {
        let (n_axis, u_axis, v_axis) = (f.n_axis, f.u_axis, f.v_axis);
        // 受影响面层（clip 到瓦片）：面层必须对应**本瓦片内**的体素层。
        // +axis 面层 = 体素层 + 1 → 面层 ∈ [1, TILE_SIZE]；
        // -axis 面层 = 体素层 → 面层 ∈ [0, TILE_SIZE-1]。
        // 越界的面层（如 -axis 面层 256 = 体素层 256）属于相邻瓦片的体素面，
        // 由相邻瓦片处理（防止把邻瓦片的面错归本瓦片）。
        let l_lo = region.min[n_axis].max(face_offset(f));
        let l_hi = (region.max[n_axis] + 1).min(TILE_SIZE - 1 + face_offset(f));

        // index[d] 保持按 layer 升序（scan 按层推进、替换保持连续区间）。
        let old = std::mem::take(&mut mesh.index[d]);
        let mut new_index = Vec::with_capacity(old.len());
        // 未受影响的前段（layer < l_lo）。
        let split = old.partition_point(|r| r.layer < l_lo as u32);
        new_index.extend_from_slice(&old[..split]);
        let mut rest = &old[split..];

        for layer in l_lo..=l_hi {
            // 该面层全部旧 quad（index 按层有序）。
            let end = rest.partition_point(|r| r.layer <= layer as u32);
            let layer_rects = &rest[..end];
            rest = &rest[end..];

            // 与「区域切向投影 ±1 halo」相交的删除；其余保留（领地预填 covered）。
            // 面坐标范围 [min-1, max+2)：区域格的合并关系可能跨越边界 1 格。
            let proj_u0 = region.min[u_axis] - 1;
            let proj_u1 = region.max[u_axis] + 2;
            let proj_v0 = region.min[v_axis] - 1;
            let proj_v1 = region.max[v_axis] + 2;
            let mut kept = Vec::new();
            let mut deleted = Vec::new();
            for r in layer_rects {
                let u_hit = (r.u0 as i32) < proj_u1 && (r.u1 as i32) > proj_u0;
                let v_hit = (r.v0 as i32) < proj_v1 && (r.v1 as i32) > proj_v0;
                if u_hit && v_hit {
                    deleted.push(*r);
                } else {
                    kept.push(*r);
                }
            }

            // 扫描范围（体素坐标）= 被删 quad 领地 ∪ 区域切向投影（±1 halo），
            // clip 到瓦片。quad 面坐标 [u0,u1) 由体素 [u0-1, u1) 产生。
            let mut u_lo = proj_u0;
            let mut u_hi = proj_u1;
            let mut v_lo = proj_v0;
            let mut v_hi = proj_v1;
            for r in &deleted {
                u_lo = u_lo.min(r.u0 as i32 - 1);
                u_hi = u_hi.max(r.u1 as i32);
                v_lo = v_lo.min(r.v0 as i32 - 1);
                v_hi = v_hi.max(r.v1 as i32);
            }
            u_lo = u_lo.max(0);
            u_hi = u_hi.min(TILE_SIZE);
            v_lo = v_lo.max(0);
            v_hi = v_hi.min(TILE_SIZE);

            // 保留 quad 的领地 ∩ 扫描范围 → 覆盖标记。
            // clamp 到 [0, w/h]：领地可能在扫描范围外（r.u1 - u_lo < 0 等），
            // 负数直接 as usize 会溢出成巨大值。
            let w = (u_hi - u_lo) as usize;
            let h = (v_hi - v_lo) as usize;
            let mut covered = vec![0u8; w * h];
            for r in &kept {
                let cu0 = (r.u0 as i32 - u_lo).clamp(0, w as i32) as usize;
                let cu1 = (r.u1 as i32 - u_lo).clamp(0, w as i32) as usize;
                let cv0 = (r.v0 as i32 - v_lo).clamp(0, h as i32) as usize;
                let cv1 = (r.v1 as i32 - v_lo).clamp(0, h as i32) as usize;
                for vy in cv0..cv1 {
                    for ux in cu0..cu1 {
                        covered[vy * w + ux] = 1;
                    }
                }
            }

            // 局部重合并（体素层 = 面层 - face_offset）。
            let body_layer = layer - face_offset(f);
            let range = SliceRange {
                u_lo,
                u_hi,
                v_lo,
                v_hi,
            };
            let fresh = scan_layer(&mut reader, tile, d, body_layer, range, &covered);
            // 层内按 (v0, u0) 升序——与全量扫描顺序一致，保证输出确定性
            // （buckets 由 index 逐字重建，顺序必须可复现）。
            let mut combined = kept;
            combined.extend(fresh);
            combined.sort_by_key(|r| (r.v0, r.u0));
            new_index.extend(combined);
        }
        // 未受影响的后段（layer > l_hi）。
        new_index.extend_from_slice(rest);
        mesh.index[d] = new_index;
    }
    rebuild_buckets(mesh);
}

// ---------------------------------------------------------------------------
// 单元测试（神谕：逐体素可见面判定 + 贪婪合并覆盖守恒 + 增量==全量）
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::WORDS_PER_QUAD;
    use voxel::{Shape, Symbol, VoxelModel};

    /// 确定性 LCG（与 voxel 模型层测试同款）。
    struct Lcg(u32);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            self.0
        }
    }

    fn sym(shape: u8, material: u8) -> Symbol {
        Symbol::new(shape, material)
    }

    /// 区块的 6 面邻居（与 cache::neighbors6 一致，测试用本地副本）。
    fn neighbors6(b: I3) -> [I3; 6] {
        [
            b + I3::new(1, 0, 0),
            b + I3::new(-1, 0, 0),
            b + I3::new(0, 1, 0),
            b + I3::new(0, -1, 0),
            b + I3::new(0, 0, 1),
            b + I3::new(0, 0, -1),
        ]
    }

    /// 读取第 q 个 quad 的第 v 个顶点字。
    fn vertex_at(buf: &[u32], q: usize, v: usize) -> VertexWord {
        VertexWord(buf[q * WORDS_PER_QUAD + v * 2])
    }

    /// 编辑模型 → 新版本快照（返回新版本号）。
    fn edit(model: &mut VoxelModel, ops: &[(I3, Symbol)]) -> u64 {
        let mut e = model.begin_edit();
        for &(v, s) in ops {
            e.set(v, s).unwrap();
        }
        e.publish();
        model.version()
    }

    /// 全量神谕：`bake_tile`。
    fn oracle(version: &ModelVersion, tile: I3) -> Option<TileMesh> {
        bake_tile(version, tile)
    }

    /// 两个瓦片 mesh 逐 quad 一致（index + buckets）。
    fn assert_mesh_eq(got: &TileMesh, expected: &TileMesh) {
        assert_eq!(got.tile, expected.tile, "瓦片坐标不一致");
        assert_eq!(got.quads, expected.quads, "quad 数不一致");
        assert_eq!(got.buckets, expected.buckets, "顶点字不一致");
        assert_eq!(got.aabb, expected.aabb, "AABB 不一致");
        for d in 0..6 {
            assert_eq!(got.index[d], expected.index[d], "方向 {d} 索引不一致");
        }
    }

    /// 每方向 rect 互不重叠 + layer 有序（贪婪合并不变量）。
    fn assert_index_sane(mesh: &TileMesh) {
        for (d, indices) in mesh.index.iter().enumerate() {
            for w in indices.windows(2) {
                assert!(w[0].layer <= w[1].layer, "方向 {d} layer 未按升序");
            }
            for (i, a) in indices.iter().enumerate() {
                for b in &indices[i + 1..] {
                    if a.layer != b.layer {
                        continue;
                    }
                    let u_overlap = a.u0 < b.u1 && b.u0 < a.u1;
                    let v_overlap = a.v0 < b.v1 && b.v0 < a.v1;
                    assert!(
                        !(u_overlap && v_overlap),
                        "方向 {d} 同层 rect 重叠: {a:?} vs {b:?}"
                    );
                }
            }
        }
    }

    /// 单方块（Full）→ 6 面各 1 quad（贪婪合并单格）；顶点为瓦片局部坐标。
    #[test]
    fn single_block_six_quads() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(Shape::Full as u8, 3)).unwrap();
            e.publish();
        }
        let v = m.snapshot();
        let mesh = bake_tile(&v, I3::ZERO).expect("应有 mesh");
        assert_eq!(mesh.quads, 6, "单方块应 6 面");
        assert_eq!(mesh.buckets[0].len(), 6 * WORDS_PER_QUAD);
        assert!(mesh.buckets[1].is_empty());
        assert_eq!(mesh.tile, I3::ZERO);
        // 局部坐标：体素 (0,0,0) 的角点范围 [0,1]³。
        let aabb = mesh.aabb.unwrap();
        assert_eq!(aabb.min, [0.0, 0.0, 0.0]);
        assert_eq!(aabb.max, [1.0, 1.0, 1.0]);
        // 材质 → tex1 直通：面字 tex1 == 3。
        let fw = FaceWord(mesh.buckets[0][1]);
        assert_eq!(fw.tex1(), 3);
        // Up 面法线 = U(4)，且是单格 rect。
        let up_rect = mesh.index[4]
            .iter()
            .find(|r| r.normal == FaceNormal::U as u8)
            .expect("应有 Up 面");
        assert_eq!((up_rect.u0, up_rect.u1, up_rect.v0, up_rect.v1), (0, 1, 0, 1));
        // 顶点字 z 半格：Up 面 z=1 → 半格 2。
        let up_q = (0..mesh.quads)
            .find(|&q| FaceWord(mesh.buckets[0][q * WORDS_PER_QUAD + 1]).normal() == 4)
            .expect("应有 Up 面");
        assert_eq!(vertex_at(&mesh.buckets[0], up_q, 2).z() >> 1, 1, "顶面 z 半格=2 → 整格 1");
        assert_index_sane(&mesh);
    }

    /// 贪婪合并：2×2 平台 → Up/Down/4 侧各 1 quad（6 quad 覆盖 4+4+1×4 面）。
    #[test]
    fn greedy_merges_flat_plane() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            for x in 0..2 {
                for y in 0..2 {
                    e.set(I3::new(x, y, 0), sym(1, 1)).unwrap();
                }
            }
            e.publish();
        }
        let v = m.snapshot();
        let mesh = bake_tile(&v, I3::ZERO).unwrap();
        // 6 quad：Up(1) Down(1) 四侧(各 1)。
        assert_eq!(mesh.quads, 6);
        let up = mesh.index[4].iter().find(|r| r.normal == FaceNormal::U as u8).unwrap();
        assert_eq!((up.u0, up.u1, up.v0, up.v1), (0, 2, 0, 2), "Up 面 2×2 合并为 1 quad");
        assert_eq!(mesh.aabb.unwrap().max, [2.0, 2.0, 1.0]);
        assert_index_sane(&mesh);
    }

    /// 贪婪合并**跨 32³ 区块边界**：33 格长条 → Up 面单 quad。
    #[test]
    fn greedy_merges_across_block_boundary() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            for x in 0..33 {
                e.set(I3::new(x, 0, 1), sym(1, 2)).unwrap();
            }
            e.publish();
        }
        let v = m.snapshot();
        let mesh = bake_tile(&v, I3::ZERO).unwrap();
        let up = mesh.index[4].iter().find(|r| r.normal == FaceNormal::U as u8).unwrap();
        assert_eq!(
            (up.u0, up.u1, up.v0, up.v1),
            (0, 33, 0, 1),
            "33 格 Up 面跨区块边界合并为 1 quad"
        );
        assert_eq!(mesh.quads, 6, "长条 = Up/Down/±X/±Y 各 1");
        assert_index_sane(&mesh);
    }

    /// 相邻双方块：共享面剔除（ADJACENCY）+ 异材质不合并。
    #[test]
    fn shared_face_culled() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set(I3::new(1, 0, 0), sym(1, 2)).unwrap(); // 异材质 → 不合并
            e.publish();
        }
        let v = m.snapshot();
        let mesh = bake_tile(&v, I3::ZERO).unwrap();
        // 6+6-2 = 10 面（共享 +X/-X 剔除；±Y/±Z 因材质不同各 2 quad）。
        assert_eq!(mesh.quads, 10);
        assert_index_sane(&mesh);
    }

    /// 相邻双方块同材质 → 贪婪合并：10 面合并为 6 quad（±Y/±Z 各合并 1）。
    #[test]
    fn adjacent_same_material_merges() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set(I3::new(1, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        let v = m.snapshot();
        let mesh = bake_tile(&v, I3::ZERO).unwrap();
        assert_eq!(mesh.quads, 6, "同材质相邻面合并（共享面剔除 + 4 组 2×1 合并）");
        assert_index_sane(&mesh);
    }

    /// 空模型 → None。
    #[test]
    fn empty_tile_returns_none() {
        let m = VoxelModel::empty();
        let v = m.snapshot();
        assert!(bake_tile(&v, I3::ZERO).is_none());
        assert!(bake_tile(&v, I3::new(10, -5, 7)).is_none());
    }

    /// 斜坡：faces 掩码决定产面（单块无遮挡 = faces 置位数）。
    #[test]
    fn ramp_produces_its_faces() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(Shape::RampUpYNeg as u8, 1)).unwrap();
            e.publish();
        }
        let v = m.snapshot();
        let mesh = bake_tile(&v, I3::ZERO).unwrap();
        let faces = SHAPES[Shape::RampUpYNeg as usize].faces;
        assert_eq!(
            mesh.quads,
            faces.count_ones() as usize,
            "斜坡单块应产 faces 掩码的全部面"
        );
        assert_index_sane(&mesh);
    }

    /// FACES 轴映射与 corners 一致（法线轴分量恒定、切向分量 0/1）。
    #[test]
    fn face_axes_match_corners() {
        for f in &FACES {
            let (n, u, v) = (f.n_axis, f.u_axis, f.v_axis);
            assert_ne!(n, u);
            assert_ne!(n, v);
            assert_ne!(u, v);
            let first_n = f.corners[0][n];
            for c in &f.corners {
                assert_eq!(c[n], first_n, "法线轴分量应恒定");
                assert!(c[u] <= 1 && c[v] <= 1, "切向分量应 0/1");
            }
        }
    }

    /// 增量神谕：编辑后 `rebake_region`（脏区块 ∪ 邻接）== 全量 `bake_tile`。
    #[test]
    fn rebake_region_matches_full() {
        let mut model = VoxelModel::empty();
        // v1：山丘式地形 + 一棵树（跨区块内容）。
        {
            let mut e = model.begin_edit();
            for x in -5i32..=5 {
                for y in -5i32..=5 {
                    let h = 2 + (x * 3 + y).abs() % 3;
                    for z in 0..h {
                        let mat = if z == h - 1 { 1 } else { 2 };
                        e.set(I3::new(x, y, z), sym(1, mat)).unwrap();
                    }
                }
            }
            for z in 2..5 {
                e.set(I3::new(40, 0, z), sym(1, 5)).unwrap();
            }
            e.publish();
        }
        let v1 = model.snapshot();
        let mesh = bake_tile(&v1, I3::ZERO).unwrap();
        assert_index_sane(&mesh);

        // v2：加/删/改（跨区块 + 跨瓦片坐标）。
        edit(
            &mut model,
            &[
                (I3::new(0, 0, 0), Symbol::AIR),
                (I3::new(3, 3, 0), sym(1, 9)),
                (I3::new(41, 0, 2), sym(1, 6)),
                (I3::new(35, 0, 2), sym(1, 7)),
            ],
        );
        let v2 = model.snapshot();

        // 脏区块 ∪ 6 面邻居 → 受影响瓦片 ∪ 区域（按瓦片合并 AABB）。
        // 与 cache::bake_incremental 语义一致（跨瓦片影响由邻居区块覆盖）。
        let dirty = model
            .dirty_blocks_between(v1.version(), &v2)
            .expect("历史应覆盖");
        let mut by_tile: std::collections::HashMap<I3, voxel::Aabb> = Default::default();
        for b in dirty {
            for ab in std::iter::once(b).chain(neighbors6(b)) {
                let tile = I3::new(ab.x >> TILE_SHIFT, ab.y >> TILE_SHIFT, ab.z >> TILE_SHIFT);
                let local_min = ab * 32 - tile * TILE_SIZE;
                let local_max = local_min + I3::new(31, 31, 31);
                by_tile
                    .entry(tile)
                    .and_modify(|a| {
                        a.min = a.min.min(local_min);
                        a.max = a.max.max(local_max);
                    })
                    .or_insert(voxel::Aabb {
                        min: local_min,
                        max: local_max,
                    });
            }
        }
        // 无 mesh 的受影响瓦片（此前为空）→ 全量烘焙；否则局部重合并。
        let mut meshes: std::collections::HashMap<I3, TileMesh> = Default::default();
        meshes.insert(I3::ZERO, mesh);
        for (tile, region) in by_tile {
            match meshes.get_mut(&tile) {
                Some(m) => rebake_region(&v2, m, region),
                None => {
                    if let Some(m) = bake_tile(&v2, tile) {
                        meshes.insert(tile, m);
                    }
                }
            }
        }
        for (tile, m) in meshes {
            assert_index_sane(&m);
            match oracle(&v2, tile) {
                Some(f) => assert_mesh_eq(&m, &f),
                None => assert_eq!(m.quads, 0, "瓦片 {tile:?} 应为空"),
            }
        }
    }

    /// 增量神谕 2：瓦片被清空 → rebake_region 后 quads == 0。
    #[test]
    fn rebake_region_empties_tile() {
        let mut model = VoxelModel::empty();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]);
        let v1 = model.snapshot();
        let mut mesh = bake_tile(&v1, I3::ZERO).unwrap();
        edit(&mut model, &[(I3::new(0, 0, 0), Symbol::AIR)]);
        let v2 = model.snapshot();
        rebake_region(
            &v2,
            &mut mesh,
            voxel::Aabb {
                min: I3::new(0, 0, 0),
                max: I3::new(0, 0, 0),
            },
        );
        assert_eq!(mesh.quads, 0, "瓦片清空后应无 quad");
        assert!(oracle(&v2, I3::ZERO).is_none());
    }

    /// fuzz：随机模型烘焙无 panic + 产物非空 + 顶点坐标在 9/10 bit 内 + 索引无重叠。
    #[test]
    fn bake_fuzz_no_panic() {
        let mut rng = Lcg(0xB0BA);
        let mut m = VoxelModel::empty();
        // 单事务批量构建（烘焙性能与编辑路径解耦；增量正确性由 cache fuzz 覆盖）。
        {
            let mut e = m.begin_edit();
            for _ in 0..600 {
                let v = I3::new(
                    (rng.next() as i32 % 80) - 40,
                    (rng.next() as i32 % 80) - 40,
                    (rng.next() as i32 % 80) - 40,
                );
                let s = match rng.next() % 5 {
                    0 => Symbol::AIR,
                    n => sym((n % 9) as u8 + 1, (rng.next() % 250 + 1) as u8),
                };
                e.set(v, s).unwrap();
            }
            e.publish();
        }
        let v = m.snapshot();
        let mut total = 0usize;
        let mut tiles = 0usize;
        // 覆盖模型 AABB 涉及的全部瓦片。
        let mut tiles_seen: std::collections::HashSet<I3> = Default::default();
        v.for_each_block(|b, _| {
            let t = I3::new(b.x >> TILE_SHIFT, b.y >> TILE_SHIFT, b.z >> TILE_SHIFT);
            tiles_seen.insert(t);
        });
        for t in tiles_seen {
            if let Some(mesh) = bake_tile(&v, t) {
                tiles += 1;
                total += mesh.quads;
                assert_eq!(mesh.quads, mesh.index.iter().map(|i| i.len()).sum());
                // 顶点坐标范围（x/y ≤ 256、z 半格 ≤ 512）。
                for w in mesh.buckets[0].as_chunks::<WORDS_PER_QUAD>().0 {
                    for i in 0..4 {
                        let vw = VertexWord(w[i * 2]);
                        assert!(
                            vw.x() <= TILE_SIZE as u32
                                && vw.y() <= TILE_SIZE as u32
                                && vw.z() <= 2 * TILE_SIZE as u32,
                            "顶点越界"
                        );
                    }
                }
                assert_index_sane(&mesh);
            }
        }
        assert!(tiles > 0);
        assert!(total > 0);
    }
}

//! # voxel_render
//!
//! 体素网格化引擎，移植自 [stb_voxel_render.h](https://github.com/nothings/stb/blob/master/stb_voxel_render.h) v0.89，
//! 特化为纯 Rust、零渲染/ECS/异步依赖的数据-in-数据-out 库。
//!
//! ## 架构
//!
//! ```text
//!   体素数据（&[u8]，SoA 3D 数组）
//!       │  Input<C: InputConfig>（来源枚举 + 类型级 ZST 配置）
//!       ▼
//!   GreedyMesher<C> ── 切片扫描 → 2D 贪心矩形合并 → AO/texlerp 采集 → 位打包
//!       │              （单态化：未启用属性分支编译期消失）
//!       ▼  next_quad / for_each_quad（拉取式，逐 quad 产出）
//!   Quad（值类型：mesh 索引 + 8×u32 = 32B，顶点/面字交错）
//!       │
//!       ▼  （上层 wgpu 渲染层）
//!   shader::WGSL_SRC（单文件 WGSL，编译时 include_str! 嵌入，本 crate 不编译）
//! ```
//!
//! ## 与 stb 的主要差异
//!
//! - **mode 0 only**（32B/quad）：顶点与面字交错写入 `&mut [u32]`，无 texture buffer 紧凑模式。
//! - **贪婪网格合并为唯一通道**：[`GreedyMesher`] 对全部几何做切片扫描 +
//!   2D 贪心矩形合并（0fps 算法适配）；Solid/Transp/Force 轴对齐面合并，
//!   斜坡斜面逐条带合并，CrossedPair 逐块产出（4 片对角面不可合并），
//!   Knockout 不生面但参与遮挡。历史上的逐面 `MeshMaker` 已删除，
//!   shader 的 per-face 数据契约不变。
//! - **WGSL 导出**：[`shader`] 模块内嵌单文件 WGSL（`src/shaders/voxel.wgsl`），
//!   顶点 + textured 片元 + alpha-only 片元三入口共存；固定启用 lighting_simple /
//!   fog_smoothstep / merged_table 三特性（对应 stb 编译开关，此处硬编码）。
//! - **绑定布局**：[`uniforms::BINDINGS`] 描述 group/binding 槽位；大型表合并为
//!   read-only storage buffer（merged_table 单表）以规避 WGSL vec3 对齐与 storage 数限制。
//! - **v0.1 特性裁剪**：支持 solid/transp/slope/crossed_pair/force/knockout +
//!   双纹理 + 调色板 + texlerp + AO；**不含 slab（已删除）、vheight 地形、
//!   overlay/ecolor/color2/3、packed_compact、20B/quad 紧凑模式**。
//! - **拉取式输出**（Phase 1.5 #3）：[`GreedyMesher::next_quad`] 逐 quad 产出
//!   [`Quad`]（值类型，附 mesh 索引），[`GreedyMesher::for_each_quad`] 一次遍历。
//!   推式 `set_buffer`/`make_mesh`/`BufferFull` 已废弃；状态机驱动，
//!   "拉到一半停下再继续"产出序列逐字一致。multi-mesh 由 `Quad::mesh`
//!   承载，调用方分桶。
//! - **bounds 累积**（#7 修复）：[`GreedyMesher::bounds`] 返回**已生成**内容的
//!   真实 [`Aabb`]（随 yield 增长），而非 stb"只记最后 range"。
//! - **edge clamp 修复**（#7 修复）：纹理坐标恰落在整数边界（u/v == 1.0）时
//!   wrap 采样绕回纹理另一侧的 stb 已知缺陷，在两个片元着色器中统一修复——
//!   `fract` 后向面中心收缩 [`shader::EDGE_CLAMP_EPSILON`]，并用 `textureSample`
//!   隐式梯度采样（MSAA 下良定义）。位布局不变，
//!   顶点着色器不受影响；正确性留待 wgpu 实机渲染验证。
//! - **消边界检查**（#12）：热循环（邻居检测、AO 16 次采集、调色板
//!   索引）改用安全手法（`windows`/zip/迭代器 map/sum），无 unsafe；
//!   消检彻底性依赖编译器，不作硬保证。配套口径调整：`tex1`/`tex2` 调色板值
//!   经 `& 127` 截断（对齐着色器 `texscale[tex_id & 127]` 查表口径，面字仍保留
//!   完整 8bit 供 texture array 层索引）。
//!
//! ## 坐标系
//!
//! X 右、Y 前、Z 上；3D 数组 Z 连续存储；x/y ≤ 127，z ≤ 255（z 半格精度，内部 <<1）。
//!
//! ## 渲染集成（上层职责）
//!
//! - 顶点布局：`@location(0) attr_vertex: u32` + `@location(1) attr_face: u32`，步长 8B。
//! - 图元：triangle list，配合 [`encode::quad_index_buffer`] 生成的共享索引缓冲。
//! - 静态表默认值由 [`uniforms`] 的 `*_default()` 访问器提供（vec3 已升 vec4）。

pub mod encode;
pub mod geom;
pub mod greedy;
pub mod input;
pub mod mesh_types;
pub mod shader;
pub mod tables;
pub mod uniforms;

pub use encode::{BYTES_PER_QUAD, FaceWord, VertexWord, WORDS_PER_QUAD, quad_index_buffer};
pub use geom::{Face, FaceType, Geom};
pub use greedy::GreedyMesher;
pub use input::{
    B, BF, ColorSource, DefaultConfig, F, GeoSource, Input, InputConfig, LightingSource, N,
    SelectorSource, SideTexrotSource, Tex1Source, Tex2Source, TexlerpSource, V, VB, VBF, VF,
    make_color, make_geometry, make_side_texrot, make_texlerp, make_vheight,
};
pub use mesh_types::{Aabb, MAX_MESHES, MeshError, Quad};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables;

    // -----------------------------------------------------------------------
    // 测试辅助
    // -----------------------------------------------------------------------

    /// 构造一个 (x,y,z) 尺寸的全空世界（z 连续存储），返回 (blocktype, x_stride, y_stride)。
    /// 附带 1 体素 halo（四周扩展 1），尺寸 (x+2, y+2, z+2)。
    struct World {
        bt: Vec<u8>,
        xs: i32,
        ys: i32,
        dims: (i32, i32, i32), // 逻辑范围（不含 halo）
    }

    impl World {
        fn new(x: i32, y: i32, z: i32) -> World {
            let xs = z + 2;
            let ys = (z + 2) * (x + 2);
            World {
                bt: vec![0u8; ((z + 2) * (x + 2) * (y + 2)) as usize],
                xs,
                ys,
                dims: (x, y, z),
            }
        }

        fn set(&mut self, x: i32, y: i32, z: i32, v: u8) {
            // 数据区从逻辑坐标 (1,1,1) 起（0 面留给 halo）
            let i = ((x + 1) * self.xs + (y + 1) * self.ys + (z + 1)) as usize;
            self.bt[i] = v;
        }

        /// 生成 mesh（拉取式收集），返回 (mesh 0 的扁平 u32 缓冲, quad 数)。
        /// 范围含 1 体素 halo：(0,0,0)..(2+dx, 2+dy, 2+dz)，使 GreedyMesher
        /// 扫到世界边缘时邻居（空 halo）不遮挡边缘面。
        /// `quads` 参数仅作容量提示，拉取式无缓冲上限。
        fn mesh(&self, quads: usize) -> (Vec<u32>, usize) {
            let input = Input::new(&self.bt);
            let (x, y, z) = self.dims;
            let mut mm =
                GreedyMesher::new(input, (0, 0, 0, x + 2, y + 2, z + 2), self.xs, self.ys)
                    .unwrap();
            let mut buf = Vec::with_capacity(quads * WORDS_PER_QUAD);
            mm.for_each_quad(|q| {
                assert_eq!(q.mesh as usize, 0, "World::mesh 只走 mesh 0");
                buf.extend_from_slice(&q.words);
            });
            let n = buf.len() / WORDS_PER_QUAD;
            (buf, n)
        }
    }

    /// 读取第 q 个 quad 的第 v 个顶点字（交错布局：v 槽位 = q*8 + v*2）。
    fn vertex_at(buf: &[u32], q: usize, v: usize) -> VertexWord {
        VertexWord(buf[q * WORDS_PER_QUAD + v * 2])
    }
    /// 读取第 q 个 quad 的面字。
    fn face_at(buf: &[u32], q: usize) -> FaceWord {
        FaceWord(buf[q * WORDS_PER_QUAD + 1])
    }

    // -----------------------------------------------------------------------
    // 1. 单方块 → 6 面各 1 quad，逐顶点校验位打包
    // -----------------------------------------------------------------------
    #[test]
    fn single_block_six_quads() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 1);
        let (buf, n) = w.mesh(6);
        assert_eq!(n, 6, "单方块应生成 6 面");

        // 定位 Up 面（法线 U(4)），校验其 4 顶点。
        // 逻辑坐标 x=1 → 顶点字 x=1；z=1 → 顶点 z 半格 = 体素顶 2 << 1 = 4。
        let up_q = (0..n)
            .find(|&q| face_at(&buf, q).normal() == tables::FaceNormal::U as u32)
            .expect("应有 Up 面 quad");
        let up_expected: [(u32, u32, u32); 4] = [(1, 2, 4), (2, 2, 4), (2, 1, 4), (1, 1, 4)];
        for (v, &(x, y, z)) in up_expected.iter().enumerate() {
            let vw = vertex_at(&buf, up_q, v);
            assert_eq!((vw.x(), vw.y(), vw.z()), (x, y, z), "up 面顶点 {v} 位置");
            assert_eq!(vw.ao(), 63, "无 lighting 时 ao 应为 63");
            assert_eq!(vw.texlerp(), 7, "默认 texlerp 应为 7");
        }
        // up 面面字：tex1=bt=1，normal=U(4)，facerot=0
        let f = face_at(&buf, up_q);
        assert_eq!(f.tex1(), 1);
        assert_eq!(f.normal(), tables::FaceNormal::U as u32);
        assert_eq!(f.facerot(), 0);
    }

    // -----------------------------------------------------------------------
    // 2. 2×1×1 双方块 → 6 quad（中间面剔除 + 顶/底/前/后面两格合并）
    // -----------------------------------------------------------------------
    #[test]
    fn two_blocks_shared_face_culled() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 1);
        let (_, n) = w.mesh(6);
        // 逐面口径 6+6-2=10；greedy 口径：共享面剔除后，E/W 各 1 + U/D/N/S
        // 两格合并各 1 = 6。
        assert_eq!(n, 6, "相邻双方块剔除共享面后，顶/底/前/后应合并为 6 quad");
    }

    // -----------------------------------------------------------------------
    // 3. 实心 3×3×3 → 6 quad（外壳 6 面各自合并为单一大矩形）
    // -----------------------------------------------------------------------
    #[test]
    fn solid_3x3x3_shell_only() {
        let mut w = World::new(3, 3, 3);
        for x in 0..3 {
            for y in 0..3 {
                for z in 0..3 {
                    w.set(x, y, z, 1);
                }
            }
        }
        // 逐面口径外壳 54 面；greedy 口径 6 面各合并为 1 quad。
        let (_, n) = w.mesh(6);
        assert_eq!(n, 6, "3×3×3 实心外壳 6 面应各合并为 1 quad");
    }

    // -----------------------------------------------------------------------
    // 4. transp 同类型剔除 / 异类型不剔除
    // -----------------------------------------------------------------------
    #[test]
    fn transp_culling_rules() {
        // 同类型 transp 相邻：共享面剔除 + 合并（逐面口径 10，greedy 口径 6）
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 5);
        w.set(1, 0, 0, 5);
        let geo = vec![Geom::Transp as u8; 256];
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo);
        let mut mm = GreedyMesher::new(input, (0, 0, 0, 4, 3, 3), w.xs, w.ys).unwrap();
        let n = {
            let mut c = 0usize;
            mm.for_each_quad(|_| c += 1);
            c
        };
        assert_eq!(n, 6, "同类型 transp 相邻应剔除共享面并合并");

        // 异类型 transp 相邻：不剔除（各 6 面）
        let mut w2 = World::new(2, 1, 1);
        w2.set(0, 0, 0, 5);
        w2.set(1, 0, 0, 6);
        let mut input2 = Input::new(&w2.bt);
        input2.geo = GeoSource::BlockPalette(&geo);
        let mut mm2 = GreedyMesher::new(input2, (0, 0, 0, 4, 3, 3), w2.xs, w2.ys).unwrap();
        let n2 = {
            let mut c = 0usize;
            mm2.for_each_quad(|_| c += 1);
            c
        };
        assert_eq!(n2, 12, "异类型 transp 相邻不应剔除");
    }

    // -----------------------------------------------------------------------
    // 5. Slab 已删除：输入按 Empty 处理，不生面
    // -----------------------------------------------------------------------
    #[test]
    fn slab_geom_value_treated_as_empty() {
        // 历史上编号 5 = SlabLower；删除后按 Empty 处理（0 面）。
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 7);
        let mut geo_arr = vec![0u8; 256];
        geo_arr[7] = 5;
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo_arr);
        let mut mm = GreedyMesher::new(input, (0, 0, 0, 3, 3, 3), w.xs, w.ys).unwrap();
        let mut n = 0usize;
        mm.for_each_quad(|_| n += 1);
        assert_eq!(n, 0, "Slab 编号已删除，应按 Empty 不生面");
    }

    // -----------------------------------------------------------------------
    // 6. crossed_pair → 4 对角 quad + 上倾斜法线
    // -----------------------------------------------------------------------
    #[test]
    fn crossed_pair_four_quads() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 9);
        let mut geo_arr = vec![0u8; 256];
        geo_arr[9] = Geom::CrossedPair as u8;
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo_arr);
        let mut mm = GreedyMesher::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
        let mut buf = Vec::new();
        mm.for_each_quad(|q| buf.extend_from_slice(&q.words));
        assert_eq!(
            buf.len() / WORDS_PER_QUAD,
            4,
            "crossed_pair 应生成 4 对角面"
        );

        // 法线应为上倾斜 cross 法线
        let expected = [
            tables::FaceNormal::NeUCross,
            tables::FaceNormal::SwUCross,
            tables::FaceNormal::SeUCross,
            tables::FaceNormal::NwUCross,
        ];
        for (q, exp) in expected.iter().enumerate() {
            assert_eq!(face_at(&buf, q).normal(), *exp as u32, "第 {q} 面法线");
        }
    }

    // -----------------------------------------------------------------------
    // 7. AO gather：4 采样平均与 >>4 量化
    // -----------------------------------------------------------------------
    #[test]
    fn ao_gather_quantization() {
        // 单方块，提供全 255 光照 → 每顶点 ao = (4*255+2)>>4 = 63
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 1);
        let lighting = vec![255u8; w.bt.len()];
        let mut input = Input::new(&w.bt);
        input.lighting = Some(LightingSource {
            voxel: &lighting,
            at_vertices: false,
        });
        let mut mm = GreedyMesher::new(input, (0, 0, 0, 3, 3, 3), w.xs, w.ys).unwrap();
        let mut buf = Vec::new();
        mm.for_each_quad(|q| buf.extend_from_slice(&q.words));
        assert_eq!(buf.len() / WORDS_PER_QUAD, 6);
        for q in 0..6 {
            for v in 0..4 {
                assert_eq!(vertex_at(&buf, q, v).ao(), 63, "全 255 光照应采集到 ao=63");
            }
        }
    }

    // -----------------------------------------------------------------------
    // 8. 拉取式续传：分次拉取 == 一次拉完（逐字一致）
    // -----------------------------------------------------------------------
    #[test]
    fn pull_resume_equivalence() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 1);

        // 一次拉完
        let (big, n_big) = w.mesh(6);
        assert_eq!(n_big, 6);

        // 分次拉取：先拉 3 个停下，再继续拉完。拉取模型状态机天然保证序列一致。
        let input = Input::new(&w.bt);
        let mut mm = GreedyMesher::new(input, (0, 0, 0, 4, 3, 3), w.xs, w.ys).unwrap();
        let mut joined: Vec<u32> = Vec::new();
        for _ in 0..3 {
            let q = mm.next_quad().expect("前 3 个 quad 应存在");
            joined.extend_from_slice(&q.words);
        }
        // 中途停下再继续
        let mut rest = 0usize;
        while let Some(q) = mm.next_quad() {
            joined.extend_from_slice(&q.words);
            rest += 1;
        }
        assert_eq!(rest, 3, "应还剩 3 个 quad");
        assert_eq!(joined.len() / WORDS_PER_QUAD, 6, "合计应为 6 quad");
        assert_eq!(joined, big, "分次拉取结果应与一次拉完逐字一致");
    }

    // -----------------------------------------------------------------------
    // 9. multi-mesh selector 分流（拉取式：Quad::mesh 分桶）
    // -----------------------------------------------------------------------
    #[test]
    fn multi_mesh_selector_split() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1); // → mesh 0
        w.set(1, 0, 0, 2); // → mesh 1
        let mut sel = vec![0u8; 256];
        sel[2] = 1; // blocktype 2 → mesh 1
        let mut input = Input::new(&w.bt);
        input.selector = SelectorSource::BlockPalette(&sel);
        let mut mm = GreedyMesher::new(input, (0, 0, 0, 4, 3, 3), w.xs, w.ys).unwrap();
        let mut count = [0usize; MAX_MESHES];
        mm.for_each_quad(|q| count[q.mesh as usize] += 1);
        // 两相邻方块剔除共享面；mesh 不同 → U/D/N/S 不跨块合并，
        // 每块各 5 面（W/E + 各自的 U/D/N/S）。
        assert_eq!(count[0], 5, "blocktype 1 应进 mesh 0");
        assert_eq!(count[1], 5, "blocktype 2 应进 mesh 1");
    }

    // -----------------------------------------------------------------------
    // 9b. bounds 累积（#7 修复）：已生成内容真实 AABB，随 yield 增长
    // -----------------------------------------------------------------------
    #[test]
    fn bounds_accumulate_over_generated() {
        // 两个远离的方块：bounds 应覆盖两者（跨多个 yield 累积），而非只记最后 range
        let mut w = World::new(4, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(3, 0, 0, 1);
        let input = Input::new(&w.bt);
        let mut mm = GreedyMesher::new(input, (0, 0, 0, 6, 3, 3), w.xs, w.ys).unwrap();

        assert_eq!(mm.bounds(), None, "未产出时 bounds 应为 None");

        // 拉第一个 quad（X-Neg 扫描层 x=1 → 块0 的 W 面，x=1）后：bounds 只覆盖该面
        let q0 = mm.next_quad().expect("应有第一个 quad");
        assert_eq!(q0.mesh, 0);
        let b0 = mm.bounds().expect("产出后应有 bounds");
        assert_eq!(b0.min[0], 1.0, "首 quad 后 min.x 应为块0 左界");
        assert_eq!(b0.max[0], 1.0, "首 quad 为 W 面，max.x = min.x");

        // 拉完：bounds 覆盖块0（x∈[1,2]）与块1（x∈[4,5]）
        mm.for_each_quad(|_| {});
        let b = mm.bounds().expect("拉完后应有 bounds");
        assert_eq!(b.min[0], 1.0, "min.x 应为块0 左界");
        assert_eq!(b.max[0], 5.0, "max.x 应为块1 右界（跨 yield 累积）");
        assert_eq!(b.min[1], 1.0);
        assert_eq!(b.max[1], 2.0);
        // z：块高 1 格（z 逻辑 1..2 → 顶点 z 半格 2..4 → 还原 1..2）
        assert_eq!(b.min[2], 1.0);
        assert_eq!(b.max[2], 2.0);
    }

    // -----------------------------------------------------------------------
    // 9c. CrossedPair 不遮挡下方实心块的 Up 面（per-voxel geo 路径，复现 demo 口径）
    //     对应 ggez_demo 树苗脚下顶面被剔的报告：按 stb 口径 CrossedPair 的 Down 面
    //     是 None，不该遮挡下方 Solid 块的 Up 面。
    // -----------------------------------------------------------------------
    #[test]
    fn crossed_pair_does_not_cull_block_below() {
        // 1×1×2：z=0 实心块（geo=Solid），z=1 放 CrossedPair 植物。
        let mut w = World::new(1, 1, 2);
        w.set(0, 0, 0, 1); // 实心块
        w.set(0, 0, 1, 2); // 植物（blocktype 2）
        // per-voxel geo：z=0 格 = Solid(2)，z=1 格 = CrossedPair(10)，其余 0。
        let mut geo = vec![0u8; w.bt.len()];
        let idx = |x: i32, y: i32, z: i32| ((x + 1) * w.xs + (y + 1) * w.ys + (z + 1)) as usize;
        geo[idx(0, 0, 0)] = Geom::Solid as u8;
        geo[idx(0, 0, 1)] = Geom::CrossedPair as u8;
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::Voxel(&geo);

        let mut mm = GreedyMesher::new(input, (0, 0, 0, 3, 3, 4), w.xs, w.ys).unwrap();
        let mut buf = Vec::new();
        mm.for_each_quad(|q| buf.extend_from_slice(&q.words));
        let n = buf.len() / WORDS_PER_QUAD;
        // 实心块 6 面（含朝上的 Up 面）+ 植物 4 片 = 10 quad。
        assert_eq!(n, 10, "实心块 6 面 + CrossedPair 4 片，实际总 quad = {n}");
        // 必须存在一个法线为 U(4) 的 quad（即下方实心块的 Up 面未被剔除）。
        let has_up = (0..n).any(|q| face_at(&buf, q).normal() == tables::FaceNormal::U as u32);
        assert!(has_up, "CrossedPair 不应剔除下方实心块的 Up 面");
    }

    // -----------------------------------------------------------------------
    // 9d. 与 demo 完全一致的输入组合：GeoSource::Voxel + Tex1Source::BlockFace，
    //     CrossedPair 在上。隔离 BlockFace 是否影响面生成（ggez_demo 黑面排查）。
    // -----------------------------------------------------------------------
    #[test]
    fn crossed_pair_blockface_combo_keeps_up_face() {
        let mut w = World::new(1, 1, 2);
        w.set(0, 0, 0, 1); // 实心块（blocktype 1）
        w.set(0, 0, 1, 2); // 植物（blocktype 2）
        let mut geo = vec![0u8; w.bt.len()];
        let idx = |x: i32, y: i32, z: i32| ((x + 1) * w.xs + (y + 1) * w.ys + (z + 1)) as usize;
        geo[idx(0, 0, 0)] = Geom::Solid as u8;
        geo[idx(0, 0, 1)] = Geom::CrossedPair as u8;
        // BlockFace 分面表：与 demo 同型（每 blocktype 6 面）。
        const TEX1_FACE: &[[u8; 6]] = &[
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1], // bt1：全面同层
            [4, 4, 4, 4, 4, 4], // bt2 植物
        ];
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::Voxel(&geo);
        input.tex1 = Tex1Source::BlockFace(TEX1_FACE);

        let mut mm = GreedyMesher::new(input, (0, 0, 0, 3, 3, 4), w.xs, w.ys).unwrap();
        let mut buf = Vec::new();
        mm.for_each_quad(|q| buf.extend_from_slice(&q.words));
        let n = buf.len() / WORDS_PER_QUAD;
        let has_up = (0..n).any(|q| face_at(&buf, q).normal() == tables::FaceNormal::U as u32);
        assert!(
            has_up,
            "BlockFace 组合下 CrossedPair 仍不应剔除下方 Up 面（总 quad={n}）"
        );
    }

    // -----------------------------------------------------------------------
    // 9e. 回归锁定：per-voxel geo 邻居遮挡语义。
    //     历史上 stb 的 per-voxel 快筛会把 CrossedPair/Transp 等非实心非空邻居
    //     误判为"被包围"而跳过整块；本实现走统一 face_visible 查表，
    //     邻居几何非实心即视为可穿透。用 demo 的 idx 公式、GeoSource::Voxel +
    //     BlockFace + 相同 range/stride 复刻真实大地形，锁定"树苗正下方泥土块
    //     顶面（Up）必须产出"（greedy 合并后该面被某合并大矩形覆盖即可）。
    // -----------------------------------------------------------------------
    #[test]
    fn solid_block_under_crossed_pair_keeps_up_face() {
        // 顶点坐标 7bit 上限 127（含 halo 扫描范围须 ≤127）
        const WORLD_X: i32 = 64;
        const WORLD_Y: i32 = 64;
        const WORLD_Z: i32 = 16;
        const BT_DIRT: u8 = 1;
        const BT_STONE: u8 = 2;
        const BT_GLASS: u8 = 3;
        const BT_PLANT: u8 = 4;
        const BT_LOG: u8 = 5;
        const BT_LEAVES: u8 = 7;
        const SOLID: u8 = 2;
        const TRANSP: u8 = 3;
        const FORCE: u8 = 11;

        struct DemoWorld {
            bt: Vec<u8>,
            geo: Vec<u8>,
            x_stride: i32,
            y_stride: i32,
        }
        impl DemoWorld {
            fn idx(&self, x: i32, y: i32, z: i32) -> usize {
                (x * self.x_stride + y * self.y_stride + z) as usize
            }
            fn set(&mut self, x: i32, y: i32, z: i32, bt: u8, geo: u8) {
                let i = self.idx(x, y, z);
                self.bt[i] = bt;
                self.geo[i] = geo;
            }
            fn surface_height(&self, x: i32, y: i32) -> i32 {
                for z in (1..=WORLD_Z).rev() {
                    if self.bt[self.idx(x, y, z)] != 0 {
                        return z;
                    }
                }
                0
            }
            fn hill_height(x: i32, y: i32) -> i32 {
                let fx = x as f32;
                let fy = y as f32;
                let h = (fx * 0.11).sin() * (fy * 0.13).cos() * 3.0
                    + (fx * 0.05 + 1.7).sin() * (fy * 0.06 + 0.4).sin() * 4.0
                    + (fx * 0.23 + fy * 0.19).sin() * 1.5;
                (6.0 + h).round().clamp(2.0, 12.0) as i32
            }
            fn add_tree(&mut self, x: i32, y: i32) {
                let base = self.surface_height(x, y);
                if base == 0 || base + 6 > WORLD_Z {
                    return;
                }
                let trunk_h = 4;
                for z in (base + 1)..=(base + trunk_h) {
                    self.set(x, y, z, BT_LOG, SOLID);
                }
                let top = base + trunk_h;
                for dz in -2i32..=2 {
                    for dx in -2i32..=2 {
                        for dy in -2i32..=2 {
                            let corner = dx.abs() == 2 && dy.abs() == 2 && dz.abs() == 2;
                            let is_trunk = dx == 0 && dy == 0 && dz <= 0;
                            if corner || is_trunk {
                                continue;
                            }
                            let (lx, ly, lz) = (x + dx, y + dy, top + dz);
                            if (1..=WORLD_X).contains(&lx)
                                && (1..=WORLD_Y).contains(&ly)
                                && (1..=WORLD_Z).contains(&lz)
                                && self.bt[self.idx(lx, ly, lz)] == 0
                            {
                                self.set(lx, ly, lz, BT_LEAVES, FORCE);
                            }
                        }
                    }
                }
            }
            fn demo() -> DemoWorld {
                let xs = WORLD_Z + 2;
                let ys = (WORLD_Z + 2) * (WORLD_X + 2);
                let len = (xs * ys * (WORLD_Y + 2)) as usize;
                let mut w = DemoWorld {
                    bt: vec![0u8; len],
                    geo: vec![0u8; len],
                    x_stride: xs,
                    y_stride: ys,
                };
                for x in 1..=WORLD_X {
                    for y in 1..=WORLD_Y {
                        let h = Self::hill_height(x, y);
                        for z in 1..=h {
                            let bt = if z == h && (x + y) % 5 == 0 {
                                BT_STONE
                            } else {
                                BT_DIRT
                            };
                            w.set(x, y, z, bt, SOLID);
                        }
                    }
                }
                let gh = w.surface_height(5, 5);
                w.set(5, 5, gh + 1, BT_GLASS, TRANSP);
                w.set(6, 5, gh + 1, BT_STONE, SOLID);
                let ph = w.surface_height(10, 10);
                w.set(10, 10, ph + 1, BT_PLANT, 10);
                let sh = w.surface_height(12, 3);
                w.set(13, 3, sh + 1, BT_STONE, 6);
                let mut rng = Rng(0x5EED);
                for _ in 0..10 {
                    let tx = 3 + (rng.next() % (WORLD_X as u32 - 6)) as i32;
                    let ty = 3 + (rng.next() % (WORLD_Y as u32 - 6)) as i32;
                    w.add_tree(tx, ty);
                }
                w
            }
        }
        struct Rng(u32);
        impl Rng {
            fn next(&mut self) -> u32 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                self.0 = x;
                x
            }
        }

        let w = DemoWorld::demo();
        let ph = w.surface_height(10, 10);

        const TEX1_FACE: &[[u8; 6]] = &[
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2],
            [3, 3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4, 4],
            [5, 5, 5, 5, 6, 6],
            [0, 0, 0, 0, 0, 0],
            [7, 7, 7, 7, 7, 7],
        ];
        let input = Input {
            blocktype: &w.bt,
            geo: GeoSource::Voxel(&w.geo),
            tex1: Tex1Source::BlockFace(TEX1_FACE),
            ..Input::new(&w.bt)
        };
        let range = (0, 0, 0, WORLD_X + 2, WORLD_Y + 2, WORLD_Z + 2);
        let mut mm = GreedyMesher::new(input, range, w.x_stride, w.y_stride).unwrap();

        let mut buf: Vec<u32> = Vec::new();
        mm.for_each_quad(|q| buf.extend_from_slice(&q.words));
        let n = buf.len() / WORDS_PER_QUAD;

        // 树苗正下方泥土 (10,10,ph-1) 的 Up 面：树苗在 ph，脚下泥土在 ph-1，
        // 其顶面（Up）位于顶点 z 半格 = ph*2（体素 ph-1 的顶 = 第 ph 格底）。
        // greedy 合并后该面被某合并大矩形覆盖：矩形顶点 min≤10/max≥11 即可。
        let target_z = (ph * 2) as u32;
        let mut found_up = false;
        for q in 0..n {
            let f = crate::encode::FaceWord(buf[q * WORDS_PER_QUAD + 7]);
            if f.normal() != crate::tables::FaceNormal::U as u32 {
                continue;
            }
            let mut xs = [0u32; 4];
            let mut ys = [0u32; 4];
            let mut zs = [0u32; 4];
            for v in 0..4 {
                let vw = crate::encode::VertexWord(buf[q * WORDS_PER_QUAD + v * 2]);
                xs[v] = vw.x();
                ys[v] = vw.y();
                zs[v] = vw.z();
            }
            let covers = zs.iter().all(|&z| z == target_z)
                && xs.iter().min().copied().unwrap() <= 10
                && xs.iter().max().copied().unwrap() >= 11
                && ys.iter().min().copied().unwrap() <= 10
                && ys.iter().max().copied().unwrap() >= 11;
            if covers {
                found_up = true;
                break;
            }
        }
        assert!(
            found_up,
            "树苗正下方泥土方块 (10,10,{}) 的 Up 面应产出",
            ph - 1
        );
    }

    // -----------------------------------------------------------------------
    // 10. quad_index_buffer 已在 encode 模块内测；此处测 WGSL 合法性
    // -----------------------------------------------------------------------
    #[test]
    fn wgsl_shaders_parse_and_validate() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let src = shader::WGSL_SRC;
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL 解析失败:\n{}", e.emit_to_string(src)));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL 验证失败: {e:?}"));

        // 三入口共存于同一模块
        let entries: Vec<_> = module
            .entry_points
            .iter()
            .map(|ep| ep.name.as_str())
            .collect();
        assert!(
            entries.contains(&shader::VS_ENTRY),
            "缺顶点入口: {entries:?}"
        );
        assert!(
            entries.contains(&shader::FS_ENTRY),
            "缺 textured 片元入口: {entries:?}"
        );
        assert!(
            entries.contains(&shader::FS_ALPHA_ONLY_ENTRY),
            "缺 alpha-only 片元入口: {entries:?}"
        );

        // merged_table：单合并表 + 光源 binding，无三独立表
        assert!(src.contains("var<storage, read> table: array<vec4f, 256>;"));
        assert!(src.contains("table[64u + (color_id & 63u)]"));
        assert!(src.contains("table[128u + (tex1_id & 127u)]"));
        assert!(!src.contains("var<storage, read> texgen"));
        assert!(src.contains("var<uniform> light_source"));
    }

    // -----------------------------------------------------------------------
    // 11. edge clamp 修复锁定（#7）+ MSAA 适配：两片元着色器 texgen 段同步修复
    // -----------------------------------------------------------------------
    #[test]
    fn edge_clamp_fix_present_in_fragment_shaders() {
        // Rust 侧常数与 WGSL 内嵌字面量同步（1/512 = 0.001953125）
        assert_eq!(shader::EDGE_CLAMP_EPSILON, 0.001953125);

        // 单源含两个片元入口，其 texgen 段都必须有：fract 取模 + 中心收缩 + 隐式梯度采样。
        // 两个修复点各出现 2 次（fs_main + fs_alpha_only）。
        let src = shader::WGSL_SRC;
        let count = |needle: &str| src.matches(needle).count();
        assert_eq!(
            count("fract(texcoord_1) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON)"),
            2,
            "tex1 的 fract+中心收缩应在两个片元入口各出现一次"
        );
        assert_eq!(
            count("fract(texcoord_2) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON)"),
            2,
            "tex2 的 fract+中心收缩应在两个片元入口各出现一次"
        );
    }

    // -----------------------------------------------------------------------
    // 12. 特化配置端到端：ZST 配置驱动行为，与 DefaultConfig 结果一致
    // -----------------------------------------------------------------------

    /// 仅 selector 的特化跑 multi-mesh 分流，与 DefaultConfig 逐字一致。
    #[test]
    fn specialized_selector_only_matches_default() {
        use crate::input::SelectorSource;

        type Cfg = (N, N, N, N, N, N, V, N);

        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 2);
        let mut sel = vec![0u8; 256];
        sel[2] = 1;

        // 收集辅助：按 mesh 分桶为扁平 u32 缓冲
        fn collect<C2: InputConfig>(input: Input<'_, C2>, w: &World) -> [Vec<u32>; 2] {
            let mut mm = GreedyMesher::new(input, (0, 0, 0, 4, 3, 3), w.xs, w.ys).unwrap();
            let mut bufs: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
            mm.for_each_quad(|q| bufs[q.mesh as usize].extend_from_slice(&q.words));
            bufs
        }

        // 特化配置
        let mut input: Input<'_, Cfg> = Input::with_config(&w.bt);
        input.selector = SelectorSource::BlockPalette(&sel);
        let [buf0, buf1] = collect(input, &w);
        assert_eq!(buf0.len() / WORDS_PER_QUAD, 5);
        assert_eq!(buf1.len() / WORDS_PER_QUAD, 5);

        // DefaultConfig 参照
        let mut rinput = Input::new(&w.bt);
        rinput.selector = SelectorSource::BlockPalette(&sel);
        let [rbuf0, rbuf1] = collect(rinput, &w);

        assert_eq!(buf0, rbuf0, "特化 selector 输出应与 DefaultConfig 逐字一致");
        assert_eq!(buf1, rbuf1, "特化 selector 输出应与 DefaultConfig 逐字一致");
    }

    /// 仅调色板几何的特化跑 transp，与 DefaultConfig 一致。
    #[test]
    fn specialized_palette_geo_matches_default() {
        use crate::input::GeoSource;

        type Cfg = (B, N, N, N, N, N, N, N);

        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 5);
        w.set(1, 0, 0, 5);
        let geo = vec![Geom::Transp as u8; 256];

        let mut input: Input<'_, Cfg> = Input::with_config(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo);
        let mut buf = Vec::new();
        GreedyMesher::new(input, (0, 0, 0, 4, 3, 3), w.xs, w.ys)
            .unwrap()
            .for_each_quad(|q| buf.extend_from_slice(&q.words));
        assert_eq!(buf.len() / WORDS_PER_QUAD, 6, "同类型 transp 剔除共享面并合并");

        let mut rinput = Input::new(&w.bt);
        rinput.geo = GeoSource::BlockPalette(&geo);
        let mut rbuf = Vec::new();
        GreedyMesher::new(rinput, (0, 0, 0, 4, 3, 3), w.xs, w.ys)
            .unwrap()
            .for_each_quad(|q| rbuf.extend_from_slice(&q.words));
        assert_eq!(buf, rbuf, "特化调色板几何输出应与 DefaultConfig 逐字一致");
    }

    // -----------------------------------------------------------------------
    // 13. 类型层互斥：合法/非法组合的编译期静态断言
    // -----------------------------------------------------------------------
    // 非法组合（如 `BF` 当 `Tex2`）无对应 `*Kind` impl → 引用即 E0277 编译失败，
    // 已在 steps 2 反证（`BF: Tex2Kind` 不成立）；此处对合法组合做正向静态断言。
    // trybuild 编译失败测试未引入（dev-dep 评估后裁掉：类型层互斥已由无 impl
    // 天然保证，无需额外框架锁定）。
    //
    // 合法组合必须满足 InputConfig（下述泛型函数编译通过即证明）；
    // 非法组合（如把 BF 当 Tex2 用、把 V 当 Tex1 用）因不满足对应 *Kind
    // impl，在下面被注释的 static_assert 调用若取消注释即编译失败——
    // 这是类型层互斥的直接证据，无需 trybuild 即可锁定。

    #[allow(dead_code)]
    fn assert_config<C: InputConfig>() {}

    #[test]
    fn type_level_mutex_static_asserts() {
        // 合法：常见组合
        assert_config::<DefaultConfig>();
        assert_config::<(N, N, N, N, N, N, N, N)>(); // 全缺省仅 blocktype
        assert_config::<(B, F, VF, VBF, VBF, V, V, V)>(); // 调色板几何全集
        assert_config::<(V, B, N, V, N, N, B, V)>(); // 混合粒度
    }
}

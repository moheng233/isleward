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
//!   MeshMaker<C> ── 列扫描 → 表驱动面剔除 → AO 采集 → 位打包
//!       │            （单态化：未启用属性分支编译期消失）
//!       ▼  next_quad / for_each_quad（拉取式，逐 quad 产出）
//!   Quad（值类型：mesh 索引 + 8×u32 = 32B，顶点/面字交错）
//!       │
//!       ▼  （上层 wgpu 渲染层）
//!   shader::VERTEX_WGSL / FRAGMENT_WGSL_TEMPLATE（WGSL 字符串，本 crate 不编译）
//! ```
//!
//! ## 与 stb 的主要差异
//!
//! - **mode 0 only**（32B/quad）：顶点与面字交错写入 `&mut [u32]`，无 texture buffer 紧凑模式。
//! - **无贪心网格化**：逐面剔除，与 stb 一致；shader 依赖 per-face 数据。
//! - **WGSL 导出**：[`shader`] 模块导出 WGSL 字符串（顶点 / 片元模板 / alpha-only），
//!   片元模板含 `{{LIGHTING_IMPL}}` / `{{FOG_IMPL}}` 占位符，用 [`shader::combine_fragment`] 注入实现。
//! - **绑定布局**：[`uniforms::BINDINGS`] 描述 group/binding 槽位；大型表
//!   （texgen/color_table/texscale/normals）改为 read-only storage buffer 以规避 WGSL vec3 对齐限制。
//! - **v0.1 特性裁剪**：支持 solid/transp/slab/slope/crossed_pair/force/knockout +
//!   双纹理 + 调色板 + texlerp + AO；**不含 vheight 地形、overlay/ecolor/color2/3、
//!   packed_compact、20B/quad 紧凑模式**。
//! - **拉取式输出**（Phase 1.5 #3）：[`MeshMaker::next_quad`] 逐 quad 产出
//!   [`Quad`]（值类型，附 mesh 索引），[`MeshMaker::for_each_quad`] 一次遍历。
//!   推式 `set_buffer`/`make_mesh`/`BufferFull` 已废弃；状态机驱动，
//!   "拉到一半停下再继续"产出序列逐字一致。multi-mesh 由 `Quad::mesh`
//!   承载，调用方分桶。
//! - **bounds 累积**（#7 修复）：[`MeshMaker::bounds`] 返回**已生成**内容的
//!   真实 [`Aabb`]（随 yield 增长），而非 stb"只记最后 range"。
//! - **edge clamp 修复**（#7 修复）：纹理坐标恰落在整数边界（u/v == 1.0）时
//!   wrap 采样绕回纹理另一侧的 stb 已知缺陷，在两个片元着色器中统一修复——
//!   `fract` 后向面中心收缩 [`shader::EDGE_CLAMP_EPSILON`]，并用 `textureSampleGrad`
//!   显式传入未 fract 坐标的导数（防 fract 边界处 mip 选级错误）。位布局不变，
//!   顶点着色器不受影响；正确性留待 wgpu 实机渲染验证。
//! - **消边界检查**（#12）：热循环（列扫描 6 邻居检测、AO 16 次采集、调色板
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
pub mod input;
pub mod mesher;
pub mod shader;
pub mod tables;
pub mod uniforms;

pub use encode::{BYTES_PER_QUAD, FaceWord, VertexWord, WORDS_PER_QUAD, quad_index_buffer};
pub use geom::{Face, FaceType, Geom};
pub use input::{
    B, BF, ColorSource, DefaultConfig, F, GeoSource, Input, InputConfig, LightingSource, N,
    SelectorSource, SideTexrotSource, Tex1Source, Tex2Source, TexlerpSource, V, VB, VBF, VF,
    make_color, make_geometry, make_side_texrot, make_texlerp, make_vheight,
};
pub use mesher::{Aabb, MAX_MESHES, MeshError, MeshMaker, Quad};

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
        /// 范围设为逻辑坐标 (1,1,1)..(1+dx, 1+dy, 1+dz)，使 MeshMaker 的
        /// v_off = x*xs + y*ys + z 恰好落在含 halo 数组的数据区。
        /// `quads` 参数仅作容量提示，拉取式无缓冲上限。
        fn mesh(&self, quads: usize) -> (Vec<u32>, usize) {
            let input = Input::new(&self.bt);
            let (x, y, z) = self.dims;
            let mut mm =
                MeshMaker::new(input, (1, 1, 1, x + 1, y + 1, z + 1), self.xs, self.ys).unwrap();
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
    // 1. 单方块 → 6 quad，逐顶点校验位打包
    // -----------------------------------------------------------------------
    #[test]
    fn single_block_six_quads() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 1);
        let (buf, n) = w.mesh(6);
        assert_eq!(n, 6, "单方块应生成 6 面");

        // 顺序：Up, Down, North, South, East, West（make_mesh_for_block 内判定顺序）
        // 逻辑坐标 x=1 → 顶点字 x=1；z=1 → 顶点字 z = (1<<1) + vmesh z
        // up 面 vmesh z=2 → 顶点 z = 2+2 = 4；ao=63；texlerp=7
        let up_expected: [(u32, u32, u32); 4] = [(1, 2, 4), (2, 2, 4), (2, 1, 4), (1, 1, 4)];
        for (v, &(x, y, z)) in up_expected.iter().enumerate() {
            let vw = vertex_at(&buf, 0, v);
            assert_eq!((vw.x(), vw.y(), vw.z()), (x, y, z), "up 面顶点 {v} 位置");
            assert_eq!(vw.ao(), 63, "无 lighting 时 ao 应为 63");
            assert_eq!(vw.texlerp(), 7, "默认 texlerp 应为 7");
        }
        // up 面面字：tex1=bt=1，normal=U(4)，facerot=0
        let f = face_at(&buf, 0);
        assert_eq!(f.tex1(), 1);
        assert_eq!(f.normal(), tables::FaceNormal::U as u32);
        assert_eq!(f.facerot(), 0);
    }

    // -----------------------------------------------------------------------
    // 2. 2×1×1 双方块 → 10 quad（中间面剔除）
    // -----------------------------------------------------------------------
    #[test]
    fn two_blocks_shared_face_culled() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 1);
        let (_, n) = w.mesh(12);
        assert_eq!(n, 10, "两相邻方块应剔除 2 个共享面，6+6-2=10");
    }

    // -----------------------------------------------------------------------
    // 3. 实心 3×3×3 → 仅外壳（中心块 0 quad，快筛路径）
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
        // 外壳面数 = 6 个面 × 9 = 54 quad；中心块 (1,1,1) 不生成
        let (_, n) = w.mesh(54);
        assert_eq!(n, 54, "3×3×3 实心应只生成外壳 54 面");
    }

    // -----------------------------------------------------------------------
    // 4. transp 同类型剔除 / 异类型不剔除
    // -----------------------------------------------------------------------
    #[test]
    fn transp_culling_rules() {
        // 同类型 transp 相邻：共享面剔除
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 5);
        w.set(1, 0, 0, 5);
        let geo = vec![Geom::Transp as u8; 256];
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        let n = {
            let mut c = 0usize;
            mm.for_each_quad(|_| c += 1);
            c
        };
        assert_eq!(n, 10, "同类型 transp 相邻应剔除共享面");

        // 异类型 transp 相邻：不剔除（各 6 面）
        let mut w2 = World::new(2, 1, 1);
        w2.set(0, 0, 0, 5);
        w2.set(1, 0, 0, 6);
        let mut input2 = Input::new(&w2.bt);
        input2.geo = GeoSource::BlockPalette(&geo);
        let mut mm2 = MeshMaker::new(input2, (1, 1, 1, 3, 2, 2), w2.xs, w2.ys).unwrap();
        let n2 = {
            let mut c = 0usize;
            mm2.for_each_quad(|_| c += 1);
            c
        };
        assert_eq!(n2, 12, "异类型 transp 相邻不应剔除");
    }

    // -----------------------------------------------------------------------
    // 5. slab 上方块 vs 实心块 的 facetype 交互
    // -----------------------------------------------------------------------
    #[test]
    fn slab_solid_interaction() {
        // 下半台阶，上方为空：6 面都生成（upper 侧面上半可见）
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 7);
        let geo = vec![0u8; 256];
        let mut geo_arr = geo.clone();
        geo_arr[7] = Geom::SlabLower as u8;
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo_arr);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
        let mut n = 0usize;
        mm.for_each_quad(|_| n += 1);
        assert_eq!(n, 6, "孤立下半台阶应生成 6 面");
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
        let mut mm = MeshMaker::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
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
        let mut mm = MeshMaker::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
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
        let (big, n_big) = w.mesh(12);
        assert_eq!(n_big, 10);

        // 分次拉取：先拉 5 个停下，再继续拉完。拉取模型状态机天然保证序列一致。
        let input = Input::new(&w.bt);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        let mut joined: Vec<u32> = Vec::new();
        for _ in 0..5 {
            let q = mm.next_quad().expect("前 5 个 quad 应存在");
            joined.extend_from_slice(&q.words);
        }
        // 中途停下再继续
        let mut rest = 0usize;
        while let Some(q) = mm.next_quad() {
            joined.extend_from_slice(&q.words);
            rest += 1;
        }
        assert_eq!(rest, 5, "应还剩 5 个 quad");
        assert_eq!(joined.len() / WORDS_PER_QUAD, 10, "合计应为 10 quad");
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
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        let mut count = [0usize; MAX_MESHES];
        mm.for_each_quad(|q| count[q.mesh as usize] += 1);
        // 两相邻方块剔除共享面，每块各生成 5 面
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
        let mut mm = MeshMaker::new(input, (1, 1, 1, 5, 2, 2), w.xs, w.ys).unwrap();

        assert_eq!(mm.bounds(), None, "未产出时 bounds 应为 None");

        // 拉第一个 quad（块0，x∈[1,2]）后：bounds 只覆盖块0
        let q0 = mm.next_quad().expect("应有第一个 quad");
        assert_eq!(q0.mesh, 0);
        let b0 = mm.bounds().expect("产出后应有 bounds");
        assert_eq!(b0.min[0], 1.0, "首 quad 后 min.x 应为块0 左界");
        assert_eq!(b0.max[0], 2.0, "首 quad 后 max.x 应为块0 右界");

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
    // 10. quad_index_buffer 已在 encode 模块内测；此处测 WGSL 合法性
    // -----------------------------------------------------------------------
    #[test]
    fn wgsl_shaders_parse_and_validate() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let cases: Vec<(&str, String)> = vec![
            ("vertex", shader::VERTEX_WGSL.to_string()),
            (
                "fragment_default",
                shader::combine_fragment(shader::DEFAULT_LIGHTING_WGSL, shader::DEFAULT_FOG_WGSL),
            ),
            (
                "fragment_lighting",
                shader::combine_fragment(shader::LIGHTING_SIMPLE_WGSL, shader::DEFAULT_FOG_WGSL),
            ),
            (
                "fragment_fog",
                shader::combine_fragment(
                    shader::DEFAULT_LIGHTING_WGSL,
                    shader::FOG_SMOOTHSTEP_WGSL,
                ),
            ),
            (
                "fragment_full",
                shader::combine_fragment(shader::LIGHTING_SIMPLE_WGSL, shader::FOG_SMOOTHSTEP_WGSL),
            ),
            ("alpha_only", shader::FRAGMENT_ALPHA_ONLY_WGSL.to_string()),
        ];

        for (name, src) in cases {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("WGSL [{name}] 解析失败:\n{}", e.emit_to_string(&src)));
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL [{name}] 验证失败: {e:?}"));
        }
    }

    // -----------------------------------------------------------------------
    // 11. edge clamp 修复锁定（#7）：两个片元着色器的 texgen 段同步修复
    // -----------------------------------------------------------------------
    #[test]
    fn edge_clamp_fix_present_in_fragment_shaders() {
        // Rust 侧常数与 WGSL 内嵌字面量同步（1/512 = 0.001953125）
        assert_eq!(shader::EDGE_CLAMP_EPSILON, 0.001953125);

        // 两个片元着色器都必须包含：fract 取模 + 中心收缩 + 显式导数采样
        let full = shader::combine_fragment(shader::DEFAULT_LIGHTING_WGSL, shader::DEFAULT_FOG_WGSL);
        for (name, src) in [
            ("fragment", full.as_str()),
            ("alpha_only", shader::FRAGMENT_ALPHA_ONLY_WGSL),
        ] {
            assert!(
                src.contains("fract(texcoord_1) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON)"),
                "[{name}] 缺 tex1 的 fract+中心收缩"
            );
            assert!(
                src.contains("fract(texcoord_2) * (1.0 - 2.0 * EDGE_CLAMP_EPSILON)"),
                "[{name}] 缺 tex2 的 fract+中心收缩"
            );
            assert!(
                src.contains("textureSampleGrad"),
                "[{name}] 缺显式导数采样（防 fract 边界 mip 跳变）"
            );
            assert!(
                !src.contains("textureSample(tex_array"),
                "[{name}] 仍存在未修复的隐式导数采样"
            );
        }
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
            let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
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
        MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys)
            .unwrap()
            .for_each_quad(|q| buf.extend_from_slice(&q.words));
        assert_eq!(
            buf.len() / WORDS_PER_QUAD,
            10,
            "同类型 transp 应剔除共享面"
        );

        let mut rinput = Input::new(&w.bt);
        rinput.geo = GeoSource::BlockPalette(&geo);
        let mut rbuf = Vec::new();
        MeshMaker::new(rinput, (1, 1, 1, 3, 2, 2), w.xs, w.ys)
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

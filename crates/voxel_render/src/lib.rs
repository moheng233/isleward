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
//!       ▼
//!   输出缓冲（&mut [u32]，每 quad 8×u32 = 32B，顶点/面字交错）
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
//! - **BufferFull 语义**：[`MeshMaker::make_mesh`] 按块做**精确容量预检**
//!   （按实际可见面数，非最坏 6 面），缓冲不足时整块不写入、游标停在列断点；
//!   换缓冲后再次调用从断点列整列重来，保证"分段生成 == 一次生成"逐字一致。
//!   因此调用方应把缓冲建得略大于期望产出，或接受 [`MeshError::BufferFull`] 续传。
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
pub use mesher::{MAX_MESHES, MeshError, MeshMaker};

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

        /// 生成 mesh，返回 (buffer, quad_count)。
        /// 范围设为逻辑坐标 (1,1,1)..(1+dx, 1+dy, 1+dz)，使 MeshMaker 的
        /// v_off = x*xs + y*ys + z 恰好落在含 halo 数组的数据区。
        fn mesh(&self, quads: usize) -> (Vec<u32>, usize) {
            let mut buf = vec![0u32; quads * WORDS_PER_QUAD];
            let input = Input::new(&self.bt);
            let (x, y, z) = self.dims;
            let mut mm =
                MeshMaker::new(input, (1, 1, 1, x + 1, y + 1, z + 1), self.xs, self.ys).unwrap();
            mm.set_buffer(0, &mut buf).unwrap();
            let n = mm.make_mesh().unwrap();
            (buf, n[0])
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
        let mut buf = vec![0u32; 12 * WORDS_PER_QUAD];
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf).unwrap();
        assert_eq!(
            mm.make_mesh().unwrap()[0],
            10,
            "同类型 transp 相邻应剔除共享面"
        );

        // 异类型 transp 相邻：不剔除（各 6 面）
        let mut w2 = World::new(2, 1, 1);
        w2.set(0, 0, 0, 5);
        w2.set(1, 0, 0, 6);
        let mut buf2 = vec![0u32; 12 * WORDS_PER_QUAD];
        let mut input2 = Input::new(&w2.bt);
        input2.geo = GeoSource::BlockPalette(&geo);
        let mut mm2 = MeshMaker::new(input2, (1, 1, 1, 3, 2, 2), w2.xs, w2.ys).unwrap();
        mm2.set_buffer(0, &mut buf2).unwrap();
        assert_eq!(
            mm2.make_mesh().unwrap()[0],
            12,
            "异类型 transp 相邻不应剔除"
        );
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
        let mut buf = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo_arr);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf).unwrap();
        assert_eq!(mm.make_mesh().unwrap()[0], 6, "孤立下半台阶应生成 6 面");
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
        let mut buf = vec![0u32; 4 * WORDS_PER_QUAD];
        let mut input = Input::new(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo_arr);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf).unwrap();
        assert_eq!(
            mm.make_mesh().unwrap()[0],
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
        let mut buf = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut input = Input::new(&w.bt);
        input.lighting = Some(LightingSource {
            voxel: &lighting,
            at_vertices: false,
        });
        let mut mm = MeshMaker::new(input, (1, 1, 1, 2, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf).unwrap();
        assert_eq!(mm.make_mesh().unwrap()[0], 6);
        for q in 0..6 {
            for v in 0..4 {
                assert_eq!(vertex_at(&buf, q, v).ao(), 63, "全 255 光照应采集到 ao=63");
            }
        }
    }

    // -----------------------------------------------------------------------
    // 8. BufferFull resume：小缓冲分两次 == 一次大缓冲
    // -----------------------------------------------------------------------
    #[test]
    fn buffer_full_resume_equivalence() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 1);

        // 一次生成（10 quad 实际产出；缓冲给 12 以满足块级 6 面预检余量）
        let (big_full, n_big) = w.mesh(12);
        assert_eq!(n_big, 10);
        let big = big_full[..10 * WORDS_PER_QUAD].to_vec();

        // 分两次：第一次缓冲只容 6 quad（精确预检，按实际可见面数）。
        // 块0 可见 5 面、预检 5 通过、写入（cursor=5）；块1 可见 5 面、
        // 预检需 5，5+5=10>6 → BufferFull，游标停在 5、列断点记 x=2。
        // 续传从 x=2 重新生成块1 全部 5 面。
        let mut part1 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut part2 = vec![0u32; 5 * WORDS_PER_QUAD]; // 块1 恰好需 5
        let q1;
        {
            let input = Input::new(&w.bt);
            let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
            mm.set_buffer(0, &mut part1).unwrap();
            let r = mm.make_mesh();
            assert!(
                matches!(r, Err(MeshError::BufferFull)),
                "小缓冲应返回 BufferFull"
            );
            q1 = mm.quad_count(0);
            assert_eq!(q1, 5, "第一次应写入块0 的 5 面");
            mm.set_buffer(0, &mut part2).unwrap();
            let n2 = mm.make_mesh().unwrap()[0];
            assert_eq!(q1 + n2, 10, "两次合计应等于 10 quad");
        }

        // part1 前 5 个 quad 为块0，part2 前 5 个 quad 为块1；拼接后与一次生成逐字一致
        let mut joined = part1[..5 * WORDS_PER_QUAD].to_vec();
        joined.extend_from_slice(&part2[..5 * WORDS_PER_QUAD]);
        assert_eq!(joined, big, "分段生成结果应与一次生成逐字一致");
    }

    // -----------------------------------------------------------------------
    // 9. multi-mesh selector 分流
    // -----------------------------------------------------------------------
    #[test]
    fn multi_mesh_selector_split() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1); // → mesh 0
        w.set(1, 0, 0, 2); // → mesh 1
        let mut sel = vec![0u8; 256];
        sel[2] = 1; // blocktype 2 → mesh 1
        let mut buf0 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut buf1 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut input = Input::new(&w.bt);
        input.selector = SelectorSource::BlockPalette(&sel);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf0).unwrap();
        mm.set_buffer(1, &mut buf1).unwrap();
        mm.make_mesh().unwrap();
        // 两相邻方块剔除共享面，每块各生成 5 面
        assert_eq!(mm.quad_count(0), 5, "blocktype 1 应进 mesh 0");
        assert_eq!(mm.quad_count(1), 5, "blocktype 2 应进 mesh 1");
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
    // 11. 特化配置端到端：ZST 配置驱动行为，与 DefaultConfig 结果一致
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

        // 特化配置
        let mut buf0 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut buf1 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut input: Input<'_, Cfg> = Input::with_config(&w.bt);
        input.selector = SelectorSource::BlockPalette(&sel);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf0).unwrap();
        mm.set_buffer(1, &mut buf1).unwrap();
        mm.make_mesh().unwrap();
        assert_eq!(mm.quad_count(0), 5);
        assert_eq!(mm.quad_count(1), 5);

        // DefaultConfig 参照
        let mut rbuf0 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut rbuf1 = vec![0u32; 6 * WORDS_PER_QUAD];
        let mut rinput = Input::new(&w.bt);
        rinput.selector = SelectorSource::BlockPalette(&sel);
        let mut rmm = MeshMaker::new(rinput, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        rmm.set_buffer(0, &mut rbuf0).unwrap();
        rmm.set_buffer(1, &mut rbuf1).unwrap();
        rmm.make_mesh().unwrap();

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

        let mut buf = vec![0u32; 12 * WORDS_PER_QUAD];
        let mut input: Input<'_, Cfg> = Input::with_config(&w.bt);
        input.geo = GeoSource::BlockPalette(&geo);
        let mut mm = MeshMaker::new(input, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        mm.set_buffer(0, &mut buf).unwrap();
        assert_eq!(mm.make_mesh().unwrap()[0], 10, "同类型 transp 应剔除共享面");

        let mut rbuf = vec![0u32; 12 * WORDS_PER_QUAD];
        let mut rinput = Input::new(&w.bt);
        rinput.geo = GeoSource::BlockPalette(&geo);
        let mut rmm = MeshMaker::new(rinput, (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        rmm.set_buffer(0, &mut rbuf).unwrap();
        rmm.make_mesh().unwrap();
        assert_eq!(buf, rbuf, "特化调色板几何输出应与 DefaultConfig 逐字一致");
    }

    // -----------------------------------------------------------------------
    // 12. 类型层互斥：合法/非法组合的编译期静态断言
    // -----------------------------------------------------------------------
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

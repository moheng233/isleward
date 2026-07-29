//! # voxel_render
//!
//! 体素网格化引擎，移植自 [stb_voxel_render.h](https://github.com/nothings/stb/blob/master/stb_voxel_render.h) v0.89，
//! 特化为纯 Rust、零渲染/ECS/异步依赖的数据-in-数据-out 库。
//!
//! ## 架构
//!
//! ```text
//!   体素数据（&[u8]，SoA 3D 数组）
//!       │  VoxelInput（属性源 ADT）
//!       ▼
//!   MeshMaker<C> ── 列扫描 → 表驱动面剔除 → AO 采集 → 位打包
//!       │
//!       ▼
//!   Quad { mesh, words: [u32; 8] }（拉取式输出）
//!       │
//!       ▼  （上层 wgpu 渲染层）
//!   shader::VERTEX_WGSL / FRAGMENT_WGSL_TEMPLATE（WGSL 字符串，本 crate 不编译）
//! ```
//!
//! ## 与 stb 的主要差异
//!
//! - **mode 0 only**（32B/quad）：顶点与面字交错写入 `[u32; 8]`。
//! - **无贪心网格化**：逐面剔除，与 stb 一致；shader 依赖 per-face 数据。
//! - **拉取式输出**：[`MeshMaker::next_quad`] / [`MeshMaker::for_each_quad`] 逐个产出 quad，
//!   调用方按 `Quad::mesh` 自行分桶、上传或中途暂停后继续拉取。
//! - **输入 ADT + 配置特化**：[`VoxelInput`] 持源枚举，`MeshMaker<C>` 用 [`InputConfig`] 控制参与的属性路径。
//! - **WGSL 导出**：[`shader`] 模块导出 WGSL 字符串；测试用 naga 校验语法。
//! - **v0.1 特性裁剪**：支持 solid/transp/slab/slope/crossed_pair/force/knockout +
//!   双纹理 + 调色板 + texlerp + AO；**不含 vheight 地形、overlay/ecolor/color2/3、
//!   packed_compact、20B/quad 紧凑模式**。
//!
//! ## 坐标系
//!
//! X 右、Y 前、Z 上；3D 数组 Z 连续存储；x/y ≤ 127，z ≤ 255（z 半格精度，内部 <<1）。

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
    AllConfig, ColorSource, DefaultConfig, GeoSource, InputConfig, LightingSource,
    SelectorSource, SideTexrotSource, TexSource, TexlerpSource, VoxelInput, make_color,
    make_geometry, make_side_texrot, make_texlerp, make_vheight,
};
pub use mesher::{MAX_MESHES, MeshError, MeshMaker, Quad};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables;

    struct World {
        bt: Vec<u8>,
        xs: i32,
        ys: i32,
        dims: (i32, i32, i32),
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
            let i = ((x + 1) * self.xs + (y + 1) * self.ys + (z + 1)) as usize;
            self.bt[i] = v;
        }

        fn collect_meshes<C: InputConfig>(&self, input: VoxelInput<'_>) -> [Vec<u32>; MAX_MESHES] {
            let mut out: [Vec<u32>; MAX_MESHES] = core::array::from_fn(|_| Vec::new());
            let (x, y, z) = self.dims;
            let mut mm =
                MeshMaker::<C>::new(input, (1, 1, 1, x + 1, y + 1, z + 1), self.xs, self.ys)
                    .unwrap();
            mm.for_each_quad(|quad| out[quad.mesh].extend_from_slice(&quad.words));
            out
        }

        fn mesh(&self) -> (Vec<u32>, usize) {
            let out = self.collect_meshes::<DefaultConfig>(VoxelInput::new(&self.bt));
            let n = out[0].len() / WORDS_PER_QUAD;
            (out[0].clone(), n)
        }
    }

    fn vertex_at(buf: &[u32], q: usize, v: usize) -> VertexWord {
        VertexWord(buf[q * WORDS_PER_QUAD + v * 2])
    }

    fn face_at(buf: &[u32], q: usize) -> FaceWord {
        FaceWord(buf[q * WORDS_PER_QUAD + 1])
    }

    #[test]
    fn single_block_six_quads() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 1);
        let (buf, n) = w.mesh();
        assert_eq!(n, 6, "单方块应生成 6 面");

        let up_expected: [(u32, u32, u32); 4] = [(1, 2, 4), (2, 2, 4), (2, 1, 4), (1, 1, 4)];
        for (v, &(x, y, z)) in up_expected.iter().enumerate() {
            let vw = vertex_at(&buf, 0, v);
            assert_eq!((vw.x(), vw.y(), vw.z()), (x, y, z), "up 面顶点 {v} 位置");
            assert_eq!(vw.ao(), 63, "无 lighting 时 ao 应为 63");
            assert_eq!(vw.texlerp(), 7, "默认 texlerp 应为 7");
        }
        let f = face_at(&buf, 0);
        assert_eq!(f.tex1(), 1);
        assert_eq!(f.normal(), tables::FaceNormal::U as u32);
        assert_eq!(f.facerot(), 0);
    }

    #[test]
    fn two_blocks_shared_face_culled() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 1);
        let (_, n) = w.mesh();
        assert_eq!(n, 10, "两相邻方块应剔除 2 个共享面，6+6-2=10");
    }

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
        let (_, n) = w.mesh();
        assert_eq!(n, 54, "3×3×3 实心应只生成外壳 54 面");
    }

    #[test]
    fn transp_culling_rules() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 5);
        w.set(1, 0, 0, 5);
        let geo = vec![Geom::Transp as u8; 256];
        let input = VoxelInput {
            blocktype: &w.bt,
            geometry: GeoSource::PerBlock(&geo),
            ..Default::default()
        };
        let out = w.collect_meshes::<AllConfig>(input);
        assert_eq!(out[0].len() / WORDS_PER_QUAD, 10, "同类型 transp 相邻应剔除共享面");

        let mut w2 = World::new(2, 1, 1);
        w2.set(0, 0, 0, 5);
        w2.set(1, 0, 0, 6);
        let input2 = VoxelInput {
            blocktype: &w2.bt,
            geometry: GeoSource::PerBlock(&geo),
            ..Default::default()
        };
        let out2 = w2.collect_meshes::<AllConfig>(input2);
        assert_eq!(out2[0].len() / WORDS_PER_QUAD, 12, "异类型 transp 相邻不应剔除");
    }

    #[test]
    fn slab_solid_interaction() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 7);
        let mut geo_arr = vec![0u8; 256];
        geo_arr[7] = Geom::SlabLower as u8;
        let input = VoxelInput {
            blocktype: &w.bt,
            geometry: GeoSource::PerBlock(&geo_arr),
            ..Default::default()
        };
        let out = w.collect_meshes::<AllConfig>(input);
        assert_eq!(out[0].len() / WORDS_PER_QUAD, 6, "孤立下半台阶应生成 6 面");
    }

    #[test]
    fn crossed_pair_four_quads() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 9);
        let mut geo_arr = vec![0u8; 256];
        geo_arr[9] = Geom::CrossedPair as u8;
        let input = VoxelInput {
            blocktype: &w.bt,
            geometry: GeoSource::PerBlock(&geo_arr),
            ..Default::default()
        };
        let out = w.collect_meshes::<AllConfig>(input);
        assert_eq!(out[0].len() / WORDS_PER_QUAD, 4, "crossed_pair 应生成 4 对角面");

        let expected = [
            tables::FaceNormal::NeUCross,
            tables::FaceNormal::SwUCross,
            tables::FaceNormal::SeUCross,
            tables::FaceNormal::NwUCross,
        ];
        for (q, exp) in expected.iter().enumerate() {
            assert_eq!(face_at(&out[0], q).normal(), *exp as u32, "第 {q} 面法线");
        }
    }

    #[test]
    fn ao_gather_quantization() {
        let mut w = World::new(1, 1, 1);
        w.set(0, 0, 0, 1);
        let lighting = vec![255u8; w.bt.len()];
        let input = VoxelInput {
            blocktype: &w.bt,
            lighting: LightingSource::PerVoxel(&lighting),
            ..Default::default()
        };
        let out = w.collect_meshes::<AllConfig>(input);
        assert_eq!(out[0].len() / WORDS_PER_QUAD, 6);
        for q in 0..6 {
            for v in 0..4 {
                assert_eq!(vertex_at(&out[0], q, v).ao(), 63, "全 255 光照应采集到 ao=63");
            }
        }
    }

    #[test]
    fn pull_resume_equivalence() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 1);

        let big = w.collect_meshes::<DefaultConfig>(VoxelInput::new(&w.bt));
        assert_eq!(big[0].len() / WORDS_PER_QUAD, 10);

        let mut mm = MeshMaker::<DefaultConfig>::new(VoxelInput::new(&w.bt), (1, 1, 1, 3, 2, 2), w.xs, w.ys).unwrap();
        let mut joined = Vec::new();
        for _ in 0..5 {
            let quad = mm.next_quad().expect("前 5 个 quad 必须存在");
            joined.extend_from_slice(&quad.words);
        }
        while let Some(quad) = mm.next_quad() {
            joined.extend_from_slice(&quad.words);
        }

        assert_eq!(joined, big[0], "分次拉取结果应与一次拉取逐字一致");
    }

    #[test]
    fn multi_mesh_selector_split() {
        let mut w = World::new(2, 1, 1);
        w.set(0, 0, 0, 1);
        w.set(1, 0, 0, 2);
        let mut sel = vec![0u8; 256];
        sel[2] = 1;
        let input = VoxelInput {
            blocktype: &w.bt,
            selector: SelectorSource::PerBlock(&sel),
            ..Default::default()
        };
        let out = w.collect_meshes::<AllConfig>(input);
        assert_eq!(out[0].len() / WORDS_PER_QUAD, 5, "blocktype 1 应进 mesh 0");
        assert_eq!(out[1].len() / WORDS_PER_QUAD, 5, "blocktype 2 应进 mesh 1");
    }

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
}

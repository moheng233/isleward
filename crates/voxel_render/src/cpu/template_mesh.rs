//! 模板实例 CPU 预展开（Phase B 第二切片）：把
//! [`voxel::surface_ir::TemplateInstance`] 序列按 `visible_face_mask` 逐
//! 三角形过滤，展开为三角形网格 [`CpuTemplateMesh`]（顶点/索引）。
//!
//! ## 几何来源（权威）
//!
//! - 几何取自 `voxel::shape::SHAPE_TEMPLATES`（权威边界三角形：顶点恒为
//!   {0,1}³ 格角、闭流形、外向法线）。
//! - 过滤标注取自 `voxel::shape::SHAPE_FACES` 的 `triangle_mask_bits`：与
//!   模板三角形**平行、同序、同长**，第 i 项 = 第 i 个三角形的掩码位
//!   （轴面 `1 << axis_idx` 位 0..=5，或非轴面簇 `mask_bit` 位 6..15）。
//!
//! ## 过滤与发射
//!
//! 三角形 i 被发射 ⟺ `triangle_mask_bits[i] & instance.visible_face_mask != 0`。
//! 被过滤的三角形不产生顶点/索引；索引缓冲按发射顺序**紧凑重编号**——每
//! 实例顶点基址 = 当前 `vertices.len()`，同实例三顶点独立（不跨三角形共享）。
//!
//! ## 顶点字段
//!
//! - `position`：`instance.position`（u16 区域局部体素坐标）转 f32 + {0,1}³
//!   模板顶点，无旋转/缩放。
//! - `normal`：三角形单位法线（`TemplateTriangle::normal`，沿用 1e-12 判零
//!   阈值语义），三个顶点同一法线。
//! - `uv`：**确定性切向投影**（Phase B 默认约定）——按三角形法线绝对值
//!   主轴选择切向平面，把 {0,1}³ 顶点投影到该轴的另两个坐标，单位立方体内
//!   天然 [0,1]。只锁定"同输入同输出"确定性，不锁定具体数值约定（后续
//!   `MergeKey.uv_mode/uv_flags` 落地后再参数化）。
//! - `material`：完整的合并键表索引，不截断为材质号。
//!
//! ## 确定性
//!
//! 按 `instances` 输入顺序展开（调用方已按 `sort_key` 稳定排序），单线程、
//! 无并行聚合，同输入必同输出（逐字节）。

use voxel::shape::{SHAPE_FACES, SHAPE_TEMPLATES, TemplateTriangle};
use voxel::surface_ir::TemplateInstance;

/// 模板网格顶点（CPU 侧预展开；Phase C GPU POD 可零成本复用）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TemplateVertex {
    /// 区域局部坐标（f32 体素单位）。
    pub position: [f32; 3],
    /// 单位法线（外向）。
    pub normal: [f32; 3],
    /// 切向投影 UV（Phase B 默认约定，[0,1]）。
    pub uv: [f32; 2],
    /// 完整合并键表索引。
    pub material: u16,
}

/// 模板实例序列预展开的三角形网格。
#[derive(Clone, PartialEq, Debug, Default)]
pub struct CpuTemplateMesh {
    /// 展开后的顶点（发射顺序 = 实例输入顺序 × 模板三角形序）。
    pub vertices: Vec<TemplateVertex>,
    /// 三角形索引（紧凑重编号，无空洞）。
    pub indices: Vec<u32>,
}

/// 把模板实例序列预展开为三角形网格（按 `visible_face_mask` 逐三角形过滤）。
///
/// - 空输入 → 空网格；
/// - `visible_face_mask == 0` 的实例不贡献任何三角形；
/// - 索引缓冲紧凑重编号（无空洞），发射顺序 = `instances` 输入顺序；
/// - 同输入必同输出（逐字节，确定性）。
pub fn build_template_mesh(instances: &[TemplateInstance]) -> CpuTemplateMesh {
    let mut vertices: Vec<TemplateVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for inst in instances {
        // 每实例顶点基址 = 当前顶点数（须落在 u32 索引空间内）。
        debug_assert!(
            vertices.len() < u32::MAX as usize,
            "模板网格顶点数溢出 u32 索引空间"
        );
        let tpl = &SHAPE_TEMPLATES[inst.shape as usize];
        let faces = &SHAPE_FACES[inst.shape as usize];
        let position = inst.position.map(|c| c as f32);
        // `triangle_mask_bits` 与模板三角形平行同序同长（voxel 侧测试锁定）。
        for (tri, &mask_bit) in tpl.triangles.iter().zip(&faces.triangle_mask_bits) {
            if mask_bit & inst.visible_face_mask == 0 {
                continue;
            }
            let tri_base = vertices.len();
            let normal = tri.normal();
            let uvs = triangle_uvs(tri);
            for (j, v) in tri.vertices.iter().enumerate() {
                vertices.push(TemplateVertex {
                    position: [position[0] + v.x, position[1] + v.y, position[2] + v.z],
                    normal: [normal.x, normal.y, normal.z],
                    uv: uvs[j],
                    material: inst.key.0,
                });
            }
            let base = tri_base as u32;
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    CpuTemplateMesh { vertices, indices }
}

/// 确定性切向投影 UV：按三角形单位法线绝对值主轴选择切向平面，把 {0,1}³
/// 顶点投影到该轴的另两个坐标（单位立方体内天然 [0,1]）。
///
/// 主轴 tie-break 固定为 x → y → z（确定性）：轴面法线无歧义；45 度斜面
/// 两分量相等时取 x/y。这是 Phase B 默认约定——只锁定确定性，具体数值
/// 约定留待 `MergeKey.uv_mode/uv_flags` 落地后再参数化。
#[inline]
fn triangle_uvs(tri: &TemplateTriangle) -> [[f32; 2]; 3] {
    let n = tri.normal();
    let axis = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        0
    } else if n.y.abs() >= n.z.abs() {
        1
    } else {
        2
    };
    tri.vertices.map(|v| match axis {
        0 => [v.y, v.z],
        1 => [v.x, v.z],
        _ => [v.x, v.y],
    })
}

#[cfg(test)]
mod tests {
    use super::{CpuTemplateMesh, build_template_mesh};
    use glam::Vec3;
    use voxel::Shape;
    use voxel::shape::{SHAPE_FACES, SHAPE_TEMPLATES};
    use voxel::surface_ir::TemplateInstance;
    use voxel::surface_ir::codec::MergeKeyId;

    fn instance(shape: u8, mask: u16, position: [u16; 3], key: u16) -> TemplateInstance {
        TemplateInstance {
            template_id: shape as u16,
            shape,
            visible_face_mask: mask,
            position,
            key: MergeKeyId(key),
            flags: 0,
        }
    }

    fn vec3(v: [f32; 3]) -> Vec3 {
        Vec3::new(v[0], v[1], v[2])
    }

    /// 覆盖多形状、多掩码、多位置、多 key 的输入样本（含零掩码实例）。
    fn sample_instances() -> Vec<TemplateInstance> {
        vec![
            instance(Shape::Full as u8, 0b111111, [1, 2, 3], 0),
            instance(Shape::RampUpXPos as u8, u16::MAX, [4, 5, 6], 3),
            instance(Shape::RampUpXPos as u8, 0b000001, [7, 8, 9], 0x12),
            instance(
                Shape::OuterCornerUpXPosYPos as u8,
                0b111111 | SHAPE_FACES[Shape::OuterCornerUpXPosYPos as usize].non_axis_mask(),
                [2, 0, 1],
                255,
            ),
            instance(Shape::InnerCornerUpXPosYPos as u8, 0, [0, 0, 0], 9),
            instance(Shape::Full as u8, 0b000010, [9, 9, 9], 300),
        ]
    }

    #[test]
    fn empty_input_yields_empty_mesh() {
        let mesh = build_template_mesh(&[]);
        assert!(mesh.vertices.is_empty());
        assert!(mesh.indices.is_empty());
        assert_eq!(mesh, CpuTemplateMesh::default());
    }

    #[test]
    fn zero_mask_emits_nothing() {
        for s in Shape::solids() {
            let mesh = build_template_mesh(&[instance(s as u8, 0, [0, 0, 0], 0)]);
            assert!(mesh.vertices.is_empty(), "{} 零掩码不应发射顶点", s.name());
            assert!(mesh.indices.is_empty(), "{} 零掩码不应发射索引", s.name());
        }
        // 空形状（Air）即使全掩码也无可发射三角形。
        let mesh = build_template_mesh(&[instance(Shape::Air as u8, u16::MAX, [0, 0, 0], 0)]);
        assert!(mesh.vertices.is_empty());
        assert!(mesh.indices.is_empty());
    }

    #[test]
    fn full_block_full_mask_emits_six_axis_faces() {
        let tpl = &SHAPE_TEMPLATES[Shape::Full as usize];
        let faces = &SHAPE_FACES[Shape::Full as usize];
        // Full = 6 轴面 × 2 三角形，无斜面簇。
        assert_eq!(tpl.triangles.len(), 12);
        assert!(faces.non_axis.is_empty(), "Full 不应有非轴面簇");
        assert!(
            faces.triangle_mask_bits.iter().all(|&m| m & 0b111111 != 0),
            "Full 全部三角形应落在位 0..=5"
        );

        let position = [4u16, 6, 8];
        let mesh = build_template_mesh(&[instance(Shape::Full as u8, 0b111111, position, 7)]);
        // 12 三角形 = 36 顶点 = 36 索引。
        assert_eq!(mesh.vertices.len(), 36);
        assert_eq!(mesh.indices.len(), 36);
        // 索引紧凑连续无空洞。
        for (k, &idx) in mesh.indices.iter().enumerate() {
            assert_eq!(idx as usize, k, "索引 {k} 不紧凑");
        }
        // 位置 = instance.position + {0,1}³ 顶点（与模板逐三角形逐顶点一致）。
        for (k, tri) in tpl.triangles.iter().enumerate() {
            for j in 0..3 {
                let v = tri.vertices[j];
                let want = [
                    position[0] as f32 + v.x,
                    position[1] as f32 + v.y,
                    position[2] as f32 + v.z,
                ];
                assert_eq!(
                    mesh.vertices[3 * k + j].position,
                    want,
                    "三角形 {k} 顶点 {j}"
                );
            }
        }
        // 8 个格角全覆盖。
        let mut corners = std::collections::BTreeSet::new();
        for v in &mesh.vertices {
            corners.insert(v.position.map(|c| c as i32));
        }
        assert_eq!(corners.len(), 8);
    }

    /// 断言 shape+mask 的展开结果 == 模板三角形中掩码位命中的子集
    /// （发射顺序 = 模板序，逐顶点位置比对），且索引缓冲紧凑重编号。
    fn assert_mesh_matches_template_subset(shape: u8, mask: u16, position: [u16; 3], key: u16) {
        let tpl = &SHAPE_TEMPLATES[shape as usize];
        let faces = &SHAPE_FACES[shape as usize];
        let mesh = build_template_mesh(&[instance(shape, mask, position, key)]);
        let emitted: Vec<usize> = faces
            .triangle_mask_bits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, m)| m & mask != 0)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            mesh.vertices.len(),
            3 * emitted.len(),
            "shape {shape} mask {mask:#06x} 顶点数不符"
        );
        assert_eq!(mesh.indices.len(), 3 * emitted.len());
        // 索引缓冲紧凑：0..3n 连续，无空洞、无重排。
        for (k, &idx) in mesh.indices.iter().enumerate() {
            assert_eq!(idx as usize, k, "shape {shape} 索引 {k} 不紧凑");
        }
        // 发射集合 == 掩码位命中子集（模板序），逐顶点位置比对。
        for (k, &ti) in emitted.iter().enumerate() {
            for j in 0..3 {
                let v = tpl.triangles[ti].vertices[j];
                let want = [
                    position[0] as f32 + v.x,
                    position[1] as f32 + v.y,
                    position[2] as f32 + v.z,
                ];
                assert_eq!(
                    mesh.vertices[3 * k + j].position,
                    want,
                    "shape {shape} mask {mask:#06x} 三角形 {ti} 顶点 {j}"
                );
            }
        }
    }

    #[test]
    fn mask_filters_triangles_precisely() {
        // 含斜面的形状（斜坡族 2..=9）：单簇、全部非轴面、轴面子集、混合。
        for shape in Shape::ramps() {
            let faces = &SHAPE_FACES[shape as usize];
            assert!(!faces.non_axis.is_empty(), "{} 应有斜面簇", shape.name());
            // 单个非轴面簇。
            for surface in &faces.non_axis {
                assert_mesh_matches_template_subset(shape as u8, surface.mask_bit, [3, 5, 7], 1);
            }
            // 全部非轴面簇并集。
            assert_mesh_matches_template_subset(shape as u8, faces.non_axis_mask(), [3, 5, 7], 1);
            // 6 个轴面位逐位 + 全轴面。
            for bit in 0..6u16 {
                assert_mesh_matches_template_subset(shape as u8, 1 << bit, [3, 5, 7], 1);
            }
            assert_mesh_matches_template_subset(shape as u8, 0b111111, [3, 5, 7], 1);
            // 轴面 + 非轴面混合。
            let mixed = 0b111111 | faces.non_axis_mask();
            assert_mesh_matches_template_subset(shape as u8, mixed, [3, 5, 7], 1);
        }
    }

    #[test]
    fn normals_are_outward_and_unit() {
        for s in Shape::solids() {
            let tpl = &SHAPE_TEMPLATES[s as usize];
            let position = [3u16, 5, 7];
            let mesh = build_template_mesh(&[instance(s as u8, u16::MAX, position, 0)]);
            assert_eq!(mesh.vertices.len(), 3 * tpl.triangles.len());
            assert_eq!(mesh.indices.len(), 3 * tpl.triangles.len());
            // 网格质心（顶点平均；发射全量 = 模板 + 平移，方向判定与模板一致）。
            let centroid = mesh
                .vertices
                .iter()
                .fold(Vec3::ZERO, |acc, v| acc + vec3(v.position))
                / mesh.vertices.len() as f32;
            for k in 0..tpl.triangles.len() {
                let a = vec3(mesh.vertices[3 * k].position);
                let b = vec3(mesh.vertices[3 * k + 1].position);
                let c = vec3(mesh.vertices[3 * k + 2].position);
                let n = (b - a).cross(c - a);
                assert!(n.length_squared() > 1e-12, "{} 三角形 {k} 退化", s.name());
                let n = n.normalize();
                // 外向判定（与模板 `shape_template_has_outward_normals` 同法）。
                let tc = (a + b + c) / 3.0;
                let d = (tc - centroid).dot(n);
                assert!(d > 1e-5, "{} 三角形 {k} 法线朝内（dot={d:.6}）", s.name());
            }
            // 顶点法线字段为单位长度。
            for v in &mesh.vertices {
                let len = vec3(v.normal).length();
                assert!(
                    (len - 1.0).abs() < 1e-4,
                    "{} 顶点法线非单位（len={len}）",
                    s.name()
                );
            }
        }
    }

    #[test]
    fn no_degenerate_triangles() {
        for s in Shape::solids() {
            let tpl = &SHAPE_TEMPLATES[s as usize];
            let mesh = build_template_mesh(&[instance(s as u8, u16::MAX, [1, 2, 3], 0)]);
            for k in 0..tpl.triangles.len() {
                let a = vec3(mesh.vertices[3 * k].position);
                let b = vec3(mesh.vertices[3 * k + 1].position);
                let c = vec3(mesh.vertices[3 * k + 2].position);
                let area2 = (b - a).cross(c - a).length_squared();
                assert!(
                    area2 > 1e-12,
                    "{} 三角形 {k} 退化（area2={area2:e}）",
                    s.name()
                );
            }
        }
    }

    #[test]
    fn uv_is_deterministic() {
        let instances = sample_instances();
        let a = build_template_mesh(&instances);
        let b = build_template_mesh(&instances);
        assert_eq!(a.vertices.len(), b.vertices.len());
        for (va, vb) in a.vertices.iter().zip(&b.vertices) {
            // 同输入两次构建 UV 逐字段一致。
            assert_eq!(va.uv, vb.uv);
            // UV ∈ [0,1]。
            assert!((0.0..=1.0).contains(&va.uv[0]), "uv[0]={} 越界", va.uv[0]);
            assert!((0.0..=1.0).contains(&va.uv[1]), "uv[1]={} 越界", va.uv[1]);
        }
    }

    #[test]
    fn material_preserves_full_key_index() {
        let keys = [0u16, 1, 0x12, 255, 256, 300, 0x1234, 0x1334, u16::MAX];
        for &key in &keys {
            let mesh =
                build_template_mesh(&[instance(Shape::Full as u8, 0b111111, [1, 1, 1], key)]);
            assert!(!mesh.vertices.is_empty(), "key {key:#06x} 不应为空");
            for v in &mesh.vertices {
                assert_eq!(v.material, key, "key {key:#06x} 必须无损");
            }
        }
    }

    #[test]
    fn mesh_is_deterministic() {
        let instances = sample_instances();
        let a = build_template_mesh(&instances);
        let b = build_template_mesh(&instances);
        // 整体逐字节一致（顶点全字段 + 索引）。
        assert_eq!(a, b);
    }

    #[test]
    fn position_offsets_vertices() {
        let p0 = [1u16, 2, 3];
        let p1 = [5u16, 7, 9];
        let a = build_template_mesh(&[instance(Shape::RampUpXPos as u8, u16::MAX, p0, 0)]);
        let b = build_template_mesh(&[instance(Shape::RampUpXPos as u8, u16::MAX, p1, 0)]);
        assert_eq!(a.vertices.len(), b.vertices.len());
        assert_eq!(a.indices, b.indices);
        for (va, vb) in a.vertices.iter().zip(&b.vertices) {
            let want = [
                p1[0] as f32 - p0[0] as f32,
                p1[1] as f32 - p0[1] as f32,
                p1[2] as f32 - p0[2] as f32,
            ];
            let got = [
                vb.position[0] - va.position[0],
                vb.position[1] - va.position[1],
                vb.position[2] - va.position[2],
            ];
            assert_eq!(got, want);
        }
    }
}

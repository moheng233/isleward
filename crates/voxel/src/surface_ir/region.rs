//! # CPU 区域面片 IR（PLAN §5.5）
//!
//! 共享逻辑输出：既供碰撞适配消费，也可作为 GPU `CanonicalGreedy` 的逐
//! 矩形对照神谕。它**不是** GPU 矩形缓存——记录里不含 GPU 地址、页号、
//! submission 序号或分配时间，字段全部是逻辑描述。
//!
//! [`CpuRegionSurface::canonicalize`] 把面片与模板稳定化为规范顺序：面片
//! 按 `family -> layer -> row -> start -> key`（PLAN §5.3），模板按
//! `template_id -> position.z -> position.y -> position.x -> key`
//! （PLAN §5.4，见 [`TemplateInstance::sort_key`]）。两条排序规则都不依赖
//! `HashMap` 迭代顺序，结果确定可复现。

use crate::consts::MergeProfile;
use crate::model::RegionKey;
use crate::surface_ir::codec::{KeyTable, MergeKeyId, SurfaceRecord};
use crate::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo};
use crate::surface_ir::template::TemplateInstance;

/// 面片几何（PLAN §5.5）。
///
/// 完整连续矩形走 [`SurfaceRecord`] 的 64 位记录路径；半格三角面、角形面
/// 与无法表达为完整连续格面的几何走 [`TemplateInstance`] 模板池。
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CpuFaceGeometry {
    /// 完整连续矩形（可编码为 64 位记录）。
    FullRect(SurfaceRecord),
    /// 模板几何（半格/角形/不可连续化面）。
    Template(TemplateInstance),
}

/// 区域面片：几何 + 规范排序域字段（PLAN §5.5）。
///
/// `family`/`key` 是面片的声明字段；`FullRect` 几何内嵌记录的
/// `family`/`key` 必须与之相等（由构造方维持该不变量）。
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CpuRegionFace {
    /// 所属区域键。
    pub region: RegionKey,
    /// 表面族（排序第一键）。
    pub family: SurfaceFamily,
    /// 面片几何。
    pub geometry: CpuFaceGeometry,
    /// 批内合并键 ID（排序末键）。
    pub key: MergeKeyId,
}

/// CPU 区域面片集合（PLAN §5.5）。
///
/// 规范顺序与 GPU `CanonicalGreedy` 对照顺序相同：调用 [`Self::canonicalize`]
/// 之后，`faces` 按 §5.3 规则、`templates` 按 §5.4 规则升序排列，可逐元素
/// 与 GPU 结果对照。记录不包含 GPU 地址/页号/submission 序号/分配时间。
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CpuRegionSurface {
    /// 所属区域键。
    pub region: RegionKey,
    /// 目标修订号（该区域应呈现的模型版本）。
    pub target_revision: u64,
    /// 规范合并键表（[`MergeKeyId`] 的权威解释）。
    pub key_table: KeyTable,
    /// 面片列表（`canonicalize` 后按 §5.3 升序）。
    pub faces: Vec<CpuRegionFace>,
    /// 模板列表（`canonicalize` 后按 §5.4 升序）。
    pub templates: Vec<TemplateInstance>,
}

impl CpuRegionSurface {
    /// 规范化排序（PLAN §5.3/§5.4/§5.5）。
    ///
    /// - `faces` 按 `family -> layer -> row -> start -> key` 升序
    ///   （[`Self::face_sort_key`]）；
    /// - `templates` 按 [`TemplateInstance::sort_key`] 升序。
    ///
    /// `profile` 决定模板位置投影的坐标域（[`SurfaceFamilyInfo::project`]）。
    /// 使用 `sort_unstable` 族（确定性算法，无 `HashMap` 迭代顺序参与，
    /// 与 [`crate::surface_ir::codec::KeyTable`] 的规范化先例一致）。
    pub fn canonicalize(&mut self, profile: MergeProfile) {
        self.faces
            .sort_unstable_by_key(|f| Self::face_sort_key(f, profile));
        self.templates.sort_unstable_by_key(|t| t.sort_key());
    }

    /// 面片排序键（PLAN §5.3：`family -> layer -> row -> start -> key`）。
    ///
    /// `FullRect` 几何取内嵌记录自身字段；`Template` 几何把区域局部体素
    /// [`TemplateInstance::position`] 经 [`SurfaceFamilyInfo::project`] 投影
    /// 到族平面，用返回的平面单元参与同一排序域（`layer/row/start` 对应
    /// `cell.layer/cell.row/cell.column`）。`profile` 决定投影坐标域。投影
    /// 对全部 18 族在层与平面内坐标合法时必返回 `Some`，而模板位置约束为
    /// `0..profile.voxels_axis()`，因此合法输入永不触发兜底分支；兜底仅
    /// 防御越界/未知族数据，回退为固定大键保证排序仍确定。
    fn face_sort_key(
        face: &CpuRegionFace,
        profile: MergeProfile,
    ) -> (SurfaceFamily, i16, u16, u16, MergeKeyId) {
        match &face.geometry {
            CpuFaceGeometry::FullRect(rec) => (rec.family, rec.layer, rec.row, rec.start, rec.key),
            CpuFaceGeometry::Template(t) => {
                let projected = face.family.project(
                    [
                        i32::from(t.position[0]),
                        i32::from(t.position[1]),
                        i32::from(t.position[2]),
                    ],
                    profile,
                );
                debug_assert!(
                    projected.is_some(),
                    "模板位置无法投影到族平面：family={face:?}，position={:?}",
                    t.position
                );
                match projected {
                    Some(cell) => (face.family, cell.layer, cell.row, cell.column, face.key),
                    // 兜底：越界/未知族数据回退为固定大键，保证排序仍确定。
                    None => (
                        face.family,
                        i16::MAX,
                        u16::MAX,
                        t.position[1],
                        MergeKeyId(t.position[0]),
                    ),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::I3;

    /// 构造 FullRect 面片（宽高 1 的合法记录，半开区间不越界）。
    fn rect_face(
        family: SurfaceFamily,
        layer: i16,
        row: u16,
        start: u16,
        key: u16,
    ) -> CpuRegionFace {
        let record = SurfaceRecord {
            family,
            layer,
            row,
            start,
            width: 1,
            height: 1,
            key: MergeKeyId(key),
        };
        CpuRegionFace {
            region: RegionKey::encode(I3::new(0, 0, 0)),
            family,
            geometry: CpuFaceGeometry::FullRect(record),
            key: MergeKeyId(key),
        }
    }

    /// 构造 Template 面片（位置落在族平面上，`project` 必返回 `Some`）。
    fn template_face(family: SurfaceFamily, position: [u16; 3], key: u16) -> CpuRegionFace {
        CpuRegionFace {
            region: RegionKey::encode(I3::new(0, 0, 0)),
            family,
            geometry: CpuFaceGeometry::Template(TemplateInstance {
                template_id: 0,
                shape: 0,
                visible_face_mask: 0,
                position,
                key: MergeKeyId(key),
                flags: 0,
            }),
            key: MergeKeyId(key),
        }
    }

    #[test]
    fn canonicalize_orders_xy_templates_by_signed_plane_layer() {
        let family = SurfaceFamily::SlopeXYNegNeg;
        let mut surface = CpuRegionSurface {
            region: RegionKey::encode(I3::new(0, 0, 0)),
            target_revision: 0,
            key_table: KeyTable::default(),
            faces: vec![
                template_face(family, [0, 0, 20], 2),
                rect_face(family, -7, 5, 8, 1),
                template_face(family, [3, 4, 0], 0),
            ],
            templates: Vec::new(),
        };
        surface.canonicalize(MergeProfile::Profile32);
        assert_eq!(
            surface
                .faces
                .iter()
                .map(|face| face.key.0)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
    }

    #[test]
    fn cpu_region_face_full_rect_exposes_record() {
        let record = SurfaceRecord {
            family: SurfaceFamily::PosX,
            layer: 3,
            row: 5,
            start: 9,
            width: 4,
            height: 2,
            key: MergeKeyId(7),
        };
        let face = CpuRegionFace {
            region: RegionKey::encode(I3::new(1, 2, 3)),
            family: record.family,
            geometry: CpuFaceGeometry::FullRect(record),
            key: record.key,
        };
        let CpuFaceGeometry::FullRect(inner) = face.geometry else {
            panic!("应为 FullRect 几何");
        };
        assert_eq!(inner, record, "FullRect 应完整暴露内嵌记录");
        assert_eq!(face.family, inner.family, "面片族应与记录族一致");
        assert_eq!(face.key, inner.key, "面片键应与记录键一致");
        assert_eq!(face.region.decode(), I3::new(1, 2, 3), "区域键应可解码");
    }

    #[test]
    fn canonicalize_orders_faces_canonically() {
        // 混合 FullRect 与 Template、不同 family/layer/row/start/key，故意乱序。
        // 排序键 (family, layer, row, start, key) 全部互异，保证排序结果唯一：
        //   f2 (NegX, 0, 1, 1, 1) < f0 (NegX, 0, 1, 2, 0) < f4 (NegX, 0, 1, 3, 3)
        //   < f1 (PosX, 1, 2, 2, 4) < f5 (PosZ, 3, 4, 6, 5) < f3 (SlopeUpXPos, 13, 3, 7, 2)。
        let mut surface = CpuRegionSurface {
            region: RegionKey::encode(I3::new(1, 2, 3)),
            target_revision: 42,
            key_table: KeyTable::default(),
            faces: vec![
                rect_face(SurfaceFamily::NegX, 0, 1, 2, 0), // f0
                rect_face(SurfaceFamily::PosX, 1, 2, 2, 4), // f1
                rect_face(SurfaceFamily::NegX, 0, 1, 1, 1), // f2
                template_face(SurfaceFamily::SlopeUpXPos, [3, 7, 9], 2), // f3
                rect_face(SurfaceFamily::NegX, 0, 1, 3, 3), // f4
                template_face(SurfaceFamily::PosZ, [4, 6, 2], 5), // f5
            ],
            templates: Vec::new(),
        };
        surface.canonicalize(MergeProfile::Profile256);

        // 期望顺序（按上面的排序键推演）。
        let expected: Vec<MergeKeyId> = vec![
            MergeKeyId(1), // f2
            MergeKeyId(0), // f0
            MergeKeyId(3), // f4
            MergeKeyId(4), // f1
            MergeKeyId(5), // f5
            MergeKeyId(2), // f3
        ];
        let actual: Vec<MergeKeyId> = surface.faces.iter().map(|f| f.key).collect();
        assert_eq!(actual, expected, "canonicalize 后应呈 §5.3 规范升序");
        assert!(
            surface.faces.windows(2).all(|w| {
                CpuRegionSurface::face_sort_key(&w[0], MergeProfile::Profile256)
                    <= CpuRegionSurface::face_sort_key(&w[1], MergeProfile::Profile256)
            }),
            "相邻面片排序键应升序"
        );

        // 打乱后再次规范化，结果逐元素一致（确定性）。
        let mut shuffled = surface.faces.clone();
        shuffled.reverse();
        let mut surface2 = CpuRegionSurface {
            faces: shuffled,
            ..surface.clone()
        };
        surface2.canonicalize(MergeProfile::Profile256);
        assert_eq!(surface.faces, surface2.faces, "排序结果应与输入排列无关");
    }

    #[test]
    fn canonicalize_orders_templates_by_sort_key() {
        let mk = |template_id: u16, position: [u16; 3], key: u16| TemplateInstance {
            template_id,
            shape: 0,
            visible_face_mask: 0,
            position,
            key: MergeKeyId(key),
            flags: 0,
        };
        // 排序键 (template_id, z, y, x, key) 全部互异：
        //   t2 (1, 7, 6, 5, 1) < t3 (1, 8, 6, 5, 2) < t4 (1, 8, 7, 5, 3) < t1 (2, 3, 2, 1, 0)。
        let t1 = mk(2, [1, 2, 3], 0);
        let t2 = mk(1, [5, 6, 7], 1);
        let t3 = mk(1, [5, 6, 8], 2);
        let t4 = mk(1, [5, 7, 8], 3);
        let mut surface = CpuRegionSurface {
            region: RegionKey::encode(I3::new(0, 0, 0)),
            target_revision: 0,
            key_table: KeyTable::default(),
            faces: Vec::new(),
            templates: vec![t4, t1, t3, t2],
        };
        surface.canonicalize(MergeProfile::Profile256);

        let keys: Vec<_> = surface.templates.iter().map(|t| t.sort_key()).collect();
        assert!(keys.windows(2).all(|w| w[0] <= w[1]), "模板排序键应升序");
        let ids: Vec<u16> = surface.templates.iter().map(|t| t.template_id).collect();
        assert_eq!(ids, vec![1, 1, 1, 2], "期望 t2 -> t3 -> t4 -> t1");
        assert_eq!(surface.templates[0].position, [5, 6, 7]);
        assert_eq!(surface.templates[1].position, [5, 6, 8]);
        assert_eq!(surface.templates[2].position, [5, 7, 8]);
        assert_eq!(surface.templates[3].position, [1, 2, 3]);
    }
}

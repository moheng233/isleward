use crate::consts::{DefaultRegionProfile, MergeProfile, RegionProfile};

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SurfaceFamily {
    NegX = 0,
    PosX = 1,
    NegY = 2,
    PosY = 3,
    NegZ = 4,
    PosZ = 5,
    SlopeUpXPos = 6,
    SlopeUpXNeg = 7,
    SlopeUpYPos = 8,
    SlopeUpYNeg = 9,
    SlopeDownXPos = 10,
    SlopeDownXNeg = 11,
    SlopeDownYPos = 12,
    SlopeDownYNeg = 13,
    SlopeXYPosPos = 14,
    SlopeXYNegPos = 15,
    SlopeXYPosNeg = 16,
    SlopeXYNegNeg = 17,
}

const REGION_VOXELS: i16 = <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS as i16;
pub const SURFACE_FAMILY_COUNT: usize = 18;

impl SurfaceFamily {
    pub const ALL: [Self; SURFACE_FAMILY_COUNT] = {
        use SurfaceFamily::*;
        [
            NegX,
            PosX,
            NegY,
            PosY,
            NegZ,
            PosZ,
            SlopeUpXPos,
            SlopeUpXNeg,
            SlopeUpYPos,
            SlopeUpYNeg,
            SlopeDownXPos,
            SlopeDownXNeg,
            SlopeDownYPos,
            SlopeDownYNeg,
            SlopeXYPosPos,
            SlopeXYNegPos,
            SlopeXYPosNeg,
            SlopeXYNegNeg,
        ]
    };

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < Self::ALL.len() {
            Some(Self::ALL[v as usize])
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneMapping {
    pub normal_axis: u8,
    pub u_axis: u8,
    pub v_axis: u8,
    pub layer_coefficients: [i16; 3],
    pub layer_offset: i16,
    pub layer_bias: i16,
    pub layer_min: i16,
    pub layer_max: i16,
}

impl PlaneMapping {
    const fn axial(normal_axis: u8, u_axis: u8, v_axis: u8, layer_offset: i16) -> Self {
        let mut layer_coefficients = [0; 3];
        layer_coefficients[normal_axis as usize] = 1;
        Self {
            normal_axis,
            u_axis,
            v_axis,
            layer_coefficients,
            layer_offset,
            layer_bias: 0,
            layer_min: 0,
            layer_max: REGION_VOXELS,
        }
    }

    const fn diagonal(
        normal_axis: u8,
        u_axis: u8,
        v_axis: u8,
        layer_coefficients: [i16; 3],
    ) -> Self {
        let [x, y, z] = layer_coefficients;
        // 格内斜面经过格心；把格心点积写成体素原点点积与整数偏移。
        let layer_offset = (x + y + z) / 2;
        let size = REGION_VOXELS - 1;
        let layer_min = layer_offset - (1 - layer_offset) * size;
        let layer_max = layer_offset + (1 + layer_offset) * size;
        Self {
            normal_axis,
            u_axis,
            v_axis,
            layer_coefficients,
            layer_offset,
            layer_bias: layer_min,
            layer_min,
            layer_max,
        }
    }

    const fn is_diagonal(self) -> bool {
        self.layer_coefficients[self.u_axis as usize] != 0
            || self.layer_coefficients[self.v_axis as usize] != 0
    }

    #[inline]
    pub fn layer_min_in(self, voxels_axis: i16) -> i16 {
        if self.is_diagonal() {
            let size = voxels_axis.clamp(1, REGION_VOXELS) - 1;
            self.layer_offset - (1 - self.layer_offset) * size
        } else {
            self.layer_min
        }
    }

    #[inline]
    pub fn layer_max_in(self, voxels_axis: i16) -> i16 {
        if self.is_diagonal() {
            let size = voxels_axis.clamp(1, REGION_VOXELS) - 1;
            self.layer_offset + (1 + self.layer_offset) * size
        } else {
            self.layer_max.min(voxels_axis)
        }
    }

    #[inline]
    pub fn valid_layer_in(self, layer: i16, voxels_axis: i16) -> bool {
        voxels_axis > 0
            && layer >= self.layer_min_in(voxels_axis)
            && layer <= self.layer_max_in(voxels_axis)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneCell {
    pub layer: i16,
    pub row: u16,
    pub column: u16,
}

pub trait SurfaceFamilyInfo {
    fn mapping(self) -> PlaneMapping;
    fn project(self, voxel: [i32; 3], profile: MergeProfile) -> Option<PlaneCell>;
    fn unproject(self, cell: PlaneCell, profile: MergeProfile) -> Option<[i32; 3]>;
    fn valid_layer(self, layer: i16) -> bool;
}

pub const FAMILY_MAPPINGS: [PlaneMapping; SURFACE_FAMILY_COUNT] = {
    use PlaneMapping as M;
    [
        M::axial(0, 1, 2, 0),
        M::axial(0, 1, 2, 1),
        M::axial(1, 0, 2, 0),
        M::axial(1, 0, 2, 1),
        M::axial(2, 0, 1, 0),
        M::axial(2, 0, 1, 1),
        M::diagonal(2, 0, 1, [1, 0, 1]),
        M::diagonal(2, 0, 1, [-1, 0, 1]),
        M::diagonal(2, 0, 1, [0, 1, 1]),
        M::diagonal(2, 0, 1, [0, -1, 1]),
        M::diagonal(2, 0, 1, [1, 0, -1]),
        M::diagonal(2, 0, 1, [-1, 0, -1]),
        M::diagonal(2, 0, 1, [0, 1, -1]),
        M::diagonal(2, 0, 1, [0, -1, -1]),
        M::diagonal(0, 1, 2, [1, 1, 0]),
        M::diagonal(0, 1, 2, [-1, 1, 0]),
        M::diagonal(0, 1, 2, [1, -1, 0]),
        M::diagonal(0, 1, 2, [-1, -1, 0]),
    ]
};

impl SurfaceFamilyInfo for SurfaceFamily {
    #[inline]
    fn mapping(self) -> PlaneMapping {
        FAMILY_MAPPINGS[self as usize]
    }

    fn project(self, voxel: [i32; 3], profile: MergeProfile) -> Option<PlaneCell> {
        let axis = i32::from(profile.voxels_axis());
        if !voxel.iter().all(|p| (0..axis).contains(p)) {
            return None;
        }
        let m = self.mapping();
        let [x, y, z] = voxel.map(|p| p as i16);
        let [nx, ny, nz] = m.layer_coefficients;
        Some(PlaneCell {
            layer: nx * x + ny * y + nz * z + m.layer_offset,
            row: voxel[m.u_axis as usize] as u16,
            column: voxel[m.v_axis as usize] as u16,
        })
    }

    fn unproject(self, cell: PlaneCell, profile: MergeProfile) -> Option<[i32; 3]> {
        let m = self.mapping();
        let axis = i32::from(profile.voxels_axis());
        if !m.valid_layer_in(cell.layer, axis as i16) {
            return None;
        }
        let [n, u, v] = [m.normal_axis, m.u_axis, m.v_axis].map(usize::from);
        let [cn, cu, cv] = [n, u, v].map(|i| i32::from(m.layer_coefficients[i]));
        let row = i32::from(cell.row);
        let column = i32::from(cell.column);
        let layer = i32::from(cell.layer) - i32::from(m.layer_offset);
        let mut voxel = [0; 3];
        voxel[n] = cn * (layer - cu * row - cv * column);
        voxel[u] = row;
        voxel[v] = column;
        voxel.iter().all(|p| (0..axis).contains(p)).then_some(voxel)
    }

    #[inline]
    fn valid_layer(self, layer: i16) -> bool {
        self.mapping().valid_layer_in(layer, REGION_VOXELS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROFILES: [MergeProfile; 4] = [
        MergeProfile::Profile32,
        MergeProfile::Profile64,
        MergeProfile::Profile128,
        MergeProfile::Profile256,
    ];

    #[test]
    fn family_count_is_eighteen() {
        assert_eq!(SURFACE_FAMILY_COUNT, 18);
        assert_eq!(SurfaceFamily::from_u8(18), None);
        for i in 0..SURFACE_FAMILY_COUNT as u8 {
            assert!(SurfaceFamily::from_u8(i).is_some(), "族 {i} 应存在");
        }
    }

    #[test]
    fn family_roundtrip() {
        for f in 0..SURFACE_FAMILY_COUNT as u8 {
            let family = SurfaceFamily::from_u8(f).unwrap();
            assert_eq!(family.as_u8(), f, "族 {f} roundtrip 失败");
        }
    }

    #[test]
    fn mapping_axes_are_distinct() {
        for f in SurfaceFamily::ALL {
            let m = f.mapping();
            assert_ne!(m.normal_axis, m.u_axis, "{f:?} normal==u");
            assert_ne!(m.normal_axis, m.v_axis, "{f:?} normal==v");
            assert_ne!(m.u_axis, m.v_axis, "{f:?} u==v");
            if f.as_u8() < 6 {
                assert_eq!(m.layer_bias, 0, "{f:?}");
            }
        }
    }

    #[test]
    fn pos_face_layer_is_voxel_plus_one() {
        let profile = MergeProfile::Profile256;
        let cell = SurfaceFamily::PosX.project([0, 5, 7], profile).unwrap();
        assert_eq!(cell.layer, 1);
        assert_eq!(cell.row, 5);
        assert_eq!(cell.column, 7);
        let cell = SurfaceFamily::NegX.project([0, 5, 7], profile).unwrap();
        assert_eq!(cell.layer, 0);
    }

    #[test]
    fn axial_layer_out_of_range_rejected() {
        assert!(!SurfaceFamily::PosZ.valid_layer(REGION_VOXELS + 1));
        assert!(!SurfaceFamily::NegX.valid_layer(-1));
    }

    #[test]
    fn layer_domain_narrows_by_profile() {
        for f in SurfaceFamily::ALL {
            let m = f.mapping();
            for profile in PROFILES {
                let axis = profile.voxels_axis() as i16;
                let (min, max) = match f.as_u8() {
                    0..=5 => (0, axis),
                    6 | 8 | 14 => (1, 2 * axis - 1),
                    11 | 13 | 17 => (1 - 2 * axis, -1),
                    _ => (1 - axis, axis - 1),
                };
                assert_eq!(m.layer_min_in(axis), min, "{f:?}@{profile:?}");
                assert_eq!(m.layer_max_in(axis), max, "{f:?}@{profile:?}");
                assert!(m.valid_layer_in(min, axis));
                assert!(m.valid_layer_in(max, axis));
                assert!(!m.valid_layer_in(min - 1, axis));
                assert!(!m.valid_layer_in(max + 1, axis));
                if profile == MergeProfile::Profile256 {
                    assert_eq!((m.layer_min, m.layer_max), (min, max));
                }
            }
            assert!(f.valid_layer(m.layer_min));
            assert!(f.valid_layer(m.layer_max));
            assert!(!f.valid_layer(m.layer_min - 1));
        }
    }

    #[test]
    fn project_rejects_out_of_domain_coordinates() {
        for family in SurfaceFamily::ALL {
            for coord in [[0, 32, 0], [0, 0, 32], [0, -1, 0], [32, 0, 0]] {
                assert!(family.project(coord, MergeProfile::Profile32).is_none());
            }
        }
        assert!(
            SurfaceFamily::PosX
                .project([0, 32, 0], MergeProfile::Profile256)
                .is_some()
        );
    }

    #[test]
    fn xy_families_project_signed_layers_with_yz_coordinates() {
        for (id, layer, adjacent_x) in [(14, 10, 4), (15, 3, 2), (16, -3, 2), (17, -10, 4)] {
            let family = SurfaceFamily::from_u8(id).unwrap();
            let profile = MergeProfile::Profile32;
            let cell = PlaneCell {
                layer,
                row: 6,
                column: 7,
            };
            assert_eq!(family.project([3, 6, 7], profile), Some(cell));
            assert_eq!(family.unproject(cell, profile), Some([3, 6, 7]));
            assert_eq!(
                family.unproject(PlaneCell { row: 5, ..cell }, profile),
                Some([adjacent_x, 5, 7])
            );
        }
    }

    #[test]
    fn projected_layers_match_template_triangle_planes() {
        let origin = [3, 7, 11];
        let profile = MergeProfile::Profile32;
        let mut checked = 0;
        for template in crate::SHAPE_TEMPLATES.iter() {
            for triangle in &template.triangles {
                let normal = triangle
                    .normal_unscaled()
                    .to_array()
                    .map(|n| if n == 0.0 { 0 } else { n.signum() as i16 });
                if normal.iter().filter(|&&n| n != 0).count() != 2 {
                    continue;
                }
                let family = SurfaceFamily::ALL[6..]
                    .iter()
                    .copied()
                    .find(|f| f.mapping().layer_coefficients == normal)
                    .unwrap();
                let cell = family.project(origin, profile).unwrap();
                for vertex in triangle.vertices {
                    let [x, y, z] = vertex.to_array();
                    let layer = normal[0] as f32 * (x + origin[0] as f32)
                        + normal[1] as f32 * (y + origin[1] as f32)
                        + normal[2] as f32 * (z + origin[2] as f32);
                    assert_eq!(f32::from(cell.layer), layer, "{family:?} {vertex:?}");
                }
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn project_unproject_roundtrip_across_profiles_and_families() {
        for profile in PROFILES {
            let end = i32::from(profile.voxels_axis()) - 1;
            let positions = [0, 1, end / 2, end - 1, end];
            for family in SurfaceFamily::ALL {
                for x in positions {
                    for y in positions {
                        for z in positions {
                            let voxel = [x, y, z];
                            let cell = family.project(voxel, profile).unwrap();
                            assert_eq!(
                                family.unproject(cell, profile),
                                Some(voxel),
                                "{family:?}@{profile:?} {cell:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unproject_rejects_out_of_domain_coordinates() {
        let family = SurfaceFamily::SlopeXYPosPos;
        let profile = MergeProfile::Profile32;
        for (layer, row, column) in [
            (1, 1, 0),
            (63, 30, 0),
            (32, 0, 32),
            (64, 31, 0),
            (1, u16::MAX, 0),
        ] {
            assert_eq!(
                family.unproject(PlaneCell { layer, row, column }, profile),
                None
            );
        }
    }
}

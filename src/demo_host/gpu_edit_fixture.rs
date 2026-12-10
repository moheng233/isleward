//! Pixel-centre-selected, repeatable edit workload for the existing island camera.
//! A single voxel is subpixel at this distance; projecting its centre and rounding
//! does not imply that the resulting sample is inside the voxel.
use super::super::options::EditWorkload;
use super::{
    BASE_MATERIAL, BootError, Camera, DVec3, IVec3, METERS_PER_VOXEL, PATCH_MAX, PATCH_MIN, failure,
};
use glam::{DVec2, DVec4};
use voxel::{Symbol, VoxelModel};
use voxel_render::scene::{CELL_EDGE, CellCoord};

#[derive(Clone, Copy, Debug)]
pub(super) struct Probe {
    pub(super) cell: CellCoord,
    pub(super) pixel: [u32; 2],
    pub(super) voxel: IVec3,
    /// Some only if the entire edited portion of this Cell is occluded in the primary view.
    pub(super) occluder_material: Option<u8>,
    pub(super) projected_pixels: u32,
    pub(super) unoccluded_pixels: u32,
}

pub(super) struct EditFixture {
    pub(super) min: IVec3,
    pub(super) max: IVec3,
    pub(super) probes: Vec<Probe>,
}

impl EditFixture {
    pub(super) fn new(
        camera: &Camera,
        origin: DVec3,
        workload: EditWorkload,
        model: &VoxelModel,
    ) -> Result<Self, BootError> {
        let eye = (camera.position - origin) / METERS_PER_VOXEL;
        let top = f64::from(PATCH_MAX.z + 1);
        let vp = camera
            .view_projection()
            .ok_or_else(|| failure("edit probe needs a nonempty viewport"))?;
        let inv = vp.inverse();
        let size = DVec2::new(f64::from(camera.width), f64::from(camera.height));
        // Only enumerate pixel centres in the projected AABB of the runway patch.
        let mut lo = size;
        let mut hi = DVec2::ZERO;
        for x in [PATCH_MIN.x, PATCH_MAX.x + 1] {
            for y in [PATCH_MIN.y, PATCH_MAX.y + 1] {
                let corner = DVec3::new(x.into(), y.into(), top);
                let clip = vp * ((corner - eye) * METERS_PER_VOXEL).extend(1.0);
                if clip.w <= 0.0 {
                    return Err(failure("runway outside edit camera"));
                }
                let pixel = (DVec2::new(clip.x, -clip.y) / clip.w + DVec2::ONE) * 0.5 * size;
                lo = lo.min(pixel);
                hi = hi.max(pixel);
            }
        }
        let lo = lo.floor().clamp(DVec2::ZERO, size).as_uvec2();
        let hi = hi.ceil().clamp(DVec2::ZERO, size).as_uvec2();
        let zmax = model
            .aabb()
            .ok_or_else(|| failure("missing island for edit probe"))?
            .max
            .z;
        let mut selected = [[None::<(f64, Probe)>; 2]; 4];
        let mut coverage = [[0; 2]; 4];
        let mut voxel_coverage = std::collections::HashMap::<IVec3, [u32; 2]>::new();
        for py in lo.y..hi.y {
            for px in lo.x..hi.x {
                let ndc = (DVec2::new(f64::from(px) + 0.5, f64::from(py) + 0.5) / size) * 2.0
                    - DVec2::ONE;
                let near = inv * DVec4::new(ndc.x, -ndc.y, 1.0, 1.0);
                let ray = near.truncate() / near.w;
                if ray.z >= 0.0 {
                    continue;
                }
                let hit = eye + ray * ((top - eye.z) / ray.z);
                let mut v = hit.floor().as_ivec3();
                v.z = PATCH_MIN.z;
                if !v.cmpge(PATCH_MIN).all() || !v.cmple(PATCH_MAX).all() {
                    continue;
                }
                if model.symbol_at(v) != Symbol::new(1, BASE_MATERIAL) {
                    return Err(failure(format!(
                        "original runway at {v:?} is no longer the expected material"
                    )));
                }
                let key = usize::from(v.x >= 0) + 2 * usize::from(v.y >= 0);
                let occluder = closest_occluder(model, DVec3::new(hit.x, hit.y, top), eye, zmax);
                let layer = usize::from(occluder.is_some());
                coverage[key][layer] += 1;
                if workload == EditWorkload::Single {
                    voxel_coverage.entry(v).or_default()[layer] += 1;
                }
                let local = v.rem_euclid(IVec3::splat(CELL_EDGE));
                if local.x == 0
                    || local.y == 0
                    || local.x == CELL_EDGE - 1
                    || local.y == CELL_EDGE - 1
                {
                    continue;
                }
                let phase = hit.truncate() - hit.truncate().floor();
                let margin = phase.min(DVec2::ONE - phase).min_element();
                if margin < 0.10 {
                    continue;
                }
                if selected[key][layer].is_some_and(|(best, _)| margin <= best) {
                    continue;
                }
                selected[key][layer] = Some((
                    margin,
                    Probe {
                        cell: CellCoord::containing(v),
                        voxel: v,
                        pixel: [px, py],
                        occluder_material: occluder,
                        projected_pixels: 0,
                        unoccluded_pixels: 0,
                    },
                ));
            }
        }
        let probes: Vec<_> = selected
            .into_iter()
            .zip(coverage)
            .filter_map(|(layers, [visible, hidden])| {
                let (score, mut p) = layers[usize::from(visible == 0)]?;
                p.projected_pixels = visible + hidden;
                p.unoccluded_pixels = visible;
                Some((score, p))
            })
            .collect();
        if workload == EditWorkload::Single {
            let no_sample = || {
                failure(
                    "no unoccluded pixel centre inside a single runway voxel; cannot benchmark this viewport",
                )
            };
            let (_, mut probe) = probes
                .into_iter()
                .filter(|(_, p)| p.occluder_material.is_none())
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .ok_or_else(no_sample)?;
            let [visible, hidden] = voxel_coverage[&probe.voxel];
            probe.projected_pixels = visible + hidden;
            probe.unoccluded_pixels = visible;
            Ok(Self {
                min: probe.voxel,
                max: probe.voxel,
                probes: vec![probe],
            })
        } else if probes.len() == 4 && probes.iter().any(|(_, p)| p.occluder_material.is_none()) {
            Ok(Self {
                min: PATCH_MIN,
                max: PATCH_MAX,
                probes: probes.into_iter().map(|(_, p)| p).collect(),
            })
        } else {
            Err(failure(format!(
                "runway four-Cell edit needs four stable probes and at least one visible edit; found {} at {}x{}",
                probes.len(),
                camera.width,
                camera.height
            )))
        }
    }
}

// The island is rigid, opaque, and all runway/tower shapes are cubes. Walk from
// the runway towards the eye and return the *frontmost* blocking cube's material.
// Other entities are deliberately not treated as CPU ground truth: verify every pixel on GPU.
fn closest_occluder(model: &VoxelModel, start: DVec3, eye: DVec3, zmax: i32) -> Option<u8> {
    let dir = eye - start;
    debug_assert!(dir.z > 0.0);
    let mut front = None;
    let mut v = start.floor().as_ivec3();
    let mut step = IVec3::ZERO;
    let mut next = DVec3::splat(f64::INFINITY);
    let mut dt = next;
    for i in 0..3 {
        if dir[i] != 0.0 {
            step[i] = if dir[i] > 0.0 { 1 } else { -1 };
            let boundary = v[i] + i32::from(step[i] > 0);
            next[i] = (f64::from(boundary) - start[i]) / dir[i];
            dt[i] = 1.0 / dir[i].abs();
        }
    }
    while v.z <= zmax {
        let symbol = model.symbol_at(v);
        if !symbol.is_air() {
            front = Some(symbol.material());
        }
        let t = next.min_element();
        if t >= 1.0 {
            break;
        }
        for i in 0..3 {
            if next[i] == t {
                v[i] += step[i];
                next[i] += dt[i];
            }
        }
    }
    front
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_centres_cover_four_distinct_cells_and_single_is_one_interior_voxel() {
        let mut model = VoxelModel::empty();
        let mut tx = model.begin_edit();
        tx.fill(PATCH_MIN, PATCH_MAX, Symbol::new(1, BASE_MATERIAL))
            .unwrap();
        tx.publish();
        for origin in [DVec3::ZERO, DVec3::new(1e9, -1e9, 1e9)] {
            let mut camera = crate::demo::island::camera(origin);
            camera.resize(2560, 1440);
            let patch = EditFixture::new(&camera, origin, EditWorkload::Patch, &model).unwrap();
            let cells: std::collections::HashSet<_> = patch.probes.iter().map(|p| p.cell).collect();
            assert_eq!(cells.len(), 4);
            let one = EditFixture::new(&camera, origin, EditWorkload::Single, &model).unwrap();
            assert_eq!(one.min, one.max);
            assert_eq!(one.min, one.probes[0].voxel);
            assert!(patch.probes.iter().any(|p| p.pixel == one.probes[0].pixel));
        }
    }

    #[test]
    fn fourth_runway_quadrant_is_occluded_not_four_visible_material_flips() {
        let origin = DVec3::ZERO;
        let mut model = VoxelModel::empty();
        let mut tx = model.begin_edit();
        tx.fill(PATCH_MIN, PATCH_MAX, Symbol::new(1, BASE_MATERIAL))
            .unwrap();
        tx.fill(
            IVec3::new(64, -112, 0),
            IVec3::new(79, -97, 47),
            Symbol::new(1, 21),
        )
        .unwrap();
        tx.fill(
            IVec3::new(52, -124, 40),
            IVec3::new(91, -85, 55),
            Symbol::new(1, 29),
        )
        .unwrap();
        tx.publish();
        let mut camera = crate::demo::island::camera(origin);
        camera.resize(2560, 1440);
        let f = EditFixture::new(&camera, origin, EditWorkload::Patch, &model).unwrap();
        let p = f
            .probes
            .iter()
            .find(|p| p.cell.0 == IVec3::new(0, -1, 0))
            .unwrap();
        assert_eq!(
            (p.occluder_material, p.projected_pixels, p.unoccluded_pixels),
            (Some(29), 14, 0)
        );
        assert_eq!(
            f.probes
                .iter()
                .filter(|p| p.occluder_material.is_none())
                .count(),
            3
        );
    }
}

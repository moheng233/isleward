use crate::compositor::Item;
use glam::{DMat4, DVec3, IVec3};
use isleward_logic::{
    logic::Pose,
    placement::{Action, Animation, Change},
};
use render_view::METERS_PER_VOXEL;
use std::collections::HashMap;
use voxel::Shape;

pub struct Selection {
    pub min: IVec3,
    pub max: IVec3,
    pub color: [f32; 3],
}

pub struct Ghost {
    pub cell: IVec3,
    pub shape: Shape,
    pub color: [f32; 3],
}

pub struct VoxelPreview<'a> {
    pub pose: Pose,
    pub animations: Vec<Animation<'a>>,
    pub ghosts: Vec<Ghost>,
    pub selection: Option<Selection>,
}

// Each xyz lane holds the -/+ neighbour shapes (two exact bytes in an f32).
// Only exchange inputs: the GPU decides whether and where faces touch.
fn link_ghosts(data: &mut [Item], cells: &HashMap<IVec3, usize>) {
    for (&cell, &index) in cells {
        for (axis, step) in [IVec3::X, IVec3::Y, IVec3::Z].into_iter().enumerate() {
            if let Some(&other) = cell.checked_add(step).and_then(|n| cells.get(&n)) {
                data[index][3][axis] += data[other][1][3] * 256.;
                data[other][3][axis] += data[index][1][3];
            }
        }
    }
}

fn shape(change: &Change) -> u8 {
    if change.after.is_air() {
        change.before.shape()
    } else {
        change.after.shape()
    }
}

fn solid_box(animation: &Animation<'_>) -> bool {
    let size = animation.max.as_i64vec3() - animation.min.as_i64vec3() + 1;
    size.to_array()
        .into_iter()
        .try_fold(1usize, |n, s| n.checked_mul(s as usize))
        == Some(animation.changes.len())
        && animation.changes.iter().all(|c| shape(c) == 1)
}

impl VoxelPreview<'_> {
    pub(crate) fn encode(self, eye: DVec3, projection: DMat4, data: &mut Vec<Item>) -> u32 {
        let local_eye = self.pose.rotation.conjugate() * (eye - self.pose.translation);
        let local_projection = projection * DMat4::from_quat(self.pose.rotation);
        let mut cells = HashMap::new();
        let bounds = |lo: IVec3, hi: IVec3, color: [f32; 3], shape: u8, mode: f32| {
            let p = (lo.as_dvec3() * METERS_PER_VOXEL - local_eye).as_vec3();
            let size = (hi.as_i64vec3() - lo.as_i64vec3() + 1).as_vec3();
            [
                p.extend(mode).to_array(),
                size.extend(shape as f32).to_array(),
                [color[0], color[1], color[2], 0.],
                [0.; 4],
            ]
        };
        // Coverage references the original transaction, never the current brush or a new clock.
        data.push(local_projection.as_mat4().to_cols_array_2d());
        let first = 1 + self.animations.len();
        data.resize(first, [[0.; 4]; 4]);
        for (i, a) in self.animations.iter().enumerate() {
            let mut descriptor = bounds(a.min, a.max, [0.; 3], 1, 1.);
            descriptor[2] = match a.action {
                Action::Place => [0., a.progress, 0., 0.],
                Action::Dismantle => [1., 1. - a.progress, 0., 0.],
                Action::Destroy => [2., a.flash, 0., 0.],
            };
            data[i + 1] = descriptor;
            // A neighbouring preview must still clip against individual transaction cells.
            let isolated = self.animations.len() == 1
                && self.ghosts.iter().all(|g| {
                    (g.cell.as_i64vec3() - a.max.as_i64vec3()).max_element() > 1
                        || (a.min.as_i64vec3() - g.cell.as_i64vec3()).max_element() > 1
                });
            if isolated && solid_box(a) {
                let mut item = bounds(a.min, a.max, [0.; 3], 1, 1.);
                item[3][3] = (i + 1) as f32;
                data.push(item);
                continue;
            }
            for change in a.changes {
                let cell = change.cell;
                cells.insert(cell, data.len());
                let mut item = bounds(cell, cell, [0.; 3], shape(change), 1.);
                item[3][3] = (i + 1) as f32;
                data.push(item);
            }
        }
        for g in self.ghosts {
            cells.insert(g.cell, data.len());
            data.push(bounds(g.cell, g.cell, g.color, g.shape.as_u8(), 2.));
        }
        if let Some(s) = self.selection {
            data.push(bounds(s.min, s.max, s.color, 1, 3.));
        }
        link_ghosts(data, &cells);
        first as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_are_reciprocal_and_keep_missing_and_partial_shapes() {
        let mut data = vec![[[0.; 4]; 4]; 8];
        let p = IVec3::new(-1, -32, 7);
        let mut cells = HashMap::from([(p, 1)]);
        data[1][1][3] = 1.;
        for (i, step) in [IVec3::X, IVec3::Y, IVec3::Z].into_iter().enumerate() {
            cells.insert(p - step, 2 + i);
            cells.insert(p + step, 5 + i);
            data[2 + i][1][3] = 1.;
            data[5 + i][1][3] = (23 + i) as f32;
        }
        link_ghosts(&mut data, &cells);
        for i in 0..3 {
            assert_eq!(data[1][3][i], 1. + 256. * (23 + i) as f32);
            assert_eq!(data[2 + i][3][i], 256.);
            assert_eq!(data[5 + i][3][i], 1.);
            assert_eq!(data[2 + i][3][(i + 1) % 3], 0.);
        }
    }
}

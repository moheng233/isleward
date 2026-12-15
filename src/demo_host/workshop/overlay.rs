use super::super::overlay::{Instances, Item, effect};
use super::*;
use std::collections::HashMap;

// Each xyz lane holds the -/+ neighbour shapes (two exact bytes in an f32).
// Only exchange inputs: the GPU decides whether and where faces touch.
fn link_ghosts(data: &mut [Item], cells: &HashMap<IVec3, usize>) {
    for (&cell, &index) in cells {
        for (axis, step) in [IVec3::X, IVec3::Y, IVec3::Z].into_iter().enumerate() {
            if let Some(&other) = cells.get(&(cell + step)) {
                data[index][3][axis] += data[other][1][3] * 256.;
                data[other][3][axis] += data[index][1][3];
            }
        }
    }
}

pub(super) fn instances(host: &Workshop, preview: Preview) -> (Instances, usize) {
    let cam = &host.camera;
    let mut data = vec![cam.view_projection().unwrap().as_mat4().to_cols_array_2d()];
    let mut ghosts = HashMap::new();
    let bounds = |r: Region, color: [f32; 3], shape: u8, mode: f32, phase: f32| {
        let p = (r.lo.as_dvec3() / 8. - cam.position).as_vec3();
        [
            p.extend(mode).to_array(),
            r.size().as_vec3().extend(shape as f32).to_array(),
            [color[0], color[1], color[2], phase],
            [0.; 4],
        ]
    };
    // [camera][one effect descriptor per modification][coverage][brush][HUD].
    // The descriptors are not drawn. Sparse coverage references its descriptor,
    // never an independent timer, brush material, or live model lookup.
    let effects: Vec<_> = host
        .agenda
        .active()
        .filter_map(|tx| tx.animation(host.tick))
        .collect();
    let first = (1 + effects.len()) as u32;
    data.resize(first as usize, [[0.; 4]; 4]);
    for (i, a) in effects.iter().enumerate() {
        let region = Region {
            lo: a.min,
            hi: a.max,
        };
        let mut descriptor = bounds(region, [0.; 3], 1, 1., 0.);
        descriptor[2] = effect(a.action, a.progress, a.flash);
        data[i + 1] = descriptor;
        let shape = |change: &crate::demo::gs0::placement::Change| {
            if change.after.is_air() {
                change.before.shape()
            } else {
                change.after.shape()
            }
        };
        // Only collapse a proven solid box. Neighbour clipping still applies
        // between distinct orders and between live stamps and brush previews.
        let single_box = effects.len() == 1
            && preview.area.is_none_or(|p| {
                host.brush.tool != Tool::Place
                    || (p.lo.cmpge(region.lo).all() && p.hi.cmple(region.hi).all())
                    || (p.lo - region.hi).max_element() > 1
                    || (region.lo - p.hi).max_element() > 1
            })
            && region.volume() as usize == a.changes.len()
            && a.changes.iter().all(|c| shape(c) == 1);
        if single_box {
            let mut item = bounds(region, [0.; 3], 1, 1., 0.);
            item[3][3] = (i + 1) as f32;
            data.push(item);
        } else {
            for change in a.changes {
                let cell = change.cell;
                ghosts.insert(cell, data.len());
                let mut item = bounds(
                    Region { lo: cell, hi: cell },
                    [0.; 3],
                    shape(change),
                    1.,
                    0.,
                );
                item[3][3] = (i + 1) as f32;
                data.push(item);
            }
        }
    }
    let mut editable = 0;
    if let Some(area) = preview.area {
        let place = host.brush.tool == Tool::Place;
        let color = if area.volume() > brush::MAX_CELLS {
            [1., 0.03, 0.02]
        } else if place {
            [0.02, 0.86, 1.]
        } else {
            [1., 0.22, 0.045]
        };
        if (place || host.brush.dragging()) && area.volume() <= brush::MAX_CELLS {
            for cell in area.cells().filter(|&c| {
                host.agenda.model.symbol_at(c).is_air() == place && !host.agenda.reserved(c)
            }) {
                editable += 1;
                if !place {
                    continue;
                }
                ghosts.insert(cell, data.len());
                data.push(bounds(
                    Region { lo: cell, hi: cell },
                    MATERIALS[host.brush.material].2,
                    preview.symbol.shape(),
                    2.,
                    0.,
                ));
            }
        }
        data.push(bounds(area, color, 1, 3., 0.));
    }
    link_ghosts(&mut data, &ghosts);
    let split = data.len() as u32;
    (Instances { data, first, split }, editable)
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

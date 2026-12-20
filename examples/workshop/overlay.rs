use super::*;
use isleward_render::preview::{Ghost, Selection, VoxelPreview};

pub(super) fn preview<'a>(
    state: &'a SpatialSnapshot,
    tick: u64,
    brush: &Brush,
    preview: Preview,
) -> (VoxelPreview<'a>, usize) {
    let mut voxels = VoxelPreview {
        pose: state.pose,
        animations: state.active().filter_map(|tx| tx.animation(tick)).collect(),
        ghosts: Vec::new(),
        selection: None,
    };
    let Some(area) = preview.area else {
        return (voxels, 0);
    };
    let place = brush.tool == Tool::Place;
    let too_large = area.volume() > brush::MAX_CELLS;
    let color = if too_large {
        [1., 0.03, 0.02]
    } else if place {
        [0.02, 0.86, 1.]
    } else {
        [1., 0.22, 0.045]
    };
    voxels.selection = Some(Selection {
        min: area.lo,
        max: area.hi,
        color,
    });
    if too_large || !(place || brush.dragging()) {
        return (voxels, 0);
    }
    let cells = area.cells().filter(|&c| {
        state.voxels.symbol_at(c).is_air() == place
            && !state.reserved(c)
            && state.parts.occupant(c).is_none()
    });
    if !place {
        return (voxels, cells.count());
    }
    let shape = preview.symbol.state().geometry();
    let color = MATERIALS[brush.material].0.color;
    voxels
        .ghosts
        .extend(cells.map(|cell| Ghost { cell, shape, color }));
    let editable = voxels.ghosts.len();
    (voxels, editable)
}

use super::*;
use crate::{
    logic::{PlacementConflicts, PlacementSpace},
    part::{CellBox, PartKey, ResolvedPlacement},
};
use isleward_render::{
    PartIntent, PartPreview, PreviewModel,
    preview::{Ghost, PlacementGrid, Selection, VoxelPreview},
};
use voxel::model::I3Ops;

pub(super) struct Guidance {
    pub frames: Vec<CellBox>,
    pub intent: PartIntent,
    pub model: Option<(ResolvedPlacement, IVec3, Face)>,
    pub conflicts: PlacementConflicts,
    pub geometric_conflict: bool,
    pub unsupported: Vec<IVec3>,
    pub label: Option<String>,
    excluded: Vec<bool>,
}

impl Default for Guidance {
    fn default() -> Self {
        Self {
            frames: Vec::new(),
            intent: PartIntent::Inspect,
            model: None,
            conflicts: PlacementConflicts::default(),
            geometric_conflict: false,
            unsupported: Vec::new(),
            label: None,
            excluded: Vec::new(),
        }
    }
}

impl Guidance {
    pub fn issues(&self) -> Option<String> {
        let mut notes = Vec::new();
        for (count, reason) in [
            (self.conflicts.occupied.len(), "冲突"),
            (self.conflicts.reserved.len(), "预留"),
            (usize::from(self.geometric_conflict), "实体穿入"),
            (self.unsupported.len(), "缺少草地支撑"),
        ] {
            if count > 0 {
                notes.push(format!("{reason} {count} 格"));
            }
        }
        (!notes.is_empty()).then(|| notes.join("    "))
    }

    pub fn grid(&self, pose: Pose) -> Option<PlacementGrid> {
        let &(_, cell, face) = self.model.as_ref()?;
        Some(PlacementGrid { pose, cell, face })
    }

    pub fn preview(&self, state: &SpatialSnapshot) -> Option<PartPreview<'_>> {
        if self.frames.is_empty() && self.excluded.is_empty() {
            return None;
        }
        let mut preview = PartPreview::frames(state.pose, &self.frames, self.intent);
        if let Some((placement, target, _)) = &self.model {
            preview.model = Some(PreviewModel {
                parent: state.id,
                placement,
            });
            preview.anchor = Some(*target);
        }
        preview.occupied = &self.conflicts.occupied;
        preview.reserved = &self.conflicts.reserved;
        preview.unsupported = &self.unsupported;
        Some(preview)
    }

    fn dismantle(state: &SpatialSnapshot, region: Region) -> Self {
        let mut result = Self::default();
        if state.parts.is_empty() {
            return result;
        }
        let bounds = CellBox {
            min: region.lo,
            max: region.hi + IVec3::ONE,
        };
        let blocks = Region {
            lo: (region.lo - IVec3::ONE).block(),
            hi: (region.hi + IVec3::ONE).block(),
        };
        let mut affected = std::collections::BTreeSet::new();
        for block in blocks.cells() {
            for part in state.parts.in_block(block) {
                if let Some(cell) = part.support()
                    && bounds.contains(cell)
                    && !state.reserved(cell)
                    && !state.removing(part.key())
                    && affected.insert(part.key())
                {
                    result.unsupported.push(cell);
                    result.frames.push(part.extent());
                }
            }
        }
        if !affected.is_empty() {
            result.intent = PartIntent::Blocked;
            result.label = Some(format!(
                "涉及 {} 件部件的支撑，请先拆除部件",
                affected.len()
            ));
        }
        result
    }

    fn brush(state: &SpatialSnapshot, region: Region, symbol: Symbol) -> Self {
        let mut result = Self::default();
        let bounds = CellBox {
            min: region.lo,
            max: region.hi + IVec3::ONE,
        };
        let mut conflicts = state.placement_conflicts(&[bounds]);
        let mut occupied = conflicts
            .occupied
            .iter()
            .map(|cell| cell.to_array())
            .collect::<std::collections::BTreeSet<_>>();
        occupied.extend(
            region
                .cells()
                .filter(|&cell| state.blocked_cell(cell, symbol))
                .map(|cell| cell.to_array()),
        );
        conflicts.occupied = occupied.into_iter().map(IVec3::from).collect();
        if conflicts.occupied.is_empty() && conflicts.reserved.is_empty() {
            return result;
        }
        result.frames.extend(
            conflicts
                .parts
                .iter()
                .filter_map(|&key| state.parts.get(key).map(|p| p.extent())),
        );
        let size = region.size();
        result.excluded.resize(region.volume() as usize, false);
        for &cell in conflicts.occupied.iter().chain(&conflicts.reserved) {
            let d = cell - region.lo;
            let i = d.x + size.x * (d.y + size.y * d.z);
            result.excluded[i as usize] = true;
        }
        result.conflicts = conflicts;
        result.label = result.issues();
        result
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Focus {
    Part(fittings::PartTool, HitTarget, bool),
    Inspect(PartKey),
    Brush(Region, Symbol),
    Dismantle(Region),
}

impl Focus {
    pub fn query(self, state: &SpatialSnapshot, catalog: Option<&fittings::Catalog>) -> Guidance {
        match self {
            Self::Brush(area, symbol) => Guidance::brush(state, area, symbol),
            Self::Dismantle(area) => Guidance::dismantle(state, area),
            Self::Inspect(key) => {
                let mut info = Guidance::default();
                if let Some(part) = state.parts.get(key) {
                    info.frames.push(part.extent());
                    info.label = Some("左键吸取部件    F 切换拆除".into());
                }
                info
            }
            Self::Part(tool, target, removing) => match catalog
                .ok_or("部件库不可用")
                .and_then(|c| tool.aim(c, state, target, removing))
            {
                Ok(aim) => aim.guidance,
                Err(message) => Guidance {
                    label: Some(message.into()),
                    ..Guidance::default()
                },
            },
        }
    }
}

pub(super) struct Cache {
    focus: Focus,
    space: PlacementSpace,
    pub guidance: Guidance,
}

impl Cache {
    pub fn update(
        slot: &mut Option<Self>,
        state: &SpatialSnapshot,
        focus: Option<Focus>,
        catalog: Option<&fittings::Catalog>,
    ) {
        let Some(focus) = focus else {
            *slot = None;
            return;
        };
        if slot
            .as_ref()
            .is_some_and(|c| c.focus == focus && c.space.matches(state))
        {
            return;
        }
        *slot = Some(Self {
            focus,
            space: state.placement_space(),
            guidance: focus.query(state, catalog),
        });
    }
}

pub(super) fn preview<'a>(
    state: &'a SpatialSnapshot,
    tick: u64,
    brush: &Brush,
    preview: Preview,
    guidance: Option<&Guidance>,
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
    let place = brush.placing_voxels();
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
    if !place {
        let editable = area
            .cells()
            .filter(|&c| !state.voxels.symbol_at(c).is_air() && !state.reserved(c))
            .count();
        return (voxels, editable);
    }
    let excluded = &guidance
        .expect("placement requires an inspected region")
        .excluded;
    let shape = preview.symbol.state().geometry();
    let color = MATERIALS[brush.material].0.color;
    voxels
        .ghosts
        .extend(area.cells().enumerate().filter_map(|(i, cell)| {
            (excluded.is_empty() || !excluded[i]).then_some(Ghost { cell, shape, color })
        }));
    let editable = voxels.ghosts.len();
    (voxels, editable)
}

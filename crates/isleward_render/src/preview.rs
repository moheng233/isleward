use crate::compositor::Item;
use glam::{DMat4, DVec3, IVec3, Vec3};
use isleward_logic::{
    logic::{Pose, SpatialId, SpatialSnapshot},
    part::{CellBox, PartInstance, ResolvedPlacement},
    placement::{Action, Animation, Change},
};
use render_view::METERS_PER_VOXEL;
use std::{collections::HashMap, ops::Range};
use voxel::{Face, Orientation, Shape, Spin};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacementGrid {
    pub pose: Pose,
    pub cell: IVec3,
    pub face: Face,
}

impl PlacementGrid {
    pub(crate) fn encode(self, eye: DVec3, projection: DMat4, height: u32) -> Item {
        let [u, v, outward] = Orientation {
            base: self.face,
            spin: Spin::Deg0,
        }
        .axes()
        .map(|axis| DVec3::from_array(axis.map(f64::from)));
        let center = self.cell.as_dvec3() + (DVec3::ONE - outward) * 0.5;
        let local_eye = self.pose.rotation.conjugate() * (eye - self.pose.translation);
        let clip = projection * DMat4::from_quat(self.pose.rotation);
        let origin = center * METERS_PER_VOXEL - local_eye;
        let project = |dir: DVec3| {
            (clip * (dir * METERS_PER_VOXEL).extend(0.))
                .as_vec4()
                .to_array()
        };
        // Keep metre lines fixed to the parent's lattice, even at large negative coordinates.
        let phase = |axis| center.dot(axis).rem_euclid(1. / METERS_PER_VOXEL) as f32;
        [
            (clip * origin.extend(1.)).as_vec4().to_array(),
            project(u),
            project(v),
            [
                phase(u),
                phase(v),
                (height as f32 / 1080.).clamp(1., 1.6),
                0.,
            ],
        ]
    }
}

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

struct ShellCell {
    position: IVec3,
    shape: u8,
    neighbors: [u16; 3],
    color: [f32; 3],
}

pub struct StructureGhost {
    source: SpatialId,
    shell: Vec<ShellCell>,
    parts: Vec<PartInstance>,
}

impl StructureGhost {
    pub fn new(source: &SpatialSnapshot, palette: &[[f32; 3]; 256]) -> Self {
        let mut shell = Vec::new();
        source.visit_occupied_voxels(|position, symbol| {
            let at = |offset| {
                position
                    .checked_add(offset)
                    .map_or(0, |p| source.voxels.symbol_at(p).shape())
            };
            let neighbors = IVec3::AXES.map(|axis| u16::from_le_bytes([at(-axis), at(axis)]));
            let shape = symbol.shape();
            // Keep interior neighbours in the shell's face masks, including every partial shape.
            if shape == Shape::Full.as_u8() && neighbors == [0x0101; 3] {
                return;
            }
            shell.push(ShellCell {
                position,
                shape,
                neighbors,
                color: palette[symbol.material() as usize],
            });
        });
        Self {
            source: source.id,
            shell,
            parts: source.parts.iter().cloned().collect(),
        }
    }

    pub fn preview(&self, pose: Pose, intent: PartIntent) -> PartPreview<'_> {
        let mut result =
            PartPreview::frames(pose, &[], intent).with_instances(self.source, &self.parts);
        result.shell = &self.shell;
        result
    }
}

pub(crate) struct ShellPage<'a> {
    pose: Pose,
    blocked: bool,
    cells: &'a [ShellCell],
}

impl ShellPage<'_> {
    pub(crate) fn encode(&self, eye: DVec3, projection: DMat4, data: &mut Vec<Item>) -> Range<u32> {
        let local = LocalView::push(self.pose, eye, projection, data);
        let first = data.len() as u32;
        data.extend(self.cells.iter().map(|c| {
            let color = if self.blocked {
                [1., 0.018, 0.036]
            } else {
                c.color
            };
            let mut item = local.bounds(c.position, Vec3::ONE, color, c.shape, 2.);
            item[3][..3].copy_from_slice(&c.neighbors.map(f32::from));
            item
        }));
        first..data.len() as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartIntent {
    Place,
    Blocked,
    Inspect,
    Remove,
}

pub struct PreviewModel<'a> {
    pub parent: SpatialId,
    pub placement: &'a ResolvedPlacement,
}

pub struct PartPreview<'a> {
    pub pose: Pose,
    pub boxes: &'a [CellBox],
    pub intent: PartIntent,
    pub model: Option<PreviewModel<'a>>,
    pub(crate) instances: Option<(SpatialId, &'a [PartInstance])>,
    shell: &'a [ShellCell],
    pub anchor: Option<IVec3>,
    pub occupied: &'a [IVec3],
    pub reserved: &'a [IVec3],
    pub unsupported: &'a [IVec3],
}

#[derive(Default)]
pub(crate) struct Guides {
    pub frames: Range<u32>,
    pub cells: Range<u32>,
    pub marker: Range<u32>,
}

impl Guides {
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty() && self.cells.is_empty() && self.marker.is_empty()
    }
}

struct LocalView {
    eye: DVec3,
    matrix: f32,
}

impl LocalView {
    fn push(pose: Pose, eye: DVec3, projection: DMat4, data: &mut Vec<Item>) -> Self {
        let matrix = data.len() as f32;
        let projection = projection * DMat4::from_quat(pose.rotation);
        data.push(projection.as_mat4().to_cols_array_2d());
        Self {
            eye: pose.rotation.conjugate() * (eye - pose.translation),
            matrix,
        }
    }

    fn bounds(&self, min: IVec3, size: Vec3, color: [f32; 3], shape: u8, mode: f32) -> Item {
        let p = (min.as_dvec3() * METERS_PER_VOXEL - self.eye).as_vec3();
        [
            p.extend(mode).to_array(),
            size.extend(shape as f32).to_array(),
            [color[0], color[1], color[2], self.matrix],
            [0.; 4],
        ]
    }
}

impl<'a> PartPreview<'a> {
    pub fn frames(pose: Pose, boxes: &'a [CellBox], intent: PartIntent) -> Self {
        Self {
            pose,
            boxes,
            intent,
            model: None,
            instances: None,
            shell: &[],
            anchor: None,
            occupied: &[],
            reserved: &[],
            unsupported: &[],
        }
    }

    pub fn with_instances(mut self, parent: SpatialId, instances: &'a [PartInstance]) -> Self {
        self.instances = (!instances.is_empty()).then_some((parent, instances));
        self
    }

    pub(crate) fn shell_pages(&self, capacity: usize) -> impl Iterator<Item = ShellPage<'_>> {
        self.shell.chunks(capacity - 1).map(|cells| ShellPage {
            pose: self.pose,
            blocked: self.intent == PartIntent::Blocked,
            cells,
        })
    }

    pub(crate) fn encode(
        &self,
        eye: DVec3,
        projection: DMat4,
        size: [u32; 2],
        data: &mut Vec<Item>,
    ) -> Guides {
        let local = LocalView::push(self.pose, eye, projection, data);
        let first = data.len() as u32;
        let color = match self.intent {
            PartIntent::Place => [0.18, 1., 0.82],
            PartIntent::Blocked => [0.72, 0.90, 1.],
            PartIntent::Inspect => [0.96, 0.98, 1.],
            PartIntent::Remove => [1., 0.28, 0.025],
        };
        let viewport = [size[0] as f32, size[1] as f32, 0., 0.];
        for b in self.boxes.iter().filter(|b| b.min.cmplt(b.max).all()) {
            let size = (b.max.as_i64vec3() - b.min.as_i64vec3()).as_vec3();
            let mut item = local.bounds(b.min, size, color, 0, 4.);
            item[3] = viewport;
            data.push(item);
        }
        let frames = first..data.len() as u32;
        let mut cells = HashMap::with_capacity(self.occupied.len() + self.reserved.len());
        for (issues, mode, color) in [
            (self.reserved, 6., [1., 0.48, 0.015]),
            (self.occupied, 5., [1., 0.018, 0.036]),
        ] {
            for &p in issues {
                cells.insert(p, data.len());
                data.push(local.bounds(p, Vec3::ONE, color, 1, mode));
            }
        }
        link_ghosts(data, &cells);
        for &cell in self.unsupported {
            data.push(local.bounds(cell, Vec3::ONE, [1., 0.83, 0.045], 0, 7.));
        }
        let cells = frames.end..data.len() as u32;
        if let Some(cell) = self.anchor {
            let mut item = local.bounds(cell, Vec3::ONE, [0.94, 1., 1.], 0, 8.);
            item[3] = viewport;
            data.push(item);
        }
        let marker = cells.end..data.len() as u32;
        Guides {
            frames,
            cells,
            marker,
        }
    }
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
    pub(crate) fn encode(&self, eye: DVec3, projection: DMat4, data: &mut Vec<Item>) -> Range<u32> {
        let local = LocalView::push(self.pose, eye, projection, data);
        let mut cells = HashMap::new();
        let bounds = |lo: IVec3, hi: IVec3, color: [f32; 3], shape: u8, mode: f32| {
            let size = (hi.as_i64vec3() - lo.as_i64vec3() + 1).as_vec3();
            local.bounds(lo, size, color, shape, mode)
        };
        // Coverage references the original transaction, never the current brush or a new clock.
        let effects = data.len();
        let first = effects + self.animations.len();
        data.resize(first, [[0.; 4]; 4]);
        for (effect, a) in (effects..first).zip(&self.animations) {
            let mut descriptor = bounds(a.min, a.max, [0.; 3], 1, 1.);
            descriptor[2] = match a.action {
                Action::Place => [0., a.progress, 0., 0.],
                Action::Dismantle => [1., 1. - a.progress, 0., 0.],
                Action::Destroy => [2., a.flash, 0., 0.],
            };
            data[effect] = descriptor;
            // A neighbouring preview must still clip against individual transaction cells.
            let isolated = self.animations.len() == 1
                && self.ghosts.iter().all(|g| {
                    (g.cell.as_i64vec3() - a.max.as_i64vec3()).max_element() > 1
                        || (a.min.as_i64vec3() - g.cell.as_i64vec3()).max_element() > 1
                });
            if isolated && solid_box(a) {
                let mut item = bounds(a.min, a.max, [0.; 3], 1, 1.);
                item[3][3] = effect as f32;
                data.push(item);
                continue;
            }
            for change in a.changes {
                let cell = change.cell;
                cells.insert(cell, data.len());
                let mut item = bounds(cell, cell, [0.; 3], shape(change), 1.);
                item[3][3] = effect as f32;
                data.push(item);
            }
        }
        for g in &self.ghosts {
            cells.insert(g.cell, data.len());
            data.push(bounds(g.cell, g.cell, g.color, g.shape.as_u8(), 2.));
        }
        if let Some(s) = &self.selection {
            data.push(bounds(s.min, s.max, s.color, 1, 3.));
        }
        link_ghosts(data, &cells);
        // The vertex shader clips all six faces of these cubes. Keep their links on the shell.
        let mut end = first;
        for index in first..data.len() {
            let item = &data[index];
            if item[1][3] == 1. && item[3][..3] == [257.; 3] {
                continue;
            }
            if index != end {
                data[end] = data[index];
            }
            end += 1;
        }
        data.truncate(end);
        first as u32..data.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_stays_on_each_mounting_face_when_its_parent_moves() {
        let pose = Pose {
            translation: DVec3::new(1e9, -1e9, 1e9),
            rotation: glam::DQuat::from_rotation_y(0.67) * glam::DQuat::from_rotation_z(1.17),
        };
        let cell = IVec3::new(-134_217_735, 72, -129);
        let origin = cell.as_dvec3() * METERS_PER_VOXEL;
        let eye = pose.translation + pose.rotation * origin + DVec3::new(2., -1., 3.);
        for (face, normal) in [
            (Face::NegX, DVec3::NEG_X),
            (Face::PosX, DVec3::X),
            (Face::NegY, DVec3::NEG_Y),
            (Face::PosY, DVec3::Y),
            (Face::NegZ, DVec3::NEG_Z),
            (Face::PosZ, DVec3::Z),
        ] {
            let [center, u, v, phase] =
                PlacementGrid { pose, cell, face }.encode(eye, DMat4::IDENTITY, 1080);
            let xyz = |a| glam::Vec4::from_array(a).truncate().as_dvec3();
            let point = origin + (DVec3::ONE + normal) * (0.5 * METERS_PER_VOXEL);
            let expected = pose.rotation * point + (pose.translation - eye);
            assert!(xyz(center).abs_diff_eq(expected, 1e-6));
            let local = |dir| (pose.rotation.conjugate() * xyz(dir) / METERS_PER_VOXEL).round();
            let (a, b) = (local(u), local(v));
            assert_eq!(a.cross(b), -normal);
            let metre =
                point - (a * f64::from(phase[0]) + b * f64::from(phase[1])) * METERS_PER_VOXEL;
            assert_eq!(metre.dot(a).fract(), 0.);
            assert_eq!(metre.dot(b).fract(), 0.);
        }
    }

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

    #[test]
    fn full_neighbours_hide_only_the_core_of_a_weld_preview() {
        let mut preview = VoxelPreview {
            pose: Pose::IDENTITY,
            animations: vec![],
            ghosts: vec![],
            selection: None,
        };
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    preview.ghosts.push(Ghost {
                        cell: IVec3::new(x, y, z),
                        shape: Shape::Full,
                        color: [1.; 3],
                    });
                }
            }
        }
        let mut data = Vec::new();
        assert_eq!(
            preview.encode(DVec3::ZERO, DMat4::IDENTITY, &mut data),
            1..27
        );
        assert_eq!(data[14][3][0], 1.);
        let slope = Shape::solids()
            .into_iter()
            .find(|s| *s != Shape::Full)
            .unwrap();
        preview.ghosts[14].shape = slope;
        data.clear();
        assert_eq!(
            preview.encode(DVec3::ZERO, DMat4::IDENTITY, &mut data),
            1..28
        );
        assert_eq!(data[14][3][0], 1. + 256. * slope.as_u8() as f32);
    }

    #[test]
    fn structure_shell_keeps_partial_neighbors_and_matches_cell_preview_across_pages() {
        use isleward_logic::logic::LogicWorld;
        use voxel::{Symbol, VoxelModel};

        let slope = Shape::solids()
            .into_iter()
            .find(|s| *s != Shape::Full)
            .unwrap();
        let pose = Pose {
            translation: DVec3::new(7., 4., -8.),
            rotation: glam::DQuat::from_rotation_x(0.45),
        };
        let eye = DVec3::new(1., 0.2, -1.);
        let mut palette = [[0.; 3]; 256];
        palette[22] = [0.1, 0.6, 0.9];
        palette[23] = [0.4, 0.6, 0.2];
        for (adjacent, visible) in [(Shape::Full, 26), (slope, 27)] {
            let mut model = VoxelModel::empty();
            let mut edit = model.begin_edit();
            edit.fill(-IVec3::ONE, IVec3::ONE, Symbol::cube(22))
                .unwrap();
            edit.set(IVec3::X, Symbol::from_geometry(adjacent.as_u8(), 23))
                .unwrap();
            edit.publish();
            let mut world = LogicWorld::default();
            let id = world.spawn(model, Pose::IDENTITY).unwrap();
            let source = world.snapshot(id).unwrap();
            let image = StructureGhost::new(&source, &palette);
            assert_eq!(image.shell.len(), visible);
            for intent in [PartIntent::Place, PartIntent::Blocked] {
                let mut reference = VoxelPreview {
                    pose,
                    animations: vec![],
                    ghosts: vec![],
                    selection: None,
                };
                source.visit_occupied_voxels(|cell, symbol| {
                    reference.ghosts.push(Ghost {
                        cell,
                        shape: symbol.state().geometry(),
                        color: if intent == PartIntent::Blocked {
                            [1., 0.018, 0.036]
                        } else {
                            palette[symbol.material() as usize]
                        },
                    });
                });
                let mut expected = Vec::new();
                reference.encode(eye, DMat4::IDENTITY, &mut expected);
                let mut actual = Vec::new();
                for page in image.preview(pose, intent).shell_pages(5) {
                    let mut data = Vec::new();
                    let draw = page.encode(eye, DMat4::IDENTITY, &mut data);
                    assert_eq!(draw, 1..data.len() as u32);
                    assert!(data.len() <= 5);
                    assert_eq!(data[0], expected[0]);
                    actual.extend_from_slice(&data[1..]);
                }
                assert_eq!(actual, expected[1..]);
            }
        }
    }

    #[test]
    fn parent_batches_keep_separate_matrices_effects_and_neighbours() {
        use glam::DQuat;
        use voxel::Symbol;

        let a = [Change {
            cell: IVec3::ZERO,
            before: Symbol::AIR,
            after: Symbol::cube(31),
        }];
        let b = [Change {
            cell: IVec3::X,
            before: Symbol::cube(31),
            after: Symbol::AIR,
        }];
        fn preview(
            pose: Pose,
            changes: &[Change],
            action: Action,
            progress: f32,
        ) -> VoxelPreview<'_> {
            let cell = changes[0].cell;
            VoxelPreview {
                pose,
                animations: vec![Animation {
                    changes,
                    action,
                    progress,
                    flash: 0.,
                    min: cell,
                    max: cell,
                }],
                ghosts: vec![Ghost {
                    cell: cell + IVec3::Y,
                    shape: Shape::Full,
                    color: [0., 1., 0.],
                }],
                selection: None,
            }
        }
        let moved = Pose {
            translation: DVec3::new(4., 3., 2.),
            rotation: DQuat::from_rotation_z(1.),
        };
        let mut data = vec![];
        let x = preview(Pose::IDENTITY, &a, Action::Place, 0.25).encode(
            DVec3::ZERO,
            DMat4::IDENTITY,
            &mut data,
        );
        let y = preview(moved, &b, Action::Dismantle, 0.125).encode(
            DVec3::ZERO,
            DMat4::IDENTITY,
            &mut data,
        );
        assert_eq!(x, 2..4);
        assert_eq!(y, 6..8);
        assert_eq!(
            data[4],
            DMat4::from_quat(moved.rotation)
                .as_mat4()
                .to_cols_array_2d()
        );
        assert_eq!(data[1][2], [0., 0.25, 0., 0.]);
        assert_eq!(data[5][2], [1., 0.875, 0., 0.]);
        assert_eq!(data[2][3], [0., 256., 0., 1.]);
        assert_eq!(data[6][3], [0., 256., 0., 5.]);
        assert_eq!(data[3][3], [0., 1., 0., 0.]);
        assert_eq!(data[7][3], [0., 1., 0., 0.]);
        assert_eq!([data[6][2][3], data[7][2][3]], [4.; 2]);
    }

    #[test]
    fn each_half_open_frame_uses_one_instance_even_at_grid_extremes() {
        let boxes = [
            CellBox {
                min: IVec3::MIN,
                max: IVec3::MAX,
            },
            CellBox {
                min: IVec3::NEG_ONE,
                max: IVec3::ZERO,
            },
            CellBox {
                min: IVec3::ONE,
                max: IVec3::ONE,
            },
        ];
        let preview = PartPreview::frames(Pose::IDENTITY, &boxes, PartIntent::Blocked);
        let mut data = vec![];
        let guides = preview.encode(DVec3::ZERO, DMat4::IDENTITY, [800, 600], &mut data);
        assert_eq!(guides.frames, 1..3);
        assert_eq!(
            data[1][1],
            [u32::MAX as f32, u32::MAX as f32, u32::MAX as f32, 0.]
        );
        assert_eq!(data[2][1], [1., 1., 1., 0.]);
        assert_eq!(data[2][0], [-0.125, -0.125, -0.125, 4.]);
    }

    #[test]
    fn issue_cells_hide_internal_faces_without_hiding_the_grip() {
        let mut p = PartPreview::frames(Pose::IDENTITY, &[], PartIntent::Blocked);
        p.occupied = &[IVec3::ZERO, IVec3::X];
        p.reserved = &[IVec3::Y];
        p.anchor = Some(IVec3::new(-12, 3, 8));
        let mut data = Vec::new();
        let g = p.encode(DVec3::ZERO, DMat4::IDENTITY, [800, 600], &mut data);
        assert_eq!((g.cells, g.marker), (1..4, 4..5));
        assert_eq!(data[2][3], [256., 256., 0., 0.]);
        assert_eq!(data[3][3][0], 1.);
        assert_eq!(data[1][3][1], 1.);
        assert_eq!(data[4][0], [-1.5, 0.375, 1., 8.]);
    }
}

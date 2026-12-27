use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use glam::{DMat3, DVec3, IVec3, Mat3, Vec3};
use voxel::{ModelVersion, SHAPE_TEMPLATES, Shape, Symbol, TemplateTriangle, geometry_frame};

use crate::{
    CELL, Collider, Hull, Mass,
    broad_phase::{BlockTree, LocalTree},
};

pub(crate) mod distance;
mod plane;
pub(crate) mod surface;
use plane::GridPlane;

#[derive(Clone)]
pub struct Geometry {
    mass: Mass,
    colliders: Arc<[Collider]>,
    local: OnceLock<LocalTree>,
    blocks: HashMap<IVec3, Arc<BlockGeometry>>,
    source: Option<Arc<ModelVersion>>,
    source_version: u64,
    densities: [f64; 256],
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            mass: Mass::default(),
            colliders: Arc::default(),
            local: OnceLock::new(),
            blocks: HashMap::new(),
            source: None,
            source_version: 0,
            densities: [0.0; 256],
        }
    }
}

struct BlockGeometry {
    mass: Mass,
    colliders: Vec<Collider>,
    tree: OnceLock<BlockTree>,
}

impl Geometry {
    pub fn compile(
        model: &Arc<ModelVersion>,
        previous: Option<&Geometry>,
        density: fn(voxel::MaterialId) -> f64,
    ) -> Geometry {
        let densities = std::array::from_fn(|material| {
            let rho = density(voxel::MaterialId(material as u8));
            assert!(rho.is_finite() && rho >= 0.0, "材料密度必须是有限非负值");
            rho
        });
        if let Some(previous) = previous.filter(|previous| {
            previous.densities == densities
                && previous
                    .source
                    .as_ref()
                    .is_some_and(|source| Arc::ptr_eq(source, model))
        }) {
            return previous.clone();
        }
        let mut blocks = match previous.filter(|previous| {
            previous.densities == densities
                && model.version() == previous.source_version.saturating_add(1)
                && previous
                    .source
                    .as_ref()
                    .is_some_and(|base| model.follows(base))
        }) {
            Some(previous) => {
                let mut blocks = previous.blocks.clone();
                for block in model.dirty_blocks() {
                    blocks.remove(&block);
                    if let Some(slot) = model.block_slot(block).filter(|slot| !slot.is_empty()) {
                        blocks.insert(block, Arc::new(build_block(block, slot, &densities)));
                    }
                }
                blocks
            }
            None => {
                let mut blocks = HashMap::new();
                model.for_each_block(|block, slot| {
                    if !slot.is_empty() {
                        blocks.insert(block, Arc::new(build_block(block, slot, &densities)));
                    }
                });
                blocks
            }
        };
        let mut mass = Mass::default();
        let mut colliders = Vec::new();
        let mut ordered_blocks: Vec<_> = blocks.iter().collect();
        ordered_blocks.sort_unstable_by_key(|(position, _)| (position.x, position.y, position.z));
        for (_, block) in ordered_blocks {
            mass = mass.combined(block.mass);
            colliders.extend(block.colliders.iter().cloned());
        }
        sort_colliders(&mut colliders);
        blocks.shrink_to_fit();
        Geometry {
            mass,
            colliders: colliders.into(),
            local: OnceLock::new(),
            blocks,
            source: Some(Arc::clone(model)),
            source_version: model.version(),
            densities,
        }
    }

    pub fn mass(&self) -> Mass {
        self.mass
    }

    pub fn colliders(&self) -> Vec<Collider> {
        self.colliders.to_vec()
    }

    pub fn collision_tree(&self, parts: impl Iterator<Item = Collider>) -> LocalTree {
        self.local
            .get_or_init(|| {
                LocalTree::from_blocks(self.colliders.clone(), |block| &self.blocks[&block].tree)
            })
            .with_parts(parts)
    }
}

fn build_block(block: IVec3, slot: &voxel::model::Slot, densities: &[f64; 256]) -> BlockGeometry {
    let block_min = cell_meters(block * 32);
    if let voxel::model::Slot::Uniform(full) = slot {
        let symbol = full.symbol();
        let rho = densities[symbol.material() as usize];
        let min = block_min;
        let max = min + DVec3::splat(CELL * 32.0);
        let extent = max - min;
        let volume = extent.x * extent.y * extent.z;
        return BlockGeometry {
            mass: Mass::cuboid(min, max, rho * volume),
            colliders: vec![Collider::cuboid(min, max)],
            tree: OnceLock::new(),
        };
    }

    let mut cubes = HashSet::new();
    let mut colliders = Vec::new();
    let mut moment = Moment::default();
    for z in 0..32 {
        for y in 0..32 {
            for x in 0..32 {
                let local = IVec3::new(x, y, z);
                let symbol = slot.read(local);
                if symbol.is_air() {
                    continue;
                }
                let rho = densities[symbol.material() as usize];
                if rho > 0.0 {
                    if symbol.shape() == Shape::Full as u8 {
                        moment.add_cuboid(local, rho);
                    } else {
                        moment.add_template(local, symbol, rho);
                    }
                }
                if symbol.shape() == Shape::Full as u8 {
                    cubes.insert(local);
                } else {
                    colliders.extend(cell_colliders(block * 32 + local, symbol));
                }
            }
        }
    }
    colliders.extend(merge_cubes(block, cubes));
    let mut mass = moment.finish();
    mass.center += block_min;
    BlockGeometry {
        mass,
        colliders,
        tree: OnceLock::new(),
    }
}

pub fn cell_colliders(cell: IVec3, symbol: Symbol) -> Vec<Collider> {
    if symbol.is_air() {
        return Vec::new();
    }
    if symbol.shape() == Shape::Full as u8 {
        let min = cell_meters(cell);
        return vec![Collider::cuboid(min, min + DVec3::splat(CELL))];
    }
    static PIECES: [OnceLock<Box<[Collider]>>; voxel::MAX_SHAPES] =
        [const { OnceLock::new() }; voxel::MAX_SHAPES];
    let id = symbol.shape() as usize;
    let pieces = PIECES[id].get_or_init(|| {
        let template = &SHAPE_TEMPLATES[id];
        if template.triangles.is_empty() {
            return Box::default();
        }
        let shape = Shape::from_u8(id as u8).expect("已注册形状");
        if is_inner_corner(shape) {
            return Box::new(
                inner_corner_parts(shape, template).map(|t| collider_from_triangles(&t)),
            );
        }
        Box::new([collider_from_triangles(&template.triangles)])
    });
    let mut out = pieces.to_vec();
    if cell != IVec3::ZERO {
        let offset = cell_meters(cell);
        for c in &mut out {
            c.min += offset;
            c.max += offset;
            for p in &mut Arc::make_mut(c.hull.as_mut().unwrap()).vertices {
                *p += offset;
            }
        }
    }
    out
}

fn collider_from_triangles(triangles: &[TemplateTriangle]) -> Collider {
    let mut vertices = Vec::<DVec3>::new();
    let mut planes = Vec::new();
    let mut edge_faces = HashMap::new();
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for triangle in triangles {
        let mut ids = [0usize; 3];
        for (i, vertex) in triangle.vertices.iter().enumerate() {
            let p = DVec3::from(*vertex) * CELL;
            let id = vertices.iter().position(|q| *q == p).unwrap_or_else(|| {
                vertices.push(p);
                vertices.len() - 1
            });
            ids[i] = id;
            min = min.min(p);
            max = max.max(p);
        }
        let plane = GridPlane::of(IVec3::ZERO, triangle);
        if !planes.contains(&plane) {
            planes.push(plane);
        }
        for &(a, b) in &[(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let edge = if a < b { (a, b) } else { (b, a) };
            let (first, crease, count) = edge_faces.entry(edge).or_insert((plane, false, 0));
            *crease |= *first != plane;
            *count += 1;
        }
    }
    let mut edges: Vec<(usize, usize)> = edge_faces
        .into_iter()
        .filter_map(|(edge, (_, crease, count))| (crease || count == 1).then_some(edge))
        .collect();
    edges.sort_unstable();
    Collider {
        min,
        max,
        hull: Some(Arc::new(Hull {
            vertices: vertices.into_boxed_slice(),
            normals: planes.into_iter().map(GridPlane::normal).collect(),
            edges: edges.into_boxed_slice(),
        })),
    }
}

fn inner_corner_parts(shape: Shape, template: &voxel::ShapeTemplate) -> [Vec<TemplateTriangle>; 2] {
    let frame = shape_frame(shape);
    let mut parts: [Vec<TemplateTriangle>; 2] = [Vec::new(), Vec::new()];
    for triangle in &template.triangles {
        let centroid = triangle.centroid();
        let canonical = frame.transpose() * (centroid - Vec3::splat(0.5)) + Vec3::splat(0.5);
        parts[usize::from(canonical.x < canonical.y)].push(*triangle);
    }
    let b0 = frame_point(frame, Vec3::ZERO);
    let b2 = frame_point(frame, Vec3::new(1.0, 1.0, 0.0));
    let t0 = frame_point(frame, Vec3::Z);
    parts[0].push(TemplateTriangle {
        vertices: [b0, t0, b2],
    });
    parts[1].push(TemplateTriangle {
        vertices: [b0, b2, t0],
    });
    parts
}

fn is_inner_corner(shape: Shape) -> bool {
    let id = shape as u8;
    (18..=25).contains(&id) || (46..=61).contains(&id)
}

fn shape_frame(shape: Shape) -> Mat3 {
    let axes = geometry_frame(shape).axes();
    Mat3::from_cols(
        Vec3::from_array(axes[0].map(f32::from)),
        Vec3::from_array(axes[1].map(f32::from)),
        Vec3::from_array(axes[2].map(f32::from)),
    )
}

fn frame_point(frame: Mat3, point: Vec3) -> Vec3 {
    frame * (point - Vec3::splat(0.5)) + Vec3::splat(0.5)
}

fn merge_cubes(block: IVec3, mut cells: HashSet<IVec3>) -> Vec<Collider> {
    let mut out = Vec::new();
    let mut ordered: Vec<_> = cells.iter().copied().collect();
    ordered.sort_unstable_by_key(|cell| (cell.x, cell.y, cell.z));
    for start in ordered {
        if !cells.remove(&start) {
            continue;
        }
        let mut end = start;
        while cells.remove(&(end + IVec3::X)) {
            end.x += 1;
        }
        while {
            let y = end.y + 1;
            (start.x..=end.x).all(|x| cells.contains(&IVec3::new(x, y, start.z)))
        } {
            let y = end.y + 1;
            for x in start.x..=end.x {
                cells.remove(&IVec3::new(x, y, start.z));
            }
            end.y = y;
        }
        while {
            let z = end.z + 1;
            (start.x..=end.x)
                .all(|x| (start.y..=end.y).all(|y| cells.contains(&IVec3::new(x, y, z))))
        } {
            let z = end.z + 1;
            for x in start.x..=end.x {
                for y in start.y..=end.y {
                    cells.remove(&IVec3::new(x, y, z));
                }
            }
            end.z = z;
        }
        let block_min = cell_meters(block * 32);
        let min = block_min + cell_meters(start);
        let max = block_min + cell_meters(end + IVec3::ONE);
        out.push(Collider::cuboid(min, max));
    }
    sort_colliders(&mut out);
    out
}

fn collider_order(a: &Collider, b: &Collider) -> std::cmp::Ordering {
    a.min
        .x
        .total_cmp(&b.min.x)
        .then_with(|| a.min.y.total_cmp(&b.min.y))
        .then_with(|| a.min.z.total_cmp(&b.min.z))
        .then_with(|| a.max.x.total_cmp(&b.max.x))
        .then_with(|| a.max.y.total_cmp(&b.max.y))
        .then_with(|| a.max.z.total_cmp(&b.max.z))
}

fn sort_colliders(colliders: &mut [Collider]) {
    colliders.sort_unstable_by(collider_order);
}

struct Moment {
    kg: f64,
    first: DVec3,
    second: DMat3,
}

impl Default for Moment {
    fn default() -> Self {
        Self {
            kg: 0.,
            first: DVec3::ZERO,
            second: DMat3::ZERO,
        }
    }
}

impl Moment {
    fn add_cuboid(&mut self, cell: IVec3, rho: f64) {
        let min = cell_meters(cell);
        let center = min + DVec3::splat(CELL * 0.5);
        let kg = rho * CELL.powi(3);
        let inertia = DMat3::from_diagonal(DVec3::splat(CELL * CELL / 6.0)) * kg;
        self.add_mass(Mass {
            kg,
            center,
            inertia,
        });
    }

    fn add_template(&mut self, cell: IVec3, symbol: Symbol, rho: f64) {
        let template = &SHAPE_TEMPLATES[symbol.shape() as usize];
        self.add_triangles(cell, &template.triangles, rho);
    }

    fn add_triangles(&mut self, cell: IVec3, triangles: &[TemplateTriangle], rho: f64) {
        let offset = cell_meters(cell);
        for tri in triangles {
            let a = offset + DVec3::from(tri.vertices[0]) * CELL;
            let b = offset + DVec3::from(tri.vertices[1]) * CELL;
            let c = offset + DVec3::from(tri.vertices[2]) * CELL;
            let mass = a.dot(b.cross(c)) / 6.0 * rho;
            self.kg += mass;
            self.first += (a + b + c) * (mass / 4.0);
            let diagonal = outer(a, a) + outer(b, b) + outer(c, c);
            let mixed =
                outer(a, b) + outer(b, a) + outer(a, c) + outer(c, a) + outer(b, c) + outer(c, b);
            self.second += (diagonal * 0.1 + mixed * 0.05) * mass;
        }
    }

    fn add_mass(&mut self, mass: Mass) {
        self.kg += mass.kg;
        self.first += mass.center * mass.kg;
        let centered_second =
            DMat3::from_diagonal(DVec3::splat(diag_sum(mass.inertia) * 0.5)) - mass.inertia;
        self.second += centered_second + outer(mass.center, mass.center) * mass.kg;
    }

    fn finish(self) -> Mass {
        if self.kg <= 0.0 {
            return Mass::default();
        }
        let center = self.first / self.kg;
        let centered_second = self.second - outer(center, center) * self.kg;
        Mass {
            kg: self.kg,
            center,
            inertia: DMat3::from_diagonal(DVec3::splat(diag_sum(centered_second)))
                - centered_second,
        }
    }
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn cell_meters(cell: IVec3) -> DVec3 {
    DVec3::new(cell.x as f64, cell.y as f64, cell.z as f64) * CELL
}

fn diag_sum(m: DMat3) -> f64 {
    m.x_axis.x + m.y_axis.y + m.z_axis.z
}

impl Mass {
    pub fn cuboid(min: DVec3, max: DVec3, kg: f64) -> Self {
        assert!(min.is_finite() && max.is_finite() && kg.is_finite());
        assert!(min.cmplt(max).all() && kg >= 0.0);
        let d = max - min;
        let center = min + d * 0.5;
        let inertia = DMat3::from_diagonal(
            DVec3::new(
                d.y * d.y + d.z * d.z,
                d.x * d.x + d.z * d.z,
                d.x * d.x + d.y * d.y,
            ) * (kg / 12.0),
        );
        Self {
            kg,
            center,
            inertia,
        }
    }

    pub fn combined(self, other: Self) -> Self {
        if self.kg == 0.0 {
            return other;
        }
        if other.kg == 0.0 {
            return self;
        }
        let kg = self.kg + other.kg;
        let center = self.center + (other.center - self.center) * (other.kg / kg);
        let da = self.center - center;
        let db = other.center - center;
        let shift_a = (DMat3::IDENTITY * da.length_squared() - outer(da, da)) * self.kg;
        let shift_b = (DMat3::IDENTITY * db.length_squared() - outer(db, db)) * other.kg;
        Self {
            kg,
            center,
            inertia: self.inertia + shift_a + other.inertia + shift_b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::VoxelModel;

    fn unit_density(_: voxel::MaterialId) -> f64 {
        1.0
    }

    fn density_one(_: voxel::MaterialId) -> f64 {
        1.0
    }

    fn density_two(_: voxel::MaterialId) -> f64 {
        2.0
    }

    #[test]
    fn one_compiled_cell_has_box_inertia_even_off_origin() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        let cell = IVec3::new(1, 0, 2);
        edit.set(cell, Symbol::cube(7)).unwrap();
        edit.publish();
        let actual = Geometry::compile(&model.snapshot(), None, |_| 1000.).mass();
        let lo = cell_meters(cell);
        let expected = Mass::cuboid(lo, lo + DVec3::splat(CELL), 1000. * CELL.powi(3));
        assert!(
            actual.inertia.abs_diff_eq(expected.inertia, 1e-13),
            "{actual:?} != {expected:?}"
        );
        assert_eq!(Moment::default().second, DMat3::ZERO);
        assert_eq!(Mass::default().inertia, DMat3::ZERO);
    }

    #[test]
    fn empty_and_cuboid_mass() {
        let model = VoxelModel::empty().snapshot();
        let g = Geometry::compile(&model, None, unit_density);
        assert_eq!(g.mass().kg, 0.0);
        let m = Mass::cuboid(DVec3::ZERO, DVec3::splat(2.0), 8.0);
        assert_eq!(m.center, DVec3::ONE);
        assert_eq!(m.combined(Mass::default()), m);
    }

    #[test]
    fn all_shape_orientations_match_template_volume_and_centroid() {
        for shape in Shape::solids() {
            let symbol = Symbol::from_geometry(shape as u8, 1);
            let mut moment = Moment::default();
            moment.add_template(IVec3::ZERO, symbol, 1.0);
            let mass = moment.finish();
            let template = &SHAPE_TEMPLATES[shape as usize];
            let expected_kg = f64::from(template.volume()) * CELL.powi(3);
            let expected_center = DVec3::from(template.centroid()) * CELL;
            assert!(
                (mass.kg - expected_kg).abs() < 1e-9,
                "{shape:?}: actual={} expected={}",
                mass.kg,
                expected_kg
            );
            assert!(
                mass.center.abs_diff_eq(expected_center, 1e-8),
                "{shape:?}: actual={:?} expected={:?}",
                mass.center,
                expected_center
            );
            let asymmetry = (mass.inertia - mass.inertia.transpose()).abs();
            assert!(asymmetry.x_axis.cmple(DVec3::splat(1e-11)).all());
            assert!(asymmetry.y_axis.cmple(DVec3::splat(1e-11)).all());
            assert!(asymmetry.z_axis.cmple(DVec3::splat(1e-11)).all());
            assert!(mass.inertia.x_axis.x > 0.0, "{shape:?}");
        }
    }

    #[test]
    fn inner_corner_uses_two_convex_parts_for_every_orientation() {
        for shape in Shape::inner_corners() {
            let template = &SHAPE_TEMPLATES[shape as usize];
            let parts = inner_corner_parts(shape, template);
            assert_eq!(parts.len(), 2, "{shape:?}");
            let mut combined = Mass::default();
            for part in &parts {
                let mut moment = Moment::default();
                moment.add_triangles(IVec3::ZERO, part, 1.0);
                let mass = moment.finish();
                assert!((mass.kg - CELL.powi(3) / 3.0).abs() < 1e-10, "{shape:?}");
                combined = combined.combined(mass);
            }
            let expected = f64::from(template.volume()) * CELL.powi(3);
            assert!((combined.kg - expected).abs() < 1e-10, "{shape:?}");
            assert!(
                combined
                    .center
                    .abs_diff_eq(DVec3::from(template.centroid()) * CELL, 1e-8),
                "{shape:?}"
            );
        }
    }

    #[test]
    fn sloped_cell_hull_has_metric_vertices_and_valid_edges() {
        let symbol = Symbol::from_geometry(2, 1);
        let colliders = cell_colliders(IVec3::new(-2, 3, -4), symbol);
        assert_eq!(colliders.len(), 1);
        let collider = &colliders[0];
        assert!(collider.min.x >= -0.25 - 1e-12 && collider.min.x <= -0.25 + 1e-12);
        assert!(collider.max.x >= -0.125 - 1e-12 && collider.max.x <= -0.125 + 1e-12);
        let hull = collider.hull.as_ref().unwrap();
        assert!(!hull.vertices.is_empty());
        assert!(!hull.normals.is_empty());
        assert!(!hull.edges.is_empty());
        assert_eq!(hull.edges.len(), 9);
        assert!(
            hull.edges
                .iter()
                .all(|&(a, b)| { a < hull.vertices.len() && b < hull.vertices.len() && a != b })
        );
        assert!(
            hull.normals
                .iter()
                .all(|n| (n.length() - 1.0).abs() < 1e-12)
        );
    }

    #[test]
    fn inner_corner_hulls_leave_the_notch_empty_and_cover_both_slopes() {
        for shape in Shape::inner_corners() {
            let frame = shape_frame(shape);
            let colliders = cell_colliders(IVec3::ZERO, Symbol::from_geometry(shape as u8, 1));
            assert_eq!(colliders.len(), 2, "{shape:?}");
            let in_first = DVec3::from(frame_point(frame, Vec3::new(0.75, 0.15, 0.1))) * CELL;
            let in_second = DVec3::from(frame_point(frame, Vec3::new(0.15, 0.75, 0.1))) * CELL;
            let in_notch = DVec3::from(frame_point(frame, Vec3::new(0.9, 0.9, 0.9))) * CELL;
            assert_eq!(
                colliders
                    .iter()
                    .filter(|c| hull_contains(c, in_first))
                    .count(),
                1,
                "{shape:?} first slope"
            );
            assert_eq!(
                colliders
                    .iter()
                    .filter(|c| hull_contains(c, in_second))
                    .count(),
                1,
                "{shape:?} second slope"
            );
            assert_eq!(
                colliders
                    .iter()
                    .filter(|c| hull_contains(c, in_notch))
                    .count(),
                0,
                "{shape:?} notch"
            );
        }
    }

    fn hull_contains(collider: &Collider, point: DVec3) -> bool {
        let Some(hull) = &collider.hull else {
            return point.cmpge(collider.min).all() && point.cmple(collider.max).all();
        };
        hull.normals.iter().all(|normal| {
            let plane = hull
                .vertices
                .iter()
                .map(|vertex| vertex.dot(*normal))
                .fold(f64::NEG_INFINITY, f64::max);
            point.dot(*normal) <= plane + 1e-10
        })
    }

    #[test]
    fn cuboid_and_ramp_inertia_match_analytic_moments() {
        let box_mass = Mass::cuboid(DVec3::new(1.0, 2.0, 3.0), DVec3::new(5.0, 8.0, 10.0), 42.0);
        assert!(
            box_mass
                .inertia
                .x_axis
                .abs_diff_eq(DVec3::new(297.5, 0.0, 0.0), 1e-12)
        );
        assert!(
            box_mass
                .inertia
                .y_axis
                .abs_diff_eq(DVec3::new(0.0, 227.5, 0.0), 1e-12)
        );
        assert!(
            box_mass
                .inertia
                .z_axis
                .abs_diff_eq(DVec3::new(0.0, 0.0, 182.0), 1e-12)
        );

        let mut moment = Moment::default();
        moment.add_template(
            IVec3::ZERO,
            Symbol::from_geometry(Shape::RampUpXPos as u8, 1),
            1.0,
        );
        let ramp = moment.finish();
        let product = CELL.powi(5) / 72.0;
        assert!((ramp.inertia.x_axis.x - 5. * product).abs() < 1e-11);
        assert!((ramp.inertia.y_axis.y - 4. * product).abs() < 1e-11);
        assert!((ramp.inertia.z_axis.z - 5. * product).abs() < 1e-11);
        assert!((ramp.inertia.x_axis.z - product).abs() < 1e-11);
        assert!((ramp.inertia.z_axis.x - product).abs() < 1e-11);
    }

    #[test]
    fn uniform_rule_block_uses_one_box_and_analytic_mass() {
        let slot = voxel::model::Slot::Uniform(voxel::FullSymbol::with_material(7));
        let block = build_block(IVec3::new(-1, 2, 0), &slot, &[2.0; 256]);
        assert_eq!(block.colliders.len(), 1);
        assert_eq!(block.colliders[0].min, DVec3::new(-4.0, 8.0, 0.0));
        assert_eq!(block.colliders[0].max, DVec3::new(0.0, 12.0, 4.0));
        assert_eq!(block.mass.kg, 128.0);
        assert_eq!(block.mass.center, DVec3::new(-2.0, 10.0, 2.0));
    }

    #[test]
    fn incremental_blocks_reuse_arcs_and_match_full_rebuild() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 0, 0), Symbol::cube(1)).unwrap();
        edit.set(IVec3::new(33, 0, 0), Symbol::cube(1)).unwrap();
        edit.publish();
        let first_version = model.snapshot();
        let first = Geometry::compile(&first_version, None, density_one);
        let untouched = first.blocks[&IVec3::new(1, 0, 0)].clone();
        let mut edit = model.begin_edit();
        edit.set(IVec3::new(-1, 0, 0), Symbol::AIR).unwrap();
        edit.set(IVec3::new(-33, 0, 0), Symbol::from_geometry(2, 1))
            .unwrap();
        edit.publish();
        let second_version = model.snapshot();
        let incremental = Geometry::compile(&second_version, Some(&first), density_one);
        let full = Geometry::compile(&second_version, None, density_one);
        assert!(Arc::ptr_eq(
            &untouched,
            &incremental.blocks[&IVec3::new(1, 0, 0)]
        ));
        assert_eq!(incremental.mass, full.mass);
        assert_eq!(incremental.colliders, full.colliders);
        let density_changed = Geometry::compile(&second_version, Some(&incremental), density_two);
        assert_eq!(density_changed.mass.kg, full.mass.kg * 2.0);
        assert!(!Arc::ptr_eq(
            &incremental.blocks[&IVec3::new(1, 0, 0)],
            &density_changed.blocks[&IVec3::new(1, 0, 0)]
        ));
        let same_version = Geometry::compile(&second_version, Some(&incremental), density_one);
        assert!(Arc::ptr_eq(
            &incremental.blocks[&IVec3::new(1, 0, 0)],
            &same_version.blocks[&IVec3::new(1, 0, 0)]
        ));
    }

    #[test]
    fn unchanged_block_tree_survives_interleaved_flat_leaf_renumbering() {
        use crate::broad_phase::Aabb;
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in (0..32).step_by(2) {
            edit.set(IVec3::new(x, 32, 0), Symbol::cube(1)).unwrap();
        }
        edit.publish();
        let first = Geometry::compile(&model.snapshot(), None, density_one);
        let old_tree = first.collision_tree(std::iter::empty());
        let saved = first.blocks[&IVec3::Y].tree.get().unwrap();
        let mut edit = model.begin_edit();
        for x in (0..32).step_by(2) {
            edit.set(IVec3::new(x, -32, 0), Symbol::cube(1)).unwrap();
        }
        edit.publish();
        let next = Geometry::compile(&model.snapshot(), Some(&first), density_one);
        let tree = next.collision_tree(std::iter::empty());
        assert!(std::ptr::eq(
            saved,
            next.blocks[&IVec3::Y].tree.get().unwrap()
        ));
        for i in 0..16 {
            let shape = &old_tree.colliders()[i];
            let query = Aabb::from(shape);
            assert!(old_tree.any(query, |j| j == i));
            assert!(tree.any(query, |j| j == 2 * i + 1));
            assert_eq!(&tree.colliders()[2 * i + 1], shape);
        }
    }

    #[test]
    fn every_template_at_a_negative_block_corner_keeps_its_source_block() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for (i, shape) in Shape::solids().into_iter().enumerate() {
            let cell = IVec3::new(-32 * (1 + i as i32), -32, -32);
            edit.set(cell, Symbol::from_geometry(shape as u8, 1))
                .unwrap();
        }
        edit.publish();
        let geometry = Geometry::compile(&model.snapshot(), None, density_one);
        let tree = geometry.collision_tree(std::iter::empty());
        assert!(
            geometry
                .blocks
                .values()
                .all(|block| block.tree.get().is_some())
        );
        for (i, c) in geometry.colliders.iter().enumerate() {
            assert!(tree.any(c.into(), |j| j == i));
        }
    }

    #[test]
    fn skipped_versions_and_branches_fall_back_to_full_rebuild() {
        let mut model = VoxelModel::with_history_capacity(1);
        let mut first_edit = model.begin_edit();
        first_edit.set(IVec3::ZERO, Symbol::cube(1)).unwrap();
        first_edit.publish();
        let first_version = model.snapshot();
        let first = Geometry::compile(&first_version, None, density_one);

        let mut second_edit = model.begin_edit();
        second_edit
            .set(IVec3::new(32, 0, 0), Symbol::cube(1))
            .unwrap();
        second_edit.publish();
        let mut third_edit = model.begin_edit();
        third_edit
            .set(IVec3::new(64, 0, 0), Symbol::cube(1))
            .unwrap();
        third_edit.publish();
        let third_version = model.snapshot();
        let skipped = Geometry::compile(&third_version, Some(&first), density_one);
        let skipped_full = Geometry::compile(&third_version, None, density_one);
        assert_eq!(skipped.mass, skipped_full.mass);
        assert_eq!(skipped.colliders, skipped_full.colliders);

        let mut left = model.clone();
        let mut right = model.clone();
        let mut left_edit = left.begin_edit();
        left_edit
            .set(IVec3::new(96, 0, 0), Symbol::cube(1))
            .unwrap();
        left_edit.publish();
        let left_version = left.snapshot();
        let left_geometry = Geometry::compile(&left_version, None, density_one);
        let mut right_edit = right.begin_edit();
        right_edit
            .set(IVec3::new(128, 0, 0), Symbol::cube(1))
            .unwrap();
        right_edit.publish();
        let right_version = right.snapshot();
        let branch = Geometry::compile(&right_version, Some(&left_geometry), density_one);
        let branch_full = Geometry::compile(&right_version, None, density_one);
        assert_eq!(branch.mass, branch_full.mass);
        assert_eq!(branch.colliders, branch_full.colliders);
        assert!(!branch.blocks.contains_key(&IVec3::new(3, 0, 0)));
        assert!(branch.blocks.contains_key(&IVec3::new(4, 0, 0)));
    }

    #[test]
    fn distant_mass_combination_preserves_local_inertia() {
        let local = Mass::cuboid(DVec3::ZERO, DVec3::splat(CELL), 1.0);
        let shifted = Mass {
            center: DVec3::splat(1.0e8),
            ..local
        };
        let combined = shifted.combined(Mass {
            center: shifted.center + DVec3::X,
            ..local
        });
        assert!(combined.inertia.is_finite());
        let expected = local.inertia.y_axis.y * 2.0 + 0.5;
        assert!(
            (combined.inertia.y_axis.y - expected).abs() < 1e-8,
            "actual={} expected={}",
            combined.inertia.y_axis.y,
            expected
        );
        assert!(
            (combined.inertia.z_axis.z - expected).abs() < 1e-8,
            "actual={} expected={}",
            combined.inertia.z_axis.z,
            expected
        );
    }
}

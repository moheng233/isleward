use glam::{DMat3, DVec3, IVec3};
use isleward_flora::{CELL_MM, TRUNK, TreeConfig};
use voxel::Orientation;

#[cfg(test)]
mod tests;

const CELL_METERS: f64 = 0.125;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellBox {
    pub min: IVec3,
    pub max: IVec3,
}

impl CellBox {
    pub fn intersects_voxels(self, model: &voxel::model::ModelVersion) -> bool {
        self.min.cmplt(self.max).all() && super::voxel_overlap(model, self)
    }

    pub fn contains(self, cell: IVec3) -> bool {
        self.min.cmple(cell).all() && cell.cmplt(self.max).all()
    }

    pub fn intersects(self, other: Self) -> bool {
        self.min.max(other.min).cmplt(self.max.min(other.max)).all()
    }

    pub(crate) fn intersection(self, other: Self) -> Option<Self> {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        min.cmplt(max).all().then_some(Self { min, max })
    }

    pub(crate) fn cells(self) -> impl Iterator<Item = IVec3> {
        let Self { min, max } = self;
        (min.z..max.z).flat_map(move |z| {
            (min.y..max.y).flat_map(move |y| (min.x..max.x).map(move |x| IVec3::new(x, y, z)))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterBox {
    pub min: DVec3,
    pub max: DVec3,
}

impl MeterBox {
    pub fn intersects(self, other: Self) -> bool {
        self.min.max(other.min).cmplt(self.max.min(other.max)).all()
    }

    fn indexable(self) -> bool {
        let lower = DVec3::splat(i32::MIN as f64 * CELL_METERS);
        let upper = DVec3::splat((i32::MAX as f64 + 1.) * CELL_METERS);
        self.min.cmplt(self.max).all() && self.min.cmpge(lower).all() && self.max.cmplt(upper).all()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attachment {
    pub(crate) origin: IVec3,
    pub(crate) orientation: Orientation,
}

impl Attachment {
    pub fn origin(self) -> IVec3 {
        self.origin
    }

    pub fn orientation(self) -> Orientation {
        self.orientation
    }
}

#[derive(Debug)]
pub struct PartDefinition {
    size: IVec3,
    placement_offset: IVec3,
    occupancy: Box<[CellBox]>,
    collision: Box<[MeterBox]>,
    pickup: Option<Box<[MeterBox]>>,
    tree: Option<TreeConfig>,
}

impl PartDefinition {
    pub fn new(
        size: IVec3,
        placement_offset: IVec3,
        occupancy: Vec<CellBox>,
        collision: Vec<MeterBox>,
        pickup: Option<Vec<MeterBox>>,
    ) -> Result<Self, String> {
        if !size.cmpgt(IVec3::ZERO).all() {
            return Err("part size must be positive".into());
        }
        let extent = CellBox {
            min: IVec3::ZERO,
            max: size,
        };
        if !extent.contains(placement_offset) {
            return Err("placement offset outside part extent".into());
        }
        for b in &occupancy {
            if !b.min.cmplt(b.max).all() || !extent.contains(b.min) || !b.max.cmple(size).all() {
                return Err("empty or out-of-bounds part occupancy".into());
            }
        }
        if !collision
            .iter()
            .chain(pickup.iter().flatten())
            .all(|b| b.indexable())
        {
            return Err("invalid part collision or pickup box".into());
        }
        Ok(Self {
            size,
            placement_offset,
            occupancy: occupancy.into_boxed_slice(),
            collision: collision.into_boxed_slice(),
            pickup: pickup.map(Vec::into_boxed_slice),
            tree: None,
        })
    }

    pub fn default_tree_config(&self) -> Option<TreeConfig> {
        self.tree
    }

    pub fn tree(config: TreeConfig) -> Result<Self, String> {
        let shape = config.shape()?;
        let cells = |min: IVec3, max: IVec3| CellBox {
            min: min.div_euclid(IVec3::splat(CELL_MM)),
            max: (max + IVec3::splat(CELL_MM - 1)).div_euclid(IVec3::splat(CELL_MM)),
        };
        let meters = |min: IVec3, max: IVec3| MeterBox {
            min: min.as_dvec3() / 1000.,
            max: max.as_dvec3() / 1000.,
        };
        let mut occupancy = Vec::with_capacity(TRUNK + shape.crowns.len());
        let mut collision = Vec::with_capacity(TRUNK);
        for stem in &shape.stems[..TRUNK] {
            let width = IVec3::new(stem.radius, stem.radius, 0);
            let min = stem.start.min(stem.end) - width;
            let max = stem.start.max(stem.end) + width;
            occupancy.push(cells(min, max));
            collision.push(meters(min, max));
        }
        let mut pickup = collision.clone();
        for crown in shape.crowns {
            let core = crown.radii / 2;
            occupancy.push(cells(crown.center - core, crown.center + core));
            let foliage = crown.radii * 2 / 3;
            pickup.push(meters(crown.center - foliage, crown.center + foliage));
        }
        let mut data = Self::new(
            shape.size_cells,
            shape.root_cell,
            occupancy,
            collision,
            Some(pickup),
        )?;
        data.tree = Some(config);
        Ok(data)
    }

    pub fn place(&self, target: IVec3, orientation: Orientation) -> Result<Attachment, String> {
        if self.tree.is_some() && orientation != Orientation::default() {
            return Err("tree attachment is fixed; use the local yaw parameter".into());
        }
        self.attach(target, orientation)
    }

    pub(super) fn target(&self, at: Attachment) -> IVec3 {
        at.origin + self.grip(&Frame::new(self.size, at.orientation))
    }

    fn grip(&self, frame: &Frame) -> IVec3 {
        frame
            .cells(
                IVec3::ZERO,
                CellBox {
                    min: self.placement_offset,
                    max: self.placement_offset + IVec3::ONE,
                },
            )
            .min
    }

    pub(super) fn attach(
        &self,
        target: IVec3,
        orientation: Orientation,
    ) -> Result<Attachment, String> {
        let frame = Frame::new(self.size, orientation);
        let origin = target
            .checked_sub(self.grip(&frame))
            .ok_or("part origin underflow")?;
        if !origin.cmple(IVec3::splat(i32::MAX) - frame.size).all() {
            return Err("part extent overflow".into());
        }
        let at = Attachment {
            origin,
            orientation,
        };
        let transform = frame.meters(origin);
        for &b in self.collision.iter().chain(self.pickup.iter().flatten()) {
            if !transform.bounds(b).indexable() {
                return Err("placed collision or pickup box outside grid or collapsed".into());
            }
        }
        Ok(at)
    }

    pub(crate) fn extent(&self, at: Attachment) -> CellBox {
        let frame = Frame::new(self.size, at.orientation);
        CellBox {
            min: at.origin,
            max: at.origin + frame.size,
        }
    }

    pub fn placement_occupancy(
        &self,
        target: IVec3,
        orientation: Orientation,
    ) -> Result<impl Iterator<Item = CellBox>, String> {
        Ok(self.occupancy(self.place(target, orientation)?))
    }

    pub(crate) fn occupancy(&self, at: Attachment) -> impl Iterator<Item = CellBox> {
        let frame = Frame::new(self.size, at.orientation);
        self.occupancy
            .iter()
            .map(move |&b| frame.cells(at.origin, b))
    }

    pub(crate) fn collision(&self, at: Attachment) -> impl Iterator<Item = MeterBox> {
        let transform = Frame::new(self.size, at.orientation).meters(at.origin);
        self.collision.iter().map(move |&b| transform.bounds(b))
    }

    pub(crate) fn pickup(&self, at: Attachment) -> impl Iterator<Item = MeterBox> {
        let transform = Frame::new(self.size, at.orientation).meters(at.origin);
        self.pickup
            .as_deref()
            .unwrap_or(&self.collision)
            .iter()
            .map(move |&b| transform.bounds(b))
    }

    pub(crate) fn point(&self, at: Attachment, local: DVec3) -> DVec3 {
        Frame::new(self.size, at.orientation)
            .meters(at.origin)
            .point(local)
    }

    pub(crate) fn pivot(&self, at: Attachment) -> IVec3 {
        at.origin + Frame::new(self.size, at.orientation).corner
    }
}

struct Frame {
    axes: [IVec3; 3],
    size: IVec3,
    corner: IVec3,
}

impl Frame {
    fn new(size: IVec3, orientation: Orientation) -> Self {
        let axes = orientation
            .axes()
            .map(|a| IVec3::from_array(a.map(i32::from)));
        let [x, y, z] = axes;
        let end = x * size.x + y * size.y + z * size.z;
        Self {
            axes,
            size: end.abs(),
            corner: -end.min(IVec3::ZERO),
        }
    }

    fn cells(&self, origin: IVec3, b: CellBox) -> CellBox {
        let [x, y, z] = self.axes;
        let pivot = origin + self.corner;
        let vertex = |v: IVec3| pivot + x * v.x + y * v.y + z * v.z;
        let a = vertex(b.min);
        let b = vertex(b.max);
        CellBox {
            min: a.min(b),
            max: a.max(b),
        }
    }

    fn meters(&self, origin: IVec3) -> MeterTransform {
        let [x, y, z] = self.axes.map(|v| v.as_dvec3());
        MeterTransform {
            pivot: (origin + self.corner).as_dvec3() * CELL_METERS,
            rotation: DMat3::from_cols(x, y, z),
        }
    }
}

struct MeterTransform {
    pivot: DVec3,
    rotation: DMat3,
}

impl MeterTransform {
    fn point(&self, local: DVec3) -> DVec3 {
        self.pivot + self.rotation * local
    }

    fn bounds(&self, b: MeterBox) -> MeterBox {
        let a = self.point(b.min);
        let b = self.point(b.max);
        MeterBox {
            min: a.min(b),
            max: a.max(b),
        }
    }
}

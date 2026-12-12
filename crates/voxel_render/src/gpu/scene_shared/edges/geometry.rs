use std::fmt;

pub type Point = [i32; 3];
pub type LocalPoint = [u8; 3];
pub type LocalTriangle = [LocalPoint; 3];

/// Side order: low U, high U, low V, high V.
/// Bit k is the interior site `lo + k` on the increasing axis, irrespective of winding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeMasks(pub [u8; 4]);

impl EdgeMasks {
    pub const NONE: Self = Self([0; 4]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Axis is `dir / 2`, positive face if `dir & 1 != 0`; U and V are
    /// the next two cyclic axes. Extents are in same-level cells.
    Quad { dir: u8, width: u8, height: u8 },
    /// Already wound, with integer offsets inside a single source cell.
    Template(LocalTriangle),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Primitive {
    pub source: Point,
    pub shape: Shape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryError {
    Direction,
    QuadExtent,
    QuadCrossesChunk8,
    TemplateVertex,
    DegenerateTemplate,
    CoordinateOverflow,
    InvalidMask,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Direction => "quad direction must be 0..6",
            Self::QuadExtent => "quad extents must be 1..=8",
            Self::QuadCrossesChunk8 => "quad cells extend outside their source Chunk8",
            Self::TemplateVertex => "template offsets must be in the unit cell",
            Self::DegenerateTemplate => "template triangle has zero area",
            Self::CoordinateOverflow => "integer geometry exceeds i32 coordinates",
            Self::InvalidMask => "edge mask contains a non-interior site",
        })
    }
}

impl std::error::Error for GeometryError {}

fn axes(dir: u8) -> [usize; 3] {
    let axis = usize::from(dir / 2);
    [axis, (axis + 1) % 3, (axis + 2) % 3]
}

pub(super) fn interior_mask(length: u8) -> u8 {
    ((1u16 << length) - 2) as u8
}

fn quad_offset(dir: u8, [u, v]: [u8; 2]) -> LocalPoint {
    let [axis, ua, va] = axes(dir);
    let mut point = [0; 3];
    point[axis] = dir & 1;
    point[ua] = u;
    point[va] = v;
    point
}

impl Primitive {
    pub(super) fn validate(self) -> Result<(), GeometryError> {
        let max_offset = match self.shape {
            Shape::Quad { dir, width, height } => {
                if dir >= 6 {
                    return Err(GeometryError::Direction);
                }
                if !(1..=8).contains(&width) || !(1..=8).contains(&height) {
                    return Err(GeometryError::QuadExtent);
                }
                let [_, ua, va] = axes(dir);
                if self.source[ua].rem_euclid(8) + i32::from(width) > 8
                    || self.source[va].rem_euclid(8) + i32::from(height) > 8
                {
                    return Err(GeometryError::QuadCrossesChunk8);
                }
                quad_offset(dir, [width, height])
            }
            Shape::Template([a, b, c]) => {
                if a.into_iter().chain(b).chain(c).any(|x| x > 1) {
                    return Err(GeometryError::TemplateVertex);
                }
                let ab: Point = std::array::from_fn(|i| i32::from(b[i]) - i32::from(a[i]));
                let ac: Point = std::array::from_fn(|i| i32::from(c[i]) - i32::from(a[i]));
                if (0..3).all(|i| ab[i] * ac[(i + 1) % 3] == ab[(i + 1) % 3] * ac[i]) {
                    return Err(GeometryError::DegenerateTemplate);
                }
                std::array::from_fn(|i| a[i].max(b[i]).max(c[i]))
            }
        };
        if (0..3).any(|i| {
            self.source[i]
                .checked_add(i32::from(max_offset[i]))
                .is_none()
        }) {
            return Err(GeometryError::CoordinateOverflow);
        }
        Ok(())
    }

    pub(super) fn absolute(self, offset: LocalPoint) -> Point {
        std::array::from_fn(|i| self.source[i] + i32::from(offset[i]))
    }

    pub(super) fn quad_corners(self, dir: u8, width: u8, height: u8) -> [Point; 4] {
        [[0, 0], [width, 0], [width, height], [0, height]]
            .map(|uv| self.absolute(quad_offset(dir, uv)))
    }

    pub fn triangulate(self, masks: EdgeMasks) -> Result<Triangulation, GeometryError> {
        self.validate()?;
        let valid = match self.shape {
            Shape::Quad { width, height, .. } => masks
                .0
                .into_iter()
                .zip([height, height, width, width])
                .all(|(mask, n)| mask & !interior_mask(n) == 0),
            Shape::Template(_) => masks == EdgeMasks::NONE,
        };
        if !valid {
            return Err(GeometryError::InvalidMask);
        }
        Ok(Triangulation::from_valid(self, masks))
    }
}

/// Allocation-free stream preserving the original winding and quad diagonal.
/// Vertices are original corners or exact perimeter sites, not interior points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Triangulation {
    primitive: Primitive,
    masks: EdgeMasks,
    first_len: u8,
    len: u8,
}

impl Triangulation {
    pub(super) fn from_valid(primitive: Primitive, masks: EdgeMasks) -> Self {
        let [u0, u1, v0, v1] = masks.0.map(|m| m.count_ones() as u8);
        let first_len = 1 + v0 + u1;
        let len = first_len + u0 + v1 + u8::from(matches!(primitive.shape, Shape::Quad { .. }));
        Self {
            primitive,
            masks,
            first_len,
            len,
        }
    }

    pub const fn primitive(self) -> Primitive {
        self.primitive
    }

    pub const fn masks(self) -> EdgeMasks {
        self.masks
    }

    pub const fn triangle_count(self) -> u8 {
        self.len
    }

    pub fn triangle_at(self, local: u8) -> Option<LocalTriangle> {
        if local >= self.len {
            return None;
        }
        let (dir, w, h) = match self.primitive.shape {
            Shape::Quad { dir, width, height } => (dir, width, height),
            Shape::Template(t) => return Some(t),
        };
        let mut uv = if local < self.first_len {
            split_half(self.masks.0[2], self.masks.0[1], w, h, local)
        } else {
            // The second half walks C→D→A. Reverse the two low-based masks,
            // reflect both axes, and preserve A–C–D ordering if uncut.
            let mut t = split_half(
                reverse(self.masks.0[3], w),
                reverse(self.masks.0[0], h),
                w,
                h,
                local - self.first_len,
            )
            .map(|[u, v]| [w - u, h - v]);
            t.rotate_right(1);
            t
        };
        if dir & 1 == 0 {
            uv.swap(1, 2);
        }
        Some(uv.map(|p| quad_offset(dir, p)))
    }

    pub fn absolute_triangle_at(self, local: u8) -> Option<[Point; 3]> {
        self.triangle_at(local)
            .map(|tri| tri.map(|v| self.primitive.absolute(v)))
    }

    pub fn triangles(self) -> impl ExactSizeIterator<Item = LocalTriangle> {
        (0..self.len).map(move |local| self.triangle_at(local).expect("known local triangle"))
    }
}

fn reverse(mask: u8, length: u8) -> u8 {
    (u16::from(mask).reverse_bits() >> (15 - length)) as u8
}

// kth knot along a directed edge, including the original endpoints.
fn knot(mut mask: u8, length: u8, k: u8) -> u8 {
    if k == 0 {
        return 0;
    }
    for _ in 1..k {
        mask &= mask.wrapping_sub(1);
    }
    if mask == 0 {
        length
    } else {
        mask.trailing_zeros() as u8
    }
}

// A=(0,0), B=(w,0), C=(w,h). Join A→B's segments except the last to C;
// join B→C's segments to the start of that last segment. A–C stays intact.
fn split_half(ab: u8, bc: u8, w: u8, h: u8, local: u8) -> [[u8; 2]; 3] {
    let n = ab.count_ones() as u8;
    if local < n {
        [[knot(ab, w, local), 0], [knot(ab, w, local + 1), 0], [w, h]]
    } else {
        let k = local - n;
        [
            [knot(ab, w, n), 0],
            [w, knot(bc, h, k)],
            [w, knot(bc, h, k + 1)],
        ]
    }
}

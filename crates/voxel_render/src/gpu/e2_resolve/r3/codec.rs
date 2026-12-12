use std::fmt;

pub const ORDINAL_CAPACITY: u32 = 1 << 25;
pub const ORDINAL_MASK: u32 = ORDINAL_CAPACITY - 1;
pub(super) const U_SHIFT: u32 = 25;
pub(super) const V_SHIFT: u32 = 28;
pub(super) const CELL_MASK: u32 = 7;
pub const FRONTEND_BIT: u32 = 1 << 31;
pub const SKY_WORD: u32 = u32::MAX;

// The legacy bit is a property of the frame table, not of an R3 word.
const LEGACY_SLOPE_BIT: u32 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    Sky,
    Hardware { ordinal: u32, uv: [u32; 2] },
    ReservedFrontend { raw: u32 },
}

pub fn decode_visibility(raw: u32) -> Visibility {
    if raw == SKY_WORD {
        Visibility::Sky
    } else if raw & FRONTEND_BIT != 0 {
        Visibility::ReservedFrontend { raw }
    } else {
        Visibility::Hardware {
            ordinal: raw & ORDINAL_MASK,
            uv: [(raw >> U_SHIFT) & CELL_MASK, (raw >> V_SHIFT) & CELL_MASK],
        }
    }
}

/// Encode the current hardware front-end, whose tag is zero. No truncation.
pub fn encode_hardware(ordinal: u32, [u, v]: [u32; 2]) -> Option<u32> {
    (ordinal <= ORDINAL_MASK && u <= CELL_MASK && v <= CELL_MASK)
        .then(|| ordinal | (u << U_SHIFT) | (v << V_SHIFT))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishedCapacityError {
    pub published: usize,
}

impl fmt::Display for PublishedCapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "R3 published primitive count {} exceeds 25-bit table capacity {} (before frustum culling)",
            self.published, ORDINAL_CAPACITY
        )
    }
}

impl std::error::Error for PublishedCapacityError {}

/// The shared prefix shader takes a capacity in entries, not a maximum ordinal.
/// This conservative host gate uses the total across both published entities,
/// not the actual culled list length. Keep one backing entry for an empty list.
pub fn published_capacity(published: usize) -> Result<u32, PublishedCapacityError> {
    if published > ORDINAL_CAPACITY as usize {
        return Err(PublishedCapacityError { published });
    }
    Ok((published as u32).max(1))
}

/// Kind and dimensions of the ORIGINAL primitive in the frame table. A B
/// skirt shares the axis primitive ordinal and is not a separate kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveKind {
    Axis { extent: [u32; 2] },
    Slope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisibilityError {
    ReservedFrontend {
        raw: u32,
    },
    MissingPrimitive {
        ordinal: u32,
    },
    InvalidExtent {
        ordinal: u32,
        extent: [u32; 2],
    },
    OutsideFace {
        ordinal: u32,
        uv: [u32; 2],
        kind: PrimitiveKind,
    },
}

impl fmt::Display for VisibilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReservedFrontend { raw } => write!(f, "reserved R3 V front-end: {raw:#010x}"),
            Self::MissingPrimitive { ordinal } => write!(f, "R3 table has no primitive {ordinal}"),
            Self::InvalidExtent { ordinal, extent } => {
                write!(
                    f,
                    "R3 table primitive {ordinal} has invalid extent {extent:?}"
                )
            }
            Self::OutsideFace { ordinal, uv, kind } => {
                write!(f, "R3 UV {uv:?} outside primitive {ordinal} ({kind:?})")
            }
        }
    }
}

impl std::error::Error for VisibilityError {}

/// Return the legacy semantic V word for a frozen audit, without changing raw
/// R3 V. Run only after validating the table/header against the resident pair.
/// A sky/reserved word must never ask the table for a kind.
pub fn canonical_visibility(
    raw: u32,
    kind_at: impl FnOnce(u32) -> Option<PrimitiveKind>,
) -> Result<u32, VisibilityError> {
    let (ordinal, uv) = match decode_visibility(raw) {
        Visibility::Sky => return Ok(SKY_WORD),
        Visibility::ReservedFrontend { raw } => {
            return Err(VisibilityError::ReservedFrontend { raw });
        }
        Visibility::Hardware { ordinal, uv } => (ordinal, uv),
    };
    let kind = kind_at(ordinal).ok_or(VisibilityError::MissingPrimitive { ordinal })?;
    match kind {
        PrimitiveKind::Axis { extent } => {
            if extent.iter().any(|n| !(1..=CELL_MASK + 1).contains(n)) {
                return Err(VisibilityError::InvalidExtent { ordinal, extent });
            }
            if uv[0] >= extent[0] || uv[1] >= extent[1] {
                return Err(VisibilityError::OutsideFace { ordinal, uv, kind });
            }
            Ok(ordinal)
        }
        PrimitiveKind::Slope => {
            if uv != [0, 0] {
                return Err(VisibilityError::OutsideFace { ordinal, uv, kind });
            }
            Ok(ordinal | LEGACY_SLOPE_BIT)
        }
    }
}

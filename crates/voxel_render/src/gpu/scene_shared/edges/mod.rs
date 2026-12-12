//! GS2 CPU reference: exact-grid perimeter subdivision within one asset/LOD.
//!
//! Only actual collinear edge endpoints induce cuts. The base geometry stays
//! inside its original footprint; there are no skirts or cross-level stitches.
//! Callers provide all base geometry affected by an edit, then publish it and
//! the resulting masks together. This index does not own scene publication.

mod geometry;
mod topology;

pub use geometry::{
    EdgeMasks, GeometryError, LocalPoint, LocalTriangle, Point, Primitive, Shape, Triangulation,
};
pub use topology::{
    ChunkKey, ChunkUpdate, Domain, EdgeIndex, IndexError, Input, PrimitiveKey, Rebuild,
};

#[cfg(test)]
mod tests;

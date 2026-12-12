//! R3's independent 25+6 visibility experiment. Geometry and raw frame table
//! entries stay in the original B pipeline's format.

mod codec;
mod shader;

pub use codec::{
    FRONTEND_BIT, ORDINAL_CAPACITY, ORDINAL_MASK, PrimitiveKind, PublishedCapacityError, SKY_WORD,
    Visibility, VisibilityError, canonical_visibility, decode_visibility, encode_hardware,
    published_capacity,
};
pub use shader::{ShaderDrift, ShaderSources};

#[cfg(test)]
mod tests;

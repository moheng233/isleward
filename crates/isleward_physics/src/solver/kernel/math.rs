// Adapted by Isleward from Rapier b0f27467, src/lib.rs (Apache-2.0, see LICENSE-RAPIER).
pub use parry3d_f64::math::*;

pub type SimdPose<N> = nalgebra::Isometry3<N>;

pub const MAX_MANIFOLD_POINTS: usize = 4;

pub type TangentImpulse<N> = nalgebra::Vector2<N>;

pub const SPATIAL_DIM: usize = 6;

pub const ANG_DIM: usize = 3;

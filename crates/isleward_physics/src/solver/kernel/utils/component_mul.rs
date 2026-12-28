// Adapted by Isleward from Rapier b0f27467, src/utils/component_mul.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::Vector;

use crate::solver::kernel::utils::SimdRealCopy;

use nalgebra::{Vector2, Vector3};

pub trait ComponentMul: Sized {
    fn component_mul(&self, other: &Self) -> Self;
}

impl ComponentMul for Vector {
    #[inline]
    fn component_mul(&self, other: &Self) -> Self {
        *self * *other
    }
}

// Nalgebra vector implementations for SIMD support

impl<N: SimdRealCopy> ComponentMul for Vector2<N> {
    #[inline]
    fn component_mul(&self, other: &Self) -> Self {
        nalgebra::Vector2::component_mul(self, other)
    }
}

impl<N: SimdRealCopy> ComponentMul for Vector3<N> {
    #[inline]
    fn component_mul(&self, other: &Self) -> Self {
        nalgebra::Vector3::component_mul(self, other)
    }
}

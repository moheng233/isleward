// Adapted by Isleward from Rapier b0f27467, src/utils/simd_real_copy.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::Real;
use simba::simd::SimdRealField;

pub trait SimdRealCopy: SimdRealField<Element = Real> + Copy {}
impl<T: SimdRealField<Element = Real> + Copy> SimdRealCopy for T {}

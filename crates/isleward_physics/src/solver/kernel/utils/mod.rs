// Adapted by Isleward from Rapier b0f27467, src/utils/mod.rs (Apache-2.0, see LICENSE-RAPIER).
mod angular_inertia_ops;
mod component_mul;
mod copysign;
mod cross_product;
mod cross_product_matrix;
mod dot_product;
mod index_mut2;
mod matrix_column;
mod orthonormal_basis;

mod pos_ops;

mod prefetch;

mod rotation_ops;

mod scalar_type;
mod simd_real_copy;

pub use component_mul::ComponentMul;
pub use copysign::CopySign;
pub use index_mut2::IndexMut2;
pub use matrix_column::MatrixColumn;
pub use orthonormal_basis::OrthonormalBasis;

pub use pos_ops::PoseOps;

pub(crate) use prefetch::prefetch_read;

pub use rotation_ops::RotationOps;

pub use scalar_type::ScalarType;
pub use simd_real_copy::SimdRealCopy;

pub use angular_inertia_ops::AngularInertiaOps;
pub use cross_product::CrossProduct;
pub use cross_product_matrix::CrossProductMatrix;
pub use dot_product::{DotProduct, SimdLength};

use crate::solver::kernel::math::SIMD_WIDTH;

use crate::solver::kernel::math::Real;
pub const DIM_MINUS_ONE: usize = 2;

#[inline(always)]
pub(crate) fn canonicalize_zero<T>(x: T) -> T {
    x
}

const INV_EPSILON: Real = 1.0e-20;

pub(crate) fn inv(val: Real) -> Real {
    if (-INV_EPSILON..=INV_EPSILON).contains(&val) {
        0.0
    } else {
        1.0 / val
    }
}

pub(crate) fn simd_inv<N: SimdRealCopy>(val: N) -> N {
    let eps = N::splat(INV_EPSILON);
    N::zero().select(val.simd_gt(-eps) & val.simd_lt(eps), N::one() / val)
}

pub(crate) fn hashmap_remove<K, V>(
    map: &mut parry3d_f64::utils::hashmap::HashMap<K, V>,
    key: &K,
) -> Option<V>
where
    K: core::hash::Hash + Eq,
{
    map.remove(key)
}

#[derive(Copy, Clone)]
pub(crate) struct SyncPtr<T>(pub *mut T);

unsafe impl<T: Send> Send for SyncPtr<T> {}

unsafe impl<T: Send> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub(crate) fn add(&self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
}

pub fn smallest_abs_diff_between_angles<N: SimdRealCopy>(a: N, b: N) -> N {
    // Select the smallest path among the two angles to reach the target.
    let s_err = a - b;
    let sgn = s_err.simd_signum();
    let s_err_complement = s_err - sgn * N::simd_two_pi();
    let s_err_is_smallest = s_err.simd_abs().simd_lt(s_err_complement.simd_abs());
    s_err.select(s_err_is_smallest, s_err_complement)
}

pub(crate) type SolverBlock = simba::simd::AutoF64x4;

pub(crate) type RawBlock = [Real; 4];

#[inline(always)]
fn transpose4(data: [RawBlock; 4]) -> [RawBlock; 4] {
    let [
        [a0, a1, a2, a3],
        [b0, b1, b2, b3],
        [c0, c1, c2, c3],
        [d0, d1, d2, d3],
    ] = data;
    [
        [a0, b0, c0, d0],
        [a1, b1, c1, d1],
        [a2, b2, c2, d2],
        [a3, b3, c3, d3],
    ]
}

#[inline(always)]
pub(crate) fn transpose_wide(
    aos: [RawBlock; SIMD_WIDTH],
) -> [crate::solver::kernel::math::SimdReal; 4] {
    unsafe { core::mem::transmute(transpose4(aos)) }
}

#[inline(always)]
pub(crate) fn transpose_wide_inv(
    soa: [crate::solver::kernel::math::SimdReal; 4],
) -> [RawBlock; SIMD_WIDTH] {
    {
        transpose4(unsafe {
            core::mem::transmute::<[crate::solver::kernel::math::SimdReal; 4], [RawBlock; 4]>(soa)
        })
    }
}

// Adapted by Isleward from Rapier b0f27467, src/utils/scalar_type.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::SimdReal;
use crate::solver::kernel::math::{AngularInertia, Matrix, Pose, Real, Rotation, Vector};

use crate::solver::kernel::utils::{
    AngularInertiaOps, ComponentMul, CrossProduct, CrossProductMatrix, DIM_MINUS_ONE, DotProduct,
    MatrixColumn, OrthonormalBasis, PoseOps, RotationOps,
};
use core::fmt::Debug;
use core::ops::{Add, AddAssign, DivAssign, Index, Mul, MulAssign, Neg, Sub, SubAssign};
use nalgebra::SimdRealField;

pub trait ScalarType:
    SimdRealField<Element = Real> + Copy + DotProduct<Self, Result = Self>
{
    type Pose: Copy + PoseOps<Self> + Mul<Self::Vector, Output = Self::Vector>;

    type Vector: Copy
        + Debug
        + Default
        + Neg<Output = Self::Vector>
        + Add<Self::Vector, Output = Self::Vector>
        + Sub<Self::Vector, Output = Self::Vector>
        + AddAssign<Self::Vector>
        + SubAssign<Self::Vector>
        + MulAssign<Self>
        + DivAssign<Self>
        + Mul<Self, Output = Self::Vector>
        + Index<usize, Output = Self>
        + DotProduct<Self::Vector, Result = Self>
        + OrthonormalBasis<Basis = [Self::Vector; DIM_MINUS_ONE]>
        + CrossProduct<Self::Vector, Result = Self::Vector>
        + CrossProductMatrix<CrossMat = Self::Matrix>
        + ComponentMul
        + Into<Self::AngVector>; // In 3D Vec and Ang are technically the same.

    type AngVector: Copy
        + Debug
        + Default
        + Add<Self::AngVector, Output = Self::AngVector>
        + Sub<Self::AngVector, Output = Self::AngVector>
        + AddAssign<Self::AngVector>
        + SubAssign<Self::AngVector>
        + MulAssign<Self>
        + DivAssign<Self>
        + Mul<Self, Output = Self::AngVector>
        + DotProduct<Self::AngVector, Result = Self>;
    type Matrix: Copy
        + Debug
        + MatrixColumn<Column = Self::Vector>
        + MulAssign<Self>
        + Mul<Self::Matrix, Output = Self::Matrix>;
    type AngInertia: AngularInertiaOps<Self, AngVector = Self::AngVector>;
    type Rotation: RotationOps<Self>;
}

impl ScalarType for Real {
    type Pose = Pose;
    type Vector = Vector;

    type AngVector = Vector;
    type Matrix = Matrix;
    type AngInertia = AngularInertia;
    type Rotation = Rotation;
}

impl ScalarType for SimdReal {
    type Pose = nalgebra::Isometry3<SimdReal>;
    type Vector = nalgebra::Vector3<SimdReal>;
    type AngVector = nalgebra::Vector3<SimdReal>;
    type Matrix = nalgebra::Matrix3<SimdReal>;
    type AngInertia = parry3d_f64::utils::SdpMatrix3<SimdReal>;
    type Rotation = nalgebra::UnitQuaternion<SimdReal>;
}

// Adapted by Isleward from Rapier b0f27467, src/dynamics/joint/impulse_joint/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub use self::impulse_joint::ImpulseJoint;
pub use self::impulse_joint_handle::ImpulseJointHandle;

pub use self::impulse_joint_set::ImpulseJointSet;

pub(crate) use self::impulse_joint_set::{JointGraphEdge, JointIndex};

mod impulse_joint;
mod impulse_joint_handle;

mod impulse_joint_set;

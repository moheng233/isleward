use crate::solver::kernel::{dynamics::RigidBodyVelocity, math::Vector};

mod block;
#[cfg(feature = "avbd")]
mod session;

#[cfg(feature = "avbd")]
pub(super) use session::Session;
pub(super) type Twist = RigidBodyVelocity<f64>;

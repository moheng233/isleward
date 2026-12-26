pub(crate) const OVERLAP_M: f64 = 1e-10;
pub(crate) const AXIS_TIE_DEPTH_M: f64 = 1e-10;
pub(crate) const AXIS_MIN_LENGTH_SQ: f64 = 1e-24;
pub(crate) const HULL_MERGE_M: f64 = 1e-10;
pub(crate) const EDGE_DET_MIN_M2: f64 = 1e-16;
pub(crate) const MANIFOLD_MARGIN_M: f64 = 1e-8;
pub(crate) const SEAM_PROBE_M: f64 = 1e-8;
pub(crate) const SEAM_NORMAL_COMPONENT: f64 = 1e-10;

// 宽相叶必须覆盖窄相接受带；CCD 要推进到带内，但不能越过接触面。
pub(crate) const RIGID_CONTACT_M: f64 = 1e-8;
pub(crate) const CCD_RESERVE_M: f64 = 2.5e-9;
pub(crate) const CCD_ORBITAL_MPS: f64 = 1e-10;
// 已受约束的同一接触片沿切线推进时，曲率引入的短程位置误差上界，不用于接受新接触。
pub(crate) const CONTACT_ARC_M: f64 = 1e-5 - RIGID_CONTACT_M;
const _: () = assert!(CCD_RESERVE_M > 0. && CCD_RESERVE_M < RIGID_CONTACT_M);

pub(crate) const PENETRATION_M: f64 = 1e-10;
pub(crate) const CORRECTION_RESIDUAL_M: f64 = PENETRATION_M * 0.25;
pub(crate) const AXIS_CLOSING_MPS: f64 = 1e-13;
pub(crate) const TANGENT_MPS: f64 = 1e-13;
pub(crate) const SOLVER_DELTA_MPS: f64 = 1e-13;
pub(crate) const REPORT_IMPULSE_NS: f64 = 1e-10;
pub(crate) const SUPPORT_IMPULSE_NS: f64 = 1e-10;
pub(crate) const REST_SLIP_MPS: f64 = 1e-12;
pub(crate) const REST_SURFACE_MPS: f64 = 1e-8;
// 小体也不能因力臂缩短而放宽原有静止判据。
pub(crate) const REST_MIN_ARM_M: f64 = 1.;

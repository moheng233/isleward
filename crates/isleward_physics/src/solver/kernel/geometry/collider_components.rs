// Adapted by Isleward from Rapier b0f27467, src/geometry/collider_components.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::broad_phase::LocalTree;
use crate::solver::kernel::dynamics::{MassProperties, RigidBodyHandle, RigidBodyType};
use crate::solver::kernel::geometry::{Aabb, Shape, SharedShape};
use crate::solver::kernel::math::{Pose, Real};
use crate::solver::kernel::pipeline::ActiveEvents;
use crate::solver::simulation::{leaf, quat, vec3, vector};
use core::ops::{Deref, DerefMut};
use parry3d_f64::bounding_volume::BoundingSphere;
use std::sync::Arc;

bitflags::bitflags! {

    #[derive(Copy, Clone, PartialEq, Eq, Debug)]
    pub struct ColliderChanges: u32 {
        const IN_MODIFIED_SET = 1 << 0;
        const LOCAL_MASS_PROPERTIES = 1 << 1; // => RigidBody local mass-properties update.
        const PARENT   = 1 << 2; // => BF & NF updates.
        const POSITION = 1 << 3; // => BF & NF updates.
        const GROUPS   = 1 << 4; // => NF update.
        const SHAPE    = 1 << 5; // => BF & NF update. NF pair workspace invalidation.
        const TYPE     = 1 << 6; // => NF update. NF pair invalidation.
        const PARENT_EFFECTIVE_DOMINANCE = 1 << 7; // NF update.
        const ENABLED_OR_DISABLED = 1 << 8; // BF & NF updates.
    }
}

impl Default for ColliderChanges {
    fn default() -> Self {
        ColliderChanges::empty()
    }
}

impl ColliderChanges {
    pub fn needs_broad_phase_update(self) -> bool {
        self.intersects(
            ColliderChanges::PARENT
                | ColliderChanges::POSITION
                | ColliderChanges::SHAPE
                | ColliderChanges::ENABLED_OR_DISABLED,
        )
    }

    pub fn needs_narrow_phase_update(self) -> bool {
        // NOTE: for simplicity of implementation, we return `true` even if
        //       we only need a dominance update. If this does become a
        //       bottleneck at some point in the future (which is very unlikely)
        //       we could do a special-case for dominance-only change (so that
        //       we only update the relative_dominance of the pre-existing contact.
        self.bits() > 2
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColliderType {
    Solid,
    Sensor,
}

impl ColliderType {
    pub fn is_sensor(self) -> bool {
        self == ColliderType::Sensor
    }
}

#[derive(Clone)]
pub enum ColliderShape {
    Parry(SharedShape),
    Tree(Arc<LocalTree>),
}

impl From<SharedShape> for ColliderShape {
    fn from(shape: SharedShape) -> Self {
        Self::Parry(shape)
    }
}

impl std::fmt::Debug for ColliderShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parry(shape) => std::fmt::Debug::fmt(shape, f),
            Self::Tree(tree) => f.debug_tuple("Tree").field(&tree.bounds()).finish(),
        }
    }
}

impl ColliderShape {
    pub(crate) fn parry(&self) -> Option<&dyn Shape> {
        match self {
            Self::Parry(shape) => Some(shape.as_ref()),
            Self::Tree(_) => None,
        }
    }

    pub(crate) fn compute_local_aabb(&self) -> Aabb {
        match self {
            Self::Parry(shape) => shape.compute_local_aabb(),
            Self::Tree(tree) => {
                let bounds = tree.bounds().expect("nonempty collider tree");
                Aabb::new(vector(bounds.min), vector(bounds.max))
            }
        }
    }

    pub(crate) fn compute_aabb(&self, pose: &Pose) -> Aabb {
        match self {
            Self::Parry(shape) => shape.compute_aabb(pose),
            Self::Tree(_) => self.compute_local_aabb().transform_by(pose),
        }
    }

    pub(crate) fn intersects(
        &self,
        other: &Self,
        relative: &Pose,
        dispatcher: &dyn parry3d_f64::query::QueryDispatcher,
    ) -> bool {
        use crate::geometry::{
            boundary::{View, candidates},
            contact::{PairView, Response},
        };
        let test = |pose: &Pose, a: &dyn Shape, b: &dyn Shape| {
            dispatcher
                .intersection_test(pose, a, b)
                .is_ok_and(|hit| hit.intersecting)
        };
        match (self, other) {
            (Self::Parry(a), Self::Parry(b)) => test(relative, a.as_ref(), b.as_ref()),
            (Self::Parry(_), Self::Tree(_)) => {
                other.intersects(self, &relative.inverse(), dispatcher)
            }
            (Self::Tree(tree), Self::Parry(b)) => {
                let bounds = b.compute_aabb(relative);
                View::Tree(tree).visit_raw(
                    crate::broad_phase::Aabb {
                        min: vec3(bounds.mins),
                        max: vec3(bounds.maxs),
                    },
                    |_, c| {
                        let (pose, a) = leaf(c).expect("validated sensor leaf");
                        test(&pose.inv_mul(relative), a.as_ref(), b.as_ref())
                    },
                )
            }
            (Self::Tree(a), Self::Tree(b)) => {
                let pair = PairView {
                    sides: [View::Tree(a), View::Tree(b)],
                    b_in_a: crate::Pose {
                        translation: vec3(relative.translation),
                        rotation: quat(relative.rotation),
                    },
                    response: Response(0),
                };
                let mut touching = false;
                candidates(&pair, 0., |[i, j]| {
                    if touching {
                        return;
                    }
                    let (ta, ca) = leaf(pair.sides[0].leaf(i)).expect("validated sensor leaf");
                    let (tb, cb) = leaf(pair.sides[1].leaf(j)).expect("validated sensor leaf");
                    touching = test(&ta.inv_mul(&(*relative * tb)), ca.as_ref(), cb.as_ref());
                });
                touching
            }
        }
    }

    pub(crate) fn compute_local_bounding_sphere(&self) -> BoundingSphere {
        match self {
            Self::Parry(shape) => shape.compute_local_bounding_sphere(),
            Self::Tree(_) => self.compute_local_aabb().bounding_sphere(),
        }
    }

    pub(crate) fn ccd_thickness(&self) -> Real {
        match self {
            Self::Parry(shape) => shape.ccd_thickness(),
            Self::Tree(tree) => tree.ccd_thickness(),
        }
    }

    pub(crate) fn mass_properties(&self, density: Real) -> MassProperties {
        // 树的部件、体素与装载物只允许共用外部提交的质量矩。
        self.parry()
            .expect("tree mass must be provided by the body")
            .mass_properties(density)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum ColliderMassProps {
    Density(Real),
    MassProperties(Box<MassProperties>),
}

impl Default for ColliderMassProps {
    fn default() -> Self {
        ColliderMassProps::Density(1.0)
    }
}

impl From<MassProperties> for ColliderMassProps {
    fn from(mprops: MassProperties) -> Self {
        ColliderMassProps::MassProperties(Box::new(mprops))
    }
}

impl ColliderMassProps {
    pub fn mass_properties(&self, shape: &ColliderShape) -> MassProperties {
        match self {
            ColliderMassProps::Density(density) => {
                if *density != 0.0 {
                    shape.mass_properties(*density)
                } else {
                    MassProperties::default()
                }
            }
            ColliderMassProps::MassProperties(mass_properties) => **mass_properties,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColliderParent {
    pub handle: RigidBodyHandle,
    pub pos_wrt_parent: Pose,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColliderPosition(pub Pose);

impl AsRef<Pose> for ColliderPosition {
    #[inline]
    fn as_ref(&self) -> &Pose {
        &self.0
    }
}

impl AsMut<Pose> for ColliderPosition {
    fn as_mut(&mut self) -> &mut Pose {
        &mut self.0
    }
}

impl Deref for ColliderPosition {
    type Target = Pose;
    #[inline]
    fn deref(&self) -> &Pose {
        &self.0
    }
}

impl DerefMut for ColliderPosition {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Default for ColliderPosition {
    fn default() -> Self {
        Self::identity()
    }
}

impl ColliderPosition {
    #[must_use]
    pub fn identity() -> Self {
        ColliderPosition(Pose::IDENTITY)
    }
}

impl<T> From<T> for ColliderPosition
where
    Pose: From<T>,
{
    fn from(position: T) -> Self {
        Self(position.into())
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColliderMaterial {
    pub friction: Real,
    pub restitution: Real,
}

impl ColliderMaterial {}

impl Default for ColliderMaterial {
    fn default() -> Self {
        Self {
            friction: 1.0,
            restitution: 0.0,
        }
    }
}

bitflags::bitflags! {

    #[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
    pub struct ActiveCollisionTypes: u16 {
        const DYNAMIC_DYNAMIC = 0b0000_0000_0000_0001;
        const DYNAMIC_KINEMATIC = 0b0000_0000_0000_1100;
        const DYNAMIC_FIXED  = 0b0000_0000_0000_0010;
        const KINEMATIC_KINEMATIC = 0b1100_1100_0000_0000;
        const KINEMATIC_FIXED = 0b0010_0010_0000_0000;
        const FIXED_FIXED = 0b0000_0000_0010_0000;
    }
}

impl ActiveCollisionTypes {
    pub fn test(self, rb_type1: RigidBodyType, rb_type2: RigidBodyType) -> bool {
        // NOTE: This test is quite complicated so here is an explanation.
        //       First, we associate the following bit masks:
        //           - DYNAMIC = 0001
        //           - FIXED = 0010
        //           - KINEMATIC = 1100
        //       These are equal to the bits indexed by `RigidBodyType as u32`.
        //       The bit masks defined by ActiveCollisionTypes are defined is such a way
        //       that the first part of the variant name (e.g. DYNAMIC_*) indicates which
        //       groups of four bits should be considered:
        //           - DYNAMIC_* = the first group of four bits.
        //           - FIXED_* = the second group of four bits.
        //           - KINEMATIC_* = the third and fourth groups of four bits.
        //       The second part of the variant name (e.g. *_DYNAMIC) indicates the value
        //       of the aforementioned groups of four bits.
        //       For example, DYNAMIC_FIXED means that the first group of four bits (because
        //       of DYNAMIC_*) must have the value 0010 (because of *_FIXED). That gives
        //       us 0b0000_0000_0000_0010 for the DYNAMIC_FIXED_VARIANT.
        //
        //       The KINEMATIC_* is special because it occupies two groups of four bits. This is
        //       because it combines both KinematicPositionBased and KinematicVelocityBased.
        //
        //       Now that we have a way of building these bit masks, let's see how we use them.
        //       Given a pair of rigid-body types, the first rigid-body type is used to select
        //       the group of four bits we want to test (the selection is done by to the
        //       `>> (rb_type1 as u32 * 4) & 0b0000_1111`) and the second rigid-body type is
        //       used to form the bit mask we test this group of four bits against.
        //       In other word, the selection of the group of four bits tells us "for this type
        //       of rigid-body I can have collision with rigid-body types with these bit representation".
        //       Then the `(1 << rb_type2)` gives us the bit-representation of the rigid-body type,
        //       which needs to be checked.
        //
        //       Because that test must be symmetric, we perform two similar tests by swapping
        //       rb_type1 and rb_type2.

        ((self.bits() >> (rb_type1 as u32 * 4)) & 0b0000_1111) & (1 << rb_type2 as u32) != 0
            || ((self.bits() >> (rb_type2 as u32 * 4)) & 0b0000_1111) & (1 << rb_type1 as u32) != 0
    }
}

impl Default for ActiveCollisionTypes {
    fn default() -> Self {
        ActiveCollisionTypes::DYNAMIC_DYNAMIC
            | ActiveCollisionTypes::DYNAMIC_KINEMATIC
            | ActiveCollisionTypes::DYNAMIC_FIXED
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ColliderEnabled {
    Enabled,
    DisabledByParent,
    Disabled,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ColliderFlags {
    pub active_collision_types: ActiveCollisionTypes,
    pub filter_contacts: bool,
    pub active_events: ActiveEvents,
    pub enabled: ColliderEnabled,
}

impl Default for ColliderFlags {
    fn default() -> Self {
        Self {
            active_collision_types: ActiveCollisionTypes::default(),
            filter_contacts: false,
            active_events: ActiveEvents::empty(),
            enabled: ColliderEnabled::Enabled,
        }
    }
}

impl From<ActiveEvents> for ColliderFlags {
    fn from(active_events: ActiveEvents) -> Self {
        Self {
            active_events,
            ..Default::default()
        }
    }
}

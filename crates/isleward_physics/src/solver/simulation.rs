use super::kernel as r;
use super::{
    Collider, ContactDiagnostic, FRICTION, Pose, Report,
    small_steps::{LoadContact, SmallStepConfig, SmallStepStats},
};
use crate::{
    BodyGeometry, BodyOf, Mass,
    broad_phase::Aabb,
    geometry::{
        boundary::Merged,
        contact::{BoundGeometry, Housing},
    },
    precision::OVERLAP_M,
};
use glam::{DMat3, DQuat, DVec3};
use parry3d_f64::query;
use std::collections::BTreeMap;

mod contacts;
#[cfg(test)]
mod extremes;
#[cfg(test)]
mod history;
#[cfg(test)]
mod loads;
#[cfg(test)]
mod mass_tests;
mod timing;

pub(super) fn vector(v: DVec3) -> r::Vector {
    r::Vector::from_array(v.to_array())
}

pub(super) fn vec3(v: r::Vector) -> DVec3 {
    DVec3::from_array(v.to_array())
}

pub(super) fn rotation(q: DQuat) -> r::Rotation {
    r::Rotation::from_array(q.to_array())
}

pub(super) fn quat(q: r::Rotation) -> DQuat {
    DQuat::from_array(q.to_array())
}

pub(crate) fn pose(p: Pose) -> r::Pose {
    r::Pose::from_parts(vector(p.translation), rotation(p.rotation))
}

fn mass_properties(mass: Mass) -> r::MassProperties {
    let diagonal = mass.inertia.diagonal();
    if mass.inertia == DMat3::from_diagonal(diagonal) {
        return r::MassProperties::new(vector(mass.center), mass.kg, vector(diagonal));
    }

    let inertia = nalgebra::Matrix3::from_column_slice(&mass.inertia.to_cols_array());
    let eigen = inertia.symmetric_eigen();
    let mut axes = r::Matrix::from_cols_slice(eigen.eigenvectors.as_slice());
    // 特征向量只确定轴线；转成四元数前必须选取右手基。
    if axes.determinant() < 0. {
        axes.z_axis = -axes.z_axis;
    }
    r::MassProperties::with_principal_inertia_frame(
        vector(mass.center),
        mass.kg,
        r::Vector::from_slice(eigen.eigenvalues.as_slice()),
        r::Rotation::from_mat3(&axes).normalize(),
    )
}

pub(crate) fn leaf(c: &Collider) -> Result<(r::Pose, r::SharedShape), String> {
    if !c.min.is_finite() || !c.max.is_finite() || !c.min.cmplt(c.max).all() {
        return Err("invalid collider bounds".into());
    }
    let center = (c.min + c.max) * 0.5;
    let shape = if let Some(hull) = &c.hull {
        let vertices: Vec<_> = hull.vertices.iter().map(|&v| vector(v - center)).collect();
        if !vertices.iter().all(|p| p.is_finite()) {
            return Err("non-finite convex collider".into());
        }
        r::SharedShape::convex_hull(&vertices).ok_or("degenerate convex collider")?
    } else {
        let half = (c.max - c.min) * 0.5;
        r::SharedShape::cuboid(half.x, half.y, half.z)
    };
    Ok((r::Pose::from_translation(vector(center)), shape))
}

pub(crate) fn collider(geometry: &BoundGeometry) -> Result<Option<r::ColliderBuilder>, String> {
    let (local, shape) = match geometry {
        BoundGeometry::Tree(tree) if tree.is_empty() => return Ok(None),
        BoundGeometry::Tree(tree) if tree.len() > 1 => {
            tree.validate_surface()?;
            (r::Pose::identity(), r::ColliderShape::Tree(tree.clone()))
        }
        _ => {
            let (local, shape) = leaf(geometry.view().leaf(Merged(0)))?;
            (local, r::ColliderShape::Parry(shape))
        }
    };
    // 质量矩由体素、部件和装载物共同决定，碰撞体只提供边界。
    Ok(Some(
        r::ColliderBuilder::new(shape)
            .position(local)
            .density(0.)
            .friction(FRICTION),
    ))
}

pub(super) fn overlaps(a: Pose, ca: &Collider, b: Pose, cb: &Collider) -> bool {
    contact_depth(a, ca, b, cb) > OVERLAP_M
}

pub(super) fn contact_depth(a: Pose, ca: &Collider, b: Pose, cb: &Collider) -> f64 {
    if ca.hull.is_some() || cb.hull.is_some() {
        let relative = Pose {
            translation: a.local(b.translation),
            rotation: a.rotation.conjugate() * b.rotation,
        };
        let mut points = Vec::new();
        crate::geometry::convex::verify([ca, cb], relative, 0., &[], &mut points);
        return points.iter().map(|point| -point.gap).fold(0., f64::max);
    }
    let (la, sa) = leaf(ca).expect("valid placement shape");
    let (lb, sb) = leaf(cb).expect("valid target shape");
    let relative = Pose {
        translation: b.translation - a.translation,
        rotation: b.rotation,
    };
    let first = r::Pose::from_parts(r::Vector::ZERO, rotation(a.rotation)) * la;
    query::contact(&first, sa.as_ref(), &(pose(relative) * lb), sb.as_ref(), 0.)
        .expect("supported convex collider pair")
        .map_or(0., |c| (-c.dist).max(0.))
}

#[cfg(any(test, feature = "bench-narrow"))]
pub(super) fn safe_interval<G>(
    a: &BodyOf<G>,
    ca: &Collider,
    b: &BodyOf<G>,
    cb: &Collider,
    horizon: f64,
) -> f64 {
    let motion = |b: &BodyOf<G>, c: &Collider| {
        let (offset, shape) = leaf(c).expect("valid benchmark shape");
        let path = query::NonlinearRigidMotion::new(
            pose(b.pose) * offset,
            vector(b.mass.center) - offset.translation,
            vector(b.linear),
            vector(b.angular),
        );
        (path, shape)
    };
    let (a, sa) = motion(a, ca);
    let (b, sb) = motion(b, cb);
    query::cast_shapes_nonlinear(&a, sa.as_ref(), &b, sb.as_ref(), 0., horizon, true)
        .expect("supported convex sweep")
        .map_or(horizon, |hit| hit.time_of_impact)
}

pub(super) fn slot(body: &r::RigidBody) -> usize {
    body.slot
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct MountFilter {
    pub parent: u64,
    pub housing: Housing,
    pub head: Aabb,
}

pub(super) trait JointDriver: Send + r::PhysicsHooks {
    fn mount_filter(&self, slot: usize) -> Option<MountFilter>;
    fn prepare(
        &mut self,
        world: &mut r::State,
        handles: &[r::RigidBodyHandle],
    ) -> Result<(), String>;
    fn before_step(&mut self, world: &mut r::State, dt: f64);
    fn before_impact(&mut self, world: &r::State, time: f64);
    fn after_pass(
        &mut self,
        world: &r::State,
        pass: &r::pipeline::toi::SolvedPass,
        impulses: &[ContactDiagnostic],
    );
}

impl JointDriver for () {
    fn mount_filter(&self, _: usize) -> Option<MountFilter> {
        None
    }

    fn prepare(&mut self, world: &mut r::State, _: &[r::RigidBodyHandle]) -> Result<(), String> {
        if !world.impulse_joints.is_empty() {
            let stale: Vec<_> = world.impulse_joints.iter().map(|(h, _)| h).collect();
            for h in stale {
                world.impulse_joints.remove(h, true);
            }
        }
        Ok(())
    }

    fn before_step(&mut self, _: &mut r::State, _: f64) {}
    fn before_impact(&mut self, _: &r::State, _: f64) {}
    fn after_pass(
        &mut self,
        _: &r::State,
        _: &r::pipeline::toi::SolvedPass,
        _: &[ContactDiagnostic],
    ) {
    }
}

struct Binding {
    handle: r::RigidBodyHandle,
    seen: bool,
    geometry: BoundGeometry,
    filtered: Option<MountFilter>,
    mass: Mass,
    gravity: DVec3,
}

enum Wake {
    Awake,
    Driven,
}

pub(super) struct Simulation {
    world: r::State,
    pipeline: r::PhysicsPipeline,
    #[cfg(test)]
    pub(super) before_collect: Option<fn(usize, &mut r::State, &mut r::PhysicsPipeline)>,
    bindings: BTreeMap<u64, Binding>,
    order: Vec<r::RigidBodyHandle>,
    forced: BTreeMap<u64, Wake>,
    contacts: contacts::Contacts,
    pub(super) layout: Option<Box<super::layout::SolverLayout<u64>>>,
    stats: SmallStepStats,
    config: SmallStepConfig,
}

impl Simulation {
    pub(super) fn new(config: SmallStepConfig) -> Self {
        let mut world = r::State::default();
        let params = &mut world.integration_parameters;
        // 时间分片由调用层控制。每片只积分一次，关节回写才是整片冲量。
        params.num_solver_iterations = 1;
        params.num_internal_pgs_iterations = config.iterations;
        params.num_internal_stabilization_iterations = config.iterations;
        params.normalized_prediction_distance = config.prediction_m;
        params.normalized_contact_retention = config.retention_m;
        params.contact_recovery_per_tick = Some(config.recovery_per_tick);
        // 冻结旧力臂会让双体的世界作用点分离，无法用同一接触点结算两侧角冲量。
        params.contact_recycling = false;
        params.normalized_allowed_linear_error = config.contact_arc_m;
        params.contact_clustering = false;
        if !config.warm_start {
            params.warmstart_coefficient = 0.;
            params.warmstart_joints = false;
        }
        Self {
            world,
            pipeline: r::PhysicsPipeline::new(),
            #[cfg(test)]
            before_collect: None,
            config,
            bindings: BTreeMap::new(),
            order: Vec::new(),
            forced: BTreeMap::new(),
            contacts: contacts::Contacts::new(config.retention_m),
            layout: None,
            stats: Default::default(),
        }
    }

    pub(super) fn is_current_geometry(&self, b: &BodyOf<impl BodyGeometry>) -> bool {
        self.bindings
            .get(&b.id)
            .is_some_and(|entry| entry.geometry.matches(&b.colliders))
    }

    // 休眠岛不产生本刻冲量，沿本体的接触边查询支撑，不向当刻补写冲量。
    pub(super) fn has_sleeping_load(
        &self,
        body: &BodyOf<impl BodyGeometry>,
        accept: impl Fn(LoadContact) -> bool,
    ) -> bool {
        let Some(binding) = self.bindings.get(&body.id) else {
            return false;
        };
        let rb = &self.world.bodies[binding.handle];
        if !rb.is_sleeping() || !binding.geometry.matches(&body.colliders) {
            return false;
        }
        let center = vector(body.center());
        let narrow = &self.world.narrow_phase;
        for &collider in rb.colliders() {
            for (edge, other) in narrow.touching_edges_with(collider) {
                let Some(parent) = self.world.colliders[other].parent() else {
                    continue;
                };
                let pair = narrow.contact_pair_at(edge).expect("live contact");
                if pair.has_retained_load(collider, center, |point, normal| {
                    accept(LoadContact {
                        other: self.world.bodies[parent].id,
                        point: vec3(point),
                        normal: vec3(normal),
                    })
                }) {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(test)]
    fn sync(
        &mut self,
        bodies: &[BodyOf<impl BodyGeometry>],
        joints: &impl JointDriver,
    ) -> Result<(), String> {
        self.bind(bodies, joints)
    }

    fn bind(
        &mut self,
        bodies: &[BodyOf<impl BodyGeometry>],
        joints: &impl JointDriver,
    ) -> Result<(), String> {
        self.order.clear();
        for (slot, b) in bodies.iter().enumerate() {
            let kind = if !b.prescribed {
                r::RigidBodyType::Dynamic
            } else if b.linear == DVec3::ZERO {
                r::RigidBodyType::Fixed
            } else {
                r::RigidBodyType::KinematicVelocityBased
            };
            let old = self.bindings.get_mut(&b.id);
            if old.as_ref().is_some_and(|entry| entry.seen) {
                return Err(format!("duplicate rigid body {}", b.id));
            }
            let filtered = joints.mount_filter(slot);
            let changed = old.as_ref().is_none_or(|entry| {
                entry.filtered != filtered || !entry.geometry.matches(&b.colliders)
            });
            let geometry = changed.then(|| BoundGeometry::new(&b.colliders));
            let handle = match &old {
                Some(entry) => entry.handle,
                None => self.world.bodies.insert(r::RigidBodyBuilder::new(kind)),
            };
            self.order.push(handle);
            let rb = &self.world.bodies[handle];
            let type_changed = rb.body_type() != kind;
            let mass_changed =
                type_changed || old.as_ref().is_none_or(|entry| entry.mass != b.mass);
            let force_changed =
                mass_changed || old.as_ref().is_none_or(|entry| entry.gravity != b.gravity);
            let pose_changed = *rb.position() != pose(b.pose);
            let motion_changed =
                rb.linvel() != vector(b.linear) || rb.angvel() != vector(b.angular);
            let forced = self.forced.get(&b.id);
            let wake = !b.prescribed && (forced.is_some() || (!b.sleeping && rb.is_sleeping()));
            let previous = rb.colliders().first().copied();
            let edit = previous.zip(geometry.as_ref()).filter(|(_, next)| {
                !mass_changed
                    && !pose_changed
                    && !b.colliders.is_empty()
                    && old.as_ref().is_some_and(|entry| {
                        entry.filtered == filtered && next.change_from(&entry.geometry).is_some()
                    })
            });
            let local = edit.is_some();
            if let Some((collider, next)) = edit {
                self.pipeline
                    .replace_local(&mut self.world, collider, next.clone())?;
            } else if let Some(geometry) = &geometry {
                let shape = collider(geometry)
                    .map_err(|error| format!("body {}: {error}", b.id))?
                    .map(|mut shape| {
                        shape.filter_contacts = filtered.is_some();
                        let mut collider = shape.build();
                        collider.geometry = Some(geometry.clone());
                        collider
                    });
                match (previous, shape) {
                    (Some(h), Some(shape)) => {
                        let co = &mut self.world.colliders[h];
                        let local = shape.pos.0;
                        co.parent.as_mut().expect("bound collider").pos_wrt_parent = local;
                        co.pos.0 = *self.world.bodies[handle].position() * local;
                        co.shape = shape.shape;
                        co.previous_geometry = None;
                        co.geometry = shape.geometry;
                        co.flags.filter_contacts = shape.flags.filter_contacts;
                        co.changes |= r::ColliderChanges::SHAPE | r::ColliderChanges::POSITION;
                    }
                    (Some(h), None) => self.world.remove_collider(h),
                    (None, Some(shape)) => {
                        self.world.colliders.insert_with_parent(
                            shape,
                            handle,
                            &mut self.world.bodies,
                        );
                    }
                    (None, None) => {}
                }
            }
            // 输入顺序不是运动变化，不能触发修改队列和全岛重建。
            let rb =
                if force_changed || motion_changed || pose_changed || wake || (changed && !local) {
                    &mut self.world.bodies[handle]
                } else {
                    self.world.bodies.index_mut_internal(handle)
                };
            if changed && !local {
                rb.ccd.ccd_thickness = rb
                    .colliders()
                    .first()
                    .map_or(f64::MAX, |&h| self.world.colliders[h].shape.ccd_thickness());
            } else if mass_changed && let Some(&h) = rb.colliders().first() {
                self.world.colliders[h].previous_geometry = None;
                self.world.colliders[h]
                    .changes
                    .insert(r::ColliderChanges::SHAPE);
            }
            rb.id = b.id;
            rb.slot = slot;
            rb.driven = !b.prescribed && matches!(forced, Some(Wake::Driven));
            if type_changed {
                rb.set_body_type(kind, true);
            }
            if mass_changed {
                rb.enable_ccd(!b.prescribed);
                rb.set_additional_mass_properties(
                    if b.prescribed {
                        r::MassProperties::default()
                    } else {
                        mass_properties(b.mass)
                    },
                    true,
                );
            }
            if changed && !local || mass_changed {
                rb.recompute_mass_properties_from_colliders(&self.world.colliders);
            }
            if *rb.position() != pose(b.pose) {
                rb.set_position(pose(b.pose), true);
            }
            if rb.linvel() != vector(b.linear) {
                rb.set_linvel(vector(b.linear), true);
            }
            if rb.angvel() != vector(b.angular) {
                rb.set_angvel(vector(b.angular), true);
            }
            if force_changed {
                rb.reset_forces(true);
                if !b.prescribed {
                    rb.add_force(vector(b.gravity * b.mass.kg), true);
                }
            }
            if wake || !b.prescribed && changed && !local {
                rb.wake_up(true);
            }
            if let Some(entry) = old {
                entry.seen = true;
                if let Some(geometry) = geometry {
                    entry.geometry = geometry;
                    entry.filtered = filtered;
                }
                if force_changed {
                    entry.mass = b.mass;
                    entry.gravity = b.gravity;
                }
            } else {
                self.bindings.insert(
                    b.id,
                    Binding {
                        handle,
                        seen: true,
                        geometry: geometry.expect("new binding"),
                        filtered,
                        mass: b.mass,
                        gravity: b.gravity,
                    },
                );
            }
        }
        self.forced.clear();
        self.bindings.retain(|_, entry| {
            if std::mem::take(&mut entry.seen) {
                return true;
            }
            self.world.remove_body(entry.handle);
            false
        });
        Ok(())
    }

    fn publish(&self, bodies: &mut [BodyOf<impl BodyGeometry>]) {
        for (body, &handle) in bodies.iter_mut().zip(&self.order) {
            let rb = &self.world.bodies[handle];
            body.pose = Pose {
                translation: vec3(rb.position().translation),
                rotation: quat(rb.position().rotation),
            };
            body.linear = vec3(rb.linvel());
            body.angular = vec3(rb.angvel());
            body.sleeping = rb.is_dynamic() && rb.is_sleeping();
        }
    }

    pub(super) fn advance(
        &mut self,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        dt: f64,
        joints: &mut impl JointDriver,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        super::validate_step(bodies, dt)?;
        self.contacts.clear();
        if let Some(layout) = self.layout.as_deref_mut() {
            layout.clear();
        }
        self.stats = SmallStepStats {
            pool_threads: rayon::current_num_threads(),
            ..SmallStepStats::default()
        };
        if dt == 0. {
            return Ok(());
        }
        let h = dt / self.config.substeps as f64;
        if h == 0. {
            return Err("small step duration underflow".into());
        }
        self.bind(bodies, joints)?;
        self.world.integration_parameters.dt = h;
        joints.prepare(&mut self.world, &self.order)?;
        let audit_motion =
            matches!(report, Report::Audit(_)) && bodies.iter().any(|b| !b.prescribed);
        if let Report::Audit(audit) = report
            && audit_motion
        {
            audit.external.extend(bodies.iter().map(|b| {
                (
                    b.id,
                    if b.prescribed {
                        DVec3::ZERO
                    } else {
                        b.mass.kg * b.gravity * dt
                    },
                )
            }));
        }
        self.pipeline
            .set_diagnostics(matches!(report, Report::Convergence(_)), audit_motion);
        self.advance_timed(bodies, h, joints, report, audit_motion)?;
        if audit_motion && report.sample().is_none_or(|s| s.time != dt) {
            report.begin(dt, 0., bodies);
            report.finish_drift(bodies, 0., &[]);
        }
        super::validate_step(bodies, dt)
    }

    pub(super) fn stats(&self) -> SmallStepStats {
        self.stats
    }
    pub(super) fn impulses(&self) -> &[ContactDiagnostic] {
        self.contacts.impulses()
    }
    pub(super) fn keep_awake(&mut self, id: u64) {
        self.forced.entry(id).or_insert(Wake::Awake);
    }
    pub(super) fn mark_driven(&mut self, id: u64) {
        self.forced.insert(id, Wake::Driven);
    }
    pub(super) fn translate_impulses(&mut self, delta: DVec3) {
        self.contacts.translate(delta);
        if let Some(layout) = self.layout.as_deref_mut() {
            layout.translate(delta);
        }
    }
    pub(super) fn frame(&self, dt: f64) -> super::ContactStep {
        self.contacts.frame_with(dt, Some(self))
    }
}

use super::*;
use crate::material::density;
use crate::part::{MeterBox, PartChange, PartVersion, ResolvedPlacement};
use isleward_physics::{
    CELL, Collider, DT, Mass, TreeBody,
    broad_phase::{BroadPhase, LocalTree},
    character::Walk,
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision},
        cell_colliders,
    },
    solver::{self, small_steps::SmallSteps},
    topology::Topology,
};

pub mod mechanisms;
mod movement;
pub mod objects;
pub(super) mod pilot;
pub(super) mod rotor;
mod scene;
mod split;
#[cfg(test)]
mod tests;
pub(super) mod tractor;
mod travel;
pub(super) use scene::Projection;
pub use travel::{GATE_RADIUS, standing_on_gate};

#[derive(Default)]
pub(super) struct Physics {
    pub(super) player: Option<Character>,
    pub(super) pilot: Option<pilot::Pilot>,
    pub(super) projection: Arc<Projection>,
    pub(super) family_sizes: BTreeMap<SpatialId, usize>,
    pub(super) tractor: tractor::Tractor,
    pub(super) rotors: Arc<rotor::Rotors>,
    shafts: rotor::Shafts,
    broad: BroadPhase,
    small_steps: Box<SmallSteps>,
    input: WorkshopControl,
    workshop: Option<movement::Movement>,
    pub(super) workshop_gates: BTreeMap<SpatialId, DVec3>,
    pub(super) last_travel_tick: Option<u64>,
    balanced: bool,
    pub(super) contact_debug: debug::Sampling,
    pub(super) contact_frame: Option<Arc<super::debug::ContactFrame>>,
    pub(super) contact_source_tick: Option<u64>,
}

struct AdvanceResult {
    contacts: Option<(solver::ContactStep, bool)>,
    skipped_motion: Option<DVec3>,
}

pub(super) struct Rigid {
    pub(super) body: TreeBody,
    anchor: IVec3,
    field: Option<MeterBox>,
    geometry: Geometry,
    parts: Arc<PartVersion>,
    topology: Topology,
}

fn part_shape(b: MeterBox) -> Collider {
    Collider::cuboid(b.min, b.max)
}

impl Rigid {
    pub(super) fn is_island(&self) -> bool {
        self.field.is_some()
    }

    fn compile(
        id: SpatialId,
        config: &Configuration,
        anchor: IVec3,
        topology: Topology,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        let geometry = Geometry::compile(
            &config.voxels.snapshot(),
            previous.map(|p| &p.geometry),
            density,
        );
        let mut mass = geometry.mass();
        for part in config.parts.current.iter() {
            let bounds = if part.kind().is_rotor() {
                part.collision().next().expect("fixed rotor housing")
            } else {
                let extent = part.extent();
                MeterBox {
                    min: extent.min.as_dvec3() * CELL,
                    max: extent.max.as_dvec3() * CELL,
                }
            };
            mass = mass.combined(Mass::cuboid(bounds.min, bounds.max, part.kind().mass_kg()));
        }
        if !(mass.kg > 0.
            && mass.kg.is_finite()
            && mass.center.is_finite()
            && mass.inertia.is_finite())
        {
            return Err("invalid physical mass".into());
        }
        let parts = &config.parts.current;
        let mut changed = Vec::new();
        let base = previous.and_then(|old| {
            let snapshot = old.body.colliders.snapshot()?;
            if old.body.id != id.local
                || snapshot.revision.config().checked_add(1)? != config.revision
            {
                return None;
            }
            if !Arc::ptr_eq(parts, &old.parts) {
                changed.extend(parts.changes_since(&old.parts)?.iter().map(|change| {
                    let (PartChange::Remove(part) | PartChange::Install(part)) = change;
                    part.key().as_u64()
                }));
            }
            Some((&old.body.colliders, changed.as_slice()))
        });
        let local = geometry.sourced_tree(
            GridKey(id.local),
            Revision::new(config.revision),
            Generation(id.local),
            parts.iter().flat_map(|part| {
                let key = part.key().as_u64();
                part.collision().enumerate().map(move |(piece, shape)| {
                    let piece = u32::try_from(piece).expect("part collision piece overflow");
                    (key, piece, part_shape(shape))
                })
            }),
            base,
        );
        let body = TreeBody {
            id: id.local,
            pose: Pose::IDENTITY,
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass,
            colliders: local,
            prescribed: false,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        Ok(Self {
            anchor,
            geometry,
            parts: parts.clone(),
            topology,
            field: None,
            body,
        })
    }

    fn inherit(&mut self, source: &Self, retain: bool) {
        self.body.pose = source.body.pose;
        self.body.linear = source.body.velocity_at(self.body.center());
        self.body.angular = source.body.angular;
        if retain {
            self.field = source.field;
            self.body.prescribed = source.body.prescribed;
        }
    }
}

fn obstructed(
    id: SpatialId,
    pose: Pose,
    player: Option<Character>,
    bodies: &Projection,
    shape: &Collider,
) -> bool {
    player.is_some_and(|c| c.overlaps(pose, shape)) || bodies.intersects(pose, shape, &[id])
}

fn blocked_install(
    placement: &ResolvedPlacement,
    id: SpatialId,
    pose: Pose,
    player: Option<Character>,
    projection: &Projection,
) -> bool {
    if placement
        .collision()
        .any(|b| obstructed(id, pose, player, projection, &part_shape(b)))
    {
        return true;
    }
    if !placement.kind().is_rotor() {
        return false;
    }
    let head = rotor::mounted_pose(pose, placement);
    projection.blocked(rotor::disk_colliders(), head, player.as_ref(), &[id])
}

impl SpatialSnapshot {
    pub(super) fn has_body(&self) -> bool {
        self.bodies.body(self.id).is_some()
    }

    pub(super) fn weld_obstructed(&self, source: SpatialId, relative: Pose) -> bool {
        let Some(moved) = self.bodies.body(source) else {
            return true;
        };
        let pose = Pose {
            rotation: self.pose.rotation * relative.rotation,
            translation: self.pose.point(relative.translation),
        };
        self.bodies.blocked(
            &moved.colliders,
            pose,
            self.player.as_ref(),
            &[self.id, source],
        )
    }

    pub(super) fn physics_tick(&self) -> Option<u64> {
        (!self.bodies.is_empty() || self.player.is_some()).then_some(self.tick)
    }

    pub fn blocked_cell(&self, cell: IVec3, symbol: Symbol) -> bool {
        self.physics_tick().is_some()
            && cell_colliders(cell, symbol)
                .iter()
                .any(|c| obstructed(self.id, self.pose, self.player, &self.bodies, c))
    }

    pub fn blocked_part(&self, placement: &ResolvedPlacement) -> bool {
        (placement.kind().is_rotor() && !self.has_body())
            || self.physics_tick().is_some()
                && (!placement.supported_on(|cell| self.voxels.symbol_at(cell))
                    || blocked_install(placement, self.id, self.pose, self.player, &self.bodies))
    }
}

impl Physics {
    pub(super) fn active(&self) -> bool {
        !self.projection.is_empty() || self.player.is_some()
    }

    fn common_motion(&self, bodies: &[TreeBody]) -> Option<DVec3> {
        let velocity = bodies.iter().find(|b| !b.prescribed)?.linear;
        let stable = self.projection.iter().zip(bodies).all(|(before, b)| {
            let old = &before.body;
            (b.prescribed || (b.sleeping && old.sleeping))
                && b.linear == velocity
                && b.angular == DVec3::ZERO
                && old.linear == b.linear
                && old.angular == b.angular
                && old.gravity == b.gravity
        });
        stable.then_some(velocity)
    }

    fn advance_bodies(&mut self, bodies: &mut [TreeBody]) -> Result<AdvanceResult, String> {
        // 先由完整解证明整组处于相对平衡；结构换版、不同速基座和角色冲量都会使证明失效。
        let motion = self.common_motion(bodies);
        // 复用和认证都遵循完整求解的子步加法顺序，不用容差掩盖纠偏或相对运动。
        let steps = self.small_steps.substeps();
        let translate = |position: DVec3, velocity: DVec3| {
            let delta = velocity * (DT / steps as f64);
            (0..steps).fold(position, |x, _| x + delta)
        };
        if self.balanced
            && let Some(velocity) = motion
        {
            if velocity != DVec3::ZERO {
                for b in bodies.iter_mut() {
                    b.pose.translation = translate(b.pose.translation, velocity);
                }
                self.small_steps.translate_impulses(velocity * DT);
            }
            let contacts =
                (self.contact_debug.enabled() && self.contact_frame.is_none()).then(|| {
                    let mut step = self.small_steps.contact_frame(&mut self.broad, bodies, DT);
                    step.events.clear();
                    (step, true)
                });
            return Ok(AdvanceResult {
                contacts,
                skipped_motion: Some(velocity),
            });
        }
        self.balanced = false;
        self.small_steps.step(&mut self.broad, bodies, DT)?;
        let contacts = self.contact_debug.enabled().then(|| {
            (
                self.small_steps.contact_frame(&mut self.broad, bodies, DT),
                false,
            )
        });
        if let Some(velocity) = motion {
            self.balanced = self.common_motion(bodies) == motion
                && self.projection.iter().zip(bodies).all(|(before, b)| {
                    let pose = before.body.pose;
                    b.pose.rotation == pose.rotation
                        && b.pose.translation == translate(pose.translation, velocity)
                });
        }
        Ok(AdvanceResult {
            contacts,
            skipped_motion: None,
        })
    }

    pub(super) fn check_input(
        &self,
        target: SpatialId,
        pose: Pose,
        voxels: &VoxelModel,
        command: &mut Command,
    ) -> Result<(), String> {
        let blocked = |c: &Collider| obstructed(target, pose, self.player, &self.projection, c);
        self.rotors.check_gangway_input(target, command)?;
        if self.rotors.heads.contains_key(&target) {
            let touches_disk = match &*command {
                Command::Brush(c) => c.cells.iter().copied().any(RotorState::disk_cell),
                Command::Structure(c) => c.voxels.iter().any(|v| RotorState::disk_cell(v.cell)),
                _ => false,
            };
            if touches_disk {
                return Err("转盘属于旋转轴，请拆除整个部件".into());
            }
        }
        match command {
            Command::Brush(edit) if edit.action == Action::Place && edit.material.is_valid() => {
                edit.cells
                    .retain(|&cell| !cell_colliders(cell, edit.material).iter().any(blocked));
            }
            Command::Structure(tx) => {
                for placement in &tx.install {
                    let part = placement.resolve()?;
                    if !part.supported_on(|cell| {
                        tx.voxels
                            .iter()
                            .find(|c| c.cell == cell)
                            .map_or_else(|| voxels.symbol_at(cell), |c| c.after)
                    }) {
                        return Err("missing part support face".into());
                    }
                    if blocked_install(&part, target, pose, self.player, &self.projection) {
                        return Err("part intersects another body".into());
                    }
                }
                for change in &tx.voxels {
                    if !change.after.is_valid()
                        || cell_colliders(change.cell, change.after)
                            .iter()
                            .any(blocked)
                    {
                        return Err("invalid or obstructed voxel".into());
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl LogicWorld {
    #[cfg(feature = "test-support")]
    pub fn set_small_steps(&mut self, config: SmallStepConfig) -> Result<(), String> {
        *self.physics.small_steps = SmallSteps::new(config)?;
        self.physics.balanced = false;
        self.physics.contact_frame = None;
        self.physics.contact_source_tick = None;
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn small_step_stats(&self) -> Option<SmallStepStats> {
        if self
            .physics
            .contact_source_tick
            .is_some_and(|t| t + 1 < self.next_tick)
        {
            return Some(SmallStepStats {
                reused_balance: true,
                ..Default::default()
            });
        }
        Some(self.physics.small_steps.stats())
    }

    #[cfg(feature = "test-support")]
    pub fn small_step_impulses(&self) -> Option<&[solver::ContactDiagnostic]> {
        Some(self.physics.small_steps.impulses())
    }

    pub fn set_task_executor(&mut self, executor: bootstarp_tasks::TaskExecutor) {
        self.physics.broad.set_executor(Some(executor));
    }

    pub(super) fn has_task_executor(&self) -> bool {
        self.physics.broad.executor().is_some()
    }

    pub fn spawn_rigid(
        &mut self,
        model: VoxelModel,
        pose: Pose,
        velocity: DVec3,
    ) -> Result<SpatialId, String> {
        self.spawn_rigid_replacing(model, pose, velocity, None)
    }

    fn spawn_rigid_replacing(
        &mut self,
        model: VoxelModel,
        pose: Pose,
        velocity: DVec3,
        outgoing: Option<SpatialId>,
    ) -> Result<SpatialId, String> {
        if !velocity.is_finite() {
            return Err("invalid rigid velocity".into());
        }
        let topology = Topology::compile(&model.snapshot(), None);
        if topology.len() != 1 {
            return Err("a free body must have exactly one connected component".into());
        }
        let id = self.spawn(model, pose)?;
        let compiled = Rigid::compile(
            id,
            &self.entities[&id].config,
            topology.root(0),
            topology,
            None,
        )
        .and_then(|rigid| {
            if self.physics.projection.blocked(
                &rigid.body.colliders,
                pose,
                self.physics.player.as_ref(),
                outgoing.as_slice(),
            ) {
                return Err("rigid spawn is obstructed".into());
            }
            Ok(rigid)
        });
        let mut rigid = match compiled {
            Ok(body) => body,
            Err(error) => {
                self.despawn(id);
                return Err(error);
            }
        };
        rigid.body.pose = pose;
        rigid.body.linear = velocity;
        self.entities.get_mut(&id).unwrap().simulation.rigid = Some(rigid);
        self.physics.publish(id, self.entities.get(&id));
        Ok(id)
    }

    pub fn enable_island(
        &mut self,
        id: SpatialId,
        anchor: IVec3,
        velocity: DVec3,
    ) -> Result<(), String> {
        let entity = self.entities.get_mut(&id).ok_or("unknown island")?;
        if !velocity.is_finite()
            || entity.simulation.rigid.is_some()
            || entity.agenda.reservations.active().len() != 0
        {
            return Err("invalid island initial motion or active orders".into());
        }
        let config = &entity.config;
        let version = config.voxels.snapshot();
        let topology = Topology::compile(&version, None);
        if topology.component(anchor).is_none() {
            return Err("island anchor is empty".into());
        }
        if config
            .parts
            .current
            .iter()
            .any(|p| !p.supported_on(&version))
        {
            return Err("unsupported initial island part".into());
        }
        let mut rigid = Rigid::compile(id, config, anchor, topology, None)?;
        let bounds = config.voxels.aabb().ok_or("empty island")?;
        let margin = DVec3::new(6., 6., 16.);
        rigid.field = Some(MeterBox {
            min: bounds.min.as_dvec3() * CELL - margin,
            max: (bounds.max.as_dvec3() + DVec3::ONE) * CELL + margin,
        });
        rigid.body.prescribed = true;
        rigid.body.pose = entity.simulation.pose;
        rigid.body.linear = velocity;
        entity.simulation.rigid = Some(rigid);
        self.physics.publish(id, Some(entity));
        Ok(())
    }

    pub fn spawn_player(&mut self, feet: DVec3) -> Result<(), String> {
        if !feet.is_finite() || self.physics.player.is_some() {
            return Err("invalid or duplicate player".into());
        }
        let mut player = Character::new(feet);
        if self.physics.projection.overlaps_player(&player) {
            return Err("player spawn is obstructed".into());
        }
        if let Some(base) = self.field_at(feet) {
            player.velocity = base.velocity_at(feet);
        }
        self.physics.player = Some(player);
        Ok(())
    }

    pub fn player(&self) -> Option<Character> {
        self.physics.player
    }

    fn field_at(&self, point: DVec3) -> Option<&TreeBody> {
        self.physics.projection.field_at(point)
    }

    fn gravity(&self, point: DVec3) -> DVec3 {
        self.field_at(point)
            .map_or(DVec3::ZERO, |_| DVec3::NEG_Z * 9.81)
    }

    fn publish_motion(&mut self, body: TreeBody) {
        let id = SpatialId {
            scope: self.ids.scope(),
            local: body.id,
        };
        let old = self.physics.projection.body(id).unwrap();
        if old.pose != body.pose
            || old.linear != body.linear
            || old.angular != body.angular
            || old.prescribed != body.prescribed
            || old.gravity != body.gravity
            || old.sleeping != body.sleeping
        {
            Arc::make_mut(&mut self.physics.projection).moved(id, &body);
        }
        let sim = &mut self
            .entities
            .get_mut(&id)
            .expect("live rigid body")
            .simulation;
        sim.pose = body.pose;
        sim.rigid.as_mut().unwrap().body = body;
    }

    pub(super) fn simulate(&mut self) -> Result<(), String> {
        if !self.physics.active() {
            return Ok(());
        }
        let mut bodies: Vec<_> = self
            .physics
            .projection
            .iter()
            .map(|b| {
                let mut body = b.body.clone();
                if !body.prescribed || !self.physics.rotors.is_empty() {
                    body.gravity = self.gravity(body.center());
                } else {
                    body.gravity = DVec3::ZERO;
                }
                body
            })
            .collect();
        self.receive_shafts(&bodies)?;
        let actions = self.physics.tractor.resolve(self, &mut bodies);
        if actions.lock_changed {
            self.physics.balanced = false;
            self.physics.shafts.changed = true;
        }
        self.prepare_shafts(&mut bodies)?;
        let helm = self.drive_ship(&mut bodies);
        let mut actor = self.physics.player.filter(|_| helm.is_none());
        let grip = actions.apply(self, &mut bodies);
        if let Some(applied) = &grip {
            self.physics
                .small_steps
                .mark_driven(bodies[applied.slot].id);
        }
        let walk = if let Some(player) = actor.as_mut() {
            self.move_player(player, &mut bodies, rotor::Shafts::point_response)?
        } else {
            Walk::Other
        };
        self.physics
            .small_steps
            .set_layout_debug(self.physics.contact_debug == debug::Sampling::Solver);
        let AdvanceResult {
            contacts: contact_step,
            skipped_motion,
        } = if self.physics.shafts.is_empty() {
            self.physics.advance_bodies(&mut bodies)?
        } else {
            self.physics.advance_shafts(&mut bodies, self.ids.scope())?
        };
        let grip = grip.map(|applied| applied.restore(&mut bodies));
        if let Some(driven) = helm {
            self.physics.finish_pilot(driven, &mut bodies);
            actor = self.physics.player;
        }
        if skipped_motion.is_none() {
            self.physics.contact_source_tick = Some(self.next_tick);
        }
        if let Some(player) = actor
            .as_mut()
            .filter(|p| !p.flying() && self.physics.pilot.is_none())
        {
            player.finish_indexed(&mut self.physics.broad, &mut bodies)?;
            self.physics.finish_shafts(&mut bodies, self.ids.scope())?;
            self.record_footing(player, walk, &bodies);
            if player
                .support
                .is_some_and(|s| bodies.iter().any(|b| !b.prescribed && b.id == s.body))
            {
                self.physics.balanced = false;
            }
        }
        self.physics.input.movement.jump = false;
        self.physics.tractor.finish(grip, actor);
        self.physics.player = actor;
        for body in bodies {
            self.publish_motion(body);
        }
        if self.physics.contact_debug.enabled() {
            if let Some((step, cached)) = contact_step {
                let id = |local| SpatialId {
                    scope: self.ids.scope(),
                    local,
                };
                let map_contact = |sample: solver::ContactSample| super::debug::Contact {
                    first: id(sample.first),
                    second: id(sample.second),
                    point: sample.point,
                    normal: sample.normal,
                    normal_impulse: sample.normal_impulse,
                    friction_impulse: sample.friction_impulse,
                    penetration: sample.penetration,
                    time: sample.time,
                    supporting: sample.supporting,
                };
                let source_tick = if cached {
                    self.physics.contact_source_tick.unwrap_or(self.next_tick)
                } else {
                    self.next_tick
                };
                self.physics.contact_frame = Some(Arc::new(super::debug::ContactFrame {
                    tick: self.next_tick,
                    source_tick,
                    events: step.events.into_iter().map(map_contact).collect(),
                    final_contacts: step.final_contacts.into_iter().map(map_contact).collect(),
                    layout: if cached {
                        None
                    } else {
                        self.physics
                            .small_steps
                            .solver_layout()
                            .map(|layout| layout.map_ids(id))
                    },
                    truncated: step.truncated,
                }));
            } else if let Some(velocity) = skipped_motion
                && let Some(frame) = &mut self.physics.contact_frame
            {
                let frame = Arc::make_mut(frame);
                let delta = velocity * DT;
                for contact in &mut frame.final_contacts {
                    contact.point += delta;
                }
                if let Some(layout) = &mut frame.layout {
                    layout.translate(delta);
                }
                frame.tick = self.next_tick;
                frame.events.clear();
            }
        }
        Ok(())
    }
}

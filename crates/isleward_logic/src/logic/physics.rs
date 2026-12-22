use super::*;
use crate::part::{MeterBox, PartChange, ResolvedPlacement};
use isleward_physics::{
    Body, CELL, Collider, DT, Mass,
    geometry::{Geometry, cell_colliders},
    solver,
    topology::Topology,
};

mod split;
#[cfg(test)]
mod tests;
pub(super) mod tractor;

#[derive(Default)]
pub(super) struct Physics {
    pub(super) player: Option<Character>,
    pub(super) projection: Arc<[Boundary]>,
    pub(super) family_sizes: BTreeMap<SpatialId, usize>,
    pub(super) tractor: tractor::Tractor,
    input: Control,
    balanced: bool,
}

pub(super) struct Rigid {
    pub(super) body: Body,
    anchor: IVec3,
    field: Option<MeterBox>,
    geometry: Geometry,
    topology: Topology,
}

pub(super) struct Boundary {
    body: Body,
    min: DVec3,
    max: DVec3,
}

impl Boundary {
    fn new(body: &Body) -> Self {
        let mut min = DVec3::INFINITY;
        let mut max = DVec3::NEG_INFINITY;
        for shape in body.colliders.iter() {
            min = min.min(shape.min);
            max = max.max(shape.max);
        }
        Self {
            body: body.clone(),
            min,
            max,
        }
    }

    fn moved(&self, body: &Body) -> Self {
        Self {
            body: body.clone(),
            min: self.min,
            max: self.max,
        }
    }

    fn intersects(&self, pose: Pose, shape: &Collider) -> bool {
        let body = &self.body;
        let center = body.pose.local(pose.point((shape.min + shape.max) * 0.5));
        let r = (shape.max - shape.min).length() * 0.5;
        if (center + r).cmple(self.min).any() || (center - r).cmpge(self.max).any() {
            return false;
        }
        body.colliders.iter().any(|other| {
            (center + r).cmpgt(other.min).all()
                && (center - r).cmplt(other.max).all()
                && solver::overlaps(pose, shape, body.pose, other)
        })
    }
}

fn density(material: voxel::MaterialId) -> f64 {
    match material.0 {
        20 => 1_400.,
        21 => 7_850.,
        22 => 750.,
        23 => 2_700.,
        _ => 1_000.,
    }
}

fn part_shape(b: MeterBox) -> Collider {
    Collider::cuboid(b.min, b.max)
}

impl Rigid {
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
        let mut colliders = geometry.colliders();
        for part in config.parts.current.iter() {
            let extent = part.extent();
            mass = mass.combined(Mass::cuboid(
                extent.min.as_dvec3() * CELL,
                extent.max.as_dvec3() * CELL,
                part.kind().mass_kg(),
            ));
            colliders.extend(part.collision().map(part_shape));
        }
        if !(mass.kg > 0.
            && mass.kg.is_finite()
            && mass.center.is_finite()
            && mass.inertia.is_finite())
        {
            return Err("invalid physical mass".into());
        }
        let body = Body {
            id: id.local,
            pose: Pose::IDENTITY,
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass,
            colliders: colliders.into(),
            prescribed: false,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        Ok(Self {
            anchor,
            geometry,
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
    bodies: &[Boundary],
    shape: &Collider,
) -> bool {
    player.is_some_and(|c| c.overlaps(pose, shape))
        || bodies
            .iter()
            .any(|b| b.body.id != id.local && b.intersects(pose, shape))
}

impl SpatialSnapshot {
    pub(super) fn has_body(&self) -> bool {
        self.bodies.iter().any(|b| b.body.id == self.id.local)
    }

    pub(super) fn weld_obstructed(&self, source: SpatialId, relative: Pose) -> bool {
        let Some(moved) = self.bodies.iter().find(|b| b.body.id == source.local) else {
            return true;
        };
        let pose = Pose {
            rotation: self.pose.rotation * relative.rotation,
            translation: self.pose.point(relative.translation),
        };
        moved.body.colliders.iter().any(|shape| {
            self.player.is_some_and(|p| p.overlaps(pose, shape))
                || self.bodies.iter().any(|b| {
                    b.body.id != self.id.local
                        && b.body.id != source.local
                        && b.intersects(pose, shape)
                })
        })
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
        self.physics_tick().is_some()
            && (!placement.supported_on(|cell| self.voxels.symbol_at(cell))
                || placement.collision().any(|c| {
                    obstructed(
                        self.id,
                        self.pose,
                        self.player,
                        &self.bodies,
                        &part_shape(c),
                    )
                }))
    }
}

impl Physics {
    pub(super) fn active(&self) -> bool {
        !self.projection.is_empty() || self.player.is_some()
    }

    fn common_motion(&self, bodies: &[Body]) -> Option<DVec3> {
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

    fn advance_bodies(&mut self, bodies: &mut [Body]) -> Result<(), String> {
        // 先由完整解证明整组处于相对平衡；结构换版、不同速基座和角色冲量都会使证明失效。
        let motion = self.common_motion(bodies);
        if self.balanced
            && let Some(velocity) = motion
        {
            for b in bodies {
                b.pose.translation += velocity * DT;
            }
            return Ok(());
        }
        self.balanced = false;
        solver::step(bodies, DT)?;
        if let Some(velocity) = motion {
            self.balanced = self.common_motion(bodies) == motion
                && self.projection.iter().zip(bodies).all(|(before, b)| {
                    let pose = before.body.pose;
                    b.pose.rotation == pose.rotation
                        && b.pose.translation == pose.translation + velocity * DT
                });
        }
        Ok(())
    }

    pub(super) fn check_input(
        &self,
        target: SpatialId,
        pose: Pose,
        voxels: &VoxelModel,
        command: &mut Command,
    ) -> Result<(), String> {
        let blocked = |c: &Collider| obstructed(target, pose, self.player, &self.projection, c);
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
                    if part.collision().any(|b| blocked(&part_shape(b))) {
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
    pub fn spawn_rigid(
        &mut self,
        model: VoxelModel,
        pose: Pose,
        velocity: DVec3,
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
            if rigid.body.colliders.iter().any(|shape| {
                obstructed(
                    id,
                    pose,
                    self.physics.player,
                    &self.physics.projection,
                    shape,
                )
            }) {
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
        self.refresh_bodies();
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
        self.refresh_bodies();
        Ok(())
    }

    pub fn spawn_player(&mut self, feet: DVec3) -> Result<(), String> {
        if !feet.is_finite() || self.physics.player.is_some() {
            return Err("invalid or duplicate player".into());
        }
        let mut player = Character::new(feet);
        for b in &*self.physics.projection {
            if b.body
                .colliders
                .iter()
                .any(|c| player.overlaps(b.body.pose, c))
            {
                return Err("player spawn is obstructed".into());
            }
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

    pub fn control(&mut self, mut input: Control) {
        input.jump |= self.physics.input.jump;
        self.physics.input = input;
    }

    fn field_at(&self, point: DVec3) -> Option<&Body> {
        self.entities
            .values()
            .filter_map(|s| {
                let rigid = s.simulation.rigid.as_ref()?;
                let field = rigid.field?;
                let local = rigid.body.pose.local(point);
                (field.min.cmple(local).all() && local.cmplt(field.max).all())
                    .then_some(&rigid.body)
            })
            .min_by(|a, b| {
                a.center()
                    .distance_squared(point)
                    .total_cmp(&b.center().distance_squared(point))
            })
    }

    fn gravity(&self, point: DVec3) -> DVec3 {
        self.field_at(point)
            .map_or(DVec3::ZERO, |_| DVec3::NEG_Z * 9.81)
    }

    pub(super) fn refresh_bodies(&mut self) {
        self.physics.balanced = false;
        let families = &mut self.physics.family_sizes;
        families.clear();
        self.physics.projection = self
            .entities
            .values()
            .filter_map(|e| {
                let rigid = e.simulation.rigid.as_ref()?;
                *families.entry(e.family).or_default() += 1;
                Some(Boundary::new(&rigid.body))
            })
            .collect();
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
                if !body.prescribed {
                    body.gravity = self.gravity(body.center());
                }
                body
            })
            .collect();
        let mut actor = self.physics.player;
        let grip = self.physics.tractor.apply(self, &mut bodies);
        if let Some(player) = actor.as_mut() {
            player.step(
                &mut bodies,
                self.physics.input,
                self.gravity(player.feet),
                DT,
            )?;
        }
        self.physics.advance_bodies(&mut bodies)?;
        if let Some(player) = actor.as_mut() {
            player.finish(&mut bodies)?;
            if player
                .support
                .is_some_and(|s| bodies.iter().any(|b| !b.prescribed && b.id == s.body))
            {
                self.physics.balanced = false;
            }
        }
        self.physics.input.jump = false;
        self.physics.tractor.finish(grip, actor);
        self.physics.player = actor;
        self.physics.projection = self
            .physics
            .projection
            .iter()
            .zip(&bodies)
            .map(|(old, b)| old.moved(b))
            .collect();
        for body in bodies {
            let id = SpatialId {
                scope: self.ids.scope(),
                local: body.id,
            };
            let sim = &mut self
                .entities
                .get_mut(&id)
                .expect("live rigid body")
                .simulation;
            sim.pose = body.pose;
            sim.rigid.as_mut().unwrap().body = body;
        }
        Ok(())
    }
}

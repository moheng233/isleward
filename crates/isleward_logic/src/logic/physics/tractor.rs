use super::*;
use glam::DQuat;
use isleward_physics::traction::Drive;

#[cfg(test)]
mod tests;

const DRIVE: Drive = Drive {
    max_force: 60_000.,
    max_torque: 48_000.,
    max_speed: 10.,
    max_spin: 4.,
    response: 18.,
};
const THROW_IMPULSE: f64 = 16_000.;
const THROW_SPEED: f64 = 16.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TractorInput {
    Grab {
        target: SpatialId,
        revision: u64,
        direction: DVec3,
    },
    Aim {
        direction: DVec3,
        distance: f64,
        turn: DQuat,
    },
    Release,
    Launch {
        direction: DVec3,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grip {
    pub local_point: DVec3,
    pub distance: f64,
}

impl Grip {
    pub const REACH: f64 = 16.;
    pub const MIN_DISTANCE: f64 = 1.5;
    pub const MAX_DISTANCE: f64 = 12.;

    pub fn initial_distance(range: f64) -> f64 {
        range.clamp(Self::MIN_DISTANCE, 4.)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Lock {
    target: SpatialId,
    revision: u64,
    grip: Grip,
    direction: DVec3,
    initial: DQuat,
    turn: DQuat,
}

impl Lock {
    fn acquire(
        world: &LogicWorld,
        eye: DVec3,
        target: SpatialId,
        revision: u64,
        direction: DVec3,
    ) -> Option<Self> {
        let direction = direction.try_normalize()?;
        let entity = world.entities.get(&target)?;
        if entity.config.revision != revision || entity.simulation.rigid.as_ref()?.body.prescribed {
            return None;
        }
        let (nearest, point) = world.pick(eye, direction, Grip::REACH)?;
        let pose = entity.simulation.pose;
        if nearest != target {
            return None;
        }
        Some(Self {
            target,
            revision,
            grip: Grip {
                local_point: pose.local(eye + direction * point.distance),
                distance: Grip::initial_distance(point.distance),
            },
            direction,
            initial: pose.rotation,
            turn: DQuat::IDENTITY,
        })
    }

    fn visible(self, world: &LogicWorld, eye: DVec3, body: &Body) -> bool {
        let ray = body.pose.point(self.grip.local_point) - eye;
        let length = ray.length();
        if !(0.0..=Grip::REACH).contains(&length) || length < 1e-6 {
            return false;
        }
        let direction = ray / length;
        !world
            .entities
            .iter()
            .any(|(&id, e)| id != self.target && e.pick(eye, direction, length - 1e-6).is_some())
    }

    fn resolve<'a>(
        self,
        world: &LogicWorld,
        bodies: &'a mut [Body],
        player: Character,
    ) -> Option<&'a mut Body> {
        if world.entities.get(&self.target)?.config.revision != self.revision
            || player.support.is_some_and(|s| s.body == self.target.local)
        {
            return None;
        }
        let body = bodies.iter_mut().find(|b| b.id == self.target.local)?;
        (!body.prescribed && self.visible(world, player.eye(), body)).then_some(body)
    }
}

#[derive(Default)]
pub(in crate::logic) struct Tractor {
    active: Option<Lock>,
    inputs: Vec<TractorInput>,
}

impl Tractor {
    pub(in crate::logic) fn grip(&self, id: SpatialId, revision: u64) -> Option<Grip> {
        let lock = self.active?;
        (lock.target == id && lock.revision == revision).then_some(lock.grip)
    }

    pub(super) fn apply(&self, world: &LogicWorld, bodies: &mut [Body]) -> Option<Lock> {
        let player = world.player()?;
        let eye = player.eye();
        let mut active = self.active;
        for &input in &self.inputs {
            match input {
                TractorInput::Grab {
                    target,
                    revision,
                    direction,
                } => {
                    active = Lock::acquire(world, eye, target, revision, direction);
                }
                TractorInput::Aim {
                    direction,
                    distance,
                    turn,
                } => {
                    let Some(lock) = active.as_mut() else {
                        continue;
                    };
                    if !turn.is_normalized() || !distance.is_finite() {
                        return None;
                    }
                    lock.turn = turn.normalize();
                    lock.direction = direction.try_normalize()?;
                    lock.grip.distance = distance.clamp(Grip::MIN_DISTANCE, Grip::MAX_DISTANCE);
                }
                TractorInput::Release => active = None,
                TractorInput::Launch { direction } => {
                    let Some(body) = active
                        .take()
                        .and_then(|lock| lock.resolve(world, bodies, player))
                    else {
                        continue;
                    };
                    let Some(direction) = direction.try_normalize() else {
                        continue;
                    };
                    body.linear += direction * THROW_SPEED.min(THROW_IMPULSE / body.mass.kg);
                    body.sleeping = false;
                }
            }
        }
        let lock = active?;
        let body = lock.resolve(world, bodies, player)?;
        DRIVE.track(
            body,
            lock.grip.local_point,
            eye + lock.direction * lock.grip.distance,
            (lock.turn * lock.initial).normalize(),
            player.velocity,
            DT,
        );
        Some(lock)
    }

    pub(super) fn finish(&mut self, grip: Option<Lock>, actor: Option<Character>) {
        self.inputs.clear();
        self.active = grip.filter(|lock| {
            !actor
                .and_then(|c| c.support)
                .is_some_and(|s| s.body == lock.target.local)
        });
    }
}

impl LogicWorld {
    pub fn tractor(&mut self, input: TractorInput) {
        if self.physics.player.is_some() {
            self.physics.tractor.inputs.push(input);
        }
    }
}

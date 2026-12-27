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

    fn aim(&mut self, direction: DVec3, distance: f64, turn: DQuat) -> Option<()> {
        if !turn.is_normalized() || !distance.is_finite() {
            return None;
        }
        self.direction = direction.try_normalize()?;
        self.turn = turn.normalize();
        self.grip.distance = distance.clamp(Grip::MIN_DISTANCE, Grip::MAX_DISTANCE);
        Some(())
    }

    fn visible(self, world: &LogicWorld, eye: DVec3, body: &Body) -> bool {
        world.physics.projection.grip_visible(
            eye,
            self.target,
            body.pose.point(self.grip.local_point),
        )
    }

    fn resolve(self, world: &LogicWorld, bodies: &[Body], player: Character) -> Option<usize> {
        if world.entities.get(&self.target)?.config.revision != self.revision
            || player.support.is_some_and(|s| s.body == self.target.local)
        {
            return None;
        }
        let slot = bodies.iter().position(|b| b.id == self.target.local)?;
        let body = &bodies[slot];
        (!body.prescribed && self.visible(world, player.eye(), body)).then_some(slot)
    }
}

pub(super) struct Applied {
    lock: Lock,
    slot: usize,
    gravity: DVec3,
}

impl Applied {
    pub(super) fn restore(self, bodies: &mut [Body]) -> Lock {
        bodies[self.slot].gravity = self.gravity;
        self.lock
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

    pub(in crate::logic) fn forget(&mut self, target: SpatialId) {
        if self.active.is_some_and(|lock| lock.target == target) {
            self.active = None;
        }
    }

    pub(super) fn holds(&self, world: &LogicWorld, target: SpatialId, revision: u64) -> bool {
        let Some(mut lock) = self.active else {
            return false;
        };
        if lock.target != target || lock.revision != revision {
            return false;
        }
        // 同刻控制输入先入队，模拟在结构命令之后才消费；松手、发射或重抓均使旧锁无效。
        for &input in &self.inputs {
            let TractorInput::Aim {
                direction,
                distance,
                turn,
            } = input
            else {
                return false;
            };
            if lock.aim(direction, distance, turn).is_none() {
                return false;
            }
        }
        world
            .player()
            .zip(world.physics.projection.body(target))
            .is_some_and(|(player, body)| lock.visible(world, player.eye(), body))
    }

    pub(super) fn apply(&self, world: &LogicWorld, bodies: &mut [Body]) -> Option<Applied> {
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
                    lock.aim(direction, distance, turn)?;
                }
                TractorInput::Release => active = None,
                TractorInput::Launch { direction } => {
                    let Some(slot) = active
                        .take()
                        .and_then(|lock| lock.resolve(world, bodies, player))
                    else {
                        continue;
                    };
                    let Some(direction) = direction.try_normalize() else {
                        continue;
                    };
                    let body = &mut bodies[slot];
                    body.linear += direction * THROW_SPEED.min(THROW_IMPULSE / body.mass.kg);
                    body.sleeping = false;
                }
            }
        }
        let lock = active?;
        let slot = lock.resolve(world, bodies, player)?;
        let body = &mut bodies[slot];
        let gravity = body.gravity;
        let compensation = DRIVE.track(
            body,
            lock.grip.local_point,
            eye + lock.direction * lock.grip.distance,
            (lock.turn * lock.initial).normalize(),
            player.velocity,
            DT,
        );
        if !world.physics.rotors.connected(lock.target)
            && world
                .physics
                .small_steps
                .as_ref()
                .is_some_and(|s| s.substeps() > 1)
        {
            // 预付整刻的抗重力会在第一子步产生额外上升速度。
            body.linear -= compensation * DT;
            body.gravity += compensation;
        }
        Some(Applied {
            lock,
            slot,
            gravity,
        })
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

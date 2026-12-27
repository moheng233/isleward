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
    LockHeld,
    SetLocked {
        target: SpatialId,
        revision: u64,
        direction: DVec3,
        locked: bool,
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
pub(super) struct Hold {
    target: SpatialId,
    revision: u64,
    grip: Grip,
    direction: DVec3,
    initial: DQuat,
    turn: DQuat,
}

fn aimed_hit(
    world: &LogicWorld,
    bodies: &[Body],
    eye: DVec3,
    target: SpatialId,
    revision: u64,
    direction: DVec3,
) -> Option<(usize, DVec3, f64)> {
    if world.entities.get(&target)?.config.revision != revision {
        return None;
    }
    let direction = direction.try_normalize()?;
    let slot = bodies.binary_search_by_key(&target.local, |b| b.id).ok()?;
    let (nearest, hit) = world.pick(eye, direction, Grip::REACH)?;
    (nearest == target).then_some((slot, direction, hit.distance))
}

impl Hold {
    fn acquire(
        world: &LogicWorld,
        bodies: &[Body],
        eye: DVec3,
        target: SpatialId,
        revision: u64,
        direction: DVec3,
    ) -> Option<Self> {
        let (slot, direction, distance) =
            aimed_hit(world, bodies, eye, target, revision, direction)?;
        if bodies[slot].prescribed {
            return None;
        }
        let pose = bodies[slot].pose;
        Some(Self {
            target,
            revision,
            grip: Grip {
                local_point: pose.local(eye + direction * distance),
                distance: Grip::initial_distance(distance),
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
        let slot = bodies
            .binary_search_by_key(&self.target.local, |b| b.id)
            .ok()?;
        let body = &bodies[slot];
        (!body.prescribed && self.visible(world, player.eye(), body)).then_some(slot)
    }
}

pub(super) struct Applied {
    hold: Hold,
    pub(super) slot: usize,
    gravity: DVec3,
}

impl Applied {
    pub(super) fn restore(self, bodies: &mut [Body]) -> Hold {
        bodies[self.slot].gravity = self.gravity;
        self.hold
    }
}

#[derive(Default)]
pub(in crate::logic) struct Tractor {
    active: Option<Hold>,
    inputs: Vec<TractorInput>,
}

#[derive(Default)]
pub(super) struct Actions {
    active: Option<Hold>,
    launches: Vec<(usize, DVec3)>,
    pub(super) lock_changed: bool,
}

impl Tractor {
    pub(in crate::logic) fn grip(&self, id: SpatialId, revision: u64) -> Option<Grip> {
        let hold = self.active?;
        (hold.target == id && hold.revision == revision).then_some(hold.grip)
    }

    pub(in crate::logic) fn forget(&mut self, target: SpatialId) {
        if self.active.is_some_and(|hold| hold.target == target) {
            self.active = None;
        }
    }

    pub(super) fn holds(&self, world: &LogicWorld, target: SpatialId, revision: u64) -> bool {
        let Some(mut hold) = self.active else {
            return false;
        };
        if hold.target != target || hold.revision != revision {
            return false;
        }
        // 结构命令先于本刻牵引结算，只有瞄准输入保留原抓点。
        for &input in &self.inputs {
            let TractorInput::Aim {
                direction,
                distance,
                turn,
            } = input
            else {
                return false;
            };
            if hold.aim(direction, distance, turn).is_none() {
                return false;
            }
        }
        world
            .player()
            .zip(world.physics.projection.body(target))
            .is_some_and(|(player, body)| hold.visible(world, player.eye(), body))
    }

    pub(super) fn resolve(&self, world: &LogicWorld, bodies: &mut [Body]) -> Actions {
        let Some(player) = world.player() else {
            return Actions::default();
        };
        let eye = player.eye();
        let mut actions = Actions {
            active: self.active,
            ..Actions::default()
        };
        for &input in &self.inputs {
            match input {
                TractorInput::Grab {
                    target,
                    revision,
                    direction,
                } => {
                    actions.active = Hold::acquire(world, bodies, eye, target, revision, direction);
                }
                TractorInput::Aim {
                    direction,
                    distance,
                    turn,
                } => {
                    let Some(hold) = actions.active.as_mut() else {
                        continue;
                    };
                    if hold.aim(direction, distance, turn).is_none() {
                        actions.active = None;
                    }
                }
                TractorInput::Release => actions.active = None,
                TractorInput::Launch { direction } => {
                    let Some(slot) = actions
                        .active
                        .take()
                        .and_then(|hold| hold.resolve(world, bodies, player))
                    else {
                        continue;
                    };
                    let Some(direction) = direction.try_normalize() else {
                        continue;
                    };
                    actions.launches.push((slot, direction));
                }
                TractorInput::LockHeld => {
                    if let Some(hold) = actions.active.take()
                        && let Some(slot) = hold.resolve(world, bodies, player)
                    {
                        actions.set_locked(world, bodies, hold.target, slot, true);
                    }
                }
                TractorInput::SetLocked {
                    target,
                    revision,
                    direction,
                    locked,
                } => {
                    if let Some((slot, ..)) =
                        aimed_hit(world, bodies, eye, target, revision, direction)
                    {
                        actions.set_locked(world, bodies, target, slot, locked);
                    }
                }
            }
        }
        actions
    }

    pub(super) fn finish(&mut self, grip: Option<Hold>, actor: Option<Character>) {
        self.inputs.clear();
        self.active = grip.filter(|hold| {
            !actor
                .and_then(|c| c.support)
                .is_some_and(|s| s.body == hold.target.local)
        });
    }
}

impl Actions {
    fn set_locked(
        &mut self,
        world: &LogicWorld,
        bodies: &mut [Body],
        target: SpatialId,
        slot: usize,
        locked: bool,
    ) {
        let body = &mut bodies[slot];
        if body.prescribed == locked
            || world
                .snapshot(target)
                .is_none_or(|s| s.check_position_lock().is_err())
        {
            return;
        }
        if self.active.is_some_and(|hold| hold.target == target) {
            self.active = None;
        }
        self.launches.retain(|&(i, _)| i != slot);
        body.prescribed = locked;
        body.sleeping = false;
        body.linear = DVec3::ZERO;
        body.angular = DVec3::ZERO;
        if world.physics.rotors.axes.is_empty() {
            body.gravity = if locked {
                DVec3::ZERO
            } else {
                world.gravity(body.center())
            };
        }
        self.lock_changed = true;
    }

    pub(super) fn apply(self, world: &LogicWorld, bodies: &mut [Body]) -> Option<Applied> {
        // 基座固定方式改变时先重建机构，再施加本刻的外力，避免覆盖对转盘的推射。
        for (slot, direction) in self.launches {
            let body = &mut bodies[slot];
            body.linear += direction * THROW_SPEED.min(THROW_IMPULSE / body.mass.kg);
            body.sleeping = false;
        }
        let hold = self.active?;
        let player = world.player()?;
        let slot = hold.resolve(world, bodies, player)?;
        let body = &mut bodies[slot];
        let gravity = body.gravity;
        let compensation = DRIVE.track(
            body,
            hold.grip.local_point,
            player.eye() + hold.direction * hold.grip.distance,
            (hold.turn * hold.initial).normalize(),
            player.velocity,
            DT,
        );
        if !world.physics.rotors.connected(hold.target) && world.physics.small_steps.substeps() > 1
        {
            // 预付整刻的抗重力会在第一子步产生额外上升速度。
            body.linear -= compensation * DT;
            body.gravity += compensation;
        }
        Some(Applied {
            hold,
            slot,
            gravity,
        })
    }
}

impl LogicWorld {
    pub fn tractor(&mut self, input: TractorInput) {
        if self.physics.player.is_some() {
            self.physics.tractor.inputs.push(input);
        }
    }
}

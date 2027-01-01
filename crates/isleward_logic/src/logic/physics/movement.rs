use super::*;
use isleward_physics::{character::Drive, solver::articulation::PointResponse};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod coyote;

const DOUBLE_TAP: u64 = 15;
const JUMP_BUFFER: u64 = 6;
const COYOTE: u64 = 5;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Base {
    id: SpatialId,
    revision: u64,
}

#[derive(Default)]
pub(super) struct Movement {
    tap: Option<u64>,
    buffered: Option<u64>,
    ignore_hold: bool,
    footing: Option<Base>,
    grace: Option<(Base, u64)>,
}

impl Movement {
    fn toggle(&mut self, tick: u64, pressed: bool) -> bool {
        if !pressed {
            return false;
        }
        if self.tap.is_some_and(|at| tick - at <= DOUBLE_TAP) {
            *self = Self {
                ignore_hold: true,
                ..Self::default()
            };
            return true;
        }
        self.tap = Some(tick);
        false
    }
}

impl LogicWorld {
    pub fn control(&mut self, mut input: Control) {
        self.physics.release_stick();
        input.jump |= self.physics.input.movement.jump;
        self.physics.input = WorkshopControl {
            movement: input,
            ..WorkshopControl::default()
        };
    }

    pub fn workshop_control(&mut self, mut input: WorkshopControl) {
        self.physics.release_stick();
        self.physics.workshop.get_or_insert_default();
        input.movement.jump |= self.physics.input.movement.jump;
        self.physics.input = input;
    }

    pub fn release_workshop_control(&mut self) {
        self.physics.release_stick();
        self.physics.input = WorkshopControl::default();
        if let Some(motion) = self.physics.workshop.as_mut() {
            *motion = Movement::default();
        }
    }

    pub(super) fn move_player(
        &mut self,
        player: &mut Character,
        bodies: &mut [TreeBody],
        response: impl FnOnce(
            &rotor::Shafts,
            &rotor::Rotors,
            SpatialId,
            DVec3,
            DVec3,
            &[TreeBody],
        ) -> Result<Option<PointResponse>, String>,
    ) -> Result<Walk, String> {
        let tick = self.next_tick;
        let gravity = self.gravity(player.feet);
        let scope = self.ids.scope();
        let response = |staged: &[TreeBody], local, point, axis| {
            response(
                &self.physics.shafts,
                &self.physics.rotors,
                SpatialId { scope, local },
                point,
                axis,
                staged,
            )
        };
        let mut input = self.physics.input;
        let mut control = input.movement;
        let Some(motion) = self.physics.workshop.as_mut() else {
            player.move_indexed(
                &mut self.physics.broad,
                bodies,
                Drive::new(control, DT),
                gravity,
                response,
            )?;
            return Ok(Walk::Other);
        };
        let toggle = motion.toggle(tick, control.jump);
        let blocked = toggle && player.flying() && self.physics.projection.overlaps_player(player);
        if player.flying() != toggle || blocked {
            input.jump_held |= control.jump && !toggle;
            player.fly(input, blocked)?;
            return Ok(Walk::Other);
        }
        if !input.jump_held || (control.jump && !toggle) {
            motion.ignore_hold = false;
        }
        let pressed = control.jump && !toggle;
        if pressed {
            motion.buffered = Some(tick);
        }
        let late_jump = pressed
            && motion.grace.is_some_and(|(base, at)| {
                tick - at <= COYOTE
                    && self
                        .entities
                        .get(&base.id)
                        .is_some_and(|e| e.config.revision == base.revision)
            });
        control.jump = (input.jump_held && !motion.ignore_hold)
            || motion.buffered.is_some_and(|at| tick - at <= JUMP_BUFFER);
        let walk = player.move_indexed(
            &mut self.physics.broad,
            bodies,
            Drive::workshop(control, late_jump),
            gravity,
            response,
        )?;
        if walk == Walk::Jumped {
            motion.buffered = None;
            motion.grace = None;
        }
        Ok(walk)
    }

    pub(super) fn record_footing(&mut self, player: &Character, walk: Walk, bodies: &[TreeBody]) {
        let Some(motion) = self.physics.workshop.as_mut() else {
            return;
        };
        let base = |local| {
            let id = SpatialId {
                scope: self.ids.scope(),
                local,
            };
            self.entities.get(&id).map(|entity| Base {
                id,
                revision: entity.config.revision,
            })
        };
        let previous = motion.footing.take();
        if let Some(support) = player.support {
            motion.footing = base(support.body);
            motion.grace = None;
            return;
        }
        // 结构换版、失去承载、撞飞和主动起跳均不是主动走出边缘。
        if let Some(source) = player
            .departed_edge(walk, &self.physics.broad, bodies)
            .and_then(base)
            && previous == Some(source)
        {
            motion.grace = Some((source, self.next_tick));
        }
    }
}

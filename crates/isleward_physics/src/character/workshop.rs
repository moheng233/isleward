use super::*;
use crate::DT;
use crate::geometry::{boundary::View, patch::continuous_footing};

const WORKSHOP_JUMP_SPEED: f64 = 4.7;
const WORKSHOP_AIR_FORCE: f64 = 0.3;
const BLOCKED_NOTICE: u8 = 90;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorkshopControl {
    pub movement: Control,
    pub jump_held: bool,
    pub descend: bool,
}

impl WorkshopControl {
    pub const FLY_SPEED: f64 = 3.5;
    pub const FAST_FLY_SPEED: f64 = 10.;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Walk {
    Jumped,
    Striding {
        body: u64,
        free_velocity: DVec3,
        pressure: Option<StridePressure>,
    },
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Flight {
    blocked: u8,
}

impl Drive {
    pub fn workshop(control: Control, late_jump: bool) -> Self {
        Self {
            control,
            dt: DT,
            jump_speed: WORKSHOP_JUMP_SPEED,
            air_force_fraction: WORKSHOP_AIR_FORCE,
            late_jump,
        }
    }
}

impl Character {
    pub fn flying(&self) -> bool {
        self.flight.is_some()
    }

    pub fn flight_blocked(&self) -> bool {
        self.flight.is_some_and(|f| f.blocked != 0)
    }

    pub fn fly(&mut self, input: WorkshopControl, blocked: bool) -> Result<(), String> {
        self.validate()?;
        if !input.movement.direction.is_finite() {
            return Err("invalid flight direction".into());
        }
        let vertical = f64::from(input.jump_held) - f64::from(input.descend);
        let direction = input
            .movement
            .direction
            .with_z(vertical)
            .clamp_length_max(1.);
        let speed = if input.movement.run {
            WorkshopControl::FAST_FLY_SPEED
        } else {
            WorkshopControl::FLY_SPEED
        };
        let notice = self.flight.map_or(0, |f| f.blocked.saturating_sub(1));
        self.flight = Some(Flight {
            blocked: if blocked { BLOCKED_NOTICE } else { notice },
        });
        self.support = None;
        self.support_load = 0.;
        self.stride = Stride::Idle;
        self.takeoff_velocity = DVec3::ZERO;
        self.velocity = direction * speed;
        self.feet += self.velocity * DT;
        self.validate()
    }

    pub fn workshop_walk(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [BodyOf<impl BodyGeometry>],
        control: Control,
        late_jump: bool,
        gravity: DVec3,
    ) -> Result<Walk, String> {
        self.move_indexed(
            broad,
            bodies,
            Drive::workshop(control, late_jump),
            gravity,
            |_, _, _, _| Ok(None),
        )
    }

    pub fn departed_edge(
        &self,
        walk: Walk,
        broad: &BroadPhase,
        bodies: &[BodyOf<impl BodyGeometry>],
    ) -> Option<u64> {
        let Walk::Striding {
            body,
            free_velocity,
            pressure,
        } = walk
        else {
            return None;
        };
        if self.support.is_some()
            || matches!(self.stride, Stride::Crossing { .. })
            || self.velocity.distance_squared(free_velocity) > DRIVE_DELTA_MPS_SQ
            || (self.velocity - self.takeoff_velocity)
                .truncate()
                .length_squared()
                > RUN_SPEED.powi(2) + CLOSING_MPS
        {
            return None;
        }
        // 与平台共同下落也会失去承载，只有脚下实际离开可行走表面才算走出边缘。
        let i = bodies.iter().position(|b| b.id == body)?;
        let base = &bodies[i];
        let bounds = capsule(self.feet, base.pose, CONTACT_MARGIN);
        let underfoot = broad.local(i).any(bounds, |ci| {
            surface_contact(self.feet, base.pose, broad.local(i), ci, CONTACT_MARGIN)
                .is_some_and(|hit| hit.normal.z >= WALKABLE)
        });
        if underfoot {
            return None;
        }
        if let Some(load) = pressure {
            #[cfg(test)]
            departure_tests::check_path();
            if !continuous_footing(&View::Tree(broad.local(i)), load.path, load.normal) {
                return None;
            }
        }
        Some(body)
    }

    pub(super) fn landing_velocity(
        &self,
        broad: &BroadPhase,
        bodies: &[BodyOf<impl BodyGeometry>],
    ) -> DVec3 {
        let mut velocity = DVec3::ZERO;
        let mut best = None;
        broad.any(capsule(self.feet, Pose::IDENTITY, CONTACT_MARGIN), |i| {
            let body = &bodies[i];
            let bounds = capsule(self.feet, body.pose, CONTACT_MARGIN);
            broad.local(i).any(bounds, |ci| {
                let hit = surface_contact(self.feet, body.pose, broad.local(i), ci, CONTACT_MARGIN);
                if let Some(hit) = hit
                    && hit.normal.z >= WALKABLE
                    && best.is_none_or(|id| (body.id, ci) < id)
                {
                    velocity = body.velocity_at(hit.point);
                    best = Some((body.id, ci));
                }
                false
            });
            false
        });
        velocity
    }
}

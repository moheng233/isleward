use crate::BodyOf;
use glam::{DQuat, DVec3};

#[derive(Clone, Copy)]
pub struct Drive {
    pub max_force: f64,
    pub max_torque: f64,
    pub max_speed: f64,
    pub max_spin: f64,
    pub response: f64,
}

impl Drive {
    pub fn track<G>(
        self,
        body: &mut BodyOf<G>,
        local_point: DVec3,
        goal: DVec3,
        orientation: DQuat,
        carrier_velocity: DVec3,
        dt: f64,
    ) -> DVec3 {
        if body.prescribed {
            return DVec3::ZERO;
        }
        let frame = body.pose.rotation;
        let delta = orientation * frame.conjugate();
        let shortest = if delta.w < 0. { -delta } else { delta };
        // 与求解器先改速再积分的顺序一致：未饱和时两个离散极点都为 decay。
        let decay = (-self.response * dt).exp();
        let gain = 1. - decay * decay;
        let rate = (1. - decay) / (dt * (1. + decay));
        let spin = (shortest.to_scaled_axis() * rate).clamp_length_max(self.max_spin);
        let dw = frame.conjugate() * ((spin - body.angular) * gain);
        let impulse = (body.mass.inertia * dw).clamp_length_max(self.max_torque * dt);
        body.angular += frame * (body.mass.inertia.inverse() * impulse);

        // 抓点偏离质心时，用本刻的转动位移补偿抓点，不绕网格原点公转。
        let point = body.pose.point(local_point);
        let rotation_shift = body.project(DVec3::ZERO, dt).point(local_point) - point;
        let speed = ((goal - point) * rate - rotation_shift / dt).clamp_length_max(self.max_speed);
        let dv = (carrier_velocity + speed - body.linear) * gain - body.gravity * dt;
        let limit = self.max_force * dt / body.mass.kg;
        let scale = if dv.length_squared() > limit * limit {
            limit / dv.length()
        } else {
            1.
        };
        body.linear += dv * scale;
        body.sleeping = false;
        // 跟踪和抗重力共用一个力限，子步只能分摊实际施加的补偿。
        -body.gravity * scale
    }
}

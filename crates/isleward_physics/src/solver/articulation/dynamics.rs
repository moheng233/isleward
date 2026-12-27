use super::{
    Articulation, Command, DMat3, DT, DVec3, Error, Frame, Motion, SOLVER_DELTA_MPS,
    SOLVER_ITERATIONS, System, impact::Row, positive_work,
};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, SQRT_2};

pub(super) type Matrix = Vec<Vec<f64>>;

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn apply(matrix: &Matrix, v: &[f64]) -> Vec<f64> {
    matrix.iter().map(|row| dot(row, v)).collect()
}

pub(super) fn energy(m: &Matrix, rates: &[f64]) -> f64 {
    0.5 * dot(rates, &apply(m, rates))
}

// 关节坐标只含独立自由度。非正定或退化输入不能靠对角正则化改写载荷。
pub(super) fn cholesky(mut m: Matrix) -> Result<Matrix, Error> {
    for i in 0..m.len() {
        for j in 0..=i {
            let r = m[i][j] - dot(&m[i][..j], &m[j][..j]);
            m[i][j] = if i == j { r.sqrt() } else { r / m[j][j] };
        }
        if !m[i][i].is_finite() || m[i][i] <= 0. {
            return Err(Error::UnsafeStep);
        }
    }
    Ok(m)
}

pub(super) fn solve(l: &Matrix, mut b: Vec<f64>) -> Vec<f64> {
    for i in 0..b.len() {
        b[i] = (b[i] - dot(&l[i][..i], &b[..i])) / l[i][i];
    }
    for i in (0..b.len()).rev() {
        b[i] /= l[i][i];
        for j in 0..i {
            b[j] -= l[i][j] * b[i];
        }
    }
    b
}

pub(super) fn inverse(m: Matrix) -> Result<Matrix, Error> {
    let l = cholesky(m)?;
    let n = l.len();
    Ok((0..n)
        .map(|i| {
            let mut row = vec![0.; n];
            row[i] = 1.;
            solve(&l, row)
        })
        .collect())
}

#[derive(Clone, Copy)]
pub(super) struct MotorResult {
    pub impulse: f64,
    pub consumed: f64,
    pub loss: f64,
    pub braking: f64,
}

#[derive(Clone)]
pub(super) struct DriveStep {
    pub rates: Vec<f64>,
    pub motors: Vec<MotorResult>,
}

impl MotorResult {
    fn at_speed(self, initial: f64, end: f64) -> Self {
        let a = self.impulse * initial;
        let b = self.impulse * end;
        Self {
            consumed: self.loss + positive_work(a, b),
            braking: positive_work(-a, -b),
            ..self
        }
    }
}

impl Articulation {
    pub(super) fn mass(&self, frame: &Frame) -> Matrix {
        let n = self.nodes.len();
        let mut matrix = vec![vec![0.; n]; n];
        for (k, node) in self.nodes.iter().enumerate() {
            let pose = frame.poses[k + 1];
            let m = node.joint.link.mass;
            let p = pose.point(m.center);
            let r = DMat3::from_quat(pose.rotation);
            let inertia = r * m.inertia * r.transpose();
            for (index, &i) in node.path.iter().enumerate() {
                let momentum = frame.axes[i].cross(p - frame.pivots[i]) * m.kg;
                let angular = inertia * frame.axes[i];
                for &j in &node.path[..=index] {
                    let arm = p - frame.pivots[j];
                    matrix[i][j] += frame.axes[j].dot(angular + arm.cross(momentum));
                    matrix[j][i] = matrix[i][j];
                }
            }
        }
        matrix
    }
}

impl System<'_> {
    pub(super) fn mass(&self, frame: &Frame) -> Matrix {
        match &self.carrier {
            None => self.rig.mass(frame),
            Some(c) => c.metric(self.rig, frame).reduced,
        }
    }

    pub(super) fn drive(
        &self,
        commands: &[Command],
        frame: &Frame,
        initial: &[f64],
        gravity: DVec3,
        held: &[bool],
    ) -> Result<DriveStep, Error> {
        let n = self.rig.nodes.len();
        let mass = self.mass(frame);
        let inv = inverse(mass.clone())?;
        let mut external = vec![0.; n];
        for (k, node) in self.rig.nodes.iter().enumerate() {
            let m = node.joint.link.mass;
            let p = frame.poses[k + 1].point(m.center);
            let j = m.kg * DT * gravity;
            for &i in &node.path {
                external[i] += frame.axes[i].dot((p - frame.pivots[i]).cross(j));
            }
        }
        let free: Vec<_> = inv
            .iter()
            .zip(initial)
            .map(|(r, w)| w + dot(r, &external))
            .collect();
        if !energy(&mass, initial).is_finite() || !energy(&mass, &free).is_finite() {
            return Err(Error::Input);
        }
        let desired: Vec<_> = commands
            .iter()
            .zip(&free)
            .map(|(c, v)| c.drive.target_speed - v)
            .collect();
        let mut impulses = apply(&mass, &desired);
        let mut motors = Vec::with_capacity(n);
        let speed = |i: usize, j: &[f64]| free[i] + dot(&inv[i], j);
        let cost = |i: usize, j: f64, w: f64| {
            let loss = self.rig.nodes[i].joint.motor.loss_w_per_nm2 * j.powi(2) / DT;
            MotorResult {
                impulse: j,
                loss,
                consumed: 0.,
                braking: 0.,
            }
            .at_speed(initial[i], if held[i] { 0. } else { w })
        };
        let max = |i: usize| self.rig.nodes[i].joint.motor.max_torque * DT;
        for (i, j) in impulses.iter_mut().enumerate() {
            *j = if commands[i].drive.available_j == 0. {
                0.
            } else {
                j.clamp(-max(i), max(i))
            };
        }
        // 同一响应矩阵内回代未限幅的轴。失电只撤掉驱动，不会锁住关节。
        for _ in 0..SOLVER_ITERATIONS {
            let mut change: f64 = 0.;
            for i in 0..n {
                let response = inv[i][i];
                let other = free[i]
                    + inv[i]
                        .iter()
                        .zip(&impulses)
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, (x, y))| x * y)
                        .sum::<f64>();
                let input = commands[i].drive;
                let mut j = ((input.target_speed - other) / response).clamp(-max(i), max(i));
                if input.available_j == 0. {
                    j = 0.;
                }
                // 试算必须与最终核销按同一顺序求和，临界电量下不能先合并其他轴的响应。
                let previous = impulses[i];
                impulses[i] = j;
                if cost(i, j, speed(i, &impulses)).consumed > input.available_j {
                    let mut low = 0.;
                    let mut high = j;
                    loop {
                        let mid = (low + high) * 0.5;
                        if mid == low || mid == high {
                            break;
                        }
                        impulses[i] = mid;
                        if cost(i, mid, speed(i, &impulses)).consumed <= input.available_j {
                            low = mid;
                        } else {
                            high = mid;
                        }
                    }
                    j = low;
                }
                change = change.max(response * (j - previous).abs());
                impulses[i] = j;
            }
            if change > SOLVER_DELTA_MPS {
                continue;
            }
            let rates: Vec<_> = (0..n).map(|i| speed(i, &impulses)).collect();
            motors.clear();
            for i in 0..n {
                motors.push(cost(i, impulses[i], rates[i]));
            }
            if !energy(&mass, &rates).is_finite()
                || motors
                    .iter()
                    .any(|m| !m.consumed.is_finite() || !m.braking.is_finite())
            {
                return Err(Error::UnsafeStep);
            }
            if motors
                .iter()
                .zip(commands)
                .all(|(m, c)| m.consumed <= c.drive.available_j)
            {
                return Ok(DriveStep { rates, motors });
            }
        }
        Err(Error::UnsafeStep)
    }

    // 起始即承压时，接触与驱动同时施加，按确认后的轴速核销功和耗散。
    pub(super) fn stalled_cost(
        &self,
        frame: &Frame,
        commands: &[Command],
        initial: &[f64],
        drive: &mut DriveStep,
        end: &[f64],
    ) -> Option<f64> {
        let mut work = 0.;
        let m = self.mass(frame);
        for (i, cmd) in commands.iter().enumerate() {
            let motor = drive.motors[i].at_speed(initial[i], end[i]);
            if !(motor.consumed.is_finite()
                && motor.braking.is_finite()
                && motor.consumed <= cmd.drive.available_j)
            {
                return None;
            }
            drive.motors[i] = motor;
            let reaction = m[i]
                .iter()
                .zip(end.iter().zip(&drive.rates))
                .map(|(&k, (&a, &b))| k * (b - a))
                .sum::<f64>();
            work += 0.5 * reaction * (initial[i] + end[i]);
        }
        if !work.is_finite() || work < -64. * f64::EPSILON * energy(&m, &drive.rates) {
            return None;
        }
        Some(work.max(0.))
    }

    fn mixed_energy(&self, angles: &[f64], a: &[f64], b: &[f64], spin: [DVec3; 2]) -> f64 {
        let frame = self.rig.frame(angles);
        let mut sum = 0.;
        let mut pa = DVec3::ZERO;
        let mut pb = DVec3::ZERO;
        for (i, node) in self.rig.nodes.iter().enumerate() {
            let pose = frame.poses[i + 1];
            let m = node.joint.link.mass;
            let center = pose.point(m.center);
            let (mut va, mut wa) = frame.velocity(&node.path, center, a);
            let (mut vb, mut wb) = frame.velocity(&node.path, center, b);
            if let Some(c) = &self.carrier {
                let arm = center - c.hull.center;
                va += spin[0].cross(arm);
                vb += spin[1].cross(arm);
                wa += spin[0];
                wb += spin[1];
                pa += m.kg * va;
                pb += m.kg * vb;
            }
            let inv = DMat3::from_quat(pose.rotation).transpose();
            sum += m.kg * va.dot(vb) + (inv * wa).dot(m.inertia * (inv * wb));
        }
        if let Some(c) = &self.carrier {
            sum += spin[0].dot(c.hull.inertia * spin[1]) - pa.dot(pb) / c.kg;
        }
        0.5 * sum
    }

    // 固定其余轴时，v₀ᵀ M(q) v₁ / 2 对单个轴至多含二次谐波。用奇部取割线，避免小转角下两次大动能相减。
    fn gradient(
        &self,
        start: &Motion,
        angles: &[f64],
        rates: &[f64],
        spin: [DVec3; 2],
    ) -> Vec<f64> {
        let sinc = |x: f64| if x == 0. { 1. } else { x.sin() / x };
        let mut at = start.angles.clone();
        let mut gradient = vec![0.; at.len()];
        for (i, node) in self.rig.nodes.iter().enumerate() {
            if node.parent != 0 || self.carrier.is_some() {
                let half = (angles[i] - at[i]) * 0.5;
                let mid = at[i] + half;
                let mut sample = |offset| {
                    at[i] = mid + offset;
                    self.mixed_energy(&at, &start.rates, rates, spin)
                };
                let first = (sample(FRAC_PI_2) - sample(-FRAC_PI_2)) * 0.5;
                let second = sample(FRAC_PI_4) - sample(-FRAC_PI_4) - SQRT_2 * first;
                gradient[i] = first * sinc(half) + second * sinc(2. * half);
            }
            at[i] = angles[i];
        }
        gradient
    }

    // p₁−p₀ = h ∇(v₀ᵀ M v₁/2)，角位移取首末速度的均值。逐轴割线之和恰好抵消惯量变化。
    pub(super) fn drift(
        &self,
        start: &Motion,
        dt: f64,
        anchors: &[Row],
    ) -> Option<(Motion, Vec<Row>)> {
        let start_frame = self.rig.frame(&start.angles);
        let carrier = self
            .carrier
            .as_ref()
            .map(|c| (c, c.metric(self.rig, &start_frame)));
        let (initial, omega, energy_before) = if let Some((c, m)) = &carrier {
            let w = m.omega(c.spin, &start.rates);
            (
                Vec::new(),
                w,
                self.mixed_energy(&start.angles, &start.rates, &start.rates, [w; 2]),
            )
        } else {
            let m = self.rig.mass(&start_frame);
            (
                apply(&m, &start.rates),
                DVec3::ZERO,
                energy(&m, &start.rates),
            )
        };
        let mut rates = start.rates.clone();
        for _ in 0..32 {
            let angles: Vec<_> = start
                .angles
                .iter()
                .zip(&start.rates)
                .zip(&rates)
                .map(|((q, v), w)| q + 0.5 * dt * (v + w))
                .collect();
            let frame = self.rig.frame(&angles);
            let (next, next_omega, rhs) = if let Some((c, metric)) = &carrier {
                let m = c.metric(self.rig, &frame);
                let w = m.omega(c.spin, &rates);
                let gradient = self.gradient(start, &angles, &rates, [omega, w]);
                let shift =
                    m.momentum_shift(metric, self.rig, &start_frame, &frame, &start.rates, omega);
                (
                    m.reduced,
                    w,
                    gradient
                        .iter()
                        .zip(shift)
                        .map(|(g, p)| dt * g - p)
                        .collect(),
                )
            } else {
                let gradient = self.gradient(start, &angles, &rates, [DVec3::ZERO; 2]);
                (
                    self.rig.mass(&frame),
                    DVec3::ZERO,
                    initial
                        .iter()
                        .zip(gradient)
                        .map(|(p, g)| p + dt * g)
                        .collect(),
                )
            };
            let mut corrected = solve(&cholesky(next.clone()).ok()?, rhs);
            if carrier.is_some() {
                for (v, w) in corrected.iter_mut().zip(&start.rates) {
                    *v += w;
                }
            }
            let supporting = Self::support(anchors, &next, &mut corrected).ok()?;
            if corrected
                .iter()
                .zip(&rates)
                .all(|(a, b)| (a - b).abs() <= 32. * f64::EPSILON * (1. + b.abs()))
            {
                let last = if carrier.is_some() {
                    self.mixed_energy(&angles, &rates, &rates, [next_omega; 2])
                } else {
                    energy(&next, &rates)
                };
                if (last - energy_before).abs() <= 128. * f64::EPSILON * (1. + energy_before) {
                    return Some((Motion { angles, rates }, supporting));
                }
            }
            rates = corrected;
        }
        None
    }
}

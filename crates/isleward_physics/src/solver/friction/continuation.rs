use super::{
    Coupling, DMat3, DVec3, FRICTION, Impulse, Point, Rows, SOLVER_DELTA_MPS, apply, eliminate,
    linearize, outer, project, score,
};

pub(super) const STALLED_STEPS: usize = 8;
const MAX_BACKTRACKS: usize = 22;

#[derive(Clone, Copy)]
enum Start {
    Residual,
    Geometric,
    SupportEdge,
    Release,
}

pub(super) struct Path {
    load: Vec<DVec3>,
    epsilon: f64,
    response: f64,
    sticking: Rows,
    released: Rows,
    steps: usize,
    start: Start,
    map: Option<super::normal_map::Path>,
}

// 近共线承压点可能要转移大冲量才能消除微小开离。沿最长跨度保留压力一阶矩，
// 以压力中心法向速度最低的边作为试算初值，不删去原方程中的任何点。
fn transfer(points: &[Point], active: &[usize], load: &mut [DVec3]) -> Rows {
    let arm = |k: usize| points[k].arms[0].1;
    let mut axis = DVec3::ZERO;
    for (l, &i) in active.iter().enumerate() {
        for &j in &active[l + 1..] {
            let d = arm(i) - arm(j);
            if d.length_squared() > axis.length_squared() {
                axis = d;
            }
        }
    }
    let mut total = 0.;
    let mut moment = 0.;
    for &k in active {
        let p = &points[k];
        let w = p.load.dot(p.n);
        total += w;
        moment += w * axis.dot(arm(k));
    }
    let mut cost = f64::INFINITY;
    let mut edge = None;
    for (l, &i) in active.iter().enumerate() {
        let x = &points[i];
        for &j in &active[l + 1..] {
            let span = axis.dot(arm(j) - arm(i));
            if span == 0. {
                continue;
            }
            let fraction = (moment / total - axis.dot(arm(i))) / span;
            if !(0. ..=1.).contains(&fraction) {
                continue;
            }
            let v = x.velocity.lerp(points[j].velocity, fraction).dot(x.n);
            if v < cost {
                cost = v;
                edge = Some((i, j, span));
            }
        }
    }
    let Some((i, j, span)) = edge else {
        return 0;
    };
    let x = &points[i];
    let y = &points[j];
    let mut released = 0;
    for &k in active {
        if k == i || k == j {
            continue;
        }
        let fraction = axis.dot(arm(k) - arm(i)) / span;
        let gap = (points[k].velocity - x.velocity.lerp(y.velocity, fraction)).dot(x.n);
        if gap <= SOLVER_DELTA_MPS {
            continue;
        }
        released |= 1 << k;
        load[i] += points[k].load * (1. - fraction);
        load[j] += points[k].load * fraction;
        load[k] = DVec3::ZERO;
    }
    released
}

pub(super) fn unload(points: &[Point], load: &mut [DVec3]) -> Rows {
    let mut selected = 0;
    let mut visited: Rows = 0;
    let mut active = Vec::new();
    for (i, p) in points.iter().enumerate() {
        if visited & (1 << i) != 0 {
            continue;
        }
        active.clear();
        let mut departing = false;
        for (k, q) in points.iter().enumerate().skip(i) {
            if q.arms[0].0 != p.arms[0].0 || q.arms[1].0 != p.arms[1].0 || q.n != p.n {
                continue;
            }
            visited |= 1 << k;
            if q.load.dot(q.n) > 0. {
                active.push(k);
            } else if q.velocity.dot(q.n) > SOLVER_DELTA_MPS {
                departing = true;
            }
        }
        if departing && active.len() >= 3 {
            selected |= transfer(points, &active, load);
        }
    }
    selected
}

fn separating_slide(points: &[Point]) -> Rows {
    let on_rim = points.iter().all(|p| {
        let pressure = p.load.dot(p.n);
        (p.load - p.n * pressure).length() >= FRICTION * pressure * (1. - f64::EPSILON.sqrt())
    });
    if !on_rim {
        return 0;
    }
    points
        .iter()
        .enumerate()
        .filter(|(_, p)| p.load.dot(p.n) > 0. && p.velocity.dot(p.n) > SOLVER_DELTA_MPS)
        .max_by(|(_, a), (_, b)| a.velocity.dot(a.n).total_cmp(&b.velocity.dot(b.n)))
        .map_or(0, |(i, _)| 1 << i)
}

// 用同一速度尺度平滑法向正部和切向圆盘边界。epsilon 归零后恢复单边接触与库仑摩擦。
#[inline(always)]
pub(super) fn smooth(y: DVec3, n: DVec3, epsilon: f64) -> (DVec3, DMat3) {
    if epsilon == 0. {
        let (p, d) = project(y, n);
        return (p.vector(n), d);
    }
    let normal = y.dot(n);
    let t = y - normal * n;
    let h = (normal * normal + epsilon * epsilon).sqrt();
    let j = (normal + h) * 0.5;
    let dj = j / h;
    let length = t.length();
    let r = FRICTION * j;
    let q = ((r - length) * (r - length) + epsilon * epsilon).sqrt();
    let den = (length + r + q) * 0.5;
    let a = r / den;
    let dr = (1. - a * 0.5 * (1. + (r - length) / q)) / den;
    let dl = -a * 0.5 * (1. + (length - r) / q) / den;
    let d = DMat3::IDENTITY * a
        + outer(n * (dj - a) + t * (dr * FRICTION * dj), n)
        + outer(t * dl, t.normalize_or_zero());
    (n * j + t * a, d)
}

impl Path {
    pub(super) fn new(points: &[Point]) -> Self {
        let scale = points
            .iter()
            .map(|p| p.load.length() * p.response + p.rhs.length())
            .fold(0., f64::max);
        let error = points.iter().map(|p| p.rhs.length()).fold(0., f64::max);
        Self {
            load: points.iter().map(|p| p.load).collect(),
            epsilon: error,
            response: (error / scale).max(f64::EPSILON.sqrt()),
            sticking: 0,
            released: 0,
            steps: 0,
            start: Start::Residual,
            map: None,
        }
    }

    fn restart(&mut self, points: &[Point], coupling: &Coupling) {
        let previous = self.start;
        *self = Self::new(points);
        match previous {
            Start::Residual => {
                self.start = Start::Geometric;
                self.response = self.response.sqrt();
            }
            Start::Geometric => {
                self.start = Start::SupportEdge;
                self.released = unload(points, &mut self.load);
            }
            Start::SupportEdge => {
                self.start = Start::Release;
                self.released = unload(points, &mut self.load);
                if self.released == 0 {
                    self.released = separating_slide(points);
                }
                if self.released != 0 {
                    self.response = 1.;
                    self.epsilon = 0.;
                    return;
                }
                // 没有可释放的点时，原样重启只会重复第一条路径。
                self.start = Start::Residual;
                self.switch_to_normal_map(points, coupling);
            }
            Start::Release => self.switch_to_normal_map(points, coupling),
        }
    }

    fn switch_to_normal_map(&mut self, points: &[Point], coupling: &Coupling) {
        // 速度残差远小于既有载荷响应时，重建活动集会丢掉已求得的微小压力差。
        let scale = points
            .iter()
            .map(|p| p.load.length() * p.response)
            .fold(0., f64::max);
        if self.epsilon > scale * f64::EPSILON.sqrt() {
            self.map = Some(super::normal_map::Path::new(
                points,
                coupling,
                self.epsilon,
                scale,
            ));
        }
    }

    fn assemble(
        &self,
        points: &[Point],
        coupling: &Coupling,
        system: &mut [Vec<f64>],
        diff: &[DVec3],
    ) -> f64 {
        let mut error = 0.;
        for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
            let v = p.velocity + apply(row, diff);
            let r = p.response * self.response;
            let y = self.load[i] * r - v;
            let (trial, d) = if self.released & (1 << i) != 0 {
                (DVec3::ZERO, DMat3::ZERO)
            } else if self.sticking & (1 << i) != 0 {
                (y, DMat3::IDENTITY)
            } else {
                smooth(y, p.n, self.epsilon)
            };
            let rhs = trial - self.load[i] * r;
            error += rhs.length_squared();
            linearize(system, i, row, d, r, rhs);
        }
        error
    }

    fn trial_error(&self, points: &[Point], coupling: &Coupling, diff: &[DVec3]) -> f64 {
        let mut error = 0.;
        for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
            let trial = (p.load + diff[i]) * (p.response * self.response);
            let v = p.velocity + apply(row, diff);
            let f = if self.released & (1 << i) != 0 {
                trial
            } else {
                trial - smooth(trial - v, p.n, self.epsilon).0
            };
            error += f.length_squared();
        }
        error
    }

    fn predict_stick(
        &mut self,
        points: &[Point],
        coupling: &Coupling,
        step: &[DVec3],
        diff: &[DVec3],
    ) {
        for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
            let v = p.velocity + apply(row, diff);
            let t = v - p.n * v.dot(p.n);
            if t.dot(t + apply(row, step)) < 0.
                && t.length() > self.epsilon
                && self.load[i].dot(p.n) > 0.
                && (self.load[i] + step[i]).dot(p.n) > 0.
            {
                self.sticking |= 1 << i;
            }
        }
        if self.sticking == 0 && self.response < 1. {
            // 保持平滑法向互补积 epsilon² / (4R)，仅变换线性化尺度。
            let ratio = (1. / self.response).min(2.);
            self.response *= ratio;
            self.epsilon *= ratio.sqrt();
        }
    }

    pub(super) fn next(
        &mut self,
        points: &[Point],
        coupling: &Coupling,
        system: &mut [Vec<f64>],
    ) -> Option<(f64, Vec<Impulse>)> {
        if self.steps >= STALLED_STEPS {
            self.restart(points, coupling);
        }
        if let Some(path) = &mut self.map {
            return path.next(points, coupling, system);
        }
        self.steps += 1;
        let mut diff: Vec<_> = points
            .iter()
            .zip(&self.load)
            .map(|(p, &j)| j - p.load)
            .collect();
        let error = self.assemble(points, coupling, system, &diff);
        let delta = eliminate(system)?;
        let step: Vec<_> = delta
            .as_chunks::<3>()
            .0
            .iter()
            .copied()
            .map(DVec3::from_array)
            .collect();
        let pivot = self.sticking != 0 || (self.released != 0 && self.steps == 1);
        self.sticking = 0;
        let mut alpha = 1.;
        let mut trial = f64::INFINITY;
        for _ in 0..MAX_BACKTRACKS {
            for (i, p) in points.iter().enumerate() {
                diff[i] = self.load[i] + step[i] * alpha - p.load;
            }
            trial = self.trial_error(points, coupling, &diff);
            if trial < error || pivot {
                for (j, &dj) in self.load.iter_mut().zip(&step) {
                    *j += dj * alpha;
                }
                break;
            }
            alpha *= 0.5;
        }
        for (i, p) in points.iter().enumerate() {
            diff[i] = self.load[i] - p.load;
        }
        if trial.sqrt() < self.epsilon || trial.sqrt() < SOLVER_DELTA_MPS {
            if self.epsilon == 0. {
                self.released = 0;
            }
            self.epsilon *= 0.25;
            self.steps = 0;
            if self.epsilon < SOLVER_DELTA_MPS {
                self.epsilon = 0.;
            }
        } else if !pivot && trial > 0.9 * error {
            self.predict_stick(points, coupling, &step, &diff);
        }
        // 试算不改刚体。所有原始行（包括预测脱离的点）投影后，必须改善未平滑的残差。
        let mut next = Vec::with_capacity(points.len());
        for (i, (p, row)) in points.iter().zip(coupling.iter()).enumerate() {
            let v = p.velocity + apply(row, &diff);
            next.push(project(self.load[i] - v / p.response, p.n).0);
        }
        let mut change = 0_f64;
        let mut merit = 0.;
        for (i, p) in points.iter().enumerate() {
            diff[i] = next[i].vector(p.n) - p.load;
            change = change.max(diff[i].length() * p.response);
            merit += p.rhs.length_squared();
        }
        (score(points, coupling, &next, &diff) < merit && change >= SOLVER_DELTA_MPS)
            .then_some((change, next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_derivative_includes_changing_pressure_at_both_switches() {
        let n = DVec3::new(2., -1., 3.).normalize();
        let t = DVec3::new(1., 2., 0.).normalize();
        let h = 1e-6;
        for y in [-n + t, t, n + t * 0.1, n + t * FRICTION, n + t * 2.] {
            let (_, d) = smooth(y, n, 0.125);
            for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                let sample = |x| smooth(y + x * axis, n, 0.125).0;
                let finite = (sample(h) - sample(-h)) / (2. * h);
                assert!(finite.distance(d * axis) < 1e-9);
            }
            assert_eq!(smooth(y, n, 0.).0, project(y, n).0.vector(n));
        }
    }

    #[test]
    fn releasing_a_nearly_collinear_point_preserves_the_load_along_the_edge() {
        let point = |x, y, j| {
            let r = DVec3::new(x, y, 0.);
            Point {
                rows: 1,
                arms: [(0, r, -1.), (1, r, 1.)],
                n: DVec3::Z,
                velocity: DVec3::X.cross(r),
                load: j * DVec3::Z,
                response: 1.,
                rhs: DVec3::ZERO,
                derivative: DMat3::ZERO,
            }
        };
        let points = [
            point(-1., 0., 2.),
            point(0.25, 1e-6, 4.),
            point(1., 0., 2.),
            point(0., 0.5, 0.),
        ];
        let mut trial = points.each_ref().map(|p| p.load);
        assert_eq!(unload(&points, &mut trial), 1 << 1);
        assert_eq!(trial.map(|j| j.z), [3.5, 0., 4.5, 0.]);
        assert_eq!(points[1].load, 4. * DVec3::Z);
        let mut no_gap = points;
        no_gap[3].velocity = DVec3::ZERO;
        assert_eq!(unload(&no_gap, &mut trial), 0);
    }
}

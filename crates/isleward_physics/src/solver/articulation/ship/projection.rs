use super::{BodyGeometry, DVec3, Error, Load, Phase, Ship, angular_momentum};
use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

pub(super) struct Projection {
    pub velocities: Vec<(DVec3, DVec3)>,
    pub rates: Vec<f64>,
}

pub(super) struct Basis {
    root_dofs: usize,
    columns: Vec<(Vec<DVec3>, Vec<DVec3>)>,
    factor: Cholesky<f64, Dyn>,
}

impl Basis {
    pub(super) fn factor<G: BodyGeometry>(ship: &Ship<G>) -> Result<Self, Error> {
        let root_dofs = if ship.hull.prescribed { 0 } else { 6 };
        let n = root_dofs + ship.members.len();
        let mut mass = DMatrix::zeros(n, n);
        let mut columns = Vec::with_capacity(ship.members.len() + 1);
        for (slot, body) in std::iter::once(&ship.hull).chain(&ship.members).enumerate() {
            let mut v = vec![DVec3::ZERO; n];
            let mut w = vec![DVec3::ZERO; n];
            let p = body.center();
            if root_dofs != 0 {
                for (i, dir) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                    v[i] = dir;
                    v[i + 3] = dir.cross(p - ship.hull.center());
                    w[i + 3] = dir;
                }
            }
            if slot > 0 {
                for &j in &ship.rig.nodes[slot - 1].path {
                    let node = &ship.rig.nodes[j];
                    let mount = node.joint.mount;
                    let parent = ship.body(node.parent).pose;
                    let k = root_dofs + j;
                    w[k] = parent.rotation * mount.axis;
                    v[k] = w[k].cross(p - parent.point(mount.pivot));
                }
            }
            if !body.prescribed {
                for i in 0..n {
                    let spin = angular_momentum(body, w[i]);
                    for j in 0..=i {
                        mass[(i, j)] += body.mass.kg * v[i].dot(v[j]) + spin.dot(w[j]);
                    }
                }
            }
            columns.push((v, w));
        }
        let factor = mass.cholesky().ok_or(Error::UnsafeStep)?;
        #[cfg(test)]
        super::recoil_tests::factor_capacity(
            n,
            size_of::<Self>()
                + factor.l_dirty().data.as_vec().capacity() * size_of::<f64>()
                + columns.capacity() * size_of::<(Vec<DVec3>, Vec<DVec3>)>()
                + columns
                    .iter()
                    .map(|(v, w)| (v.capacity() + w.capacity()) * size_of::<DVec3>())
                    .sum::<usize>(),
        );
        Ok(Self {
            root_dofs,
            columns,
            factor,
        })
    }

    pub(super) fn solve(&self, load: impl Fn(usize) -> Load) -> Projection {
        let mut rates = DVector::zeros(self.factor.l_dirty().nrows());
        for (slot, (v, w)) in self
            .columns
            .iter()
            .enumerate()
            .skip(usize::from(self.root_dofs == 0))
        {
            let load = load(slot);
            for i in 0..rates.len() {
                rates[i] += v[i].dot(load.linear) + w[i].dot(load.angular);
            }
        }
        self.factor.solve_mut(&mut rates);
        let sum = |j: &[DVec3]| j.iter().zip(rates.iter()).map(|(&a, &x)| x * a).sum();
        let velocities: Vec<_> = self.columns.iter().map(|(v, w)| (sum(v), sum(w))).collect();
        let joint_rates = rates.as_slice()[self.root_dofs..].to_vec();
        #[cfg(test)]
        super::recoil_tests::solve_capacity(
            (rates.data.as_vec().capacity() + joint_rates.capacity()) * size_of::<f64>()
                + velocities.capacity() * size_of::<(DVec3, DVec3)>(),
        );
        Projection {
            velocities,
            rates: joint_rates,
        }
    }
}

// 仅在相同姿态下复用起跳查询的分解。速度增量和重力不会改变广义惯量。
pub(super) fn project<G: BodyGeometry>(
    ship: &Ship<G>,
    loads: &[Load],
) -> Result<Projection, Error> {
    if let Phase::Ready { basis, .. } = &ship.phase
        && let Some(prepared) = basis.get()
    {
        return Ok(prepared.as_deref().map_err(|&e| e)?.solve(|i| loads[i]));
    }
    Ok(Basis::factor(ship)?.solve(|i| loads[i]))
}

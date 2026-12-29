use super::{DVec3, Error, Load, Ship, angular_momentum};
use nalgebra::{DMatrix, DVector};

pub(super) struct Projection {
    pub velocities: Vec<(DVec3, DVec3)>,
    pub rates: Vec<f64>,
}

// 角色等外部系统在物理刻外修正速度时，只投影本次增量，不推进 Rapier 的时钟。
pub(super) fn project<G: crate::BodyGeometry>(
    ship: &Ship<G>,
    loads: &[Load],
) -> Result<Projection, Error> {
    let root_dofs = if ship.hull.prescribed { 0 } else { 6 };
    let n = root_dofs + ship.members.len();
    let mut mass = DMatrix::zeros(n, n);
    let mut impulse = DVector::zeros(n);
    let bodies: Vec<_> = std::iter::once(&ship.hull).chain(&ship.members).collect();
    let mut columns = Vec::with_capacity(bodies.len());
    for (slot, body) in bodies.iter().enumerate() {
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
                let parent = bodies[node.parent].pose;
                let k = root_dofs + j;
                w[k] = parent.rotation * mount.axis;
                v[k] = w[k].cross(p - parent.point(mount.pivot));
            }
        }
        if !body.prescribed {
            let load = loads[slot];
            for i in 0..n {
                impulse[i] += v[i].dot(load.linear) + w[i].dot(load.angular);
                let spin = angular_momentum(body, w[i]);
                for j in 0..=i {
                    mass[(i, j)] += body.mass.kg * v[i].dot(v[j]) + spin.dot(w[j]);
                }
            }
        }
        columns.push((v, w));
    }
    let rates = mass.cholesky().ok_or(Error::UnsafeStep)?.solve(&impulse);
    let sum = |j: &[DVec3]| j.iter().zip(rates.iter()).map(|(&a, &x)| x * a).sum();
    let velocities = columns.iter().map(|(v, w)| (sum(v), sum(w))).collect();
    Ok(Projection {
        velocities,
        rates: rates.as_slice()[root_dofs..].to_vec(),
    })
}

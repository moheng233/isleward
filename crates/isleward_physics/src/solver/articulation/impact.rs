use super::{
    Articulation, ContactDiagnostic, DVec3, Error, Frame, Limit, Load, SOLVER_DELTA_MPS, System,
    constraints, dynamics,
};
use crate::{
    Body, Mass, Pose,
    solver::{Constraint, FRICTION, PENETRATION_M, collect_patch, contact},
};

pub(super) struct Events {
    pub loads: Vec<Load>,
    pub contacts: Vec<ContactDiagnostic>,
    pub limits: Vec<Limit>,
    pub impact_j: f64,
}

impl Events {
    pub fn new(n: usize) -> Self {
        Self {
            loads: vec![Load::ZERO; n + 1],
            contacts: Vec::new(),
            limits: Vec::new(),
            impact_j: 0.,
        }
    }

    pub fn has_stop(&self) -> bool {
        !self.contacts.is_empty() || !self.limits.is_empty()
    }
}

#[derive(Clone, Copy)]
pub(super) enum Source {
    Face(Constraint),
    Bound(usize),
}

#[derive(Clone)]
pub(super) struct Row {
    pub source: Source,
    bias: DVec3,
    pub jac: Vec<DVec3>,
    pub response: Vec<DVec3>,
    pub normal: DVec3,
    pub inverse_mass: f64,
    tangent: f64,
    pub pressure: f64,
    pub shear: DVec3,
}

impl Row {
    fn new(source: Source, jac: Vec<DVec3>, normal: DVec3, inv: &dynamics::Matrix) -> Option<Self> {
        let response: Vec<_> = inv
            .iter()
            .map(|row| row.iter().zip(&jac).map(|(&x, &j)| x * j).sum::<DVec3>())
            .collect();
        Self::coupled(source, jac, normal, response, DVec3::ZERO)
    }

    pub fn coupled(
        source: Source,
        jac: Vec<DVec3>,
        normal: DVec3,
        response: Vec<DVec3>,
        bias: DVec3,
    ) -> Option<Self> {
        let inverse_mass: f64 = jac
            .iter()
            .zip(&response)
            .map(|(x, y)| x.dot(normal) * y.dot(normal))
            .sum();
        if inverse_mass <= 0. {
            return None;
        }
        let tangent = jac
            .iter()
            .zip(&response)
            .map(|(x, y)| x.cross(normal).dot(y.cross(normal)))
            .sum();
        Some(Self {
            source,
            bias,
            jac,
            response,
            normal,
            inverse_mass,
            tangent,
            pressure: 0.,
            shear: DVec3::ZERO,
        })
    }

    pub fn velocity(&self, w: &[f64]) -> DVec3 {
        self.point_velocity(w, self.bias)
    }

    pub fn point_velocity(&self, w: &[f64], initial: DVec3) -> DVec3 {
        // 平移和自旋几乎抵消时，滑向取决于各乘积和部分和的低位。
        let mut sum = initial;
        let mut tail = DVec3::ZERO;
        for (j, &rate) in self.jac.iter().zip(w) {
            let product = *j * rate;
            let next = sum + product;
            let part = next - sum;
            let roundoff = (sum - (next - part)) + (product - part);
            tail += j.mul_add(DVec3::splat(rate), -product) + roundoff;
            sum = next;
        }
        sum + tail
    }

    pub fn apply(&self, w: &mut [f64], j: DVec3) {
        for (r, x) in self.response.iter().zip(w) {
            *x += r.dot(j);
        }
    }

    pub fn normal_step(&mut self, w: &mut [f64]) {
        let next = (self.pressure - self.normal.dot(self.velocity(w)) / self.inverse_mass).max(0.);
        self.apply(w, (next - self.pressure) * self.normal);
        self.pressure = next;
    }

    pub fn shear_step(&mut self, w: &mut [f64]) {
        if self.tangent <= 0. {
            return;
        }
        let slip = self.velocity(w).reject_from_normalized(self.normal);
        let next = (self.shear - slip / self.tangent).clamp_length_max(FRICTION * self.pressure);
        self.apply(w, next - self.shear);
        self.shear = next;
    }

    pub fn feasible(&self, w: &[f64]) -> bool {
        self.feasible_at(self.velocity(w))
    }

    pub fn feasible_at(&self, v: DVec3) -> bool {
        let normal = v.dot(self.normal);
        if (matches!(self.source, Source::Bound(_)) && normal < 0. && self.pressure == 0.)
            || normal < -SOLVER_DELTA_MPS
            || (self.pressure > 0. && normal.abs() > SOLVER_DELTA_MPS)
        {
            return false;
        }
        if self.pressure == 0. {
            return self.shear == DVec3::ZERO;
        }
        let slip = v.reject_from_normalized(self.normal);
        slip.length() <= SOLVER_DELTA_MPS
            || (self.shear + FRICTION * self.pressure * slip.normalize()).length() * self.tangent
                <= SOLVER_DELTA_MPS
    }
}

impl Articulation {
    pub(super) fn bodies(&self, f: &Frame, w: &[f64]) -> Vec<Body> {
        let mut bodies = vec![Body {
            id: self.root,
            pose: Pose::IDENTITY,
            mass: Mass::default(),
            colliders: self.base_tree.colliders().clone(),
            gravity: DVec3::ZERO,
            prescribed: true,
            sleeping: false,
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
        }];
        for (i, node) in self.nodes.iter().enumerate() {
            let link = &node.joint.link;
            let pose = f.poses[i + 1];
            let (linear, angular) = f.velocity(&node.path, pose.point(link.mass.center), w);
            bodies.push(Body {
                id: link.id,
                pose,
                mass: link.mass,
                colliders: link.colliders.clone(),
                gravity: DVec3::ZERO,
                prescribed: false,
                sleeping: false,
                linear,
                angular,
            });
        }
        bodies
    }

    pub(super) fn rows(
        &self,
        angles: &[f64],
        frame: &Frame,
        bodies: &[Body],
        inv: &dynamics::Matrix,
    ) -> Result<Vec<Row>, Error> {
        let mut contacts = Vec::new();
        self.visit_pairs(angles, angles, &super::sweep::Bend::LINEAR, |path, p| {
            let left = self.tree(p.a);
            let right = self.tree(p.b);
            let plane = path.plane(p, 0.);
            if plane.gap < -PENETRATION_M {
                return Err(Error::Interference);
            }
            if plane.gap <= path.roundoff(p) {
                collect_patch(
                    bodies,
                    p,
                    left,
                    right,
                    None,
                    &mut contacts,
                    contact::touching,
                );
            }
            Ok(())
        })?;
        contact::merge_supports(&mut contacts, bodies, |i| self.tree(i), None);
        let mut rows = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some([lo, hi]) = node.joint.mount.limits {
                let sign = if angles[i] <= lo {
                    1.
                } else if angles[i] >= hi {
                    -1.
                } else {
                    continue;
                };
                let mut jac = vec![DVec3::ZERO; angles.len()];
                jac[i] = DVec3::X;
                rows.push(
                    Row::new(Source::Bound(i), jac, sign * DVec3::X, inv)
                        .ok_or(Error::UnsafeStep)?,
                );
            }
        }
        for c in contacts {
            let mut jac = vec![DVec3::ZERO; angles.len()];
            for (slot, sign) in [(c.pair.a, -1.), (c.pair.b, 1.)] {
                if slot == 0 {
                    continue;
                }
                for &i in &self.nodes[slot - 1].path {
                    jac[i] += sign * frame.axes[i].cross(c.point - frame.pivots[i]);
                }
            }
            if let Some(row) = Row::new(Source::Face(c), jac, c.normal, inv) {
                rows.push(row);
            }
        }
        Ok(rows)
    }
}

impl System<'_> {
    pub(super) fn resolve(
        &self,
        angles: &[f64],
        rates: &mut [f64],
        time: f64,
        events: &mut Events,
    ) -> Result<Vec<Row>, Error> {
        let frame = self.rig.frame(angles);
        let bodies = self.rig.bodies(&frame, rates);
        let mass = self.mass(&frame);
        let inv = dynamics::inverse(mass.clone())?;
        let mut rows = self.rig.rows(angles, &frame, &bodies, &inv)?;
        events.impact_j += Self::project(&mut rows, &mass, rates)?;
        self.record(angles, &rows, time, events)?;
        rows.retain(|r| r.velocity(rates).length() <= SOLVER_DELTA_MPS);
        Ok(rows)
    }

    // 只有段初点速为零的接触才可能在该段持载且不做功。用末态惯量重算响应，不能继承前一撞的冲量。
    pub(super) fn support(
        anchors: &[Row],
        mass: &dynamics::Matrix,
        rates: &mut [f64],
    ) -> Result<Vec<Row>, Error> {
        if anchors.is_empty() {
            return Ok(Vec::new());
        }
        let inv = dynamics::inverse(mass.clone())?;
        let mut rows = anchors
            .iter()
            .map(|r| Row::new(r.source, r.jac.clone(), r.normal, &inv).ok_or(Error::UnsafeStep))
            .collect::<Result<Vec<_>, _>>()?;
        Self::project(&mut rows, mass, rates)?;
        Ok(rows)
    }

    fn project(rows: &mut [Row], mass: &dynamics::Matrix, rates: &mut [f64]) -> Result<f64, Error> {
        if rows.iter().all(|r| r.feasible(rates)) {
            return Ok(0.);
        }
        let initial = dynamics::energy(mass, rates);
        let before = rates.to_vec();
        constraints::solve(rows, rates, &before)?;
        let loss = initial - dynamics::energy(mass, rates);
        if !loss.is_finite() || loss < -64. * f64::EPSILON * initial {
            return Err(Error::UnsafeStep);
        }
        Ok(loss.max(0.))
    }

    pub(super) fn record(
        &self,
        angles: &[f64],
        rows: &[Row],
        time: f64,
        events: &mut Events,
    ) -> Result<(), Error> {
        if !rows.iter().any(|r| r.pressure > 0.) {
            return Ok(());
        }
        let id = |slot: usize| {
            if slot == 0 {
                self.rig.root
            } else {
                self.rig.nodes[slot - 1].joint.link.id
            }
        };
        let root = self.origin(&self.rig.frame(angles), time);
        for row in rows.iter().filter(|r| r.pressure > 0.) {
            let j = row.normal * row.pressure + row.shear;
            if !j.is_finite() {
                return Err(Error::UnsafeStep);
            }
            match row.source {
                Source::Bound(i) => events.limits.push(Limit {
                    id: id(i + 1),
                    time,
                    impulse: j.x,
                }),
                Source::Face(c) => {
                    let (a, b) = (c.pair.a, c.pair.b);
                    let point = root.point(c.point);
                    let j = root.rotation * j;
                    let load = Load {
                        linear: j,
                        angular: point.cross(j),
                    };
                    events.loads[b] = events.loads[b].plus(load);
                    events.loads[a] = events.loads[a].plus(load.opposite());
                    events.contacts.push(ContactDiagnostic {
                        first: id(a),
                        second: id(b),
                        time,
                        point,
                        normal: root.rotation * c.normal,
                        penetration: c.depth,
                        normal_impulse: row.pressure,
                        friction_impulse: root.rotation * row.shear,
                    });
                }
            }
        }
        Ok(())
    }
}

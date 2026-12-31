use super::super::{
    ContactRef, ManifoldStore,
    diagnostics::Diagnostics,
    worker::{bounded, supported_drift},
};
use super::{
    Twist, Vector,
    block::{Block, Inertia},
};
use crate::solver::kernel::{
    dynamics::{
        IntegrationParameters, RigidBody, RigidBodyHandle, RigidBodySet,
        rigid_body::gyroscopic_corrected_angvel,
        solver::{
            contact_constraint::compute_tangent_contact_directions,
            solver_body::SOLVER_BODY_ALLOW_FAST_ROTATION,
        },
    },
    geometry::{SolverFlags, contact_pair::ContactMemory},
    pipeline::toi::{ConstraintUpdate, SolvedPass, SolvedRow},
};
use std::sync::LazyLock;

mod islands;
use islands::Shards;

#[derive(Clone, Copy)]
struct Settings {
    regular: usize,
    instant: usize,
    initial: f64,
    growth: f64,
    instant_growth: f64,
    correction: usize,
    decay: f64,
    stick_m: f64,
    anchors: u8,
    from_impulses: bool,
    local_budget: bool,
    parallel: bool,
}

static PARAMS: LazyLock<Settings> = LazyLock::new(|| {
    let arg = |name, default: f64| {
        let v = std::env::var(name).map_or(default, |s| s.parse::<f64>().unwrap());
        assert!(v.is_finite() && v >= 0.);
        v
    };
    let growth = arg("AVBD_GROWTH", 2.);
    let p = Settings {
        regular: arg("AVBD_STEPS", 12.) as usize,
        instant: arg("AVBD_INSTANT", 128.) as usize,
        initial: arg("AVBD_RHO", 1.),
        growth,
        instant_growth: arg("AVBD_INSTANT_GROWTH", growth),
        correction: arg("AVBD_CORRECTION_STEPS", 0.) as usize,
        decay: arg("AVBD_DECAY", 0.95),
        stick_m: arg("AVBD_STICK_M", 0.0001),
        anchors: arg("AVBD_ANCHORS", 2.) as u8,
        from_impulses: std::env::var("AVBD_FROM_IMPULSES").is_ok_and(|s| s == "1"),
        local_budget: std::env::var("AVBD_LOCAL_BUDGET").is_ok_and(|s| s == "1"),
        parallel: std::env::var("AVBD_PARALLEL").is_ok_and(|s| s == "1"),
    };
    assert!(p.regular > 0 && p.instant > 0 && p.initial > 0. && p.decay <= 1. && p.anchors <= 2);
    if p.local_budget {
        assert!(p.correction > 0 && p.initial <= p.loaded().initial);
    }
    p
});

impl Settings {
    fn loaded(self) -> Self {
        Self {
            regular: 128,
            initial: 8.,
            growth: 8.,
            instant_growth: 0.5,
            correction: 12,
            ..self
        }
    }
}

#[derive(Default)]
struct Body {
    free: Twist,
    velocity: Twist,
    delta: Twist,
    inertia: Option<Inertia>,
    rows: Vec<(usize, usize)>,
    loaded_group: bool,
}

impl Body {
    fn exchange(&self, contacts: &[Contact]) -> (Vector, Vector) {
        let mut linear = Vector::ZERO;
        let mut angular = Vector::ZERO;
        for &(j, side) in &self.rows {
            let row = &contacts[j];
            let impulse = row.frame.0[0] * row.impulse.x + row.frame.tangent(row.impulse);
            let load = if side == 0 { impulse } else { -impulse };
            linear += load;
            angular += row.arms[side].cross(load);
        }
        (linear, angular)
    }

    fn reset(&mut self, rb: &RigidBody, h: f64) {
        self.rows.clear();
        self.delta = Twist::zero();
        self.free = rb.vels;
        self.velocity = rb.vels;
        self.inertia = None;
        if !rb.is_dynamic() || rb.is_sleeping() {
            return;
        }
        let im = rb.mprops.effective_inv_mass;
        assert!(im.x > 0. && im.x == im.y && im.y == im.z);
        let local = &rb.mprops.local_mprops;
        let axes = rb.pos.position.rotation * local.principal_inertia_local_frame;
        let diagonal = local.principal_inertia();
        self.inertia = Some(Inertia {
            mass: im.x.recip(),
            columns: [Vector::X, Vector::Y, Vector::Z]
                .map(|e| axes * (diagonal * (axes.inverse() * e))),
        });
        if h > 0. {
            self.free.linvel += rb.forces.force * im * h;
            self.free.angvel += rb.mprops.effective_world_inv_inertia * rb.forces.torque * h;
            if rb.forces.gyroscopic_forces_enabled {
                self.free.angvel = gyroscopic_corrected_angvel(
                    self.free.angvel,
                    axes,
                    diagonal,
                    local.inv_principal_inertia,
                    h,
                );
            }
        }
        self.velocity = self.free;
    }
}

#[derive(Clone, Copy)]
struct Frame([Vector; 3]);

impl Frame {
    fn new(axis: Vector) -> Self {
        let [t, b] = compute_tangent_contact_directions::<f64>(&axis, &Vector::ZERO, &Vector::ZERO);
        Self([axis, t, b])
    }

    fn components(self, v: Vector) -> Vector {
        Vector::from_array(self.0.map(|a| a.dot(v)))
    }

    fn tangent(self, p: Vector) -> Vector {
        self.0[1] * p.y + self.0[2] * p.z
    }
}

fn project(mut p: Vector, friction: f64) -> (Vector, bool) {
    if p.x <= 0. {
        return (Vector::ZERO, false);
    }
    let bound = p.x * friction;
    let squared = p.y * p.y + p.z * p.z;
    if squared <= bound * bound {
        return (p, true);
    }
    let scale = bound / squared.sqrt();
    p.y *= scale;
    p.z *= scale;
    (p, false)
}

#[derive(Clone, Copy)]
struct Contact {
    ends: [usize; 2],
    arms: [Vector; 2],
    frame: Frame,
    bias: Vector,
    correction: f64,
    impulse: Vector,
    mass: f64,
    rho: Vector,
    friction: f64,
    anchors: [Vector; 2],
    stick: bool,
    drift_bias: Option<Vector>,
    committed: Option<Vector>,
}

impl Contact {
    fn rate(&self, nodes: &[Body]) -> Vector {
        let at = |i: usize| {
            let v = nodes[self.ends[i]].velocity;
            v.linvel + v.angvel.cross(self.arms[i])
        };
        self.frame.components(at(0) - at(1)) + self.bias
    }

    fn project(&self, rate: Vector) -> (Vector, bool) {
        let proposed = self.impulse - self.rho * rate;
        if let Some(base) = self.committed {
            let mut sum = proposed + base;
            sum.x = base.x;
            let (mut extra, interior) = project(sum, self.friction);
            extra -= base;
            extra.x = proposed.x.max(0.);
            return (extra, interior);
        }
        project(proposed, self.friction)
    }

    fn update(&mut self, rate: Vector, p: &Settings, h: f64) {
        let (load, sticking) = self.project(rate);
        self.impulse = load;
        self.stick = self.friction > 0.
            && sticking
            && h > 0.
            && (rate.y * rate.y + rate.z * rate.z) * h * h < p.stick_m * p.stick_m;
        if load.x > 0. {
            let growth = if h > 0. { p.growth } else { p.instant_growth };
            let mut grow = rate.abs() * (growth * self.mass);
            if !sticking || self.friction == 0. {
                grow.y = 0.;
                grow.z = 0.;
            }
            self.rho = (self.rho + grow).min(Vector::splat(1e5 * self.mass));
        }
    }
}

#[derive(Default)]
pub(in super::super) struct Session {
    nodes: Vec<Body>,
    slots: Vec<usize>,
    contacts: Vec<Contact>,
    batches: [Batch; 2],
    shards: [Shards; 2],
    propagation: Vec<usize>,
}

fn reference(r: SolvedRow) -> ContactRef {
    ContactRef {
        edge: r.edge as u32,
        manifold: r.ordinal as u32,
    }
}

#[derive(Default)]
struct Batch {
    slots: Vec<usize>,
    rows: Vec<usize>,
}

impl Batch {
    fn iterate(&self, nodes: &mut [Body], contacts: &mut [Contact], p: &Settings, h: f64) {
        for &i in &self.slots {
            let body = &nodes[i];
            let inertia = body.inertia.unwrap();
            let mut block = Block::new(inertia, body.free - body.velocity);
            for &(j, side) in &body.rows {
                let row = &contacts[j];
                let sign = if side == 0 { 1. } else { -1. };
                let (load, _) = row.project(row.rate(nodes));
                let axes = if row.friction == 0. { 1 } else { 3 };
                for (k, direction) in row.frame.0[..axes].iter().enumerate() {
                    block.add(*direction * sign, row.arms[side], load[k], row.rho[k]);
                }
            }
            let delta = block.solve().expect("invalid AVBD mass block");
            nodes[i].velocity += delta;
            nodes[i].delta = delta;
        }
        for &j in &self.rows {
            let row = &mut contacts[j];
            row.update(row.rate(nodes), p, h);
        }
    }
}

impl Session {
    fn partition(&mut self, p: &Settings) {
        for &i in &self.slots {
            self.nodes[i].loaded_group = false;
        }
        for batch in &mut self.batches {
            batch.slots.clear();
            batch.rows.clear();
        }
        if p.local_budget {
            self.propagation.clear();
            for row in &self.contacts {
                let [Some(a), Some(b)] = row.ends.map(|i| self.nodes[i].inertia) else {
                    continue;
                };
                if a.mass.max(b.mass) >= 32. * a.mass.min(b.mass) {
                    for i in row.ends {
                        if !self.nodes[i].loaded_group {
                            self.nodes[i].loaded_group = true;
                            self.propagation.push(i);
                        }
                    }
                }
            }
            // 只读平台不传递冲量，也不能把平台上的独立堆叠绑到同一个预算。
            while let Some(i) = self.propagation.pop() {
                for k in 0..self.nodes[i].rows.len() {
                    let (row, side) = self.nodes[i].rows[k];
                    let other = self.contacts[row].ends[1 - side];
                    let node = &mut self.nodes[other];
                    if node.inertia.is_some() && !node.loaded_group {
                        node.loaded_group = true;
                        self.propagation.push(other);
                    }
                }
            }
        }
        for &i in &self.slots {
            let node = &self.nodes[i];
            if !node.rows.is_empty() {
                self.batches[usize::from(node.loaded_group)].slots.push(i);
            }
        }
        let loaded = p.loaded();
        for (j, row) in self.contacts.iter_mut().enumerate() {
            let heavy = row.ends.iter().any(|&i| self.nodes[i].loaded_group);
            if heavy {
                row.rho = row.rho.max(Vector::splat(row.mass * loaded.initial));
            }
            self.batches[usize::from(heavy)].rows.push(j);
        }
    }

    fn run(&mut self, p: &Settings, h: f64, correcting: bool) -> usize {
        let mut rounds = 0;
        for ((batch, shards), config) in self
            .batches
            .iter()
            .zip(&mut self.shards)
            .zip([*p, p.loaded()])
        {
            if batch.rows.is_empty() {
                continue;
            }
            let count = if correcting {
                config.correction
            } else if h > 0. {
                config.regular
            } else {
                config.instant
            };
            if !correcting {
                let workers = if p.parallel {
                    rayon::current_num_threads().min(batch.slots.len() / 32)
                } else {
                    0
                };
                shards.assign(batch, &self.nodes, &self.contacts, workers);
            }
            if shards.active() {
                shards.run(&mut self.nodes, &mut self.contacts, &config, h, count);
            } else {
                for _ in 0..count {
                    batch.iterate(&mut self.nodes, &mut self.contacts, &config, h);
                }
            }
            rounds = rounds.max(count);
        }
        rounds
    }

    fn repair(&mut self, p: &Settings, h: f64) -> usize {
        if p.correction == 0
            || h == 0.
            || !self
                .contacts
                .iter()
                .any(|r| r.correction < 0. || r.drift_bias.is_some() && r.impulse.x > 0.)
        {
            return 0;
        }
        // 已在物理速度中分离的部分不能再由几何纠偏重复推出。
        for row in &mut self.contacts {
            let rate = row.rate(&self.nodes);
            row.bias = Vector::X * (row.correction + rate.x.max(0.));
            if let Some(slip) = row.drift_bias.filter(|_| row.impulse.x > 0.) {
                row.committed = Some(row.impulse);
                row.friction *= 1.5;
                row.bias.y = rate.y + slip.y;
                row.bias.z = rate.z + slip.z;
            } else {
                row.friction = 0.;
            }
            row.impulse = Vector::ZERO;
        }
        for &i in &self.slots {
            let node = &mut self.nodes[i];
            node.free = Twist::zero();
            node.velocity = Twist::zero();
        }
        self.run(p, h, true)
    }

    pub(in super::super) fn solve(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &mut RigidBodySet,
        store: &ManifoldStore,
        params: &IntegrationParameters,
        update: Option<&ConstraintUpdate>,
        pass: &SolvedPass,
        diagnostics: &mut Diagnostics,
    ) {
        let p = &*PARAMS;
        let h = pass.window.external_dt;
        let advance = h > 0.;
        let erp = params.contact_erp_inv_dt();
        assert_eq!(advance, update.is_none());
        let world = active.len();
        self.nodes.resize_with(world + 1, Body::default);
        self.nodes[world] = Body::default();
        self.slots.clear();
        if let Some(u) = update {
            self.slots.extend(u.inputs().iter().map(|&i| i as usize));
        } else {
            self.slots.extend(0..world);
        }
        for &i in &self.slots {
            self.nodes[i].reset(&bodies[active[i]], h);
        }
        self.contacts.clear();
        let mut warm = 0;
        for &r in &pass.rows {
            let m = store.get(reference(r));
            let d = &m.data;
            let sc = &d.solver_contacts[r.row];
            let data = &m.points[r.point as usize].data;
            assert_eq!(d.restitution, 0.);
            assert_eq!(sc.tangent_velocity, Vector::ZERO);
            let mut ends = d.solver_body_ids.map(|slot| {
                if slot == u32::MAX {
                    world
                } else {
                    slot as usize
                }
            });
            if d.relative_dominance > 0 {
                ends[0] = world;
            }
            if d.relative_dominance < 0 {
                ends[1] = world;
            }
            let mut inv = 0.;
            for (side, i) in ends.into_iter().enumerate() {
                if let Some(inertia) = self.nodes[i].inertia {
                    self.nodes[i].rows.push((self.contacts.len(), side));
                    inv += inertia.mass.recip();
                }
            }
            assert!(inv > 0.);
            let mass = inv.recip() / d.solver_contacts.len() as f64;
            // u = Δq/h、p = hλ、ρ = h²k；瞬时约束只限制速度，不借用外力时间。
            let frame = Frame::new(-d.normal);
            let mut bias = Vector::ZERO;
            let mut correction = 0.;
            let fresh = [sc.anchor1, sc.anchor2];
            let mut anchors = fresh;
            let mut impulse = Vector::ZERO;
            static INSTANT_INITIAL: LazyLock<Option<f64>> = LazyLock::new(|| std::env::var("AVBD_INSTANT_RHO").ok().map(|x|x.parse().unwrap()));
            let initial = if advance { p.initial } else { INSTANT_INITIAL.unwrap_or(p.initial) };
            let mut rho = Vector::splat(initial * mass);
            if advance {
                let rate = erp[usize::from(ends.contains(&world))];
                if let Some(saved) = data.memory.anchors.filter(|_| p.anchors == 1) {
                    anchors = saved;
                    let slip = |i: usize| {
                        let local = saved[i] - fresh[i];
                        if ends[i] == world {
                            local
                        } else {
                            bodies[active[ends[i]]].pos.position.rotation * local
                        }
                    };
                    bias = frame.components(slip(0) - slip(1)) * rate;
                }
                bias.x = sc.dist.max(0.) / h;
                correction = (sc.dist.min(0.) * rate).max(-params.max_corrective_velocity());
                if p.correction == 0 {
                    bias.x += correction;
                }
                let mut old = frame.components(data.warmstart_tangent_world);
                old.x = data.warmstart_impulse;
                let reuse = (1. - h * rate) * p.decay * params.warmstart_coefficient;
                impulse = project(old * reuse, d.friction).0;
                rho = rho
                    .max(data.memory.penalty * p.decay)
                    .min(Vector::splat(1e5 * mass));
            }
            warm += usize::from(impulse.x > 0.);
            let drift_bias = (advance
                && p.anchors == 2
                && sc.dist <= crate::precision::CONTACT_BAND_M
                && d.solver_flags.contains(SolverFlags::STICKING))
            .then(|| {
                let a = bodies[active[ends[0]]].center_of_mass() + data.solver_dp1;
                let b = bodies[active[ends[1]]].center_of_mass() + data.solver_dp2;
                frame.components(a - b + data.stick_offset) / h
            });
            diagnostics.block_seed(r, impulse.x, frame.tangent(impulse));
            self.contacts.push(Contact {
                ends,
                arms: [data.solver_dp1, data.solver_dp2],
                frame,
                bias,
                correction,
                mass,
                impulse,
                rho,
                friction: d.friction,
                anchors,
                stick: false,
                drift_bias,
                committed: None,
            });
        }
        self.partition(p);
        let steps = self.run(p, h, false);
        for (&r, row) in pass.rows.iter().zip(&self.contacts) {
            // 独占装配后串行回写，每点仅有一个约束行。
            let m = unsafe { store.get_mut(reference(r)) };
            let data = &mut m.points[r.point as usize].data;
            data.loaded = row.impulse.x > 0.;
            data.impulse = row.impulse.x;
            data.tangent_impulse.x = row.impulse.y;
            data.tangent_impulse.y = row.impulse.z;
            if advance && data.loaded {
                data.warmstart_impulse = data.impulse;
                data.warmstart_tangent_world = row.frame.tangent(row.impulse);
                data.warmstart_tangent_impulse = data.tangent_impulse;
                data.memory = ContactMemory {
                    penalty: row.rho,
                    anchors: (row.stick && p.anchors == 1).then_some(row.anchors),
                };
            } else {
                data.warmstart_impulse = 0.;
                data.warmstart_tangent_world = Vector::ZERO;
                data.warmstart_tangent_impulse.fill(0.);
                data.memory = ContactMemory::default();
            }
        }
        for &i in &self.slots {
            let node = &mut self.nodes[i];
            let id = active[i];
            let rb = bodies.index_mut_internal(id);
            let mut velocity = node.velocity;
            if p.from_impulses && node.inertia.is_some() {
                let (linear, angular) = node.exchange(&self.contacts);
                velocity.linvel = node.free.linvel + rb.mprops.effective_inv_mass * linear;
                velocity.angvel =
                    node.free.angvel + rb.mprops.effective_world_inv_inertia * angular;
            }
            diagnostics.block_body(
                i,
                node.delta + (velocity - node.velocity),
                advance.then_some((
                    id,
                    rb.forces.force * rb.mprops.effective_inv_mass * h,
                    node.free.linvel,
                    node.free.angvel,
                )),
            );
            if node.inertia.is_none() {
                continue;
            }
            let flags = if rb.ccd.allow_fast_rotation {
                SOLVER_BODY_ALLOW_FAST_ROTATION
            } else {
                0
            };
            let dt = pass.window.drift_dt;
            if !advance {
                let drift = supported_drift(rb, velocity, params, dt, flags);
                rb.drift_supported = drift.is_some();
                rb.ccd_vels = drift.unwrap_or_else(|| bounded(velocity, params, dt, flags));
                rb.vels = velocity;
                continue;
            }
            node.velocity = velocity;
            rb.ccd_vels = velocity;
            rb.vels = velocity.apply_damping(h, &rb.damping);
        }
        let correction = self.repair(p, h);
        diagnostics.block_rounds(warm, correction, steps);
        if advance {
            for &i in &self.slots {
                let node = &self.nodes[i];
                if node.inertia.is_none() {
                    continue;
                }
                let rb = bodies.index_mut_internal(active[i]);
                let flags = if rb.ccd.allow_fast_rotation {
                    SOLVER_BODY_ALLOW_FAST_ROTATION
                } else {
                    0
                };
                let mut drift = rb.ccd_vels;
                if correction > 0 {
                    drift += node.velocity;
                }
                rb.ccd_vels = bounded(drift, params, pass.window.drift_dt, flags);
                rb.drift_supported = false;
                rb.drift_excluded = rb.ccd_vels != drift || rb.damping != Default::default();
            }
        }
        diagnostics.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Session {
        fn iterate(&mut self, p: &Settings, h: f64) {
            self.partition(p);
            self.batches[0].iterate(&mut self.nodes, &mut self.contacts, p, h);
        }
    }

    pub(super) fn point() -> Contact {
        Contact {
            ends: [0, 1],
            arms: [Vector::ZERO; 2],
            frame: Frame::new(Vector::Z),
            bias: Vector::ZERO,
            correction: 0.,
            impulse: Vector::ZERO,
            mass: 1.,
            rho: Vector::splat(1.),
            friction: 0.65,
            anchors: [Vector::ZERO; 2],
            stick: false,
            drift_bias: None,
            committed: None,
        }
    }

    #[test]
    fn loaded_budget_propagates_through_movable_links_only() {
        fn example(with_light: bool, with_heavy: bool, p: &Settings) -> Session {
            let mut s = Session::default();
            s.nodes.resize_with(5, Body::default);
            s.nodes[0].velocity.linvel = 0.13 * Vector::Z;
            s.slots.extend(0..5);
            for (i, mass) in [(1, 1.), (2, 1.), (3, 1000.), (4, 1.)] {
                s.nodes[i].inertia = Some(Inertia {
                    mass,
                    columns: [Vector::X, Vector::Y, Vector::Z],
                });
                s.nodes[i].free.linvel = -0.25 * Vector::Z;
                s.nodes[i].velocity = s.nodes[i].free;
            }
            for ends in [[1, 0], [4, 0], [2, 1], [3, 2]] {
                if !(if ends[0] == 4 { with_light } else { with_heavy }) {
                    continue;
                }
                for (side, i) in ends.iter().copied().enumerate() {
                    if i != 0 {
                        s.nodes[i].rows.push((s.contacts.len(), side));
                    }
                }
                s.contacts.push(Contact {
                    ends,
                    rho: Vector::splat(p.initial),
                    ..point()
                });
            }
            s.partition(p);
            s.run(p, 1. / 240., false);
            s
        }
        let regular = Settings {
            local_budget: false,
            initial: 1.,
            regular: 12,
            growth: 2.,
            ..*PARAMS
        };
        let adaptive = Settings {
            local_budget: true,
            ..regular
        };
        let mut mixed = example(true, true, &adaptive);
        let light = example(true, false, &regular);
        let heavy = example(false, true, &regular.loaded());
        assert_eq!(mixed.batches[0].slots, [4]);
        assert_eq!(mixed.batches[1].slots, [1, 2, 3]);
        assert_eq!(mixed.batches[1].rows, [0, 2, 3]);
        for i in 0..5 {
            let isolated = if i == 4 { &light } else { &heavy };
            assert_eq!(mixed.nodes[i].velocity, isolated.nodes[i].velocity);
        }
        mixed.contacts.pop();
        mixed.nodes[2].rows.pop();
        mixed.nodes[3].rows.clear();
        mixed.partition(&adaptive);
        assert!(mixed.batches[1].rows.is_empty());
        assert_eq!(mixed.batches[0].slots, [1, 2, 4]);
    }

    #[test]
    fn correction_projects_total_tangent_without_reapplying_momentum() {
        let mut row = point();
        row.committed = Some(Vector::new(2., 0.5, 0.));
        row.friction *= 1.5;
        let (j, interior) = row.project(Vector::new(3., -8., 0.));
        assert!(!interior);
        assert_eq!(j.x, 0.);
        assert!((j.y + 0.5 - 1.95).abs() < 1e-12);
        row.committed = Some(Vector::ZERO);
        assert_eq!(row.project(-Vector::Y).0, Vector::ZERO);
    }

    #[test]
    fn positional_correction_only_supplies_missing_separation() {
        for (speed, expected) in [(0., 0.5), (0.25, 0.25), (0.75, 0.)] {
            let mut s = Session::default();
            s.nodes.resize_with(2, Body::default);
            s.nodes[0].inertia = Some(Inertia {
                mass: 1.,
                columns: [Vector::X, Vector::Y, Vector::Z],
            });
            s.nodes[0].velocity.linvel = speed * Vector::Z;
            s.nodes[0].rows.push((0, 0));
            s.slots.push(0);
            s.contacts.push(Contact {
                correction: -0.5,
                impulse: Vector::X,
                ..point()
            });
            let config = Settings {
                correction: 48,
                ..*PARAMS
            };
            s.partition(&config);
            assert_eq!(s.repair(&config, 0.), 0);
            assert_eq!(s.contacts[0].impulse, Vector::X);
            assert_eq!(s.repair(&config, 1. / 240.), 48);
            assert!((s.nodes[0].velocity.linvel.z - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn instantaneous_penalty_does_not_change_persistent_contact_growth() {
        let settings = Settings {
            growth: 32.,
            instant_growth: 2.,
            ..*PARAMS
        };
        for (h, expected) in [(0., 3.), (1. / 240., 33.)] {
            let mut row = point();
            row.update(-Vector::X, &settings, h);
            assert_eq!(row.impulse, Vector::X);
            assert_eq!(row.rho, Vector::new(expected, 1., 1.));
        }
    }

    #[test]
    fn dual_loads_cancel_about_the_same_world_point() {
        let row = Contact {
            impulse: Vector::new(3., 1., -1.),
            arms: [Vector::X, -Vector::Y],
            ..point()
        };
        let impulse = Vector::Z * 3. + row.frame.0[1] - row.frame.0[2];
        for side in [0, 1] {
            let b = Body {
                rows: vec![(0, side)],
                ..Body::default()
            };
            let load = if side == 0 { impulse } else { -impulse };
            assert_eq!(
                b.exchange(std::slice::from_ref(&row)),
                (load, row.arms[side].cross(load))
            );
        }
    }

    #[test]
    fn sliding_projects_both_tangents_and_releases_the_anchor() {
        let mut row = point();
        row.update(Vector::new(-2., -0.25, 0.5), &PARAMS, 1e-6);
        assert!(row.stick);
        let rho = row.rho;
        row.update(Vector::new(0., 3., -4.), &PARAMS, 1e-6);
        assert!(!row.stick);
        assert_eq!(row.rho, rho);
        assert!((row.frame.tangent(row.impulse).length() - 1.3).abs() < 1e-14);
        row.update(Vector::new(10., 0., 0.), &PARAMS, 1e-6);
        assert_eq!(row.impulse, Vector::ZERO);
    }

    #[test]
    fn frictionless_support_has_no_tangential_curvature() {
        let mut s = Session::default();
        s.nodes.resize_with(2, Body::default);
        let a = &mut s.nodes[0];
        a.free.linvel = -Vector::Z;
        a.velocity = a.free;
        a.inertia = Some(Inertia {
            mass: 1.,
            columns: [Vector::X, Vector::Y, Vector::Z],
        });
        a.rows.push((0, 0));
        s.slots.push(0);
        s.contacts.push(Contact {
            arms: [Vector::X - Vector::Z, Vector::ZERO],
            friction: 0.,
            ..point()
        });
        s.iterate(&PARAMS, 1. / 240.);
        assert_eq!(s.nodes[0].velocity.linvel.x, 0.);
        assert!((s.nodes[0].velocity.angvel.y + 1. / 3.).abs() < 1e-15);
        assert!(!s.contacts[0].stick);
    }

    #[test]
    fn separating_motion_releases_the_multiplier_without_attraction() {
        let mut s = Session::default();
        s.nodes.resize_with(2, Body::default);
        s.nodes[0].velocity.linvel = 2. * Vector::Z;
        s.contacts.push(Contact {
            impulse: Vector::X,
            rho: Vector::splat(2.),
            ..point()
        });
        s.iterate(&PARAMS, 0.);
        assert_eq!(s.contacts[0].impulse, Vector::ZERO);
        assert_eq!(s.contacts[0].rho, Vector::splat(2.));
    }

    #[test]
    fn dual_update_uses_the_post_solve_point_velocity() {
        let mut s = Session::default();
        s.nodes.resize_with(2, Body::default);
        let a = &mut s.nodes[0];
        a.free.angvel = -Vector::X;
        a.velocity = a.free;
        a.inertia = Some(Inertia {
            mass: 1.,
            columns: [Vector::X, Vector::Y, Vector::Z],
        });
        a.rows.push((0, 0));
        s.slots.push(0);
        s.contacts.push(Contact {
            arms: [Vector::Y, Vector::ZERO],
            ..point()
        });
        s.iterate(&PARAMS, 0.);
        let j = s.contacts[0].impulse.x;
        assert!((j - 1. / 3.).abs() < 1e-15);
        let v = s.nodes[0].velocity;
        assert!((v.linvel.z - j).abs() < 1e-15);
        assert!((v.angvel.x + 1. - j).abs() < 1e-15);
    }
}

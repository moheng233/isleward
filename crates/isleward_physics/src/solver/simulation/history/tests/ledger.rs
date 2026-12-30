use super::{
    DVec3, Generation, Geometry, GridKey, H, Mass, Raw, Report, Revision, Simulation, SourceKey,
    StepAudit, TreeBody, plate, remote, scene, simulation, step, support,
};
use crate::{
    geometry::contact::Exclusion,
    solver::{
        ContactDiagnostic,
        audit::{ContactRow, Motion},
        kernel::{
            self as r,
            pipeline::toi::{Phase, SolvedPass},
        },
        simulation::{JointDriver, MountFilter, vec3},
    },
};

fn corner(p: DVec3) -> usize {
    usize::from(p.x > 0.) + 2 * usize::from(p.y > 0.)
}

fn sign(net: &ContactDiagnostic) -> f64 {
    match (net.first, net.second) {
        (1, 2) => 1.,
        (2, 1) => -1.,
        pair => panic!("unexpected bodies {pair:?}"),
    }
}

#[derive(Clone, Copy)]
struct Row {
    carried: bool,
    loaded: bool,
    j: f64,
    warm: f64,
    tangent: DVec3,
}

struct Probe {
    starts: [Motion; 2],
    rank: usize,
    selection: Option<[Row; 4]>,
    passes: Vec<(Phase, [Row; 4])>,
}

impl Probe {
    fn sample(&self, w: &r::State, pass: Option<&SolvedPass>) -> [Row; 4] {
        let mut out = [None; 4];
        let mut pairs = w.narrow_phase.contact_pairs();
        let pair = pairs.next().unwrap();
        assert!(pairs.next().is_none());
        let colliders = [pair.collider1, pair.collider2].map(|h| &w.colliders[h]);
        let sides = colliders.map(|c| c.geometry.as_ref().unwrap().view());
        let ids = colliders.map(|c| w.bodies[c.parent().unwrap()].id);
        let load = usize::from(ids[0] != 2);
        let deck = 1 - load;
        assert_eq!([ids[deck], ids[load]], [1, 2]);
        for (ordinal, m) in pair.solver_manifolds().iter().enumerate() {
            for (row, sc) in m.data.solver_contacts.iter().enumerate() {
                let id = sc.contact_indices()[0] as usize;
                if let Some(pass) = pass {
                    assert!(m.data.graph_pos.is_some());
                    assert_eq!(
                        pass.rows
                            .iter()
                            .filter(|p| {
                                (p.edge, p.ordinal, p.row, usize::from(p.point))
                                    == (0, ordinal, row, id)
                            })
                            .count(),
                        1
                    );
                }
                let key = pair.current_row(sides, ordinal, id).unwrap();
                for (side, part, index) in [(deck, 10, self.rank), (load, 90, 0)] {
                    assert_eq!(key.site.raw[side], Raw(index));
                    assert_eq!(
                        key.site.source[side],
                        Some(SourceKey::Part { part, piece: 0 })
                    );
                }
                let d = m.points[id].data;
                let arms = [vec3(d.solver_dp1), vec3(d.solver_dp2)];
                let local = key.site.point.local;
                let i = corner(local[load]);
                let (a, b, mid) = anchors(i, self.starts);
                assert!(local[deck].distance(a) < 1e-6 && local[load].distance(b) < 1e-6);
                assert!(arms[deck].distance(mid) < 1e-6);
                assert!((self.starts[1].center + arms[load]).distance(mid) < 1e-6);
                if pass.is_none() {
                    assert_eq!((d.impulse, d.tangent_impulse.norm_squared()), (0., 0.));
                    assert!(!d.loaded);
                }
                assert_eq!(d.loaded, d.impulse > 0.);
                let item = Row {
                    carried: sc.was_loaded(),
                    loaded: d.loaded,
                    j: d.impulse,
                    warm: d.warmstart_impulse,
                    tangent: vec3(d.warmstart_tangent_world) * if load == 0 { 1. } else { -1. },
                };
                assert!(out[i].replace(item).is_none());
            }
        }
        out.map(Option::unwrap)
    }
}

impl r::PhysicsHooks for Probe {
    fn exclusion(&self, _: [usize; 2]) -> Option<Exclusion> {
        None
    }
}

impl JointDriver for Probe {
    fn mount_filter(&self, _: usize) -> Option<MountFilter> {
        None
    }

    fn prepare(&mut self, w: &mut r::State, handles: &[r::RigidBodyHandle]) -> Result<(), String> {
        ().prepare(w, handles)
    }

    fn before_step(&mut self, _: &mut r::State, dt: f64) {
        assert_eq!(dt, H);
    }

    fn before_impact(&mut self, w: &r::State, time: f64) {
        assert_eq!(time, 0.);
        assert!(self.selection.is_none());
        self.selection = Some(self.sample(w, None));
    }

    fn after_pass(&mut self, w: &r::State, pass: &SolvedPass, _: &[ContactDiagnostic]) {
        assert_eq!(pass.window.time, 0.);
        let duration = if pass.phase == Phase::Impact { 0. } else { H };
        assert_eq!(
            (pass.window.external_dt, pass.window.drift_dt),
            (duration, duration)
        );
        assert_eq!(pass.rows.len(), 4);
        self.passes.push((pass.phase, self.sample(w, Some(pass))));
    }
}

// 旧片零间隙，解析角点已同时给出两侧局部锚，不用新片见证反推旧点。
fn anchors(index: usize, starts: [Motion; 2]) -> (DVec3, DVec3, DVec3) {
    let a = DVec3::new((index & 1) as f64 - 0.5, (index >> 1) as f64 - 0.5, 0.);
    let b = a - 0.5 * DVec3::Z;
    (
        a,
        b,
        0.5 * (starts[0].pose.point(a) + starts[1].pose.point(b)),
    )
}

fn check_phase(rows: &[ContactRow], before: Motion, solved: Motion, kg: f64) -> (DVec3, DVec3) {
    assert_eq!(rows.len(), 4);
    let mut j = DVec3::ZERO;
    let mut l = DVec3::ZERO;
    for row in rows {
        let net = row.net;
        assert_eq!(net.time, 0.);
        let impulse = sign(&net) * (net.normal * net.normal_impulse + net.friction_impulse);
        j += impulse;
        l += (net.point - before.center).cross(impulse);
    }
    assert!(j.z > 0.);
    let dp = kg * (solved.linear - before.linear);
    let dl = (kg / 6.) * (solved.angular - before.angular);
    assert!(j.distance(dp) < 1e-10, "J={j:?} Δp={dp:?}");
    assert!(l.distance(dl) < 1e-10, "L={l:?} ΔL={dl:?}");
    (j, l)
}

pub(super) enum Case {
    ReboundImpact,
    ColdImpact,
    ContinuousKick,
}

pub(super) fn verify(
    s: &mut Simulation,
    bodies: &mut [TreeBody; 2],
    old: &[ContactRow],
    case: Case,
) {
    let (rank, hot, split) = match case {
        Case::ReboundImpact => (1, true, true),
        Case::ColdImpact => (0, false, true),
        Case::ContinuousKick => (1, true, false),
    };
    let load = usize::from(bodies[0].id != 2);
    let deck = 1 - load;
    if split {
        // 明确让一条边入射；对称承压不再留下使两角闭合的残余角速度。
        bodies[load].angular = DVec3::Y * 0.001;
    }
    let start = Motion::snapshot(bodies);
    let starts = [start[deck], start[load]];
    let kg = bodies[load].mass.kg;
    let gravity = bodies[load].gravity;
    let closing = (0..4)
        .filter(|&i| {
            let arm = anchors(i, starts).2 - starts[1].center;
            (starts[1].linear + starts[1].angular.cross(arm)).z < 0.
        })
        .count();
    assert_eq!(closing, if split { 2 } else { 0 });
    let mut probe = Probe {
        starts,
        rank,
        selection: None,
        passes: Vec::new(),
    };
    let mut audit = StepAudit::default();
    s.advance(bodies, H, &mut probe, &mut Report::Audit(&mut audit))
        .unwrap();
    let n = if split { 2 } else { 1 };
    assert_eq!(probe.passes.len(), n);
    assert_eq!(probe.selection.is_some(), split);
    assert_eq!(audit.substeps.len(), 2);
    let end = &audit.substeps[1];
    assert_eq!((end.time, end.external_dt, end.drift_dt), (H, 0., 0.));
    assert!(end.rows.is_empty() && end.impact.is_none());
    assert_eq!(end.incoming, Motion::snapshot(bodies));
    let sub = &audit.substeps[0];
    assert_eq!(sub.incoming, start);
    assert_eq!((sub.time, sub.external_dt, sub.drift_dt), (0., H, H));
    assert_eq!(sub.rows.len(), 4 * n);
    assert_eq!((s.stats().solves, s.stats().contacts), (n, 4 * n));
    assert_eq!(s.stats().warm_rows, if hot && !split { 4 } else { 0 });
    assert_eq!(old.len(), 4);
    let mut prior = [None; 4];
    for row in old {
        let i = corner(row.net.point);
        assert_eq!(row.leaves, [0, 0]);
        assert!(row.net.point.distance(anchors(i, starts).0) < 1e-6);
        assert!(row.net.normal_impulse > 0.);
        assert!(prior[i].replace(row.net).is_none());
    }
    let prior = prior.map(Option::unwrap);
    let normal = prior.map(|r| if hot { r.normal_impulse } else { 0. });
    let tangent = prior.map(|r| {
        if hot {
            sign(&r) * r.friction_impulse
        } else {
            DVec3::ZERO
        }
    });
    if let Some(selected) = probe.selection {
        for (i, row) in selected.into_iter().enumerate() {
            assert_eq!(row.carried, hot);
            assert!((normal[i] - row.warm).abs() < 1e-9);
            assert!(tangent[i].distance(row.tangent) < 1e-9);
            if !hot {
                assert_eq!((row.warm, row.tangent), (0., DVec3::ZERO));
            }
        }
    }
    assert_eq!(sub.impact.is_some(), split);
    let mut j = DVec3::ZERO;
    let mut l = DVec3::ZERO;
    let mut loaded = [hot; 4];
    let mut v = starts[1];
    for (index, &(phase, state)) in probe.passes.iter().enumerate() {
        let impact = split && index == 0;
        assert_eq!(phase, if impact { Phase::Impact } else { Phase::Kick });
        let (before, after) = if impact {
            let first = sub.impact.as_ref().unwrap();
            assert_eq!(first.rows, 0..4);
            assert_eq!(first.before[load], v);
            (v, first.solved[load])
        } else {
            assert!(sub.free[load].applied && !sub.free[deck].applied);
            assert_eq!(sub.free[load].external_linear, gravity * H);
            assert!((sub.before[load].linear - v.linear).distance(gravity * H) < 1e-12);
            assert!(sub.before[load].angular.distance(v.angular) < 1e-12);
            (sub.before[load], sub.solved[load])
        };
        let rows = &sub.rows[4 * index..4 * (index + 1)];
        assert_eq!(rows.len(), old.len());
        let mut seen = [false; 4];
        for row in rows {
            let i = corner(row.net.point);
            assert!(!std::mem::replace(&mut seen[i], true));
            assert_eq!(usize::from(row.net.first != 1), deck);
            assert_eq!(row.leaves[deck], probe.rank);
            assert_eq!(row.leaves[load], 0);
            let (_, _, mid) = anchors(i, starts);
            assert!(row.net.point.distance(mid) < 1e-6);
            let delta = row.net.point - prior[i].point;
            assert!((delta.z - 0.5 * (starts[1].center.z - 0.5)).abs() < 1e-10);
            let d = state[i];
            assert_eq!(d.carried, loaded[i]);
            assert_eq!(d.j, row.net.normal_impulse);
            if hot && !split {
                assert!((normal[i] - row.seed_normal).abs() < 1e-9);
                assert!(tangent[i].distance(sign(&row.net) * row.seed_friction) < 1e-9);
            } else {
                assert_eq!((row.seed_normal, row.seed_friction), (0., DVec3::ZERO));
            }
            if impact || !d.loaded {
                assert_eq!((d.warm, d.tangent), (0., DVec3::ZERO));
            } else {
                assert!((d.warm - d.j).abs() < 1e-9);
                assert!(
                    d.tangent
                        .distance(sign(&row.net) * row.net.friction_impulse)
                        < 1e-9
                );
            }
            loaded[i] = d.loaded;
        }
        let (dp, dl) = check_phase(rows, before, after, kg);
        let installed = probe
            .selection
            .filter(|_| impact)
            .map(|items| items.iter().map(|r| r.warm).sum::<f64>());
        let applied: f64 = rows.iter().map(|r| r.seed_normal).sum();
        let stored: f64 = state.iter().map(|r| r.warm).sum();
        let carried = state.iter().filter(|d| d.carried).count();
        let loaded_count = loaded.iter().filter(|&&x| x).count();
        let dz = rows[0].net.point.z - prior[corner(rows[0].net.point)].point.z;
        eprintln!(
            "rank={} load={load} kg={kg} {phase:?} rows={} installed={installed:?} applied={applied} stored={stored} carried={carried} loaded={loaded_count} J={dp:?} L={dl:?} raw_dz={dz}",
            probe.rank,
            rows.len()
        );
        j += dp;
        l += dl;
        v = after;
    }
    assert_eq!(audit.external[load], (2, kg * gravity * H));
    assert!(j.distance(kg * (v.linear - starts[1].linear - gravity * H)) < 1e-10);
    assert!(l.distance((kg / 6.) * (v.angular - starts[1].angular)) < 1e-10);
    let measured = kg * (bodies[load].linear - starts[1].linear - gravity * H);
    assert!(
        j.distance(measured) < 1e-9,
        "J={j:?}, measured={measured:?}"
    );
    assert!(l.distance((kg / 6.) * (bodies[load].angular - starts[1].angular)) < 1e-10);
}

#[test]
fn phase_ledger_cross_checks_the_reordered_and_recreated_supports() {
    for one in [false, true] {
        for reversed in [false, true] {
            let mut s = simulation();
            let mut bodies = scene(one);
            if reversed {
                bodies.reverse();
            }
            let first = step(&mut s, &mut bodies);
            let deck = &mut bodies[usize::from(reversed)];
            let mut parts = vec![(5, 0, remote(-10.)), (10, 0, support(1.))];
            if !one {
                parts.push((20, 0, remote(8.)));
            }
            deck.colliders = Geometry::default().sourced_tree(
                GridKey(1),
                Revision::new(2),
                Generation(1),
                parts,
                Some((&deck.colliders, &[5])),
            );
            bodies.reverse();
            let load = &mut bodies[usize::from(reversed)];
            load.linear = DVec3::ZERO;
            load.angular = DVec3::ZERO;
            eprintln!("continuous one={one} reversed={reversed}");
            verify(
                &mut s,
                &mut bodies,
                &first.substeps[0].rows,
                Case::ContinuousKick,
            );
        }
    }
    for (generation, version, thickness, mass, fork) in [
        (2, 2, 1., 1., false),
        (1, 3, 1., 1., false),
        (1, 2, 2., 1., false),
        (1, 2, 1., 2., false),
        (1, 2, 1., 1., true),
    ] {
        let mut s = simulation();
        let mut bodies = scene(false);
        bodies.reverse();
        let first = step(&mut s, &mut bodies);
        let branch = plate(false);
        let base = if fork { &branch } else { &bodies[1].colliders };
        bodies[1].colliders = Geometry::default().sourced_tree(
            GridKey(1),
            Revision::new(version),
            Generation(generation),
            [(10, 0, support(thickness)), (20, 0, remote(8.))],
            Some((base, &[10])),
        );
        let half = DVec3::splat(0.5);
        bodies[0].mass = Mass::cuboid(-half, half, mass);
        eprintln!(
            "reverse generation={generation} version={version} thickness={thickness} mass={mass} fork={fork}"
        );
        verify(
            &mut s,
            &mut bodies,
            &first.substeps[0].rows,
            Case::ColdImpact,
        );
    }
}

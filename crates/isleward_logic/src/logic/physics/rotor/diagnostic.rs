use super::*;
use std::io::{self, Write};

pub(super) enum Stage {
    Receive(u64),
    Assemble(u64),
    Project,
    Advance,
    Finish,
}

impl Physics {
    #[cold]
    pub(super) fn log_failure(&self, stage: Stage, bodies: &[TreeBody], error: &str) {
        let _ = self.write_failure(io::stderr().lock(), stage, bodies, error);
    }

    pub(super) fn write_failure(
        &self,
        mut out: impl Write,
        stage: Stage,
        bodies: &[TreeBody],
        error: &str,
    ) -> io::Result<()> {
        let ships = &self.shafts.ships;
        let stamp = ships.first().map(|s| s.stamp().tick);
        let (tick, name) = match stage {
            Stage::Receive(t) => (Some(t), "receive"),
            Stage::Assemble(t) => (Some(t), "assemble"),
            Stage::Project => (stamp, "project_inputs"),
            Stage::Advance => (stamp, "advance_mixed"),
            // advance_mixed 成功时船已换到下一刻，但角色回写仍属于本刻。
            Stage::Finish => (stamp.and_then(|t| t.checked_sub(1)), "project_player"),
        };
        let tick = tick.map_or_else(|| "unknown".into(), |t| t.to_string());
        writeln!(
            out,
            "[rotor] tick={tick} stage={name} error={error} axes={} bodies={}",
            self.rotors.axes.len() + self.rotors.gangways.len(),
            bodies.len()
        )?;
        let mut members = BTreeMap::new();
        let mut states = BTreeMap::new();
        // 投影后的广义速度还未回写到发布用的 RotorState 和 bodies。
        if matches!(stage, Stage::Advance) {
            for ship in ships.iter().filter(|s| !s.members().is_empty()) {
                states.extend(ship.states());
                members.extend(assembly(ship).map(|b| (b.id, b)));
            }
        } else {
            let axes = self
                .rotors
                .axes
                .values()
                .map(|r| [r.base.local, r.head.local]);
            let gangways = self
                .rotors
                .gangways
                .values()
                .map(|g| [g.base.local, g.state.head.local]);
            for id in axes.chain(gangways).flatten() {
                if let Ok(i) = bodies.binary_search_by_key(&id, |b| b.id) {
                    members.insert(id, &bodies[i]);
                }
            }
        }
        for g in self.rotors.gangways.values() {
            let head = g.state.head.local;
            let state = states.get(&head).copied().unwrap_or(State {
                angle: g.state.angle,
                speed: g.state.speed,
            });
            writeln!(
                out,
                "[gangway] base={} head={head} stow={} pivot_cell={:?} angle_rad={:?} speed_rad_s={:?}",
                g.base.local,
                g.state.stow,
                g.pivot.to_array(),
                state.angle,
                state.speed
            )?;
        }
        for r in self.rotors.axes.values() {
            let (base, head) = (r.base.local, r.head.local);
            let state = states.get(&head).copied().unwrap_or(State {
                angle: r.angle,
                speed: r.rpm * TAU / 60.,
            });
            write!(
                out,
                "[rotor] key={:?} base={base} head={head} powered={} target_rpm={} angle_rad={:?} speed_rad_s={:?}",
                r.key, r.powered, r.target_rpm, state.angle, state.speed
            )?;
            if let (Some(base), Some(head)) = (members.get(&base), members.get(&head)) {
                let hub = DVec3::new(1., 1., 0.) * (0.5 * f64::from(ROTOR_WIDTH) * CELL);
                let pivot = base.pose.local(head.pose.point(hub)) / CELL;
                let rest = base.pose.rotation.conjugate()
                    * head.pose.rotation
                    * DQuat::from_rotation_z(-state.angle);
                let grid = |v: DVec3| v.round().as_ivec3().to_array();
                write!(
                    out,
                    " pivot_cell={:?} axis={:?} mount_x={:?}",
                    grid(pivot),
                    grid(rest * DVec3::Z),
                    grid(rest * DVec3::X)
                )?;
            }
            if let Some(bounds) = self
                .projection
                .debug_boundary(r.head)
                .and_then(|b| b.body.colliders.bounds())
            {
                write!(
                    out,
                    " head_local_m={:?}..{:?}",
                    bounds.min.to_array(),
                    bounds.max.to_array()
                )?;
            }
            writeln!(out)?;
        }
        for (id, b) in members {
            writeln!(
                out,
                "[rotor] body={id} mass_kg={:?} leaves={} origin_m={:?} rotation_xyzw={:?} com_local_m={:?} linear_m_s={:?} angular_rad_s={:?} gravity_m_s2={:?}",
                b.mass.kg,
                b.colliders.len(),
                b.pose.translation.to_array(),
                b.pose.rotation.to_array(),
                b.mass.center.to_array(),
                b.linear.to_array(),
                b.angular.to_array(),
                b.gravity.to_array()
            )?;
        }
        Ok(())
    }
}

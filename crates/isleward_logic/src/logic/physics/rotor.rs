use super::*;
use crate::material::STEEL_PANEL;
use glam::{DMat3, DQuat};
use isleward_defs::ROTOR_WIDTH;
use isleward_physics::solver::{
    articulation::{Articulation, Joint, Ship, Stamp, advance_mixed},
    revolute::{Drive, Error, Link, Mount, State},
};
use std::f64::consts::TAU;
use std::sync::LazyLock;
use voxel::Shape;

mod diagnostic;
#[cfg(test)]
mod tests;

use diagnostic::Stage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotorCommand {
    pub base: SpatialId,
    pub key: PartKey,
    pub powered: bool,
    pub target_rpm: i16,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorState {
    pub base: SpatialId,
    pub key: PartKey,
    pub head: SpatialId,
    pub has_direct_mounts: bool,
    pub angle: f64,
    pub rpm: f64,
    pub target_rpm: i16,
    pub powered: bool,
    pub load_n: f64,
    pub power_w: f64,
    pub energy_j: f64,
}

#[derive(Default, Clone)]
pub(in crate::logic) struct Rotors {
    pub(super) axes: BTreeMap<PartKey, RotorState>,
    pub(super) heads: BTreeMap<SpatialId, PartKey>,
}

impl Rotors {
    pub(super) fn is_head(&self, id: SpatialId) -> bool {
        self.heads.contains_key(&id)
    }

    pub(in crate::logic) fn connected(&self, id: SpatialId) -> bool {
        self.is_head(id) || self.axes.values().any(|r| r.base == id)
    }

    pub(super) fn insert(&mut self, base: SpatialId, key: PartKey, head: SpatialId) {
        self.heads.insert(head, key);
        self.axes.insert(
            key,
            RotorState {
                base,
                key,
                head,
                has_direct_mounts: false,
                angle: 0.,
                rpm: 0.,
                target_rpm: 15,
                powered: false,
                load_n: 0.,
                power_w: 0.,
                energy_j: 0.,
            },
        );
    }
}

impl SpatialSnapshot {
    pub fn rotor(&self, key: PartKey) -> Option<RotorState> {
        self.rotors
            .axes
            .get(&key)
            .copied()
            .filter(|r| r.base == self.id)
    }

    pub fn rotor_head(&self) -> Option<RotorState> {
        let key = self.rotors.heads.get(&self.id)?;
        self.rotors.axes.get(key).copied()
    }
}

impl Physics {
    pub(in crate::logic) fn control_rotor(
        &mut self,
        c: RotorCommand,
    ) -> Result<Acceptance, String> {
        if c.target_rpm.unsigned_abs() > mechanisms::MAX_RPM as u16 {
            return Err("旋转轴目标转速超出范围".into());
        }
        let r = Arc::make_mut(&mut self.rotors)
            .axes
            .get_mut(&c.key)
            .filter(|r| r.base == c.base)
            .ok_or("旋转轴已拆除或移至其他结构")?;
        r.target_rpm = c.target_rpm;
        r.powered = c.powered;
        Ok(Acceptance {
            transaction: None,
            count: 1,
        })
    }
}

impl RotorState {
    pub fn disk_cell(c: IVec3) -> bool {
        c.z == 0 && (0..ROTOR_WIDTH).contains(&c.x) && (0..ROTOR_WIDTH).contains(&c.y)
    }
}

pub(super) fn disk_cells() -> impl Iterator<Item = IVec3> {
    (0..ROTOR_WIDTH).flat_map(|x| (0..ROTOR_WIDTH).map(move |y| IVec3::new(x, y, 0)))
}

pub(super) fn disk() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    const LAST: i32 = ROTOR_WIDTH - 1;
    for cell in disk_cells() {
        let shape = match (cell.x, cell.y) {
            (0, 0) => Shape::RampXYXNegYNeg,
            (LAST, 0) => Shape::RampXYXPosYNeg,
            (0, LAST) => Shape::RampXYXNegYPos,
            (LAST, LAST) => Shape::RampXYXPosYPos,
            _ => Shape::Full,
        };
        edit.set(cell, Symbol::from_geometry(shape.as_u8(), STEEL_PANEL))
            .unwrap();
    }
    edit.publish();
    model
}

pub(super) fn disk_colliders() -> &'static [Collider] {
    static SURFACE: LazyLock<Vec<Collider>> =
        LazyLock::new(|| Geometry::compile(&disk().snapshot(), None, density).colliders());
    &SURFACE
}

fn rest(p: &ResolvedPlacement) -> Pose {
    let [x, y, z] = p
        .orientation()
        .axes()
        .map(|a| DVec3::from_array(a.map(f64::from)));
    Pose {
        translation: (p.origin_vertex().as_dvec3() + z) * CELL,
        rotation: DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize(),
    }
}

pub(super) fn mounted_pose(base: Pose, p: &ResolvedPlacement) -> Pose {
    let rest = rest(p);
    Pose {
        translation: base.point(rest.translation),
        rotation: (base.rotation * rest.rotation).normalize(),
    }
}

#[derive(Default)]
pub(super) struct Shafts {
    pub(super) changed: bool,
    ships: Vec<Ship>,
}

fn slot(bodies: &[Body], id: u64) -> usize {
    bodies
        .binary_search_by_key(&id, |b| b.id)
        .expect("live shaft member")
}

fn fail(e: Error) -> String {
    format!("旋转轴求解失败 {e:?}")
}

fn assembly(ship: &Ship) -> impl Iterator<Item = &Body> {
    std::iter::once(ship.hull()).chain(ship.members())
}

impl Shafts {
    pub(super) fn is_empty(&self) -> bool {
        self.ships.is_empty()
    }

    pub(super) fn pending(&self, id: SpatialId) -> bool {
        self.ships
            .iter()
            .any(|s| s.hull().id == id.local && s.pending().is_some())
    }

    fn receive(&mut self, bodies: &mut [Body], tick: u64) -> Result<(), String> {
        for s in &mut self.ships {
            let stamp = s.stamp();
            if stamp.tick != tick {
                return Err("stale rotor assembly".into());
            }
            let Some(r) = s.begin(stamp).map_err(fail)? else {
                continue;
            };
            let i = slot(bodies, stamp.id);
            let b = &mut bodies[i];
            if b.mass == s.hull().mass {
                b.linear = s.hull().linear;
                b.angular = s.hull().angular;
            } else {
                // 拆合可改变质心。只有保留旧根身份的一支接收余量。
                let j = r.impulse;
                let k = j.angular + (r.point - b.center()).cross(j.linear);
                let q = b.pose.rotation;
                b.linear += j.linear / b.mass.kg;
                b.angular += q * (b.mass.inertia.inverse() * (q.conjugate() * k));
            }
        }
        Ok(())
    }

    fn project(&mut self, bodies: &mut [Body], sample_gravity: bool) -> Result<(), String> {
        let mut kicks = Vec::new();
        for ship in &mut self.ships {
            kicks.clear();
            for old in assembly(ship) {
                let new = &bodies[slot(bodies, old.id)];
                let mut dv = new.linear - old.linear;
                if sample_gravity {
                    dv += (new.gravity - ship.hull().gravity) * DT;
                }
                let dw = new.angular - old.angular;
                if dv != DVec3::ZERO || dw != DVec3::ZERO {
                    kicks.push((new.id, dv, dw));
                }
            }
            ship.apply_kicks(&kicks).map_err(fail)?;
        }
        Ok(())
    }

    fn copy_motion(&self, bodies: &mut [Body]) {
        for member in self.ships.iter().flat_map(assembly) {
            let b = &mut bodies[slot(bodies, member.id)];
            b.pose = member.pose;
            b.linear = member.linear;
            b.angular = member.angular;
            b.sleeping = member.sleeping;
        }
    }
}

impl LogicWorld {
    fn assemblies(&self, bodies: &[Body]) -> Result<Vec<Ship>, String> {
        let rotors = &self.physics.rotors;
        let mut links = BTreeMap::new();
        for r in rotors.axes.values() {
            let base = &self.entities[&r.base];
            let part = base
                .config
                .parts
                .current
                .get(r.key)
                .ok_or("missing rotor base")?;
            let home = rest(part.resolved());
            let head = &bodies[slot(bodies, r.head.local)];
            let axis = part.resolved().orientation().axes()[2];
            let joint = Joint {
                mount: Mount {
                    base_id: r.base.local,
                    axis: DVec3::from_array(axis.map(f64::from)),
                    pivot: home
                        .point(DVec3::new(1., 1., 0.) * (0.5 * f64::from(ROTOR_WIDTH) * CELL)),
                    limits: None,
                },
                motor: mechanisms::MOTOR,
                link: Link {
                    id: head.id,
                    mass: head.mass,
                    colliders: head.colliders.clone(),
                    rest: home,
                },
            };
            let state = State {
                angle: r.angle,
                speed: r.rpm * TAU / 60.,
            };
            links
                .entry(r.base.local)
                .or_insert_with(Vec::new)
                .push((joint, state));
        }
        let mut result = Vec::new();
        for b in bodies {
            let id = SpatialId {
                scope: self.ids.scope(),
                local: b.id,
            };
            if rotors.is_head(id) {
                continue;
            }
            let stamp = Stamp {
                id: b.id,
                tick: self.next_tick,
                generation: self.entities[&id].config.revision,
            };
            let mut joints = Vec::new();
            let mut states = Vec::new();
            let mut parents = vec![b.id];
            while let Some(parent) = parents.pop() {
                for (joint, state) in links.remove(&parent).into_iter().flatten() {
                    parents.push(joint.link.id);
                    states.push((joint.link.id, state));
                    joints.push(joint);
                }
            }
            let mut ship = if joints.is_empty() {
                if !b.prescribed {
                    continue;
                }
                Ship::rigid(b.clone(), stamp)
            } else {
                let rig = Articulation::new(b.id, joints).map_err(fail)?;
                if b.prescribed {
                    Ship::mounted(b.clone(), rig, stamp, &states)
                } else {
                    Ship::new(b.clone(), rig, stamp, &states)
                }
            }
            .map_err(fail)?;
            ship.begin(stamp).map_err(fail)?;
            result.push(ship);
        }
        if !links.is_empty() {
            return Err("orphaned or cyclic rotor assembly".into());
        }
        Ok(result)
    }

    pub(super) fn prepare_shafts(&mut self, bodies: &mut [Body]) -> Result<(), String> {
        self.physics
            .shafts
            .receive(bodies, self.next_tick)
            .inspect_err(|e| {
                self.physics
                    .log_failure(Stage::Receive(self.next_tick), bodies, e)
            })?;
        let shafts = &mut self.physics.shafts;
        if self.physics.rotors.axes.is_empty() {
            shafts.ships.clear();
            return Ok(());
        }
        if shafts.changed
            || shafts
                .ships
                .iter()
                .any(|s| s.hull().gravity != bodies[slot(bodies, s.hull().id)].gravity)
        {
            let ships = self.assemblies(bodies).inspect_err(|e| {
                self.physics
                    .log_failure(Stage::Assemble(self.next_tick), bodies, e)
            })?;
            self.physics.shafts = Shafts {
                ships,
                changed: false,
            };
            self.physics.shafts.copy_motion(bodies);
        }
        Ok(())
    }
}

impl Physics {
    pub(super) fn advance_shafts(
        &mut self,
        bodies: &mut [Body],
        scope: WorldId,
    ) -> Result<AdvanceResult, String> {
        self.balanced = false;
        let drives: Vec<_> = self
            .rotors
            .axes
            .values()
            .map(|r| {
                (
                    r.head.local,
                    Drive {
                        target_speed: f64::from(r.target_rpm) * TAU / 60.,
                        available_j: if r.powered {
                            mechanisms::SUPPLY_W * DT
                        } else {
                            0.
                        },
                    },
                )
            })
            .collect();
        self.shafts
            .project(bodies, true)
            .inspect_err(|e| self.log_failure(Stage::Project, bodies, e))?;
        let attached: BTreeSet<_> = self
            .shafts
            .ships
            .iter()
            .flat_map(assembly)
            .map(|b| b.id)
            .collect();
        let mut loose: Vec<_> = bodies
            .iter()
            .filter(|b| !attached.contains(&b.id))
            .cloned()
            .collect();
        let (step, mut result) = if let Some(solver) = &mut self.small_steps {
            solver.advance_mixed(
                &mut self.shafts.ships,
                &drives,
                &mut loose,
                &mut self.broad,
                self.contact_debug,
            )
        } else {
            advance_mixed(
                &mut self.shafts.ships,
                &drives,
                &mut loose,
                &mut self.broad,
                self.contact_debug,
            )
        }
        .map_err(fail)
        .inspect_err(|e| self.log_failure(Stage::Advance, bodies, e))?;
        for b in loose {
            let i = slot(bodies, b.id);
            bodies[i] = b;
        }
        self.shafts.copy_motion(bodies);
        let rotors = Arc::make_mut(&mut self.rotors);
        for a in step.axes {
            let key = rotors.heads[&SpatialId {
                scope,
                local: a.member.id,
            }];
            let axis = rotors.axes.get_mut(&key).unwrap();
            axis.angle = a.state.angle;
            axis.rpm = a.state.speed * 60. / TAU;
            axis.load_n = a.bearing.linear.length() / DT;
            axis.power_w = a.consumed_j / DT;
            axis.energy_j += a.consumed_j;
        }
        let contacts = self.contact_debug.then(|| {
            for c in step.contacts {
                result.events.push(solver::ContactSample {
                    first: c.first,
                    second: c.second,
                    time: c.time,
                    point: c.point,
                    normal: c.normal,
                    normal_impulse: c.normal_impulse,
                    friction_impulse: c.friction_impulse,
                    penetration: c.penetration,
                    supporting: false,
                });
            }
            result.events.sort_by(|a, b| a.time.total_cmp(&b.time));
            (result, false)
        });
        Ok(AdvanceResult {
            contacts,
            skipped_motion: None,
        })
    }

    pub(super) fn finish_shafts(
        &mut self,
        bodies: &mut [Body],
        scope: WorldId,
    ) -> Result<(), String> {
        if self.shafts.is_empty() {
            return Ok(());
        }
        self.shafts
            .project(bodies, false)
            .inspect_err(|e| self.log_failure(Stage::Finish, bodies, e))?;
        self.shafts.copy_motion(bodies);
        let rotors = Arc::make_mut(&mut self.rotors);
        for (local, state) in self.shafts.ships.iter().flat_map(Ship::states) {
            let key = rotors.heads[&SpatialId { scope, local }];
            rotors.axes.get_mut(&key).unwrap().rpm = state.speed * 60. / TAU;
        }
        Ok(())
    }
}

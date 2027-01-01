use super::*;
use crate::material::STEEL_PANEL;
use glam::{DMat3, DQuat};
use isleward_defs::ROTOR_WIDTH;
use isleward_physics::broad_phase::Aabb;
use isleward_physics::geometry::boundary::SourceKey;
use isleward_physics::solver::{
    articulation::{Articulation, Joint, PointResponse, Ship, Stamp},
    revolute::{Drive, Error, Mount, State, TreeLink},
};
#[cfg(test)]
use isleward_physics::{Body, solver::revolute::Link};
use std::f64::consts::TAU;
use std::sync::LazyLock;
use voxel::Shape;

mod diagnostic;
mod gangway;
#[cfg(test)]
mod recoil;
#[cfg(test)]
mod tests;

use diagnostic::Stage;
pub use gangway::GangwayState;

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
    gangways: BTreeMap<SpatialId, gangway::Gangway>,
}

impl Rotors {
    pub(super) fn is_empty(&self) -> bool {
        self.axes.is_empty() && self.gangways.is_empty()
    }

    pub(super) fn is_head(&self, id: SpatialId) -> bool {
        self.heads.contains_key(&id) || self.gangways.contains_key(&id)
    }

    pub(in crate::logic) fn connected(&self, id: SpatialId) -> bool {
        self.is_head(id) || self.axes.values().any(|r| r.base == id) || self.gangway(id).is_some()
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

pub(super) fn disk_colliders() -> &'static LocalTree {
    static DISK: LazyLock<LocalTree> = LazyLock::new(|| {
        Geometry::compile(&disk().snapshot(), None, density).collision_tree(std::iter::empty())
    });
    &DISK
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
    ships: Vec<Ship<LocalTree>>,
}

fn slot(bodies: &[TreeBody], id: u64) -> usize {
    bodies
        .binary_search_by_key(&id, |b| b.id)
        .expect("live shaft member")
}

fn fail(e: Error) -> String {
    format!("旋转轴求解失败 {e:?}")
}

fn assembly(ship: &Ship<LocalTree>) -> impl Iterator<Item = &TreeBody> {
    std::iter::once(ship.hull()).chain(ship.members())
}

impl Shafts {
    pub(super) fn is_empty(&self) -> bool {
        self.ships.is_empty()
    }

    pub(super) fn point_response(
        &self,
        rotors: &Rotors,
        member: SpatialId,
        point: DVec3,
        axis: DVec3,
        bodies: &[TreeBody],
    ) -> Result<Option<PointResponse>, String> {
        let mut root = member;
        while let Some(parent) = rotors
            .heads
            .get(&root)
            .map(|key| rotors.axes[key].base)
            .or_else(|| rotors.gangways.get(&root).map(|g| g.base))
        {
            root = parent;
        }
        // assemblies 按有序根创建，单独的动态体不在船表中。
        let ship = self
            .ships
            .binary_search_by_key(&root.local, |ship| ship.hull().id)
            .ok()
            .map(|slot| &self.ships[slot])
            .filter(|ship| !ship.members().is_empty());
        match ship {
            Some(ship) => {
                #[cfg(test)]
                let observe = recoil::observe(ship, bodies, member.local, point);
                let response = ship
                    .point_response(member.local, point, axis, bodies)
                    .map_err(fail)?;
                #[cfg(test)]
                observe(response);
                Ok(Some(response))
            }
            None if root == member => Ok(None),
            None => Err("missing rotor assembly".into()),
        }
    }

    fn receive(&mut self, tick: u64) -> Result<(), String> {
        for s in &mut self.ships {
            let stamp = s.stamp();
            if stamp.tick != tick {
                return Err("stale rotor assembly".into());
            }
            s.begin(stamp).map_err(fail)?;
        }
        Ok(())
    }

    fn project(&mut self, bodies: &mut [TreeBody], sample_gravity: bool) -> Result<(), String> {
        let mut kicks = Vec::new();
        let mut gravity = Vec::new();
        for ship in &mut self.ships {
            kicks.clear();
            gravity.clear();
            for old in assembly(ship) {
                let new = &bodies[slot(bodies, old.id)];
                if sample_gravity && new.gravity != old.gravity {
                    gravity.push((new.id, new.gravity));
                }
                let dv = new.linear - old.linear;
                let dw = new.angular - old.angular;
                if dv != DVec3::ZERO || dw != DVec3::ZERO {
                    kicks.push((new.id, dv, dw));
                }
            }
            for &(id, acceleration) in &gravity {
                ship.set_gravity(id, acceleration).map_err(fail)?;
            }
            ship.apply_kicks(&kicks).map_err(fail)?;
            #[cfg(test)]
            if sample_gravity {
                recoil::projected(ship);
            }
        }
        Ok(())
    }

    fn copy_motion(&self, bodies: &mut [TreeBody]) {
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
    fn assemblies(&self, bodies: &[TreeBody]) -> Result<Vec<Ship<LocalTree>>, String> {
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
            let parent = &base
                .simulation
                .rigid
                .as_ref()
                .ok_or("missing rotor body")?
                .body
                .colliders;
            let housing = SourceKey::Part {
                part: r.key.as_u64(),
                piece: 0,
            };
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
                link: TreeLink {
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
            links.entry(r.base.local).or_insert_with(Vec::new).push((
                joint,
                state,
                Some((parent, housing)),
            ));
        }
        for g in rotors.gangways.values() {
            let body = &bodies[slot(bodies, g.state.head.local)];
            let (joint, state) = g.joint(body);
            links
                .entry(g.base.local)
                .or_default()
                .push((joint, state, None));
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
            let mut housings = Vec::new();
            let mut parents = vec![b.id];
            while let Some(parent) = parents.pop() {
                for (joint, state, interface) in links.remove(&parent).into_iter().flatten() {
                    parents.push(joint.link.id);
                    states.push((joint.link.id, state));
                    if let Some((tree, housing)) = interface {
                        housings.push((joint.link.id, tree, housing));
                    }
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
            let disk = Aabb {
                min: DVec3::ZERO,
                max: IVec3::new(ROTOR_WIDTH, ROTOR_WIDTH, 1).as_dvec3() * CELL,
            };
            for (id, tree, housing) in housings {
                ship.set_sourced_mount_interface(id, tree, housing, disk)
                    .map_err(fail)?;
            }
            ship.begin(stamp).map_err(fail)?;
            result.push(ship);
        }
        if !links.is_empty() {
            return Err("orphaned or cyclic rotor assembly".into());
        }
        Ok(result)
    }

    pub(super) fn receive_shafts(&mut self, bodies: &[TreeBody]) -> Result<(), String> {
        self.physics
            .shafts
            .receive(self.next_tick)
            .inspect_err(|e| {
                self.physics
                    .log_failure(Stage::Receive(self.next_tick), bodies, e)
            })
    }

    pub(super) fn prepare_shafts(&mut self, bodies: &mut [TreeBody]) -> Result<(), String> {
        if self.physics.rotors.is_empty() {
            self.physics.shafts.ships.clear();
        } else if self.physics.shafts.changed {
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
        self.physics.broad.set_mounts(&self.physics.shafts.ships);
        Ok(())
    }
}

impl Physics {
    pub(super) fn advance_shafts(
        &mut self,
        bodies: &mut [TreeBody],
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
            .chain(
                self.rotors
                    .gangways
                    .values()
                    .map(|g| (g.state.head.local, g.drive(self.player))),
            )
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
        let (step, result) = self
            .small_steps
            .advance_mixed(
                &mut self.shafts.ships,
                &drives,
                &mut loose,
                &mut self.broad,
                self.contact_debug.enabled(),
            )
            .map_err(fail)
            .inspect_err(|e| self.log_failure(Stage::Advance, bodies, e))?;
        for b in loose {
            let i = slot(bodies, b.id);
            bodies[i] = b;
        }
        self.shafts.copy_motion(bodies);
        let rotors = Arc::make_mut(&mut self.rotors);
        for a in step.axes {
            let member = SpatialId {
                scope,
                local: a.member.id,
            };
            if let Some(g) = rotors.gangways.get_mut(&member) {
                g.observe(a.state, self.player);
                continue;
            }
            let key = rotors.heads[&member];
            let axis = rotors.axes.get_mut(&key).unwrap();
            axis.angle = a.state.angle;
            axis.rpm = a.state.speed * 60. / TAU;
            axis.load_n = a.bearing.linear.length() / DT;
            axis.power_w = a.consumed_j / DT;
            axis.energy_j += a.consumed_j;
        }
        let contacts = self.contact_debug.enabled().then_some((result, false));
        Ok(AdvanceResult {
            contacts,
            skipped_motion: None,
        })
    }

    pub(super) fn finish_shafts(
        &mut self,
        bodies: &mut [TreeBody],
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
            let member = SpatialId { scope, local };
            if let Some(g) = rotors.gangways.get_mut(&member) {
                g.state.speed = state.speed;
                continue;
            }
            let key = rotors.heads[&member];
            rotors.axes.get_mut(&key).unwrap().rpm = state.speed * 60. / TAU;
        }
        Ok(())
    }
}

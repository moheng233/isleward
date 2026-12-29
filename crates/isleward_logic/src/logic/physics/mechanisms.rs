use super::{
    CELL, DT, LocalTree, LogicWorld, Pose, SpatialId, SpatialSnapshot, Symbol, TreeBody, VoxelModel,
};
use crate::material::{OAK, ROCK, STEEL_PANEL, TIMBER_PANEL};
use glam::{DVec3, IVec3};
use isleward_physics::solver::{
    articulation::{Articulation, GroupStep, Joint, Ship, Stamp, advance_group},
    revolute::{Drive, Error, Motor, Mount, State, TreeLink},
};
use std::f64::consts::TAU;

pub const MAX_RPM: i16 = 30;
pub const PIVOT: DVec3 = DVec3::new(2., 2., 0.75);
pub const STEP_SECONDS: f64 = DT;
pub(super) const MOTOR: Motor = Motor {
    max_torque: 360.,
    loss_w_per_nm2: 0.001,
};
pub(super) const SUPPLY_W: f64 = 1800.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coupling {
    Free,
    Bearing,
    Motor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cargo {
    Timber,
    Steel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    pub coupling: Coupling,
    pub rpm: i16,
    pub powered: bool,
    pub cargo: Option<Cargo>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Meter {
    pub tick: u64,
    pub rpm: f64,
    pub torque_nm: f64,
    pub load_n: f64,
    pub power_w: f64,
    pub energy_j: f64,
    pub payload_kg: f64,
    pub contact_ns: f64,
}

pub struct Bench {
    world: LogicWorld,
    base: SpatialId,
    plate: SpatialId,
    cargo: Option<SpatialId>,
    ships: Vec<Ship<LocalTree>>,
    input: Input,
    meter: Meter,
}

fn model(size: IVec3, material: impl Fn(i32, i32, i32) -> Option<u8>) -> VoxelModel {
    let mut result = VoxelModel::empty();
    let mut edit = result.begin_edit();
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                if let Some(m) = material(x, y, z) {
                    edit.set(IVec3::new(x, y, z), Symbol::cube(m)).unwrap();
                }
            }
        }
    }
    edit.publish();
    result
}

fn pedestal() -> VoxelModel {
    model(IVec3::new(32, 32, 8), |x, y, z| {
        let a = x.min(31 - x);
        let b = y.min(31 - y);
        match z {
            0 => Some(ROCK),
            1 if a.min(b) == 0 || a.max(b) < 3 => Some(STEEL_PANEL),
            1 => Some(OAK),
            2..=3 if a.min(b) >= 10 => Some(STEEL_PANEL),
            4..=7 if a.min(b) >= 12 => Some(if z == 6 { TIMBER_PANEL } else { STEEL_PANEL }),
            _ => None,
        }
    })
}

fn table() -> VoxelModel {
    model(IVec3::new(16, 16, 2), |x, y, z| {
        let a = x.min(15 - x);
        let b = y.min(15 - y);
        Some(match (a, b, z) {
            (0, 6.., 1) | (6.., 0, 1) => OAK,
            (0, _, _) | (_, 0, _) | (6.., 6.., _) => STEEL_PANEL,
            (_, _, 0) => OAK,
            _ => TIMBER_PANEL,
        })
    })
}

fn at(translation: DVec3) -> Pose {
    Pose {
        translation,
        ..Pose::IDENTITY
    }
}

impl Bench {
    pub fn new() -> Result<Self, String> {
        let mut world = LogicWorld::default();
        let base = world.spawn(pedestal(), at(-2. * CELL * DVec3::Z))?;
        world.enable_island(base, IVec3::ZERO, DVec3::ZERO)?;
        let plate = world.spawn_rigid(table(), at(PIVOT - DVec3::new(1., 1., 0.)), DVec3::ZERO)?;
        Ok(Self {
            world,
            base,
            plate,
            cargo: None,
            ships: Vec::new(),
            input: Input {
                coupling: Coupling::Motor,
                rpm: 15,
                powered: false,
                cargo: None,
            },
            meter: Meter::default(),
        })
    }

    pub fn input(&self) -> Input {
        self.input
    }
    pub fn meter(&self) -> Meter {
        self.meter
    }
    pub fn snapshots(&self) -> Vec<SpatialSnapshot> {
        self.world.snapshots()
    }

    fn body(&self, id: SpatialId) -> TreeBody {
        let mut b = self.world.physics.projection.body(id).unwrap().clone();
        b.gravity = self.world.gravity(b.center());
        b
    }

    fn stamp(&self, id: SpatialId) -> Stamp {
        Stamp {
            id: id.get(),
            generation: self.world.next_tick,
            tick: self.world.next_tick,
        }
    }

    fn assemble(&self, coupling: Coupling) -> Result<Vec<Ship<LocalTree>>, Error> {
        let root = self.body(self.base);
        let plate = self.body(self.plate);
        let stamp = self.stamp(self.base);
        if coupling == Coupling::Free {
            return Ok(vec![
                Ship::rigid(root, stamp)?,
                Ship::rigid(plate, self.stamp(self.plate))?,
            ]);
        }
        // 安装位只允许轴向自转，不能用装配吸附抹掉自由件的偏移和横向速度。
        if (plate.pose.point(DVec3::new(1., 1., 0.)) - PIVOT).length() > 1e-10
            || (plate.pose.rotation * DVec3::Z - DVec3::Z).length() > 1e-10
            || plate.linear.length() > 1e-10
            || plate.angular.truncate().length() > 1e-10
        {
            return Err(Error::Mount);
        }
        let joint = Joint {
            mount: Mount {
                base_id: root.id,
                pivot: root.pose.local(PIVOT),
                axis: DVec3::Z,
                limits: None,
            },
            motor: MOTOR,
            link: TreeLink {
                id: plate.id,
                mass: plate.mass,
                colliders: plate.colliders,
                rest: Pose {
                    translation: root.pose.local(plate.pose.translation),
                    rotation: plate.pose.rotation,
                },
            },
        };
        let rig = Articulation::new(root.id, vec![joint])?;
        let state = State {
            angle: 0.,
            speed: plate.angular.z,
        };
        Ok(vec![Ship::mounted(root, rig, stamp, &[(plate.id, state)])?])
    }

    fn solve(
        &mut self,
        input: Input,
        cargo: Option<SpatialId>,
    ) -> Result<GroupStep<LocalTree>, Error> {
        if self.ships.is_empty()
            || (input.coupling != Coupling::Free && self.input.coupling == Coupling::Free)
        {
            self.ships = self.assemble(input.coupling)?;
        } else if input.coupling == Coupling::Free && self.input.coupling != Coupling::Free {
            let base = &mut self.ships[0];
            let branch = base.detach(base.stamp(), self.plate.get())?;
            self.ships.push(branch);
        }
        if let Some(old) = self.cargo.filter(|&id| Some(id) != cargo) {
            self.ships.retain(|s| s.hull().id != old.get());
        }
        if let Some(id) = cargo
            && !self.ships.iter().any(|s| s.hull().id == id.get())
        {
            self.ships.push(Ship::rigid(self.body(id), self.stamp(id))?);
        }
        for s in &mut self.ships {
            s.begin(s.stamp())?;
        }
        let drive = Drive {
            target_speed: f64::from(input.rpm) * TAU / 60.,
            available_j: if input.powered { SUPPLY_W * DT } else { 0. },
        };
        let control = [(self.plate.get(), drive)];
        advance_group(
            &mut self.ships,
            if input.coupling == Coupling::Free {
                &[]
            } else {
                &control
            },
        )
    }

    pub fn step(&mut self, input: Input) -> Result<Meter, String> {
        if !(-MAX_RPM..=MAX_RPM).contains(&input.rpm)
            || input.powered && input.coupling != Coupling::Motor
        {
            return Err("invalid shaft control".into());
        }
        let cargo = match input.cargo {
            None => None,
            c if c == self.input.cargo => self.cargo,
            Some(c) => {
                let material = match c {
                    Cargo::Timber => TIMBER_PANEL,
                    Cargo::Steel => STEEL_PANEL,
                };
                let voxels = model(IVec3::new(6, 6, 5), |_, _, _| Some(material));
                Some(self.world.spawn_rigid_replacing(
                    voxels,
                    at(PIVOT + DVec3::new(-0.375, -0.375, 0.75)),
                    DVec3::ZERO,
                    self.cargo,
                )?)
            }
        };
        let step = match self.solve(input, cargo) {
            Ok(step) => step,
            Err(e) => {
                self.ships.clear();
                if let Some(id) = cargo.filter(|&id| Some(id) != self.cargo) {
                    self.world.despawn(id);
                }
                return Err(format!("mechanism tick {}: {e:?}", self.world.next_tick));
            }
        };
        if let Some(old) = self.cargo.filter(|&id| Some(id) != cargo) {
            self.world.despawn(old);
        }
        for s in &self.ships {
            for b in std::iter::once(s.hull()).chain(s.members()) {
                self.world.publish_motion(b.clone());
            }
        }
        let axis = step.axes.first();
        let energy = axis.map_or(0., |a| a.consumed_j);
        self.meter = Meter {
            tick: self.world.next_tick,
            rpm: self.body(self.plate).angular.z * 60. / TAU,
            torque_nm: axis.map_or(0., |a| a.motor_impulse / DT),
            load_n: axis.map_or(0., |a| -a.bearing.linear.z / DT),
            power_w: energy / DT,
            energy_j: self.meter.energy_j + energy,
            payload_kg: cargo.map_or(0., |id| self.body(id).mass.kg),
            contact_ns: step
                .contacts
                .iter()
                .filter(|r| cargo.is_some_and(|id| r.first == id.get() || r.second == id.get()))
                .map(|r| r.normal_impulse)
                .sum(),
        };
        self.world.next_tick += 1;
        self.input = input;
        self.cargo = cargo;
        Ok(self.meter)
    }
}

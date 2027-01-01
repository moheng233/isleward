use super::*;
use isleward_physics::solver::revolute::Motor;

#[cfg(test)]
mod tests;

const STOWED: f64 = 76_f64.to_radians();
const MAX_SPEED: f64 = 0.62;
const ANGLE_TOLERANCE: f64 = 0.002;
// 留出轴套间隙，防止门槛和顶踏板在整个行程中共边接触。
const REST: Pose = Pose {
    translation: DVec3::new(-0.004, 0., 0.),
    rotation: DQuat::IDENTITY,
};
const MOTOR: Motor = Motor {
    max_torque: 110_000.,
    loss_w_per_nm2: 1.5e-6,
};
const SUPPLY_W: f64 = 100_000.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GangwayState {
    pub head: SpatialId,
    pub stow: bool,
    pub angle: f64,
    pub speed: f64,
    pub blocked: bool,
}

impl GangwayState {
    fn settled(self, angle: f64) -> bool {
        (self.angle - angle).abs() <= ANGLE_TOLERANCE && self.speed.abs() <= 0.02
    }

    pub fn stowed(self) -> bool {
        self.stow && self.settled(STOWED)
    }

    pub fn deployed(self) -> bool {
        !self.stow && self.settled(0.)
    }

    pub fn moving(self) -> bool {
        !self.blocked && !self.deployed() && !self.stowed()
    }

    fn occupied(self, player: Option<Character>) -> bool {
        player
            .and_then(|p| p.support)
            .is_some_and(|support| support.body == self.head.local)
    }
}

#[derive(Clone)]
pub(super) struct Gangway {
    pub(super) base: SpatialId,
    pub(super) state: GangwayState,
    pub(super) pivot: IVec3,
    stalled: u8,
}

impl Gangway {
    pub(super) fn joint(&self, body: &TreeBody) -> (Joint<LocalTree>, State) {
        let joint = Joint {
            mount: Mount {
                base_id: self.base.local,
                axis: DVec3::Y,
                pivot: self.pivot.as_dvec3() * CELL,
                limits: Some([0., STOWED]),
            },
            motor: MOTOR,
            link: TreeLink {
                id: body.id,
                mass: body.mass,
                colliders: body.colliders.clone(),
                rest: REST,
            },
        };
        (
            joint,
            State {
                angle: self.state.angle,
                speed: self.state.speed,
            },
        )
    }

    fn error(&self) -> f64 {
        let target = if self.state.stow { STOWED } else { 0. };
        target - self.state.angle
    }

    pub(super) fn drive(&self, player: Option<Character>) -> Drive {
        // 放稳后由铰链下限承重，避免伺服器修正微小角差而持续唤醒整船。
        if self.state.deployed() {
            return Drive {
                target_speed: 0.,
                available_j: 0.,
            };
        }
        let target_speed = if self.state.stow && self.state.occupied(player) {
            0.
        } else {
            (self.error() * 6.).clamp(-MAX_SPEED, MAX_SPEED)
        };
        Drive {
            target_speed,
            available_j: SUPPLY_W * DT,
        }
    }

    pub(super) fn observe(&mut self, state: State, player: Option<Character>) {
        self.state.angle = state.angle;
        self.state.speed = state.speed;
        let error = self.error();
        self.stalled = if error.abs() > ANGLE_TOLERANCE && error.signum() * state.speed < 0.01 {
            self.stalled.saturating_add(1)
        } else {
            0
        };
        self.state.blocked = self.stalled >= 12 || (self.state.stow && self.state.occupied(player));
    }
}

impl Rotors {
    pub(super) fn gangway(&self, base: SpatialId) -> Option<GangwayState> {
        self.gangways
            .values()
            .find(|g| g.base == base)
            .map(|g| g.state)
    }

    fn hinge_support(&self, id: SpatialId) -> Option<IVec3> {
        let g = self
            .gangways
            .values()
            .find(|g| g.base == id || g.state.head == id)?;
        let lower = g.pivot - IVec3::Z;
        Some(if id == g.base {
            lower
        } else {
            lower - IVec3::X
        })
    }

    pub(in crate::logic::physics) fn check_gangway_input(
        &self,
        id: SpatialId,
        command: &Command,
    ) -> Result<(), String> {
        let Some(support) = self.hinge_support(id) else {
            return Ok(());
        };
        let removes = match command {
            Command::Brush(c) => c.action != Action::Place && c.cells.contains(&support),
            Command::Structure(c) => c
                .voxels
                .iter()
                .any(|v| v.cell == support && v.after.is_air()),
            _ => false,
        };
        if removes {
            return Err("不能拆除登船梯铰链".into());
        }
        Ok(())
    }

    pub(in crate::logic::physics) fn check_gangway_mount(
        &self,
        id: SpatialId,
        model: &VoxelModel,
    ) -> Result<(), String> {
        if self
            .hinge_support(id)
            .is_some_and(|cell| model.symbol_at(cell).is_air())
        {
            return Err("不能分离登船梯铰链".into());
        }
        Ok(())
    }
}

impl SpatialSnapshot {
    pub fn gangway(&self) -> Option<GangwayState> {
        self.rotors.gangway(self.id)
    }
}

impl LogicWorld {
    pub fn gangway(&self, ship: SpatialId) -> Option<GangwayState> {
        self.physics.rotors.gangway(ship)
    }

    pub fn mount_gangway(
        &mut self,
        ship: SpatialId,
        ramp: VoxelModel,
        pivot: IVec3,
    ) -> Result<SpatialId, String> {
        let base = self
            .physics
            .projection
            .body(ship)
            .ok_or("登船梯需要刚体基座")?;
        if self.gangway(ship).is_some() || self.physics.rotors.is_head(ship) {
            return Err("登船梯需要没有安装其他登船梯的独立基座".into());
        }
        let support = pivot.checked_sub(IVec3::Z).ok_or("铰链越界")?;
        let tread = support.checked_sub(IVec3::X).ok_or("铰链越界")?;
        if self.entities[&ship]
            .config
            .voxels
            .symbol_at(support)
            .is_air()
            || ramp.symbol_at(tread).is_air()
        {
            return Err("登船梯铰链两侧缺少支撑".into());
        }
        let pose = Pose {
            translation: base.pose.point(REST.translation),
            rotation: base.pose.rotation,
        };
        let angular = base.angular;
        let center = base.center();
        let head = self.spawn_rigid(ramp, pose, base.linear)?;
        self.entities
            .get_mut(&head)
            .unwrap()
            .simulation
            .rigid
            .as_mut()
            .unwrap()
            .anchor = tread;
        if angular != DVec3::ZERO {
            let mut body = self.physics.projection.body(head).unwrap().clone();
            body.angular = angular;
            body.linear += angular.cross(body.center() - center);
            self.publish_motion(body);
        }
        let state = GangwayState {
            head,
            stow: false,
            angle: 0.,
            speed: 0.,
            blocked: false,
        };
        Arc::make_mut(&mut self.physics.rotors).gangways.insert(
            head,
            Gangway {
                base: ship,
                state,
                pivot,
                stalled: 0,
            },
        );
        Ok(head)
    }

    pub(in crate::logic) fn set_gangway(
        &mut self,
        ship: SpatialId,
        stow: bool,
    ) -> Result<(), String> {
        let state = self.gangway(ship).ok_or("未安装登船梯")?;
        if stow && state.occupied(self.physics.player) {
            return Err("请先离开登船梯".into());
        }
        if state.stow != stow {
            let g = Arc::make_mut(&mut self.physics.rotors)
                .gangways
                .get_mut(&state.head)
                .unwrap();
            g.state.stow = stow;
            g.state.blocked = false;
            g.stalled = 0;
        }
        Ok(())
    }
}

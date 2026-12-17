use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use glam::{DQuat, DVec3, IVec3};
#[cfg(test)]
use voxel::{MaterialId, Ramp, Spin, StateId};
use voxel::{Symbol, VoxelModel};
pub use voxel_render::camera::Camera;

pub const DEFAULT_SEED: u32 = 0x5eed;
pub const TICK_SECONDS: f64 = 1.0 / 60.0;

pub mod gs0;
pub mod island;

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub translation_amplitude: DVec3,
    pub angular_speed: f64,
}

#[cfg(test)]
struct EntitySpec {
    size: IVec3,
    density_per_mille: u32,
    material: u8,
    state: StateId,
    position_meters: DVec3,
    translation_amplitude: DVec3,
    angular_speed: f64,
}

#[cfg(test)]
const SCENE_SPECS: [EntitySpec; 5] = [
    EntitySpec {
        size: IVec3::splat(8),
        density_per_mille: 1000,
        material: 1,
        state: StateId::CUBE,
        position_meters: DVec3::new(-2.0, 0.0, 0.5),
        translation_amplitude: DVec3::new(0.5, 0.0, 0.0),
        angular_speed: 0.35,
    },
    EntitySpec {
        size: IVec3::new(40, 12, 8),
        density_per_mille: 1000,
        material: 2,
        state: StateId::CUBE,
        position_meters: DVec3::new(1.0, 2.0, 1.0),
        translation_amplitude: DVec3::new(0.0, 0.0, 0.3),
        angular_speed: -0.2,
    },
    EntitySpec {
        size: IVec3::new(40, 12, 8),
        density_per_mille: 150,
        material: 5,
        state: StateId::CUBE,
        position_meters: DVec3::new(1.0, -2.0, 1.0),
        translation_amplitude: DVec3::new(0.0, 0.4, 0.0),
        angular_speed: 0.3,
    },
    EntitySpec {
        size: IVec3::ONE,
        density_per_mille: 1000,
        material: 8,
        state: Ramp::builder().spin(Spin::Deg90).build().id(),
        position_meters: DVec3::new(-0.5, 0.0, 1.8),
        translation_amplitude: DVec3::new(0.0, 0.0, 0.15),
        angular_speed: 0.5,
    },
    EntitySpec {
        size: IVec3::splat(8),
        density_per_mille: 1000,
        material: 7,
        state: StateId::CUBE,
        position_meters: DVec3::new(-1.0, 0.0, 0.5),
        translation_amplitude: DVec3::new(-0.5, 0.0, 0.0),
        angular_speed: -0.35,
    },
];

pub struct LogicEntity {
    pub identity: LogicalEntityId,
    pub model: VoxelModel,
    pub motion: Motion,
    pub pose: RigidPose,
}

pub struct DemoWorld {
    pub entities: Vec<LogicEntity>,
    pub origin: DVec3,
    pub simulation_time: f64,
}

#[cfg(test)]
impl DemoWorld {
    fn new(seed: u32, origin: DVec3) -> Self {
        let mut random = seed;
        let entities = SCENE_SPECS
            .into_iter()
            .enumerate()
            .map(|(index, spec)| {
                let mut model = VoxelModel::empty();
                let mut edit = model.begin_edit();
                let symbol = Symbol::new(spec.state, MaterialId(spec.material));
                let min = -(spec.size / 2);
                for z_coord in 0..spec.size.z {
                    for y_coord in 0..spec.size.y {
                        for x_coord in 0..spec.size.x {
                            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            if random % 1000 < spec.density_per_mille {
                                edit.set(min + IVec3::new(x_coord, y_coord, z_coord), symbol)
                                    .expect("valid scene symbol");
                            }
                        }
                    }
                }
                edit.publish();
                LogicEntity {
                    identity: LogicalEntityId(index as u64 + 1),
                    model,
                    motion: Motion {
                        translation_amplitude: spec.translation_amplitude,
                        angular_speed: spec.angular_speed,
                    },
                    pose: RigidPose::new(origin + spec.position_meters, DQuat::IDENTITY)
                        .expect("finite scene pose"),
                }
            })
            .collect();
        Self {
            entities,
            origin,
            simulation_time: 0.0,
        }
    }

    fn evaluate(&mut self, simulation_time: f64) {
        assert!(simulation_time.is_finite() && simulation_time >= 0.0);
        self.simulation_time = simulation_time;
        for (entity, spec) in self.entities.iter_mut().zip(SCENE_SPECS) {
            entity.pose = RigidPose::new(
                self.origin
                    + spec.position_meters
                    + entity.motion.translation_amplitude * simulation_time.sin(),
                DQuat::from_rotation_z(simulation_time * entity.motion.angular_speed)
                    * DQuat::from_rotation_x((simulation_time * 0.4).sin() * 0.25),
            )
            .expect("finite scripted pose");
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_is_sample_rate_independent_and_resize_recovers() {
        let origin = DVec3::new(1e9, -1e9, 1e9);
        let mut first = DemoWorld::new(DEFAULT_SEED, origin);
        let mut second = DemoWorld::new(DEFAULT_SEED, origin);
        for tick in 0..600 {
            first.evaluate(tick as f64 * TICK_SECONDS);
        }
        second.evaluate(599.0 * TICK_SECONDS);
        for (first, second) in first.entities.iter().zip(&second.entities) {
            assert_eq!(first.pose, second.pose);
            let first = first.model.snapshot();
            let second = second.model.snapshot();
            first.for_each_block(|coordinate, _| {
                for index in 0..32768 {
                    let position =
                        coordinate * 32 + IVec3::new(index & 31, (index >> 5) & 31, index >> 10);
                    assert_eq!(first.symbol_at(position), second.symbol_at(position));
                }
            });
        }
        let mut camera = Camera::new(origin);
        let first = camera.view_projection().unwrap();
        camera.resize(0, 0);
        assert!(camera.view_projection().is_none());
        camera.resize(1024, 768);
        assert_eq!(camera.view_projection().unwrap(), first);
        camera.resize(768, 1024);
        assert_ne!(camera.view_projection().unwrap(), first);
        camera.replay(origin, 10.0);
        let mut local = Camera::new(DVec3::ZERO);
        local.replay(DVec3::ZERO, 10.0);
        assert!((camera.position - origin - local.position).length() < 2e-7);
    }
}

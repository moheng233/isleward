use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use glam::{DQuat, DVec3, IVec3};
use voxel::{Shape, Symbol, VoxelModel};

pub const DEFAULT_SEED: u32 = 0x5eed;
pub const TICK_SECONDS: f64 = 1.0 / 60.0;
pub use voxel_render::camera::{Camera, FAR_METERS, FOV_Y, NEAR_METERS};
pub const CAMERA_SPEED_MPS: f64 = 4.0;

pub mod gs0;
pub mod island;
#[derive(Clone, Copy, Debug)]
pub struct EntitySpec {
    pub size: IVec3,
    pub density_per_mille: u32,
    pub material: u8,
    pub shape: Shape,
    pub position_meters: DVec3,
    pub translation_amplitude: DVec3,
    pub angular_speed: f64,
}

pub fn scene_specs() -> Vec<EntitySpec> {
    vec![
        EntitySpec {
            size: IVec3::splat(8),
            density_per_mille: 1000,
            material: 1,
            shape: Shape::Full,
            position_meters: DVec3::new(-2.0, 0.0, 0.5),
            translation_amplitude: DVec3::new(0.5, 0.0, 0.0),
            angular_speed: 0.35,
        },
        EntitySpec {
            size: IVec3::new(40, 12, 8),
            density_per_mille: 1000,
            material: 2,
            shape: Shape::Full,
            position_meters: DVec3::new(1.0, 2.0, 1.0),
            translation_amplitude: DVec3::new(0.0, 0.0, 0.3),
            angular_speed: -0.2,
        },
        EntitySpec {
            size: IVec3::new(40, 12, 8),
            density_per_mille: 150,
            material: 5,
            shape: Shape::Full,
            position_meters: DVec3::new(1.0, -2.0, 1.0),
            translation_amplitude: DVec3::new(0.0, 0.4, 0.0),
            angular_speed: 0.3,
        },
        EntitySpec {
            size: IVec3::ONE,
            density_per_mille: 1000,
            material: 8,
            shape: Shape::RampUpYPos,
            position_meters: DVec3::new(-0.5, 0.0, 1.8),
            translation_amplitude: DVec3::new(0.0, 0.0, 0.15),
            angular_speed: 0.5,
        },
        EntitySpec {
            size: IVec3::splat(8),
            density_per_mille: 1000,
            material: 7,
            shape: Shape::Full,
            position_meters: DVec3::new(-1.0, 0.0, 0.5),
            translation_amplitude: DVec3::new(-0.5, 0.0, 0.0),
            angular_speed: -0.35,
        },
    ]
}

pub struct LogicEntity {
    pub identity: LogicalEntityId,
    pub model: VoxelModel,
    pub spec: EntitySpec,
    pub pose: RigidPose,
}

pub struct DemoWorld {
    pub entities: Vec<LogicEntity>,
    pub origin: DVec3,
    pub simulation_time: f64,
}

impl DemoWorld {
    pub fn new(seed: u32, origin: DVec3) -> Self {
        let mut random = seed;
        let entities = scene_specs()
            .into_iter()
            .enumerate()
            .map(|(index, spec)| {
                let mut model = VoxelModel::empty();
                let mut edit = model.begin_edit();
                let min = -(spec.size / 2);
                for z_coord in 0..spec.size.z {
                    for y_coord in 0..spec.size.y {
                        for x_coord in 0..spec.size.x {
                            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            if random % 1000 < spec.density_per_mille {
                                edit.set(
                                    min + IVec3::new(x_coord, y_coord, z_coord),
                                    Symbol::new(spec.shape as u8, spec.material),
                                )
                                .expect("fixed scene symbol palette fits");
                            }
                        }
                    }
                }
                edit.publish();
                LogicEntity {
                    identity: LogicalEntityId(index as u64 + 1),
                    model,
                    spec,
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

    pub fn evaluate(&mut self, simulation_time: f64) {
        assert!(simulation_time.is_finite() && simulation_time >= 0.0);
        self.simulation_time = simulation_time;
        for entity in &mut self.entities {
            let spec = entity.spec;
            entity.pose = RigidPose::new(
                self.origin
                    + spec.position_meters
                    + spec.translation_amplitude * simulation_time.sin(),
                DQuat::from_rotation_z(simulation_time * spec.angular_speed)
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

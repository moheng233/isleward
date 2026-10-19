use bootstarp_render::scene::{LogicalEntityId, RenderHandle, RigidPose};
use glam::{DMat4, DQuat, DVec3, IVec3};
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::scene::{ContentRequest, VoxelScene, VoxelSceneError};

pub const DEFAULT_SEED: u32 = 0x5eed;
pub const TICK_SECONDS: f64 = 1.0 / 60.0;
pub const FOV_Y: f64 = 70.0 * std::f64::consts::PI / 180.0;
pub const NEAR_METERS: f64 = 0.025;
pub const FAR_METERS: f64 = 512.0;
pub const CAMERA_SPEED_MPS: f64 = 4.0;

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

pub struct Demo {
    pub logic: DemoWorld,
    pub render: VoxelScene,
    pub handles: Vec<RenderHandle>,
}

impl Demo {
    pub fn new(seed: u32, origin: DVec3) -> Result<Self, VoxelSceneError> {
        let logic = DemoWorld::new(seed, origin);
        let mut render = VoxelScene::default();
        let handles = logic
            .entities
            .iter()
            .map(|entity| render.register(entity.identity, entity.pose))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            logic,
            render,
            handles,
        })
    }

    pub fn extract(&mut self) -> Result<Vec<ContentRequest>, VoxelSceneError> {
        let mut requests = Vec::new();
        for (entity, &handle) in self.logic.entities.iter().zip(&self.handles) {
            self.render.instances.update_pose(handle, entity.pose)?;
            if let Some(request) = self
                .render
                .content_request(handle, entity.model.snapshot())?
            {
                requests.push(request);
            }
        }
        Ok(requests)
    }

    pub fn build(&mut self, requests: &[ContentRequest]) -> Result<(), VoxelSceneError> {
        for request in requests {
            let geometry = self.render.build(request)?;
            self.render.publish(geometry)?;
        }
        Ok(())
    }

    pub fn report(&self) -> String {
        let mut output = format!(
            "simulation_seconds={:.6} entities={} voxel_meters=0.125 fov_y_degrees=70 near_meters={} far_meters={} speed_mps={}\n",
            self.logic.simulation_time,
            self.handles.len(),
            NEAR_METERS,
            FAR_METERS,
            CAMERA_SPEED_MPS
        );
        for (&handle, entity) in self.handles.iter().zip(&self.logic.entities) {
            let instance = self.render.instances.get(handle).expect("live demo handle");
            let cells = instance
                .geometry
                .and_then(|geometry| self.render.geometry(geometry))
                .map_or(0, |geometry| geometry.cells.len());
            output.push_str(&format!("entity={} slot={} generation={} size={:?} density_per_mille={} revision={} builds={} pose_updates={} content_updates={} cells={}\n",
                entity.identity.0, handle.slot, handle.generation, entity.spec.size.to_array(), entity.spec.density_per_mille,
                instance.revision, instance.metrics.builds, instance.metrics.pose_updates, instance.metrics.content_updates, cells));
        }
        output
    }
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub position: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    pub fn new(origin: DVec3) -> Self {
        let mut camera = Self {
            position: origin + DVec3::new(8.0, -10.0, 7.0),
            yaw: 0.0,
            pitch: 0.0,
            width: 1024,
            height: 768,
        };
        camera.look_at(origin + DVec3::Z);
        camera
    }
    pub fn forward(&self) -> DVec3 {
        DVec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
        )
    }
    pub fn look_at(&mut self, target: DVec3) {
        let direction = (target - self.position).normalize();
        self.yaw = direction.y.atan2(direction.x);
        self.pitch = direction.z.asin();
    }
    pub fn replay(&mut self, origin: DVec3, simulation_time: f64) {
        let angle = -0.9 + simulation_time * 0.12;
        self.position = origin
            + DVec3::new(
                angle.cos() * 12.0,
                angle.sin() * 12.0,
                6.0 + (simulation_time * 0.2).sin(),
            );
        self.look_at(origin + DVec3::Z);
    }
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
    }
    pub fn view_projection(&self) -> Option<DMat4> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let focal = 1.0 / (FOV_Y * 0.5).tan();
        let projection = DMat4::from_cols_array(&[
            focal * self.height as f64 / self.width as f64,
            0.0,
            0.0,
            0.0,
            0.0,
            focal,
            0.0,
            0.0,
            0.0,
            0.0,
            NEAR_METERS / (FAR_METERS - NEAR_METERS),
            -1.0,
            0.0,
            0.0,
            NEAR_METERS * FAR_METERS / (FAR_METERS - NEAR_METERS),
            0.0,
        ]);
        let view = glam::dcamera::rh::view::look_at_mat4(DVec3::ZERO, self.forward(), DVec3::Z);
        Some(projection * view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_route_moves_without_rebuilding_and_edit_updates_content() {
        let mut demo = Demo::new(DEFAULT_SEED, DVec3::ZERO).unwrap();
        let requests = demo.extract().unwrap();
        assert_eq!(requests.len(), scene_specs().len());
        demo.build(&requests).unwrap();
        let original: Vec<_> = demo
            .handles
            .iter()
            .map(|&handle| {
                let instance = demo.render.instances.get(handle).unwrap();
                (
                    instance.geometry,
                    instance.revision,
                    instance.metrics.builds,
                )
            })
            .collect();
        let mut camera = Camera::new(DVec3::ZERO);
        let initial_camera = camera.position;
        let mut visibility_samples = 0;
        for tick in 1..=600 {
            let time = tick as f64 * TICK_SECONDS;
            demo.logic.evaluate(time);
            assert!(demo.extract().unwrap().is_empty());
            camera.replay(DVec3::ZERO, time);
            for (&handle, &expected) in demo.handles.iter().zip(&original) {
                let instance = demo.render.instances.get(handle).unwrap();
                assert_eq!(
                    (
                        instance.geometry,
                        instance.revision,
                        instance.metrics.builds
                    ),
                    expected
                );
                visibility_samples += demo
                    .render
                    .visible_cells(handle, camera.position, camera.view_projection().unwrap())
                    .unwrap()
                    .len();
            }
        }
        assert_ne!(initial_camera, camera.position);
        assert!(visibility_samples > 0);
        assert!(demo.handles.iter().all(|&handle| {
            demo.render
                .instances
                .get(handle)
                .unwrap()
                .metrics
                .pose_updates
                == 600
        }));
        let mut edit = demo.logic.entities[0].model.begin_edit();
        edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
        edit.publish();
        let requests = demo.extract().unwrap();
        assert_eq!(requests.len(), 1);
        demo.build(&requests).unwrap();
        assert_eq!(
            demo.render
                .instances
                .get(demo.handles[0])
                .unwrap()
                .metrics
                .builds,
            2
        );
    }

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

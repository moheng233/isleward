//! Camera-relative, right-handed reverse-Z projection shared by all voxel views.
use glam::{DMat4, DVec3};
pub const FOV_Y: f64 = 70.0 * std::f64::consts::PI / 180.0;
pub const NEAR_METERS: f64 = 0.025;
pub const FAR_METERS: f64 = 2048.0;
#[derive(Clone, Debug)]
pub struct Camera {
    pub position: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub up: DVec3,
    pub fov_y: f64,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    pub fn new(origin: DVec3) -> Self {
        let mut camera = Self {
            position: origin + DVec3::new(8.0, -10.0, 7.0),
            yaw: 0.0,
            pitch: 0.0,
            up: DVec3::Z,
            fov_y: FOV_Y,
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
        let focal = 1.0 / (self.fov_y * 0.5).tan();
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
        let view = glam::dcamera::rh::view::look_at_mat4(DVec3::ZERO, self.forward(), self.up);
        Some(projection * view)
    }
}

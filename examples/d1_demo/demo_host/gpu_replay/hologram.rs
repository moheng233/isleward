//! Temporary, depth-tested overlay. No real geometry page or depth write.
use super::super::overlay::{Overlay, effect};
use super::{Camera, RigidPose, placement};
use glam::{DMat4, DVec3};

const CAPACITY: usize = placement::fleet::COUNT;
pub(super) struct Hologram {
    pub overlay: Overlay,
    bytes: Vec<u8>,
}
impl Hologram {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            overlay: Overlay::moving(device, super::super::capture::FORMAT, CAPACITY),
            bytes: Vec::with_capacity(CAPACITY * 80),
        }
    }
    pub fn update<'a>(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        tick: u64,
        patches: impl IntoIterator<Item = (RigidPose, placement::Patch, Option<&'a placement::Order>)>,
    ) {
        self.bytes.clear();
        let vp = camera.view_projection().unwrap();
        for (pose, patch, order) in patches {
            let animation = order.and_then(|o| o.animation(tick));
            let (min, size) = if let Some(a) = &animation {
                (a.min, (a.max - a.min).as_dvec3() + DVec3::ONE)
            } else {
                // Only an overdue synchronization marker has no live transaction.
                (
                    patch.min,
                    DVec3::new(patch.side as f64, patch.side as f64, 1.),
                )
            };
            let local = min.as_dvec3() / 8.0 - pose.inverse_point(camera.position);
            let clip = vp
                * DMat4::from_quat(pose.rotation())
                * DMat4::from_translation(local)
                * DMat4::from_scale(size / 8.0);
            let phase = animation.map_or([-1., 0., 0., 0.], |a| {
                let mut info = effect(a.action, a.progress, a.flash);
                // Fleet patches are square and one cell thick. Match the
                // workshop's horizontal sweep for floors, vertical for singles.
                info[2] = if size == DVec3::ONE { 2. } else { 0. };
                info
            });
            for f in clip.as_mat4().to_cols_array().into_iter().chain(phase) {
                self.bytes.extend_from_slice(&f.to_ne_bytes());
            }
        }
        self.overlay.upload_boxes(queue, &self.bytes);
    }
    pub fn len(&self) -> usize {
        self.bytes.len() / 80
    }
}

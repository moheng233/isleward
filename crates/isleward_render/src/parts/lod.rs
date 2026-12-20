use crate::{Camera, Vertex};
use bootstarp_render::scene::RigidPose;
use glam::{DMat4, DVec3};
use part_render::Mesh;

pub const LEVELS: usize = 4;
const HYSTERESIS: f64 = 0.1;

pub struct MeshLod<'a> {
    pub below_pixels: f64,
    pub vertices: &'a [Vertex],
    pub indices: &'a [u32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartPageSize {
    M16,
    M32,
    M64,
}

impl PartPageSize {
    pub fn meters(self) -> i32 {
        match self {
            Self::M16 => 16,
            Self::M32 => 32,
            Self::M64 => 64,
        }
    }
}

pub(super) struct Level {
    pub mesh: Mesh,
    pub triangles: u64,
    pub below_pixels: f64,
}

impl Level {
    pub fn new(mesh: Mesh, indices: &[u32], below_pixels: f64) -> Self {
        Self {
            mesh,
            triangles: (indices.len() / 3) as u64,
            below_pixels,
        }
    }
}

pub(crate) struct Projection {
    eye: DVec3,
    forward: DVec3,
    focal: f64,
    max_slope: f64,
}

impl Projection {
    pub fn new(camera: &Camera, projection: DMat4, parent: RigidPose) -> Self {
        let half_height = f64::from(camera.height) * 0.5;
        let focal = projection.row(1).truncate().length() * half_height;
        Self {
            eye: parent.inverse_point(camera.position),
            forward: parent.rotation().conjugate() * projection.row(3).truncate(),
            focal,
            max_slope: (f64::from(camera.width) * 0.5).hypot(half_height) / focal,
        }
    }

    pub fn pixels(&self, min: DVec3, max: DVec3, diameter: f64) -> f64 {
        let half = (max - min) * 0.5;
        let center = min + half - self.eye;
        let depth = center.dot(self.forward);
        let nearest = depth - half.dot(self.forward.abs());
        if nearest <= voxel_render::camera::NEAR_METERS {
            return f64::INFINITY;
        }
        // Bound perspective magnification off-axis as well as at the page's nearest depth.
        let radial = (center - depth * self.forward).length() + half.length();
        let slope = (radial / nearest).min(self.max_slope);
        self.focal * diameter * (1. + slope * slope).sqrt() / nearest
    }
}

pub(super) fn select(pixels: f64, previous: Option<usize>, levels: &[Level]) -> usize {
    choose(pixels, previous, levels[1..].iter().map(|l| l.below_pixels))
}

fn choose(pixels: f64, previous: Option<usize>, thresholds: impl Iterator<Item = f64>) -> usize {
    thresholds
        .enumerate()
        .take_while(|&(i, threshold)| {
            let factor = match previous {
                Some(level) if level > i => 1. + HYSTERESIS,
                Some(_) => 1. - HYSTERESIS,
                None => 1.,
            };
            pixels < threshold * factor
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    #[test]
    fn hysteresis_holds_each_boundary_but_does_not_delay_teleports() {
        let thresholds = [120., 50., 15.];
        let at = |px, from| choose(px, from, thresholds.into_iter());
        for (i, px) in thresholds.into_iter().enumerate() {
            assert_eq!(at(px, None), i);
            assert_eq!(at(px * 0.99, None), i + 1);
            assert_eq!(at(px * 0.91, Some(i)), i);
            assert_eq!(at(px * 1.09, Some(i + 1)), i + 1);
            assert_eq!(at(px * 0.89, Some(i)), i + 1);
            assert_eq!(at(px * 1.11, Some(i + 1)), i);
        }
        assert_eq!(at(1., Some(0)), 3);
        assert_eq!(at(f64::INFINITY, Some(3)), 0);
    }

    #[test]
    fn projection_bounds_visible_segments_at_screen_edge_and_scales_with_resolution() {
        let mut camera = Camera::new(DVec3::ZERO);
        let parent = RigidPose::new(DVec3::splat(1e9), DQuat::from_rotation_z(1.1)).unwrap();
        camera.position = parent.translation();
        camera.look_at(parent.transform_point(DVec3::Y * 50.));
        let a = DVec3::new(53., 48., -1.);
        let b = DVec3::new(58., 52., 1.);
        let mut first = None;
        for scale in [1, 2] {
            camera.resize(1280 * scale, 720 * scale);
            let m = camera.view_projection().unwrap();
            let p = Projection::new(&camera, m, parent);
            let px = p.pixels(a, b, a.distance(b));
            let project = |v| {
                let pt = m.project_point3(parent.transform_point(v) - camera.position);
                pt.truncate() * glam::DVec2::new(640., 360.) * f64::from(scale)
            };
            assert!(px >= project(a).distance(project(b)));
            assert!(px > p.pixels(a - DVec3::X * 55., b - DVec3::X * 55., a.distance(b)));
            assert!(p.pixels(-DVec3::ONE, DVec3::ONE, 1.).is_infinite());
            assert_eq!(px, *first.get_or_insert(px) * f64::from(scale));
        }
    }
}

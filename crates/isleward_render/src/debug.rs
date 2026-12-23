use glam::{DQuat, DVec3};
use std::f64::consts::{PI, TAU};

mod gpu;
pub(crate) use gpu::GpuRenderer;

pub type Color = [f32; 4];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Depth {
    #[default]
    Visible,
    XRay,
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Marker {
    Center = 4,
    Dot,
    Ring,
    Diamond,
}

#[derive(Clone, Copy)]
enum Shape {
    Triangle(DVec3, DVec3, DVec3),
    Stroke(DVec3, DVec3, Stroke),
    Marker(DVec3, Marker),
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Stroke {
    Line = 1,
    Dashed,
    Arrow,
}

struct Item {
    shape: Shape,
    color: Color,
    size: f32,
    depth: Depth,
}

#[derive(Default)]
pub struct DebugDraw {
    items: Vec<Item>,
    depth: Depth,
}

impl DebugDraw {
    pub const BUDGET: usize = 65_536;

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.items.len() >= Self::BUDGET
    }

    pub fn set_depth(&mut self, depth: Depth) {
        self.depth = depth;
    }

    fn push(&mut self, shape: Shape, color: Color, size: f32) {
        if !self.is_full() && size > 0. && size.is_finite() && color[3] > 0. {
            self.items.push(Item {
                shape,
                color,
                size,
                depth: self.depth,
            });
        }
    }

    pub fn line(&mut self, a: DVec3, b: DVec3, color: Color, width: f32) {
        self.push(Shape::Stroke(a, b, Stroke::Line), color, width);
    }

    pub fn dashed(&mut self, a: DVec3, b: DVec3, color: Color, width: f32) {
        self.push(Shape::Stroke(a, b, Stroke::Dashed), color, width);
    }

    pub fn arrow(&mut self, a: DVec3, b: DVec3, color: Color, width: f32) {
        self.push(Shape::Stroke(a, b, Stroke::Arrow), color, width);
    }

    pub fn marker(&mut self, center: DVec3, kind: Marker, color: Color, diameter: f32) {
        self.push(Shape::Marker(center, kind), color, diameter);
    }

    pub fn polyline(&mut self, points: &[DVec3], closed: bool, color: Color, width: f32) {
        for pair in points.windows(2) {
            self.line(pair[0], pair[1], color, width);
        }
        if closed && points.len() > 2 {
            self.line(points[points.len() - 1], points[0], color, width);
        }
    }

    pub fn polygon(&mut self, convex: &[DVec3], color: Color) {
        for i in 2..convex.len() {
            self.push(
                Shape::Triangle(convex[0], convex[i - 1], convex[i]),
                color,
                1.,
            );
        }
    }

    fn arc(&mut self, center: DVec3, u: DVec3, v: DVec3, half: bool, color: Color, width: f32) {
        let mut prev = center + u;
        for i in 1..=if half { 16 } else { 32 } {
            let (s, c) = (TAU * i as f64 / 32.).sin_cos();
            let next = center + c * u + s * v;
            self.line(prev, next, color, width);
            prev = next;
        }
    }

    pub fn ring(&mut self, center: DVec3, normal: DVec3, radius: f64, color: Color, width: f32) {
        let Some(axis) = normal.try_normalize() else {
            return;
        };
        let (u, v) = axis.any_orthonormal_pair();
        self.arc(center, radius * u, radius * v, false, color, width);
    }

    pub fn capsule(&mut self, bottom: DVec3, top: DVec3, radius: f64, color: Color, width: f32) {
        let axis = (top - bottom).try_normalize().unwrap_or(DVec3::Z);
        let (u, v) = axis.any_orthonormal_pair();
        let (u, v, h) = (u * radius, v * radius, axis * radius);
        for (p, cap) in [(bottom, -h), (top, h)] {
            self.arc(p, u, v, false, color, width);
            for dir in [u, v] {
                self.arc(p, dir, cap, true, color, width);
            }
        }
        for i in 0..8 {
            let (s, c) = (PI * i as f64 / 4.).sin_cos();
            let offset = c * u + s * v;
            self.line(bottom + offset, top + offset, color, width);
        }
    }

    pub fn box_edges(
        &mut self,
        min: DVec3,
        max: DVec3,
        translation: DVec3,
        rotation: DQuat,
        color: Color,
        width: f32,
    ) {
        let vertices: [_; 8] = std::array::from_fn(|i| {
            let p = DVec3::new(
                if i & 1 == 0 { min.x } else { max.x },
                if i & 2 == 0 { min.y } else { max.y },
                if i & 4 == 0 { min.z } else { max.z },
            );
            translation + rotation * p
        });
        for i in 0..8 {
            for bit in [1, 2, 4] {
                if i & bit == 0 {
                    self.line(vertices[i], vertices[i | bit], color, width);
                }
            }
        }
    }
}

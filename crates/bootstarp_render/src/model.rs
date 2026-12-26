use glam::{DMat4, DVec3};
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orbit {
    pub azimuth: f64,
    pub elevation: f64,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            azimuth: 37_f64.to_radians(),
            elevation: 26_f64.to_radians(),
        }
    }
}

pub struct View {
    pub eye: DVec3,
    pub relative_to_clip: DMat4,
}

impl View {
    fn fit(points: &[DVec3], orbit: Orbit, aspect: f64) -> Self {
        let (s, c) = orbit.azimuth.sin_cos();
        let (up, horizontal) = orbit.elevation.sin_cos();
        let back = DVec3::new(s * horizontal, -c * horizontal, up);
        let right = DVec3::new(c, s, 0.);
        let basis = glam::DMat3::from_cols(right, back.cross(right), back);
        let inverse = basis.transpose();
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for &point in points {
            let p = inverse * point;
            min = min.min(p);
            max = max.max(p);
        }
        let span = max - min;
        let half_h = span.y.max(span.x / aspect).max(1e-8) / (2. * 0.88);
        let half_w = aspect * half_h;
        let radius = span.length().max(1e-8);
        let eye = basis * ((min + max) * 0.5) + back * radius * 2.;
        let mut projection =
            DMat4::from_scale(DVec3::new(half_w.recip(), half_h.recip(), 0.5 / radius));
        // 相机空间的深度从 -3r 到 -r，对应反向 Z 的 0 到 1。
        projection.w_axis.z = 1.5;
        Self {
            eye,
            relative_to_clip: projection * DMat4::from_mat3(inverse),
        }
    }
}

type Draw = dyn Fn(&wgpu::Queue, &mut wgpu::RenderPass<'_>, View) + Send + Sync;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ModelId(u64);

enum Painter {
    Direct(Box<Draw>),
    Instanced(Box<dyn Fn() -> Box<Draw> + Send + Sync>),
}

struct Source {
    id: ModelId,
    points: Box<[DVec3]>,
    painter: Painter,
}

#[derive(Clone)]
pub struct Model(Arc<Source>);

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Model").field(&Arc::as_ptr(&self.0)).finish()
    }
}

impl Model {
    pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    pub fn new(
        points: impl Into<Box<[DVec3]>>,
        draw: impl Fn(&wgpu::Queue, &mut wgpu::RenderPass<'_>, View) + Send + Sync + 'static,
    ) -> Self {
        Self::from_painter(points, Painter::Direct(Box::new(draw)))
    }

    pub fn instanced<F>(
        points: impl Into<Box<[DVec3]>>,
        create_view: impl Fn() -> F + Send + Sync + 'static,
    ) -> Self
    where
        F: Fn(&wgpu::Queue, &mut wgpu::RenderPass<'_>, View) + Send + Sync + 'static,
    {
        // 同一批内所有 queue.write_buffer 都先于绘制生效，每个视角须有独立可写绑定。
        Self::from_painter(
            points,
            Painter::Instanced(Box::new(move || Box::new(create_view()))),
        )
    }

    fn from_painter(points: impl Into<Box<[DVec3]>>, painter: Painter) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let points = points.into();
        assert!(!points.is_empty() && points.iter().all(|p| p.is_finite()));
        Self(Arc::new(Source {
            id: ModelId(NEXT.fetch_add(1, Ordering::Relaxed)),
            points,
            painter,
        }))
    }

    pub fn id(&self) -> ModelId {
        self.0.id
    }

    pub fn is_instanced(&self) -> bool {
        matches!(self.0.painter, Painter::Instanced(_))
    }

    pub fn instance(&self) -> ModelInstance {
        ModelInstance {
            model: self.clone(),
            draw: match &self.0.painter {
                Painter::Direct(_) => None,
                Painter::Instanced(create) => Some(create()),
            },
        }
    }

    pub fn same_source(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn draw(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        orbit: Orbit,
        aspect: f64,
    ) {
        self.instance().draw(queue, pass, orbit, aspect);
    }
}

pub struct ModelInstance {
    model: Model,
    draw: Option<Box<Draw>>,
}

impl ModelInstance {
    pub fn draw(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        orbit: Orbit,
        aspect: f64,
    ) {
        let source = &self.model.0;
        let draw = match &source.painter {
            Painter::Direct(draw) => draw,
            Painter::Instanced(_) => self.draw.as_ref().expect("instanced model view"),
        };
        draw(queue, pass, View::fit(&source.points, orbit, aspect));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_fits_asymmetric_models_and_keeps_reversed_depth() {
        let points = [DVec3::ZERO, DVec3::X * 0.2, DVec3::Y * 5., DVec3::Z * 2.];
        for aspect in [0.35, 1., 2.5] {
            for i in 0..24 {
                let orbit = Orbit {
                    azimuth: i as f64 * 0.32,
                    elevation: (i as f64 - 12.) * 0.13,
                };
                let view = View::fit(&points, orbit, aspect);
                let projected = points.map(|p| view.relative_to_clip.project_point3(p - view.eye));
                let lo = projected.into_iter().reduce(DVec3::min).unwrap();
                let hi = projected.into_iter().reduce(DVec3::max).unwrap();
                assert!((lo + hi).truncate().length() < 1e-10);
                assert!((hi.x.max(hi.y) - 0.88).abs() < 1e-10);
                assert!(lo.z > 0. && hi.z < 1.);
                let toward_eye = view
                    .relative_to_clip
                    .transform_vector3(view.eye - DVec3::ONE);
                assert!(toward_eye.z > 0.);
            }
        }
    }
}

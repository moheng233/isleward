use super::{Camera, DVec2, DVec3, PilotState, SpatialSnapshot, View, platforms};
use isleward_render::debug::{DebugDraw, Depth};

const START: f64 = 12.;

struct Streak {
    start: DVec3,
    end: DVec3,
    opacity: f32,
    width: f32,
}

impl Streak {
    fn draw(self, draw: &mut DebugDraw) {
        let Self {
            start,
            end,
            opacity,
            width,
        } = self;
        draw.line(start, end, [0.012, 0.39, 0.75, opacity * 0.34], width * 2.4);
        draw.line(start, end, [0.36, 0.94, 1., opacity * 0.72], width);
        draw.line(start.lerp(end, 0.60), end, [0.96, 1., 1., opacity], width);
    }
}

struct Sample {
    ring: DVec2,
    scale: f64,
    phase: f64,
    opacity: f32,
}

fn intensity(speed: f64) -> f64 {
    ((speed - START) / (PilotState::BOOST_SPEED - START)).clamp(0., 1.)
}

// 只在淡出后换一条路径。同一段行程在不同帧率下使用相同的采样点。
fn samples(distance: f64, span: f64, strength: f64) -> impl Iterator<Item = Sample> {
    (0..48).map(move |i| {
        let seed = f64::from(i) + 0.5;
        let scale = (seed * 0.754877666).fract();
        let travel = distance / (span * (1.1 - scale * 0.3)) + seed * 0.43015971;
        let phase = travel.fract();
        let fade = (phase.min(1. - phase) * 5.).min(1.);
        Sample {
            ring: DVec2::from_angle(seed * 2.39996323 + travel.floor() * 0.43),
            scale,
            phase,
            opacity: (fade * strength * (0.35 + scale * 0.58)) as f32,
        }
    })
}

fn cockpit(camera: &Camera, velocity: DVec3, distance: f64, mut emit: impl FnMut(Streak)) {
    let forward = camera.forward();
    let right = forward.cross(camera.up).normalize();
    let up = right.cross(forward);
    let half = (camera.fov_y * 0.5).tan();
    let extent = DVec2::new(
        half * f64::from(camera.width) / f64::from(camera.height),
        half,
    );
    let project =
        |p: DVec2| camera.position + forward + right * (p.x * extent.x) + up * (p.y * extent.y);
    let across = DVec2::new(velocity.dot(right), velocity.dot(up)) / extent;
    let along = velocity.dot(forward);
    let pixel = camera.height as f32 / 1080.;
    let strength = intensity(velocity.length());
    for Sample {
        ring,
        scale,
        phase,
        opacity,
    } in samples(distance, 16., strength)
    {
        let edge = ring / ring.abs().max_element();
        let flow = edge * along - across;
        let dir = flow / flow.abs().max_element().max(1.);
        let length = (0.05 + 0.24 * strength) * (0.38 + 0.62 * scale);
        let center = edge * 0.85 + dir * ((phase - 0.5) * (0.65 - length));
        let offset = dir * (0.5 * length);
        emit(Streak {
            start: project(center - offset),
            end: project(center + offset),
            opacity,
            width: pixel * (0.9 + scale as f32 * 1.5),
        });
    }
}

fn exterior(
    center: DVec3,
    wing: DVec3,
    velocity: DVec3,
    distance: f64,
    mut emit: impl FnMut(Streak),
) {
    let course = velocity.normalize_or_zero();
    let up = course
        .cross(wing)
        .try_normalize()
        .unwrap_or_else(|| course.any_orthonormal_vector());
    let side = up.cross(course);
    let strength = intensity(velocity.length());
    for Sample {
        ring,
        scale,
        phase,
        opacity,
    } in samples(distance, 30., strength)
    {
        let radius = 1. + (1. - scale) * 0.46;
        let offset = (side * (11.8 * ring.x) + up * (5. * ring.y)) * radius;
        let start = center + offset + course * (16. - 30. * phase);
        let length = (1.2 + 6.8 * strength) * (0.35 + 0.65 * scale);
        emit(Streak {
            start,
            end: start - course * length,
            opacity,
            width: (0.035 + 0.065 * scale) as f32,
        });
    }
}

impl View {
    pub(in crate::workshop) fn draw_motion(
        &self,
        draw: &mut DebugDraw,
        camera: &Camera,
        ship: &SpatialSnapshot,
    ) {
        if self.outside {
            platforms::draw_exhaust(draw, ship);
        }
        if ship.linear.length_squared() <= START * START || camera.height == 0 || camera.width == 0
        {
            return;
        }
        if !self.outside {
            draw.set_depth(Depth::Always);
            cockpit(camera, ship.linear, self.distance, |s| s.draw(draw));
            return;
        }
        let focal = f64::from(camera.height) / (2. * (camera.fov_y * 0.5).tan());
        let forward = camera.forward();
        draw.set_depth(Depth::Visible);
        exterior(
            ship.pose.point(DVec3::Z * 3.),
            ship.pose.rotation * DVec3::Y,
            ship.linear,
            self.distance,
            |mut s| {
                let depth = (s.start.lerp(s.end, 0.5) - camera.position).dot(forward);
                s.width *= (focal / depth.max(6.)) as f32;
                s.draw(draw);
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    #[test]
    fn speed_controls_brightness_and_length_even_while_coasting() {
        assert_eq!(intensity(START), 0.);
        assert_eq!(intensity(2. * PilotState::BOOST_SPEED), 1.);
        let measure = |speed| {
            let mut energy = 0.;
            let mut length = 0.;
            exterior(DVec3::ZERO, DVec3::Y, DVec3::X * speed, 75., |s| {
                energy += s.opacity;
                length += s.start.distance(s.end);
            });
            (energy, length)
        };
        let (slow, _) = measure(START - 1.);
        let (cruise, short) = measure(18.);
        let (boost, long) = measure(PilotState::BOOST_SPEED);
        assert_eq!(slow, 0.);
        assert!(cruise > slow && boost > cruise && long > short);
    }

    #[test]
    fn cockpit_keeps_the_center_clear_during_roll_and_free_look() {
        let mut camera = Camera::new(DVec3::new(-94., 103., 7.));
        for (w, h, roll) in [(1920, 1080, 0.7), (800, 1100, -0.6)] {
            camera.resize(w, h);
            camera.up = DQuat::from_axis_angle(camera.forward(), roll) * DVec3::Z;
            let vp = camera.view_projection().unwrap();
            let mut visible = 0;
            for direction in [camera.forward(), -camera.forward(), DVec3::Y] {
                cockpit(&camera, direction * PilotState::BOOST_SPEED, 92., |s| {
                    for point in [s.start, s.start.lerp(s.end, 0.5), s.end] {
                        let clip = vp * (point - camera.position).extend(1.);
                        let edge = clip.truncate().truncate().abs().max_element() / clip.w;
                        assert!(edge >= 0.5);
                        visible += usize::from(edge < 1. && s.opacity > 0.);
                    }
                });
            }
            assert!(visible > 0);
        }
    }

    #[test]
    fn exterior_streams_pass_around_the_hull_against_actual_velocity() {
        let center = DVec3::new(35., -90., 20.);
        let velocity = DVec3::new(24., 5., -9.);
        let course = velocity.normalize();
        let mut count = 0;
        exterior(center, DVec3::Y, velocity, 165., |s| {
            assert!((s.start - s.end).normalize().dot(course) > 0.99999);
            let radius = (s.start - center).cross(course).length();
            assert!((4.9..18.).contains(&radius));
            count += 1;
        });
        assert!(count > 0);
    }
}

use super::{CYAN, Camera, DVec3, DebugDraw, Depth, GATE_RADIUS, GOLD, SITES, TRANSIT_SECONDS};
use std::f64::consts::{FRAC_PI_2, PI};

pub(super) struct Flight {
    from: usize,
    to: usize,
    origin: DVec3,
    yaw: f64,
    pitch: f64,
    turn: f64,
    arrive_pitch: f64,
    lift: f64,
    elapsed: f64,
}

fn smooth(t: f64) -> f64 {
    (1. - (PI * t.clamp(0., 1.)).cos()) * 0.5
}

impl Flight {
    pub fn new(camera: &Camera, eye: DVec3, from: usize, to: usize) -> Self {
        let mut arrival = camera.clone();
        SITES[to].arrive(&mut arrival, eye);
        let angle = arrival.yaw - camera.yaw;
        let portrait = (camera.height as f64 / camera.width.max(1) as f64).max(1.);
        Self {
            from,
            to,
            origin: camera.position,
            yaw: camera.yaw,
            pitch: camera.pitch,
            turn: angle.sin().atan2(angle.cos()),
            arrive_pitch: arrival.pitch,
            lift: camera.position.distance(eye) * portrait,
            elapsed: 0.,
        }
    }

    pub fn illuminate(&self, draw: &mut DebugDraw, scale: f32) {
        let t = self.elapsed / TRANSIT_SECONDS;
        draw.set_depth(Depth::Visible);
        for (site, phase, mut color) in [(self.from, t, CYAN), (self.to, 1. - t, GOLD)] {
            let intensity = smooth((phase - 0.07) / 0.15) * smooth((0.7 - phase) / 0.2);
            if intensity == 0. {
                continue;
            }
            let center = SITES[site].feet() + DVec3::Z * 0.08;
            let spread = smooth((phase - 0.07) / 0.63);
            let rim = GATE_RADIUS + 5. * spread;
            color[3] = intensity as f32;
            draw.ring(center, DVec3::Z, GATE_RADIUS, color, 2.5 * scale);
            color[3] *= 0.72;
            draw.ring(center, DVec3::Z, rim, color, 1.6 * scale);
            color[3] *= 0.25;
            draw.ring(center, DVec3::Z, rim, color, 7. * scale);
        }
    }

    pub fn advance(&mut self, camera: &mut Camera, eye: DVec3, seconds: f64) -> bool {
        self.elapsed += seconds;
        let t = (self.elapsed / TRANSIT_SECONDS).min(1.);
        let edge = t.min(1. - t);
        // 避开视线与相机上轴共线的奇点。
        let down = -FRAC_PI_2 + 0.0001;
        let level = if t < 0.5 {
            self.pitch
        } else {
            self.arrive_pitch
        };
        camera.pitch = level + (down - level) * smooth(edge / 0.22);
        camera.yaw = self.yaw + self.turn * smooth((t - 0.12) / 0.76);
        let altitude = self.lift * smooth(edge * 2.).powi(2);
        let across = smooth((t - 0.25) * 2.);
        let foot = match across {
            0. => self.origin,
            1. => eye,
            _ => self.origin.lerp(eye, across),
        };
        camera.position = foot + DVec3::Z * altitude;
        t > 0.5 && altitude == 0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workshop::voyage::Aim;

    #[test]
    fn every_pair_is_aimable_and_lands_with_the_correct_heading() {
        for (from, start) in SITES.iter().enumerate() {
            for (to, finish) in SITES.iter().enumerate().filter(|(i, _)| *i != from) {
                let origin = start.feet() + DVec3::Z * 1.62;
                let eye = finish.feet() + DVec3::Z * 1.62;
                let mut cam = Camera::new(origin);
                cam.position = origin;
                cam.look_at(start.ring());
                assert_eq!(Aim::new(from, &cam).unwrap().target, None);
                cam.look_at(finish.ring());
                let aim = Aim::new(from, &cam).unwrap();
                assert_eq!(aim.target, Some(to));
                assert_eq!(aim.anchors[to], Some([0.5, 0.5]));
                let mut flight = Flight::new(&cam, eye, from, to);
                let mut sampled = cam.clone();
                let mut sparse = Flight::new(&sampled, eye, from, to);
                let mut arrival = cam.clone();
                finish.arrive(&mut arrival, eye);
                let delta = TRANSIT_SECONDS / 144.;
                for frame in 1..=144 {
                    let before = cam.clone();
                    assert_eq!(flight.advance(&mut cam, eye, delta), frame == 144);
                    let vp = cam.view_projection().unwrap();
                    assert!(vp.is_finite());
                    assert!((cam.yaw - before.yaw).abs() < 0.05);
                    if frame % 18 == 0 {
                        let done = sparse.advance(&mut sampled, eye, TRANSIT_SECONDS / 8.);
                        assert_eq!(done, frame == 144);
                        assert!(cam.position.abs_diff_eq(sampled.position, 1e-10));
                        assert!(cam.forward().abs_diff_eq(sampled.forward(), 1e-10));
                    }
                    if frame <= 36 {
                        assert_eq!(cam.position.truncate(), origin.truncate());
                        assert!(
                            cam.pitch <= before.pitch + 1e-12
                                && cam.position.z >= before.position.z
                        );
                    } else if frame >= 108 {
                        assert_eq!(cam.position.truncate(), eye.truncate());
                        assert!(
                            cam.pitch >= before.pitch - 1e-12
                                && cam.position.z <= before.position.z
                        );
                    }
                    if frame == 72 {
                        assert!(cam.forward().z < -0.999);
                        for pad in [start.feet(), finish.feet()] {
                            let p = vp * (pad - cam.position).extend(1.);
                            assert!(p.x.abs() < p.w && p.y.abs() < p.w);
                        }
                        cam.resize(1280, 800);
                    }
                }
                assert!(flight.advance(&mut cam, eye, delta));
                assert_eq!((cam.width, cam.height), (1280, 800));
                assert_eq!(cam.position, eye);
                assert!(cam.forward().abs_diff_eq(arrival.forward(), 1e-10));
            }
        }
    }
}

//! Same simulation for compile-at-commit and prebuilt fleet replays.
use super::*;
use Action::*;

pub(crate) const COUNT: usize = 100;

pub(crate) fn index(i: usize) -> usize {
    if i == 0 { SHIP_INDEX } else { DOCK_INDEX + i }
}

fn patch(i: usize, upper: bool) -> Patch {
    let min = if i == 0 {
        IVec3::new(-2, 2, 31)
    } else {
        IVec3::new(-2, 18, 19)
    };
    Patch {
        min: min + IVec3::Z * i32::from(upper),
        side: 4,
    }
}

fn command(i: usize, tick: u64) -> Option<(Patch, Action)> {
    let upper = i % 3 == 2;
    let (second, action) = match tick {
        60 => (false, Place),
        120 => (upper, [Dismantle, Destroy, Place][i % 3]),
        // Replace nine dismantles after the first wave series; a second hit
        // must not extend either destruction deadline.
        130 if i % 12 == 3 => (false, Destroy),
        140 if i % 12 == 3 || i % 3 == 1 => (false, Destroy),
        210 => (upper, if upper { Dismantle } else { Place }),
        270 => (false, Destroy),
        _ => return None,
    };
    Some((patch(i, second), action))
}

pub(crate) struct Fleet {
    pub orders: [Option<Order>; COUNT],
    pub committed: [Option<Action>; COUNT],
}

impl Default for Fleet {
    fn default() -> Self {
        Self {
            orders: std::array::from_fn(|_| None),
            committed: [None; COUNT],
        }
    }
}

impl Fleet {
    pub fn step(
        &mut self,
        replay: &mut Replay,
        world: &mut DemoWorld,
        camera: &mut Camera,
        tick: u64,
    ) -> Result<(), String> {
        if replay.fleet_size() != COUNT {
            return Err("scheduled edits require 100 craft".into());
        }
        replay.advance(world, camera, tick, LAST_TICK, false)?;
        self.committed.fill(None);
        for (i, slot) in self.orders.iter_mut().enumerate() {
            let ship = &mut world.entities[index(i)];
            if let Some((region, action)) = command(i, tick) {
                Order::request(slot, ship, region, tick, action)
                    .map_err(|e| format!("tick {tick}, craft {i}: {e}"))?;
            }
            let due = slot
                .as_ref()
                .filter(|o| o.deadline() == tick)
                .map(|o| (o.action(), o.patch()));
            Order::advance(slot, ship, tick)?;
            if let Some((action, region)) = due {
                let expected = if action == Place { BLOCK } else { Symbol::AIR };
                if region.cells().any(|p| ship.model.symbol_at(p) != expected) {
                    return Err(format!("partial roof commit on craft {i}"));
                }
                self.committed[i] = Some(action);
            }
        }
        if (45..=345).contains(&tick) {
            let pose = world.entities[SHIP_INDEX].pose;
            let offset = DVec3::new(0.48, 0.86, 0.65);
            camera.position = pose.transform_point(DVec3::new(0.0, 0.5, 3.9375) + offset);
            let d = pose.transform_normal(-offset);
            camera.yaw = d.y.atan2(d.x);
            camera.pitch = d.z.atan2(d.x.hypot(d.y));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cell_and_deadline_is_authoritative_without_a_renderer() {
        let (mut replay, mut world, mut camera) =
            Replay::new_harbor_world(DVec3::ZERO, COUNT).unwrap();
        let mut fleet = Fleet::default();
        let mut commits = 0;
        for tick in 0..=LAST_TICK {
            fleet
                .step(&mut replay, &mut world, &mut camera, tick)
                .unwrap();
            for i in 0..COUNT {
                let m = &world.entities[index(i)].model;
                let second = if i % 12 == 3 {
                    190
                } else if i % 3 == 1 {
                    180
                } else {
                    150
                };
                let revision = 1 + [90, second, 240, 330]
                    .into_iter()
                    .filter(|&d| tick >= d)
                    .count() as u64;
                assert_eq!(m.version(), revision);
                let lower =
                    (90..330).contains(&tick) && (i % 3 == 2 || !(second..240).contains(&tick));
                let upper = i % 3 == 2 && (150..240).contains(&tick);
                for (layer, occupied) in [(false, lower), (true, upper)] {
                    let expected = if occupied { BLOCK } else { Symbol::AIR };
                    assert!(patch(i, layer).cells().all(|p| m.symbol_at(p) == expected));
                }
                commits += usize::from(fleet.committed[i].is_some());
            }
        }
        assert_eq!(commits, 400);
    }
}

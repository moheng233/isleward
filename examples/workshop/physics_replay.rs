use super::{
    capture::{CaptureTarget, FORMAT, FrameReadbacks, HEIGHT, WIDTH},
    *,
};
use bootstarp_render::{GraphicsOptions, OffscreenDevice};
use std::fs;

const TABLE: Region = Region {
    lo: IVec3::new(-6, -9, 3),
    hi: IVec3::new(12, 9, 4),
};
const CARGO: IVec3 = IVec3::new(-1, 5, 5);
const CUT: i32 = 9;

fn state(h: &Workshop, id: SpatialId) -> &SpatialSnapshot {
    h.states
        .iter()
        .find(|s| s.id == id)
        .expect("live replay target")
}

fn aim(h: &mut Workshop, id: SpatialId, cells: DVec3) {
    h.follow_player();
    assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
    h.camera.look_at(state(h, id).pose.point(cells / 8.));
}

fn support(h: &Workshop, id: SpatialId) {
    let player = h.deck().player.unwrap();
    assert_eq!(
        player.support.map(|s| s.body),
        Some(id.get()),
        "tick {} {player:?}",
        h.tick
    );
    assert!(player.feet.is_finite() && player.velocity.is_finite());
}

fn settle(h: &mut Workshop, id: SpatialId, action: Action, count: usize) -> GameResult {
    let s = state(h, id);
    let revision = s.structure_revision;
    let mut orders = s.active();
    assert_eq!(orders.len(), 1, "tick {}: {:?}", h.tick, h.notice);
    let order = orders.next().unwrap();
    assert_eq!(order.changes().len() + order.part_changes().len(), count);
    assert_eq!((order.start(), order.action()), (h.tick, action));
    let due = h.tick + action.duration();
    assert_eq!(order.due(), due);
    drop(orders);
    h.advance(due - 1)?;
    assert_eq!(state(h, id).structure_revision, revision);
    h.advance(due)?;
    let s = state(h, id);
    assert_eq!(s.rejected, 0);
    assert_eq!(s.structure_revision, revision + 1);
    assert_eq!(s.active().len(), 0);
    println!(
        "physics commit tick={due} target={} action={action:?} count={count} family={}",
        id.get(),
        s.family_size()
    );
    Ok(())
}

fn drag(h: &mut Workshop, id: SpatialId, action: Action, r: Region, normal: IVec3) -> GameResult {
    let placing = action == Action::Place;
    h.brush.tool = Tool::Build;
    h.brush.item = BuildItem::Voxel;
    h.brush.removing = !placing;
    h.brush.plane = if normal.z == 0 {
        Plane::Wall
    } else {
        Plane::Floor
    };
    h.brush.material = usize::from(placing && r == TABLE);
    let offset = if placing { -normal } else { IVec3::ZERO };
    let (axis, _) = brush::mounting_face(normal).unwrap();
    let mut start = r.lo;
    if normal[axis] * if placing { 1 } else { -1 } < 0 {
        start[axis] = r.hi[axis];
    }
    let mut end = r.hi;
    end[axis] = start[axis];
    let point = |p: IVec3| (p + offset).as_dvec3() + (DVec3::ONE + normal.as_dvec3()) * 0.5;
    h.begin_input(h.tick + 1)?;
    aim(h, id, point(start));
    let (picked, hit) = h.hit().expect("visible brush start");
    assert_eq!(
        (picked.id, hit.target),
        (
            id,
            HitTarget::Voxel {
                cell: start + offset,
                normal
            }
        ),
        "{r:?}"
    );
    h.press();
    h.brush.wheel(r.size()[axis] - 1);
    h.begin_input(h.tick + brush::HOLD)?;
    aim(h, id, point(end));
    h.update_drag();
    assert_eq!(h.brush.owner(), Some(id));
    assert_eq!(h.preview().area, Some(r));
    h.release()?;
    settle(h, id, action, r.volume() as usize)
}

fn beam(x: i32) -> Region {
    Region {
        lo: IVec3::new(x, TABLE.lo.y, 0),
        hi: IVec3::new(x, TABLE.hi.y, TABLE.lo.z - 1),
    }
}

fn control(h: &mut Workshop, direction: DVec3, ticks: u64) -> GameResult {
    let Driver::Replay(world) = &mut h.driver else {
        unreachable!()
    };
    world.control(Control {
        direction,
        run: false,
        jump: false,
    });
    h.advance(h.tick + ticks)
}

struct Stride {
    feet: DVec3,
    speed: DVec3,
    support: Option<u64>,
}

fn scenario(
    dir: &Path,
    aa: AntiAliasing,
    velocity: DVec3,
    gpu: &OffscreenDevice,
    target: &CaptureTarget,
) -> GameResult<Vec<Stride>> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut planted = tree::Planted::load(tree::Planting::Islands).map_err(BootError::Config)?;
    let island = planted.id;
    initialize_physics(&mut planted.world, Some((island, velocity))).map_err(BootError::Generic)?;
    let mut h = Workshop::with_clock(device, FORMAT, WIDTH, HEIGHT, aa, false, Some(planted));
    h.captured = true;
    let mut reads = FrameReadbacks::default();
    let mut previous = Vec::new();
    let mut previous_parts = 0;
    let err = |e: &dyn std::fmt::Display| BootError::Generic(format!("{}: {e}", dir.display()));
    fs::create_dir(dir).map_err(|e| err(&e))?;
    let mut capture = |h: &mut Workshop, name: &str, focus: DVec3| -> GameResult {
        h.brush.tool = Tool::Hand;
        aim(h, island, focus);
        let expected: Vec<_> = h
            .states
            .iter()
            .map(|s| (s.id, s.structure_revision, s.voxels.version()))
            .collect();
        let parts = h.states.iter().map(|s| s.parts.len()).sum::<usize>();
        let mut pending = 0;
        loop {
            let submission = h.render(device, queue, target.view())?;
            let scene = h.renderer.as_ref().unwrap();
            let published = h
                .states
                .iter()
                .filter_map(|s| {
                    let entry = (
                        scene.published_structure(s.id),
                        scene.published_revision(s.id),
                    );
                    match entry {
                        (Some(a), Some(b)) => Some((s.id, a, b)),
                        (None, None) => None,
                        _ => panic!("{name}: incomplete voxel/part publication {entry:?}"),
                    }
                })
                .collect::<Vec<_>>();
            if published == expected {
                assert_eq!(scene.part_stats().instances, parts);
                break;
            }
            assert_eq!(published, previous, "{name}: mixed generations");
            assert_eq!(scene.part_stats().instances, previous_parts);
            pending += 1;
            assert!(pending < 64, "{name}: physics scene publication stalled");
            capture::wait_for(device, submission, Duration::from_secs(10))
                .map_err(BootError::Generic)?;
        }
        previous = expected;
        previous_parts = parts;
        if reads.is_full() {
            std::mem::take(&mut reads)
                .finish_sync(device)
                .map_err(|e| err(&e))?;
        }
        reads
            .enqueue(device, queue, target, dir.join(format!("{name}.ppm")))
            .map_err(|e| err(&e))?;
        let player = h.deck().player.unwrap();
        println!(
            "physics frame={name} pending={pending} tick={} bodies={} support={:?} feet={:?}",
            h.tick,
            h.states.len(),
            player.support.map(|s| s.body),
            h.deck().pose.local(player.feet)
        );
        Ok(())
    };
    let focus = DVec3::new(2.5, 0., 3.);
    control(&mut h, DVec3::ZERO, 2)?;
    support(&h, island);
    capture(&mut h, "00-start", focus)?;
    for x in [TABLE.lo.x, TABLE.hi.x] {
        drag(&mut h, island, Action::Place, beam(x), IVec3::Z)?;
    }
    capture(&mut h, "01-beams", focus)?;
    drag(&mut h, island, Action::Place, TABLE, IVec3::Z)?;
    h.begin_input(h.tick + 1)?;
    h.brush.tool = Tool::Build;
    h.brush.item = BuildItem::Part;
    h.parts.choose(fittings::Kind::Cargo);
    aim(&mut h, island, CARGO.as_dvec3() + DVec3::new(0.5, 0.5, 0.));
    let command = h
        .part_aim()
        .expect("table support")
        .command
        .expect("placeable cargo");
    assert_eq!((command.target, command.install[0].target), (island, CARGO));
    h.submit_part(Ok(command))?;
    settle(&mut h, island, Action::Place, 1)?;
    let cargo = h.deck().parts.occupant(CARGO).unwrap();
    capture(&mut h, "02-loaded", focus)?;
    drag(
        &mut h,
        island,
        Action::Dismantle,
        beam(TABLE.lo.x),
        IVec3::NEG_Y,
    )?;
    assert_eq!(h.deck().family_size(), 1);
    assert!(h.deck().parts.get(cargo).is_some());
    capture(&mut h, "03-first-cut", focus)?;
    drag(
        &mut h,
        island,
        Action::Dismantle,
        beam(TABLE.hi.x),
        IVec3::NEG_Y,
    )?;
    assert_eq!(h.deck().family_size(), 2);
    let platform = h
        .states
        .iter()
        .find(|s| s.family == island && s.id != island)
        .unwrap()
        .id;
    let table = state(&h, platform);
    assert!(table.linear.z < 0. && table.linear.truncate() == velocity.truncate());
    assert_eq!(
        table.parts.get(cargo).unwrap().support(),
        Some(CARGO - IVec3::Z)
    );
    assert!(h.deck().parts.get(cargo).is_none());
    for cell in TABLE.cells() {
        assert!(h.deck().voxels.symbol_at(cell).is_air());
        assert!(!table.voxels.symbol_at(cell).is_air());
    }
    capture(&mut h, "04-released", focus)?;
    control(&mut h, DVec3::ZERO, 10)?;
    let dz = state(&h, platform).pose.translation.z - h.deck().pose.translation.z;
    assert!((-0.375..-0.1).contains(&dz));
    capture(&mut h, "05-falling", focus)?;
    control(&mut h, DVec3::ZERO, 50)?;
    let table = state(&h, platform);
    assert!(
        (table.pose.translation - h.deck().pose.translation).abs_diff_eq(-0.375 * DVec3::Z, 1e-5),
        "{:?}",
        table.pose
    );
    assert!(table.sleeping && table.linear == velocity);
    support(&h, island);
    capture(&mut h, "06-landed", focus)?;
    let mut walk = Vec::with_capacity(74);
    for i in 1..=74 {
        control(&mut h, if i <= 49 { DVec3::Y } else { DVec3::ZERO }, 1)?;
        let p = h.deck().player.unwrap();
        walk.push(Stride {
            feet: h.deck().pose.local(p.feet),
            speed: p.velocity - velocity,
            support: p.support.map(|s| s.body),
        });
    }
    support(&h, platform);
    let standing = walk.last().unwrap();
    assert!(standing.speed.length() < 1e-6 && (standing.feet.z - 0.25).abs() < 1e-5);
    assert!(state(&h, platform).angular.length() < 1e-6);
    let onboard = DVec3::new(4., 4., 2.);
    capture(&mut h, "07-aboard", onboard)?;
    let cut = Region {
        lo: IVec3::new(CUT, TABLE.lo.y, TABLE.lo.z),
        hi: IVec3::new(CUT, TABLE.hi.y, TABLE.hi.z),
    };
    drag(&mut h, platform, Action::Dismantle, cut, IVec3::Z)?;
    assert_eq!(h.deck().family_size(), 3);
    let strip = h
        .states
        .iter()
        .find(|s| s.family == island && s.id != island && s.id != platform)
        .unwrap()
        .id;
    for cell in TABLE.cells() {
        assert_eq!(
            !state(&h, platform).voxels.symbol_at(cell).is_air(),
            cell.x < CUT
        );
        assert_eq!(
            !state(&h, strip).voxels.symbol_at(cell).is_air(),
            cell.x > CUT
        );
    }
    assert_eq!(
        h.states
            .iter()
            .filter(|s| s.parts.get(cargo).is_some())
            .count(),
        1
    );
    assert!(state(&h, platform).parts.get(cargo).is_some());
    support(&h, platform);
    assert!(
        h.deck()
            .pose
            .local(h.deck().player.unwrap().feet)
            .abs_diff_eq(standing.feet, 1e-5)
    );
    let strip_focus = DVec3::new(11.5, 3.5, 5.);
    aim(&mut h, strip, strip_focus);
    assert_eq!(h.hit().unwrap().0.id, strip);
    capture(&mut h, "08-recut", DVec3::new(8., 3., 2.))?;
    reads.finish_sync(device).map_err(|e| err(&e))?;
    Ok(walk)
}

pub(super) fn run(dir: &Path, aa: AntiAliasing) -> GameResult {
    fs::create_dir(dir).map_err(|e| BootError::Generic(format!("{}: {e}", dir.display())))?;
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
    let target = CaptureTarget::new(&gpu.device);
    let resting = scenario(&dir.join("resting"), aa, DVec3::ZERO, &gpu, &target)?;
    let moving = scenario(
        &dir.join("moving"),
        aa,
        DVec3::new(0.75, 0.25, 0.),
        &gpu,
        &target,
    )?;
    assert_eq!(resting.len(), moving.len());
    for (step, (a, b)) in resting.iter().zip(&moving).enumerate() {
        assert_eq!(a.support, b.support, "step {step}");
        assert!(
            a.feet.abs_diff_eq(b.feet, 1e-5),
            "step {step}: {:?} vs {:?}",
            a.feet,
            b.feet
        );
        assert!(
            a.speed.abs_diff_eq(b.speed, 1e-5),
            "step {step}: {:?} vs {:?}",
            a.speed,
            b.speed
        );
    }
    println!(
        "physics: {} matching relative steps on resting and moving decks",
        moving.len()
    );
    Ok(())
}

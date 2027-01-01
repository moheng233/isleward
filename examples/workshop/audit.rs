//! Deterministic camera and brush inputs, using the actual workshop renderer.
use super::*;
use bootstarp_render::{GraphicsOptions, OffscreenDevice};
use capture::{CaptureTarget, FORMAT, FrameReadbacks, HEIGHT, WIDTH};
mod cabin;
mod gravity_check;
mod platforms_check;
mod rotor_check;
mod ship_check;
mod weld_check;

// Only the script sends input to the workshop; real focus and pointer events can interleave draws.
pub(super) struct Window {
    host: Workshop,
    frame: u64,
    awaiting_present: bool,
}

impl Window {
    pub fn new(host: Workshop) -> Self {
        Self {
            host,
            frame: 0,
            awaiting_present: false,
        }
    }
}

impl EventHandler for Window {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        if !self.awaiting_present {
            ctx.mouse = Default::default();
            ctx.keyboard = Default::default();
            step(&mut self.host, ctx, self.frame)?;
            self.awaiting_present = true;
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        if self.host.present(ctx)? {
            self.frame += 1;
            self.awaiting_present = false;
        }
        Ok(())
    }

    fn resize_event(&mut self, ctx: &mut Context, w: f32, h: f32) -> GameResult {
        self.host.resize_event(ctx, w, h)
    }

    fn quit_event(&mut self, ctx: &mut Context) -> GameResult<bool> {
        self.host.quit_event(ctx)
    }
}

fn brush_preview(
    host: &Workshop,
    preview: Preview,
) -> (isleward_render::preview::VoxelPreview<'_>, usize) {
    let state = &host.states[host.target_index()];
    let info = preview
        .area
        .filter(|r| host.brush.placing_voxels() && r.volume() <= brush::MAX_CELLS)
        .map(|r| overlay::Focus::Brush(r, preview.symbol).query(state, host.catalog.as_ref()));
    overlay::preview(state, host.tick, &host.brush, preview, info.as_ref())
}

fn part_count(h: &Workshop) -> usize {
    h.states.iter().map(|s| s.parts.len()).sum()
}

fn woodland(h: &Workshop) -> &SpatialSnapshot {
    let (state, _) = h.hit().expect("ray to the forest island");
    assert_eq!(state.pose.translation, forest::CENTER.as_dvec3() / 8.);
    state
}

fn check_revision(h: &Workshop, expected: u64) {
    let scene = h.renderer.as_ref().unwrap();
    assert_eq!(h.deck().voxels.version(), expected);
    for s in &h.states {
        assert_eq!(scene.published_structure(s.id), Some(s.structure_revision));
        assert_eq!(scene.published_revision(s.id), Some(s.voxels.version()));
    }
    assert_eq!(
        scene.published_revision(h.deck_id),
        Some(expected),
        "tick={} candidate={:?} ready={} waves={} compacts={} meter={:?}",
        h.tick,
        scene.planned_revision(),
        scene.awaiting_commit(h.deck_id),
        scene.stats().stream_waves,
        scene.stats().compact_waves,
        h.meter.as_ref().map(|m| m.reading),
    );
}

// Drive application callbacks, never synthesise OS input or grab the user's cursor.
fn step(h: &mut Workshop, ctx: &mut Context, n: u64) -> GameResult {
    let Driver::Replay(world) = &h.driver else {
        return Err(BootError::Generic("window check requires replay".into()));
    };
    let tick = world.next_tick();
    h.begin_input(tick)?;
    match n {
        1 => {
            panel::check_browser(h, ctx)?;
            h.captured = true;
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert!(h.brush.placing_voxels());
            h.captured = false;
            h.library = Some(panel::Library::Quick(BuildItem::Voxel));
            panel::check_clicks(h, ctx)?;
        }
        2 => {
            h.library = None;
            h.captured = true;
            h.brush.form = Form::Ramp;
            h.camera.position = DVec3::new(33.5, -8., 3.5) / 8.;
            h.camera.look_at(DVec3::new(33.5, 8., 3.5) / 8.);
            let side = h.preview();
            assert_eq!(side.pose.base, Face::PosY);
            assert_eq!(side.axis, Some(1));
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert_eq!(h.preview().area.unwrap().size(), IVec3::new(1, 2, 1));
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert_eq!(h.preview().area.unwrap().size(), IVec3::new(1, 3, 1));
            h.mouse_wheel_event(ctx, 0., -1.)?;
            assert_eq!(brush_preview(h, h.preview()).1, 2);
            h.mouse_button_down_event(ctx, MouseButton::Left, 0., 0.)?;
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.captured && !h.brush.dragging());
            assert_eq!(h.deck().active().count(), 0);
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.brush.dragging());
            h.press_key(ctx, KeyCode::KeyF, false)?;
            h.press_key(ctx, KeyCode::KeyF, true)?;
            assert!(h.brush.removing && !h.brush.dragging());
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert_eq!(h.deck().active().count(), 0);
            h.press_key(ctx, KeyCode::KeyF, false)?;
            assert!(h.brush.placing_voxels());
            h.home();
            h.camera.look_at(DVec3::new(0.0625, 0.3125, 0.));
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            let anchor = h.preview().area.unwrap();
            assert_eq!(h.preview().pose.base, Face::NegZ);
            assert!(h.meter.is_some());
            h.press_key(ctx, KeyCode::F3, false)?;
            h.press_key(ctx, KeyCode::F3, true)?;
            assert!(h.meter.is_none());
            let next = h.target.view.anti_aliasing().next();
            h.press_key(ctx, KeyCode::F6, false)?;
            h.press_key(ctx, KeyCode::F6, true)?;
            assert_eq!(h.target.view.anti_aliasing(), next);
            assert!(h.brush.dragging() && h.captured);
            assert_eq!(h.preview().area, Some(anchor));
            h.press_key(ctx, KeyCode::KeyR, false)?;
            let mut expected = Orientation::default().rotate();
            for _ in Face::ALL {
                if is_side(expected) {
                    break;
                }
                h.press_key(ctx, KeyCode::KeyX, false)?;
                expected = expected.cycle_base();
            }
            h.press_key(ctx, KeyCode::KeyR, true)?;
            h.press_key(ctx, KeyCode::KeyX, true)?;
            assert!(h.brush.dragging());
            let preview = h.preview();
            assert!(is_side(preview.pose));
            assert_eq!(preview.pose, expected);
            assert_eq!(anchor.lo, IVec3::new(0, 2, 0));
            assert_eq!(preview.area, Some(anchor));
            let (voxels, count) = brush_preview(h, preview);
            assert_eq!(count, 1);
            assert_eq!(voxels.ghosts.len(), 1);
            assert_eq!(voxels.ghosts[0].shape, preview.symbol.state().geometry());
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert_eq!(h.deck().active().count(), 1);
            assert_eq!(brush_preview(h, h.preview()).1, 0);
        }
        3 => {
            h.press_key(ctx, KeyCode::F3, false)?;
            assert_eq!(
                h.meter.as_ref().unwrap().reading,
                performance::Reading::Sampling
            );
        }
        36 => {
            assert_eq!(
                h.deck().voxels.symbol_at(IVec3::new(0, 2, 0)),
                h.preview().symbol
            );
            check_revision(h, 2);
            h.press_key(ctx, KeyCode::KeyF, false)?;
            assert!(h.brush.tool == Tool::Build && h.brush.removing);
            let [x, _, z] = h
                .preview()
                .pose
                .axes()
                .map(|a| DVec3::from_array(a.map(f64::from)));
            h.camera
                .look_at((DVec3::new(0.5, 2.5, 0.5) - 0.25 * (x + z)) / 8.);
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert_eq!(h.deck().active().count(), 1);
            let pose = h.preview().pose;
            h.press_key(ctx, KeyCode::KeyR, false)?;
            assert_eq!(h.camera.position, DVec3::new(0.3, -3.75, 1.62));
            assert_eq!(h.preview().pose, pose);
        }
        72 => {
            assert!(h.deck().voxels.symbol_at(IVec3::new(0, 2, 0)).is_air());
            check_revision(h, 3);
            let trees = h.renderer.as_ref().unwrap().part_stats();
            assert_eq!(h.states.len(), 8);
            assert_eq!(trees.meshes, fittings::Kind::ALL.len());
            assert_eq!(trees.instances, part_count(h));
            let groves = yard::ISLANDS.iter().map(|i| i.oaks.len()).sum::<usize>();
            assert!(trees.instances >= groves + 100);
            assert!(trees.visible_pages < trees.pages);
            assert_eq!(trees.page_uploads, trees.pages as u64);
            h.press_key(ctx, KeyCode::KeyH, false)?;
        }
        73 => {
            h.press_key(ctx, KeyCode::KeyH, false)?;
            let command =
                forest::edit(&h.trees.as_ref().unwrap().kind, &h.camera, woodland(h)).unwrap();
            assert_eq!(command.install.len(), 1);
            h.press_key(ctx, KeyCode::KeyT, false)?;
            h.press_key(ctx, KeyCode::KeyT, true)?;
            assert_eq!(woodland(h).active().len(), 1);
        }
        106 => {
            check_revision(h, 3);
            assert_eq!(woodland(h).parts.version(), 2);
            let command =
                forest::edit(&h.trees.as_ref().unwrap().kind, &h.camera, woodland(h)).unwrap();
            assert_eq!(command.remove.len(), 1);
            h.press_key(ctx, KeyCode::KeyT, false)?;
            assert_eq!(woodland(h).active().len(), 1);
        }
        140 => {
            check_revision(h, 3);
            assert_eq!(woodland(h).parts.version(), 3);
            let trees = h.renderer.as_ref().unwrap().part_stats();
            assert_eq!(trees.instances, part_count(h));
            assert!((1..=2).contains(&(trees.page_uploads - trees.pages as u64)));
            let command =
                forest::edit(&h.trees.as_ref().unwrap().kind, &h.camera, woodland(h)).unwrap();
            assert_eq!(command.install.len(), 1);
            h.press_key(ctx, KeyCode::KeyB, false)?;
            assert_eq!(h.brush.tool, Tool::Build);
            h.captured = false;
            h.library = Some(panel::Library::Quick(BuildItem::Part));
            panel::check_clicks(h, ctx)?;
        }
        141 => {
            h.library = None;
            h.captured = true;
            h.parts.choose(fittings::Kind::Cargo);
            let pose = woodland(h).pose;
            let grid = h.part_aim().unwrap().guidance.grid(pose).unwrap();
            h.press_key(ctx, KeyCode::KeyR, false)?;
            let rotated = h.part_aim().unwrap();
            assert_eq!(rotated.guidance.grid(pose), Some(grid));
            let cmd = rotated.command.unwrap();
            assert_eq!(cmd.target, woodland(h).id);
            assert_eq!(cmd.install[0].orientation.spin, Spin::Deg90);
            assert_eq!(grid.cell, cmd.install[0].target);
            assert_eq!(grid.face, cmd.install[0].orientation.base);
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.part_pressed() && !h.brush.dragging());
            assert_eq!(woodland(h).active().len(), 0);
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert_eq!(woodland(h).active().len(), 1);
            assert!(h.part_aim().unwrap().command.is_err());
        }
        175 => {
            check_revision(h, 3);
            assert_eq!(woodland(h).parts.version(), 4);
            assert_eq!(part_count(h), 142);
            h.parts.choose(fittings::Kind::Beacon);
            h.brush.item = BuildItem::Voxel;
            h.mouse_button_down_event(ctx, MouseButton::Left, 0., 0.)?;
            assert_eq!(h.brush.item, BuildItem::Part);
            assert_eq!(h.parts.selected, fittings::Kind::Cargo);
            assert_eq!(h.parts.spin, Spin::Deg90);
            assert!(h.part_aim().unwrap().command.is_err());
            h.press_key(ctx, KeyCode::KeyF, false)?;
            let removal = h.part_aim().unwrap();
            assert!(removal.guidance.grid(woodland(h).pose).is_none());
            let cmd = removal.command.unwrap();
            assert_eq!(cmd.target, woodland(h).id);
            assert_eq!(cmd.remove.len(), 1);
            let part = woodland(h).parts.get(cmd.remove[0]).unwrap();
            let support = part.support().unwrap();
            let warning = overlay::Focus::Dismantle(Region {
                lo: support,
                hi: support,
            })
            .query(woodland(h), h.catalog.as_ref());
            assert_eq!(warning.unsupported, [support]);
            assert_eq!(warning.frames, [part.extent()]);
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.part_pressed() && !h.brush.dragging());
            h.raw_mouse_motion_event(ctx, 50., 0.)?;
            h.raw_mouse_motion_event(ctx, -50., 0.)?;
            assert!(!h.part_pressed() && !h.brush.dragging());
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert_eq!(woodland(h).active().len(), 0);
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            h.mouse_button_down_event(ctx, MouseButton::Left, 0., 0.)?;
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.brush.removing && woodland(h).active().len() == 0);
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.part_aim().unwrap().command.is_ok());
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.part_aim().unwrap().command.is_err());
        }
        209 => {
            check_revision(h, 3);
            assert_eq!(woodland(h).parts.version(), 5);
            assert!(h.part_aim().is_err());
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            assert!(h.brush.dragging() && !h.part_pressed());
            h.mouse_button_down_event(ctx, MouseButton::Left, 0., 0.)?;
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            h.press_key(ctx, KeyCode::KeyF, false)?;
            assert_eq!(h.brush.item, BuildItem::Part);
            assert_eq!(h.parts.spin, Spin::Deg90);
            for s in &h.states {
                if s.id == h.deck_id {
                    assert_eq!(s.structure_revision, 2);
                    assert_eq!(s.parts.version(), 0);
                } else {
                    assert_eq!(s.voxels.version(), 1);
                    assert_eq!(
                        s.structure_revision,
                        if s.id == woodland(h).id { 5 } else { 1 }
                    );
                }
            }
            let trees = h.renderer.as_ref().unwrap().part_stats();
            assert_eq!(trees.instances, 141);
            println!(
                "workshop window check passed: {}x{}, {} oaks, 8 entities, H/T planted and removed, B/R/F sampled, installed and removed, {} choices, 73 solid states, auto face/wheel/cancel, reoriented/placed/removed, revision 3, F3 meter: {:?}",
                h.camera.width,
                h.camera.height,
                trees.instances,
                MATERIALS.len() + Form::ALL.len() + fittings::Kind::ALL.len(),
                h.meter.as_ref().unwrap().reading
            );
            h.home();
            h.debug_camera = false;
            let Driver::Replay(world) = &mut h.driver else {
                unreachable!()
            };
            initialize_live_physics(world).map_err(BootError::Generic)?;
        }
        210 => {
            let player = h.deck().player.unwrap();
            assert_eq!(player.support.unwrap().body, h.deck_id.get());
            assert_eq!(h.camera.position, player.eye());
            let Driver::Replay(world) = &mut h.driver else {
                unreachable!()
            };
            world.control(Control {
                direction: DVec3::Y,
                ..Control::default()
            });
        }
        219 => {
            assert!(h.camera.position.y > -3.6);
            h.captured = true;
            h.press_key(ctx, KeyCode::Space, false)?;
            let input = h.player_control(ctx);
            assert!(input.movement.jump);
            h.jump_pending = false;
            let Driver::Replay(world) = &mut h.driver else {
                unreachable!()
            };
            world.workshop_control(input);
        }
        222 => {
            assert!(h.camera.position.z > 1.8);
            assert!(h.deck().player.unwrap().support.is_none());
            h.press_key(ctx, KeyCode::F4, false)?;
            assert_eq!(h.player_control(ctx), WorkshopControl::default());
        }
        225 => {
            assert_ne!(h.camera.position, h.deck().player.unwrap().eye());
            h.press_key(ctx, KeyCode::F4, false)?;
        }
        226 => {
            assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
            println!("workshop player check passed: walk, jump, detached camera and follow");
            let Driver::Replay(world) = &mut h.driver else {
                unreachable!()
            };
            gravity::practice_crate(world).map_err(BootError::Generic)?;
        }
        227..=261 => {
            let press = matches!(n, 227 | 229 | 258 | 260);
            if press || n == 230 {
                ctx.keyboard.pressed.insert(KeyCode::Space);
                h.press_key(ctx, KeyCode::Space, !press)?;
            }
            // Leave room for a full inward reel step after landing beyond the crate.
            if (230..258).contains(&n) {
                h.camera.look_at(h.camera.position + DVec3::Y);
                ctx.keyboard
                    .pressed
                    .extend([KeyCode::KeyW, KeyCode::ShiftLeft]);
            }
            let input = h.player_control(ctx);
            assert_eq!(input.movement.jump, press);
            h.jump_pending = false;
            assert_eq!(h.flying(), (230..=260).contains(&n));
            assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
            if n == 261 {
                assert!(h.camera.position.y > gravity::PRACTICE.y + 0.8);
                assert!(h.deck().player.unwrap().velocity.z < 0.);
                println!(
                    "workshop flight check passed: double tap, held ascent, travel, exit at player position"
                );
            }
            let Driver::Replay(world) = &mut h.driver else {
                unreachable!()
            };
            world.workshop_control(input);
        }
        265..=276 => inspector::check::window(h, ctx, n - 265)?,
        309 => inspector::check::window(h, ctx, 12)?,
        310..=343 => weld_check::window(h, ctx, n - 310)?,
        344 => inspector::check::window(h, ctx, 13)?,
        360.. => gravity_check::window(h, ctx, n - 360)?,
        _ => {}
    }
    h.advance(tick)?;
    h.follow_player();
    Ok(())
}

pub(super) enum Capture {
    Ship,
    Platforms,
    Travel,
    Forest,
    Rotor,
    Gravity,
    Inspector,
    Weld,
    Brush,
    Transactions,
    Occlusion,
    Materials,
    Tree(Box<tree::Planted>),
}

fn is_side(pose: Orientation) -> bool {
    !matches!(pose.base, Face::NegZ | Face::PosZ)
}

pub(super) fn run(dir: &Path, mode: Capture, aa: AntiAliasing) -> GameResult {
    let capture_error = |e: &dyn std::fmt::Display| {
        BootError::Generic(format!("Workshop capture {}: {e}", dir.display()))
    };
    std::fs::create_dir(dir).map_err(|e| capture_error(&e))?;
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
    let (d, q) = (&gpu.device, &gpu.queue);
    let target = CaptureTarget::new(d);
    let mut reads = FrameReadbacks::default();
    if matches!(mode, Capture::Forest) {
        let planted = tree::Planted::load(tree::Planting::Islands).map_err(BootError::Config)?;
        let mut h = Workshop::offscreen(d, FORMAT, WIDTH, HEIGHT, aa, Some(planted));
        let mut reference = None;
        for name in [
            "home", "overlook", "trail", "clearing", "far-full", "far-lod",
        ] {
            match name {
                "overlook" => forest::overlook(&mut h.camera),
                "trail" => h.set_view(DVec3::new(-3., 53., 2.), DVec3::new(-1., 66., 2.7)),
                "clearing" => h.set_view(DVec3::new(-9., 74., 1.9), DVec3::new(-21., 79., 3.)),
                "far-full" => {
                    h.set_view(DVec3::new(79., -54., 52.), DVec3::new(0., 50., 1.));
                    h.renderer.as_mut().unwrap().set_part_lod(false);
                }
                "far-lod" => h.renderer.as_mut().unwrap().set_part_lod(true),
                _ => (),
            }
            h.prepare(d, q)?;
            let scene = h.renderer.as_ref().unwrap();
            let stats = scene.part_stats();
            assert_eq!(stats.instances, part_count(&h));
            assert_eq!(stats.page_uploads, stats.pages as u64);
            if name == "far-full" {
                assert_eq!(stats.lod_instances[0], stats.visible_instances);
                reference = Some(stats);
            } else if name == "far-lod" {
                let full = reference.unwrap();
                assert_eq!(stats.visible_pages, full.visible_pages);
                assert_eq!(stats.visible_instances, full.visible_instances);
                assert!(stats.triangles < full.triangles);
            }
            println!("{name} {stats:?}");
            h.target.submit(
                scene,
                &h.camera,
                target.view(),
                ViewTiming::default(),
                OverlayFrame::default(),
            )?;
            reads
                .enqueue(d, q, &target, dir.join(format!("{name}.ppm")))
                .map_err(|e| capture_error(&e))?;
        }
        capture_parts(&mut h, d, q, &target, &mut reads, dir)?;
        h.finish_profile(d, q);
        return reads.finish_sync(d).map_err(|e| capture_error(&e));
    }
    if let Capture::Tree(planted) = mode {
        let mut h = Workshop::offscreen(d, FORMAT, WIDTH, HEIGHT, aa, Some(*planted));
        h.prepare(d, q)?;
        let scene = h.renderer.as_ref().unwrap();
        let (west, hit) = h.hit().expect("single-tree close-up");
        assert_ne!(west.id, h.deck_id);
        assert!(matches!(hit.target, HitTarget::Part(_)));
        assert_eq!(
            scene.published_structure(west.id),
            Some(west.structure_revision)
        );
        assert_eq!(scene.part_stats().instances, 1);
        println!("tree {:?}", scene.part_stats());
        h.target.submit(
            scene,
            &h.camera,
            target.view(),
            ViewTiming::default(),
            OverlayFrame::default(),
        )?;
        reads
            .enqueue(d, q, &target, dir.join("tree.ppm"))
            .map_err(|e| capture_error(&e))?;
        h.captured = true;
        h.render(d, q, target.view())?;
        reads
            .enqueue(d, q, &target, dir.join("tree-hud.ppm"))
            .map_err(|e| capture_error(&e))?;
        h.finish_profile(d, q);
        return reads.finish_sync(d).map_err(|e| capture_error(&e));
    }
    let mut h = if matches!(mode, Capture::Ship) {
        let planted = platforms::shipyard().map_err(BootError::Config)?;
        Workshop::offscreen(d, FORMAT, WIDTH, HEIGHT, aa, Some(planted))
    } else if matches!(mode, Capture::Platforms | Capture::Travel) {
        let planted = platforms::load().map_err(BootError::Config)?;
        Workshop::offscreen(d, FORMAT, WIDTH, HEIGHT, aa, Some(planted))
    } else if matches!(
        mode,
        Capture::Gravity | Capture::Weld | Capture::Inspector | Capture::Rotor
    ) {
        let mut planted =
            tree::Planted::load(tree::Planting::Islands).map_err(BootError::Config)?;
        initialize_live_physics(&mut planted.world).map_err(BootError::Generic)?;
        gravity::practice_crate(&mut planted.world).map_err(BootError::Generic)?;
        Workshop::offscreen(d, FORMAT, WIDTH, HEIGHT, aa, Some(planted))
    } else {
        Workshop::offscreen(d, FORMAT, WIDTH, HEIGHT, aa, None)
    };
    // Offscreen targets have no swapchain backpressure. Bound outstanding draws
    // here, not in the interactive renderer or the authority/commit path.
    let mut submitted = std::collections::VecDeque::new();
    let mut draw = |h: &mut Workshop, name: &str| -> GameResult {
        if submitted.len() == 2 {
            capture::wait_for(d, submitted.pop_front().unwrap(), Duration::from_secs(10))
                .map_err(BootError::Generic)?;
        }
        submitted.push_back(h.render(d, q, target.view())?);
        bootstarp_render::profile::frame();
        assert_eq!(
            h.renderer.as_ref().unwrap().published_revision(h.deck_id),
            Some(h.deck().voxels.version()),
            "visual/authority mismatch at tick {}",
            h.tick
        );
        if !name.is_empty() {
            if reads.is_full() {
                std::mem::take(&mut reads)
                    .finish_sync(d)
                    .map_err(|e| capture_error(&e))?;
            }
            reads
                .enqueue(d, q, &target, dir.join(format!("{name}.ppm")))
                .map_err(|e| capture_error(&e))?;
            println!(
                "{name} tick={} version={} pending={} drawn={:?}",
                h.tick,
                h.deck().voxels.version(),
                h.deck().active().count(),
                h.renderer.as_ref().unwrap().published_revision(h.deck_id)
            );
        }
        Ok(())
    };
    if !matches!(mode, Capture::Brush) {
        match mode {
            Capture::Ship => ship_check::replay(&mut h, draw)?,
            Capture::Platforms => platforms_check::replay(&mut h, draw)?,
            Capture::Travel => platforms_check::travel(&mut h, draw)?,
            Capture::Gravity => gravity_check::replay(&mut h, draw)?,
            Capture::Rotor => rotor_check::replay(&mut h, draw)?,
            Capture::Inspector => inspector::check::replay(&mut h, draw)?,
            Capture::Weld => weld_check::replay(&mut h, draw)?,
            Capture::Occlusion => occlusion_replay(&mut h, draw)?,
            Capture::Transactions => transaction_replay(&mut h, draw)?,
            Capture::Materials => material_replay(&mut h, draw)?,
            Capture::Brush | Capture::Tree(_) | Capture::Forest => unreachable!(),
        }
        h.finish_profile(d, q);
        return reads.finish_sync(d).map_err(|e| capture_error(&e));
    }
    draw(&mut h, "start")?;
    h.brush.wheel(1);
    h.library = Some(panel::Library::Quick(BuildItem::Voxel));
    draw(&mut h, "library")?;
    h.library = None;
    h.captured = true;
    let aim = |h: &mut Workshop, x: f64, y: f64, z: f64| {
        h.camera.look_at(DVec3::new(x, y, z) / 8.);
        h.update_drag();
    };
    let press = |h: &mut Workshop| h.press();
    aim(&mut h, -8.5, 1.5, 0.);
    draw(&mut h, "point")?;
    press(&mut h);
    h.release()?;
    let first = IVec3::new(-9, 1, 0);
    assert!(h.deck().voxels.symbol_at(first).is_air());
    for t in 1..=14 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    aim(&mut h, -6.5, 1.5, 0.);
    press(&mut h);
    h.begin_input(27)?;
    aim(&mut h, 5.5, 8.5, 0.);
    draw(&mut h, "floor")?;
    h.release()?;
    for t in 28..=60 {
        h.advance(t)?;
        draw(&mut h, if t == 43 { "pending" } else { "" })?;
        if t == 43 {
            let pending = IVec3::new(5, 8, 0);
            let conflicts = &h.guides.as_ref().unwrap().guidance.conflicts;
            assert!(h.deck().reserved(pending));
            assert!(conflicts.occupied.is_empty());
            assert_eq!(conflicts.reserved, [pending]);
            let (preview, editable) = brush_preview(&h, h.preview());
            assert_eq!(editable, 0);
            assert!(preview.ghosts.is_empty());
        }
    }
    assert_eq!(h.deck().voxels.symbol_at(first), h.preview().symbol);
    assert_eq!(
        h.deck().voxels.symbol_at(IVec3::new(5, 8, 0)),
        h.preview().symbol
    );
    h.brush.cycle_plane();
    h.brush.form = Form::Ramp;
    h.brush.material = 1;
    aim(&mut h, -6.5, 8.5, 1.);
    press(&mut h);
    h.begin_input(75)?;
    aim(&mut h, 5.5, 8.5, 7.5);
    let area = h.preview().area.unwrap();
    assert_eq!(
        area.size(),
        IVec3::new(13, 1, 7),
        "{:?} {:?}",
        area,
        h.hit().map(|(_, hit)| hit.target)
    );
    draw(&mut h, "wall-default")?;
    assert!(
        h.brush
            .orientation_key(KeyCode::KeyR, true, &h.camera, &h.states[0])
    );
    draw(&mut h, "wall-turned")?;
    for _ in Face::ALL {
        if is_side(h.preview().pose) {
            break;
        }
        assert!(
            h.brush
                .orientation_key(KeyCode::KeyX, true, &h.camera, &h.states[0])
        );
    }
    let oriented = h.preview();
    assert!(is_side(oriented.pose));
    assert_eq!(oriented.area, Some(area));
    draw(&mut h, "wall")?;
    h.captured = false;
    h.library = Some(panel::Library::Quick(BuildItem::Voxel));
    assert!(h.preview().grid.is_none());
    draw(&mut h, "library-oriented")?;
    h.library = None;
    h.captured = true;
    h.release()?;
    for t in 76..=108 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    assert_eq!(
        h.deck().voxels.symbol_at(IVec3::new(0, 8, 3)),
        oriented.symbol
    );
    h.brush.cycle_plane();
    h.brush.cycle_plane();
    assert_eq!(h.brush.plane, Plane::Auto);
    assert!(
        h.brush
            .orientation_key(KeyCode::KeyG, true, &h.camera, &h.states[0])
    );
    h.brush.form = Form::Cube;
    h.brush.material = 2;
    aim(&mut h, -4.5, 1.5, 1.);
    press(&mut h);
    h.brush.wheel(3);
    h.begin_input(124)?;
    aim(&mut h, 1.5, 4.5, 1.);
    draw(&mut h, "volume")?;
    h.release()?;
    for t in 125..=158 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    let cell = IVec3::new(0, 3, 4);
    assert_eq!(h.deck().voxels.symbol_at(cell), h.preview().symbol);
    h.brush.form = Form::Ramp;
    for (removing, tick, name, y) in [
        (false, 171, "side-place", -2),
        (true, 184, "side-remove", 1),
    ] {
        if removing {
            h.brush.toggle_removal();
        }
        assert_eq!(h.brush.removing, removing);
        aim(&mut h, -4.5, 1., 2.5);
        press(&mut h);
        h.brush.wheel(2);
        h.advance(tick)?;
        aim(&mut h, 1.5, 1., 4.5);
        let preview = h.preview();
        assert_eq!(preview.pose.base, Face::PosY);
        assert_eq!(preview.axis, Some(1));
        assert_eq!(
            preview.area,
            Some(Region {
                lo: IVec3::new(-5, y, 2),
                hi: IVec3::new(1, y + 2, 4)
            })
        );
        assert_eq!(brush_preview(&h, preview).1, 63);
        draw(&mut h, name)?;
        h.brush.cancel();
    }
    aim(&mut h, -2.5, 1.5, 5.);
    press(&mut h);
    h.brush.wheel(3);
    h.begin_input(200)?;
    aim(&mut h, 0.5, 3.5, 5.);
    assert_eq!(h.preview().area.unwrap().size(), IVec3::new(4, 3, 4));
    assert_eq!(brush_preview(&h, h.preview()).1, 48);
    draw(&mut h, "remove")?;
    h.release()?;
    for t in 201..=236 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    assert!(h.deck().voxels.symbol_at(cell).is_air());
    assert_eq!(
        h.renderer.as_ref().unwrap().published_revision(h.deck().id),
        Some(h.deck().voxels.version())
    );
    h.finish_profile(d, q);
    reads.finish_sync(d).map_err(|e| capture_error(&e))?;
    println!(
        "workshop: all edits published at revision {}",
        h.deck().voxels.version()
    );
    Ok(())
}

fn capture_parts(
    h: &mut Workshop,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &CaptureTarget,
    reads: &mut FrameReadbacks,
    dir: &Path,
) -> GameResult {
    let mut capture = |h: &mut Workshop, name: &str| -> GameResult {
        if reads.is_full() {
            std::mem::take(reads)
                .finish_sync(device)
                .map_err(|e| BootError::Generic(format!("capture before {name}: {e}")))?;
        }
        h.render(device, queue, target.view())?;
        reads
            .enqueue(device, queue, target, dir.join(format!("{name}.ppm")))
            .map_err(|e| BootError::Generic(format!("capture {name}: {e}")))
    };
    forest::overlook(&mut h.camera);
    forest::visit(&mut h.camera);
    h.brush.tool = Tool::Build;
    h.brush.item = BuildItem::Part;
    h.parts.choose(fittings::Kind::Beacon);
    h.library = Some(panel::Library::Quick(BuildItem::Part));
    capture(h, "part-library")?;
    h.library = None;
    h.captured = true;
    let id = woodland(h).id;
    let count = part_count(h);
    h.begin_input(h.tick + 1)?;
    capture(h, "part-place")?;
    let place = h.part_aim().unwrap().command.unwrap();
    assert_eq!(place.target, id);
    let anchor = place.install[0].target;
    let center = woodland(h).pose.translation + (anchor.as_dvec3() + DVec3::new(0.5, 0.5, 0.)) / 8.;
    let eye = h.camera.position;
    let close = center + DVec3::new(1.7, -2.55, 1.6);
    h.parts.choose(fittings::Kind::Oak);
    h.set_view(center + DVec3::new(0., -9.6, 4.6), center);
    let oak = h.part_aim().unwrap();
    assert_eq!(oak.command.unwrap().install[0].target, anchor);
    capture(h, "part-oak")?;
    h.parts.choose(fittings::Kind::Cargo);
    h.set_view(close, center);
    let cargo = h.part_aim().unwrap();
    assert_eq!(cargo.command.unwrap().install[0].target, anchor);
    capture(h, "part-cargo")?;
    assert_eq!(woodland(h).active().len(), 0);
    h.parts.choose(fittings::Kind::Beacon);
    h.set_view(eye, center);
    h.submit_part(Ok(place))?;
    let occupied = h.part_aim().unwrap();
    assert!(occupied.command.is_err());
    assert!(occupied.guidance.conflicts.occupied.is_empty());
    assert_eq!(occupied.guidance.conflicts.reserved.len(), 92);
    assert!(occupied.guidance.preview(woodland(h)).is_none());
    assert!(occupied.guidance.grid(woodland(h).pose).is_none());
    let start = h.tick;
    h.advance(start + Action::Place.duration() / 2)?;
    assert_eq!(part_count(h), count);
    capture(h, "part-install")?;
    h.parts.choose(fittings::Kind::Cargo);
    let other = h.part_aim().unwrap();
    assert!(other.command.is_err());
    assert!(other.guidance.preview(woodland(h)).is_some());
    assert_eq!(other.guidance.conflicts.reserved.len(), 53);
    assert_eq!(other.guidance.grid(woodland(h).pose).unwrap().cell, anchor);
    capture(h, "part-reserved")?;
    h.advance(start + Action::Place.duration())?;
    assert_eq!(part_count(h), count + 1);
    h.parts.choose(fittings::Kind::Cargo);
    let offset = |x, y| center + DVec3::new(x, y, 0.) / 8.;
    h.set_view(close, offset(4., 0.));
    let overlap = h.part_aim().unwrap();
    assert!(overlap.command.is_err());
    let conflicts = &overlap.guidance.conflicts;
    assert_eq!(conflicts.parts.len(), 1);
    assert_eq!(conflicts.occupied.len(), 20);
    assert!(conflicts.occupied.iter().all(|&cell| {
        let d = cell - anchor;
        (1..=2).contains(&d.x) && d.y.abs() <= 2 && (0..=1).contains(&d.z)
    }));
    capture(h, "part-conflict")?;
    h.brush.item = BuildItem::Voxel;
    let across = center + DVec3::new(0.8, -2.6, 1.65);
    h.set_view(across, offset(-5., -1.));
    h.press();
    h.brush.wheel(5);
    h.begin_input(h.tick + brush::HOLD)?;
    h.set_view(across, offset(5., 1.));
    let selection = h.preview();
    let area = selection.area.unwrap();
    assert_eq!(area.size(), IVec3::new(11, 3, 6));
    capture(h, "voxel-conflict")?;
    let guidance = &h.guides.as_ref().unwrap().guidance;
    assert_eq!(guidance.conflicts.occupied.len(), 34);
    assert!(guidance.conflicts.reserved.is_empty());
    assert_eq!(guidance.frames.len(), 1);
    let (voxels, editable) = brush_preview(h, selection);
    assert_eq!(editable, 11 * 3 * 6 - 34);
    assert_eq!(voxels.ghosts.len(), editable);
    let island = woodland(h);
    for cell in area.cells() {
        let d = cell - anchor;
        let base = d.x.abs() <= 2 && d.y.abs() <= 2 && (0..2).contains(&d.z);
        let pole = d.x == 0 && d.y == 0 && (2..8).contains(&d.z);
        let blocked = base || pole;
        assert_eq!(island.parts.occupant(cell).is_some(), blocked);
        assert_eq!(guidance.conflicts.occupied.contains(&cell), blocked);
        assert_eq!(voxels.ghosts.iter().any(|g| g.cell == cell), !blocked);
    }
    h.brush.cancel();
    h.set_view(eye, center);
    assert_eq!(woodland(h).active().len(), 0);
    h.parts.choose(fittings::Kind::Oak);
    h.sample_build();
    assert_eq!(h.brush.item, BuildItem::Part);
    assert_eq!(h.parts.selected, fittings::Kind::Beacon);
    h.notice = None;
    h.brush.toggle_removal();
    h.begin_input(h.tick + 1)?;
    capture(h, "part-remove")?;
    let remove = h.part_aim().unwrap().command.unwrap();
    assert_eq!(remove.target, id);
    h.submit_part(Ok(remove))?;
    let start = h.tick;
    h.advance(start + Action::Dismantle.duration() / 2)?;
    assert_eq!(part_count(h), count + 1);
    capture(h, "part-recover")?;
    h.advance(start + Action::Dismantle.duration())?;
    h.prepare(device, queue)?;
    assert_eq!(part_count(h), count);
    assert_eq!(h.renderer.as_ref().unwrap().part_stats().instances, count);
    assert!(matches!(h.hit().unwrap().1.target, HitTarget::Voxel { .. }));
    h.begin_input(h.tick + 1)?;
    h.brush.toggle_removal();
    h.parts.choose(fittings::Kind::Cargo);
    h.set_view(close, center);
    let cargo = h.part_aim().unwrap().command.unwrap();
    assert_eq!(cargo.install[0].target, anchor);
    h.submit_part(Ok(cargo))?;
    let start = h.tick;
    h.advance(start + Action::Place.duration() / 2)?;
    capture(h, "cargo-install")?;
    h.advance(start + Action::Place.duration())?;
    assert_eq!(part_count(h), count + 1);
    h.brush.tool = Tool::Hand;
    let body = center + DVec3::Z * (2.5 / 8.);
    h.set_view(close, body);
    capture(h, "cargo-built")?;
    h.set_view(center + DVec3::new(-1.1, -1.6, 0.98), body);
    capture(h, "cargo-oblique")?;
    h.begin_input(h.tick + 1)?;
    h.brush.tool = Tool::Build;
    h.brush.toggle_removal();
    let remove = h.part_aim().unwrap().command.unwrap();
    h.submit_part(Ok(remove))?;
    let start = h.tick;
    h.advance(start + Action::Dismantle.duration() / 2)?;
    capture(h, "cargo-recover")?;
    h.advance(start + Action::Dismantle.duration())?;
    assert_eq!(part_count(h), count);
    h.begin_input(h.tick + 1)?;
    h.brush.toggle_removal();
    h.brush.item = BuildItem::Voxel;
    h.set_view(close, offset(-2., 1.));
    h.press();
    h.brush.wheel(2);
    h.release()?;
    h.advance(h.tick + Action::Place.duration())?;
    h.brush.item = BuildItem::Part;
    h.parts.choose(fittings::Kind::Cargo);
    h.set_view(close, center);
    let blocked = h.part_aim().unwrap();
    assert!(blocked.command.is_err());
    assert!(blocked.guidance.conflicts.parts.is_empty());
    assert_eq!(blocked.guidance.conflicts.occupied.len(), 3);
    capture(h, "part-voxel-conflict")?;
    Ok(())
}

fn material_replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    use isleward_logic::material::{GRASS, OAK, ROCK, SOIL, STEEL_PANEL, TIMBER_PANEL};

    h.brush.wheel(1);
    h.library = Some(panel::Library::Quick(BuildItem::Voxel));
    draw(h, "library")?;
    h.check_materials(&mut draw)?;
    h.library = None;
    h.brush.wheel(-1);
    h.captured = true;
    let edge = DVec3::new(0., 148., 2.) / 8.;
    for (name, eye, at) in [
        ("island", [-5., -6., 3.8], [2., 3., -0.7]),
        ("strata", [0.4, -1.7, 0.15], [1.6, 0., -0.65]),
        ("corner", [-0.43, -0.62, 0.42], [0.26, 0.24, -0.08]),
        ("grazing", [1.6, 1.4, 0.14], [2., 0.66, 0.]),
        ("underside", [0.57, -0.46, -1.25], [1., 0.25, -0.75]),
        ("wall", [1.25, -0.58, -0.375], [1.25, 0., -0.375]),
    ] {
        h.set_view(edge + DVec3::from_array(eye), edge + DVec3::from_array(at));
        draw(h, name)?;
    }
    let top = IVec3::new(22, 164, 1);
    for (radius, depth, before, after) in [(8, 1, GRASS, SOIL), (4, 5, SOIL, ROCK)] {
        let center = if before == GRASS { top } else { top - IVec3::Z };
        let cut = Region {
            lo: center - IVec3::new(radius, radius, depth - 1),
            hi: center + IVec3::new(radius - 1, radius - 1, 0),
        };
        let symbol = Symbol::cube(before);
        assert!(
            cut.cells()
                .all(|cell| h.deck().voxels.symbol_at(cell) == symbol)
        );
        let removed = h.request(h.tick + 1, Action::Dismantle, symbol, cut.cells())?;
        assert_eq!(removed, cut.volume() as usize);
        h.advance(h.tick + Action::Dismantle.duration())?;
        assert!(
            cut.cells()
                .all(|cell| h.deck().voxels.symbol_at(cell).is_air())
        );
        assert_eq!(
            h.deck().voxels.symbol_at(center - depth * IVec3::Z),
            Symbol::cube(after)
        );
    }
    let center = top.as_dvec3() / 8.;
    h.set_view(
        center + DVec3::new(1.25, -1.85, 2.55),
        center - 0.12 * DVec3::Z,
    );
    draw(h, "excavation")?;

    let panels = [(-18, OAK), (0, TIMBER_PANEL), (18, STEEL_PANEL)].map(|(x, slot)| {
        let area = Region {
            lo: IVec3::new(x - 8, 0, 0),
            hi: IVec3::new(x + 7, 7, 15),
        };
        (area, Symbol::cube(slot))
    });
    for (panel, symbol) in panels {
        let added = h.request(h.tick + 1, Action::Place, symbol, panel.cells())?;
        assert_eq!(added, panel.volume() as usize);
    }
    h.advance(h.tick + Action::Place.duration())?;
    for (panel, symbol) in panels {
        assert!(
            panel
                .cells()
                .all(|cell| h.deck().voxels.symbol_at(cell) == symbol)
        );
    }
    h.set_view(DVec3::new(1.35, -4.8, 3.1), DVec3::new(0., 0.4, 0.95));
    draw(h, "construction")?;
    let base = cabin::build(h)?;
    for (name, eye, target) in [
        ("cabin", [4.6, -6.4, 3.5], [0., -0.25, 2.1]),
        ("eaves", [-3.4, -3.6, 1.7], [-1.15, -1.3, 1.8]),
    ] {
        h.set_view(
            base + DVec3::from_array(eye),
            base + DVec3::from_array(target),
        );
        draw(h, name)?;
    }
    // Four full texture periods across the signed origin, on one uninterrupted plane.
    for (bottom, top, slot) in [(0, 31, ROCK), (32, 47, SOIL), (48, 63, GRASS)] {
        let band = Region {
            lo: IVec3::new(-64, -64, bottom),
            hi: IVec3::new(63, -64, top),
        };
        let symbol = Symbol::cube(slot);
        let added = h.request(h.tick + 1, Action::Place, symbol, band.cells())?;
        assert_eq!(added, band.volume() as usize);
    }
    h.advance(h.tick + Action::Place.duration())?;
    let face = DVec3::new(0., -8., 4.);
    h.set_view(face - 8. * DVec3::Y, face);
    draw(h, "periods")?;
    h.set_view(face + DVec3::new(-7.75, -1.2, -0.6), face);
    draw(h, "periods-grazing")
}

fn occlusion_replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    h.captured = true;
    h.set_ssao(false);
    draw(h, "yard-off")?;
    h.set_ssao(true);
    draw(h, "yard-on")?;
    let wall = Region {
        lo: IVec3::new(-12, 2, 0),
        hi: IVec3::new(11, 3, 17),
    };
    let shell = wall
        .cells()
        .filter(|c| c.y == 2 || c.x == -12 || c.x == 11 || c.z == 0 || c.z == 17);
    let accepted = h.request(1, Action::Place, Symbol::cube(31), shell)?;
    assert_eq!(accepted, 24 * 18 * 2 - 22 * 16);
    let center = DVec3::new(0., 0.375, 1.125);
    // Look squarely at the unlit side, aligned with two inner edges.
    h.camera.position = DVec3::new(-1.375, 3.1, 2.125);
    h.camera.look_at(h.camera.position - DVec3::Y);
    for tick in 1..=32 {
        h.advance(tick)?;
        draw(h, "")?;
    }
    for (name, angle) in [("recess", false), ("side", true)] {
        if angle {
            h.camera.position = DVec3::new(2.25, 3.1, 2.3);
            h.camera.look_at(center);
        }
        for enabled in [false, true] {
            h.set_ssao(enabled);
            draw(h, &format!("{name}-{}", if enabled { "on" } else { "off" }))?;
        }
    }
    h.wireframe = true;
    draw(h, "wire")
}

/// No brush, cursor or animation command. Only the authority gets events.
fn transaction_replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let wall = Region {
        lo: IVec3::new(-8, 2, 0),
        hi: IVec3::new(7, 3, 7),
    };
    let middle = Region {
        lo: IVec3::new(-2, 2, 0),
        hi: IVec3::new(1, 3, 7),
    };
    let block = Symbol::cube(31);
    h.captured = true; // In-flight HUD only; no OS input or active brush.
    h.camera.look_at(DVec3::new(0., 0.375, 0.5));
    for tick in 0..=118 {
        let command = match tick {
            1 => Some((Action::Place, wall, 256)),
            40 => Some((Action::Dismantle, wall, 256)),
            50 => Some((Action::Destroy, middle, 64)),
            55 => Some((Action::Destroy, middle, 0)),
            _ => None,
        };
        if let Some((action, area, accepted)) = command {
            assert_eq!(h.request(tick, action, block, area.cells())?, accepted);
        }
        h.advance(tick)?;
        assert_eq!(h.brush.tool, Tool::Hand);
        assert_eq!(
            h.deck().active().len(),
            match tick {
                1..=30 | 40..=49 | 70..=109 => 1,
                50..=69 => 2,
                _ => 0,
            }
        );
        for cell in wall.cells() {
            let occupied = (31..70).contains(&tick)
                || ((70..110).contains(&tick) && (-2..=1).contains(&cell.x));
            assert_eq!(
                h.deck().voxels.symbol_at(cell),
                if occupied { block } else { Symbol::AIR }
            );
        }
        draw(
            h,
            match tick {
                10 => "placing",
                31 => "placed",
                46 => "dismantling",
                50 => "preempted",
                70 => "second",
                85 => "between",
                90 => "third",
                110 => "gone",
                _ => "",
            },
        )?;
    }
    assert_eq!(h.deck().voxels.version(), 4);
    Ok(())
}

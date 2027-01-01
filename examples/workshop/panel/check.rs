use super::*;
use bootstarp_render::winit::event::{DeviceId, ElementState};

impl Workshop {
    fn point_control(&mut self, id: String) {
        let ui = self.panel.as_mut().expect("workshop UI");
        let rect = ui
            .container_bounds(id.clone())
            .unwrap_or_else(|| panic!("missing {id}"));
        let size = ui.viewport().unwrap().logical_size();
        assert!(
            rect.x >= 0.
                && rect.y >= 0.
                && rect.x + rect.width <= size.width + 0.1
                && rect.y + rect.height <= size.height + 0.1,
            "{id}: {rect:?} outside {size:?}"
        );
        assert!(
            rect.width >= 32. && rect.height >= 32.,
            "{id}: {rect:?} at {size:?}"
        );
        let center = rect.center();
        let scale = ui.viewport().unwrap().scale_factor();
        let device_id = DeviceId::dummy();
        self.window_event(&WindowEvent::CursorMoved {
            device_id,
            position: PhysicalPosition::new(
                f64::from(center.x * scale),
                f64::from(center.y * scale),
            ),
        });
    }

    fn control_button(&mut self, button: MouseButton, state: ElementState) {
        assert_eq!(
            self.window_event(&WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state,
                button,
            }),
            InputStatus::Captured
        );
    }

    pub(in crate::workshop) fn click_control(&mut self, id: String) {
        self.point_control(id);
        for state in [ElementState::Pressed, ElementState::Released] {
            self.control_button(MouseButton::Left, state);
        }
    }

    pub(in crate::workshop) fn check_model_preview(
        &mut self,
        mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
    ) -> GameResult {
        use fittings::Kind;
        let equipped = (self.brush.item, self.parts);
        let oak = Choice::Part(Kind::Oak);
        self.point_control(oak.id());
        self.point_control("library/model".into());
        assert_eq!(self.panel.as_ref().unwrap().program.focus, Some(oak));
        draw(self, "11-oak")?;
        self.control_button(MouseButton::Left, ElementState::Pressed);
        self.point_control(Choice::Part(Kind::Beacon).id());
        self.control_button(MouseButton::Left, ElementState::Released);
        self.point_control("library/model".into());
        assert_eq!(self.panel.as_ref().unwrap().program.focus, Some(oak));
        draw(self, "12-oak-turned")?;
        self.control_button(MouseButton::Right, ElementState::Pressed);
        self.control_button(MouseButton::Right, ElementState::Released);
        draw(self, "13-oak-reset")?;
        for kind in [
            Kind::Console,
            Kind::Seat,
            Kind::Locker,
            Kind::Workbench,
            Kind::Helm,
        ] {
            let choice = Choice::Part(kind);
            self.point_control(choice.id());
            assert_eq!(self.panel.as_ref().unwrap().program.focus, Some(choice));
        }
        draw(self, "14-helm")?;
        assert!(self.panel.as_ref().unwrap().program.commands.is_empty());
        assert!((self.brush.item, self.parts) == equipped);
        Ok(())
    }

    pub(in crate::workshop) fn click_ui(&mut self, id: String) -> GameResult {
        self.click_control(id);
        self.apply_ui()
    }

    pub(in crate::workshop) fn check_materials(
        &mut self,
        mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
    ) -> GameResult {
        use isleward_logic::material::{GLASS, ROCK};
        let menu = self.library.unwrap();
        self.check_controls_at(
            1.,
            &library_controls(BuildItem::Voxel, self.catalog.is_some()),
        );
        let initial = (self.brush.material, self.brush.form);
        let glass = MATERIALS.iter().position(|(m, _)| m.slot == GLASS).unwrap();
        self.click_ui(Choice::Material(glass).id())?;
        assert_eq!(self.preview().symbol.material(), GLASS);
        for (key, slot) in [(KeyCode::ArrowUp, ROCK), (KeyCode::ArrowDown, GLASS)] {
            assert!(self.library_key(menu, key)?);
            assert!(self.library_key(menu, KeyCode::Enter)?);
            assert_eq!(self.preview().symbol.material(), slot);
        }
        for form in Form::ALL {
            self.click_ui(Choice::Shape(form).id())?;
            let preview = self.preview();
            assert_eq!(preview.symbol.material(), GLASS);
            assert_eq!(preview.symbol.state(), form.state(preview.pose));
            if form == Form::Ramp {
                draw(self, "library-glass")?;
            }
        }
        self.click_ui(Choice::Material(initial.0).id())?;
        self.click_ui(Choice::Shape(initial.1).id())?;
        Ok(())
    }

    pub(in crate::workshop) fn check_controls(
        &mut self,
        ctx: &Context,
        controls: &[(String, Message)],
    ) {
        self.check_controls_at(ctx.gfx.window.scale_factor(), controls);
    }

    pub(in crate::workshop) fn check_controls_at(
        &mut self,
        restore_dpi: f64,
        controls: &[(String, Message)],
    ) {
        for (w, h, dpi) in [
            (800, 600, 1.),
            (1024, 768, 1.),
            (1280, 720, 1.),
            (2160, 1440, 1.5),
            (2560, 1600, 2.),
            (3440, 1440, 1.),
            (640, 960, 1.),
        ] {
            let size = PhysicalSize::new(w, h);
            let ui = self.panel.as_mut().unwrap();
            ui.resize(size, dpi);
            ui.set_scale_factor(scale(size) / dpi as f32);
            ui.program.size = ui.viewport().unwrap().logical_size();
            for (id, expected) in controls {
                self.click_control(id.clone());
                let commands = &mut self.panel.as_mut().unwrap().program.commands;
                assert_eq!(commands.as_slice(), &[*expected], "{id} {size:?} at {dpi}x");
                commands.clear();
            }
        }
        let ui = self.panel.as_mut().unwrap();
        resize(ui, &self.camera, restore_dpi);
        ui.program.size = ui.viewport().unwrap().logical_size();
        ui.program.focus = None;
    }
}

pub(in crate::workshop) fn check_browser(h: &mut Workshop, ctx: &Context) -> GameResult {
    use KeyCode::*;
    h.check_controls(
        ctx,
        &[
            ("resume".into(), Message::Resume),
            ("library/open".into(), Message::Browse),
            ("hud/meter".into(), Message::ToggleMeter),
            ("hud/inspector".into(), Message::OpenInspector),
            ("equip/Hand".into(), Message::Equip(Tool::Hand)),
            ("equip/Build".into(), Message::Equip(Tool::Build)),
        ],
    );
    h.click_ui("hud/meter".into())?;
    assert!(h.meter.is_none() && !h.captured);
    h.press_key(ctx, F3, false)?;
    h.click_ui("hud/inspector".into())?;
    assert!(h.inspector.settings && !h.captured);
    h.press_key(ctx, Escape, false)?;
    assert!(!h.inspector.settings && !h.captured);
    h.click_ui("library/open".into())?;
    let voxel = Some(Library::Browser(BuildItem::Voxel));
    assert_eq!(h.library, voxel);
    h.check_controls(
        ctx,
        &[
            ("library/back".into(), Message::CloseLibrary),
            ("library/build".into(), Message::Build),
        ],
    );
    h.press_key(ctx, ArrowRight, false)?;
    assert_eq!(h.brush.material, 0);
    h.press_key(ctx, Enter, false)?;
    assert_eq!(h.brush.material, 1);
    h.press_key(ctx, Digit2, false)?;
    assert_eq!(h.library, Some(Library::Browser(BuildItem::Part)));
    assert!(
        h.panel
            .as_mut()
            .unwrap()
            .container_bounds("library/build")
            .is_none()
    );
    h.press_key(ctx, Space, false)?;
    assert!(!h.captured && !h.jump_pending && h.library == Some(Library::Browser(BuildItem::Part)));
    h.panel
        .as_mut()
        .unwrap()
        .program
        .commands
        .push(Message::Choose(Choice::Material(2)));
    h.apply_ui()?;
    assert_eq!(h.brush.material, 1);
    assert_eq!(h.brush.item, BuildItem::Voxel);
    h.press_key(ctx, Digit1, false)?;
    h.click_ui(Choice::Material(0).id())?;
    h.click_ui("library/back".into())?;
    assert!(!h.captured && h.library.is_none());
    h.press_key(ctx, Tab, false)?;
    h.press_key(ctx, Tab, true)?;
    assert_eq!(h.library, voxel);
    h.press_key(ctx, Tab, false)?;
    assert!(!h.captured && h.library.is_none());
    h.press_key(ctx, Tab, false)?;
    h.press_key(ctx, Space, false)?;
    assert!(h.captured && !h.jump_pending && h.library.is_none());
    h.press_key(ctx, Tab, false)?;
    assert!(matches!(h.library, Some(Library::Quick(_))));
    h.window_event(&WindowEvent::Resized(PhysicalSize::new(0, 0)));
    assert!(h.library.is_none() && !h.captured);
    h.window_event(&WindowEvent::Resized(PhysicalSize::new(
        h.camera.width,
        h.camera.height,
    )));
    h.browse()?;
    h.click_ui("library/build".into())?;
    assert!(h.captured && h.brush.placing_voxels());
    h.press_key(ctx, Escape, false)?;
    h.equip(Tool::Hand)?;
    Ok(())
}

fn library_controls(page: BuildItem, has_parts: bool) -> Vec<(String, Message)> {
    choices(page, has_parts)
        .map(|c| (c.id(), Message::Choose(c)))
        .collect()
}

pub(in crate::workshop) fn check_clicks(h: &mut Workshop, ctx: &mut Context) -> GameResult {
    let mut reached = std::collections::BTreeSet::new();
    let page = h.library.unwrap().page();
    let has_parts = h.catalog.is_some();
    h.refresh_overlay()?;
    h.check_controls(ctx, &library_controls(page, has_parts));
    let select = |h: &mut Workshop, choice: Choice| -> GameResult {
        h.refresh_overlay()?;
        h.click_ui(choice.id())?;
        if !matches!(choice, Choice::Tab(_)) {
            assert_eq!(h.panel.as_ref().unwrap().program.focus, Some(choice));
        }
        Ok(())
    };
    if has_parts {
        let other = match page {
            BuildItem::Voxel => BuildItem::Part,
            BuildItem::Part => BuildItem::Voxel,
        };
        let before = (h.brush.item, h.brush.material, h.brush.form, h.parts);
        h.brush.removing = true;
        for tab in [other, page] {
            select(h, Choice::Tab(tab))?;
            assert_eq!(h.library.unwrap().page(), tab);
            assert!(h.brush.removing);
            assert!((h.brush.item, h.brush.material, h.brush.form, h.parts) == before);
        }
    }
    for choice in choices(page, has_parts) {
        if matches!(choice, Choice::Tab(_)) {
            continue;
        }
        select(h, choice)?;
        assert_eq!(h.brush.item, page);
        assert!(!h.brush.removing);
        match choice {
            Choice::Shape(form) => {
                assert_eq!(h.brush.form, form);
                let first = h.preview().symbol;
                if form == Form::Cube {
                    assert!(reached.insert(first.state().as_u8()));
                    h.press_key(ctx, KeyCode::KeyR, false)?;
                    h.press_key(ctx, KeyCode::KeyX, false)?;
                } else {
                    for _ in Face::ALL {
                        let base = h.preview().pose;
                        for _ in Spin::ALL {
                            assert!(reached.insert(h.preview().symbol.state().as_u8()));
                            h.press_key(ctx, KeyCode::KeyR, false)?;
                            assert_eq!(h.preview().pose.base, base.base);
                        }
                        assert_eq!(h.preview().pose, base);
                        h.press_key(ctx, KeyCode::KeyX, false)?;
                        assert_eq!(h.preview().pose.spin, base.spin);
                    }
                }
                assert_eq!(h.preview().symbol, first);
                h.press_key(ctx, KeyCode::KeyG, false)?;
                assert_eq!(h.brush.fixed_base, None);
                assert_eq!(h.preview().symbol, first);
            }
            Choice::Material(i) => assert_eq!(h.brush.material, i),
            Choice::Part(kind) => assert_eq!(h.parts.selected, kind),
            Choice::Tab(_) => unreachable!(),
        }
    }
    if page == BuildItem::Voxel {
        assert!(reached.into_iter().eq(1..voxel::STATE_COUNT as u8));
    }
    Ok(())
}

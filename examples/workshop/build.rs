use super::*;

#[derive(Clone, Copy)]
pub(super) struct PartPress {
    owner: SpatialId,
    revision: u64,
    target: HitTarget,
    direction: DVec3,
}

impl PartPress {
    fn matches(self, state: &SpatialSnapshot, hit: HitTarget, direction: DVec3) -> bool {
        const CLICK_SLOP: f64 = 0.012;
        self.owner == state.id
            && self.revision == state.structure_revision
            && self.target == hit
            && self.direction.distance_squared(direction) <= CLICK_SLOP * CLICK_SLOP
    }
}

impl Workshop {
    pub(super) fn part_pressed(&self) -> bool {
        self.part_press.is_some()
    }

    pub(super) fn cancel_build(&mut self) {
        self.part_press = None;
        self.brush.cancel();
    }

    pub(super) fn part_target(&self, target: Option<HitTarget>) -> bool {
        if self.brush.tool != Tool::Build || self.brush.dragging() {
            return false;
        }
        if self.brush.removing {
            return matches!(target, Some(HitTarget::Part(_)));
        }
        self.brush.item == BuildItem::Part
    }

    pub(super) fn sample_build(&mut self) {
        let sample = pick::pick_scene(
            &self.states,
            self.camera.position,
            self.camera.forward(),
            16.,
        )
        .and_then(|hit| rotor::as_part(&self.states, hit))
        .and_then(|(state, hit)| match hit.target {
            HitTarget::Part(key) => {
                let part = state.parts.get(key)?;
                self.parts
                    .sample(self.catalog.as_ref()?, part)
                    .then_some((BuildItem::Part, "已吸取部件"))
            }
            target => {
                self.brush.sample(brush::Sample::from_hit(state, target)?);
                Some((BuildItem::Voxel, "已吸取材质和形状"))
            }
        });
        let message = if let Some((item, message)) = sample {
            self.brush.item = item;
            self.brush.removing = false;
            message
        } else {
            "请瞄准建造库中的体素或部件"
        };
        self.notice = Some((self.tick + 50, message));
    }

    pub(super) fn begin_build(&mut self) {
        self.scroll = PixelScroll::default();
        self.notice = None;
        let Some((state, hit)) = self.build_hit() else {
            return;
        };
        if !self.part_target(Some(hit.target)) {
            if matches!(hit.target, HitTarget::Voxel { .. }) {
                self.press();
            }
            return;
        }
        let press = PartPress {
            owner: state.id,
            revision: state.structure_revision,
            target: hit.target,
            direction: self.camera.forward(),
        };
        match self.part_aim().and_then(|aim| aim.command) {
            Ok(_) => self.part_press = Some(press),
            Err(reason) => self.notice = Some((self.tick + 60, reason)),
        }
    }

    pub(super) fn validate_part_press(&mut self) {
        let Some(press) = self.part_press else { return };
        if !self
            .build_hit()
            .is_some_and(|(state, hit)| press.matches(state, hit.target, self.camera.forward()))
        {
            self.part_press = None;
            self.notice = Some((self.tick + 45, "已取消，部件只支持单击"));
        }
    }

    pub(super) fn finish_part(&mut self) -> GameResult {
        self.validate_part_press();
        if self.part_press.take().is_none() {
            return Ok(());
        }
        self.submit_part(self.part_aim().and_then(|aim| aim.command))
    }

    pub(super) fn update_drag(&mut self) {
        let Some(owner) = self.brush.owner() else {
            return;
        };
        let Ok(index) = self.states.binary_search_by_key(&owner, |s| s.id) else {
            self.brush.cancel();
            return;
        };
        let hit = self
            .hit()
            .and_then(|(s, hit)| (s.id == owner).then_some(hit));
        self.brush
            .update_drag(&self.camera, &self.states[index], hit, self.tick);
    }
}

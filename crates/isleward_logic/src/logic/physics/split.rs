use super::*;
use isleward_physics::topology::{Piece, connected};
use voxel::Slot;

struct Fragment {
    id: SpatialId,
    config: Configuration,
    rigid: Rigid,
    orders: Vec<u64>,
}

struct Partition {
    parent: Option<Rigid>,
    config: Configuration,
    children: Vec<Fragment>,
    count: usize,
}

impl Partition {
    fn build(
        id: SpatialId,
        entity: &mut SpatialEntity,
        serial: u64,
        last_id: u64,
        physics: &Physics,
    ) -> Result<Self, String> {
        let source = entity.simulation.rigid.as_ref().unwrap();
        let order = entity.agenda.reservations.order(serial).unwrap();
        // A weld checks the entire moved collision set, excluding the retiring source.
        let weld = order.weld;
        let blocked = |shape: &Collider| {
            weld.is_none()
                && obstructed(
                    id,
                    source.body.pose,
                    physics.player,
                    &physics.projection,
                    shape,
                )
        };
        for change in order.part_changes() {
            if weld.is_none()
                && let PartChange::Install(p) = change
                && blocked_install(
                    p.resolved(),
                    id,
                    source.body.pose,
                    physics.player,
                    &physics.projection,
                )
            {
                return Err("installation obstructed at deadline".into());
            }
        }
        let (config, count) = entity
            .agenda
            .project(&entity.config, serial, |cell, symbol| {
                weld.is_none() && cell_colliders(cell, symbol).iter().any(blocked)
            })?;
        Self::from_config(id, entity, Some(serial), last_id, config, count)
    }

    fn release(id: SpatialId, entity: &SpatialEntity, last_id: u64) -> Result<Self, String> {
        let mut config = entity.config.clone();
        let mut edit = config.voxels.begin_edit();
        for cell in rotor::disk_cells() {
            edit.set(cell, Symbol::AIR)
                .map_err(|e| format!("invalid disk: {e:?}"))?;
        }
        edit.publish();
        config.revision = config
            .revision
            .checked_add(1)
            .ok_or("structure revision overflow")?;
        Self::from_config(id, entity, None, last_id, config, 0)
    }

    fn from_config(
        id: SpatialId,
        entity: &SpatialEntity,
        serial: Option<u64>,
        last_id: u64,
        mut config: Configuration,
        count: usize,
    ) -> Result<Self, String> {
        let source = entity.simulation.rigid.as_ref().unwrap();
        let order = serial.map(|ticket| entity.agenda.reservations.order(ticket).unwrap());
        let version = config.voxels.snapshot();
        let topology = Topology::compile(&version, Some(&source.topology));
        if order.is_some_and(|tx| tx.weld.is_some()) && topology.len() != 1 {
            return Err("weld must produce one connected grid".into());
        }
        if topology.is_empty() {
            if source.body.prescribed
                || !config.parts.current.is_empty()
                || entity.agenda.reservations.active().len() != usize::from(serial.is_some())
            {
                return Err(
                    "cannot retire an island, installed parts or outstanding orders".into(),
                );
            }
            return Ok(Self {
                parent: None,
                config,
                children: Vec::new(),
                count,
            });
        }
        let keep = match topology.component(source.anchor) {
            Some(index) => index,
            None if source.body.prescribed => return Err("cannot remove island anchor".into()),
            None => 0,
        };
        let anchor = if topology.component(source.anchor).is_some() {
            source.anchor
        } else {
            topology.root(keep)
        };
        let mut installs = BTreeMap::<usize, Vec<_>>::new();
        let mut removes = Vec::new();
        for p in config.parts.current.iter() {
            let support = p
                .support()
                .filter(|_| p.supported_on(&version))
                .and_then(|v| topology.component(v))
                .ok_or("part lost its installation support")?;
            if support != keep {
                installs
                    .entry(support)
                    .or_default()
                    .push(PartChange::Install(p.clone()));
                removes.push(PartChange::Remove(p.clone()));
            }
        }
        let mut children = Vec::new();
        let topology = if topology.len() == 1 {
            topology
        } else {
            let mut orders = BTreeMap::<usize, Vec<_>>::new();
            for (ticket, tx) in entity
                .agenda
                .reservations
                .iter()
                .filter(|(ticket, _)| Some(*ticket) != serial)
            {
                let owner = order_owner(&topology, &config, tx, keep)?;
                if owner != keep {
                    orders.entry(owner).or_default().push(ticket);
                }
            }
            if !removes.is_empty() {
                config.parts.current = config.parts.prepare(removes)?;
            }
            // 分区用的中间版本从未发布。父体直接继承原版，几何与渲染才能共用这次编辑的脏区。
            config.voxels = entity.config.voxels.clone();
            let mut detach = config.voxels.begin_edit();
            for index in (0..topology.len()).filter(|&i| i != keep) {
                let child_id = SpatialId {
                    scope: id.scope,
                    local: last_id
                        .checked_add(children.len() as u64 + 1)
                        .ok_or("spatial id overflow")?,
                };
                let mut child = Configuration {
                    revision: 1,
                    ..Configuration::default()
                };
                let mut insert = child.voxels.begin_edit();
                topology
                    .try_visit_pieces(index, |piece| match piece {
                        Piece::Block(coord, slot) => {
                            match slot {
                                Slot::Chunk(chunk) => insert.set_block(coord, chunk.clone())?,
                                Slot::Uniform(full) => {
                                    insert.set_block_uniform(coord, full.symbol())?
                                }
                                Slot::Empty => unreachable!("no component in air"),
                            }
                            detach.clear_block(coord)
                        }
                        Piece::Cell(cell, symbol) => {
                            insert.set(cell, symbol)?;
                            detach.set(cell, Symbol::AIR)
                        }
                    })
                    .map_err(|e| format!("invalid fragment: {e:?}"))?;
                insert.publish();
                if let Some(parts) = installs.remove(&index) {
                    child.parts.current = child.parts.prepare(parts)?;
                }
                let local = Topology::compile(&child.voxels.snapshot(), None);
                let mut rigid =
                    Rigid::compile(child_id, &child, topology.root(index), local, None)?;
                rigid.inherit(source, false);
                children.push(Fragment {
                    id: child_id,
                    config: child,
                    rigid,
                    orders: orders.remove(&index).unwrap_or_default(),
                });
            }
            if order.is_none() {
                for cell in rotor::disk_cells() {
                    detach
                        .set(cell, Symbol::AIR)
                        .map_err(|e| format!("invalid disk: {e:?}"))?;
                }
            }
            for place in [false, true] {
                for change in order.into_iter().flat_map(|tx| tx.changes()) {
                    let cell = change.cell;
                    let symbol = version.symbol_at(cell);
                    if symbol.is_air() == place || (place && topology.component(cell) != Some(keep))
                    {
                        continue;
                    }
                    detach
                        .set(cell, symbol)
                        .map_err(|e| format!("invalid retained voxel: {e:?}"))?;
                }
            }
            detach.publish();
            Topology::compile(&config.voxels.snapshot(), Some(&source.topology))
        };
        let mut root = Rigid::compile(id, &config, anchor, topology, Some(source))?;
        root.inherit(source, true);
        Ok(Self {
            parent: Some(root),
            config,
            children,
            count,
        })
    }

    fn last_id(&self, previous: u64) -> u64 {
        self.children.last().map_or(previous, |c| c.id.local)
    }

    fn owner(&self, base: SpatialId, key: PartKey) -> SpatialId {
        self.children
            .iter()
            .find(|f| f.config.parts.current.get(key).is_some())
            .map_or(base, |f| f.id)
    }
}

fn order_owner(
    topology: &Topology,
    config: &Configuration,
    tx: &Modification,
    keep: usize,
) -> Result<usize, String> {
    if tx.weld.is_some() {
        // The selected face is version-bound; the weld will fail its recheck after this split.
        return Ok(keep);
    }
    let mut owner = None;
    let mut claim = |candidate| {
        if owner
            .replace(candidate)
            .is_some_and(|value| value != candidate)
        {
            return Err("pending operation spans separate structures");
        }
        Ok(())
    };
    for change in tx.part_changes() {
        let p = match change {
            PartChange::Install(p) | PartChange::Remove(p) => p,
        };
        if let Some(index) = p.support().and_then(|cell| topology.component(cell)) {
            claim(index)?;
        }
    }
    for c in tx.changes() {
        if let Some(index) = topology.component(c.cell) {
            claim(index)?;
        }
    }
    if let Some(owner) = owner {
        return Ok(owner);
    }
    let mut neighbor = None;
    for c in tx.changes().iter().filter(|c| !c.after.is_air()) {
        for dir in [
            IVec3::X,
            IVec3::NEG_X,
            IVec3::Y,
            IVec3::NEG_Y,
            IVec3::Z,
            IVec3::NEG_Z,
        ] {
            let Some(cell) = c.cell.checked_add(dir) else {
                continue;
            };
            if let Some(index) = topology.component(cell)
                && connected(c.after, config.voxels.symbol_at(cell), dir)
                && neighbor.replace(index).is_some_and(|value| value != index)
            {
                return Ok(keep);
            }
        }
    }
    Ok(neighbor.unwrap_or(keep))
}

#[derive(Default)]
struct RotorChanges {
    release: Vec<(PartKey, SpatialId, Partition)>,
    install: Vec<(SpatialId, PartKey, SpatialId, Configuration, Rigid)>,
}

impl RotorChanges {
    fn prepare(
        world: &LogicWorld,
        id: SpatialId,
        serial: u64,
        plan: &Partition,
    ) -> Result<Self, String> {
        let mut out = Self::default();
        let entity = &world.entities[&id];
        let source = &entity.simulation.rigid.as_ref().unwrap().body;
        let order = entity.agenda.reservations.order(serial).unwrap();
        let mut last = plan.last_id(world.last_id);
        for change in order.part_changes() {
            if let PartChange::Remove(p) = change
                && p.kind().is_rotor()
            {
                let head = world.physics.rotors.axes[&p.key()].head;
                let cut = Partition::release(head, &world.entities[&head], last)?;
                last = cut.last_id(last);
                out.release.push((p.key(), head, cut));
            }
        }
        for change in order.part_changes() {
            let PartChange::Install(p) = change else {
                continue;
            };
            if !p.kind().is_rotor() {
                continue;
            }
            last = last.checked_add(1).ok_or("spatial id overflow")?;
            let head = SpatialId {
                scope: id.scope,
                local: last,
            };
            let base = plan.owner(id, p.key());
            let config = Configuration {
                voxels: rotor::disk(),
                revision: 1,
                ..Default::default()
            };
            let topology = Topology::compile(&config.voxels.snapshot(), None);
            let mut disk = Rigid::compile(head, &config, IVec3::new(1, 1, 0), topology, None)?;
            disk.body.pose = rotor::mounted_pose(source.pose, p.resolved());
            disk.body.linear = source.velocity_at(disk.body.center());
            disk.body.angular = source.angular;
            out.install.push((base, p.key(), head, config, disk));
        }
        Ok(out)
    }
}

impl LogicWorld {
    pub(in crate::logic) fn settle_physical(
        &mut self,
        physical: Vec<SpatialId>,
        tick: u64,
        outcomes: &mut Vec<Outcome>,
    ) -> usize {
        if physical.is_empty() {
            return 0;
        }
        let mut due = Vec::new();
        let mut changed = BTreeSet::new();
        for id in physical {
            changed.insert(id);
            due.extend(
                self.entities[&id]
                    .agenda
                    .reservations
                    .iter()
                    .filter(|(_, tx)| tx.due() <= tick)
                    .map(|(serial, tx)| (tx.due(), serial, id)),
            );
        }
        due.sort_unstable();
        let mut committed = 0;
        let mut relocated = BTreeMap::new();
        for (_, serial, original) in due {
            let id = relocated.get(&serial).copied().unwrap_or(original);
            let e = &self.entities[&id];
            let tx = TransactionId {
                target: e.agenda.reservations.origin(serial, id),
                serial,
            };
            let weld = e.agenda.reservations.order(serial).unwrap().weld;
            let checked = weld.map_or(Ok(()), |w| self.check_weld(w, tx));
            let (plan, rotors) = match checked.and_then(|()| {
                let e = self.entities.get_mut(&id).unwrap();
                let plan = Partition::build(id, e, serial, self.last_id, &self.physics)?;
                if plan.parent.is_none() && self.physics.shafts.pending(id) {
                    return Err("旋转轴仍有待结算的根体反作用".into());
                }
                let rotors = RotorChanges::prepare(self, id, serial, &plan)?;
                Ok((plan, rotors))
            }) {
                Ok(p) => p,
                Err(reason) => {
                    let e = self.entities.get_mut(&id).unwrap();
                    e.agenda.rejected += 1;
                    e.agenda.finish_order(serial, |_| {});
                    if let Some(weld) = weld {
                        self.release_source(weld, tx);
                    }
                    outcomes.push(Outcome::Rejected(tx, reason));
                    continue;
                }
            };
            // All fallible work, including every destination index, precedes this hand-off.
            let mut e = self.entities.remove(&id).unwrap();
            if let Some(weld) = weld {
                self.consume_source(weld, &mut e);
                self.physics.publish(weld.source.entity, None);
                changed.remove(&weld.source.entity);
            }
            e.agenda.finish_order(serial, |key| {
                e.simulation.parts.detach(id, key, &mut self.checks)
            });
            outcomes.push(Outcome::Committed(tx, plan.config.revision));
            committed += plan.count;
            self.publish_partition(id, e, plan, &mut relocated, &mut changed);
            for (key, head, cut) in rotors.release {
                let shafts = Arc::make_mut(&mut self.physics.rotors);
                shafts.heads.remove(&head);
                shafts.axes.remove(&key);
                let disk = self.entities.remove(&head).unwrap();
                self.publish_partition(head, disk, cut, &mut relocated, &mut changed);
            }
            for (base, key, head, config, disk) in rotors.install {
                self.publish_new(head, config, disk.body.pose, Some(disk));
                Arc::make_mut(&mut self.physics.rotors).insert(base, key, head);
            }
        }
        for id in changed {
            let e = self.entities.get_mut(&id).unwrap();
            let at = e.agenda.preview_physical(&mut e.config);
            e.schedule(&mut self.editing, id, at);
        }
        committed
    }

    fn publish_partition(
        &mut self,
        id: SpatialId,
        mut e: SpatialEntity,
        plan: Partition,
        relocated: &mut BTreeMap<u64, SpatialId>,
        changed: &mut BTreeSet<SpatialId>,
    ) {
        for fragment in plan.children {
            let child = fragment.id;
            let mut agenda = Agenda::default();
            for ticket in fragment.orders {
                e.agenda.transfer(ticket, id, &mut agenda);
                relocated.insert(ticket, child);
            }
            let mut parts = PartState::default();
            for p in fragment.config.parts.current.iter() {
                if p.kind().is_rotor()
                    && let Some(axis) = Arc::make_mut(&mut self.physics.rotors)
                        .axes
                        .get_mut(&p.key())
                {
                    axis.base = child;
                }
                e.simulation
                    .parts
                    .transfer(id, child, p.key(), &mut parts, &mut self.checks);
            }
            self.last_id = child.local;
            self.entities.insert(
                child,
                SpatialEntity {
                    family: e.family,
                    config: fragment.config,
                    simulation: Simulation {
                        pose: e.simulation.pose,
                        rigid: Some(fragment.rigid),
                        parts,
                    },
                    agenda,
                    edit_at: None,
                },
            );
            self.physics.publish(child, self.entities.get(&child));
            changed.insert(child);
        }
        if let Some(root) = plan.parent {
            e.simulation.rigid = Some(root);
            e.config = plan.config;
            self.entities.insert(id, e);
            changed.insert(id);
        } else {
            e.schedule(&mut self.editing, id, None);
            self.physics.tractor.forget(id);
            changed.remove(&id);
        }
        self.physics.publish(id, self.entities.get(&id));
    }
}

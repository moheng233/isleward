//! M1 extension to the existing, single-owner M0 scatter protocol.
//! Raw arena bindings are crate-only and must never outlive a submitted frame.
use super::*;

pub(crate) struct M1Edit<'a> {
    tree: &'a mut GpuTree,
    plan: Option<Plan>,
    stage: Staged,
    target: Arc<ModelVersion>,
    old_root: [u32; 4],
    pub maintenance: Duration,
    pub derive: Duration,
    pub stage_time: Duration,
}

impl GpuTree {
    pub(crate) fn m1_banks(&self) -> &[wgpu::Buffer; BANKS] {
        &self.buffers
    }

    pub(crate) fn m1_begin(
        &mut self,
        target: Arc<ModelVersion>,
    ) -> Result<Option<M1Edit<'_>>, Error> {
        let start = Instant::now();
        self.collect()?;
        let maintained = Instant::now();
        if !self.guarded.is_empty() {
            return Err(Error::InvalidScatter(
                "M1 requires the preceding joint receipt",
            ));
        }
        let scatter = self
            .scatter
            .as_ref()
            .ok_or(Error::InvalidScatter("M1 requires M0 compute scatter"))?;
        let old_root = self.host.publication();
        let Some(mut plan) = self.host.derive_traced(&target)? else {
            return Ok(None);
        };
        let derived = Instant::now();
        let stage = match scatter.stage(
            &self.device,
            &plan,
            self.cap.bytes(),
            self.revision(),
            false,
        ) {
            Ok(staged) => staged,
            Err(e) => {
                self.host.cancel(&mut plan);
                return Err(e);
            }
        };
        let staged = Instant::now();
        Ok(Some(M1Edit {
            tree: self,
            plan: Some(plan),
            stage,
            target,
            old_root,
            maintenance: maintained - start,
            derive: derived - maintained,
            stage_time: staged - derived,
        }))
    }

    pub(crate) fn m1_confirm(&mut self, ticket: &Ticket) -> Result<(), Error> {
        wait(&self.device, ticket.index.clone())?;
        self.collect()?;
        if !self.guarded.is_empty() {
            return Err(Error::Gpu(
                "M1 joint receipt was not observable after submission wait".into(),
            ));
        }
        Ok(())
    }
}

impl M1Edit<'_> {
    pub(crate) fn old_root(&self) -> [u32; 4] {
        self.old_root
    }
    pub(crate) fn origins(&self) -> &[IVec3] {
        &self
            .plan
            .as_ref()
            .expect("pending M1 plan")
            .traced_brick_origins
    }
    pub(crate) fn candidates(&self) -> usize {
        self.plan
            .as_ref()
            .expect("pending M1 plan")
            .candidate_bricks
    }
    pub(crate) fn banks(&self) -> &[wgpu::Buffer; BANKS] {
        &self.tree.buffers
    }
    pub(crate) fn seal(&self) -> (&wgpu::Buffer, u64) {
        self.stage.publication()
    }
    pub(crate) fn ingress(&self) -> u64 {
        self.stage.ingress_bytes
    }
    pub(crate) fn encode_upload(&self, enc: &mut wgpu::CommandEncoder) -> usize {
        self.tree
            .scatter
            .as_ref()
            .expect("M1 scatter owner")
            .encode(enc, &self.stage)
    }

    /// All M1 producers and the guarded slot-directory publication are already
    /// encoded. `consume` is sequenced after the one M0 root copy, on the same
    /// command buffer. No other readers can observe intermediate live pointers.
    pub(crate) fn submit(
        mut self,
        mut enc: wgpu::CommandEncoder,
        consume: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<Ticket, Error> {
        let tree = &mut *self.tree;
        let (seal, at) = self.stage.publication();
        enc.copy_buffer_to_buffer(
            seal,
            at,
            &tree.buffers[PUBLISH.bank],
            PUBLISH.offset(),
            Some(PUBLISH.size()),
        );
        consume(&mut enc);
        self.stage.encode_receipt(&mut enc);
        // On rejection the plan is still owned by self and Drop cancels it.
        let index = crate::gpu::submit_native(&tree.queue, [enc.finish()], "M1 joint publication")?;
        let ticket = Ticket::after_submit(&tree.queue, index, Instant::now());
        tree.frame += 1;
        let mut plan = self.plan.take().expect("M1 plan owned through submit");
        let undo = tree.host.commit_guarded(&mut plan, self.target.clone());
        tree.guarded.push_back(Guarded {
            frame: tree.frame,
            target: self.target.version(),
            receipt: self.stage.map_receipt(),
            undo,
        });
        tree.retire(&mut plan, &ticket);
        Ok(ticket)
    }
}

impl Drop for M1Edit<'_> {
    fn drop(&mut self) {
        if let Some(mut p) = self.plan.take() {
            self.tree.host.cancel(&mut p);
        }
    }
}

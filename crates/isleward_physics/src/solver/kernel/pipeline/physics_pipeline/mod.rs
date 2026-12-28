// Adapted by Isleward from Rapier b0f27467, src/pipeline/physics_pipeline/mod.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::geometry::{
    BroadPhaseBvh, BroadPhasePairEvent, ColliderHandle, ContactManifoldIndex,
};
mod quarantine;
pub use quarantine::Quarantine;
mod solve;
mod substep;

struct DeferredBvhOptimizeJob<T> {
    pending: std::sync::Arc<std::sync::Mutex<Option<T>>>,
    receiver: std::sync::mpsc::Receiver<T>,
    sender: std::sync::mpsc::Sender<T>,
    run: fn(&mut T),
}

impl<T: Send + 'static> DeferredBvhOptimizeJob<T> {
    fn spawn(task: T, run: fn(&mut T)) -> Self {
        let pending = std::sync::Arc::new(std::sync::Mutex::new(Some(task)));
        let worker_pending = std::sync::Arc::clone(&pending);
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker_sender = sender.clone();

        rayon::spawn(move || {
            let Some(mut task) = worker_pending.lock().unwrap().take() else {
                return;
            };
            run(&mut task);
            let _ = worker_sender.send(task);
        });

        Self {
            pending,
            receiver,
            sender,
            run,
        }
    }

    fn join(self) -> T {
        // If the Rayon job is still queued, take over its work here before
        // blocking on the result channel. This avoids depending on another
        // worker waking up to run it.
        if let Some(mut task) = self.pending.lock().unwrap().take() {
            (self.run)(&mut task);
            let _ = self.sender.send(task);
        }

        // Drop the helper sender before waiting so a worker panic still
        // disconnects the channel instead of leaving recv() blocked forever.
        drop(self.sender);
        self.receiver
            .recv()
            .expect("the deferred BVH optimization task died")
    }
}

pub struct PhysicsPipeline {
    joint_constraint_indices: Vec<ContactManifoldIndex>,
    joint_selection_primed: bool,
    broad_phase_events: Vec<BroadPhasePairEvent>,
    end_step_collider_aabbs: Vec<(ColliderHandle, crate::solver::kernel::geometry::Aabb)>,
    quarantine: Quarantine,

    active_body_handles: Vec<crate::solver::kernel::dynamics::RigidBodyHandle>,
    sleep_observations: Vec<(u32, bool)>,
    staged_solver: crate::solver::kernel::dynamics::StagedIslandSolver,

    deferred_bvh: std::sync::Mutex<
        Option<DeferredBvhOptimizeJob<crate::solver::kernel::geometry::DeferredBvhOptimize>>,
    >,
    deferred_bvh_inline: Option<crate::solver::kernel::geometry::DeferredBvhOptimize>,
}

impl PhysicsPipeline {
    pub fn new() -> PhysicsPipeline {
        PhysicsPipeline {
            active_body_handles: vec![],
            sleep_observations: Vec::new(),
            staged_solver: crate::solver::kernel::dynamics::StagedIslandSolver::new(),

            deferred_bvh: std::sync::Mutex::new(None),
            deferred_bvh_inline: None,

            joint_constraint_indices: vec![],
            joint_selection_primed: false,
            broad_phase_events: vec![],
            end_step_collider_aabbs: vec![],
            quarantine: Quarantine::default(),
        }
    }

    fn join_deferred_bvh_optimize(&mut self, broad_phase: &mut BroadPhaseBvh) {
        if let Some(job) = self.deferred_bvh.get_mut().unwrap().take() {
            let task = job.join();
            broad_phase.finish_deferred_optimize(task);
            return;
        }

        if let Some(mut task) = self.deferred_bvh_inline.take() {
            task.run();
            broad_phase.finish_deferred_optimize(task);
        }
    }
}

#[cfg(test)]
mod test;

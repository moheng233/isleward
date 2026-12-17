use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};

use super::super::CompiledSceneError;
use crate::gpu::scene_shared::mesh::ChunkMeta;

/// 只推进一次设备状态。返回 true 证明调用前已提交的同队列工作均已完成。
pub(super) fn pump(device: &wgpu::Device) -> Result<bool, CompiledSceneError> {
    device
        .poll(wgpu::PollType::Poll)
        .map(|status| status.is_queue_empty())
        .map_err(|error| CompiledSceneError::new(format!("GPU scene submission poll: {error}")))
}

enum Completion {
    Unconfirmed,
    Callback(Arc<AtomicBool>),
    Confirmed,
}

/// 保留准确的提交索引；调度层以确认完成为条件回收工作字节。
pub(super) struct SubmissionTicket {
    index: wgpu::SubmissionIndex,
    completion: Completion,
}

impl SubmissionTicket {
    /// 仅在同一 queue 成功提交 compact 后调用。若注册间隙有其他提交，
    /// 回调至多延后；需要背压时仍可只等本次索引。
    pub(super) fn after_submit(queue: &wgpu::Queue, index: wgpu::SubmissionIndex) -> Self {
        let signal = Arc::new(AtomicBool::new(false));
        let callback = signal.clone();
        queue.on_submitted_work_done(move || callback.store(true, Ordering::Release));
        Self {
            index,
            completion: Completion::Callback(signal),
        }
    }

    /// 取消 map 后不再有成功映射回执。用队列回调证明完成，避免持续绘制时等不到 QueueEmpty。
    pub(super) fn track(&mut self, queue: &wgpu::Queue) {
        if matches!(self.completion, Completion::Unconfirmed) {
            *self = Self::after_submit(queue, self.index.clone());
        }
    }

    /// 不触及设备；先由调度层统一 pump，再检查信号。
    pub(super) fn try_complete(&self) -> bool {
        match &self.completion {
            Completion::Unconfirmed => false,
            Completion::Callback(signal) => signal.load(Ordering::Acquire),
            Completion::Confirmed => true,
        }
    }

    pub(super) fn wait(
        &mut self,
        device: &wgpu::Device,
        deadline: Instant,
    ) -> Result<(), CompiledSceneError> {
        if self.try_complete() {
            return Ok(());
        }
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return Err(CompiledSceneError::new(
                "GPU scene submission wait deadline exceeded",
            ));
        }
        let status = device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(self.index.clone()),
                timeout: Some(timeout),
            })
            .map_err(|error| {
                CompiledSceneError::new(format!("GPU scene submission wait: {error}"))
            })?;
        if !status.wait_finished() {
            return Err(CompiledSceneError::new(
                "GPU scene submission wait returned without completion",
            ));
        }
        self.completion = Completion::Confirmed;
        Ok(())
    }
}

type MapStatus = Result<(), wgpu::BufferAsyncError>;

enum MapReply {
    Pending(mpsc::Receiver<MapStatus>),
    Ready,
}

impl MapReply {
    fn channel() -> (mpsc::SyncSender<MapStatus>, Self) {
        let (tx, rx) = mpsc::sync_channel(1);
        (tx, Self::Pending(rx))
    }

    fn try_status(&self) -> Option<Result<(), CompiledSceneError>> {
        let Self::Pending(rx) = self else {
            return Some(Ok(()));
        };
        match rx.try_recv() {
            Ok(status) => Some(map_status(status)),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(callback_disconnected())),
        }
    }

    fn wait_status(&self, deadline: Instant) -> Result<(), CompiledSceneError> {
        let Self::Pending(rx) = self else {
            return Ok(());
        };
        let status = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|error| match error {
                mpsc::RecvTimeoutError::Timeout => {
                    CompiledSceneError::new("GPU batch metadata callback wait deadline exceeded")
                }
                mpsc::RecvTimeoutError::Disconnected => callback_disconnected(),
            })?;
        map_status(status)
    }

    fn discard(self) -> bool {
        matches!(self.try_status(), Some(Ok(())))
    }
}

struct MappedStaging(wgpu::Buffer);

impl Drop for MappedStaging {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

struct Readback {
    // 先关闭回执，再 unmap；unmap 也可能同步触发取消回调。
    reply: MapReply,
    staging: MappedStaging,
}

/// 独占单波 staging 和一次 map 回执；未能读取不等于 GPU 工作已完成。
pub(super) struct MetadataTicket {
    submission: SubmissionTicket,
    readback: Option<Readback>,
    batches: usize,
}

impl MetadataTicket {
    /// staging 的最后一次 GPU 使用必须在此提交中；成功映射才可作为其完成证据。
    pub(super) fn new(staging: wgpu::Buffer, index: wgpu::SubmissionIndex, batches: usize) -> Self {
        let staging = MappedStaging(staging);
        let (tx, reply) = MapReply::channel();
        staging
            .0
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |status| {
                let _ = tx.try_send(status);
            });
        Self {
            submission: SubmissionTicket {
                index,
                completion: Completion::Unconfirmed,
            },
            readback: Some(Readback { reply, staging }),
            batches,
        }
    }

    pub(super) fn try_take(&mut self) -> Result<Option<Vec<ChunkMeta>>, CompiledSceneError> {
        self.pending()?
            .reply
            .try_status()
            .map(|status| self.finish(status))
            .transpose()
    }

    /// 只等待并保留成功回执；调用方随后用 try_take 读回，不把解析算进等待。
    pub(super) fn wait(
        &mut self,
        device: &wgpu::Device,
        deadline: Instant,
    ) -> Result<(), CompiledSceneError> {
        let status = match self.pending()?.reply.try_status() {
            Some(status) => status,
            None => self.submission.wait(device, deadline).and_then(|()| {
                // 并发 poll 可能已摘走回调但尚未派发；只等同一截止点的余量。
                self.pending()?.reply.wait_status(deadline)
            }),
        };
        if let Err(error) = status {
            self.abandon_mapping();
            return Err(error);
        }
        self.submission.completion = Completion::Confirmed;
        self.readback.as_mut().ok_or_else(consumed)?.reply = MapReply::Ready;
        Ok(())
    }

    /// 丢弃读回；返回仍未确认的提交，必须带着原工作字节交回调度层跟踪。
    pub(super) fn discard(mut self) -> Option<SubmissionTicket> {
        self.abandon_mapping();
        (!self.submission.try_complete()).then_some(self.submission)
    }

    fn pending(&self) -> Result<&Readback, CompiledSceneError> {
        self.readback.as_ref().ok_or_else(consumed)
    }

    fn abandon_mapping(&mut self) {
        if let Some(Readback { reply, staging }) = self.readback.take() {
            if reply.discard() {
                self.submission.completion = Completion::Confirmed;
            }
            drop(staging);
        }
    }

    fn finish(
        &mut self,
        status: Result<(), CompiledSceneError>,
    ) -> Result<Vec<ChunkMeta>, CompiledSceneError> {
        let readback = self.readback.take().ok_or_else(consumed)?;
        status?;
        self.submission.completion = Completion::Confirmed;
        let view = readback
            .staging
            .0
            .slice(..)
            .get_mapped_range()
            .map_err(|error| {
                CompiledSceneError::new(format!("cannot read GPU batch metadata: {error}"))
            })?;
        // view 先于 readback 销毁，保证 unmap 时没有活跃视图。
        decode_tails(&view, self.batches)
    }
}

fn consumed() -> CompiledSceneError {
    CompiledSceneError::new("GPU batch metadata ticket already consumed or discarded")
}

fn map_status(status: MapStatus) -> Result<(), CompiledSceneError> {
    status
        .map_err(|error| CompiledSceneError::new(format!("cannot map GPU batch metadata: {error}")))
}

fn callback_disconnected() -> CompiledSceneError {
    CompiledSceneError::new("GPU batch metadata callback disconnected")
}

fn decode_tails(bytes: &[u8], batches: usize) -> Result<Vec<ChunkMeta>, CompiledSceneError> {
    let (metas, remainder) = bytes.as_chunks::<{ size_of::<ChunkMeta>() }>();
    if metas.len() != batches || !remainder.is_empty() {
        return Err(CompiledSceneError::new("invalid GPU batch tail length"));
    }
    Ok(metas
        .iter()
        .map(|bytes| bytemuck::pod_read_unaligned(bytes))
        .collect())
}

#[cfg(test)]
mod tests;

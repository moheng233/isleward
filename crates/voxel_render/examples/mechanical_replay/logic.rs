//! 帧号触发的真实单写者，不预烘两个模型。容量一的请求/发布队列约束在途版本。
use crate::{
    Result,
    workload::{Edit, World},
};
use std::{
    sync::mpsc::{self, Receiver, SyncSender},
    thread::JoinHandle,
    time::Instant,
};
use voxel::VoxelModel;

struct Published {
    tick: u32,
    event: Edit,
    models: Vec<(usize, u64, VoxelModel)>,
    published: Instant,
}
type Reply = std::result::Result<Published, String>;
pub struct Logic {
    tx: Option<SyncSender<u32>>,
    rx: Receiver<Reply>,
    worker: Option<JoinHandle<()>>,
}
impl Logic {
    pub fn spawn(mut w: World) -> Result<Self> {
        let (tx, jobs) = mpsc::sync_channel::<u32>(1);
        let (replies, rx) = mpsc::sync_channel::<Reply>(1);
        let worker = std::thread::Builder::new()
            .name("mechanical-logic-writer".into())
            .spawn(move || {
                for (j, tick) in jobs.iter().enumerate() {
                    let r = (|| -> Result<Published> {
                        if tick as usize != j * 3 + 2 {
                            return Err("跳过或重复逻辑事件".into());
                        }
                        let prev: Vec<_> = w.models.iter().map(VoxelModel::version).collect();
                        let event = w.edit(tick)?.ok_or("计划内编辑未发布")?;
                        let models = event
                            .entities
                            .iter()
                            .map(|&i| (i, prev[i], w.models[i].clone()))
                            .collect();
                        Ok(Published {
                            tick,
                            event,
                            models,
                            published: Instant::now(),
                        })
                    })()
                    .map_err(|e| e.to_string());
                    if replies.send(r).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            rx,
            worker: Some(worker),
        })
    }
    pub fn request(&self, i: u32) -> Result<()> {
        if i % 3 == 2 {
            self.tx.as_ref().ok_or("逻辑线程已关闭")?.send(i)?;
        }
        Ok(())
    }
    pub fn install(&self, i: u32, models: &mut [VoxelModel]) -> Result<Option<(Edit, Instant)>> {
        if i % 3 != 2 {
            return Ok(None);
        }
        let m = self.rx.recv()??;
        if m.tick != i
            || m.models.len() != m.event.entities.len()
            || m.models
                .iter()
                .zip(&m.event.entities)
                .any(|((id, base, v), expected)| {
                    id != expected || models[*id].version() != *base || v.version() == *base
                })
        {
            return Err("逻辑发布组与当前帧或基线版本不一致".into());
        }
        for (id, _, model) in m.models {
            models[id] = model;
        }
        Ok(Some((m.event, m.published)))
    }
    pub fn close(&mut self) -> Result<()> {
        self.tx.take();
        if let Some(h) = self.worker.take() {
            h.join().map_err(|_| "逻辑线程异常结束")?;
        }
        Ok(())
    }
}
impl Drop for Logic {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

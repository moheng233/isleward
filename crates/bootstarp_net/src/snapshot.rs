//! 简单复制的双缓冲快照存储（DESIGN.md §5.5 A / §5.2）。
//!
//! 高频小数据（Transform/Velocity 等）**不经消息队列**：网络线程收包后
//! 反序列化，把某实体某组件的最新字段值直接写入**双缓冲快照存储**
//! （front/back 两份，原子交换），模拟线程每 tick 读 front 侧——
//! 实现「高频小数据零队列开销、网络线程直写、模拟线程直读」。
//!
//! 缓冲语义：写入端向 back 累积，**`flip()` 原子交换**使累积对读者可见
//! （渲染帧双缓冲同构）；读者始终读 front（上次 flip 时点的完整快照）。
//! back 在每次写入前**自 front 继承**（拷贝全量），保证 flip 后读者看到的
//! 是完整世界快照而非增量——这正是「快照」语义（最新值覆盖，消失才删除）。

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ahash::AHashMap;

use crate::netid::NetId;

/// 一条快照数据（序列化后的最新组件字节）。
#[derive(Debug, Clone)]
pub struct SnapshotData {
    /// 实体。
    pub net_id: NetId,
    /// 快照序列号（写入端递增，用于丢包/乱序检测）。
    pub seq: u64,
    /// 组件数据字节（量化差分后的最新值）。
    pub bytes: Arc<[u8]>,
}

/// 双缓冲存储的一端缓冲（component 键 → 实体 → 最新快照）。
type Buffer = AHashMap<u64, AHashMap<NetId, SnapshotData>>;

/// 双缓冲核心：两份缓冲 + 原子 front 索引 + back 继承标记。
struct DoubleBuffer {
    buffers: [Mutex<Buffer>; 2],
    /// front 索引（0 或 1），模拟线程读这侧。
    front: AtomicUsize,
    /// back 是否已自 front 继承（每 flip 周期只需继承一次）。
    back_inherited: Mutex<bool>,
    /// 写入端递增的全局序列号。
    seq: std::sync::atomic::AtomicU64,
}

impl DoubleBuffer {
    fn new() -> Self {
        DoubleBuffer {
            buffers: [Mutex::new(AHashMap::new()), Mutex::new(AHashMap::new())],
            front: AtomicUsize::new(0),
            back_inherited: Mutex::new(true),
            seq: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// 确保 back 自 front 继承（拷贝全量快照），返回 back 索引。
    fn inherited_back(&self) -> usize {
        let front = self.front.load(Ordering::Acquire);
        let back = front ^ 1;
        let mut inherited = self.back_inherited.lock().expect("继承标记中毒");
        if !*inherited {
            let source = self.buffers[front].lock().expect("快照缓冲中毒").clone();
            *self.buffers[back].lock().expect("快照缓冲中毒") = source;
            *inherited = true;
        }
        back
    }
}

/// 快照写入端（网络线程持有）。
pub struct SnapshotWriter {
    inner: Arc<DoubleBuffer>,
}

impl SnapshotWriter {
    /// 向 back 缓冲累积某实体某组件的最新快照（`flip` 前对读者不可见）。
    ///
    /// `component_key` 建议用组件类型的 schema 指纹或 TypeId 哈希，两端约定一致。
    pub fn write(&self, component_key: u64, net_id: NetId, bytes: Arc<[u8]>) {
        let back = self.inner.inherited_back();
        let seq = self.inner.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let mut buffer = self.inner.buffers[back].lock().expect("快照缓冲中毒");
        buffer
            .entry(component_key)
            .or_default()
            .insert(net_id, SnapshotData { net_id, seq, bytes });
    }

    /// 移除某实体的全部组件快照（实体离开兴趣集合/消失，`flip` 后生效）。
    pub fn remove(&self, net_id: NetId) {
        let back = self.inner.inherited_back();
        let mut buffer = self.inner.buffers[back].lock().expect("快照缓冲中毒");
        for per_component in buffer.values_mut() {
            per_component.remove(&net_id);
        }
    }

    /// 翻帧：原子交换 front/back，使累积写入对读者可见。
    ///
    /// 交换后新 back 标记为「未继承」，下次写入前会自新 front 拷贝全量。
    /// 每网络循环末尾调用一次（§5.2：快照写入在网络线程完成）。
    pub fn flip(&self) {
        let front = self.inner.front.load(Ordering::Acquire);
        self.inner.front.store(front ^ 1, Ordering::Release);
        *self.inner.back_inherited.lock().expect("继承标记中毒") = false;
    }
}

/// 快照读取端（模拟线程持有）。
pub struct SnapshotReader {
    inner: Arc<DoubleBuffer>,
}

impl SnapshotReader {
    /// 读取某组件的最新快照集合（front 侧，不可变借用克隆为 Arc 字节）。
    pub fn read(&self, component_key: u64) -> Vec<SnapshotData> {
        let front = self.inner.front.load(Ordering::Acquire);
        let buffer = self.inner.buffers[front].lock().expect("快照缓冲中毒");
        buffer
            .get(&component_key)
            .map(|per_component| per_component.values().cloned().collect())
            .unwrap_or_default()
    }

    /// 读取某实体某组件的最新快照。
    pub fn get(&self, component_key: u64, net_id: NetId) -> Option<SnapshotData> {
        let front = self.inner.front.load(Ordering::Acquire);
        let buffer = self.inner.buffers[front].lock().expect("快照缓冲中毒");
        buffer
            .get(&component_key)
            .and_then(|per| per.get(&net_id))
            .cloned()
    }

    /// 读取全部组件键的最新快照（诊断/全量 drain）。
    pub fn read_all(&self) -> HashMap<u64, Vec<SnapshotData>> {
        let front = self.inner.front.load(Ordering::Acquire);
        let buffer = self.inner.buffers[front].lock().expect("快照缓冲中毒");
        buffer
            .iter()
            .map(|(key, per)| (*key, per.values().cloned().collect()))
            .collect()
    }
}

/// 创建一对连通的双缓冲快照端（writer 给网络线程，reader 给模拟线程）。
pub fn snapshot_pair() -> (SnapshotWriter, SnapshotReader) {
    let inner = Arc::new(DoubleBuffer::new());
    (
        SnapshotWriter {
            inner: Arc::clone(&inner),
        },
        SnapshotReader { inner },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(v: u8) -> Arc<[u8]> {
        Arc::from([v])
    }

    #[test]
    fn writes_invisible_until_flip() {
        let (writer, reader) = snapshot_pair();
        writer.write(0xAA, NetId::new(7), bytes(1));
        assert!(reader.read(0xAA).is_empty(), "flip 前读者不可见");
        writer.flip();
        assert_eq!(reader.read(0xAA).len(), 1);
    }

    #[test]
    fn write_read_latest_wins() {
        let (writer, reader) = snapshot_pair();
        let id = NetId::new(7);
        writer.write(0xAA, id, bytes(1));
        writer.write(0xAA, id, bytes(2));
        writer.flip();
        let snaps = reader.read(0xAA);
        assert_eq!(snaps.len(), 1);
        assert_eq!(&*snaps[0].bytes, &[2]);
        assert!(snaps[0].seq > 0);
    }

    #[test]
    fn front_data_survives_next_accumulation() {
        let (writer, reader) = snapshot_pair();
        let id = NetId::new(1);
        writer.write(0xAA, id, bytes(1));
        writer.flip();
        // 新一轮累积（改新 back），front 数据仍可读。
        writer.write(0xBB, id, bytes(2));
        assert_eq!(reader.read(0xAA).len(), 1);
        assert!(reader.read(0xBB).is_empty());
        writer.flip();
        assert_eq!(reader.read(0xAA).len(), 1);
        assert_eq!(reader.read(0xBB).len(), 1);
    }

    #[test]
    fn per_component_isolation() {
        let (writer, reader) = snapshot_pair();
        let id = NetId::new(1);
        writer.write(0xAA, id, bytes(1));
        writer.write(0xBB, id, bytes(2));
        writer.flip();
        assert_eq!(reader.read(0xAA).len(), 1);
        assert_eq!(reader.read(0xBB).len(), 1);
        assert!(reader.read(0xCC).is_empty());
    }

    #[test]
    fn remove_entity_clears_all_components() {
        let (writer, reader) = snapshot_pair();
        let id = NetId::new(3);
        writer.write(0xAA, id, bytes(1));
        writer.write(0xBB, id, bytes(2));
        writer.remove(id);
        writer.flip();
        assert!(reader.read(0xAA).is_empty());
        assert!(reader.read(0xBB).is_empty());
    }

    #[test]
    fn cross_thread_write_read() {
        let (writer, reader) = snapshot_pair();
        let handle = std::thread::spawn(move || {
            for i in 0..100u8 {
                writer.write(0xAA, NetId::new(u32::from(i)), bytes(i));
            }
            writer.flip();
        });
        handle.join().expect("线程 panic");
        assert_eq!(reader.read(0xAA).len(), 100);
    }
}

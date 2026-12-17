//! 事件桥接（DESIGN.md §4.0）。
//!
//! 框架预置 `GameEvent` 双通道：
//! - 框架事件（[`GameEvent`]）：生命周期、tick 边界等。
//! - 用户事件 [`Events<T>`]：手动 drain 的事件队列，系统间通信。

use std::collections::VecDeque;

/// 框架事件：由框架注入，系统在 tick 中读取。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameEvent {
    /// 模拟线程启动。
    SimStarted,
    /// 模拟线程即将停止。
    SimStopping,
    /// 一个 tick 开始（携带 tick 序号）。
    TickBegin(u64),
    /// 一个 tick 结束（携带 tick 序号）。
    TickEnd(u64),
}

/// 用户事件队列：系统间通信的手动 drain 通道。
///
/// 作为资源存入世界（见 [`crate::resource::WorldResourceExt`]）。
/// 发送方 `push`，接收方在 tick 中 `drain` 一次性取走。
#[derive(Debug)]
pub struct Events<T: Send + Sync + 'static> {
    queue: VecDeque<T>,
}

impl<T: Send + Sync + 'static> Default for Events<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + Sync + 'static> Events<T> {
    /// 新建空队列。
    pub fn new() -> Self {
        Events {
            queue: VecDeque::new(),
        }
    }

    /// 推送事件。
    pub fn push(&mut self, event: T) {
        self.queue.push_back(event);
    }

    /// 一次性取走全部已就绪事件（不保留）。
    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.queue.drain(..)
    }

    /// 查看队首事件（不取出）。
    pub fn peek(&self) -> Option<&T> {
        self.queue.front()
    }

    /// 队列长度。
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_takes_all() {
        let mut ev: Events<u32> = Events::new();
        ev.push(1);
        ev.push(2);
        let got: Vec<u32> = ev.drain().collect();
        assert_eq!(got, vec![1, 2]);
        assert!(ev.is_empty());
    }
}

//! GS1 单队列物理 extent 分配与回收。银行容量和 extent 按调用方选定的单位计数；
//! 设备限制、缓冲绑定、逻辑页表/世代及场景发布由调用方管理。
//!
//! 仅支持原生 wgpu：WebGPU 即使接受提交也不提供 `SubmissionIndex`，不能将 `None`
//! 解释为拒绝。设备失联须连同银行和页表一起重建。

#![cfg(not(target_family = "wasm"))]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    mem,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(test)]
mod tests;

pub const MIN_HISTORY_FRAMES: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub bank: usize,
    pub start: u64,
    pub units: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRequest {
    pub bank: usize,
    pub units: u64,
}

/// 唯一的分配凭证。复制 [`Extent`] 只取得坐标；丢弃凭证不会提前释放 GPU 范围。
#[derive(Debug)]
#[must_use = "应保留分配凭证，直到在最后一次使用所在的帧或之后提交退休"]
pub struct PageAllocation {
    owner: Arc<()>,
    extent: Extent,
}

impl PageAllocation {
    pub fn extent(&self) -> Extent {
        self.extent
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveError {
    InvalidBank(usize),
    EmptyExtent,
    ExceedsBankCapacity(usize),
    NoContiguousSpace(PageRequest),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmissionKind {
    /// 上传、分批构建或同帧的其他队列工作；不推进历史帧。
    Upload,
    /// 真实逻辑帧的队列边界，每帧只能使用一次。
    Frame,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    ForeignAllocation,
    FrameExhausted,
    Rejected,
}

#[derive(Clone, Debug)]
pub struct CompletionTicket {
    index: wgpu::SubmissionIndex,
    frame: u64,
    done: Arc<AtomicBool>,
}

impl CompletionTicket {
    pub fn index(&self) -> &wgpu::SubmissionIndex {
        &self.index
    }

    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// 仅真实队列回调置位；提交成功和 poll 返回均不直接证明完成。
    pub fn is_complete(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
#[must_use]
pub struct SubmittedPages {
    pub allocations: Vec<PageAllocation>,
    pub ticket: CompletionTicket,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankUsage {
    pub free_units: u64,
    pub largest_free_extent: u64,
    pub retired_units: u64,
}

/// 与同一原生 device/queue 绑定的物理银行。既不创建 GPU 缓冲，也不发布新页表。
pub struct PagePool {
    device: wgpu::Device,
    queue: wgpu::Queue,
    arena: Arena,
    frame: u64,
    history_frames: u64,
    retired: VecDeque<(CompletionTicket, Vec<PageAllocation>)>,
}

impl PagePool {
    /// `device` 与 `queue` 必须配对；`history_frames` 小于 2 则返回 `None`。
    /// 零容量银行可用于保留不启用的银行编号。
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bank_capacities: &[u64],
        history_frames: u64,
    ) -> Option<Self> {
        (history_frames >= MIN_HISTORY_FRAMES).then(|| Self {
            device: device.clone(),
            queue: queue.clone(),
            arena: Arena::new(bank_capacities),
            frame: 0,
            history_frames,
            retired: VecDeque::new(),
        })
    }

    /// 批次必须全部满足。无新分配的帧或退休提交可传 `&[]`。
    pub fn reserve(
        &mut self,
        requests: &[PageRequest],
    ) -> Result<PageReservation<'_>, ReserveError> {
        let allocations = self.arena.reserve(requests)?;
        Ok(PageReservation {
            pool: self,
            allocations,
        })
    }

    pub fn bank_usage(&self, bank: usize) -> Option<BankUsage> {
        let bank = self.arena.banks.get(bank)?;
        Some(BankUsage {
            free_units: bank.free_units,
            largest_free_extent: bank.by_size.last().map_or(0, |&(units, _)| units),
            retired_units: bank.retired_units,
        })
    }

    /// 不等待 GPU；仅释放同时满足历史窗口和完成票据的旧页。
    pub fn reclaim(&mut self) -> Result<usize, wgpu::PollError> {
        if self.retired.is_empty() {
            return Ok(0);
        }
        self.device.poll(wgpu::PollType::Poll)?;
        let mut count = 0;
        while self.retired.front().is_some_and(|(ticket, _)| {
            self.frame - ticket.frame >= self.history_frames && ticket.is_complete()
        }) {
            let (_, allocations) = self.retired.pop_front().expect("front was checked");
            count += allocations.len();
            for page in &allocations {
                self.arena.banks[page.extent.bank].retired_units -= page.extent.units;
            }
            self.arena.release(allocations);
        }
        Ok(count)
    }
}

/// 批次尚未提交，丢弃即归还全部预留。
#[must_use]
pub struct PageReservation<'pool> {
    pool: &'pool mut PagePool,
    allocations: Vec<PageAllocation>,
}

impl PageReservation<'_> {
    /// 按请求顺序返回物理坐标，用于构造命令和候选页表。
    pub fn extents(&self) -> impl ExactSizeIterator<Item = Extent> + '_ {
        self.allocations.iter().map(PageAllocation::extent)
    }

    /// 预留范围的 GPU 访问必须随本批命令提交，不得提前 `queue.write_buffer` 或另行提交。
    /// 拒绝时归还所有预留，`retire` 保持不变；接受后从 `retire` 取走旧分配，调用方不得
    /// 再提交引用它们的命令。接受只证明已入队；后续回执异常不能按拒绝回滚。
    pub fn submit(
        mut self,
        kind: SubmissionKind,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        retire: &mut Vec<PageAllocation>,
    ) -> Result<SubmittedPages, SubmitError> {
        if retire.iter().any(|page| !self.pool.arena.owns(page)) {
            return Err(SubmitError::ForeignAllocation);
        }
        let frame = match kind {
            SubmissionKind::Upload => self.pool.frame,
            SubmissionKind::Frame => self
                .pool
                .frame
                .checked_add(1)
                .ok_or(SubmitError::FrameExhausted)?,
        };

        // 从 Drop 路径摘除：提交期间 panic 或提交成功后发生异常都不是拒绝证明。
        let allocations = mem::take(&mut self.allocations);
        let Some(index) = self.pool.queue.submit(commands) else {
            self.pool.arena.release(allocations);
            return Err(SubmitError::Rejected);
        };
        self.pool.frame = frame;
        let done = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&done);
        self.pool
            .queue
            .on_submitted_work_done(move || signal.store(true, Ordering::Release));
        let ticket = CompletionTicket { index, frame, done };
        if !retire.is_empty() {
            for page in retire.iter() {
                self.pool.arena.banks[page.extent.bank].retired_units += page.extent.units;
            }
            self.pool
                .retired
                .push_back((ticket.clone(), mem::take(retire)));
        }
        Ok(SubmittedPages {
            allocations,
            ticket,
        })
    }
}

impl Drop for PageReservation<'_> {
    fn drop(&mut self) {
        self.pool.arena.release(mem::take(&mut self.allocations));
    }
}

struct Arena {
    owner: Arc<()>,
    banks: Vec<Bank>,
}

impl Arena {
    fn new(capacities: &[u64]) -> Self {
        Self {
            owner: Arc::new(()),
            banks: capacities.iter().copied().map(Bank::new).collect(),
        }
    }

    fn reserve(&mut self, requests: &[PageRequest]) -> Result<Vec<PageAllocation>, ReserveError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // 区分批次永远放不下与当前空闲范围不足；checked_sub 同时避免总需求溢出。
        let mut remaining: Vec<_> = self.banks.iter().map(|bank| bank.capacity).collect();
        for &PageRequest { bank, units } in requests {
            let space = remaining
                .get_mut(bank)
                .ok_or(ReserveError::InvalidBank(bank))?;
            if units == 0 {
                return Err(ReserveError::EmptyExtent);
            }
            *space = space
                .checked_sub(units)
                .ok_or(ReserveError::ExceedsBankCapacity(bank))?;
        }
        let mut allocations = Vec::with_capacity(requests.len());
        for &request @ PageRequest { bank, units } in requests {
            let Some(start) = self.banks[bank].take(units) else {
                self.release(allocations);
                return Err(ReserveError::NoContiguousSpace(request));
            };
            allocations.push(PageAllocation {
                owner: Arc::clone(&self.owner),
                extent: Extent { bank, start, units },
            });
        }
        Ok(allocations)
    }

    fn owns(&self, allocation: &PageAllocation) -> bool {
        Arc::ptr_eq(&self.owner, &allocation.owner)
    }

    fn release(&mut self, allocations: Vec<PageAllocation>) {
        for allocation in allocations {
            assert!(self.owns(&allocation));
            let Extent { bank, start, units } = allocation.extent;
            self.banks[bank].give(start, units);
        }
    }
}

/// Best-fit 空闲区间双索引（长度、地址）；未使用的尾部也是一个空闲区间。
struct Bank {
    capacity: u64,
    free_units: u64,
    retired_units: u64,
    by_address: BTreeMap<u64, u64>,
    by_size: BTreeSet<(u64, u64)>,
}

impl Bank {
    fn new(capacity: u64) -> Self {
        let mut bank = Self {
            capacity,
            free_units: capacity,
            retired_units: 0,
            by_address: BTreeMap::new(),
            by_size: BTreeSet::new(),
        };
        if capacity != 0 {
            bank.insert(0, capacity);
        }
        bank
    }

    fn take(&mut self, units: u64) -> Option<u64> {
        let &(available, start) = self.by_size.range((units, 0)..).next()?;
        self.remove(start, available);
        if units < available {
            self.insert(start + units, available - units);
        }
        self.free_units -= units;
        Some(start)
    }

    fn give(&mut self, mut start: u64, units: u64) {
        let mut end = start + units;
        assert!(units > 0 && end <= self.capacity);
        if let Some((&left, &len)) = self.by_address.range(..=start).next_back() {
            assert!(left + len <= start);
            if left + len == start {
                self.remove(left, len);
                start = left;
            }
        }
        if let Some((&right, &len)) = self.by_address.range(start..).next() {
            assert!(end <= right);
            if end == right {
                self.remove(right, len);
                end += len;
            }
        }
        self.insert(start, end - start);
        self.free_units += units;
    }

    fn insert(&mut self, start: u64, units: u64) {
        assert!(self.by_address.insert(start, units).is_none());
        assert!(self.by_size.insert((units, start)));
    }

    fn remove(&mut self, start: u64, units: u64) {
        assert_eq!(self.by_address.remove(&start), Some(units));
        assert!(self.by_size.remove(&(units, start)));
    }
}

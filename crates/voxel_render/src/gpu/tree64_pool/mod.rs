//! E2 M0：从生产 `ModelVersion` 派生的单实体、单队列 tree64 缓存。
//! 不生成代理或网格，不改变旧 tree64 或 CPU 权威。所有地址是池内 u32 字索引。

mod arena;
mod audit;
mod device;
mod image;
mod scatter;

#[cfg(test)]
mod tests;

pub use audit::Audit;
pub use device::{
    EditTimings, EditUpload, GpuTree, LoadTimings, ProbeBatch, ProbePoint, ProbeStamp, ProbeValue,
    Ticket,
};
pub use image::{LocatedNode16, Node16Record};

use std::fmt;

const BANKS: usize = 5;
const NODE: usize = 0;
const HEADER: usize = 1;
const PAYLOAD: usize = 2;
pub const PAGE_BYTES: u64 = 4096;
pub const RETIRE_FRAMES: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    pub node: u64,
    pub brick_header: u64,
    pub brick_payload: [u64; 3],
}

impl PoolConfig {
    pub const ISLAND: Self = Self {
        node: 32 << 20,
        brick_header: 24 << 20,
        brick_payload: [128 << 20, 128 << 20, 48 << 20],
    };

    pub const fn bytes(self) -> [u64; BANKS] {
        [
            self.node,
            self.brick_header,
            self.brick_payload[0],
            self.brick_payload[1],
            self.brick_payload[2],
        ]
    }

    fn validate(self) -> Result<(), Error> {
        for (bank, bytes) in self.bytes().into_iter().enumerate() {
            if bytes == 0 || bytes % PAGE_BYTES != 0 || bytes > (1_u64 << 30) * 4 {
                return Err(Error::InvalidCapacity { bank, bytes });
            }
        }
        Ok(())
    }
}

/// 顺序为 node、header、payload 分片 0/1/2。页占用是不为空的物理 4 KiB 页；
/// 同页内可同时存在 live/retired/free 子区间，三者按字节守恒。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolUsage {
    pub reserved_bytes: [u64; BANKS],
    pub live_bytes: [u64; BANKS],
    pub retired_bytes: [u64; BANKS],
    pub free_bytes: [u64; BANKS],
    pub occupied_pages: [u32; BANKS],
    pub free_pages: [u32; BANKS],
    pub peak_occupied_bytes: [u64; BANKS],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidCapacity {
        bank: usize,
        bytes: u64,
    },
    DeviceLimit {
        bank: usize,
        bytes: u64,
        limit: u64,
    },
    UnsupportedDevice(&'static str),
    Capacity {
        pool: &'static str,
        request_bytes: u64,
        free_bytes: u64,
    },
    InvalidRevision {
        resident: u64,
        target: u64,
        journal_base: u64,
    },
    UnsupportedSymbol {
        position: [i32; 3],
        raw: u16,
    },
    InvalidProbe(&'static str),
    InvalidScatter(&'static str),
    ScatterStagingLimit {
        bytes: u64,
        limit: u64,
    },
    ScatterRejected {
        target: u64,
        resident: u64,
        faults: u32,
        discarded: usize,
    },
    Gpu(String),
    Audit(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tree64_pool: {self:?}")
    }
}

impl std::error::Error for Error {}

impl From<super::SubmitRejected> for Error {
    fn from(e: super::SubmitRejected) -> Self {
        Self::Gpu(e.to_string())
    }
}

//! 块头：版本戳 · 占据体素计数 · 标志位（数十字节）。

/// 块头：版本戳 · 占据体素计数 · 标志位（数十字节）。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ChunkHeader {
    /// 版本戳：每次发布新快照递增；异步 job 在提交与结果上传时两次校验，过期即弃。
    pub(crate) version: u32,
    /// 占据体素计数（增量维护；0 = 空块，整个槽位可销毁）。
    pub(crate) occupied: u32,
    /// 标志位（保留，如"整块内容等于某个均匀符号"的短路标记）。
    pub(crate) flags: u32,
}

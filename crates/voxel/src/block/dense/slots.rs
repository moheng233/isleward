//! 符号槽位表：块内实际出现的不同符号（受调色板逻辑约束，上限 32 个）
//! ↔ 块内槽位编号的映射，是配对发射表的键空间基础。
//!
//! 直存形态下它是**派生缓存**（可由主体重新推导，一致性由测试断言）；
//! 本实现用增量计数维护，编辑热路径保持 O(1)、发布时零重建扫描。
//! 打包形态（S2/S3）下它就是权威调色板——两种形态共享同一份设计。
//!
//! 槽位编号的稳定契约：**发射表的有效性绑定符号组成版本**（不变量 #5）。
//! 只要槽位集合（增删）发生变化，调用方必须重建发射表；纯计数增减不会
//! 使发射表失效。

use crate::consts::MAX_SYMBOLS;
use crate::symbol::Symbol;

/// 符号槽位表已满（32 项）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableFull(pub Symbol);

/// 槽位 → (符号, 出现计数) 的紧凑数组。
///
/// 查找用线性扫描——最多 32 项，整表常驻 L1，每次扫描摊销为常数。
/// 删除用交换弹出法，插入与删除均 O(1)。
#[derive(Clone, PartialEq, Eq)]
pub struct SymbolTable {
    entries: [(u16, u16); MAX_SYMBOLS],
    len: u8,
}

impl Default for SymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SymbolTable {
    /// 空表。
    pub const fn new() -> Self {
        Self {
            entries: [(0, 0); MAX_SYMBOLS],
            len: 0,
        }
    }

    /// 当前槽位数。
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// 是否为空（无任何非空气符号）。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 符号 → 槽位编号。
    #[inline]
    pub fn slot_of(&self, sym: Symbol) -> Option<u8> {
        let s = sym.0;
        for i in 0..self.len() {
            if self.entries[i].0 == s {
                return Some(i as u8);
            }
        }
        None
    }

    /// 槽位 → 符号（越界返回 `None`）。
    #[inline]
    pub fn symbol_of(&self, slot: u8) -> Option<Symbol> {
        let i = slot as usize;
        if i < self.len() {
            Some(Symbol(self.entries[i].0))
        } else {
            None
        }
    }

    /// 槽位 → 该符号在块内的出现计数。
    #[inline]
    pub fn count_of(&self, slot: u8) -> u16 {
        self.entries[slot as usize].1
    }

    /// 插入符号；已存在则复用槽位并返回其编号。表满返回 [`TableFull`]（无副作用）。
    #[inline]
    pub fn insert(&mut self, sym: Symbol) -> Result<u8, TableFull> {
        if let Some(s) = self.slot_of(sym) {
            return Ok(s);
        }
        if self.len() == MAX_SYMBOLS {
            return Err(TableFull(sym));
        }
        let slot = self.len as usize;
        self.entries[slot] = (sym.0, 0);
        self.len += 1;
        Ok(slot as u8)
    }

    /// 增加某符号的出现计数；不存在则插入新槽位（计数置 1）。
    ///
    /// 返回 `(槽位号, 是否新插入)`。表满时返回 `Err` 且状态不变。
    #[inline]
    pub fn inc(&mut self, sym: Symbol) -> Result<(u8, bool), TableFull> {
        if let Some(s) = self.slot_of(sym) {
            self.entries[s as usize].1 += 1;
            return Ok((s, false));
        }
        let s = self.insert(sym)?;
        self.entries[s as usize].1 = 1;
        Ok((s, true))
    }

    /// 减少某符号的出现计数；归零时移除该槽位（交换弹出，O(1)）。
    ///
    /// 返回**是否发生了槽位移除**（即符号组成变化 → 发射表失效）。
    #[inline]
    pub fn dec(&mut self, sym: Symbol) -> bool {
        let Some(s) = self.slot_of(sym) else {
            // 防御：不变量保证非空气符号必在表中；若被破坏，保持计数不减。
            debug_assert!(false, "dec 作用于不在槽位表中的符号");
            return false;
        };
        let si = s as usize;
        let c = &mut self.entries[si].1;
        *c = c.saturating_sub(1);
        if *c > 0 {
            return false;
        }
        // 交换弹出：末尾槽位移入空位（O(1)）。
        let last = (self.len - 1) as usize;
        if si != last {
            self.entries[si] = self.entries[last];
        }
        self.len -= 1;
        true
    }
}

impl core::fmt::Debug for SymbolTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SymbolTable")
            .field("len", &self.len())
            .field(
                "entries",
                &self
                    .entries
                    .iter()
                    .take(self.len())
                    .map(|&(s, c)| (Symbol(s), c))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(n: u16) -> Symbol {
        Symbol(n)
    }

    #[test]
    fn insert_and_lookup() {
        let mut t = SymbolTable::new();
        assert!(t.is_empty());
        let a = t.insert(s(1)).unwrap();
        let b = t.insert(s(2)).unwrap();
        assert_eq!(t.insert(s(1)).unwrap(), a); // 复用
        assert_eq!(t.len(), 2);
        assert_eq!(t.slot_of(s(1)), Some(a));
        assert_eq!(t.symbol_of(a), Some(s(1)));
        assert_eq!(t.symbol_of(b), Some(s(2)));
        assert_eq!(t.symbol_of(2), None); // 越界
    }

    #[test]
    fn inc_dec_counts() {
        let mut t = SymbolTable::new();
        let (a, inserted) = t.inc(s(1)).unwrap();
        assert!(inserted);
        let (a2, inserted2) = t.inc(s(1)).unwrap();
        assert!(!inserted2);
        assert_eq!(a, a2);
        assert_eq!(t.count_of(a), 2);
        // 减一不移除（计数仍 > 0）。
        assert!(!t.dec(s(1)));
        assert_eq!(t.count_of(a), 1);
        // 减到零 → 槽位移除。
        assert!(t.dec(s(1)));
        assert!(t.is_empty());
    }

    #[test]
    fn swap_removal_keeps_others_valid() {
        let mut t = SymbolTable::new();
        for i in 1..=5u16 {
            t.insert(s(i)).unwrap();
        }
        // 槽位：s1→0, s2→1, s3→2, s4→3, s5→4。
        // 移除中间的 s2：交换弹出把末尾 s5（槽位 4）移到空出的槽位 1。
        assert!(t.dec(s(2)));
        assert_eq!(t.slot_of(s(2)), None);
        assert_eq!(t.len(), 4);
        // 未受影响的符号槽位不变。
        assert_eq!(t.slot_of(s(1)), Some(0));
        assert_eq!(t.slot_of(s(3)), Some(2));
        assert_eq!(t.slot_of(s(4)), Some(3));
        // 被交换弹出的符号迁移到空位。
        assert_eq!(t.slot_of(s(5)), Some(1));
        // 符号与计数一一对应完整。
        assert_eq!(t.symbol_of(1), Some(s(5)));
    }

    #[test]
    fn table_full() {
        let mut t = SymbolTable::new();
        for i in 0..MAX_SYMBOLS as u16 {
            t.insert(s(100 + i)).unwrap();
        }
        assert_eq!(t.len(), MAX_SYMBOLS);
        // 第 33 个符号失败，且状态不变。
        let err = t.insert(s(999)).unwrap_err();
        assert_eq!(err, TableFull(s(999)));
        assert_eq!(t.len(), MAX_SYMBOLS);
    }
}

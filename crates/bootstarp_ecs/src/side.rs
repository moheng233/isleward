//! 端能力类型级裁剪（编译期，零运行期开销）。
//!
//! 设计要点（DESIGN.md §4.0 / §8.2）：
//! - 零尺寸标记类型 + 关联常量，死分支在单态化后被编译器消除。
//! - **不在热路径用 `dyn Side`**（trait object 会使裁剪失效）。
//! - 泛型参数在系统注册点定死：`struct Sys<S: Side>`。

/// 端标记：编译期区分服务器/客户端能力。
pub trait Side: Send + Sync + 'static {
    /// 是否为服务器端。
    const IS_SERVER: bool;
}

/// 服务器端标记。
pub struct Server;
impl Side for Server {
    const IS_SERVER: bool = true;
}

/// 客户端标记。
pub struct Client;
impl Side for Client {
    const IS_SERVER: bool = false;
}

/// 权威方声明（用于共享系统的端能力泛型 `struct Sys<A: Authority>`）。
///
/// 与 [`Side`] 同义，但语义上强调“权威归属”（铁律三）。
/// 未来 `bootstarp_net` 的 `#[replicate(authority = ...)]` 宏将复用此标记。
pub trait Authority: Send + Sync + 'static {
    /// 权威方是否为服务器。
    const IS_SERVER: bool;
}

impl Authority for Server {
    const IS_SERVER: bool = true;
}
impl Authority for Client {
    const IS_SERVER: bool = false;
}

#[cfg(test)]
// 常量断言：验证关联常量的值符合预期，属测试意图。
#[allow(clippy::assertions_on_constants)]
mod tests {
    use super::*;

    #[test]
    fn side_constants() {
        assert!(<Server as Side>::IS_SERVER);
        assert!(!<Client as Side>::IS_SERVER);
    }

    #[test]
    fn authority_constants() {
        assert!(<Server as Authority>::IS_SERVER);
        assert!(!<Client as Authority>::IS_SERVER);
    }
}

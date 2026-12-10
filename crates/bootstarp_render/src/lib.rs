// wgpu 30 同时编入 Metal 与 Vulkan 时，Surface 的 Send/Sync 自动推导链超过默认 128 层。
#![recursion_limit = "256"]

//! # bootstarp — 轻量级游戏框架
//!
//! 基于 winit + wgpu 的 Rust 游戏框架，参考 ggez 设计，
//! 提供窗口管理、图形渲染、键盘/鼠标输入和音频播放功能。
//!
//! ## 快速开始
//!
//! ```no_run
//! use bootstarp_render::*;
//!
//! struct MyGame;
//!
//! impl EventHandler for MyGame {
//!     fn update(&mut self, ctx: &mut Context) -> GameResult {
//!         // 游戏逻辑
//!         Ok(())
//!     }
//!
//!     fn draw(&mut self, ctx: &mut Context) -> GameResult {
//!         let frame = ctx.gfx.acquire_frame()?;
//!         // 使用 ctx.gfx.device 和 ctx.gfx.queue 进行渲染
//!         frame.present();
//!         Ok(())
//!     }
//! }
//!
//! fn main() -> GameResult {
//!     let (conf, event_loop) = ContextBuilder::new("my_game", "author")
//!         .window_mode(WindowMode::default().dimensions(800.0, 600.0))
//!         .build()?;
//!     event::run(conf, event_loop, |_ctx| MyGame)
//! }
//! ```

// 模块声明
pub mod audio;
pub mod conf;
pub mod context;
pub mod error;
pub mod event;
pub mod graphics;
pub mod input;
pub mod scene;
pub mod time;
// egui 集成（feature = "egui"）：egui-winit 输入桥接 + egui-wgpu 渲染
#[cfg(feature = "egui")]
pub mod egui_ui;

// 底层库重导出（保证版本与框架内部一致）
pub use winit;
pub use wgpu;
#[cfg(feature = "egui")]
pub use egui_ui::egui;

// 核心类型重导出
pub use audio::{AudioContext, SoundData, Source};
pub use conf::{
    Conf, FpsConfig, GraphicsBackend, GraphicsOptions, TimestampQueries, WindowMode, WindowSetup,
};
pub use context::{Context, ContextBuilder};
pub use error::{BootError, GameResult};
pub use event::{ErrorOrigin, EventHandler};
pub use graphics::{Frame, GraphicsContext, OffscreenDevice};
pub use input::{KeyboardContext, MouseContext};
pub use time::TimeContext;

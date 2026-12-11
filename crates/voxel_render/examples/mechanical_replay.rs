//! 同一逻辑回放上的动态机械建造基准。用 `--help` 查看负载与测量模式。
use bootstarp_render::{GraphicsOptions, OffscreenDevice, scene::RigidPose};
use std::{error::Error, time::Instant};
use voxel::VoxelModel;

#[path = "mechanical_replay/audit.rs"]
mod audit;
#[path = "mechanical_replay/bench.rs"]
mod bench;
#[path = "mechanical_replay/cli.rs"]
mod cli;
#[path = "mechanical_replay/logic.rs"]
mod logic;
#[path = "mechanical_replay/mesh.rs"]
mod mesh;
#[path = "mechanical_replay/tape.rs"]
mod tape;
#[path = "mechanical_replay/targets.rs"]
mod targets;
#[path = "mechanical_replay/timing.rs"]
mod timing;
#[path = "mechanical_replay/tree.rs"]
mod tree;
#[path = "mechanical_replay/view.rs"]
mod view;
#[path = "mechanical_replay/window.rs"]
mod window;
#[path = "mechanical_replay/workload.rs"]
mod workload;

pub use view::View;
pub use voxel_render::scene;
pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Default)]
pub struct Upload {
    /// 后端本次实际提交的新几何载荷；不含动态相机常量或页对齐空余。
    pub bytes: u64,
    /// 网格为重建 Cell，树为本次再编译的实体；不是通用的性能单位。
    pub units: u32,
}

pub trait Frontend {
    fn update(
        &mut self,
        g: &OffscreenDevice,
        models: &[VoxelModel],
        dirty: &[usize],
    ) -> Result<Upload>;
    fn prepare(
        &mut self,
        g: &OffscreenDevice,
        poses: &[RigidPose],
        views: &[View; 4],
    ) -> Result<()>;
    /// 0 为主视角，1..=3 为平行光的三个正交级联，返回编码的 draw 数量。
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, v: usize) -> u32;
    fn revisions(&self) -> &[u64];
}

fn main() -> Result<()> {
    let Some(opts) = cli::Options::parse(std::env::args().skip(1))? else {
        return Ok(());
    };
    if opts.window {
        return window::run(opts);
    }
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(opts.mode == cli::Mode::Gpu),
    )?;
    let mut bench = bench::Bench::new(g, opts, None)?;
    while !bench.done() {
        bench.frame(Instant::now(), None)?;
    }
    bench.finish()
}

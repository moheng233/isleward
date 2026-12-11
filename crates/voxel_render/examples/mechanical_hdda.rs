//! E1 candidate only. Keep the frozen driver and its measured source hash untouched.
use bootstarp_render::{GraphicsOptions, OffscreenDevice, scene::RigidPose};
use std::{error::Error, sync::OnceLock, time::Instant};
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
#[path = "e1_hdda/mod.rs"]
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
    pub bytes: u64,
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
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, v: usize) -> u32;
    fn revisions(&self) -> &[u64];
}
static CULL: OnceLock<bool> = OnceLock::new();

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "--help".into());
    let cull = match name.as_str() {
        "hdda-on" => true,
        "hdda-off" => false,
        "--help" | "-h" => {
            println!(
                "mechanical_hdda hdda-on|hdda-off [--counts] [--probe NEW_DIR] [--probe-frames i[,i:view,...]] [--probe-new-only] [原回放参数]\n{}",
                cli::HELP
            );
            return Ok(());
        }
        _ => return Err("candidate must be hdda-on or hdda-off".into()),
    };
    CULL.set(cull).expect("one candidate per process");
    let (extra, rest) = tree::probe::Options::parse(args)?;
    let mut o = cli::Options::parse(std::iter::once("tree".to_owned()).chain(rest))?
        .ok_or("missing options")?;
    o.path = name;
    if extra.active() {
        return tree::probe::run(o, extra, cull);
    }
    if o.window {
        return window::run(o);
    }
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(o.mode == cli::Mode::Gpu),
    )?;
    let mut b = bench::Bench::new(g, o, None)?;
    while !b.done() {
        b.frame(Instant::now(), None)?;
    }
    b.finish()
}

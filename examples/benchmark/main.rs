mod cli;
mod edit;
mod forest;
mod physics;

use cli::{Case, Options};
use isleward_bench::{FORMAT, Harness, Result};
use isleward_render::RenderView;

impl Options {
    fn view(&self, device: &wgpu::Device) -> RenderView {
        let mut view = RenderView::new(device, FORMAT, self.width, self.height, self.aa);
        view.view.ao_enabled = self.ssao;
        view
    }
}

fn main() -> Result<()> {
    let Some(options) = Options::parse(std::env::args().skip(1))? else {
        println!("{}", cli::HELP);
        return Ok(());
    };
    run(options)?;
    #[cfg(feature = "tracy")]
    // SAFETY: the main thread owns this one run. All GPU callbacks have drained
    // and the workload, device and profiling handles have been dropped.
    unsafe {
        tracy_client::sys::___tracy_shutdown_profiler();
    }
    Ok(())
}

fn run(options: Options) -> Result<()> {
    let readback = matches!(options.case, Case::Forest { .. });
    let harness = Harness::new(options.width, options.height, options.gpu, readback)?;
    match options.case {
        Case::Edit => edit::run(&harness, &options),
        Case::Physics => physics::run(&harness, &options),
        Case::Forest { trees, compare_lod } => forest::run(&harness, &options, trees, compare_lod),
    }
}

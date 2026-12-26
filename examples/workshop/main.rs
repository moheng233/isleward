use isleward::{logic, part, placement};

mod pvs;
#[path = "mod.rs"]
mod workshop;

fn main() -> bootstarp_render::GameResult {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|arg| arg == "--pvs-replay") {
        return pvs::run(args.collect());
    }
    workshop::run()
}

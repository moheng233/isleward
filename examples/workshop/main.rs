use isleward::{logic, part, placement};

#[path = "mod.rs"]
mod workshop;

fn main() -> bootstarp_render::GameResult {
    workshop::run()
}

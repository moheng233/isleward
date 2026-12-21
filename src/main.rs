use isleward::{logic, part, placement};

#[path = "../examples/workshop/mod.rs"]
mod workshop;

fn main() -> bootstarp_render::GameResult {
    workshop::run()
}

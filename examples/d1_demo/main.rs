mod demo;
mod demo_host;

fn main() -> bootstarp_render::GameResult {
    demo_host::run(std::env::args().skip(1))
}

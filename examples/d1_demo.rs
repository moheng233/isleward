fn main() -> bootstarp_render::GameResult {
    isleward::demo_host::run(std::env::args().skip(1))
}

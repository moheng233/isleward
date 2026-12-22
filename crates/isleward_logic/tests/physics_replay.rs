#[path = "../examples/physics.rs"]
mod physics;

#[test]
fn static_island_replay() -> Result<(), String> {
    physics::verify(false, false)
}

#[test]
fn translating_island_replay() -> Result<(), String> {
    physics::verify(true, false)
}

use bootstarp_render::BootError;
use voxel_render::gpu::AntiAliasing;

pub mod capture;
pub mod overlay;
pub mod workshop;

pub fn parse_aa(value: &str) -> Result<AntiAliasing, BootError> {
    if value.starts_with("--") || value == "-h" {
        return Err(BootError::Config("--aa requires a value".into()));
    }
    value
        .parse()
        .map_err(|error| BootError::Config(format!("--aa: {error}")))
}

pub(super) const SIZE: u32 = 2;
pub(super) const LAYERS: u32 = 1;

pub(super) fn generate() -> Vec<u8> {
    [96, 160, 160, 96]
        .into_iter()
        .flat_map(|v| [v, v, v, 255])
        .collect()
}

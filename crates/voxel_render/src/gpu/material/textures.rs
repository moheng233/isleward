use super::{Table, Tile};
use std::io::Cursor;

const PNG_SIZE: u32 = 512;

#[derive(Default)]
pub(super) struct Tiles(Vec<(u8, Tile)>);

impl Tiles {
    pub(super) fn insert(&mut self, slot: u8, tile: Tile) -> u32 {
        if matches!(tile, Tile::Checker)
            && let Some(i) = self.0.iter().position(|(_, t)| matches!(t, Tile::Checker))
        {
            return i as u32;
        }
        let layer = self.0.len() as u32;
        self.0.push((slot, tile));
        layer
    }

    fn size(&self) -> u32 {
        match self.0.as_slice() {
            [] => 1,
            [(_, Tile::Checker)] => 2,
            _ => PNG_SIZE,
        }
    }

    pub(super) fn upload(
        self,
        device: &wgpu::Device,
        upload: Option<&wgpu::Queue>,
        table: &mut Table,
    ) -> Result<wgpu::Texture, String> {
        let size = self.size();
        let layers = self.0.len().max(1) as u32;
        if layers > device.limits().max_texture_array_layers {
            return Err("material tile count exceeds the device texture-array layer limit".into());
        }
        if size > device.limits().max_texture_dimension_2d {
            return Err("material tiles exceed the device texture dimension limit".into());
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Voxel linear material tiles"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: size.ilog2() + 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
            view_formats: &[],
        });
        for (layer, (slot, tile)) in self.0.into_iter().enumerate() {
            let queue = upload.ok_or("material tiles require an upload queue")?;
            let mut data = match tile {
                Tile::Checker => checker_rgba(size as usize),
                Tile::SrgbPng(bytes) => decode_srgb_png(bytes)
                    .map_err(|err| format!("material layer {layer}: {err}"))?,
            };
            let mut width = size as usize;
            for level in 0..texture.mip_level_count() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width as u32 * 4),
                        rows_per_image: Some(width as u32),
                    },
                    wgpu::Extent3d {
                        width: width as u32,
                        height: width as u32,
                        depth_or_array_layers: 1,
                    },
                );
                if width > 1 {
                    downsample(&mut data, width);
                    width /= 2;
                }
            }
            // A uniform mip must remain uniform even where three patches overlap.
            if matches!(tile, Tile::SrgbPng(_)) {
                table[usize::from(slot)].color = std::array::from_fn(|i| f32::from(data[i]) / 255.);
            }
        }
        Ok(texture)
    }
}

fn checker_rgba(size: usize) -> Vec<u8> {
    (0..size * size)
        .flat_map(|index| {
            let x = index % size;
            let y = index / size;
            let value = if (x < size / 2) == (y < size / 2) {
                96
            } else {
                160
            };
            [value, value, value, 255]
        })
        .collect()
}

fn decode_srgb_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut reader = png::Decoder::new(Cursor::new(bytes))
        .read_info()
        .map_err(|error| format!("invalid sRGB PNG: {error}"))?;
    let valid_header = {
        let info = reader.info();
        info.width == PNG_SIZE
            && info.height == PNG_SIZE
            && info.color_type == png::ColorType::Rgb
            && info.bit_depth == png::BitDepth::Eight
            && info.animation_control.is_none()
    };
    if !valid_header {
        return Err("sRGB PNG tiles must be 512x512 RGB8".into());
    }
    let pixels = (PNG_SIZE * PNG_SIZE) as usize;
    let mut rgb = vec![0; pixels * 3];
    reader
        .next_frame(&mut rgb)
        .map_err(|error| format!("invalid sRGB PNG frame: {error}"))?;
    let linear: [u8; 256] =
        std::array::from_fn(|i| (srgb_to_linear(i as f32 / 255.) * 255.).round() as u8);
    let mut rgba = Vec::with_capacity(pixels * 4);
    for &[r, g, b] in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[
            linear[r as usize],
            linear[g as usize],
            linear[b as usize],
            255,
        ]);
    }
    Ok(rgba)
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn downsample(data: &mut Vec<u8>, size: usize) {
    let row = size * 4;
    for y in 0..size / 2 {
        for x in 0..size / 2 {
            for channel in 0..4 {
                let src = y * 2 * row + x * 8 + channel;
                let sum = u16::from(data[src])
                    + u16::from(data[src + 4])
                    + u16::from(data[src + row])
                    + u16::from(data[src + row + 4]);
                data[(y * (size / 2) + x) * 4 + channel] = ((sum + 2) / 4) as u8;
            }
        }
    }
    data.truncate(size * size);
}

#[cfg(test)]
mod tests {
    use super::super::{Material, Surface, TileMapping, encode, rgb_png};
    use super::*;

    #[test]
    fn png_tiles_require_exact_rgb8_shape_and_valid_data() {
        let valid = vec![127; PNG_SIZE as usize * PNG_SIZE as usize * 3];
        assert_eq!(
            decode_srgb_png(&rgb_png(PNG_SIZE, PNG_SIZE, &valid))
                .unwrap()
                .len(),
            PNG_SIZE as usize * PNG_SIZE as usize * 4
        );
        assert!(decode_srgb_png(&rgb_png(2, 2, &[127; 12])).is_err());
        assert!(decode_srgb_png(b"not a PNG").is_err());
        let rgba = vec![127; PNG_SIZE as usize * PNG_SIZE as usize * 4];
        let mut output = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut output, PNG_SIZE, PNG_SIZE);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&rgba)
                .unwrap();
        }
        assert!(decode_srgb_png(&output).is_err());
    }

    #[test]
    fn png_mips_average_in_linear_light() {
        let pixels = vec![128; PNG_SIZE as usize * PNG_SIZE as usize * 3];
        let decoded = decode_srgb_png(&rgb_png(PNG_SIZE, PNG_SIZE, &pixels)).unwrap();
        assert_eq!(&decoded[..4], &[55, 55, 55, 255]);
        let mut data = [
            0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255,
        ]
        .to_vec();
        downsample(&mut data, 2);
        assert_eq!(&data[..3], &[128; 3]);
        let mut checker = checker_rgba(PNG_SIZE as usize);
        for level in 0..PNG_SIZE.ilog2() - 1 {
            downsample(&mut checker, (PNG_SIZE >> level) as usize);
        }
        assert_eq!(checker, checker_rgba(2));
    }

    #[test]
    fn only_referenced_texture_layers_are_allocated() {
        let tiled = |slot, tile| Material {
            slot,
            color: [0.1; 3],
            surface: Surface::Tiled {
                tile,
                period_voxels: 16,
                mapping: TileMapping::Repeat,
                sheen: 0.,
            },
        };
        let solid = Material::solid(0, [0.5; 3]);
        let oak = tiled(1, Tile::SrgbPng(b"oak"));
        let steel = tiled(2, Tile::SrgbPng(b"steel"));
        let checker = tiled(3, Tile::Checker);
        assert_eq!(encode(&[solid]).unwrap().2.size(), 1);
        assert_eq!(encode(&[checker]).unwrap().2.size(), 2);
        let (table, _, tiles) = encode(&[oak, solid, steel]).unwrap();
        assert_eq!((tiles.size(), tiles.0.len()), (PNG_SIZE, 2));
        assert_eq!((table[1].layer, table[2].layer), (0, 1));
        assert_eq!((table[1].color, table[1].tint), (oak.color, 0));
        let (table, _, tiles) = encode(&[oak, checker, steel, tiled(4, Tile::Checker)]).unwrap();
        assert_eq!((tiles.size(), tiles.0.len()), (PNG_SIZE, 3));
        assert_eq!((table[3].layer, table[4].layer), (1, 1));
        assert_eq!((table[3].color, table[3].tint), (checker.color, 1));
    }
}

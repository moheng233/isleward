mod textures;

use std::fmt::Write;

use bytemuck::{Pod, Zeroable};
use voxel::Slot;
use wgpu::{ShaderStages, util::DeviceExt};

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub slot: u8,
    pub color: [f32; 3],
    pub surface: Surface,
}

impl Material {
    pub const fn solid(slot: u8, color: [f32; 3]) -> Self {
        Self {
            slot,
            color,
            surface: Surface::Solid,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Surface {
    Solid,
    Tiled { tile: Tile, period_voxels: u32 },
    Grass { height_voxels: f32 },
}

#[derive(Clone, Copy, Debug)]
pub enum Tile {
    Soil,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Bucket {
    #[default]
    Simple,
    Extended,
}

struct Program {
    id: u32,
    bucket: Bucket,
    function: &'static str,
    source: &'static str,
}

const SOLID: Program = Program {
    id: 0,
    bucket: Bucket::Simple,
    function: "eval_solid",
    source: "",
};
const TILED: Program = Program {
    id: 1,
    bucket: Bucket::Simple,
    function: "eval_tiled",
    source: "",
};
const GRASS: Program = Program {
    id: 2,
    bucket: Bucket::Extended,
    function: "eval_grass",
    source: include_str!("grass.wgsl"),
};

pub(super) fn append_shader(source: &mut String) {
    let programs = [SOLID, TILED, GRASS];
    source.push_str(include_str!("surface.wgsl"));
    for program in &programs {
        source.push_str(program.source);
    }
    for (bucket, name, fallback) in [
        (Bucket::Simple, "simple", "vec3f(1.0, 0.0, 1.0)"),
        (Bucket::Extended, "extended", "eval_simple(s, m)"),
    ] {
        writeln!(
            source,
            "fn eval_{name}(s: SurfaceInput, m: Material) -> vec3f {{ switch m.model {{"
        )
        .unwrap();
        for p in programs.iter().filter(|p| p.bucket == bucket) {
            writeln!(source, "case {}u: {{ return {}(s, m); }}", p.id, p.function).unwrap();
        }
        writeln!(source, "default: {{ return {fallback}; }} }} }}").unwrap();
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMaterial {
    color: [f32; 4],
    model: u32,
    layer: u32,
    scale: f32,
    height: f32,
}

impl Material {
    fn encode(self) -> Result<(GpuMaterial, Bucket), String> {
        let [r, g, b] = self.color;
        if !self.color.iter().all(|x| (0.0..=1.0).contains(x)) {
            return Err(format!("invalid linear color for slot {}", self.slot));
        }
        let (program, layer, scale, height) = match self.surface {
            Surface::Solid => (SOLID, 0, 0., 0.),
            Surface::Tiled {
                tile,
                period_voxels,
            } => {
                // The periodic integer origin used by vertex pulling must preserve tile phase.
                if !period_voxels.is_power_of_two() || period_voxels > 256 {
                    return Err(format!(
                        "incompatible tile period {period_voxels} for slot {}",
                        self.slot
                    ));
                }
                let layer = match tile {
                    Tile::Soil => 0,
                };
                (TILED, layer, 1. / period_voxels as f32, 0.)
            }
            Surface::Grass { height_voxels } => {
                if !(0. < height_voxels && height_voxels <= 1.) {
                    return Err(format!("invalid grass height for slot {}", self.slot));
                }
                (GRASS, 1, 1. / 256., height_voxels)
            }
        };
        Ok((
            GpuMaterial {
                color: [r, g, b, self.slot as f32 / 255.],
                model: program.id,
                layer,
                scale,
                height,
            },
            program.bucket,
        ))
    }
}

type Table = [GpuMaterial; 256];
pub(super) const TABLE_BYTES: u64 = size_of::<Table>() as u64;
const _: () = assert!(TABLE_BYTES == 8192);

#[derive(Default)]
pub(super) struct Complexity([u64; 4]);

impl Complexity {
    pub(super) fn simple_only(&self) -> bool {
        self.0 == [0; 4]
    }

    pub(super) fn classify(&self, slot: &Slot) -> Bucket {
        let extended = |id: u8| self.0[usize::from(id / 64)] & (1 << (id % 64)) != 0;
        let complex = match slot {
            Slot::Empty => false,
            Slot::Uniform(full) => extended(full.symbol().material()),
            Slot::Chunk(chunk) => {
                let table = chunk.slots();
                (0..table.len())
                    .any(|i| extended(table.symbol_of(i as u16).expect("live slot").material()))
            }
        };
        if complex {
            Bucket::Extended
        } else {
            Bucket::Simple
        }
    }
}

fn encode(materials: &[Material]) -> Result<(Table, Complexity), String> {
    let mut table = std::array::from_fn(|i| {
        // Unregistered slots retain the raw-material diagnostic colors.
        let [r, g, b, _] = (i as u32).wrapping_mul(2654435761).to_le_bytes();
        GpuMaterial {
            color: [r, g, b, i as u8].map(|v| v as f32 / 255.),
            model: SOLID.id,
            layer: 0,
            scale: 0.,
            height: 0.,
        }
    });
    let mut complexity = Complexity::default();
    let mut used = [false; 256];
    for &material in materials {
        let i = usize::from(material.slot);
        if std::mem::replace(&mut used[i], true) {
            return Err(format!("duplicate material slot {i}"));
        }
        let (row, bucket) = material.encode()?;
        table[i] = row;
        if bucket == Bucket::Extended {
            complexity.0[i / 64] |= 1 << (i % 64);
        }
    }
    Ok((table, complexity))
}

#[test]
fn invalid_descriptors_never_reach_gpu() {
    let base = Material::solid(0, [0.5; 3]);
    assert!(encode(&[base, base]).is_err());
    assert!(encode(&[Material::solid(255, [f32::NAN; 3])]).is_err());
    for surface in [
        Surface::Tiled {
            tile: Tile::Soil,
            period_voxels: 3,
        },
        Surface::Tiled {
            tile: Tile::Soil,
            period_voxels: 512,
        },
        Surface::Grass { height_voxels: 0. },
        Surface::Grass {
            height_voxels: f32::NAN,
        },
    ] {
        assert!(encode(&[Material { surface, ..base }]).is_err());
    }
}

pub(super) struct Library {
    pub(super) complexity: Complexity,
    pub(super) layout: wgpu::BindGroupLayout,
    pub(super) bind: wgpu::BindGroup,
}

impl Library {
    pub(super) fn new(
        device: &wgpu::Device,
        content: Option<(&wgpu::Queue, &[Material])>,
    ) -> Result<Self, String> {
        let (table, complexity) = encode(content.map_or(&[], |(_, materials)| materials))?;
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Voxel material table"),
            contents: bytemuck::bytes_of(&table),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let texture = tiles(
            device,
            content
                .filter(|_| table.iter().any(|row| row.model != SOLID.id))
                .map(|(q, _)| q),
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voxel material layout"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<Table>() as u64),
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Voxel materials"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Ok(Self {
            complexity,
            layout,
            bind,
        })
    }
}

fn tiles(device: &wgpu::Device, upload: Option<&wgpu::Queue>) -> wgpu::Texture {
    let (size, layers) = if upload.is_some() {
        (textures::SIZE, textures::LAYERS)
    } else {
        (1, 1)
    };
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
    let Some(queue) = upload else {
        return texture;
    };
    let mut data = textures::generate();
    for level in 0..texture.mip_level_count() {
        let width = size >> level;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                ..texture.as_image_copy()
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(width),
            },
            wgpu::Extent3d {
                width,
                height: width,
                depth_or_array_layers: layers,
            },
        );
        if width > 1 {
            downsample(&mut data, width as usize);
        }
    }
    texture
}

fn downsample(data: &mut Vec<u8>, size: usize) {
    let row = size * 4;
    for dst in 0..data.len() / 4 {
        let src = dst / (row / 2) * row * 2 + dst % (row / 2) / 4 * 8 + dst % 4;
        let sum = [0, 4, row, row + 4]
            .map(|off| u16::from(data[src + off]))
            .into_iter()
            .sum::<u16>();
        data[dst] = ((sum + 2) / 4) as u8;
    }
    data.truncate(data.len() / 4);
}

#[test]
fn grass_canopy_has_local_contrast_and_neutral_mips() {
    let mut data = textures::generate();
    let mut size = textures::SIZE as usize;
    loop {
        let pixels = size * size;
        let canopy = data[4 * pixels..8 * pixels].iter().step_by(4);
        let mean = canopy.clone().map(|&x| f32::from(x)).sum::<f32>() / pixels as f32;
        assert!((mean - 127.5).abs() < 3., "size={size} mean={mean}");
        if size == textures::SIZE as usize {
            let diff = canopy.zip(data[4 * pixels + 4..8 * pixels].iter().step_by(4));
            let change: usize = diff.map(|(&a, &b)| usize::from(a.abs_diff(b))).sum();
            assert!(change > pixels * 8);
        }
        if size == 1 {
            break;
        }
        downsample(&mut data, size);
        size /= 2;
    }
}

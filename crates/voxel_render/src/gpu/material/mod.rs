use std::fmt::Write;

use bytemuck::{Pod, Zeroable};
use voxel::{Slot, Symbol, surface_ir::codec::RenderClass};
use wgpu::{ShaderStages, util::DeviceExt};

use crate::scene::MaterialBuildRules;

mod textures;
use textures::Tiles;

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
    Glass,
    Tiled {
        tile: Tile,
        period_voxels: u32,
        mapping: TileMapping,
        sheen: f32,
    },
    #[cfg(test)]
    Probe,
}

#[derive(Clone, Copy, Debug)]
pub enum Tile {
    Checker,
    SrgbPng(&'static [u8]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileMapping {
    Repeat,
    MirrorPatchesU,
    QuarterTurnPatches,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Bucket {
    #[default]
    Simple,
    Extended,
    MixedGlass,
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
const MIRRORED: Program = Program {
    id: 2,
    bucket: Bucket::Extended,
    function: "eval_mirrored",
    source: "",
};
const ROTATED: Program = Program {
    id: 3,
    bucket: Bucket::Extended,
    function: "eval_rotated",
    source: "",
};
#[cfg(test)]
const PROBE: Program = Program {
    id: 4,
    bucket: Bucket::Extended,
    function: "eval_probe",
    // A checker alone is symmetric under swapping the projection axes.
    source: "fn eval_probe(s: SurfaceInput, m: Material) -> vec3f {
        return vec3f(2.0 * m.color.b * fract(s.uv.y), eval_tiled(s, m).gr);
    }\n",
};

pub fn append_shader(source: &mut String) {
    let programs = [
        SOLID,
        TILED,
        MIRRORED,
        ROTATED,
        #[cfg(test)]
        PROBE,
    ];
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
    color: [f32; 3],
    tint: u32,
    model: u32,
    layer: u32,
    scale: f32,
    sheen: f32,
}

impl Material {
    fn encode(self, tiles: &mut Tiles) -> Result<(GpuMaterial, Bucket), String> {
        if !self.color.iter().all(|x| (0.0..=1.0).contains(x)) {
            return Err(format!("invalid linear color for slot {}", self.slot));
        }
        let (program, layer, scale, tint, sheen) = match self.surface {
            Surface::Solid => (SOLID, 0, 0., false, 0.),
            Surface::Glass => (SOLID, 0, 0., false, 0.),
            Surface::Tiled {
                tile,
                period_voxels,
                mapping,
                sheen,
            } => {
                if !(0.0..=1.0).contains(&sheen) {
                    return Err(format!("invalid surface sheen for slot {}", self.slot));
                }
                // The periodic integer origin used by vertex pulling must preserve tile phase.
                if !period_voxels.is_power_of_two() || period_voxels > 256 {
                    return Err(format!(
                        "incompatible tile period {period_voxels} for slot {}",
                        self.slot
                    ));
                }
                let program = match mapping {
                    TileMapping::Repeat => TILED,
                    TileMapping::MirrorPatchesU => MIRRORED,
                    TileMapping::QuarterTurnPatches => ROTATED,
                };
                (
                    program,
                    tiles.insert(self.slot, tile),
                    1. / period_voxels as f32,
                    matches!(tile, Tile::Checker),
                    sheen,
                )
            }
            #[cfg(test)]
            Surface::Probe => (PROBE, tiles.insert(self.slot, Tile::Checker), 0.5, true, 0.),
        };
        Ok((
            GpuMaterial {
                color: self.color,
                tint: u32::from(tint),
                model: program.id,
                layer,
                scale,
                sheen,
            },
            if matches!(self.surface, Surface::Glass) {
                Bucket::MixedGlass
            } else {
                program.bucket
            },
        ))
    }
}

type Table = [GpuMaterial; 256];
pub(super) const TABLE_BYTES: u64 = size_of::<Table>() as u64;
const _: () = assert!(TABLE_BYTES == 8192);

pub(super) struct Complexity {
    slots: [Bucket; 256],
    highest: Bucket,
}

impl Complexity {
    pub(super) fn simple_only(&self) -> bool {
        self.highest == Bucket::Simple
    }

    pub(super) fn build_rules(&self) -> MaterialBuildRules {
        MaterialBuildRules {
            classes: self.slots.map(|bucket| match bucket {
                Bucket::MixedGlass => RenderClass::Blend,
                _ => RenderClass::Opaque,
            }),
        }
    }

    pub(super) fn classify(&self, slot: &Slot) -> Bucket {
        let classify = |sym: Symbol| self.slots[usize::from(sym.material())];
        match slot {
            Slot::Empty => Bucket::Simple,
            Slot::Uniform(full) => classify(full.symbol()),
            Slot::Chunk(chunk) => {
                let table = chunk.slots();
                let mut bucket = Bucket::Simple;
                for i in 0..table.len() {
                    let sym = table.symbol_of(i as u16).expect("live slot");
                    if sym != Symbol::AIR {
                        bucket = bucket.max(classify(sym));
                        if bucket == self.highest {
                            break;
                        }
                    }
                }
                bucket
            }
        }
    }
}

fn encode(materials: &[Material]) -> Result<(Table, Complexity, Tiles), String> {
    let mut table = std::array::from_fn(|i| {
        // Unregistered slots retain the raw-material diagnostic colors.
        let [r, g, b, _] = (i as u32).wrapping_mul(2654435761).to_le_bytes();
        GpuMaterial {
            color: [r, g, b].map(|v| v as f32 / 255.),
            tint: 0,
            model: SOLID.id,
            layer: 0,
            scale: 0.,
            sheen: 0.,
        }
    });
    let mut complexity = Complexity {
        slots: [Bucket::Simple; 256],
        highest: Bucket::Simple,
    };
    let mut used = [false; 256];
    let mut tiles = Tiles::default();
    for &material in materials {
        let i = usize::from(material.slot);
        if std::mem::replace(&mut used[i], true) {
            return Err(format!("duplicate material slot {i}"));
        }
        let (row, bucket) = material.encode(&mut tiles)?;
        table[i] = row;
        complexity.slots[i] = bucket;
        complexity.highest = complexity.highest.max(bucket);
    }
    Ok((table, complexity, tiles))
}

#[test]
fn invalid_descriptors_never_reach_gpu() {
    let base = Material::solid(0, [0.5; 3]);
    assert!(encode(&[base, base]).is_err());
    assert!(encode(&[Material::solid(255, [f32::NAN; 3])]).is_err());
    for surface in [
        Surface::Tiled {
            tile: Tile::Checker,
            period_voxels: 3,
            mapping: TileMapping::Repeat,
            sheen: 0.,
        },
        Surface::Tiled {
            tile: Tile::Checker,
            period_voxels: 512,
            mapping: TileMapping::MirrorPatchesU,
            sheen: 0.,
        },
        Surface::Tiled {
            tile: Tile::Checker,
            period_voxels: 16,
            mapping: TileMapping::QuarterTurnPatches,
            sheen: f32::NAN,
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
        let (mut table, complexity, tiles) =
            encode(content.map_or(&[], |(_, materials)| materials))?;
        let texture = tiles.upload(device, content.map(|(queue, _)| queue), &mut table)?;
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Voxel material table"),
            contents: bytemuck::bytes_of(&table),
            usage: wgpu::BufferUsages::UNIFORM,
        });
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
        let layout = layout(device);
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

pub fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
    })
}

#[cfg(test)]
pub(super) fn rgb_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let mut output = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut output, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(pixels).unwrap();
    }
    output
}

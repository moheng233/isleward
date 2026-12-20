use render_view::{GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_DEPTH};
use wgpu::util::DeviceExt;

const VOXELS_PER_METER: f32 = 1.0 / render_view::METERS_PER_VOXEL as f32;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Instance {
    pub origin: [i32; 3],
    pub axes: [[i32; 3]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PackedInstance {
    origin: [i32; 3],
    axes: u32,
}

const _: () = assert!(size_of::<Vertex>() == 36 && size_of::<PackedInstance>() == 16);

impl TryFrom<&Instance> for PackedInstance {
    type Error = &'static str;

    fn try_from(instance: &Instance) -> Result<Self, Self::Error> {
        let mut columns = [0; 3];
        let mut used = 0;
        let mut negatives = 0;
        let mut axes = 0;
        for (i, column) in instance.axes.iter().enumerate() {
            let mut axis = None;
            for (j, &entry) in column.iter().enumerate() {
                match entry {
                    0 => (),
                    -1 | 1 if axis.is_none() => axis = Some((j, entry < 0)),
                    _ => return Err("each axis must be a signed unit vector"),
                }
            }
            let (j, negative) = axis.ok_or("each axis must be a signed unit vector")?;
            if used & (1 << j) != 0 {
                return Err("axes must use distinct parent dimensions");
            }
            used |= 1 << j;
            columns[i] = j;
            negatives += u32::from(negative);
            // One 3-bit code per column: 2 dimension bits and 1 sign bit.
            axes |= ((j as u32) | u32::from(negative) << 2) << (i * 3);
        }
        let [x, y, z] = columns;
        let inversions = u32::from(x > y) + u32::from(x > z) + u32::from(y > z);
        if !(inversions + negatives).is_multiple_of(2) {
            return Err("axes must preserve orientation");
        }

        Ok(Self {
            origin: instance.origin,
            axes,
        })
    }
}

pub struct Mesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

impl Mesh {
    pub fn new(
        device: &wgpu::Device,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> Result<Self, String> {
        let max_size = device.limits().max_buffer_size;
        check_capacity::<Vertex>(vertices.len(), max_size, "vertex")?;
        let index_count = check_capacity::<u32>(indices.len(), max_size, "index")?;
        validate_mesh(vertices, indices)?;
        Ok(Self {
            vertices: upload(
                device,
                "Part vertices",
                vertices,
                wgpu::BufferUsages::VERTEX,
            ),
            indices: upload(device, "Part indices", indices, wgpu::BufferUsages::INDEX),
            index_count,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.vertices.size() + self.indices.size()
    }
}

pub struct Instances {
    buffer: Option<wgpu::Buffer>,
    count: u32,
}

impl Instances {
    pub const STRIDE: u64 = size_of::<PackedInstance>() as u64;

    pub fn new(device: &wgpu::Device, instances: &[Instance]) -> Result<Self, String> {
        let count = check_capacity::<PackedInstance>(
            instances.len(),
            device.limits().max_buffer_size,
            "instance",
        )?;
        if count == 0 {
            return Ok(Self {
                buffer: None,
                count,
            });
        }

        let mut data = Vec::new();
        data.try_reserve_exact(instances.len())
            .map_err(|error| format!("cannot allocate packed part instances: {error}"))?;
        for (i, instance) in instances.iter().enumerate() {
            data.push(
                PackedInstance::try_from(instance)
                    .map_err(|error| format!("instance {i}: {error}"))?,
            );
        }
        Ok(Self {
            buffer: Some(upload(
                device,
                "Part instances",
                &data,
                wgpu::BufferUsages::VERTEX,
            )),
            count,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, wgpu::Buffer::size)
    }
}

pub struct PartPipeline {
    pipeline: wgpu::RenderPipeline,
}

impl PartPipeline {
    pub fn new(device: &wgpu::Device, parent_layout: &wgpu::BindGroupLayout) -> Self {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Part pipeline layout"),
            bind_group_layouts: &[Some(parent_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Part shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "const VOXELS_PER_METER: f32 = {VOXELS_PER_METER:?};\n{}\n{}",
                    render_view::PARENT_WGSL,
                    include_str!("part.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Part pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_part"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<PackedInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Sint32x3, 4 => Uint32],
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: GBUFFER_FORMAT_DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_part"),
                compilation_options: Default::default(),
                targets: &[GBUFFER_FORMAT_A, GBUFFER_FORMAT_B].map(|format| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                }),
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline }
    }

    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        parent: &wgpu::BindGroup,
        mesh: &Mesh,
        instances: &Instances,
    ) {
        let Some(buffer) = &instances.buffer else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, parent, &[]);
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        pass.set_vertex_buffer(1, buffer.slice(..));
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mesh.index_count, 0, 0..instances.count);
    }
}

fn upload<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage,
    })
}

fn check_capacity<T>(count: usize, max_size: u64, label: &str) -> Result<u32, String> {
    let count = u32::try_from(count).map_err(|_| format!("{label} count exceeds u32"))?;
    let bytes = u64::from(count) * size_of::<T>() as u64;
    if bytes > max_size {
        return Err(format!(
            "{label} buffer needs {bytes} bytes; limit is {max_size}"
        ));
    }
    Ok(count)
}

fn validate_mesh(vertices: &[Vertex], indices: &[u32]) -> Result<(), String> {
    if vertices.is_empty() || indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err("mesh must contain complete indexed triangles".into());
    }
    for (i, v) in vertices.iter().enumerate() {
        if !v
            .position
            .iter()
            .all(|p| (VOXELS_PER_METER * p).is_finite())
        {
            return Err(format!(
                "vertex {i}: position must be finite in voxel units"
            ));
        }
        let length_sq = v.normal.iter().map(|n| n * n).sum::<f32>();
        if !length_sq.is_normal() {
            return Err(format!(
                "vertex {i}: normal must have a finite nonzero squared length"
            ));
        }
        if !v.color.iter().all(|c| (0.0..=1.0).contains(c)) {
            return Err(format!("vertex {i}: linear albedo must be in [0, 1]"));
        }
    }
    for (i, &[a, b, c]) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [Some(a), Some(b), Some(c)] = [a, b, c].map(|j| vertices.get(j as usize)) else {
            return Err(format!("triangle {i}: index out of bounds"));
        };
        let [a, b, c] = [a, b, c].map(|v| v.position.map(f64::from));
        let u: [f64; 3] = std::array::from_fn(|j| b[j] - a[j]);
        let v: [f64; 3] = std::array::from_fn(|j| c[j] - a[j]);
        if (0..3).all(|j| u[(j + 1) % 3] * v[(j + 2) % 3] == u[(j + 2) % 3] * v[(j + 1) % 3]) {
            return Err(format!("triangle {i}: degenerate positions"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_all_proper_grid_rotations_and_rejects_reflections() {
        let origin = [i32::MIN, -9, i32::MAX];
        let mut count = 0;
        for dims in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            for signs in 0_u32..8 {
                let mut axes = [[0; 3]; 3];
                for (i, dim) in dims.into_iter().enumerate() {
                    axes[i][dim] = if signs & (1 << i) == 0 { 1 } else { -1 };
                }
                let [x, y, z] = axes;
                let determinant = (0..3)
                    .map(|i| {
                        x[i] * (y[(i + 1) % 3] * z[(i + 2) % 3] - y[(i + 2) % 3] * z[(i + 1) % 3])
                    })
                    .sum::<i32>();
                let packed = PackedInstance::try_from(&Instance { origin, axes });
                if determinant < 0 {
                    assert!(packed.is_err());
                    continue;
                }
                let packed = packed.unwrap();
                assert_eq!(packed.origin, origin);
                assert_eq!(packed.axes >> 9, 0);
                let decoded = std::array::from_fn(|i| {
                    let code = packed.axes >> (i * 3);
                    let mut axis = [0; 3];
                    axis[(code & 3) as usize] = if code & 4 == 0 { 1 } else { -1 };
                    axis
                });
                assert_eq!(decoded, axes);
                count += 1;
            }
        }
        assert_eq!(count, 24);
    }

    #[test]
    fn rejects_invalid_unit_bases() {
        for x in [[0, 0, 0], [1, 1, 0], [i32::MIN, 0, 0], [0, -1, 0]] {
            let instance = Instance {
                origin: [0; 3],
                axes: [x, [0, 1, 0], [0, 0, 1]],
            };
            assert!(PackedInstance::try_from(&instance).is_err());
        }
    }

    #[test]
    fn validates_triangle_geometry_and_vertex_data() {
        let mut vertices =
            [[0.0; 3], [0.125, 0.0, 0.0], [0.0, 0.125, 0.0]].map(|position| Vertex {
                position,
                normal: [0.0, 0.0, 1.0],
                color: [0.1, 0.2, 0.3],
            });
        assert!(validate_mesh(&vertices, &[0, 1, 2]).is_ok());
        for invalid in [&[][..], &[0, 1], &[0, 0, 1], &[0, 1, 3]] {
            assert!(validate_mesh(&vertices, invalid).is_err());
        }
        let v = vertices[2];
        for invalid in [
            Vertex {
                position: [f32::MAX, 0.0, 0.0],
                ..v
            },
            Vertex {
                normal: [0.0; 3],
                ..v
            },
            Vertex {
                color: [f32::NAN, 0.0, 0.0],
                ..v
            },
            Vertex {
                position: [0.25, 0.0, 0.0],
                ..v
            },
        ] {
            vertices[2] = invalid;
            assert!(validate_mesh(&vertices, &[0, 1, 2]).is_err());
        }
    }

    #[test]
    fn enforces_count_and_byte_limits() {
        assert_eq!(check_capacity::<PackedInstance>(0, 0, "instance"), Ok(0));
        assert_eq!(check_capacity::<PackedInstance>(2, 32, "instance"), Ok(2));
        assert!(check_capacity::<PackedInstance>(2, 31, "instance").is_err());
        if let Ok(count) = usize::try_from(u64::from(u32::MAX) + 1) {
            assert!(check_capacity::<u32>(count, u64::MAX, "index").is_err());
        }
    }
}

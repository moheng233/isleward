//! Bind and encode only the post-raster classifier. The owner allocates the
//! frame directory/geometry and submits the fixed-B raster before `encode`.

use super::{protocol, shader};
use std::borrow::Cow;
use std::fmt;
use wgpu::util::DeviceExt;
use wgpu::{BufferUsages as B, ShaderStages as S, TextureFormat as F};

#[derive(Debug)]
pub enum Error {
    Protocol(protocol::Error),
    Device(wgpu::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Protocol(e) => e.fmt(f),
            Self::Device(e) => write!(f, "E2 R5 wgpu: {e}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<protocol::Error> for Error {
    fn from(e: protocol::Error) -> Self {
        Self::Protocol(e)
    }
}

type Result<T> = std::result::Result<T, Error>;

pub(super) async fn checked<T>(dev: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T> {
    let oom = dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = dev.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    let a = validation.pop();
    let b = internal.pop();
    let c = oom.pop();
    let errors = [a.await, b.await, c.await];
    if let Some(error) = errors.into_iter().flatten().next() {
        return Err(Error::Device(error));
    }
    Ok(value)
}

/// Native wgpu error scopes resolve immediately after pop. An asynchronous
/// backend is not supported by this synchronous experimental runner.
pub(super) fn native<T>(f: impl std::future::Future<Output = Result<T>>) -> Result<T> {
    use std::task::{Context, Poll, Waker};
    match std::pin::pin!(f).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => {
            Err(protocol::Error::Allocate("unconfirmed native wgpu error scope").into())
        }
    }
}

pub fn limits(dev: &wgpu::Device, frame_and_class_budget: u64) -> protocol::Limits {
    let l = dev.limits();
    protocol::Limits {
        max_buffer_bytes: l.max_buffer_size,
        max_storage_binding_bytes: l.max_storage_buffer_binding_size,
        max_texture_side: l.max_texture_dimension_2d,
        max_groups: l.max_compute_workgroups_per_dimension,
        max_group_size_x: l.max_compute_workgroup_size_x,
        max_group_size_y: l.max_compute_workgroup_size_y,
        max_group_invocations: l.max_compute_invocations_per_workgroup,
        max_group_storage_bytes: l.max_compute_workgroup_storage_size,
        frame_and_class_budget,
    }
}

/// Clear one frame slot's sticky word once before the entire measurement
/// batch (including its warm-up). No GPU wait or map is performed here.
pub fn begin_batch(directory: &wgpu::Buffer, enc: &mut wgpu::CommandEncoder) -> Result<()> {
    let word = protocol::BATCH_STATUS_OFFSET;
    if directory.size() < word + 4 || !directory.usage().contains(B::COPY_DST) {
        return Err(protocol::Error::Layout("R5 directory cannot reset the batch receipt").into());
    }
    enc.clear_buffer(directory, word, Some(4));
    Ok(())
}

/// Encode one word of post-batch readback per slot; the caller submits/maps
/// this after the producers and rejects any nonzero OR via `check_batch_status`.
pub fn copy_batch_status(
    directory: &wgpu::Buffer,
    target: &wgpu::Buffer,
    offset: u64,
    enc: &mut wgpu::CommandEncoder,
) -> Result<()> {
    let word = protocol::BATCH_STATUS_OFFSET;
    if directory.size() < word + 4
        || !directory.usage().contains(B::COPY_SRC)
        || offset % 4 != 0
        || offset.checked_add(4).is_none_or(|end| end > target.size())
        || !target.usage().contains(B::COPY_DST)
    {
        return Err(protocol::Error::Layout("R5 batch receipt copy range or usage").into());
    }
    enc.copy_buffer_to_buffer(directory, word, target, offset, Some(4));
    Ok(())
}

fn layout(
    dev: &wgpu::Device,
    label: &'static str,
    types: &[wgpu::BindingType],
) -> wgpu::BindGroupLayout {
    let entries = types
        .iter()
        .copied()
        .enumerate()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: S::COMPUTE,
            ty,
            count: None,
        })
        .collect::<Vec<_>>();
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn storage_tex(format: F) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

pub struct Classifier {
    main: wgpu::BindGroupLayout,
    source: Option<wgpu::BindGroupLayout>,
    prepare: wgpu::ComputePipeline,
    audit_prepare: Option<wgpu::ComputePipeline>,
    count: wgpu::ComputePipeline,
    audit_count: Option<wgpu::ComputePipeline>,
    prefix: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    arm: wgpu::ComputePipeline,
}

impl Classifier {
    pub async fn new(dev: &wgpu::Device, diagnostic: bool) -> Result<Self> {
        let l = dev.limits();
        let groups = if diagnostic { 2 } else { 1 };
        let p = limits(dev, u64::MAX);
        if l.max_storage_buffers_per_shader_stage < 8
            || l.max_storage_textures_per_shader_stage < groups
            || l.max_sampled_textures_per_shader_stage < 1
            || l.max_uniform_buffers_per_shader_stage < 1
            || l.max_bind_groups < groups
            || l.max_bindings_per_bind_group < 7
            || p.max_group_size_x < protocol::MAX_ENTITIES
            || p.max_group_size_y < protocol::TILE_WIDTH
            || p.max_group_invocations < protocol::MAX_ENTITIES
            || p.max_group_storage_bytes < 4 * protocol::MAX_ENTITIES
        {
            return Err(protocol::Error::Limit("R5 bind/compute limits").into());
        }
        checked(dev, || {
            let storage = wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            };
            let config = wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4 * u64::from(protocol::CONFIG_WORDS)),
            };
            let vis = wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            };
            let main = layout(
                dev,
                "E2 R5 classify",
                &[
                    storage,
                    storage,
                    storage,
                    storage,
                    config,
                    vis,
                    storage_tex(F::R32Uint),
                ],
            );
            let source =
                diagnostic.then(|| layout(dev, "E2 R5 class audit", &[storage_tex(F::Rgba32Sint)]));
            let pipeline_layout = |label, group_layouts: &[Option<&wgpu::BindGroupLayout>]| {
                dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: group_layouts,
                    immediate_size: 0,
                })
            };
            let standard = pipeline_layout("E2 R5 class production", &[Some(&main)]);
            let audit = source.as_ref().map(|source| {
                pipeline_layout("E2 R5 class diagnostic", &[Some(&main), Some(source)])
            });
            let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("E2 R5 V classification and indirect writer"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader::classifier_source())),
            });
            let pipeline = |name, layout| {
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(name),
                    // Prefix initializes all 128 scan slots before its first
                    // barrier, including inactive entities and a failed frame.
                    // MoltenVK 1.4.2 mistranslates the redundant native SPIR-V
                    // Workgroup zero initializer (`gl_WorkGroupSize` in MSL).
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: name != "prefix",
                        ..Default::default()
                    },
                    cache: None,
                })
            };
            Self {
                prepare: pipeline("prepare", &standard),
                count: pipeline("count", &standard),
                audit_prepare: audit.as_ref().map(|a| pipeline("prepare_audit", a)),
                audit_count: audit.as_ref().map(|a| pipeline("count_audit", a)),
                prefix: pipeline("prefix", &standard),
                scatter: pipeline("scatter", &standard),
                arm: pipeline("arm", &standard),
                main,
                source,
            }
        })
        .await
    }
}

pub struct Targets<'a> {
    pub visibility: &'a wgpu::TextureView,
    pub output: &'a wgpu::TextureView,
    pub source: Option<&'a wgpu::TextureView>,
}

fn bind(
    dev: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    bindings: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries = bindings
        .iter()
        .cloned()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource,
        })
        .collect::<Vec<_>>();
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("E2 R5 class frame"),
        layout,
        entries: &entries,
    })
}

pub struct Frame {
    plan: protocol::Layout,
    main: wgpu::BindGroup,
    source: Option<wgpu::BindGroup>,
    scratch: wgpu::Buffer,
    args: wgpu::Buffer,
}

impl Frame {
    /// Stage independently of the active frame and hold all errors until the
    /// scope resolves. Scratch/args/targets may not be reused in-flight.
    pub async fn new(
        dev: &wgpu::Device,
        program: &Classifier,
        plan: protocol::Layout,
        budget: u64,
        directory: &wgpu::Buffer,
        targets: Targets<'_>,
    ) -> Result<Self> {
        let [width, height] = plan.extent();
        let mut caps = limits(dev, budget);
        caps.max_groups = caps.max_groups.min(plan.max_groups());
        let device_plan = protocol::Layout::new(
            protocol::Request {
                width,
                height,
                entities: plan.entities(),
                ordinal_capacity: plan.ordinal_capacity(),
                reserve_r1_trailer: plan.trailer_words() != 0,
                job_capacity: Some(plan.job_capacity()),
            },
            caps,
        )?;
        if device_plan != plan
            || directory.size() != plan.frame_bytes()
            || !directory
                .usage()
                .contains(B::STORAGE | B::COPY_SRC | B::COPY_DST)
        {
            return Err(protocol::Error::Layout("R5 plan/device/frame buffer disagree").into());
        }
        if targets.source.is_some() && program.source.is_none() {
            return Err(protocol::Error::Layout("R5 audit output without audit pipeline").into());
        }
        checked(dev, || {
            let buffer = |label, size, usage| {
                dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let keys = buffer("E2 R5 pixel tickets", plan.key_bytes(), B::STORAGE);
            let scratch = buffer(
                "E2 R5 histogram/base/status",
                plan.scratch_bytes(),
                B::STORAGE | B::COPY_DST,
            );
            let args = buffer(
                "E2 R5 compute indirect",
                plan.args_bytes(),
                B::STORAGE | B::INDIRECT | B::COPY_DST | B::COPY_SRC,
            );
            let mut config_bytes = [0; protocol::CONFIG_WORDS as usize * 4];
            for (slot, word) in config_bytes.chunks_exact_mut(4).zip(plan.config_words()) {
                slot.copy_from_slice(&word.to_le_bytes());
            }
            let uniform = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("E2 R5 checked frame config"),
                contents: &config_bytes,
                usage: B::UNIFORM,
            });
            let main = bind(
                dev,
                &program.main,
                &[
                    directory.as_entire_binding(),
                    keys.as_entire_binding(),
                    scratch.as_entire_binding(),
                    args.as_entire_binding(),
                    uniform.as_entire_binding(),
                    wgpu::BindingResource::TextureView(targets.visibility),
                    wgpu::BindingResource::TextureView(targets.output),
                ],
            );
            let source = targets
                .source
                .zip(program.source.as_ref())
                .map(|(target, layout)| {
                    bind(dev, layout, &[wgpu::BindingResource::TextureView(target)])
                });
            Self {
                plan,
                main,
                source,
                scratch,
                args,
            }
        })
        .await
    }

    /// Encodes every class pass for every frame/repeat. It is the caller's
    /// responsibility to put this after raster Store and before any consumer.
    /// The directory's batch word is deliberately untouched by these clears.
    pub fn encode(&self, program: &Classifier, enc: &mut wgpu::CommandEncoder) -> Result<()> {
        let (prepare, count) = if self.source.is_some() {
            match (&program.audit_prepare, &program.audit_count) {
                (Some(a), Some(b)) => (a, b),
                _ => {
                    return Err(protocol::Error::Layout("R5 audit encoder program mismatch").into());
                }
            }
        } else {
            (&program.prepare, &program.count)
        };
        enc.clear_buffer(&self.scratch, 0, None);
        enc.clear_buffer(&self.args, 0, None);
        let mut step = |pipeline, label, xy: [u32; 2], source| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.main, &[]);
            if let (true, Some(s)) = (source, &self.source) {
                pass.set_bind_group(1, s, &[]);
            }
            pass.dispatch_workgroups(xy[0], xy[1], 1);
        };
        let xy = self.plan.screen_grid();
        step(prepare, "E2 R5 class preflight", [1, 1], true);
        step(count, "E2 R5 class V and sky", xy, true);
        step(
            &program.prefix,
            "E2 R5 class stripe/entity prefix",
            [1, 1],
            false,
        );
        step(&program.scatter, "E2 R5 class ticket scatter", xy, false);
        step(&program.arm, "E2 R5 class all or none arm", [1, 1], false);
        Ok(())
    }

    pub fn indirect(&self) -> &wgpu::Buffer {
        &self.args
    }
    pub fn indirect_offset(&self, entity: u32) -> Option<u64> {
        self.plan.indirect_offset(entity)
    }
}

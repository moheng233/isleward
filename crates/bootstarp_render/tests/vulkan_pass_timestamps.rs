//! 本机硬件 Vulkan 时间戳诊断；默认不在无 Vulkan 的 CI 上运行。
use std::{sync::mpsc, time::Duration};

use bootstarp_render::{GraphicsOptions, OffscreenDevice, wgpu};

#[derive(Clone, Copy, Debug)]
enum Topology {
    SameEncoder,
    SeparateEncoderSameSubmit,
    SeparateSubmitNoWait,
    ResolveAfterProducerWait,
    WaitAfterEachPass,
}

const TIMEOUT: Duration = Duration::from_secs(10);
const SAMPLES: usize = 128;

fn wait(device: &wgpu::Device, index: Option<wgpu::SubmissionIndex>) {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index.expect("Vulkan timestamp submission failed")),
            timeout: Some(TIMEOUT),
        })
        .expect("Vulkan submission completes");
}

struct QueryBuffers {
    queryset: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
}

fn make_query_buffers(device: &wgpu::Device) -> QueryBuffers {
    let queryset = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("Vulkan pass queries"),
        ty: wgpu::QueryType::Timestamp,
        count: 4,
    });
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            usage,
            mapped_at_creation: false,
        })
    };
    QueryBuffers {
        queryset,
        resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
        readback: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
    }
}

fn sample(
    gpu: &OffscreenDevice,
    view: &wgpu::TextureView,
    buffers: &QueryBuffers,
    topology: Topology,
) -> [u64; 4] {
    let OffscreenDevice { device, queue, .. } = gpu;
    let QueryBuffers {
        queryset,
        resolve,
        readback,
    } = buffers;
    let encoder = || device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let pass = |enc: &mut wgpu::CommandEncoder, start| {
        let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Vulkan timestamp probe clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(start) / 2.0,
                        g: 0.25,
                        b: 0.5,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: queryset,
                beginning_of_pass_write_index: Some(start),
                end_of_pass_write_index: Some(start + 1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
    };
    let resolve_copy = |enc: &mut wgpu::CommandEncoder| {
        enc.resolve_query_set(queryset, 0..4, resolve, 0);
        enc.copy_buffer_to_buffer(resolve, 0, readback, 0, Some(32));
    };

    let mut producer = encoder();
    pass(&mut producer, 0);
    if matches!(topology, Topology::WaitAfterEachPass) {
        wait(device, queue.submit([producer.finish()]));
        producer = encoder();
    }
    pass(&mut producer, 2);
    let submission = match topology {
        Topology::SameEncoder => {
            resolve_copy(&mut producer);
            queue.submit([producer.finish()])
        }
        Topology::SeparateEncoderSameSubmit => {
            let mut consumer = encoder();
            resolve_copy(&mut consumer);
            queue.submit([producer.finish(), consumer.finish()])
        }
        Topology::SeparateSubmitNoWait => {
            queue
                .submit([producer.finish()])
                .expect("Vulkan producer submission failed");
            let mut consumer = encoder();
            resolve_copy(&mut consumer);
            queue.submit([consumer.finish()])
        }
        Topology::ResolveAfterProducerWait | Topology::WaitAfterEachPass => {
            wait(device, queue.submit([producer.finish()]));
            let mut consumer = encoder();
            resolve_copy(&mut consumer);
            queue.submit([consumer.finish()])
        }
    };
    let (tx, rx) = mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
    wait(device, submission);
    rx.recv_timeout(TIMEOUT).unwrap().unwrap();
    let map = readback.slice(..).get_mapped_range().unwrap();
    let ticks = std::array::from_fn(|i| u64::from_ne_bytes(map[8 * i..][..8].try_into().unwrap()));
    drop(map);
    readback.unmap();
    ticks
}

#[test]
#[ignore = "requires a physical Vulkan GPU; run with --ignored --nocapture"]
fn compare_pass_timestamp_submit_topologies() {
    let gpu = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(true),
    )
    .expect("physical Vulkan timestamp device");
    eprintln!(
        "adapter={:?}; period_ns={}",
        gpu.adapter_info,
        gpu.queue.get_timestamp_period()
    );
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Vulkan pass timestamp probe"),
        size: wgpu::Extent3d {
            width: 2560,
            height: 1440,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        texture_binding_view_dimension: None,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let buffers = make_query_buffers(&gpu.device);
    for topology in [
        Topology::SameEncoder,
        Topology::SeparateEncoderSameSubmit,
        Topology::SeparateSubmitNoWait,
        Topology::ResolveAfterProducerWait,
        Topology::WaitAfterEachPass,
    ] {
        let mut ordered = 0;
        let mut stale_ends = 0;
        let mut prev_ticks: Option<[u64; 4]> = None;
        for sample_number in 0..SAMPLES {
            let ticks = sample(&gpu, &view, &buffers, topology);
            let first = i128::from(ticks[1]) - i128::from(ticks[0]);
            let second = i128::from(ticks[3]) - i128::from(ticks[2]);
            ordered += usize::from(first > 0 && second > 0 && ticks[0] != 0 && ticks[2] != 0);
            let stale_end = prev_ticks.is_some_and(|prev| prev[3] == ticks[3]);
            stale_ends += usize::from(stale_end);
            eprintln!(
                "{topology:?}[{sample_number}] ticks={ticks:?} signed_elapsed_ticks=[{first}, {second}] last_slot_matches_previous={stale_end}"
            );
            prev_ticks = Some(ticks);
        }
        eprintln!(
            "{topology:?} strictly_ordered_pair_samples={ordered}/{SAMPLES} stale_last_slot_samples={stale_ends}"
        );
        if matches!(
            topology,
            Topology::ResolveAfterProducerWait | Topology::WaitAfterEachPass
        ) {
            assert_eq!(
                ordered, SAMPLES,
                "{topology:?} produced invalid pass timestamps"
            );
            assert_eq!(stale_ends, 0, "{topology:?} returned stale timestamps");
        }
    }
}

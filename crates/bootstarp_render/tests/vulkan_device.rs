//! 独立于体素场景的后端冒烟测试：需要实体 GPU、Vulkan loader 和 ICD。
use bootstarp_render::{GraphicsOptions, OffscreenDevice, wgpu};
use std::{sync::mpsc, time::Duration};

#[test]
#[ignore = "explicit hardware Vulkan smoke; run with --ignored --nocapture"]
fn hardware_vulkan_empty_submissions_are_waitable() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())
        .expect("could not open a hardware Vulkan device");
    let dst = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("empty submit upload"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Tree64 空帧和纯 write_buffer 上传都依赖原生队列的确切回收票据。
    for upload in [false, true] {
        if upload {
            gpu.queue.write_buffer(&dst, 0, &[1, 2, 3, 4]);
        }
        let index = gpu.queue.submit([]).expect("empty Vulkan submit failed");
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(Duration::from_secs(10)),
            })
            .expect("empty Vulkan submission did not complete");
    }
}

#[test]
#[ignore = "explicit hardware Vulkan smoke; run with --ignored --nocapture"]
fn hardware_vulkan_queue_roundtrip() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())
        .expect("could not open a hardware Vulkan device");
    assert_eq!(gpu.adapter_info.backend, wgpu::Backend::Vulkan);
    let input = b"D3 GPU roundtrip";
    let size = input.len() as u64;
    let buffer = |label, usage| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as U;
    let source = buffer("roundtrip source", U::COPY_DST | U::COPY_SRC);
    let output = buffer("roundtrip readback", U::MAP_READ | U::COPY_DST);
    gpu.queue.write_buffer(&source, 0, input);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&source, 0, &output, 0, size);
    let submission = gpu
        .queue
        .submit([encoder.finish()])
        .expect("Vulkan copy submission failed");
    let (tx, rx) = mpsc::channel();
    output
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(10)),
        })
        .expect("Vulkan queue did not complete");
    rx.recv_timeout(Duration::from_secs(2))
        .expect("map callback not dispatched")
        .expect("map failed");
    let view = output.slice(..).get_mapped_range().unwrap();
    assert_eq!(&view[..], input);
    drop(view);
    output.unmap();
    println!(
        "backend=Vulkan name={} driver={} driver_info={} type={:?} features={:?} verified_bytes={size}",
        gpu.adapter_info.name,
        gpu.adapter_info.driver,
        gpu.adapter_info.driver_info,
        gpu.adapter_info.device_type,
        gpu.device.features()
    );
}

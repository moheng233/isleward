//! 在原硬件/Vulkan/limits 上协商 early depth；不使用 Metal 或软件后端替代。
use super::Result;
use bootstarp_render::OffscreenDevice;

pub async fn open() -> Result<OffscreenDevice> {
    use wgpu::Features as F;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let info: Vec<_> = adapters.iter().map(wgpu::Adapter::get_info).collect();
    let a = adapters
        .into_iter()
        .find(|a| {
            let i = a.get_info();
            i.backend == wgpu::Backend::Vulkan
                && i.vendor == 0x106b
                && i.name == "Apple M4"
                && i.driver == "MoltenVK"
                && matches!(
                    i.device_type,
                    wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
                )
        })
        .ok_or_else(|| format!("no real Apple M4 Vulkan/MoltenVK device: {info:?}"))?;
    let info = a.get_info();
    let available = a.features();
    let early = F::SHADER_EARLY_DEPTH_TEST;
    let required = F::POLYGON_MODE_LINE | F::TIMESTAMP_QUERY;
    if !available.contains(required) {
        return Err(format!("device lacks baseline features {:?}", required - available).into());
    }
    let base = required | (available & F::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let mut requested = base | (available & early);
    let request = |features| wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    };
    let (device, queue) = match a.request_device(&request(requested)).await {
        Ok(result) => result,
        Err(err) if requested.contains(early) => {
            eprintln!(
                "early_feature_request_failed={err:?}; retry baseline features on the same Apple M4 Vulkan adapter"
            );
            requested = base;
            a.request_device(&request(requested)).await?
        }
        Err(e) => return Err(e.into()),
    };
    println!(
        "device adapter={info:?} features={:?} limits=wgpu_default",
        device.features()
    );
    println!(
        "caps adapter=Apple_M4 backend=Vulkan driver=MoltenVK driver_version={} adapter_early={} attempted_early={} requested_early={} enabled_early={}",
        info.driver_info,
        available.contains(early),
        available.contains(early),
        requested.contains(early),
        device.features().contains(early)
    );
    Ok(OffscreenDevice {
        adapter_info: info,
        device,
        queue,
    })
}

//! Opt-in Tracy hooks. Normal builds do not link the client or evaluate plot arguments.
#[cfg(feature = "tracy")]
#[doc(hidden)]
pub use tracy_client as client;

#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! profile_zone {
    ($label:literal) => {
        let _zone = $crate::profile::client::Client::running()
            .map(|client| client.span($crate::profile::client::span_location!($label), 0));
    };
}
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! profile_zone {
    ($label:literal) => {};
}

#[cfg(feature = "tracy")]
#[macro_export]
macro_rules! profile_plot {
    ($label:literal, $value:expr) => {
        if $crate::profile::client::Client::is_connected() {
            $crate::profile::client::Client::start()
                .plot($crate::profile::client::plot_name!($label), $value as f64);
        }
    };
}
#[cfg(not(feature = "tracy"))]
#[macro_export]
macro_rules! profile_plot {
    ($label:literal, $value:expr) => {};
}

/// Call on the host thread before creating the device or starting simulation.
#[inline]
pub fn start() {
    #[cfg(feature = "tracy")]
    {
        use std::time::{Duration, Instant};
        let client = client::Client::start();
        client.set_thread_name("Isleward main");
        if std::env::var("ISLEWARD_TRACY_WAIT").as_deref() == Ok("1") {
            eprintln!("Tracy: awaiting local capture (up to 15 s)");
            let start = Instant::now();
            while !client::Client::is_connected() && start.elapsed() < Duration::from_secs(15) {
                std::thread::sleep(Duration::from_millis(10));
            }
            eprintln!("Tracy: connected={}", client::Client::is_connected());
        }
    }
}

#[inline]
pub fn frame() {
    #[cfg(feature = "tracy")]
    if let Some(client) = client::Client::running() {
        client.frame_mark();
    }
}

#[cfg(feature = "tracy")]
mod gpu;

#[cfg(feature = "tracy")]
pub(crate) fn gpu_allowed(backend: wgpu::Backend) -> bool {
    // MoltenVK 1.4.2 on macOS can crash on completion of a timestamp query.
    !(cfg!(target_os = "macos") && backend == wgpu::Backend::Vulkan)
        && std::env::var("ISLEWARD_TRACY_GPU").as_deref() != Ok("0")
}

/// Keep names static and source locations distinct in Tracy's statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pass {
    GBuffer,
    Ssao,
    Lighting,
    Resolve,
    Fxaa,
    SmaaEdges,
    SmaaWeights,
    SmaaBlend,
    Overlay,
    Gather,
    Mesh,
    Compact,
}

/// One ordered producer per track, bound to the owner's device and queue.
#[derive(Default)]
pub struct GpuTrack {
    #[cfg(feature = "tracy")]
    pool: gpu::Pool,
}

#[derive(Default)]
pub struct GpuBatch {
    #[cfg(feature = "tracy")]
    lease: Option<gpu::Lease>,
}

impl GpuTrack {
    /// Resolve already completed submissions on the next real command buffer.
    #[inline]
    pub fn collect(&self, _encoder: &mut wgpu::CommandEncoder) {
        #[cfg(feature = "tracy")]
        self.pool.collect(_encoder);
    }

    /// Only at the end of a run. Never wait on the steady-state render path.
    #[inline]
    pub fn finish(&self, _device: &wgpu::Device, _queue: &wgpu::Queue) {
        #[cfg(feature = "tracy")]
        self.pool.finish(_device, _queue);
    }

    #[inline]
    pub fn begin(
        &self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _name: &'static str,
    ) -> GpuBatch {
        GpuBatch {
            #[cfg(feature = "tracy")]
            lease: self.pool.begin(_device, _queue, _name),
        }
    }
}

impl GpuBatch {
    #[inline]
    pub fn pair(&mut self, _pass: Pass) -> Option<(&wgpu::QuerySet, u32, u32)> {
        #[cfg(feature = "tracy")]
        return self.lease.as_mut()?.pair(_pass);
        #[cfg(not(feature = "tracy"))]
        None
    }

    #[inline]
    pub fn render(&mut self, pass: Pass) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.pair(pass)
            .map(|(query_set, a, b)| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(a),
                end_of_pass_write_index: Some(b),
            })
    }

    #[inline]
    pub fn compute(&mut self, pass: Pass) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.pair(pass)
            .map(|(query_set, a, b)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(a),
                end_of_pass_write_index: Some(b),
            })
    }

    #[inline]
    pub fn seal(self, _encoder: &mut wgpu::CommandEncoder) {
        #[cfg(feature = "tracy")]
        if let Some(lease) = self.lease {
            lease.seal(_encoder);
        }
    }
}

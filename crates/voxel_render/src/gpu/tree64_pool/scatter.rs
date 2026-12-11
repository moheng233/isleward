//! Candidate: one contiguous CPU→GPU upload, one scatter dispatch for the
//! measured edits, then one unconditional copy of the GPU-sealed root words.
use std::{
    num::NonZeroU64,
    sync::{Arc, OnceLock},
};

use wgpu::BufferUsages as U;

use super::{
    BANKS, Error, NODE,
    arena::Span,
    device::storage_entry,
    image::{PUBLISH, Plan, Scatter},
};

type Move = [u32; 4];
const DESC_BYTES: u64 = size_of::<Move>() as u64;
const SEAL_BYTES: u64 = 28;
const FAULT_OFFSET: u64 = 24;
const WORDS_PER_WORKGROUP: u64 = 256;
pub(super) struct GuardStatus {
    ready: Arc<OnceLock<Result<(), String>>>,
    buffer: wgpu::Buffer,
}

impl GuardStatus {
    pub fn faults(&self) -> Option<Result<u32, String>> {
        Some(self.ready.get()?.clone().and_then(|()| {
            let view = self
                .buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            let count = u32::from_le_bytes(view[..4].try_into().expect("scatter receipt"));
            drop(view);
            self.buffer.unmap();
            Ok(count)
        }))
    }
}

struct Dispatch {
    src_offset: u64,
    src_bytes: u64,
    desc_offset: u64,
    desc: Vec<Move>,
    grid: [u32; 2],
}

struct Layout {
    dispatches: Vec<Dispatch>,
    seal: u64,
    size: u64,
}

fn align_to(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

fn validate_fresh(s: &Scatter, owned: &[Span]) -> Result<(), Error> {
    // `owned` is the allocator's exact success list, not an externally provided
    // descriptor. Runs may coalesce several adjacent allocations in allocation order.
    let mut next = [(0usize, 0u32); BANKS];
    let mut source = [0u32; BANKS];
    for span in owned {
        let (i, consumed) = &mut next[span.bank];
        let b = s.blits[span.bank]
            .get(*i)
            .ok_or(Error::InvalidScatter("missing fresh span"))?;
        if b.dst.bank != span.bank
            || b.dst.first.checked_add(*consumed) != Some(span.first)
            || b.src.checked_add(*consumed) != Some(source[span.bank])
            || span.count > b.dst.count - *consumed
        {
            return Err(Error::InvalidScatter(
                "descriptor is not exactly a fresh allocation",
            ));
        }
        *consumed += span.count;
        source[span.bank] += span.count;
        if *consumed == b.dst.count {
            *i += 1;
            *consumed = 0;
        }
    }
    if (0..BANKS).any(|bank| {
        next[bank] != (s.blits[bank].len(), 0) || source[bank] as usize != s.words[bank].len()
    }) {
        return Err(Error::InvalidScatter(
            "descriptor/source exceeds fresh allocations",
        ));
    }
    Ok(())
}

impl Layout {
    fn new(s: &Scatter, limits: &wgpu::Limits, cap_bytes: [u64; BANKS]) -> Result<Self, Error> {
        let limit = limits.max_storage_buffer_binding_size;
        let align = u64::from(limits.min_storage_buffer_offset_alignment).max(4);
        let chunk = limit / align * align;
        let groups = u64::from(limits.max_compute_workgroups_per_dimension);
        let desc_limit = (limit / DESC_BYTES).min(groups * groups);
        if chunk == 0 || desc_limit == 0 || limit < SEAL_BYTES {
            return Err(Error::UnsupportedDevice(
                "scatter binding or grid is too small",
            ));
        }
        let data_bytes = s
            .words
            .iter()
            .map(|w| size_of_val(w.as_slice()) as u64)
            .sum::<u64>()
            .max(4);
        if data_bytes > limits.max_buffer_size {
            return Err(Error::ScatterStagingLimit {
                bytes: data_bytes,
                limit: limits.max_buffer_size,
            });
        }
        let mut lists: Vec<Vec<Move>> = (0..data_bytes.div_ceil(chunk))
            .map(|_| Vec::new())
            .collect();
        let mut base = 0;
        for (bank, (words, blits)) in s.words.iter().zip(&s.blits).enumerate() {
            for b in blits {
                let mut dst = u64::from(b.dst.first);
                let mut src = u64::from(b.src) * 4;
                let mut left = u64::from(b.dst.count);
                if bank != b.dst.bank
                    || left == 0
                    || (bank == NODE && dst < u64::from(PUBLISH.count))
                    || src + left * 4 > size_of_val(words.as_slice()) as u64
                    || (dst + left) * 4 > cap_bytes[bank]
                {
                    return Err(Error::InvalidScatter(
                        "range outside staging or destination",
                    ));
                }
                src += base;
                while left != 0 {
                    let i = (src / chunk) as usize;
                    let offset = src % chunk;
                    let take = left.min((chunk - offset) / 4).min(WORDS_PER_WORKGROUP);
                    lists[i].push([bank as u32, dst as u32, (offset / 4) as u32, take as u32]);
                    left -= take;
                    dst += take;
                    src += take * 4;
                }
            }
            base += size_of_val(words.as_slice()) as u64;
        }
        if base == 0 {
            // Still check the predecessor for a semantically empty publication.
            lists[0].push([BANKS as u32, 0, 0, 0]);
        }
        let mut offset = data_bytes;
        let mut dispatches = Vec::new();
        for (i, desc) in lists.into_iter().enumerate() {
            if desc.is_empty() {
                continue;
            }
            let src_offset = i as u64 * chunk;
            let src_bytes = (data_bytes - src_offset).min(chunk);
            for range in desc.chunks(desc_limit as usize) {
                offset = align_to(offset, align);
                let n = range.len() as u64;
                let x = n.min(groups);
                dispatches.push(Dispatch {
                    src_offset,
                    src_bytes,
                    desc_offset: offset,
                    desc: range.to_vec(),
                    grid: [x as u32, n.div_ceil(x) as u32],
                });
                offset += n * DESC_BYTES;
            }
        }
        let seal = align_to(offset, align);
        let size = seal + SEAL_BYTES;
        if size > limits.max_buffer_size {
            return Err(Error::ScatterStagingLimit {
                bytes: size,
                limit: limits.max_buffer_size,
            });
        }
        Ok(Self {
            dispatches,
            seal,
            size,
        })
    }
}

pub(super) struct ComputeScatter {
    pipeline: wgpu::ComputePipeline,
    pools: wgpu::BindGroup,
    input_layout: wgpu::BindGroupLayout,
}

pub(super) struct Staged {
    cpu: wgpu::Buffer,
    gpu: wgpu::Buffer,
    groups: Vec<(wgpu::BindGroup, [u32; 2])>,
    seal: u64,
    pub descriptors: usize,
    pub ingress_bytes: u64,
    receipt: wgpu::Buffer,
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: U, mapped: bool) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: mapped,
    })
}

fn zero_gap(view: &mut wgpu::BufferViewMut, mut lo: usize, hi: usize) {
    const ZERO: [u8; 256] = [0; 256];
    while lo < hi {
        let n = (hi - lo).min(ZERO.len());
        view.slice(lo..lo + n).copy_from_slice(&ZERO[..n]);
        lo += n;
    }
}

impl ComputeScatter {
    pub fn new(device: &wgpu::Device, banks: &[wgpu::Buffer; BANKS]) -> Result<Self, Error> {
        let l = device.limits();
        if l.max_storage_buffers_per_shader_stage < 8
            || l.max_compute_workgroup_size_x < 64
            || l.max_compute_invocations_per_workgroup < 64
        {
            return Err(Error::UnsupportedDevice(
                "scatter requires eight storage bindings and 64 lanes",
            ));
        }
        let destinations = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("E2 scatter destinations"),
            entries: &std::array::from_fn::<_, BANKS, _>(|i| storage_entry(i as u32, false)),
        });
        let pools = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("E2 scatter destinations"),
            layout: &destinations,
            entries: &std::array::from_fn::<_, BANKS, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: banks[i].as_entire_binding(),
            }),
        });
        let input_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("E2 scatter data, descriptors, and seal"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("E2 scatter pipeline layout"),
            bind_group_layouts: &[Some(&destinations), Some(&input_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("E2 compute scatter"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scatter.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("E2 compute scatter"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("scatter"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            pipeline,
            pools,
            input_layout,
        })
    }

    pub fn stage(
        &self,
        device: &wgpu::Device,
        plan: &Plan,
        cap_bytes: [u64; BANKS],
        predecessor: u64,
        inject: bool,
    ) -> Result<Staged, Error> {
        validate_fresh(&plan.scatter, &plan.fresh)?;
        let mut layout = Layout::new(&plan.scatter, &device.limits(), cap_bytes)?;
        if inject {
            // GPU diagnostic only: corrupt a descriptor AFTER normal host validation.
            layout
                .dispatches
                .last_mut()
                .unwrap()
                .desc
                .last_mut()
                .unwrap()[1] = u32::MAX;
        }
        let cpu = buffer(
            device,
            "E2 scatter packed upload",
            layout.size,
            U::MAP_WRITE | U::COPY_SRC,
            true,
        );
        let gpu = buffer(
            device,
            "E2 scatter device staging",
            layout.size,
            U::COPY_DST | U::COPY_SRC | U::STORAGE,
            false,
        );
        let receipt = buffer(
            device,
            "E2 scatter fault receipt",
            4,
            U::COPY_DST | U::MAP_READ,
            false,
        );
        {
            let mut view = cpu
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| Error::Gpu(e.to_string()))?;
            let mut offset = 0;
            for words in &plan.scatter.words {
                let b = bytemuck::cast_slice(words);
                view.slice(offset..offset + b.len()).copy_from_slice(b);
                offset += b.len();
            }
            for s in &layout.dispatches {
                let dst = s.desc_offset as usize;
                zero_gap(&mut view, offset, dst);
                let b = bytemuck::cast_slice(&s.desc);
                view.slice(dst..dst + b.len()).copy_from_slice(b);
                offset = dst + b.len();
            }
            let seal = layout.seal as usize;
            zero_gap(&mut view, offset, seal);
            let [a, b, c, d] = plan.publication;
            let state = [
                a,
                b,
                c,
                d,
                predecessor as u32,
                (predecessor >> 32) as u32,
                0,
            ];
            view.slice(seal..)
                .copy_from_slice(bytemuck::cast_slice(&state));
        }
        cpu.unmap();
        let binding = |i, offset, size| wgpu::BindGroupEntry {
            binding: i,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &gpu,
                offset,
                size: NonZeroU64::new(size),
            }),
        };
        let descriptors = layout.dispatches.iter().map(|s| s.desc.len()).sum();
        let groups = layout
            .dispatches
            .iter()
            .map(|s| {
                let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("E2 scatter packed views"),
                    layout: &self.input_layout,
                    entries: &[
                        binding(0, s.src_offset, s.src_bytes),
                        binding(1, s.desc_offset, s.desc.len() as u64 * DESC_BYTES),
                        binding(2, layout.seal, SEAL_BYTES),
                    ],
                });
                (g, s.grid)
            })
            .collect();
        Ok(Staged {
            cpu,
            gpu,
            groups,
            seal: layout.seal,
            descriptors,
            ingress_bytes: layout.size,
            receipt,
        })
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, s: &Staged) -> usize {
        enc.copy_buffer_to_buffer(&s.cpu, 0, &s.gpu, 0, Some(s.ingress_bytes));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("E2 scatter fresh pages and reject invalid publication"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.pools, &[]);
        for (group, [x, y]) in &s.groups {
            pass.set_bind_group(1, group, &[]);
            pass.dispatch_workgroups(*x, *y, 1);
        }
        s.groups.len()
    }
}

impl Staged {
    pub fn publication(&self) -> (&wgpu::Buffer, u64) {
        (&self.gpu, self.seal)
    }

    pub fn encode_receipt(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(
            &self.gpu,
            self.seal + FAULT_OFFSET,
            &self.receipt,
            0,
            Some(4),
        );
    }

    pub fn map_receipt(&self) -> GuardStatus {
        let ready = Arc::new(OnceLock::new());
        let out = ready.clone();
        self.receipt
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = out.set(result.map_err(|e| e.to_string()));
            });
        GuardStatus {
            ready,
            buffer: self.receipt.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::tree64_pool::{arena::Span, image::Blit};

    #[test]
    fn chunked_layout_keeps_one_copy_and_word_addresses() {
        let mut s = Scatter::default();
        s.words[0] = vec![1; 6];
        s.blits[0].push(Blit {
            dst: Span {
                bank: 0,
                first: 12,
                count: 6,
            },
            src: 0,
        });
        s.words[4] = vec![2; 26];
        s.blits[4].push(Blit {
            dst: Span {
                bank: 4,
                first: 30,
                count: 26,
            },
            src: 0,
        });
        let limits = wgpu::Limits {
            min_storage_buffer_offset_alignment: 16,
            max_storage_buffer_binding_size: 48,
            max_buffer_size: 512,
            max_compute_workgroups_per_dimension: 1,
            ..wgpu::Limits::default()
        };
        let p = Layout::new(&s, &limits, [512; BANKS]).unwrap();
        assert_eq!(p.dispatches.len(), 4);
        let mut words = Vec::new();
        for d in &p.dispatches {
            assert_eq!([d.src_offset % 16, d.desc_offset % 16], [0, 0]);
            assert!(d.src_bytes <= 48);
            assert_eq!(d.grid, [1, 1]);
            let [bank, dst, src, n] = d.desc[0];
            assert!((u64::from(src + n)) * 4 <= d.src_bytes);
            for w in 0..n {
                words.push((bank, dst + w, d.src_offset / 4 + u64::from(src + w)));
            }
        }
        assert_eq!(
            words[..6],
            (0..6)
                .map(|i| (0, 12 + i, u64::from(i)))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            words[6..],
            (0..26)
                .map(|i| (4, 30 + i, 6 + u64::from(i)))
                .collect::<Vec<_>>()
        );
        assert!(matches!(
            Layout::new(&s, &limits, [56; BANKS]),
            Err(Error::InvalidScatter(_))
        ));
    }
}

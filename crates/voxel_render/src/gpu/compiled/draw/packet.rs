use std::{
    num::NonZeroU64,
    sync::{Arc, OnceLock},
};

use super::{BatchDraw, Draw, bind_group};

// Four record buffers plus the template LUT fit the existing five-storage limit.
pub(super) const WIDTH: usize = 4;

#[derive(Clone)]
struct Source {
    buffer: wgpu::Buffer,
    offset: u64,
    size: Option<NonZeroU64>,
}

struct Packet {
    sources: Box<[Source]>,
    bind: OnceLock<wgpu::BindGroup>,
}

#[derive(Clone)]
pub(super) struct Span {
    packet: Arc<Packet>,
    lane: usize,
    pub(super) first: u32,
}

impl Span {
    pub(super) fn new(records: wgpu::BufferBinding<'_>) -> Self {
        Self::single(Source {
            buffer: records.buffer.clone(),
            offset: records.offset,
            size: records.size,
        })
    }

    fn single(source: Source) -> Self {
        Self {
            packet: Arc::new(Packet {
                sources: Box::new([source]),
                bind: OnceLock::new(),
            }),
            lane: 0,
            first: 0,
        }
    }

    fn source(&self) -> &Source {
        &self.packet.sources[self.lane]
    }

    #[cfg(test)]
    pub(super) fn isolated(&self) -> Self {
        if self.packet.sources.len() == 1 {
            return self.clone();
        }
        Self::single(self.source().clone())
    }

    pub(super) fn continues(&self, next: &Self, end: u32) -> bool {
        next.first == end && Arc::ptr_eq(&self.packet, &next.packet)
    }

    pub(super) fn binding(&self, draw: &Draw) -> &wgpu::BindGroup {
        self.packet.bind.get_or_init(|| {
            let sources = &self.packet.sources;
            let buffers = std::array::from_fn::<_, WIDTH, _>(|i| {
                let source = &sources[i.min(sources.len() - 1)];
                wgpu::BufferBinding {
                    buffer: &source.buffer,
                    offset: source.offset,
                    size: source.size,
                }
            });
            bind_group(
                &draw.device,
                "Chunk8 draw packet",
                &draw.batch_layout,
                buffers,
            )
        })
    }
}

pub(in super::super) fn pack<'a>(batches: impl Iterator<Item = &'a mut BatchDraw>) {
    let mut group = Vec::with_capacity(WIDTH);
    let mut records = 0u32;
    for batch in batches {
        if batch.quads != batch.records || batch.quads == 0 {
            assign(&mut group);
            group.clear();
            records = 0;
            continue;
        }
        if group.len() == WIDTH || records.checked_add(batch.quads).is_none() {
            assign(&mut group);
            group.clear();
            records = 0;
        }
        records += batch.quads;
        group.push(batch);
    }
    assign(&mut group);
}

fn assign(group: &mut [&mut BatchDraw]) {
    let Some(head) = group.first() else { return };
    let packet = &head.span.packet;
    if packet.sources.len() == group.len()
        && group
            .iter()
            .enumerate()
            .all(|(i, b)| i == b.span.lane && Arc::ptr_eq(packet, &b.span.packet))
    {
        return;
    }
    let packet = Arc::new(Packet {
        sources: group.iter().map(|b| b.span.source().clone()).collect(),
        bind: OnceLock::new(),
    });
    let mut first = 0;
    for (lane, batch) in group.iter_mut().enumerate() {
        batch.span = Span {
            packet: packet.clone(),
            lane,
            first,
        };
        first += batch.quads;
    }
}

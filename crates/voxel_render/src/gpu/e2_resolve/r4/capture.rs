//! Diagnostic-only staging with no borrow of a Resident or Frame. The command
//! buffer still follows the caller's finite lifetime/queue-order contract.

use std::fmt;

#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "R4 detached readback: {}", self.0)
    }
}
impl std::error::Error for Error {}

fn err(s: impl Into<String>) -> Error {
    Error(s.into())
}

pub struct Targets<'a> {
    pub list: &'a wgpu::Buffer,
    pub vis: &'a wgpu::Texture,
    pub depth: &'a wgpu::Texture,
    pub resolved: &'a wgpu::Texture,
    pub source: Option<&'a wgpu::Texture>,
}

#[derive(Clone, Copy)]
pub struct Extent {
    pub width: u32,
    pub height: u32,
    pub frame_capacity: u32,
    pub vertices_per_draw: u32,
}

#[derive(Debug)]
pub struct Data {
    pub header: [u32; 16],
    pub entries: Vec<[u32; 2]>,
    pub width: u32,
    pub height: u32,
    pub vis: Vec<u32>,
    pub depth: Vec<u32>,
    pub resolved: Vec<u32>,
    pub source: Option<Vec<[i32; 4]>>,
}

struct Layout {
    e: Extent,
    row: u32,
    xyz_row: Option<u32>,
    page: u64,
    prefix_at: u64,
    prefix_bytes: u64,
    bytes: u64,
}

impl Layout {
    fn new(e: Extent, source: bool) -> Result<Self, Error> {
        if e.width == 0 || e.height == 0 || e.frame_capacity == 0 {
            return Err(err("empty extent or frame capacity"));
        }
        let pitch = |components| {
            e.width
                .checked_mul(components)
                .and_then(|n| n.checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
                .ok_or_else(|| err("row pitch overflow"))
        };
        let row = pitch(4)?;
        let xyz_row = if source { Some(pitch(16)?) } else { None };
        let h = u64::from(e.height);
        let page = u64::from(row) * h;
        let prefix_at = page
            .checked_mul(3)
            .and_then(|p| p.checked_add(u64::from(xyz_row.unwrap_or(0)) * h))
            .ok_or_else(|| err("texture pages overflow"))?;
        let prefix_bytes = (16 + 2 * u64::from(e.frame_capacity)) * 4;
        let bytes = prefix_at
            .checked_add(prefix_bytes)
            .ok_or_else(|| err("staging size overflow"))?;
        Ok(Self {
            e,
            row,
            xyz_row,
            page,
            prefix_at,
            prefix_bytes,
            bytes,
        })
    }

    fn decode(&self, raw: &[u8]) -> Result<Data, Error> {
        if raw.len() as u64 != self.bytes {
            return Err(err("wrong number of staging bytes"));
        }
        let words = |b: &[u8]| -> Vec<_> {
            b.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect()
        };
        let prefix = words(&raw[self.prefix_at as usize..]);
        let header: [u32; 16] = prefix[..16].try_into().unwrap();
        if header[8] != 0
            || header[9] > self.e.frame_capacity
            || header[1].checked_add(header[5]) != Some(header[9])
            || [header[0], header[4]] != [self.e.vertices_per_draw; 2]
            || [header[2], header[3], header[6], header[7]] != [0; 4]
        {
            return Err(err(format!("invalid captured frame header: {header:?}")));
        }
        let take = |at: u64, row: u32, width_bytes: u32| {
            raw[at as usize..]
                .chunks_exact(row as usize)
                .take(self.e.height as usize)
                .flat_map(|r| words(&r[..width_bytes as usize]))
                .collect::<Vec<_>>()
        };
        let w = self.e.width;
        let source = self.xyz_row.map(|r| {
            take(3 * self.page, r, 16 * w)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p.map(|x| x as i32))
                .collect()
        });
        Ok(Data {
            header,
            entries: prefix[16..16 + 2 * header[9] as usize]
                .as_chunks::<2>()
                .0
                .to_vec(),
            width: w,
            height: self.e.height,
            vis: take(0, self.row, 4 * w),
            depth: take(self.page, self.row, 4 * w),
            resolved: take(2 * self.page, self.row, 4 * w),
            source,
        })
    }
}

pub struct Staging {
    device: wgpu::Device,
    buffer: wgpu::Buffer,
    layout: Layout,
}

impl Staging {
    /// Only after submitting the encoder that preceded this capture with the
    /// actual Frame GPU work. This method never submits or re-renders a frame.
    pub fn collect(self) -> Result<Data, Error> {
        let slice = self.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |s| {
            let _ = tx.send(s);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| err(e.to_string()))?;
        rx.recv()
            .map_err(|e| err(e.to_string()))?
            .map_err(|e| err(e.to_string()))?;
        let result = {
            let bytes = slice.get_mapped_range().map_err(|e| err(e.to_string()))?;
            self.layout.decode(&bytes)
        };
        self.buffer.unmap();
        result
    }
}

/// The caller passes the existing frame's actual storage and attachments.
/// With diagnostic source this is exact V/D32/output plus XYZ/raw/path/route.
pub fn encode(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    extent: Extent,
    t: Targets<'_>,
) -> Result<Staging, Error> {
    let layout = Layout::new(extent, t.source.is_some())?;
    if layout.prefix_bytes > t.list.size() || layout.bytes > device.limits().max_buffer_size {
        return Err(err("prefix or total readback exceeds bounds"));
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("R4 detached capture staging"),
        size: layout.bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut copy = |texture, offset, row, aspect| {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: extent.width,
                height: extent.height,
                depth_or_array_layers: 1,
            },
        );
    };
    copy(t.vis, 0, layout.row, wgpu::TextureAspect::All);
    copy(
        t.depth,
        layout.page,
        layout.row,
        wgpu::TextureAspect::DepthOnly,
    );
    copy(
        t.resolved,
        2 * layout.page,
        layout.row,
        wgpu::TextureAspect::All,
    );
    if let (Some(source), Some(row)) = (t.source, layout.xyz_row) {
        copy(source, 3 * layout.page, row, wgpu::TextureAspect::All);
    }
    encoder.copy_buffer_to_buffer(
        t.list,
        0,
        &buffer,
        layout.prefix_at,
        Some(layout.prefix_bytes),
    );
    Ok(Staging {
        device: device.clone(),
        buffer,
        layout,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copied_frame_validates_directory_and_ignores_row_padding() {
        let layout = Layout::new(
            Extent {
                width: 2,
                height: 2,
                frame_capacity: 2,
                vertices_per_draw: 30,
            },
            true,
        )
        .unwrap();
        let mut bytes = vec![0xa5; layout.bytes as usize];
        let mut set = |at: u64, values: &[u32]| {
            for (p, value) in bytes[at as usize..][..4 * values.len()]
                .chunks_exact_mut(4)
                .zip(values)
            {
                p.copy_from_slice(&value.to_le_bytes());
            }
        };
        let mut header = [0; 16];
        header[0] = 30;
        header[1] = 1;
        header[4] = 30;
        header[9] = 1;
        set(layout.prefix_at, &header);
        set(layout.prefix_at + 64, &[0, 124]);
        set(0, &[0, u32::MAX]);
        set(u64::from(layout.row), &[0, 0]);
        set(layout.page, &[0x3f80_0000, 0]);
        set(3 * layout.page, &[u32::MAX, 1, 2, 0x0102_0001, 0, 0, 0, 0]);
        let result = layout.decode(&bytes).unwrap();
        assert_eq!(result.entries, [[0, 124]]);
        assert_eq!(result.vis, [0, u32::MAX, 0, 0]);
        assert_eq!(result.depth[0], 0x3f80_0000);
        assert_eq!(result.source.unwrap()[0], [-1, 1, 2, 0x0102_0001]);
        bytes[layout.prefix_at as usize + 36] = 3;
        assert!(layout.decode(&bytes).is_err());
    }
}

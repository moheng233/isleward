use std::{mem::size_of, ops::Range};

use crate::{
    gpu::{
        abi::GpuTemplateVertex,
        arena::{
            GeometryAllocation, GeometryArena, GeometrySizes, GeometryStream, upload_fragment_bytes,
        },
        entity_buffers::GpuMergeKey,
    },
    scene::MeshArtifact,
};

const STREAMS: [GeometryStream; 4] = [
    GeometryStream::Rects,
    GeometryStream::Keys,
    GeometryStream::Vertices,
    GeometryStream::Indices,
];

pub(super) fn sizes(source: &MeshArtifact) -> GeometrySizes {
    GeometrySizes {
        rects: std::mem::size_of_val(source.rects.as_slice()) as u64,
        keys: (source.keys.keys.len() * size_of::<GpuMergeKey>()) as u64,
        vertices: (source.template.vertices.len() * size_of::<GpuTemplateVertex>()) as u64,
        indices: std::mem::size_of_val(source.template.indices.as_slice()) as u64,
    }
}

/// Offset across the four ABI streams, with a bounded aligned fragment that
/// never spans streams or encodes a whole cell as a prerequisite to progress.
fn fragment(
    sizes: GeometrySizes,
    mut cursor: u64,
    budget: u64,
) -> Option<(GeometryStream, Range<usize>)> {
    for (stream, length) in
        STREAMS
            .into_iter()
            .zip([sizes.rects, sizes.keys, sizes.vertices, sizes.indices])
    {
        if cursor < length {
            let len = upload_fragment_bytes(length - cursor, budget);
            return (len != 0).then_some((stream, cursor as usize..(cursor + len) as usize));
        }
        cursor -= length;
    }
    None
}

/// Only transcode the typed entries intersecting this fragment. If a 4B write
/// splits an ABI entry, at most the two boundary entries need partial encoding.
fn encode_range<S, T: bytemuck::Pod>(
    source: &[S],
    range: Range<usize>,
    encode: impl Fn(&S) -> T,
    scratch: &mut Vec<u8>,
) {
    let stride = size_of::<T>();
    let first = range.start / stride;
    let last = range.end.div_ceil(stride);
    scratch.clear();
    scratch.reserve(range.len());
    for (i, entry) in source[first..last].iter().enumerate() {
        let start = (i + first) * stride;
        let data = encode(entry);
        scratch.extend_from_slice(
            &bytemuck::bytes_of(&data)
                [range.start.saturating_sub(start)..(range.end - start).min(stride)],
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn upload(
    arena: &GeometryArena,
    queue: &wgpu::Queue,
    allocation: &GeometryAllocation,
    source: &MeshArtifact,
    mut cursor: u64,
    mut budget: u64,
    scratch: &mut Vec<u8>,
) -> u64 {
    let begin = cursor;
    let sizes = sizes(source);
    while let Some((stream, range)) = fragment(sizes, cursor, budget) {
        let offset = range.start as u64;
        let data = match stream {
            GeometryStream::Rects => &bytemuck::cast_slice(&source.rects)[range],
            GeometryStream::Indices => &bytemuck::cast_slice(&source.template.indices)[range],
            GeometryStream::Keys => {
                encode_range(
                    &source.keys.keys,
                    range,
                    |key| GpuMergeKey::from_merge_key(*key),
                    scratch,
                );
                scratch.as_slice()
            }
            GeometryStream::Vertices => {
                encode_range(
                    &source.template.vertices,
                    range,
                    |vertex| GpuTemplateVertex::from(vertex),
                    scratch,
                );
                scratch.as_slice()
            }
        };
        arena.write(queue, allocation, stream, offset, data);
        let written = data.len() as u64;
        budget -= written;
        cursor += written;
    }
    cursor - begin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_cursor_handles_empty_streams_and_sub_entry_budget() {
        let sizes = GeometrySizes {
            rects: 0,
            keys: 16,
            vertices: 36,
            indices: 4,
        };
        let mut cursor = 0;
        let mut writes = vec![];
        while let Some((stream, range)) = fragment(sizes, cursor, 7) {
            assert_eq!(range.start % 4, 0);
            assert_eq!(range.len(), 4);
            cursor += range.len() as u64;
            writes.push((stream, range));
        }
        assert_eq!(cursor, 56);
        assert!(matches!(writes[0], (GeometryStream::Keys, _)));
        assert!(matches!(writes[4], (GeometryStream::Vertices, _)));
        assert!(matches!(writes[13], (GeometryStream::Indices, _)));
        assert!(fragment(sizes, 0, 3).is_none());
    }

    #[test]
    fn partial_transcode_matches_complete_abi_encoding() {
        let values = [[1u32, 2, 3], [4, 5, 6], [7, 8, 9]];
        let expected: &[u8] = bytemuck::cast_slice(&values);
        let mut scratch = vec![];
        let mut calls = vec![];
        for (start, end) in [(4, 8), (8, 16), (16, 36)] {
            let before = scratch.capacity();
            encode_range(&values, start..end, |entry| *entry, &mut scratch);
            assert_eq!(scratch, expected[start..end]);
            calls.push((before, scratch.capacity()));
        }
        assert_eq!(calls.last().unwrap().0, calls[1].1);
    }
}

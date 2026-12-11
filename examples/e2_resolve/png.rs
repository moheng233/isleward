//! Minimal lossless RGB8/gray PNG writer. Uses only the repository's stdlib,
//! with PNG's zlib stored blocks. The FLIP input is tagged sRGB (intent 0).
use crate::Result;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

const CRC: [u32; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = (c >> 1) ^ if c & 1 != 0 { 0xedb88320 } else { 0 };
            b += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};
fn chunk(o: &mut impl Write, tag: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    o.write_all(&(data.len() as u32).to_be_bytes())?;
    o.write_all(tag)?;
    o.write_all(data)?;
    let c = tag.iter().chain(data).fold(u32::MAX, |c, &v| {
        (c >> 8) ^ CRC[((c ^ u32::from(v)) & 255) as usize]
    });
    o.write_all(&(!c).to_be_bytes())
}
pub fn write(path: &Path, w: u32, h: u32, channels: usize, pixels: &[u8]) -> Result<()> {
    assert!(matches!(channels, 1 | 3));
    let row = w as usize * channels;
    assert_eq!(pixels.len(), row * h as usize);
    let mut raw = Vec::with_capacity((row + 1) * h as usize);
    for x in pixels.chunks_exact(row) {
        raw.push(0);
        raw.extend_from_slice(x);
    }
    let mut z = Vec::with_capacity(raw.len() + 20 + 5 * raw.len().div_ceil(65535));
    z.extend([0x78, 0x01]);
    let mut a = 1_u32;
    let mut b = 0_u32;
    for (i, p) in raw.chunks(65535).enumerate() {
        let n = p.len() as u16;
        z.push(u8::from(i + 1 == raw.len().div_ceil(65535)));
        z.extend(n.to_le_bytes());
        z.extend((!n).to_le_bytes());
        z.extend_from_slice(p);
        for &x in p {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
    }
    z.extend(((b << 16) | a).to_be_bytes());
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(b"\x89PNG\r\n\x1a\n")?;
    let mut hdr = Vec::new();
    hdr.extend(w.to_be_bytes());
    hdr.extend(h.to_be_bytes());
    hdr.extend([8, if channels == 3 { 2 } else { 0 }, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &hdr)?;
    if channels == 3 {
        chunk(&mut out, b"sRGB", &[0])?;
    }
    chunk(&mut out, b"IDAT", &z)?;
    chunk(&mut out, b"IEND", &[])?;
    out.flush()?;
    Ok(())
}

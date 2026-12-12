//! Cold batch/negative-test readback. There is no mapping in a sampled window.

use super::{CrossFrame, Mode, Result, Stage, abi, bridge, capture, sparse};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Health {
    pub cull: u32,
    pub r5_batch: u32,
    pub r1_current: u32,
    pub r1_lifetime: u32,
    pub live_ordinals: u32,
    pub live_triangles: u32,
}

impl Health {
    pub fn check(self) -> Result<()> {
        if [self.cull, self.r5_batch, self.r1_current, self.r1_lifetime] != [0; 4] {
            Err(format!("R5 cross rejected both-stage receipt {self:?}").into())
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Terminal {
    pub seen: u32,
    pub words: [u32; 12],
    pub r1_compact: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Counters {
    pub ordinals: [u32; 2],
    pub vertices: [u32; 2],
    pub triangles: u32,
    pub classified: Option<u32>,
}

impl Terminal {
    pub fn digest(self) -> u32 {
        let w = self.words;
        if self.r1_compact {
            // Legacy compact_marker.wgsl::sparse_prepared, including wrap.
            w[0].wrapping_mul(31)
                .wrapping_add(w[1].wrapping_mul(17))
                .wrapping_add(w[2])
                ^ w[3]
                ^ w[4]
                ^ w[5]
                ^ w[6]
                ^ w[7]
                ^ w[8]
                ^ w[9]
                ^ w[10]
                ^ w[11]
        } else {
            w.into_iter().fold(0, |a, b| a ^ b)
        }
    }

    pub fn check(self) -> Result<()> {
        if self.digest() != self.seen {
            Err(format!(
                "R5 cross terminal sink mismatch: {self:?}, recomputed={:08x}",
                self.digest()
            )
            .into())
        } else {
            Ok(())
        }
    }
}

impl CrossFrame<'_, '_, '_> {
    pub fn read_counters(&self, q: &wgpu::Queue, stage: Stage) -> Result<Counters> {
        let f = &self.frame;
        let s = self.sparse.as_ref();
        let (args, v_offset) = s.map_or((&f.draw_args, 4), |s| (&s.resources.args, 0));
        let classified = self.mode() == Mode::PixelCompact
            && matches!(
                stage,
                Stage::Class | Stage::Material | Stage::PostRaster | Stage::Joint
            );
        let raw = capture::capture(
            f.device(),
            q,
            if classified { 36 } else { 28 },
            |e, to| {
                e.copy_buffer_to_buffer(&f.list, 4, to, 0, Some(4));
                e.copy_buffer_to_buffer(&f.list, 4 * abi::CULL_TOTAL as u64, to, 4, Some(4));
                e.copy_buffer_to_buffer(args, v_offset, to, 8, Some(4));
                e.copy_buffer_to_buffer(args, v_offset + 16, to, 12, Some(4));
                if classified {
                    e.copy_buffer_to_buffer(
                        &f.list,
                        4 * u64::from(f.plan.class_base()),
                        to,
                        28,
                        Some(8),
                    );
                }
                e.clear_buffer(to, 16, Some(12));
                if s.is_some() {
                    e.copy_buffer_to_buffer(args, 32, to, 16, Some(12));
                }
                Ok(())
            },
            capture::words,
        )?;
        if raw[4] != 0 || raw[6] != 0 || (classified && raw[7] != 0) || raw[0] > raw[1] {
            return Err(format!("R5 cross rejected arm counters {raw:?}").into());
        }
        let ordinals = [raw[0], raw[1]];
        let vertices = if s.is_some() {
            [raw[2], raw[3]]
        } else {
            [
                raw[2]
                    .checked_mul(30)
                    .ok_or("R5 cross fixed draw-0 vertex total overflow")?,
                raw[3]
                    .checked_mul(30)
                    .ok_or("R5 cross fixed draw-1 vertex total overflow")?,
            ]
        };
        Ok(Counters {
            ordinals,
            vertices,
            triangles: raw[5],
            classified: raw.get(8).copied(),
        })
    }

    pub fn read_health(&self, q: &wgpu::Queue) -> Result<Health> {
        let f = &self.frame;
        let s = self.sparse.as_ref();
        let out = capture::capture(
            f.device(),
            q,
            if s.is_some() { 28 } else { 16 },
            |e, to| {
                e.copy_buffer_to_buffer(&f.list, 4 * abi::CULL_STATUS as u64, to, 0, Some(16));
                if let Some(s) = s {
                    e.copy_buffer_to_buffer(&s.resources.args, 32, to, 16, Some(12));
                }
                Ok(())
            },
            capture::words,
        )?;
        Ok(Health {
            cull: out[0],
            r5_batch: out[3],
            r1_current: out.get(4).copied().unwrap_or(0),
            r1_lifetime: out
                .get(4 + bridge::R1_STICKY_WORD - 8)
                .copied()
                .unwrap_or(0),
            live_ordinals: out[1],
            live_triangles: out.get(5).copied().unwrap_or(0),
        })
    }

    fn head_and_trailer(&self, q: &wgpu::Queue) -> Result<[u32; 20]> {
        let f = &self.frame;
        let a = capture::capture(
            f.device(),
            q,
            80,
            |e, to| {
                e.copy_buffer_to_buffer(&f.list, 0, to, 0, Some(64));
                e.copy_buffer_to_buffer(
                    &f.list,
                    sparse::dispatch_at(f.plan.ordinal_capacity()),
                    to,
                    64,
                    Some(16),
                );
                Ok(())
            },
            capture::words,
        )?;
        a.try_into()
            .map_err(|_| "R5 cross malformed trailer readback".into())
    }

    pub(super) fn check_bridge(&self, q: &wgpu::Queue, d: &super::super::Directory) -> Result<()> {
        let f = &self.frame;
        let h = self.head_and_trailer(q)?;
        let [a, b] = <[u32; 2]>::try_from(d.ends.ends())?;
        let expected = bridge::trailer(a, b, f.plan.ordinal_capacity(), f.d_limit)?;
        if [h[1], h[5], h[abi::CULL_TOTAL]] != [a, b - a, b] || h[16..20] != expected {
            return Err(format!(
                "R5 cross R1 bridge mismatch: ends={a}/{b} expected={expected:?}, got={h:?}"
            )
            .into());
        }
        Ok(())
    }

    pub fn read_terminal(&self, q: &wgpu::Queue, stage: Stage) -> Result<Terminal> {
        let f = &self.frame;
        let observed = f.read_marker(q)?;
        let mut words = [0; 12];
        let (Stage::Compact, Some(s)) = (stage, &self.sparse) else {
            words[..6].copy_from_slice(&f.read_terminal_words(q, stage)?);
            return Ok(Terminal {
                seen: observed,
                words,
                r1_compact: false,
            });
        };
        let h = self.head_and_trailer(q)?;
        let health = self.read_health(q)?;
        let ord = health.live_ordinals;
        let tri = health.live_triangles;
        if ord > f.plan.ordinal_capacity() || 4 * u64::from(tri) > s.resources.triangles.size() {
            return Err("R5 cross sparse consumer lookup outside allocation".into());
        }
        words[..3].copy_from_slice(&[h[1], ord, health.cull]);
        let a = capture::capture(
            f.device(),
            q,
            28,
            |e, to| {
                e.clear_buffer(to, 0, None);
                let copy = |e: &mut wgpu::CommandEncoder, from, index: u32, target: u64| {
                    e.copy_buffer_to_buffer(from, 4 * u64::from(index), to, target, Some(4));
                };
                if ord != 0 {
                    for (i, at) in [17, 17 + 2 * (ord / 2), 15 + 2 * ord]
                        .into_iter()
                        .enumerate()
                    {
                        copy(e, &f.list, at, 4 * i as u64);
                    }
                }
                copy(e, &s.resources.args, 0, 12);
                copy(e, &s.resources.args, 4, 16);
                if tri != 0 {
                    copy(e, &s.resources.triangles, tri - 1, 20);
                    copy(e, &s.resources.triangles, tri / 2, 24);
                }
                Ok(())
            },
            capture::words,
        )?;
        words[3..8].copy_from_slice(&a[..5]);
        words[8..10].copy_from_slice(&[health.r1_current, health.r1_lifetime]);
        words[10..12].copy_from_slice(&a[5..]);
        Ok(Terminal {
            seen: observed,
            words,
            r1_compact: true,
        })
    }

    /// Verify a real cull-overflow negative without ever exposing its image.
    /// The successful counterpart is captured in a separate Frame.
    pub fn probe_rejected_cull(&self, q: &wgpu::Queue) -> Result<Health> {
        let f = &self.frame;
        if !f
            .options
            .probe
            .is_some_and(|p| p.ordinal_capacity.is_some())
        {
            return Err("R5 cross cull rejection requires an explicit smaller cap".into());
        }
        self.record(q, "R1×R5 cross fault, never publish", |e| {
            e.reset_batch()?;
            e.work(Stage::Joint)?;
            e.marker(Stage::Joint, None);
            Ok(())
        })?
        .wait(f.device())?;
        let h = self.read_health(q)?;
        let head = self.head_and_trailer(q)?;
        let s = self.sparse.as_ref();
        let args = capture::capture(
            f.device(),
            q,
            32 + 32 * u64::from(s.is_some()) + 32 * u64::from(self.mode() == Mode::PixelCompact),
            |e, to| {
                e.copy_buffer_to_buffer(&f.draw_args, 0, to, 0, Some(32));
                let mut offset = 32;
                if let Some(s) = s {
                    e.copy_buffer_to_buffer(&s.resources.args, 0, to, offset, Some(32));
                    offset += 32;
                }
                if let Some(c) = &f.class {
                    e.copy_buffer_to_buffer(c.indirect(), 0, to, offset, Some(32));
                }
                Ok(())
            },
            capture::words,
        )?;
        let draws_end = 8 + 8 * usize::from(s.is_some());
        if h.cull == 0
            || h.r5_batch & abi::FAULT_CULL == 0
            || h.live_ordinals != 0
            || h.live_triangles != 0
            || head[1] != 0
            || head[5] != 0
            || head[16..20] != [0, 1, 1, 0]
            || (s.is_some() && (h.r1_current != 2 || h.r1_lifetime & 2 == 0))
            || args[..draws_end].iter().any(|&x| x != 0)
            || (self.mode() == Mode::PixelCompact && args[draws_end..] != [0, 1, 1, 0, 0, 1, 1, 0])
        {
            return Err(format!(
                "R5 cross GPU fault did not suppress every command: {h:?} {head:?} {args:?}"
            )
            .into());
        }
        Ok(h)
    }

    /// First use real foreground B with zero job capacity, then an all-sky V
    /// injection on the same frame backing. Success of the second classifier
    /// must not mask the first. Neither image leaves this negative path.
    pub fn probe_rejected_class(&self, q: &wgpu::Queue) -> Result<([u32; 2], Health)> {
        let f = &self.frame;
        if f.options.probe.and_then(|p| p.job_capacity) != Some(0) {
            return Err("R5 cross classifier recovery needs a zero job cap".into());
        }
        let class = f
            .class
            .as_ref()
            .ok_or("R5 cross negative requires PixelCompact")?;
        let pixels = vec![abi::SKY; f.plan.pixels() as usize];
        let tap = |e: &mut wgpu::CommandEncoder, to: &wgpu::Buffer, offset| {
            e.copy_buffer_to_buffer(
                &f.list,
                4 * u64::from(f.plan.class_base()),
                to,
                offset,
                Some(4),
            );
            e.copy_buffer_to_buffer(class.indirect(), 0, to, offset + 4, Some(32));
        };
        let words = capture::capture(
            f.device(),
            q,
            72,
            |e, to| {
                f.begin_batch(e)?;
                self.compact(e);
                self.raster(e);
                f.encode_resolve(e)?;
                tap(e, to, 0);
                f.encode_probe_visibility(e, &pixels)?;
                f.encode_resolve(e)?;
                tap(e, to, 36);
                Ok(())
            },
            capture::words,
        )?;
        let h = self.read_health(q)?;
        let z = [0, 1, 1, 0, 0, 1, 1, 0];
        let status = [words[0], words[9]];
        if status != [abi::FAULT_CAPACITY, 0]
            || words[1..9] != z
            || words[10..18] != z
            || h.cull != 0
            || h.r5_batch != abi::FAULT_CAPACITY
            || h.r1_current != 0
            || h.r1_lifetime != 0
            || h.live_ordinals == 0
            || (self.sparse.is_some() && h.live_triangles == 0)
            || h.check().is_ok()
        {
            return Err(format!(
                "R5 cross failed to retain an earlier class failure: {words:?} {h:?}"
            )
            .into());
        }
        Ok((status, h))
    }
}

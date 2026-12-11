//! 无路径、设备或墙钟字段的实际输入记录。性能期间只写预留主存，排空后一次校验/落盘。
use crate::{
    Result, View,
    cli::Options,
    workload::{Edit, Motion},
};
use std::{fs::File, io::Write, path::PathBuf};
use voxel::VoxelModel;

pub struct Tape {
    file: PathBuf,
    verify: bool,
    data: Vec<u8>,
}
impl Tape {
    pub fn new(o: &Options, models: &[VoxelModel]) -> Result<Option<Self>> {
        let (file, verify) = match (&o.record_input, &o.verify_input) {
            (Some(f), None) => (f.clone(), false),
            (None, Some(f)) => (f.clone(), true),
            (None, None) => return Ok(None),
            _ => return Err("输入带选项冲突".into()),
        };
        if !verify && file.exists() {
            return Err(format!("拒绝覆盖输入带 {}", file.display()).into());
        }
        if verify && !file.is_file() {
            return Err("找不到参照输入带".into());
        }
        let mut data = Vec::with_capacity(3_500_000 + o.total() as usize * 4608);
        data.extend_from_slice(b"MRINPUT1");
        data.extend_from_slice(&o.seed.to_le_bytes());
        for v in [
            o.w,
            o.h,
            o.shadow,
            o.warmup,
            o.frames,
            o.period,
            models.len() as u32,
        ] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        // 初始模型保存坐标界内包括空气在内的真实 u16 符号流；消除“不同输入碰巧同 hash”的疑虑。
        for m in models {
            let b = m.aabb().ok_or("输入带：空实体")?;
            for v in b.min.to_array().into_iter().chain(b.max.to_array()) {
                data.extend_from_slice(&v.to_le_bytes());
            }
            for z in b.min.z..=b.max.z {
                for y in b.min.y..=b.max.y {
                    for x in b.min.x..=b.max.x {
                        data.extend_from_slice(
                            &m.symbol_at(glam::IVec3::new(x, y, z)).0.to_le_bytes(),
                        );
                    }
                }
            }
        }
        Ok(Some(Self { file, verify, data }))
    }
    pub fn frame(
        &mut self,
        i: u32,
        m: &Motion,
        v: &[View; 4],
        s: [f32; 3],
        e: Option<&Edit>,
        revisions: &[u64],
    ) {
        let b = &mut self.data;
        b.extend_from_slice(&i.to_le_bytes());
        b.push(match m.phase {
            "far" => 0,
            "graze" => 1,
            "cabin" => 2,
            "turn" => 3,
            _ => unreachable!(),
        });
        for x in m
            .eye
            .to_array()
            .into_iter()
            .chain(m.forward.to_array())
            .chain(m.up.to_array())
            .chain(m.poses.iter().flat_map(|p| {
                p.translation()
                    .to_array()
                    .into_iter()
                    .chain(p.rotation().to_array())
            }))
        {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for view in v {
            for x in view
                .vp
                .to_cols_array()
                .into_iter()
                .chain(view.eye.to_array())
                .chain(view.forward.to_array())
                .chain(view.right.to_array())
                .chain(view.up.to_array())
                .chain([
                    view.near,
                    view.far,
                    view.fov_y,
                    view.ortho_height.unwrap_or(0.),
                ])
            {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b.extend_from_slice(&view.width.to_le_bytes());
            b.extend_from_slice(&view.height.to_le_bytes());
        }
        for x in s {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for &rev in revisions {
            b.extend_from_slice(&rev.to_le_bytes());
        }
        let writes = e.map_or(&[][..], |e| e.writes.as_slice());
        b.extend_from_slice(&(writes.len() as u32).to_le_bytes());
        for &(id, p, old, new) in writes {
            b.extend_from_slice(&(id as u32).to_le_bytes());
            for x in p.to_array() {
                b.extend_from_slice(&x.to_le_bytes())
            }
            b.extend_from_slice(&old.0.to_le_bytes());
            b.extend_from_slice(&new.0.to_le_bytes());
        }
    }
    pub fn finish(&self) -> Result<()> {
        if self.verify {
            let expected = std::fs::read(&self.file)?;
            if expected != self.data {
                let at = expected
                    .iter()
                    .zip(&self.data)
                    .position(|(a, b)| a != b)
                    .unwrap_or(expected.len().min(self.data.len()));
                return Err(format!(
                    "输入带逐字节不一致：offset={at} expected_len={} actual_len={}",
                    expected.len(),
                    self.data.len()
                )
                .into());
            }
        } else {
            File::create_new(&self.file)?.write_all(&self.data)?;
        }
        println!(
            "input_tape format=MRINPUT1 mode={} bytes={} exact=true",
            if self.verify { "verified" } else { "recorded" },
            self.data.len()
        );
        Ok(())
    }
}

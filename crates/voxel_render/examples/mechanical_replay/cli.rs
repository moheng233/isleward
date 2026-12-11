use crate::Result;
use std::path::PathBuf;

pub const HELP: &str = "机械建造 Vulkan 回放；每个进程一个候选、一条相同轨迹。\n\
  mechanical_replay mesh|tree|tree-tight [--mode wall|gpu|audit] [--window]\n\
  --frames N        正式样本帧数（默认 600）\n\
  --period N        走完四段镜头的一圈逻辑帧，4 的倍数且 >=48（默认 600）\n\
  --warmup N        正式样本前连续播放的逻辑帧（默认 24，不重置世界）\n\
  --size WxH        内部主 G-Buffer 尺寸（默认 2560x1440）\n\
  --shadow-size N   每级 D32 正方形边长（默认 1024，固定 3 层）\n\
  --present-size WxH 真实 FIFO 窗口物理像素（默认 960x540；仅 window）\n\
  --seed U64        场景与事件确定性种子（默认 24301）\n\
  --capture DIR     audit 独占新目录；写稀疏像素见证用于跨前端比较\n\
  --record-input FILE | --verify-input FILE   排空后记录/逐字节核对初始体素与逐帧输入\n\
  wall：双帧在途含编辑的实际墙钟；gpu：独立回放逐 Pass 设备时间；\n\
  audit：另行读回覆盖/阴影/图像标记，不把读回耗时当作帧性能。\n\
  构建：cargo build --locked --release -p voxel_render --example mechanical_replay\n\
  运行：scripts/run-with-vulkan.sh target/release/examples/mechanical_replay mesh --mode wall";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Wall,
    Gpu,
    Audit,
}
impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Wall => "wall",
            Self::Gpu => "gpu",
            Self::Audit => "audit",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Options {
    pub path: String,
    pub mode: Mode,
    pub frames: u32,
    pub period: u32,
    pub warmup: u32,
    pub w: u32,
    pub h: u32,
    pub shadow: u32,
    pub seed: u64,
    pub window: bool,
    pub present: (u32, u32),
    pub capture: Option<PathBuf>,
    pub record_input: Option<PathBuf>,
    pub verify_input: Option<PathBuf>,
}
impl Options {
    pub fn parse(it: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let mut args = it.peekable();
        if args.peek().is_some_and(|s| s == "--help" || s == "-h") {
            println!("{HELP}");
            return Ok(None);
        }
        let path = args.next().ok_or(HELP)?;
        if !matches!(path.as_str(), "mesh" | "tree" | "tree-tight") {
            return Err(HELP.into());
        }
        let mut o = Self {
            path,
            mode: Mode::Wall,
            frames: 600,
            period: 600,
            warmup: 24,
            w: 2560,
            h: 1440,
            shadow: 1024,
            seed: 24301,
            window: false,
            present: (960, 540),
            capture: None,
            record_input: None,
            verify_input: None,
        };
        let mut seen = std::collections::HashSet::new();
        while let Some(flag) = args.next() {
            if !seen.insert(flag.clone()) {
                return Err(format!("重复参数：{flag}").into());
            }
            if flag == "--window" {
                o.window = true;
                continue;
            }
            let value = args.next().ok_or_else(|| format!("{flag} 需要参数"))?;
            match flag.as_str() {
                "--mode" => {
                    o.mode = match value.as_str() {
                        "wall" => Mode::Wall,
                        "gpu" => Mode::Gpu,
                        "audit" => Mode::Audit,
                        _ => return Err(HELP.into()),
                    }
                }
                "--frames" => o.frames = value.parse()?,
                "--period" => o.period = value.parse()?,
                "--warmup" => o.warmup = value.parse()?,
                "--seed" => o.seed = value.parse()?,
                "--shadow-size" => o.shadow = value.parse()?,
                "--size" => (o.w, o.h) = dimensions(&value)?,
                "--present-size" => o.present = dimensions(&value)?,
                "--capture" => o.capture = Some(value.into()),
                "--record-input" => o.record_input = Some(value.into()),
                "--verify-input" => o.verify_input = Some(value.into()),
                _ => return Err(format!("未知参数：{flag}").into()),
            }
        }
        if o.frames == 0
            || o.warmup.saturating_add(o.frames) > 12000
            || o.period < 48
            || o.period > 12000
            || !o.period.is_multiple_of(4)
            || !(32..=8192).contains(&o.shadow)
        {
            return Err("帧数、周期或级联尺寸超出范围".into());
        }
        if o.window && o.mode != Mode::Wall {
            return Err("窗口只测正常 wall 流水；GPU 与读回复验另开进程".into());
        }
        if !o.window && seen.contains("--present-size") {
            return Err("--present-size 仅适用于 --window".into());
        }
        if o.window
            && u64::from(o.present.0) * u64::from(o.h) != u64::from(o.present.1) * u64::from(o.w)
        {
            return Err("交换链与内部视口宽高比必须一致".into());
        }
        if o.capture.is_some() && o.mode != Mode::Audit {
            return Err("--capture 只适用于 audit".into());
        }
        if o.record_input.is_some() && o.verify_input.is_some() {
            return Err("不能同时录制和验证输入带".into());
        }
        Ok(Some(o))
    }
    pub fn total(&self) -> u32 {
        self.warmup + self.frames
    }
}
fn dimensions(v: &str) -> Result<(u32, u32)> {
    let (w, h) = v.split_once('x').ok_or("尺寸格式应为 WxH")?;
    let (w, h) = (w.parse()?, h.parse()?);
    if !(64..=8192).contains(&w) || !(64..=8192).contains(&h) {
        return Err("尺寸范围 64..=8192".into());
    }
    Ok((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_runs_fail() {
        for args in [
            "tree --period 47",
            "mesh --frames 0",
            "tree --size 0x768",
            "mesh --window --mode gpu",
            "tree --present-size 960x540",
            "tree --period 66",
            "tree --seed 1 --seed 1",
        ] {
            assert!(Options::parse(args.split_whitespace().map(str::to_owned)).is_err());
        }
    }
}

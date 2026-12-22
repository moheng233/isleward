use super::{edit, forest, physics};
use isleward_bench::{Mode, Plan, Result};
use isleward_render::AntiAliasing;

pub const HELP: &str = "benchmark [edit | physics | forest N [--lod-compare]] [选项]
  edit           默认。静止 60 帧、环绕 120 帧、建造/拆除/破坏 120 帧。预热 30 帧，最多两帧在途。
  physics        每轮静止、平移甲板各独立建场，预热 10 帧，逐刻实测双梁搭拆、载货下落、登台再切。
  forest N       1..=100000 棵，原始/紧凑布局分别测林内和全景。每机位预热 10 帧，每轮实测 10 帧，逐帧等待。兼容 --forest N。
  --lod-compare  森林场景固定紧凑布局，在 16/32/64 米实例页上对比全细节与投影分级。
  --rounds N     实测轮数，默认 3，范围 1..=100。
  --size WxH     默认 2560x1440。--aa off|fxaa|smaa 默认 smaa。--no-ssao 关闭环境光遮蔽。
  --gpu-timing   限制单帧在途，校准场景 GPU 用时（不含编译和 HUD）；校准失败不报告 GPU 分位数并返回失败。
  --jsonl        输出逐帧 JSON 行。森林场景始终输出 JSON 行摘要。";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    Edit,
    Physics,
    Forest { trees: usize, compare_lod: bool },
}

pub struct Options {
    pub case: Case,
    pub plan: Plan,
    pub width: u32,
    pub height: u32,
    pub rounds: usize,
    pub aa: AntiAliasing,
    pub ssao: bool,
    pub gpu: bool,
    pub jsonl: bool,
}

impl Options {
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let (mut width, mut height, mut rounds) = (2560, 1440, 3);
        let mut aa = AntiAliasing::default();
        let mut ssao = true;
        let mut gpu = false;
        let mut jsonl = false;
        let mut case = Case::Edit;
        let mut compare_lod = false;
        let mut seen = std::collections::HashSet::new();
        while let Some(arg) = args.next() {
            let key = match arg.as_str() {
                "edit" | "physics" | "forest" | "--forest" => "scenario",
                other => other,
            };
            if !seen.insert(key.to_owned()) {
                return Err(format!("重复参数或场景：{arg}").into());
            }
            let mut value = || args.next().ok_or_else(|| format!("{arg} 缺少参数值"));
            match arg.as_str() {
                "edit" => (),
                "physics" => case = Case::Physics,
                "forest" | "--forest" => {
                    let n = value()?.parse()?;
                    if !(1..=100_000).contains(&n) {
                        return Err("森林规模须为 1..=100000".into());
                    }
                    case = Case::Forest {
                        trees: n,
                        compare_lod: false,
                    };
                }
                "--rounds" => rounds = value()?.parse()?,
                "--size" => {
                    let size = value()?;
                    let (w, h) = size.split_once('x').ok_or("分辨率格式应为 WxH")?;
                    width = w.parse()?;
                    height = h.parse()?;
                }
                "--aa" => aa = value()?.parse()?,
                "--no-ssao" => ssao = false,
                "--gpu-timing" => gpu = true,
                "--lod-compare" => compare_lod = true,
                "--jsonl" => jsonl = true,
                "--help" | "-h" => return Ok(None),
                _ => return Err(format!("未知参数：{arg}\n{HELP}").into()),
            }
        }
        if !(1..=100).contains(&rounds) || width == 0 || height == 0 {
            return Err("轮数须为 1..=100，宽高须为正数".into());
        }
        let (case, plan) = match case {
            Case::Forest { trees, .. } => (
                Case::Forest { trees, compare_lod },
                Plan::new(forest::WARMUP, rounds, forest::SAMPLES, Mode::Latency, gpu)?,
            ),
            _ if compare_lod => return Err("--lod-compare 需要 forest N".into()),
            Case::Physics => (
                case,
                Plan::new(physics::WARMUP, 1, physics::ROUND, Mode::Throughput, gpu)?,
            ),
            Case::Edit => (
                Case::Edit,
                Plan::new(edit::WARMUP, rounds, edit::ROUND, Mode::Throughput, gpu)?,
            ),
        };
        Ok(Some(Self {
            case,
            plan,
            width,
            height,
            rounds,
            aa,
            ssao,
            gpu,
            jsonl,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &str) -> Result<Option<Options>> {
        Options::parse(args.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn options_reject_invalid_workloads_instead_of_truncating_them() {
        for args in [
            "--rounds 0",
            "--size 0x480",
            "--size 1",
            "--aa none",
            "--aa",
            "--no-ssao --no-ssao",
            "--rounds 100 --gpu-timing",
            "--forest 0",
            "--forest 100001",
            "--lod-compare",
            "--forest 1 --lod-compare --lod-compare",
            "forest 3 --forest 1",
            "edit forest 10",
            "physics edit",
            "physics --forest 10",
            "physics physics",
            "physics --lod-compare",
            "physics --rounds 101",
            "forest",
            "edit edit",
            "unknown",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
        let options =
            parse("edit --size 641x359 --rounds 1 --aa fxaa --no-ssao --jsonl --gpu-timing")
                .unwrap()
                .unwrap();
        assert_eq!(
            (options.width, options.height, options.rounds),
            (641, 359, 1)
        );
        assert_eq!(options.aa, AntiAliasing::Fxaa);
        assert!(options.gpu && options.jsonl && !options.ssao);
        assert_eq!(options.plan.max_in_flight(), 1);
    }

    #[test]
    fn physics_warms_each_deck_and_round_separately() {
        let opts = parse("physics --rounds 2 --jsonl --gpu-timing")
            .unwrap()
            .unwrap();
        assert_eq!(opts.case, Case::Physics);
        assert_eq!(opts.rounds, 2);
        assert!(opts.jsonl);
        assert_eq!(opts.plan.draws(), physics::WARMUP + physics::ROUND);
        assert_eq!(opts.plan.max_in_flight(), 1);
    }

    #[test]
    fn legacy_invocations_select_the_same_plans() {
        for args in ["", "edit"] {
            let opts = parse(args).unwrap().unwrap();
            assert_eq!(opts.case, Case::Edit);
            assert_eq!(opts.plan.max_in_flight(), 2);
            assert_eq!(opts.plan.draws(), 930);
        }
        for args in [
            "forest 100000 --lod-compare",
            "--forest 100000 --lod-compare",
        ] {
            let opts = parse(args).unwrap().unwrap();
            assert_eq!(
                opts.case,
                Case::Forest {
                    trees: 100000,
                    compare_lod: true
                }
            );
            assert_eq!(opts.plan.max_in_flight(), 1);
            assert_eq!(opts.plan.draws(), 40);
        }
    }
}

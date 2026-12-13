use std::{fs, ops::Range, path::Path};

const W: usize = 2560;
const H: usize = 1440;
const STABLE: u8 = 18;
const CHANGED: u8 = 28;
const TICKS: [u32; 4] = [115, 144, 185, 240];
const FILES: [&str; 4] = [
    "tick_115_wall_intact.ppm",
    "tick_144_hole_open.ppm",
    "tick_185_hole_expanded.ppm",
    "tick_240_wall_repaired.ppm",
];
const PPM_HEADER: &[u8] = b"P6\n# RGB8 sRGB (before OS color management)\n2560 1440\n255\n";

type Rgb = [u8; 3];

// 只接受采集器受控的 P6 头。最后一行之后全是像素，不再跳过空白或注释。
fn ppm_rgb(bytes: &[u8]) -> Option<&[u8]> {
    bytes
        .strip_prefix(PPM_HEADER)
        .filter(|rgb| rgb.len() == W * H * 3)
}

fn rgb_delta(a: Rgb, b: Rgb) -> u8 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(y))
        .max()
        .unwrap()
}

fn verify_pixels(sample: impl Fn(usize, usize) -> [Rgb; 4]) -> Result<(), String> {
    // 独立针孔投影。体素长 1/8m；眼位 (1.625, 0, 1.75)，朝 +X，+Z 向上。
    // y=[-8,8)、z=[6,22) 及其中央 8×8 均绕光轴对称，故只需半径。
    // x=31、32 两格必须都挖穿：洞的安全区取远面；保留区避开近面洞缘。
    let focal = H as f64 / (2.0 * 35.0_f64.to_radians().tan());
    let project = |cells: usize, x: f64| focal * (cells as f64 / 8.0) / (x / 8.0 - 1.625);
    let inside = |cells| (project(cells, 33.0) - 3.0).floor() as usize;
    let outside = |cells| (project(cells, 31.0) + 3.0).ceil() as usize;
    let span = |mid: usize, half: usize| mid - half..mid + half;
    let sides = |mid: usize, lo: usize, hi: usize| [mid - hi..mid - lo, mid + lo..mid + hi];
    let bands = |mid| {
        let [left, right] = sides(mid, outside(4), inside(8));
        [left, span(mid, inside(4)), right]
    };

    // 材料 27 是浅蓝灰：检查宽松的色调范围，亮度不锁定为某次采集的值。
    let wall = sample(W / 2, H / 2)[0];
    let [r, g, b] = wall;
    if !(140..=220).contains(&r) || !(4..=17).contains(&g.saturating_sub(r)) || b < g || b - g > 7 {
        return Err(format!("tick 115：中央不是预期浅蓝灰墙面，RGB={wall:?}"));
    }

    let probe = |name: &str, x: Range<usize>, y: Range<usize>, opens: [bool; 2]| {
        let mut good = [0; 4];
        let total = x.len() * y.len();
        for py in y.clone() {
            for px in x.clone() {
                let [intact, opened, expanded, repaired] = sample(px, py);
                // 未编辑的周边不要求材料 27，只要求有可见的基准和稳定的颜色。
                if if opens[1] {
                    rgb_delta(intact, wall) > 12
                } else {
                    intact.into_iter().all(|v| v < 32)
                } {
                    continue;
                }
                good[0] += 1;
                // 稳定与明显变化设独立阈值：中间差值不作为任一状态的证据。
                for (i, (rgb, open)) in [opened, expanded, repaired]
                    .into_iter()
                    .zip([opens[0], opens[1], false])
                    .enumerate()
                {
                    let delta = rgb_delta(intact, rgb);
                    good[i + 1] += usize::from(if open {
                        delta >= CHANGED
                    } else {
                        delta <= STABLE
                    });
                }
            }
        }
        // 按独立区域限制稳定比例，容许挖穿后局部背景与原墙近色。
        let [small, large] = opens.map(|open| if open { 75 } else { 94 });
        let pct = good.map(|n| 100 * n / total);
        eprintln!("{name} x={x:?} y={y:?}；tick {TICKS:?} 命中率={pct:?}%");
        for ((tick, observed), required) in TICKS.into_iter().zip(pct).zip([97, small, large, 94]) {
            if observed < required {
                return Err(format!(
                    "tick {tick}：{name} x={x:?} y={y:?} 命中率 {observed}% < {required}%"
                ));
            }
        }
        Ok(())
    };

    for (j, y) in bands(H / 2).into_iter().enumerate() {
        for (i, x) in bands(W / 2).into_iter().enumerate() {
            let center = i == 1 && j == 1;
            probe(
                if center { "洞核" } else { "外环" },
                x,
                y.clone(),
                [center, true],
            )?;
        }
    }
    // 末格取近/远面交集，防止总体比例掩盖整行欠挖。
    // 洞外先验 x=30 的边框（径向 8..9 格），再验其投影之外、x=31 的舷墙。
    // 后两条带只取四边中段，避开角部护片以及径向第 10 格处的肋架。
    for (name, lo, hi, cross, opens) in [
        ("初洞末格", outside(3), inside(4), inside(4), [true, true]),
        ("扩洞末格", outside(7), inside(8), inside(8), [false, true]),
        (
            "未编辑边框",
            (project(8, 30.0) + 3.0).ceil() as usize,
            (project(9, 30.0) - 3.0).floor() as usize,
            inside(4),
            [false, false],
        ),
        (
            "未编辑舷墙",
            (project(9, 30.0) + 6.0).ceil() as usize,
            (project(10, 31.0) - 6.0).floor() as usize,
            inside(4),
            [false, false],
        ),
    ] {
        for x in sides(W / 2, lo, hi) {
            probe(name, x, span(H / 2, cross), opens)?;
        }
        for y in sides(H / 2, lo, hi) {
            probe(name, span(W / 2, cross), y, opens)?;
        }
    }
    // 仅统计原墙已发生明显变化的洞核像素。至少一个通道的 2%–98%
    // 区间须跨两档（每档 16 级），单色清屏或孤立亮点不能充当洞后内容。
    for frame in [1, 2] {
        let mut hist = [[0; 16]; 3];
        let mut n = 0;
        for y in span(H / 2, inside(4)).step_by(4) {
            for x in span(W / 2, inside(4)).step_by(4) {
                let rgb = sample(x, y);
                if rgb_delta(rgb[0], rgb[frame]) >= CHANGED {
                    n += 1;
                    for (channel, value) in hist.iter_mut().zip(rgb[frame]) {
                        channel[usize::from(value / 16)] += 1;
                    }
                }
            }
        }
        let tail = (n / 50_usize).max(1);
        if n == 0
            || !hist.iter().any(|channel| {
                let quantile = |rank| {
                    channel
                        .iter()
                        .scan(0, |sum, v| {
                            *sum += v;
                            Some(*sum)
                        })
                        .position(|sum| sum >= rank)
                        .unwrap()
                };
                quantile(n - tail + 1) >= quantile(tail) + 2
            })
        {
            return Err(format!("tick {}：洞核的显著变化区接近单色", TICKS[frame]));
        }
    }
    Ok(())
}

#[test]
#[ignore = "需显式指定真实 GPU 采集目录 GS0_CAPTURE_DIR"]
fn gs0_gpu_capture_pixels() {
    let dir = std::env::var_os("GS0_CAPTURE_DIR")
        .filter(|dir| !dir.is_empty())
        .expect("必须设置 GS0_CAPTURE_DIR 指向既有 GPU 采集目录");
    let files = FILES.map(|name| {
        let path = Path::new(&dir).join(name);
        let bytes =
            fs::read(&path).unwrap_or_else(|err| panic!("无法读取 {}：{err}", path.display()));
        (path, bytes)
    });
    let frames = files.each_ref().map(|(path, bytes)| {
        let rgb = ppm_rgb(bytes)
            .unwrap_or_else(|| panic!("{}：期望完整的 2560×1440 RGB8 sRGB P6 帧", path.display()));
        let (pixels, _) = rgb.as_chunks::<3>();
        assert!(
            pixels.iter().any(|p| p != &pixels[0]),
            "{}：整帧颜色恒定",
            path.display()
        );
        pixels
    });
    verify_pixels(|x, y| frames.map(|pixels| pixels[y * W + x]))
        .unwrap_or_else(|err| panic!("{err}"));
}

#[test]
fn p6_header_preserves_binary_rgb_without_gpu() {
    let mut bytes = PPM_HEADER.to_vec();
    let start = bytes.len();
    bytes.resize(start + W * H * 3, 0);
    bytes[start..start + 3].copy_from_slice(b" \n#");
    assert_eq!(&ppm_rgb(&bytes).unwrap()[..3], b" \n#");
    bytes.pop();
    assert!(ppm_rgb(&bytes).is_none());
}

#[test]
fn pixel_oracle_accepts_and_rejects_synthetic_stages_without_gpu() {
    const WALL: Rgb = [160, 169, 171];
    let radius = |x: usize, y: usize| x.abs_diff(W / 2).max(y.abs_diff(H / 2));
    let pattern = |small: usize, large: usize, restored: bool| {
        move |x: usize, y: usize| {
            let offset = radius(x, y);
            if offset > 460 {
                return [[90, 105, 118]; 4]; // 未编辑周边可以不是材料 27。
            }
            let background = match (x + 3 * y) % 11 {
                0 => WALL, // 约 9% 的洞后背景与墙同色。
                1..=5 => [221, 169, 57],
                _ => [57, 120, 194],
            };
            [
                WALL,
                if offset <= small {
                    background
                } else {
                    [169, 178, 180]
                },
                if offset <= large { background } else { WALL },
                if restored {
                    [152, 161, 163]
                } else {
                    background
                },
            ]
        }
    };
    assert!(verify_pixels(pattern(205, 411, true)).is_ok());
    for (small, large, restored, reason) in [
        (188, 411, true, "初洞末格"),
        (411, 411, true, "外环"),
        (205, 399, true, "扩洞末格"),
        (205, 411, false, "tick 240"),
    ] {
        let err = verify_pixels(pattern(small, large, restored)).unwrap_err();
        assert!(err.contains(reason), "期望由 {reason} 拒绝，实际：{err}");
    }
    let good = pattern(205, 411, true);
    let overcut = verify_pixels(|x, y| {
        let mut rgb = good(x, y);
        if radius(x, y) > 546 {
            rgb[2] = [22, 32, 44]; // 删掉 x=31 舷墙但保留其前的 x=30 边框。
        }
        rgb
    });
    assert!(overcut.unwrap_err().contains("tick 185：未编辑舷墙"));
    let cleared = verify_pixels(|x, y| {
        let mut rgb = good(x, y);
        if radius(x, y) <= 205 {
            rgb[1] = [0; 3];
        }
        rgb
    });
    assert!(
        cleared
            .unwrap_err()
            .contains("tick 144：洞核的显著变化区接近单色")
    );
    assert!(verify_pixels(|_, _| [[0; 3]; 4]).is_err());
    assert!(verify_pixels(|_, _| [WALL; 4]).is_err());
}

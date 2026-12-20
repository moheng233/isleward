use super::{PieceEncoding, PieceRecord, PieceTransform};

const MIN_SCALE: f64 = 1.0 / 16_384.0;
const MAX_SCALE: f64 = 65_504.0;
const SNORM_MAX: f64 = i16::MAX as f64;
const RGB_MAX: u32 = 1023;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CompactPiece {
    origin: [f32; 3],
    rotation_01: u32,
    rotation_2_scale_x: u32,
    scale_yz: u32,
    tint_rotation_index: u32,
    piece_count: u32,
}

const _: () = assert!(size_of::<CompactPiece>() == 32);

impl PieceRecord for CompactPiece {
    const ENCODING: PieceEncoding = PieceEncoding::Compact;

    fn pack(piece: &PieceTransform, piece_count: u32) -> Result<(Self, f64), &'static str> {
        let frame = piece.validated_frame()?;
        if !frame
            .scale
            .iter()
            .all(|s| (MIN_SCALE..=MAX_SCALE).contains(s))
        {
            return Err("compact axis length must be in [2^-14, 65504]; use Full for wider scales");
        }
        let [sx, sy, sz] = frame.scale.map(pack_scale);
        let (largest, q) = encode_rotation(frame.unit);
        let tint = piece
            .tint
            .map(|c| (f64::from(c) * f64::from(RGB_MAX)).round() as u32);
        let packed = Self {
            origin: piece.origin,
            rotation_01: word(q[0], q[1]),
            rotation_2_scale_x: word(q[2], sx),
            scale_yz: word(sy, sz),
            tint_rotation_index: tint[0]
                | (tint[1] << 10)
                | (tint[2] << 20)
                | ((largest as u32) << 30),
            piece_count,
        };

        let scale = [sx, sy, sz].map(unpack_scale);
        let decoded = rotation_basis(decode_rotation(largest, q));
        let error = (0..3)
            .map(|row| {
                (0..3)
                    .map(|col| {
                        let s = scale[col];
                        let delta = f64::from(piece.axes[col][row]) - decoded[col][row] * s;
                        // The omitted component is >= 0.49, keeping sqrt well-conditioned.
                        // Allow 64 f32 epsilons per scale for the WGSL decode and column multiply.
                        delta.abs() + 64.0 * f64::from(f32::EPSILON) * s
                    })
                    .sum::<f64>()
            })
            .fold(0.0_f64, f64::max);
        Ok((packed, error))
    }
}

fn word(a: u16, b: u16) -> u32 {
    u32::from(a) | (u32::from(b) << 16)
}

fn pack_scale(value: f64) -> u16 {
    let bits = value.to_bits();
    let significand_and_exponent = (bits >> 42) - ((1023 - 15) << 10);
    let remainder = bits & ((1 << 42) - 1);
    let tie = 1 << 41;
    (significand_and_exponent
        + u64::from(remainder > tie || (remainder == tie && significand_and_exponent & 1 != 0)))
        as u16
}

fn unpack_scale(bits: u16) -> f64 {
    f64::from(f32::from_bits((u32::from(bits) + ((127 - 15) << 10)) << 13))
}

fn encode_rotation(basis: [[f64; 3]; 3]) -> (usize, [u16; 3]) {
    let [x, y, z] = [basis[0][0], basis[1][1], basis[2][2]];
    let diagonals = [
        1.0 + x - y - z,
        1.0 - x + y - z,
        1.0 - x - y + z,
        1.0 + x + y + z,
    ];
    let largest = (1..4).fold(0, |max, i| {
        if diagonals[i] > diagonals[max] {
            i
        } else {
            max
        }
    });
    let mut q = [0.0; 4];
    q[largest] = 0.5 * diagonals[largest].sqrt();
    let denom = 4.0 * q[largest];
    if largest == 3 {
        for (i, qi) in q[..3].iter_mut().enumerate() {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            *qi = (basis[j][k] - basis[k][j]) / denom;
        }
    } else {
        let i = largest;
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        q[j] = (basis[i][j] + basis[j][i]) / denom;
        q[k] = (basis[i][k] + basis[k][i]) / denom;
        q[3] = (basis[j][k] - basis[k][j]) / denom;
    }
    let factor = SNORM_MAX / q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let encoded = std::array::from_fn(|i| {
        let source = i + usize::from(i >= largest);
        (q[source] * factor).round() as i16 as u16
    });
    (largest, encoded)
}

fn decode_rotation(largest: usize, encoded: [u16; 3]) -> [f64; 4] {
    let rest = encoded.map(|v| f64::from(v as i16) / SNORM_MAX);
    let missing = (1.0 - super::dot(rest, rest)).sqrt();
    std::array::from_fn(|i| {
        if i == largest {
            missing
        } else {
            rest[i - usize::from(i > largest)]
        }
    })
}

fn rotation_basis([x, y, z, w]: [f64; 4]) -> [[f64; 3]; 3] {
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ],
        [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ],
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_is_binary16_with_round_to_nearest_even() {
        assert_eq!(pack_scale(MIN_SCALE), 0x0400);
        assert_eq!(pack_scale(MAX_SCALE), 0x7bff);
        assert_eq!(unpack_scale(0x3c00), 1.0);
        for bits in 0x0400..0x7bff {
            let a = unpack_scale(bits);
            let b = unpack_scale(bits + 1);
            let tie = (a + b) * 0.5;
            assert_eq!(pack_scale(a), bits);
            assert_eq!(pack_scale(tie.next_down()), bits);
            assert_eq!(pack_scale(tie.next_up()), bits + 1);
            assert_eq!(pack_scale(tie), bits + (bits & 1));
        }
    }

    #[test]
    fn preserves_layout_and_checks_compact_domain_without_saturating() {
        let mut piece = PieceTransform {
            origin: [1234.5679, -0.0, f32::MIN_POSITIVE],
            axes: [
                [MIN_SCALE as f32, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, MAX_SCALE as f32],
            ],
            tint: [0.0, 0.5, 1.0],
        };
        let (packed, _) = CompactPiece::pack(&piece, u32::MAX).unwrap();
        let words: &[u32] = bytemuck::cast_slice(std::slice::from_ref(&packed));
        assert_eq!(words[0..3], piece.origin.map(f32::to_bits));
        assert_eq!(
            words[3..],
            [0, 0x0400_0000, 0x7bff_3c00, 0xfff8_0000, u32::MAX]
        );
        let legal = piece.axes;
        for length in [
            0.0,
            (MIN_SCALE as f32).next_down(),
            (MAX_SCALE as f32).next_up(),
            f32::NAN,
            f32::INFINITY,
        ] {
            piece.axes[0][0] = length;
            assert!(CompactPiece::pack(&piece, 1).is_err());
        }
        piece.axes = legal;
        for axes in [
            [[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            [[1.0, 0.0, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 3.0]],
        ] {
            assert!(CompactPiece::pack(&PieceTransform { axes, ..piece }, 1).is_err());
        }
        assert!(
            CompactPiece::pack(
                &PieceTransform {
                    tint: [f32::NAN; 3],
                    ..piece
                },
                1
            )
            .is_err()
        );
        assert!(
            CompactPiece::pack(
                &PieceTransform {
                    origin: [f32::NAN; 3],
                    ..piece
                },
                1
            )
            .is_err()
        );
    }

    fn shader_frame(packed: CompactPiece) -> ([[f32; 3]; 3], [f32; 3]) {
        let [a, b, c] = [
            packed.rotation_01,
            packed.rotation_2_scale_x,
            packed.scale_yz,
        ];
        let r = [a, a >> 16, b].map(|v| f32::from(v as i16) / i16::MAX as f32);
        let largest = (packed.tint_rotation_index >> 30) as usize;
        let missing = (1.0 - r.iter().map(|v| v * v).sum::<f32>()).sqrt();
        let [x, y, z, w]: [f32; 4] = std::array::from_fn(|i| {
            if i == largest {
                missing
            } else {
                r[i - usize::from(i > largest)]
            }
        });
        let [dx, dy, dz] = [2.0 * x, 2.0 * y, 2.0 * z];
        let [xx, yy, zz] = [dx * x, dy * y, dz * z];
        let [xy, xz, yz] = [x * dy, x * dz, y * dz];
        let [wx, wy, wz] = [w * dx, w * dy, w * dz];
        let rotation = [
            [1.0 - (yy + zz), xy + wz, xz - wy],
            [xy - wz, 1.0 - (xx + zz), yz + wx],
            [xz + wy, yz - wx, 1.0 - (xx + yy)],
        ];
        (
            rotation,
            [b >> 16, c, c >> 16].map(|v| unpack_scale(v as u16) as f32),
        )
    }

    #[test]
    fn compact_displacement_and_rgb_error_stay_inside_budget() {
        let mut seed = 0x7ed5_5d16_6b35_f922_u64;
        let mut unit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            f64::from((seed >> 32) as u32) / f64::from(u32::MAX)
        };
        let mut largest_seen = 0;
        let mut max_relative_displacement = 0.0_f64;
        let mut max_rgb_error = 0.0_f64;
        for _ in 0..4096 {
            let q = [(); 4].map(|_| unit() * 2.0 - 1.0);
            let len = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            let scales = [(); 3].map(|_| 2.0_f64.powf(29.0 * unit() - 14.0));
            let rotation = rotation_basis(q.map(|v| v / len));
            let piece = PieceTransform {
                origin: [(); 3].map(|_| (4000.0 * unit() - 2000.0) as f32),
                axes: std::array::from_fn(|i| rotation[i].map(|v| (v * scales[i]) as f32)),
                tint: [(); 3].map(|_| unit() as f32),
            };
            let (packed, bound) = CompactPiece::pack(&piece, 7).unwrap();
            assert_eq!(packed.origin, piece.origin);
            largest_seen |= 1 << (packed.tint_rotation_index >> 30);
            let (r, s) = shader_frame(packed);
            let decoded: [[f32; 3]; 3] = std::array::from_fn(|i| r[i].map(|v| v * s[i]));
            for corner in 0..8 {
                let xyz = [0, 1, 2].map(|i| if corner & (1 << i) == 0 { -1.0 } else { 1.0 });
                for row in 0..3 {
                    let delta = (0..3)
                        .map(|i| {
                            xyz[i] * (f64::from(decoded[i][row]) - f64::from(piece.axes[i][row]))
                        })
                        .sum::<f64>()
                        .abs();
                    assert!(delta <= bound, "{delta} > {bound}");
                    max_relative_displacement =
                        max_relative_displacement.max(delta / scales.iter().sum::<f64>());
                }
            }
            assert!(bound <= 0.0007 * scales.iter().sum::<f64>());
            for (i, c) in piece.tint.into_iter().enumerate() {
                let rgb =
                    ((packed.tint_rotation_index >> (10 * i)) & RGB_MAX) as f32 / RGB_MAX as f32;
                max_rgb_error = max_rgb_error.max((f64::from(c) - f64::from(rgb)).abs());
            }
        }
        assert_eq!(largest_seen, 0b1111);
        assert!(max_rgb_error <= 0.5 / f64::from(RGB_MAX) + f64::from(f32::EPSILON));
        eprintln!(
            "worst corner delta / sum of scales: {max_relative_displacement:e}; max RGB error: {max_rgb_error:e}"
        );
    }

    #[test]
    fn compact_cofactor_normal_is_perpendicular_after_nonuniform_scaling() {
        fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            std::array::from_fn(|i| {
                a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]
            })
        }
        fn transform(cols: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
            std::array::from_fn(|row| (0..3).map(|col| cols[col][row] * v[col]).sum())
        }
        let rotation = rotation_basis([0.5; 4]);
        let scales = [0.5, 4.5, 17.0];
        let piece = PieceTransform {
            origin: [0.0; 3],
            axes: std::array::from_fn(|i| rotation[i].map(|v| (v * scales[i]) as f32)),
            tint: [1.0; 3],
        };
        let (packed, _) = CompactPiece::pack(&piece, 1).unwrap();
        let (r, s) = shader_frame(packed);
        let r = r.map(|c| c.map(f64::from));
        let s = s.map(f64::from);
        let basis = std::array::from_fn(|i| r[i].map(|v| v * s[i]));
        let cofactor =
            std::array::from_fn(|i| cross(r[(i + 1) % 3], r[(i + 2) % 3]).map(|v| v / s[i]));
        let t = [1.0, 0.0, 2.0];
        let u = [0.0, 1.0, 3.0];
        let normal = transform(cofactor, cross(t, u));
        let t = transform(basis, t);
        let u = transform(basis, u);
        assert!(super::super::dot(normal, t).abs() < 1e-12);
        assert!(super::super::dot(normal, u).abs() < 1e-12);
        assert!(super::super::dot(normal, cross(t, u)) > 0.0);
    }
}

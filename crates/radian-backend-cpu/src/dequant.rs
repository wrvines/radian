use radian_core::{RadianError, Result};
use radian_formats::GgmlType;

/// Convert an IEEE-754 binary16 (FP16) bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half-precision value.
        let mut m = mant;
        let mut e = 127_u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xff << 23) | (mant << 13));
    }

    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (mant << 13))
}

/// Convert a `bfloat16` bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn read_le_u16(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

#[inline]
fn read_le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn read_le_f32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Compute exact row byte stride for `cols` elements of `ggml_type`.
pub fn row_bytes(ggml_type: GgmlType, cols: usize) -> Result<usize> {
    let bytes = ggml_type.storage_bytes(cols as u64).ok_or_else(|| {
        RadianError::InvalidShape(format!(
            "cannot compute row byte stride for {cols} x {ggml_type}"
        ))
    })?;
    usize::try_from(bytes).map_err(|_| RadianError::InvalidShape("row byte stride overflow".into()))
}

/// Dequantize a single row of `cols` elements from GGML storage into `out`.
pub fn dequantize_row(raw: &[u8], ggml_type: GgmlType, cols: usize, out: &mut [f32]) -> Result<()> {
    if out.len() != cols {
        return Err(RadianError::InvalidShape(format!(
            "dequant output len {} != cols {cols}",
            out.len()
        )));
    }
    let expected = row_bytes(ggml_type, cols)?;
    if raw.len() < expected {
        return Err(RadianError::InvalidShape(format!(
            "dequant input len {} < expected {expected}",
            raw.len()
        )));
    }

    match ggml_type {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = read_le_f32(chunk);
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_to_f32(read_le_u16(chunk));
            }
        }
        GgmlType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(read_le_u16(chunk));
            }
        }
        GgmlType::Q4_0 => dequant_q4_0(raw, out),
        GgmlType::Q5_0 => dequant_q5_0(raw, out),
        GgmlType::Q8_0 => dequant_q8_0(raw, out),
        GgmlType::Q4K => dequant_q4_k(raw, out),
        GgmlType::Q5K => dequant_q5_k(raw, out),
        GgmlType::Q6K => dequant_q6_k(raw, out),
        other => {
            return Err(RadianError::UnsupportedArch(format!(
                "CPU dequantizer not yet implemented for {other}"
            )));
        }
    }
    Ok(())
}

/// Compute dot product between one quantized weight row and an FP32 input vector `x`.
pub fn dot_row_f32(raw: &[u8], ggml_type: GgmlType, x: &[f32]) -> Result<f32> {
    let cols = x.len();
    let expected = row_bytes(ggml_type, cols)?;
    if raw.len() < expected {
        return Err(RadianError::InvalidShape(format!(
            "dot_row_f32 input len {} < expected {expected}",
            raw.len()
        )));
    }

    let sum = match ggml_type {
        GgmlType::F32 => raw
            .chunks_exact(4)
            .zip(x.iter())
            .fold(0.0_f32, |acc, (b, &xv)| acc + read_le_f32(b) * xv),
        GgmlType::F16 => raw
            .chunks_exact(2)
            .zip(x.iter())
            .fold(0.0_f32, |acc, (b, &xv)| {
                acc + f16_to_f32(read_le_u16(b)) * xv
            }),
        GgmlType::BF16 => raw
            .chunks_exact(2)
            .zip(x.iter())
            .fold(0.0_f32, |acc, (b, &xv)| {
                acc + bf16_to_f32(read_le_u16(b)) * xv
            }),
        GgmlType::Q4_0 => dot_q4_0(raw, x),
        GgmlType::Q5_0 => dot_q5_0(raw, x),
        GgmlType::Q8_0 => dot_q8_0(raw, x),
        GgmlType::Q4K => dot_q4_k(raw, x),
        GgmlType::Q5K => dot_q5_k(raw, x),
        GgmlType::Q6K => dot_q6_k(raw, x),
        other => {
            return Err(RadianError::UnsupportedArch(format!(
                "CPU dot product not yet implemented for {other}"
            )));
        }
    };
    Ok(sum)
}

fn dequant_q4_0(raw: &[u8], out: &mut [f32]) {
    for (blk, dst) in raw.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let qs = &blk[2..18];
        for j in 0..16 {
            let byte = qs[j];
            let lo = i32::from(byte & 0x0f) - 8;
            let hi = i32::from(byte >> 4) - 8;
            dst[j] = (lo as f32) * d;
            dst[j + 16] = (hi as f32) * d;
        }
    }
}

fn dot_q4_0(raw: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (blk, xb) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let qs = &blk[2..18];
        let mut acc = 0.0_f32;
        for j in 0..16 {
            let byte = qs[j];
            let lo = (i32::from(byte & 0x0f) - 8) as f32;
            let hi = (i32::from(byte >> 4) - 8) as f32;
            acc += lo * xb[j] + hi * xb[j + 16];
        }
        total += acc * d;
    }
    total
}

fn dequant_q5_0(raw: &[u8], out: &mut [f32]) {
    for (blk, dst) in raw.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let qh = read_le_u32(&blk[2..6]);
        let qs = &blk[6..22];
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let x0 = (i32::from(qs[j] & 0x0f) | xh0) - 16;
            let x1 = (i32::from(qs[j] >> 4) | xh1) - 16;
            dst[j] = (x0 as f32) * d;
            dst[j + 16] = (x1 as f32) * d;
        }
    }
}

fn dot_q5_0(raw: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (blk, xb) in raw.chunks_exact(22).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let qh = read_le_u32(&blk[2..6]);
        let qs = &blk[6..22];
        let mut acc = 0.0_f32;
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let x0 = ((i32::from(qs[j] & 0x0f) | xh0) - 16) as f32;
            let x1 = ((i32::from(qs[j] >> 4) | xh1) - 16) as f32;
            acc += x0 * xb[j] + x1 * xb[j + 16];
        }
        total += acc * d;
    }
    total
}

fn dequant_q8_0(raw: &[u8], out: &mut [f32]) {
    for (blk, dst) in raw.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        for (dst_val, &q) in dst.iter_mut().zip(&blk[2..34]) {
            *dst_val = f32::from(q as i8) * d;
        }
    }
}

fn dot_q8_0(raw: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (blk, xb) in raw.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let mut acc = 0.0_f32;
        for (&q, &xv) in blk[2..34].iter().zip(xb.iter()) {
            acc += f32::from(q as i8) * xv;
        }
        total += acc * d;
    }
    total
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

fn dequant_q4_k(raw: &[u8], out: &mut [f32]) {
    for (blk, dst) in raw.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);

            let q_base = g * 32;
            let o_base = g * 64;
            for l in 0..32 {
                let byte = qs[q_base + l];
                dst[o_base + l] = d1 * f32::from(byte & 0x0f) - min1;
                dst[o_base + 32 + l] = d2 * f32::from(byte >> 4) - min2;
            }
        }
    }
}

fn dot_q4_k(raw: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (blk, xb) in raw.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);

            let q_base = g * 32;
            let x_base = g * 64;
            let mut sum_q1 = 0.0_f32;
            let mut sum_x1 = 0.0_f32;
            let mut sum_q2 = 0.0_f32;
            let mut sum_x2 = 0.0_f32;
            for l in 0..32 {
                let byte = qs[q_base + l];
                let x1 = xb[x_base + l];
                let x2 = xb[x_base + 32 + l];
                sum_q1 += f32::from(byte & 0x0f) * x1;
                sum_x1 += x1;
                sum_q2 += f32::from(byte >> 4) * x2;
                sum_x2 += x2;
            }
            total += d1 * sum_q1 - min1 * sum_x1 + d2 * sum_q2 - min2 * sum_x2;
        }
    }
    total
}

fn dequant_q5_k(raw: &[u8], out: &mut [f32]) {
    for (blk, dst) in raw.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut u1 = 1_u8;
        let mut u2 = 2_u8;
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);

            let q_base = g * 32;
            let o_base = g * 64;
            for l in 0..32 {
                let ql = qs[q_base + l];
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[o_base + l] = d1 * f32::from((ql & 0x0f) + h1) - min1;
                dst[o_base + 32 + l] = d2 * f32::from((ql >> 4) + h2) - min2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn dot_q5_k(raw: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (blk, xb) in raw.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(read_le_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_le_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut u1 = 1_u8;
        let mut u2 = 2_u8;
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);

            let q_base = g * 32;
            let x_base = g * 64;
            let mut sum_q1 = 0.0_f32;
            let mut sum_x1 = 0.0_f32;
            let mut sum_q2 = 0.0_f32;
            let mut sum_x2 = 0.0_f32;
            for l in 0..32 {
                let ql = qs[q_base + l];
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                let x1 = xb[x_base + l];
                let x2 = xb[x_base + 32 + l];
                sum_q1 += f32::from((ql & 0x0f) + h1) * x1;
                sum_x1 += x1;
                sum_q2 += f32::from((ql >> 4) + h2) * x2;
                sum_x2 += x2;
            }
            total += d1 * sum_q1 - min1 * sum_x1 + d2 * sum_q2 - min2 * sum_x2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    total
}

fn dequant_q6_k(raw: &[u8], out: &mut [f32]) {
    for (blk, dst) in raw.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(read_le_u16(&blk[208..210]));

        for half in 0..2 {
            let ql_base = half * 64;
            let qh_base = half * 32;
            let sc_base = half * 8;
            let y_base = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let q1 = (i32::from(ql[ql_base + l] & 0x0f)
                    | (i32::from(qh[qh_base + l] & 0x03) << 4))
                    - 32;
                let q2 = (i32::from(ql[ql_base + l + 32] & 0x0f)
                    | (i32::from((qh[qh_base + l] >> 2) & 0x03) << 4))
                    - 32;
                let q3 = (i32::from(ql[ql_base + l] >> 4)
                    | (i32::from((qh[qh_base + l] >> 4) & 0x03) << 4))
                    - 32;
                let q4 = (i32::from(ql[ql_base + l + 32] >> 4)
                    | (i32::from((qh[qh_base + l] >> 6) & 0x03) << 4))
                    - 32;

                dst[y_base + l] = d * f32::from(scales[sc_base + is] as i8) * (q1 as f32);
                dst[y_base + l + 32] = d * f32::from(scales[sc_base + is + 2] as i8) * (q2 as f32);
                dst[y_base + l + 64] = d * f32::from(scales[sc_base + is + 4] as i8) * (q3 as f32);
                dst[y_base + l + 96] = d * f32::from(scales[sc_base + is + 6] as i8) * (q4 as f32);
            }
        }
    }
}

fn dot_q6_k(raw: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (blk, xb) in raw.chunks_exact(210).zip(x.chunks_exact(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(read_le_u16(&blk[208..210]));

        let mut blk_sum = 0.0_f32;
        for half in 0..2 {
            let ql_base = half * 64;
            let qh_base = half * 32;
            let sc_base = half * 8;
            let x_base = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let q1 = (i32::from(ql[ql_base + l] & 0x0f)
                    | (i32::from(qh[qh_base + l] & 0x03) << 4))
                    - 32;
                let q2 = (i32::from(ql[ql_base + l + 32] & 0x0f)
                    | (i32::from((qh[qh_base + l] >> 2) & 0x03) << 4))
                    - 32;
                let q3 = (i32::from(ql[ql_base + l] >> 4)
                    | (i32::from((qh[qh_base + l] >> 4) & 0x03) << 4))
                    - 32;
                let q4 = (i32::from(ql[ql_base + l + 32] >> 4)
                    | (i32::from((qh[qh_base + l] >> 6) & 0x03) << 4))
                    - 32;

                blk_sum += f32::from(scales[sc_base + is] as i8) * (q1 as f32) * xb[x_base + l];
                blk_sum +=
                    f32::from(scales[sc_base + is + 2] as i8) * (q2 as f32) * xb[x_base + l + 32];
                blk_sum +=
                    f32::from(scales[sc_base + is + 4] as i8) * (q3 as f32) * xb[x_base + l + 64];
                blk_sum +=
                    f32::from(scales[sc_base + is + 6] as i8) * (q4 as f32) * xb[x_base + l + 96];
            }
        }
        total += d * blk_sum;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_f16_and_bf16_exact_values() {
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xbc00) + 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert_eq!(f16_to_f32(0x0000), 0.0);

        assert!((bf16_to_f32(0x3f80) - 1.0).abs() < 1e-6);
        assert!((bf16_to_f32(0xc000) + 2.0).abs() < 1e-6);
    }

    #[test]
    fn dot_matches_dequant_across_quant_formats() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.013 - 1.2).sin()).collect();

        for (ty, blk_bytes) in [
            (GgmlType::Q4_0, 18 * 8),
            (GgmlType::Q5_0, 22 * 8),
            (GgmlType::Q8_0, 34 * 8),
            (GgmlType::Q4K, 144),
            (GgmlType::Q5K, 176),
            (GgmlType::Q6K, 210),
        ] {
            let mut raw = vec![0_u8; blk_bytes];
            for (idx, b) in raw.iter_mut().enumerate() {
                *b = ((idx * 37 + 19) % 251) as u8;
            }
            // Place finite f16 scales (0x3800 = 0.5) at scale offsets so values stay bounded.
            match ty {
                GgmlType::Q4_0 => {
                    for c in raw.chunks_exact_mut(18) {
                        c[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
                    }
                }
                GgmlType::Q5_0 => {
                    for c in raw.chunks_exact_mut(22) {
                        c[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    for c in raw.chunks_exact_mut(34) {
                        c[0..2].copy_from_slice(&0x3400_u16.to_le_bytes());
                    }
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    raw[0..2].copy_from_slice(&0x3400_u16.to_le_bytes());
                    raw[2..4].copy_from_slice(&0x3000_u16.to_le_bytes());
                }
                GgmlType::Q6K => {
                    raw[208..210].copy_from_slice(&0x3400_u16.to_le_bytes());
                }
                _ => {}
            }

            let mut deq = vec![0.0_f32; 256];
            dequantize_row(&raw, ty, 256, &mut deq).unwrap();
            let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let fused_dot = dot_row_f32(&raw, ty, &x).unwrap();
            let tol = 1e-4 * ref_dot.abs().max(1.0);
            assert!(
                (ref_dot - fused_dot).abs() <= tol,
                "mismatch for {ty}: ref={ref_dot} fused={fused_dot} tol={tol}"
            );
        }
    }
}

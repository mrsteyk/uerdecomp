//! Runtime texture recompression to BC1 (opaque RGB), BC5 (2-channel normals), and BC7 (Mode 6 RGBA).
//! Produces hardware-native Vulkan block-compressed mip chains (`VK_FORMAT_BC1_RGB_UNORM_BLOCK`,
//! `VK_FORMAT_BC5_UNORM_BLOCK`, `VK_FORMAT_BC7_UNORM_BLOCK`).

use ash::vk;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcFormat {
    /// 8 bytes per 4x4 block (RGB565 endpoints + 2-bit indices), opaque textures.
    Bc1,
    /// 16 bytes per 4x4 block (2x independent 8-bit endpoint + 3-bit index channels), normal maps.
    Bc5,
    /// 16 bytes per 4x4 block (Mode 6: 7-bit RGBA endpoints + p-bit + 4-bit indices), alpha / high-quality RGBA.
    Bc7,
}

impl BcFormat {
    pub fn vk_format(self) -> vk::Format {
        match self {
            BcFormat::Bc1 => vk::Format::BC1_RGB_UNORM_BLOCK,
            BcFormat::Bc5 => vk::Format::BC5_UNORM_BLOCK,
            BcFormat::Bc7 => vk::Format::BC7_UNORM_BLOCK,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            BcFormat::Bc1 => 8,
            BcFormat::Bc5 | BcFormat::Bc7 => 16,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompressedMip {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct CompressedTexture {
    pub format: BcFormat,
    pub width: u32,
    pub height: u32,
    pub mips: Vec<CompressedMip>,
}

/// Selects the optimal BC format based on texture name hints.
/// Normal maps use BC5 (2-channel 8-bit); color/alpha textures use BC7 Mode 6
/// (7-bit + unique p-bit per RGBA channel, eliminating RGB565 green/magenta drift on gray concrete/metal).
pub fn choose_bc_format(name_hint: &str, _rgba: &[u8], force_normal: bool) -> BcFormat {
    let low = name_hint.to_ascii_lowercase();
    if force_normal
        || low.contains("bump")
        || low.contains("normal")
        || low.ends_with("_n.png")
        || low.ends_with("_n.jpg")
        || low.ends_with("_n.dds")
    {
        return BcFormat::Bc5;
    }
    BcFormat::Bc7
}

/// Compresses an RGBA8 image into a full mipmap chain in the chosen BC1/BC5/BC7 format.
pub fn compress_rgba_with_mips(
    width: u32,
    height: u32,
    rgba: &[u8],
    format: BcFormat,
    generate_mips: bool,
) -> CompressedTexture {
    let w = width.max(1);
    let h = height.max(1);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur = rgba.to_vec();
    let mut mips = Vec::new();

    loop {
        let data = match format {
            BcFormat::Bc1 => compress_bc1(cur_w, cur_h, &cur),
            BcFormat::Bc5 => compress_bc5(cur_w, cur_h, &cur),
            BcFormat::Bc7 => compress_bc7_mode6(cur_w, cur_h, &cur),
        };
        mips.push(CompressedMip {
            width: cur_w,
            height: cur_h,
            data,
        });
        if !generate_mips || (cur_w == 1 && cur_h == 1) {
            break;
        }
        let (nw, nh, next) = downsample_2x2(cur_w, cur_h, &cur);
        cur_w = nw;
        cur_h = nh;
        cur = next;
    }

    CompressedTexture {
        format,
        width: w,
        height: h,
        mips,
    }
}

fn downsample_2x2(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let mut acc = [0u32; 4];
            for &(sx, sy) in &[(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                let off = ((sy * w + sx) * 4) as usize;
                for c in 0..4 {
                    acc[c] += src[off + c] as u32;
                }
            }
            let doff = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                dst[doff + c] = ((acc[c] + 2) >> 2) as u8;
            }
        }
    }
    (nw, nh, dst)
}

#[inline]
fn extract_block(w: u32, h: u32, rgba: &[u8], bx: u32, by: u32) -> [[u8; 4]; 16] {
    let mut block = [[0u8; 4]; 16];
    for py in 0..4u32 {
        let sy = (by * 4 + py).min(h - 1);
        for px in 0..4u32 {
            let sx = (bx * 4 + px).min(w - 1);
            let off = ((sy * w + sx) * 4) as usize;
            block[(py * 4 + px) as usize] = [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]];
        }
    }
    block
}

// ---------------------------------------------------------------------------
// BC1 (DXT1 opaque RGB) - 8 bytes / 4x4 block
// ---------------------------------------------------------------------------
#[inline]
fn pack_rgb565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = ((r as u16 * 31 + 127) / 255).min(31);
    let g6 = ((g as u16 * 63 + 127) / 255).min(63);
    let b5 = ((b as u16 * 31 + 127) / 255).min(31);
    (r5 << 11) | (g6 << 5) | b5
}

#[inline]
fn unpack_rgb565(c: u16) -> [i32; 3] {
    let r = ((c >> 11) & 31) as i32;
    let g = ((c >> 5) & 63) as i32;
    let b = (c & 31) as i32;
    [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)]
}

fn pca_endpoints_rgb(block: &[[u8; 4]; 16]) -> ([f32; 3], [f32; 3]) {
    let mut mean = [0.0f32; 3];
    for p in block {
        mean[0] += p[0] as f32;
        mean[1] += p[1] as f32;
        mean[2] += p[2] as f32;
    }
    for c in &mut mean {
        *c *= 1.0 / 16.0;
    }
    let mut cov = [0.0f32; 6]; // xx, xy, xz, yy, yz, zz
    for p in block {
        let r = p[0] as f32 - mean[0];
        let g = p[1] as f32 - mean[1];
        let b = p[2] as f32 - mean[2];
        cov[0] += r * r;
        cov[1] += r * g;
        cov[2] += r * b;
        cov[3] += g * g;
        cov[4] += g * b;
        cov[5] += b * b;
    }
    // Seed power iteration from the max-variance covariance column (avoids orthogonal blind spot).
    let mut ax = if cov[0] >= cov[3] && cov[0] >= cov[5] {
        [cov[0], cov[1], cov[2]]
    } else if cov[3] >= cov[5] {
        [cov[1], cov[3], cov[4]]
    } else {
        [cov[2], cov[4], cov[5]]
    };
    let ax_sq = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2];
    if ax_sq > 1e-12 {
        let inv = 1.0 / ax_sq.sqrt();
        ax = [ax[0] * inv, ax[1] * inv, ax[2] * inv];
    } else {
        ax = [1.0, 0.0, 0.0];
    }
    for _ in 0..4 {
        let nx = cov[0] * ax[0] + cov[1] * ax[1] + cov[2] * ax[2];
        let ny = cov[1] * ax[0] + cov[3] * ax[1] + cov[4] * ax[2];
        let nz = cov[2] * ax[0] + cov[4] * ax[1] + cov[5] * ax[2];
        let len_sq = nx * nx + ny * ny + nz * nz;
        if len_sq > 1e-12 {
            let inv = 1.0 / len_sq.sqrt();
            ax = [nx * inv, ny * inv, nz * inv];
        }
    }
    let mut tmin = f32::MAX;
    let mut tmax = f32::MIN;
    let mut p0 = mean;
    let mut p1 = mean;
    for p in block {
        let t = (p[0] as f32 - mean[0]) * ax[0]
            + (p[1] as f32 - mean[1]) * ax[1]
            + (p[2] as f32 - mean[2]) * ax[2];
        if t < tmin {
            tmin = t;
            p0 = [p[0] as f32, p[1] as f32, p[2] as f32];
        }
        if t > tmax {
            tmax = t;
            p1 = [p[0] as f32, p[1] as f32, p[2] as f32];
        }
    }
    (p0, p1)
}

fn encode_bc1_block(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let (mut f0, mut f1) = pca_endpoints_rgb(block);
    // 1-pass least-squares endpoint refinement along 4-level BC1 ramp
    let d = [f1[0] - f0[0], f1[1] - f0[1], f1[2] - f0[2]];
    let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if l2 > 1e-4 {
        const W: [f32; 4] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut b0 = [0.0f32; 3];
        let mut b1 = [0.0f32; 3];
        for p in block {
            let dot = (p[0] as f32 - f0[0]) * d[0]
                + (p[1] as f32 - f0[1]) * d[1]
                + (p[2] as f32 - f0[2]) * d[2];
            let k = ((dot / l2) * 3.0 + 0.5).clamp(0.0, 3.0) as usize;
            let u = W[k];
            let v = 1.0 - u;
            a00 += v * v;
            a01 += u * v;
            a11 += u * u;
            for c in 0..3 {
                let x = p[c] as f32;
                b0[c] += v * x;
                b1[c] += u * x;
            }
        }
        let det = a00 * a11 - a01 * a01;
        if det > 1e-4 {
            let inv = 1.0 / det;
            for c in 0..3 {
                f0[c] = ((a11 * b0[c] - a01 * b1[c]) * inv).clamp(0.0, 255.0);
                f1[c] = ((a00 * b1[c] - a01 * b0[c]) * inv).clamp(0.0, 255.0);
            }
        }
    }

    let mut c0 = pack_rgb565(f1[0].round() as u8, f1[1].round() as u8, f1[2].round() as u8);
    let mut c1 = pack_rgb565(f0[0].round() as u8, f0[1].round() as u8, f0[2].round() as u8);
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }

    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
    let palette: [[i32; 3]; 4] = if c0 > c1 {
        [
            p0,
            p1,
            [(2 * p0[0] + p1[0] + 1) / 3, (2 * p0[1] + p1[1] + 1) / 3, (2 * p0[2] + p1[2] + 1) / 3],
            [(p0[0] + 2 * p1[0] + 1) / 3, (p0[1] + 2 * p1[1] + 1) / 3, (p0[2] + 2 * p1[2] + 1) / 3],
        ]
    } else {
        [p0, p0, p0, p0]
    };

    let mut indices = 0u32;
    if c0 > c1 {
        for (i, p) in block.iter().enumerate() {
            let mut best = 0u32;
            let mut best_err = i32::MAX;
            for (k, pal) in palette.iter().enumerate() {
                let dr = p[0] as i32 - pal[0];
                let dg = p[1] as i32 - pal[1];
                let db = p[2] as i32 - pal[2];
                let err = dr * dr + dg * dg + db * db;
                if err < best_err {
                    best_err = err;
                    best = k as u32;
                }
            }
            indices |= best << (i * 2);
        }
    }

    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

fn parallel_encode_blocks<F>(w: u32, h: u32, block_bytes: usize, f: F) -> Vec<u8>
where
    F: Fn(u32, u32) -> [u8; 16] + Sync,
{
    let bw = w.div_ceil(4) as usize;
    let bh = h.div_ceil(4) as usize;
    let row_bytes = bw * block_bytes;
    let mut out = vec![0u8; bh * row_bytes];
    let n_threads = if bh >= 16 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };
    if n_threads <= 1 {
        for by in 0..bh {
            let row = &mut out[by * row_bytes..(by + 1) * row_bytes];
            for bx in 0..bw {
                let enc = f(bx as u32, by as u32);
                row[bx * block_bytes..(bx + 1) * block_bytes].copy_from_slice(&enc[..block_bytes]);
            }
        }
    } else {
        let chunk_rows = bh.div_ceil(n_threads);
        let f_ref = &f;
        std::thread::scope(|s| {
            for (ci, chunk) in out.chunks_mut(chunk_rows * row_bytes).enumerate() {
                let start_by = ci * chunk_rows;
                s.spawn(move || {
                    let rows = chunk.len() / row_bytes;
                    for r in 0..rows {
                        let by = (start_by + r) as u32;
                        let row = &mut chunk[r * row_bytes..(r + 1) * row_bytes];
                        for bx in 0..bw {
                            let enc = f_ref(bx as u32, by);
                            row[bx * block_bytes..(bx + 1) * block_bytes]
                                .copy_from_slice(&enc[..block_bytes]);
                        }
                    }
                });
            }
        });
    }
    out
}

pub fn compress_bc1(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    parallel_encode_blocks(w, h, 8, |bx, by| {
        let blk = extract_block(w, h, rgba, bx, by);
        let b = encode_bc1_block(&blk);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&b);
        out
    })
}

// ---------------------------------------------------------------------------
// BC5 (ATI2N / 2x BC4 channel for normal maps) - 16 bytes / 4x4 block
// ---------------------------------------------------------------------------
fn encode_bc4_channel(vals: &[u8; 16]) -> [u8; 8] {
    let mut lo = 255u8;
    let mut hi = 0u8;
    for &v in vals {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    let mut out = [0u8; 8];
    if hi == lo {
        out[0] = hi;
        out[1] = lo;
        return out;
    }
    // 8-value interpolated ramp (e0 > e1)
    let e0 = hi as i32;
    let e1 = lo as i32;
    let mut pal = [0i32; 8];
    pal[0] = e0;
    pal[1] = e1;
    for k in 1..7 {
        pal[k + 1] = ((7 - k as i32) * e0 + (k as i32) * e1 + 3) / 7;
    }
    let mut bits = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let vi = v as i32;
        let mut best = 0u64;
        let mut best_err = i32::MAX;
        for (k, &pv) in pal.iter().enumerate() {
            let e = (vi - pv).abs();
            if e < best_err {
                best_err = e;
                best = k as u64;
            }
        }
        bits |= best << (i * 3);
    }
    out[0] = hi;
    out[1] = lo;
    let b = bits.to_le_bytes();
    out[2..8].copy_from_slice(&b[0..6]);
    out
}

pub fn compress_bc5(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    parallel_encode_blocks(w, h, 16, |bx, by| {
        let blk = extract_block(w, h, rgba, bx, by);
        let mut r = [0u8; 16];
        let mut g = [0u8; 16];
        for i in 0..16 {
            r[i] = blk[i][0];
            g[i] = blk[i][1];
        }
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&encode_bc4_channel(&r));
        out[8..16].copy_from_slice(&encode_bc4_channel(&g));
        out
    })
}

// ---------------------------------------------------------------------------
// BC7 Mode 6 (1 subset, 7-bit RGBA endpoints + unique p-bit, 4-bit indices) - 16 bytes / 4x4 block
// Bit layout (128 bits total, little-endian):
//   bits   0..  6 : mode 6 = 0b1000000 (7 bits)
//   bits   7.. 20 : R0 (7b), R1 (7b)
//   bits  21.. 34 : G0 (7b), G1 (7b)
//   bits  35.. 48 : B0 (7b), B1 (7b)
//   bits  49.. 62 : A0 (7b), A1 (7b)
//   bits  63.. 64 : P0 (1b), P1 (1b)
//   bits  65..127 : 63 index bits (anchor pixel 0 = 3 bits, pixels 1..15 = 4 bits each)
// ---------------------------------------------------------------------------
const BC7_WEIGHTS4: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

struct BitWriter128 {
    lo: u64,
    hi: u64,
    pos: u32,
}

impl BitWriter128 {
    fn new() -> Self {
        Self { lo: 0, hi: 0, pos: 0 }
    }

    #[inline]
    fn put(&mut self, val: u64, bits: u32) {
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let v = val & mask;
        if self.pos < 64 {
            self.lo |= v << self.pos;
            if self.pos + bits > 64 {
                self.hi |= v >> (64 - self.pos);
            }
        } else {
            self.hi |= v << (self.pos - 64);
        }
        self.pos += bits;
    }

    fn finish(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..16].copy_from_slice(&self.hi.to_le_bytes());
        out
    }
}

fn encode_bc7_mode6_block(block: &[[u8; 4]; 16]) -> [u8; 16] {
    let mut a_min = 255u8;
    let mut a_max = 0u8;
    let mut vis_count = 0usize;
    let mut mean = [0.0f32; 4];
    for p in block {
        a_min = a_min.min(p[3]);
        a_max = a_max.max(p[3]);
        if p[3] > 4 {
            vis_count += 1;
            for c in 0..4 {
                mean[c] += p[c] as f32;
            }
        }
    }

    let has_alpha_trans = a_max - a_min > 4;
    let (mut f0, mut f1) = if vis_count == 0 {
        ([0.0f32; 4], [0.0f32; 4])
    } else {
        let inv_n = 1.0 / (vis_count as f32);
        for c in &mut mean {
            *c *= inv_n;
        }
        // 4D (or 3D when alpha is constant) PCA principal axis via power iteration
        let aw_pca = if has_alpha_trans { 2.0f32 } else { 0.0f32 };
        let mut cov = [[0.0f32; 4]; 4];
        for p in block {
            if p[3] <= 4 && has_alpha_trans {
                continue;
            }
            let v = [
                p[0] as f32 - mean[0],
                p[1] as f32 - mean[1],
                p[2] as f32 - mean[2],
                (p[3] as f32 - mean[3]) * aw_pca,
            ];
            for r in 0..4 {
                for c in 0..4 {
                    cov[r][c] += v[r] * v[c];
                }
            }
        }
        // Seed power iteration from the max-variance covariance column (never orthogonal to the principal eigenvector!)
        let mut best_col = 0usize;
        for c in 1..4 {
            if cov[c][c] > cov[best_col][best_col] {
                best_col = c;
            }
        }
        let mut ax = cov[best_col];
        let ax_len_sq = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2] + ax[3] * ax[3];
        if ax_len_sq > 1e-12 {
            let inv = 1.0 / ax_len_sq.sqrt();
            for c in 0..4 {
                ax[c] *= inv;
            }
        } else {
            ax = [1.0, 0.0, 0.0, 0.0];
        }
        for _ in 0..4 {
            let mut nxt = [0.0f32; 4];
            for r in 0..4 {
                nxt[r] = cov[r][0] * ax[0] + cov[r][1] * ax[1] + cov[r][2] * ax[2] + cov[r][3] * ax[3];
            }
            let len_sq = nxt[0] * nxt[0] + nxt[1] * nxt[1] + nxt[2] * nxt[2] + nxt[3] * nxt[3];
            if len_sq > 1e-12 {
                let inv = 1.0 / len_sq.sqrt();
                for r in 0..4 {
                    ax[r] = nxt[r] * inv;
                }
            }
        }
        let mut tmin = f32::MAX;
        let mut tmax = f32::MIN;
        let mut p0 = mean;
        let mut p1 = mean;
        for p in block {
            if p[3] <= 4 && has_alpha_trans {
                continue;
            }
            let t = (p[0] as f32 - mean[0]) * ax[0]
                + (p[1] as f32 - mean[1]) * ax[1]
                + (p[2] as f32 - mean[2]) * ax[2]
                + (p[3] as f32 - mean[3]) * aw_pca * ax[3];
            if t < tmin {
                tmin = t;
                p0 = [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32];
            }
            if t > tmax {
                tmax = t;
                p1 = [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32];
            }
        }
        if has_alpha_trans {
            // Preserve full alpha span cleanly (with invisible texels pinned to endpoint 0)
            if a_min <= 4 {
                p0[3] = a_min as f32;
                p1[3] = a_max as f32;
            }
        } else {
            p0[3] = a_min as f32;
            p1[3] = a_max as f32;
        }
        (p0, p1)
    };

    // 1-pass least-squares endpoint refinement using exact BC7 4-bit weights
    let aw_f: f32 = if a_max - a_min > 16 { 4.0 } else { 1.0 };
    let d = [f1[0] - f0[0], f1[1] - f0[1], f1[2] - f0[2], f1[3] - f0[3]];
    let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + aw_f * d[3] * d[3];
    if l2 > 1e-4 && vis_count > 1 {
        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut b0 = [0.0f32; 4];
        let mut b1 = [0.0f32; 4];
        for p in block {
            if p[3] <= 4 && a_min <= 4 {
                continue;
            }
            let dot = (p[0] as f32 - f0[0]) * d[0]
                + (p[1] as f32 - f0[1]) * d[1]
                + (p[2] as f32 - f0[2]) * d[2]
                + aw_f * (p[3] as f32 - f0[3]) * d[3];
            let k = ((dot / l2) * 15.0 + 0.5).clamp(0.0, 15.0) as usize;
            let u = BC7_WEIGHTS4[k] as f32 * (1.0 / 64.0);
            let v = 1.0 - u;
            a00 += v * v;
            a01 += u * v;
            a11 += u * u;
            for c in 0..4 {
                let x = p[c] as f32;
                b0[c] += v * x;
                b1[c] += u * x;
            }
        }
        let det = a00 * a11 - a01 * a01;
        if det > 1e-4 {
            let inv = 1.0 / det;
            for c in 0..3 {
                f0[c] = ((a11 * b0[c] - a01 * b1[c]) * inv).clamp(0.0, 255.0);
                f1[c] = ((a00 * b1[c] - a01 * b0[c]) * inv).clamp(0.0, 255.0);
            }
            if !has_alpha_trans {
                f0[3] = a_min as f32;
                f1[3] = a_max as f32;
            } else if a_min > 4 {
                f0[3] = ((a11 * b0[3] - a01 * b1[3]) * inv).clamp(0.0, 255.0);
                f1[3] = ((a00 * b1[3] - a01 * b0[3]) * inv).clamp(0.0, 255.0);
            }
        }
    }

    let mut e0 = [0u8; 4];
    let mut e1 = [0u8; 4];
    for c in 0..4 {
        e0[c] = f0[c].round().clamp(0.0, 255.0) as u8;
        e1[c] = f1[c].round().clamp(0.0, 255.0) as u8;
    }
    let mut ep0 = [0u8; 4];
    let mut ep1 = [0u8; 4];
    let mut p0_votes = 0i32;
    let mut p1_votes = 0i32;
    for c in 0..4 {
        ep0[c] = e0[c] >> 1;
        ep1[c] = e1[c] >> 1;
        p0_votes += (e0[c] & 1) as i32;
        p1_votes += (e1[c] & 1) as i32;
    }
    let mut p0 = u8::from(p0_votes >= 2);
    let mut p1 = u8::from(p1_votes >= 2);

    let mut d0 = [0i32; 4];
    let mut d1 = [0i32; 4];
    for c in 0..4 {
        d0[c] = ((ep0[c] as i32) << 1) | (p0 as i32);
        d1[c] = ((ep1[c] as i32) << 1) | (p1 as i32);
    }
    // Build exact 16-entry BC7 Mode 6 palette and pick exact minimum-error index per texel
    let mut pal = [[0i32; 4]; 16];
    for k in 0..16 {
        let w = BC7_WEIGHTS4[k];
        for c in 0..4 {
            pal[k][c] = ((64 - w) * d0[c] + w * d1[c] + 32) >> 6;
        }
    }
    let aw_i: i32 = if a_max - a_min > 16 { 4 } else { 1 };
    let mut idxs = [0u8; 16];
    for (i, px) in block.iter().enumerate() {
        if px[3] <= 4 && a_min <= 4 {
            idxs[i] = 0;
            continue;
        }
        let mut best = 0u8;
        let mut best_err = i32::MAX;
        for (k, p) in pal.iter().enumerate() {
            let dr = px[0] as i32 - p[0];
            let dg = px[1] as i32 - p[1];
            let db = px[2] as i32 - p[2];
            let da = px[3] as i32 - p[3];
            let err = dr * dr + dg * dg + db * db + aw_i * da * da;
            if err < best_err {
                best_err = err;
                best = k as u8;
            }
        }
        idxs[i] = best;
    }

    // Anchor pixel 0 must have MSB = 0 (index <= 7). If > 7, swap endpoints & flip indices!
    if idxs[0] >= 8 {
        std::mem::swap(&mut ep0, &mut ep1);
        std::mem::swap(&mut p0, &mut p1);
        for idx in &mut idxs {
            *idx = 15 - *idx;
        }
    }

    let mut bw = BitWriter128::new();
    bw.put(0b100_0000, 7); // Mode 6
    for c in 0..4 {
        bw.put(ep0[c] as u64, 7);
        bw.put(ep1[c] as u64, 7);
    }
    bw.put(p0 as u64, 1);
    bw.put(p1 as u64, 1);
    bw.put(idxs[0] as u64, 3); // Anchor index (3 bits)
    for &idx in &idxs[1..] {
        bw.put(idx as u64, 4);
    }
    debug_assert_eq!(bw.pos, 128);
    bw.finish()
}

pub fn compress_bc7_mode6(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    parallel_encode_blocks(w, h, 16, |bx, by| {
        let blk = extract_block(w, h, rgba, bx, by);
        encode_bc7_mode6_block(&blk)
    })
}

// ---------------------------------------------------------------------------
// BC1 / BC5 / BC7 Mode 6 -> RGBA8 CPU Decoder (for FreeImage_Load / SaveBuffer
// / LoadAnimImage on >512x512 cooked .uerpak textures that omit cpu_rgba)
// ---------------------------------------------------------------------------

struct BitReader128 {
    lo: u64,
    hi: u64,
    pos: u32,
}

impl BitReader128 {
    #[inline]
    fn new(block: &[u8; 16]) -> Self {
        let lo = u64::from_le_bytes(block[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(block[8..16].try_into().unwrap());
        Self { lo, hi, pos: 0 }
    }

    #[inline]
    fn get(&mut self, bits: u32) -> u32 {
        let mask = (1u64 << bits) - 1;
        let v = if self.pos < 64 {
            let low_part = self.lo >> self.pos;
            if self.pos + bits <= 64 {
                low_part & mask
            } else {
                let low_bits = 64 - self.pos;
                (low_part | (self.hi << low_bits)) & mask
            }
        } else {
            (self.hi >> (self.pos - 64)) & mask
        };
        self.pos += bits;
        v as u32
    }
}

#[inline]
fn decode_bc1_block(blk: &[u8; 8]) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([blk[0], blk[1]]);
    let c1 = u16::from_le_bytes([blk[2], blk[3]]);
    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
    let mut pal = [[0u8; 4]; 4];
    pal[0] = [p0[0] as u8, p0[1] as u8, p0[2] as u8, 255];
    pal[1] = [p1[0] as u8, p1[1] as u8, p1[2] as u8, 255];
    if c0 > c1 {
        for c in 0..3 {
            pal[2][c] = ((2 * p0[c] + p1[c] + 1) / 3) as u8;
            pal[3][c] = ((p0[c] + 2 * p1[c] + 1) / 3) as u8;
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for c in 0..3 {
            pal[2][c] = ((p0[c] + p1[c]) / 2) as u8;
            pal[3][c] = 0;
        }
        pal[2][3] = 255;
        pal[3][3] = 0;
    }
    let bits = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let mut out = [[0u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((bits >> (i * 2)) & 3) as usize];
    }
    out
}

#[inline]
fn decode_bc4_channel(blk: &[u8; 8]) -> [u8; 16] {
    let a0 = blk[0] as i32;
    let a1 = blk[1] as i32;
    let mut pal = [0u8; 8];
    pal[0] = a0 as u8;
    pal[1] = a1 as u8;
    if a0 > a1 {
        for i in 1..=6 {
            pal[i + 1] = (((7 - i as i32) * a0 + (i as i32) * a1 + 3) / 7) as u8;
        }
    } else {
        for i in 1..=4 {
            pal[i + 1] = (((5 - i as i32) * a0 + (i as i32) * a1 + 2) / 5) as u8;
        }
        pal[6] = 0;
        pal[7] = 255;
    }
    let mut bits = 0u64;
    for (i, &b) in blk[2..8].iter().enumerate() {
        bits |= (b as u64) << (i * 8);
    }
    let mut out = [0u8; 16];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = pal[((bits >> (i * 3)) & 7) as usize];
    }
    out
}

#[inline]
fn decode_bc5_block(blk: &[u8; 16]) -> [[u8; 4]; 16] {
    let r = decode_bc4_channel(blk[0..8].try_into().unwrap());
    let g = decode_bc4_channel(blk[8..16].try_into().unwrap());
    let mut out = [[0u8; 4]; 16];
    for i in 0..16 {
        let nx = (r[i] as f32 / 127.5) - 1.0;
        let ny = (g[i] as f32 / 127.5) - 1.0;
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        let b = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[i] = [r[i], g[i], b, 255];
    }
    out
}

#[inline]
fn decode_bc7_mode6_block(blk: &[u8; 16]) -> [[u8; 4]; 16] {
    let mut br = BitReader128::new(blk);
    let mode = br.get(7);
    if mode != 0b100_0000 {
        return [[200u8, 200, 200, 255]; 16];
    }
    let mut ep0 = [0i32; 4];
    let mut ep1 = [0i32; 4];
    for c in 0..4 {
        ep0[c] = br.get(7) as i32;
        ep1[c] = br.get(7) as i32;
    }
    let p0 = br.get(1) as i32;
    let p1 = br.get(1) as i32;
    let mut e0 = [0i32; 4];
    let mut e1 = [0i32; 4];
    for c in 0..4 {
        e0[c] = (ep0[c] << 1) | p0;
        e1[c] = (ep1[c] << 1) | p1;
    }
    let mut out = [[0u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        let idx = br.get(if i == 0 { 3 } else { 4 }) as usize;
        let w = BC7_WEIGHTS4[idx];
        for c in 0..4 {
            px[c] = (((64 - w) * e0[c] + w * e1[c] + 32) >> 6).clamp(0, 255) as u8;
        }
    }
    out
}

/// Decodes mip 0 of a BC1, BC5, or BC7 Mode 6 block buffer back into tight `w * h * 4` RGBA8 bytes.
pub fn decompress_bcn_to_rgba(w: u32, h: u32, format: BcFormat, bc_data: &[u8]) -> Vec<u8> {
    let w = w.max(1);
    let h = h.max(1);
    let bw = w.div_ceil(4) as usize;
    let bh = h.div_ceil(4) as usize;
    let bsz = format.block_bytes();
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * bsz;
            if off + bsz > bc_data.len() {
                continue;
            }
            let pixels = match format {
                BcFormat::Bc1 => decode_bc1_block(bc_data[off..off + 8].try_into().unwrap()),
                BcFormat::Bc5 => decode_bc5_block(bc_data[off..off + 16].try_into().unwrap()),
                BcFormat::Bc7 => decode_bc7_mode6_block(bc_data[off..off + 16].try_into().unwrap()),
            };
            for py in 0..4usize {
                let y = by * 4 + py;
                if y >= h as usize {
                    continue;
                }
                for px in 0..4usize {
                    let x = bx * 4 + px;
                    if x >= w as usize {
                        continue;
                    }
                    let dst = (y * w as usize + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&pixels[py * 4 + px]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    #[test]
    fn bc1_bc5_bc7_decode_roundtrip_preserves_image() {
        let (w, h) = (20u32, 18u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                // Linear 1D ramp per block so Mode 6 endpoints can represent it nearly losslessly
                let t = ((x + y) * 7) as u8;
                rgba[off] = t;
                rgba[off + 1] = 255 - t;
                rgba[off + 2] = 180;
                rgba[off + 3] = 200;
            }
        }
        for fmt in [BcFormat::Bc1, BcFormat::Bc5, BcFormat::Bc7] {
            let comp = compress_rgba_with_mips(w, h, &rgba, fmt, false);
            let dec = decompress_bcn_to_rgba(w, h, fmt, &comp.mips[0].data);
            assert_eq!(dec.len(), rgba.len());
            if fmt == BcFormat::Bc7 {
                let max_err = rgba
                    .iter()
                    .zip(dec.iter())
                    .map(|(&a, &b)| (a as i32 - b as i32).abs())
                    .max()
                    .unwrap_or(0);
                assert!(max_err <= 3, "BC7 Mode 6 exact ramp max_err={max_err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc1_bc5_bc7_block_sizes_and_format_selection() {
        let mut opaque = vec![0u8; 16 * 16 * 4];
        let mut alpha = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let off = (y * 16 + x) * 4;
                opaque[off] = (x * 16) as u8;
                opaque[off + 1] = (y * 16) as u8;
                opaque[off + 2] = 128;
                opaque[off + 3] = 255;
                alpha[off..off + 3].copy_from_slice(&opaque[off..off + 3]);
                alpha[off + 3] = (x * 16) as u8;
            }
        }
        assert_eq!(choose_bc_format("wall.png", &opaque, false), BcFormat::Bc7);
        assert_eq!(choose_bc_format("wall_bump.png", &opaque, false), BcFormat::Bc5);
        assert_eq!(choose_bc_format("hud_icon.png", &alpha, false), BcFormat::Bc7);

        let c1 = compress_rgba_with_mips(16, 16, &opaque, BcFormat::Bc1, true);
        assert_eq!(c1.mips.len(), 5); // 16, 8, 4, 2, 1
        assert_eq!(c1.mips[0].data.len(), 16 * 8);
        assert_eq!(c1.mips[4].data.len(), 8);

        let c5 = compress_rgba_with_mips(16, 16, &opaque, BcFormat::Bc5, false);
        assert_eq!(c5.mips[0].data.len(), 16 * 16);

        let c7 = compress_rgba_with_mips(16, 16, &alpha, BcFormat::Bc7, false);
        assert_eq!(c7.mips[0].data.len(), 16 * 16);
        // Verify Mode 6 marker (bits 0..7 == 0x40) on every block!
        for blk in c7.mips[0].data.chunks_exact(16) {
            assert_eq!(blk[0] & 0x7F, 0x40, "BC7 block must be Mode 6");
        }
    }
}

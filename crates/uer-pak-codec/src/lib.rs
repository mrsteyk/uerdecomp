//! Statically-linked compression codecs for `.uerpak` containers:
//! - `Codec::None`: uncompressed zero-copy `mmap`
//! - `Codec::Lz4`: pure-Rust LZ4 block compressor & ultra-fast decompressor
//! - `Codec::Zstd`: statically-linked `libzstd.a` (`zstd` crate, no `pkg-config`)
//! - `Codec::Zxc`: statically-linked vendored `libzxc.a` (`vendor/zxc`, AVX2/AVX-512 FMV)

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};

const ZXC_C_LEVEL: c_int = 1;

#[repr(C)]
struct ZxcCctx {
    _private: [u8; 0],
}

#[repr(C)]
struct ZxcDctx {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn zxc_compress_bound(input_size: usize) -> usize;
    fn zxc_create_cctx() -> *mut ZxcCctx;
    fn zxc_free_cctx(cctx: *mut ZxcCctx);
    fn zxc_cctx_set_param(cctx: *mut ZxcCctx, param: c_int, value: i64) -> c_int;
    fn zxc_compress_cctx(
        cctx: *mut ZxcCctx,
        src: *const c_void,
        src_size: usize,
        dst: *mut c_void,
        dst_capacity: usize,
    ) -> i64;
    fn zxc_create_dctx() -> *mut ZxcDctx;
    fn zxc_free_dctx(dctx: *mut ZxcDctx);
    fn zxc_decompress_dctx(
        dctx: *mut ZxcDctx,
        src: *const c_void,
        src_size: usize,
        dst: *mut c_void,
        dst_capacity: usize,
    ) -> i64;
    fn zxc_version_string() -> *const c_char;
}

struct TlZxcCctx(*mut ZxcCctx);
impl Drop for TlZxcCctx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { zxc_free_cctx(self.0) };
        }
    }
}

struct TlZxcDctx(*mut ZxcDctx);
impl Drop for TlZxcDctx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { zxc_free_dctx(self.0) };
        }
    }
}

thread_local! {
    static ZXC_CCTX: RefCell<Option<TlZxcCctx>> = const { RefCell::new(None) };
    static ZXC_DCTX: RefCell<Option<TlZxcDctx>> = const { RefCell::new(None) };
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Codec {
    #[default]
    None = 0,
    Lz4 = 1,
    Zstd = 2,
    Zxc = 3,
}

impl Codec {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Lz4),
            2 => Some(Self::Zstd),
            3 => Some(Self::Zxc),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "raw" | "off" => Ok(Self::None),
            "lz4" => Ok(Self::Lz4),
            "zstd" | "zst" => Ok(Self::Zstd),
            "zxc" => Ok(Self::Zxc),
            other => Err(format!(
                "unknown compression codec '{other}' (expected: none, lz4, zstd, zxc)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
            Self::Zxc => "zxc",
        }
    }

    pub fn label(self) -> &'static str {
        self.name()
    }

    pub fn default_level(self) -> i32 {
        match self {
            Self::None => 0,
            Self::Lz4 => 1,
            Self::Zstd => 3,
            Self::Zxc => 3, // ZXC_LEVEL_DEFAULT
        }
    }
}

pub fn zxc_version() -> String {
    unsafe {
        let p = zxc_version_string();
        if p.is_null() {
            "unknown".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub fn compress(codec: Codec, src: &[u8], level: Option<i32>) -> Result<Vec<u8>, String> {
    let lvl = level.unwrap_or_else(|| codec.default_level());
    match codec {
        Codec::None => Ok(src.to_vec()),
        Codec::Lz4 => Ok(lz4_compress_block(src, lvl)),
        Codec::Zstd => zstd::bulk::compress(src, lvl).map_err(|e| format!("zstd compress: {e}")),
        Codec::Zxc => {
            if src.is_empty() {
                return Ok(Vec::new());
            }
            let bound = unsafe { zxc_compress_bound(src.len()) };
            if bound == 0 {
                return Err("zxc_compress_bound returned 0".into());
            }
            let mut dst = vec![0u8; bound];
            let c_lvl = lvl.clamp(1, 7) as i64;
            let n = ZXC_CCTX.with(|cell| -> Result<i64, String> {
                let mut slot = cell.borrow_mut();
                let ctx = match slot.as_ref() {
                    Some(c) => c.0,
                    None => {
                        let ptr = unsafe { zxc_create_cctx() };
                        if ptr.is_null() {
                            return Err("zxc_create_cctx returned NULL".into());
                        }
                        *slot = Some(TlZxcCctx(ptr));
                        ptr
                    }
                };
                let rc = unsafe { zxc_cctx_set_param(ctx, ZXC_C_LEVEL, c_lvl) };
                if rc < 0 {
                    return Err(format!("zxc_cctx_set_param(level={c_lvl}) failed ({rc})"));
                }
                Ok(unsafe {
                    zxc_compress_cctx(
                        ctx,
                        src.as_ptr().cast::<c_void>(),
                        src.len(),
                        dst.as_mut_ptr().cast::<c_void>(),
                        bound,
                    )
                })
            })?;
            if n < 0 {
                return Err(format!("zxc_compress_cctx failed (code {n})"));
            }
            dst.truncate(n as usize);
            Ok(dst)
        }
    }
}

pub fn decompress(codec: Codec, src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    match codec {
        Codec::None => Ok(src.to_vec()),
        Codec::Lz4 => lz4_decompress_block(src, expected_len),
        Codec::Zstd => {
            zstd::bulk::decompress(src, expected_len).map_err(|e| format!("zstd decompress: {e}"))
        }
        Codec::Zxc => {
            if expected_len == 0 {
                return Ok(Vec::new());
            }
            let mut dst = vec![0u8; expected_len];
            let n = ZXC_DCTX.with(|cell| -> Result<i64, String> {
                let mut slot = cell.borrow_mut();
                let ctx = match slot.as_ref() {
                    Some(d) => d.0,
                    None => {
                        let ptr = unsafe { zxc_create_dctx() };
                        if ptr.is_null() {
                            return Err("zxc_create_dctx returned NULL".into());
                        }
                        *slot = Some(TlZxcDctx(ptr));
                        ptr
                    }
                };
                Ok(unsafe {
                    zxc_decompress_dctx(
                        ctx,
                        src.as_ptr().cast::<c_void>(),
                        src.len(),
                        dst.as_mut_ptr().cast::<c_void>(),
                        expected_len,
                    )
                })
            })?;
            if n < 0 || (n as usize) != expected_len {
                return Err(format!(
                    "zxc_decompress_dctx failed (got {n}, expected {expected_len})"
                ));
            }
            Ok(dst)
        }
    }
}

// ============================================================================
// Pure-Rust LZ4 Block Encoder (Fast + HC-style hash-chain) & Fast Decoder
// ============================================================================

const LZ4_MIN_MATCH: usize = 4;
const LZ4_HASH_LOG: usize = 16;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_LOG;

#[inline(always)]
fn lz4_hash4(v: u32) -> usize {
    (v.wrapping_mul(2654435761) >> (32 - LZ4_HASH_LOG)) as usize
}

#[inline(always)]
fn read_u32_le(s: &[u8], i: usize) -> u32 {
    unsafe { (s.as_ptr().add(i) as *const u32).read_unaligned().to_le() }
}

fn lz4_write_len(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

fn lz4_emit_sequence(
    out: &mut Vec<u8>,
    literals: &[u8],
    offset: usize,
    match_len: usize,
) {
    let lit_len = literals.len();
    let ml_code = match_len - LZ4_MIN_MATCH;
    let token = ((lit_len.min(15) as u8) << 4) | (ml_code.min(15) as u8);
    out.push(token);
    if lit_len >= 15 {
        lz4_write_len(out, lit_len - 15);
    }
    out.extend_from_slice(literals);
    out.push((offset & 0xFF) as u8);
    out.push(((offset >> 8) & 0xFF) as u8);
    if ml_code >= 15 {
        lz4_write_len(out, ml_code - 15);
    }
}

/// Standard LZ4 raw block compressor (`level >= 6` uses multi-probe chain search for higher ratio).
pub fn lz4_compress_block(src: &[u8], level: i32) -> Vec<u8> {
    let n = src.len();
    let mut out = Vec::with_capacity(n + (n >> 8) + 16);
    if n < 13 {
        let token = (n.min(15) as u8) << 4;
        out.push(token);
        if n >= 15 {
            lz4_write_len(&mut out, n - 15);
        }
        out.extend_from_slice(src);
        return out;
    }

    let hc_probes = if level >= 9 {
        24usize
    } else if level >= 4 {
        8usize
    } else {
        1usize
    };
    let mut table = vec![u32::MAX; LZ4_HASH_SIZE];
    let mut chain = if hc_probes > 1 {
        vec![u32::MAX; n]
    } else {
        Vec::new()
    };

    let mflimit = n - 12;
    let match_limit = n - 5;
    let mut anchor = 0usize;
    let mut ip = 0usize;

    while ip <= mflimit {
        let cur4 = read_u32_le(src, ip);
        let h = lz4_hash4(cur4);
        let prev = table[h];
        table[h] = ip as u32;
        if hc_probes > 1 {
            chain[ip] = prev;
        }

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut cand = prev;
        for _ in 0..hc_probes {
            if cand == u32::MAX {
                break;
            }
            let ci = cand as usize;
            let off = ip - ci;
            if off == 0 || off > 65535 {
                break;
            }
            if read_u32_le(src, ci) == cur4 {
                let mut ml = 4usize;
                while ip + ml < match_limit && src[ci + ml] == src[ip + ml] {
                    ml += 1;
                }
                if ml > best_len {
                    best_len = ml;
                    best_off = off;
                    if hc_probes == 1 || ml >= 64 {
                        break;
                    }
                }
            }
            if hc_probes == 1 {
                break;
            }
            cand = chain[ci];
        }

        if best_len >= LZ4_MIN_MATCH {
            lz4_emit_sequence(&mut out, &src[anchor..ip], best_off, best_len);
            let next_ip = ip + best_len;
            if hc_probes > 1 {
                // Populate hash chain for skipped positions (improves ratio on BCn textures!).
                let end_fill = next_ip.min(mflimit);
                for k in (ip + 1)..end_fill {
                    let hk = lz4_hash4(read_u32_le(src, k));
                    chain[k] = table[hk];
                    table[hk] = k as u32;
                }
            }
            ip = next_ip;
            anchor = ip;
        } else {
            ip += 1;
        }
    }

    // Final literal run (no match offset)
    let last_lits = &src[anchor..];
    let lit_len = last_lits.len();
    out.push((lit_len.min(15) as u8) << 4);
    if lit_len >= 15 {
        lz4_write_len(&mut out, lit_len - 15);
    }
    out.extend_from_slice(last_lits);
    out
}

/// Fast bounds-checked LZ4 raw block decompressor.
pub fn lz4_decompress_block(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut dst = vec![0u8; expected_len];
    let mut sp = 0usize;
    let mut dp = 0usize;
    let slen = src.len();
    let dlen = expected_len;

    while sp < slen {
        let token = src[sp] as usize;
        sp += 1;

        let mut lit_len = token >> 4;
        if lit_len == 15 {
            loop {
                if sp >= slen {
                    return Err("lz4 truncated literal length".into());
                }
                let b = src[sp] as usize;
                sp += 1;
                lit_len += b;
                if b != 255 {
                    break;
                }
            }
        }
        if sp + lit_len > slen || dp + lit_len > dlen {
            return Err("lz4 literal copy out of bounds".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(sp), dst.as_mut_ptr().add(dp), lit_len);
        }
        sp += lit_len;
        dp += lit_len;
        if sp >= slen {
            break;
        }
        if sp + 2 > slen {
            return Err("lz4 truncated offset".into());
        }
        let offset = (src[sp] as usize) | ((src[sp + 1] as usize) << 8);
        sp += 2;
        if offset == 0 || offset > dp {
            return Err("lz4 invalid match offset".into());
        }

        let mut match_len = (token & 0x0F) + LZ4_MIN_MATCH;
        if (token & 0x0F) == 15 {
            loop {
                if sp >= slen {
                    return Err("lz4 truncated match length".into());
                }
                let b = src[sp] as usize;
                sp += 1;
                match_len += b;
                if b != 255 {
                    break;
                }
            }
        }
        if dp + match_len > dlen {
            return Err("lz4 match copy out of bounds".into());
        }
        let mut mp = dp - offset;
        if offset >= match_len {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    dst.as_ptr().add(mp),
                    dst.as_mut_ptr().add(dp),
                    match_len,
                );
            }
            dp += match_len;
        } else if offset >= 8 {
            let end = dp + match_len;
            while dp + 8 <= end {
                unsafe {
                    let v = (dst.as_ptr().add(mp) as *const u64).read_unaligned();
                    (dst.as_mut_ptr().add(dp) as *mut u64).write_unaligned(v);
                }
                mp += 8;
                dp += 8;
            }
            while dp < end {
                dst[dp] = dst[mp];
                mp += 1;
                dp += 1;
            }
        } else {
            for _ in 0..match_len {
                dst[dp] = dst[mp];
                mp += 1;
                dp += 1;
            }
        }
    }
    if dp != expected_len {
        return Err(format!("lz4 length mismatch: got {dp}, expected {expected_len}"));
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_codecs_roundtrip_bc_like_payload() {
        let mut payload = Vec::with_capacity(64 * 1024);
        for i in 0..4096u32 {
            // Simulate repetitive BCn/vertex data mixed with noise
            let blk = ((i / 16) * 0x0101_0101) ^ ((i & 3) * 0x1337);
            payload.extend_from_slice(&blk.to_le_bytes());
            payload.extend_from_slice(&[0xAA, 0x55, (i & 0xFF) as u8, 0x00]);
            payload.extend_from_slice(&[0u8; 8]);
        }
        assert!(!zxc_version().is_empty());
        for codec in [Codec::None, Codec::Lz4, Codec::Zstd, Codec::Zxc] {
            let comp = compress(codec, &payload, None).expect("compress");
            if codec != Codec::None {
                assert!(
                    comp.len() < payload.len(),
                    "codec {:?} failed to compress: {} >= {}",
                    codec,
                    comp.len(),
                    payload.len()
                );
            }
            let dec = decompress(codec, &comp, payload.len()).expect("decompress");
            assert_eq!(dec, payload, "roundtrip mismatch for {:?}", codec);
        }
    }

    #[test]
    fn zxc_level6_and_7_avoid_power_of_two_stride_aliasing_on_bc7_like_data() {
        // Synthesize a 512 KiB (default ZXC block size) payload of 16-byte BC7-like blocks:
        // byte 0 is always one of 3 mode bytes (0x40/0x20/0x02), while bytes 1..15 carry
        // high-entropy block payloads with 8-12 byte repeats across nearby blocks.
        // With buggy power-of-2 stride `524288 / 4096 = 128` (a multiple of 16), ZXC lvl 6/7
        // only sampled byte 0, estimated lit_cost=2 bits/byte, rejected all <13B matches,
        // and regressed to ~100% RAW / ~92% Huffman-only instead of beating level 5.
        let mut payload = vec![0u8; 512 * 1024];
        let modes = [0x40u8, 0x20u8, 0x02u8];
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for blk in 0..(payload.len() / 16) {
            let base = blk * 16;
            payload[base] = modes[blk % 3];
            if blk >= 17 && (blk % 2 == 0) {
                // Repeat 10 bytes from an earlier block (below 13B threshold, above MIN_MATCH=5)
                let prev = (blk - 17) * 16;
                let mut tmp = [0u8; 10];
                tmp.copy_from_slice(&payload[prev + 1..prev + 11]);
                payload[base + 1..base + 11].copy_from_slice(&tmp);
                for b in &mut payload[base + 11..base + 16] {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    *b = x as u8;
                }
            } else {
                for b in &mut payload[base + 1..base + 16] {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    *b = x as u8;
                }
            }
        }
        let c5 = compress(Codec::Zxc, &payload, Some(5)).expect("zxc lvl 5");
        let c6 = compress(Codec::Zxc, &payload, Some(6)).expect("zxc lvl 6");
        let c7 = compress(Codec::Zxc, &payload, Some(7)).expect("zxc lvl 7");
        assert!(
            c6.len() <= c5.len(),
            "zxc lvl 6 ({}) should not regress vs lvl 5 ({}) on 16B-aligned BC7-like data",
            c6.len(),
            c5.len()
        );
        assert!(
            c7.len() <= c6.len(),
            "zxc lvl 7 ({}) should not regress vs lvl 6 ({})",
            c7.len(),
            c6.len()
        );
        assert_eq!(decompress(Codec::Zxc, &c6, payload.len()).unwrap(), payload);
        assert_eq!(decompress(Codec::Zxc, &c7, payload.len()).unwrap(), payload);
    }
}

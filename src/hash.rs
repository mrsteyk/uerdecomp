use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

/// Embedded default known-symbol table parsed from `known_table.inl`.
pub const DEFAULT_KNOWN_TABLE_INL: &str = include_str!("../known_table.inl");

/// Jenkins one-at-a-time variant with signed arithmetic right-shifts used by the
/// custom Blitz3D fork to obfuscate symbol names (`_a`, `_t`, `_f`, `_v`).
#[inline]
pub fn evil_hash(name: &str) -> u32 {
    evil_hash_bytes(name.as_bytes())
}

#[inline]
pub fn evil_hash_bytes(bytes: &[u8]) -> u32 {
    let mut hash: i32 = 0;
    for &b in bytes {
        // Assembly sign-extends each char to i32.
        let a = 1025i32.wrapping_mul(hash.wrapping_add((b as i8) as i32));
        hash = (a >> 6) ^ a;
    }
    let a = 9i32.wrapping_mul(hash);
    hash = (a >> 11) ^ a;
    hash = 32769i32.wrapping_mul(hash);
    hash as u32
}

/// Encodes a 32-bit `evil_hash` into the obfuscated Blitz3D identifier suffix.
pub fn evil_hash_to_str(hash: u32) -> String {
    let sh = hash as i32;
    // Use u32 magnitude so i32::MIN doesn't overflow negation.
    let mut n: u32 = sh.unsigned_abs();
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if sh < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    let slice = &mut buf[pos..];
    for (i, c) in slice.iter_mut().enumerate() {
        if i == 0 || (*c & 1) != 0 {
            *c = (*c % 26) + b'A';
        }
    }
    String::from_utf8(slice.to_vec()).expect("ASCII")
}

/// Checks if a suffix (after `_a`/`_t`/`_f`/`_v`) has valid `evil_hash_to_str` syntax.
#[inline]
pub fn evil_hash_str_valid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 11 {
        return false;
    }
    for (i, &c) in bytes.iter().enumerate() {
        if i == 0 && c == b'T' {
            continue;
        }
        if c.is_ascii_digit() || (b'A'..=b'F').contains(&c) || (b'W'..=b'Z').contains(&c) {
            continue;
        }
        return false;
    }
    true
}

/// Decodes an obfuscated `evil_hash_to_str` suffix back into its `u32` hash value.
pub fn evil_hash_str_back(ehs: &str) -> Option<u32> {
    let bytes = ehs.as_bytes();
    if bytes.is_empty() || bytes.len() > 11 {
        return None;
    }
    let neg = bytes[0] == b'T';
    let start = usize::from(neg);
    if start >= bytes.len() {
        return None;
    }
    let mut sh: i32 = 0;
    for &c in &bytes[start..] {
        let digit: i32 = match c {
            b'0'..=b'9' => (c - b'0') as i32,
            b'W' => 0,
            b'X' => 1,
            b'Y' => 2,
            b'Z' => 3,
            b'A' => 4,
            b'B' => 5,
            b'C' => 6,
            b'D' => 7,
            b'E' => 8,
            b'F' => 9,
            _ => return None,
        };
        sh = sh.wrapping_mul(10).wrapping_add(digit);
    }
    if neg {
        sh = sh.wrapping_neg();
    }
    Some(sh as u32)
}

/// Checks whether `sym` is a Blitz3D hashed symbol (`_[atfv]<evil_hash_str>`).
/// Returns `(kind_char, decoded_hash)`.
#[inline]
pub fn parse_hashed_symbol(sym: &str) -> Option<(char, u32)> {
    let bytes = sym.as_bytes();
    if bytes.len() < 3 || bytes.len() > 13 || bytes[0] != b'_' {
        return None;
    }
    let tc = bytes[1] as char;
    if !matches!(tc, 'a' | 't' | 'f' | 'v') {
        return None;
    }
    let suffix = &sym[2..];
    if !evil_hash_str_valid(suffix) {
        return None;
    }
    let hash = evil_hash_str_back(suffix)?;
    Some((tc, hash))
}

#[derive(Debug, Default, Clone)]
pub struct KnownTable {
    map: HashMap<u32, String>,
}

impl KnownTable {
    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }

    pub fn with_default() -> Self {
        let mut t = Self::new();
        t.load_str(DEFAULT_KNOWN_TABLE_INL);
        t
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn get(&self, hash: u32) -> Option<&str> {
        self.map.get(&hash).map(String::as_str)
    }


    pub fn load_file(&mut self, path: &Path) -> io::Result<usize> {
        let content = fs::read_to_string(path)?;
        Ok(self.load_str(&content))
    }

    /// Parses either:
    /// - C++ `.inl` lines: `m[100202710] = "playstepsound";`
    /// - Plaintext `hash name` lines (decimal or `0x` hex)
    /// - Plaintext single-word identifier lines (hashed automatically)
    pub fn load_str(&mut self, content: &str) -> usize {
        let mut added = 0usize;
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("m[")
                && let Some((num_part, rhs)) = rest.split_once(']')
                && let Ok(hash) = num_part.trim().parse::<u32>()
                && let Some(first_quote) = rhs.find('"')
                && let Some(last_quote) = rhs.rfind('"')
                && last_quote > first_quote
            {
                let name = &rhs[first_quote + 1..last_quote];
                self.map.insert(hash, name.to_owned());
                added += 1;
                continue;
            }
            let mut parts = line.split_whitespace();
            if let Some(first) = parts.next() {
                if let Some(second) = parts.next() {
                    let parsed = if let Some(hex) = first.strip_prefix("0x").or_else(|| first.strip_prefix("0X")) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        first.parse::<u32>().ok()
                    };
                    if let Some(hash) = parsed {
                        self.map.insert(hash, second.to_owned());
                        added += 1;
                        continue;
                    }
                }
                // Treat single token as an identifier to hash directly.
                let h = evil_hash(first);
                self.map.insert(h, first.to_owned());
                added += 1;
            }
        }
        added
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_known_table() {
        let table = KnownTable::with_default();
        assert!(table.len() >= 2183);
        assert_eq!(table.get(100202710), Some("playstepsound"));
        let h = evil_hash("playstepsound");
        assert_eq!(h, 100202710);
        let enc = evil_hash_to_str(h);
        assert_eq!(enc, "X00202DX0");
        assert!(evil_hash_str_valid(&enc));
        assert_eq!(evil_hash_str_back(&enc), Some(h));
    }

    #[test]
    fn roundtrip_negative_and_min() {
        for &h in &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0xDEAD_BEEF] {
            let s = evil_hash_to_str(h);
            assert!(evil_hash_str_valid(&s), "invalid encoded string {s} for {h:#x}");
            assert_eq!(evil_hash_str_back(&s), Some(h), "mismatch for {h:#x} ({s})");
        }
    }
}

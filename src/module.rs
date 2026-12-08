#[cfg(feature = "decompiler")]
use std::collections::BTreeMap;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::Path;

#[cfg(feature = "decompiler")]
use crate::hash::{KnownTable, parse_hashed_symbol};

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub rva: u32,
}

#[derive(Debug, Clone)]
pub struct TypedRelocation {
    pub symbol_name: String,
    pub rva: u32,
    pub foreign: bool,
    pub relative: bool,
}

#[derive(Debug, Clone)]
pub struct RewriteStats {
    pub local_matched: usize,
    pub local_unmatched: usize,
    pub foreign_matched: usize,
    pub foreign_unmatched: usize,
}

#[derive(Debug, Clone)]
pub struct UnknownSymbolInfo {
    pub symbol_name: String,
    pub kind: char,
    pub hash: u32,
    pub rva: Option<u32>,
    pub foreign: bool,
}

#[derive(Debug, Clone)]
pub struct BBModule {
    /// Raw file bytes (kept for `fix_and_dump`).
    pub raw: Vec<u8>,
    /// RWX code + data blob (length = `code_len`).
    pub code: Vec<u8>,
    /// Internal symbols sorted by RVA.
    pub syms: Vec<Symbol>,
    /// All relocations (relative + absolute) sorted by RVA.
    pub relocs: Vec<TypedRelocation>,
    pub rel_relocs_count: usize,
    pub abs_relocs_count: usize,
}

fn read_u32_le(buf: &[u8], off: &mut usize) -> io::Result<u32> {
    if *off + 4 > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("unexpected EOF reading u32 at offset {}", *off),
        ));
    }
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_symbol_entry(buf: &[u8], off: &mut usize) -> io::Result<(String, u32)> {
    let start = *off;
    let nul = buf[start..]
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "unterminated symbol name"))?;
    let name = String::from_utf8_lossy(&buf[start..start + nul]).into_owned();
    *off = start + nul + 1;
    let rva = read_u32_le(buf, off)?;
    Ok((name, rva))
}

impl BBModule {
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let raw = fs::read(path)?;
        Self::parse(raw)
    }

    pub fn parse(raw: Vec<u8>) -> io::Result<Self> {
        let mut cur = 0usize;
        let code_len = read_u32_le(&raw, &mut cur)? as usize;
        if cur + code_len > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("code_len {code_len} exceeds file size {}", raw.len()),
            ));
        }
        let code = raw[cur..cur + code_len].to_vec();
        cur += code_len;

        let syms_num = read_u32_le(&raw, &mut cur)? as usize;
        let mut syms = Vec::with_capacity(syms_num);
        let mut sym_set = HashMap::with_capacity(syms_num);
        for _ in 0..syms_num {
            let (name, rva) = read_symbol_entry(&raw, &mut cur)?;
            sym_set.insert(name.clone(), rva);
            syms.push(Symbol { name, rva });
        }
        syms.sort_by_key(|s| s.rva);

        let rel_num = read_u32_le(&raw, &mut cur)? as usize;
        let mut relocs = Vec::with_capacity(rel_num);
        for _ in 0..rel_num {
            let (symbol_name, rva) = read_symbol_entry(&raw, &mut cur)?;
            let foreign = !sym_set.contains_key(&symbol_name);
            relocs.push(TypedRelocation {
                symbol_name,
                rva,
                foreign,
                relative: true,
            });
        }

        let abs_num = read_u32_le(&raw, &mut cur)? as usize;
        relocs.reserve(abs_num);
        for _ in 0..abs_num {
            let (symbol_name, rva) = read_symbol_entry(&raw, &mut cur)?;
            let foreign = !sym_set.contains_key(&symbol_name);
            relocs.push(TypedRelocation {
                symbol_name,
                rva,
                foreign,
                relative: false,
            });
        }
        relocs.sort_by_key(|r| r.rva);

        Ok(Self {
            raw,
            code,
            syms,
            relocs,
            rel_relocs_count: rel_num,
            abs_relocs_count: abs_num,
        })
    }

    /// Rewrites hashed `_a`/`_t`/`_f`/`_v` symbol names in both `syms` and `relocs`
    /// using `known` in O(N + R) time.
    #[cfg(feature = "decompiler")]
    pub fn rewrite_known_symbols(&mut self, known: &KnownTable) -> RewriteStats {
        let mut stats = RewriteStats {
            local_matched: 0,
            local_unmatched: 0,
            foreign_matched: 0,
            foreign_unmatched: 0,
        };
        let mut rename_map: HashMap<String, String> = HashMap::new();

        for s in &mut self.syms {
            if let Some((tc, hash)) = parse_hashed_symbol(&s.name) {
                if let Some(plain) = known.get(hash) {
                    let new_name = format!("_{tc}{plain}");
                    rename_map.insert(s.name.clone(), new_name.clone());
                    s.name = new_name;
                    stats.local_matched += 1;
                } else {
                    stats.local_unmatched += 1;
                }
            }
        }

        // Collect unique foreign hashed symbols so stats count unique names.
        let mut seen_foreign: BTreeSet<String> = BTreeSet::new();
        for r in &mut self.relocs {
            if let Some(renamed) = rename_map.get(&r.symbol_name) {
                r.symbol_name = renamed.clone();
                continue;
            }
            if r.foreign
                && let Some((tc, hash)) = parse_hashed_symbol(&r.symbol_name)
            {
                let first_time = seen_foreign.insert(r.symbol_name.clone());
                if let Some(plain) = known.get(hash) {
                    let new_name = format!("_{tc}{plain}");
                    rename_map.insert(r.symbol_name.clone(), new_name.clone());
                    r.symbol_name = new_name;
                    if first_time {
                        stats.foreign_matched += 1;
                    }
                } else if first_time {
                    stats.foreign_unmatched += 1;
                }
            }
        }

        stats
    }

    /// Collects all unique unresolved hashed symbols across local symbols and foreign relocs.
    #[cfg(feature = "decompiler")]
    pub fn collect_unknown_hashes(&self, known: &KnownTable) -> Vec<UnknownSymbolInfo> {
        let mut by_name: BTreeMap<String, UnknownSymbolInfo> = BTreeMap::new();
        for s in &self.syms {
            if let Some((kind, hash)) = parse_hashed_symbol(&s.name)
                && known.get(hash).is_none()
            {
                by_name
                    .entry(s.name.clone())
                    .or_insert_with(|| UnknownSymbolInfo {
                        symbol_name: s.name.clone(),
                        kind,
                        hash,
                        rva: Some(s.rva),
                        foreign: false,
                    });
            }
        }
        for r in &self.relocs {
            if r.foreign
                && let Some((kind, hash)) = parse_hashed_symbol(&r.symbol_name)
                && known.get(hash).is_none()
            {
                by_name
                    .entry(r.symbol_name.clone())
                    .or_insert_with(|| UnknownSymbolInfo {
                        symbol_name: r.symbol_name.clone(),
                        kind,
                        hash,
                        rva: None,
                        foreign: true,
                    });
            }
        }
        by_name.into_values().collect()
    }

    /// Collects all plaintext `_a`/`_t`/`_f`/`_v` names from an unhashed 1111 module
    /// (such as `scp_cb_ue_1111` or `scp_cb_ue_my_1111`) for building a `known_table`.
    #[cfg(feature = "decompiler")]
    pub fn extract_plaintext_names(&self) -> BTreeMap<u32, String> {
        let mut out = BTreeMap::new();
        let mut consider = |name: &str| {
            let bytes = name.as_bytes();
            if bytes.len() >= 3
                && bytes[0] == b'_'
                && matches!(bytes[1], b'a' | b't' | b'f' | b'v')
                && parse_hashed_symbol(name).is_none()
            {
                let suffix = &name[2..];
                let h = crate::hash::evil_hash(suffix);
                out.insert(h, suffix.to_owned());
            }
        };
        for s in &self.syms {
            consider(&s.name);
        }
        for r in &self.relocs {
            consider(&r.symbol_name);
        }
        out
    }

    /// Replicates `FIX_N_DUMP` from `main.cc`: patches internal relocations in-place
    /// and writes a flat binary suitable for loading directly into IDA (base = 0, code at +4).
    pub fn fix_and_dump(&self, out_path: &Path) -> io::Result<FixDumpStats> {
        let mut buf = self.raw.clone();
        if buf.len() < 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "buffer too small"));
        }
        // `ret; int3; int3; int3` stub at file offset 0 for unresolved foreign calls.
        buf[0..4].copy_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC]);

        let sym_map: HashMap<&str, u32> = self
            .syms
            .iter()
            .map(|s| (s.name.as_str(), s.rva))
            .collect();

        let code_slice = &mut buf[4..4 + self.code.len()];
        let mut stats = FixDumpStats::default();

        for r in &self.relocs {
            let off = r.rva as usize;
            if off + 4 > code_slice.len() {
                continue;
            }
            let cur = i32::from_le_bytes(code_slice[off..off + 4].try_into().unwrap());
            if r.relative {
                if let Some(&sym_rva) = sym_map.get(r.symbol_name.as_str()) {
                    let patched = cur.wrapping_add((sym_rva as i32).wrapping_sub(r.rva as i32));
                    code_slice[off..off + 4].copy_from_slice(&patched.to_le_bytes());
                    stats.rel_fixed += 1;
                } else {
                    // Point foreign rel32 to offset 0 (`ret`).
                    let patched = cur.wrapping_add((-4i32).wrapping_sub(r.rva as i32));
                    code_slice[off..off + 4].copy_from_slice(&patched.to_le_bytes());
                    stats.rel_foreign_stubbed += 1;
                }
            } else if let Some(&sym_rva) = sym_map.get(r.symbol_name.as_str()) {
                let patched = cur.wrapping_add((sym_rva as i32).wrapping_add(4));
                code_slice[off..off + 4].copy_from_slice(&patched.to_le_bytes());
                stats.abs_fixed += 1;
            } else {
                stats.abs_foreign_skipped += 1;
            }
        }

        fs::write(out_path, &buf)?;
        Ok(stats)
    }

    pub fn symbol_rva_map(&self) -> HashMap<&str, u32> {
        self.syms
            .iter()
            .map(|s| (s.name.as_str(), s.rva))
            .collect()
    }

    pub fn foreign_symbols_sorted(&self) -> Vec<String> {
        let set: BTreeSet<&str> = self
            .relocs
            .iter()
            .filter(|r| r.foreign)
            .map(|r| r.symbol_name.as_str())
            .collect();
        set.into_iter().map(str::to_owned).collect()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FixDumpStats {
    pub rel_fixed: usize,
    pub rel_foreign_stubbed: usize,
    pub abs_fixed: usize,
    pub abs_foreign_skipped: usize,
}

//! Native Rust implementations of all 45 `__LIBS` DLL imports used by SCP:CB UER:
//! - BlitzToolbox.dll (S2IMap, FindNextDirectory, DownloadFileThread)
//! - FreeImage.dll (Load, Save, Unload, GetFIFFromFilename, Rescale)
//! - IniController.dll (Buffered INI reader/writer)
//! - RapidBson.dll (JSON/JSONC parser + value handle tree)
//! - uemp.dll (FileHash)
//! - user32.dll (GetForegroundWindow, SetWindowPos)

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use serde_json::Value;

use crate::runtime::bbcore::VmMem;

#[derive(Debug, Clone)]
pub struct LibProcEntry {
    pub dll: String,
    pub proc_name: String,
    pub arg_bytes: u32,
}

#[derive(Default)]
struct IniFileData {
    sections: HashMap<String, HashMap<String, String>>,
    order: Vec<String>,
}

impl IniFileData {
    fn parse(text: &str) -> Self {
        let mut data = Self::default();
        let mut cur_sec = String::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') && line.len() >= 2 {
                cur_sec = line[1..line.len() - 1].trim().to_ascii_lowercase();
                if !data.sections.contains_key(&cur_sec) {
                    data.order.push(cur_sec.clone());
                    data.sections.insert(cur_sec.clone(), HashMap::new());
                }
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().to_owned();
                let sec = data.sections.entry(cur_sec.clone()).or_default();
                sec.insert(key, val);
            }
        }
        data
    }

    fn serialize(&self) -> String {
        let mut out = String::new();
        for sec_name in &self.order {
            if !sec_name.is_empty() {
                out.push('[');
                out.push_str(sec_name);
                out.push_str("]\n");
            }
            if let Some(kv) = self.sections.get(sec_name) {
                let mut keys: Vec<&String> = kv.keys().collect();
                keys.sort();
                for k in keys {
                    out.push_str(k);
                    out.push_str(" = ");
                    out.push_str(&kv[k]);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
        out
    }
}

/// Strips `//` line comments and `/* ... */` block comments outside JSON string literals
/// so `Data/*.jsonc` files parse cleanly with `serde_json`.
pub fn strip_jsonc_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

pub struct UserLibsState {
    pub procs: Vec<LibProcEntry>,
    /// BlitzToolbox S2IMap handles
    s2i_maps: HashMap<u32, HashMap<String, i32>>,
    next_s2i: u32,
    /// FreeImage handles -> DynamicImage
    fi_images: HashMap<u32, image::DynamicImage>,
    next_fi: u32,
    /// IniController cached INI buffers by normalized path
    ini_cache: HashMap<String, IniFileData>,
    /// RapidBson JSON values (documents and sub-value handles)
    json_vals: HashMap<u32, Value>,
    json_err: HashMap<u32, bool>,
    next_json: u32,
    /// Active FindNextDirectory iterators
    dir_iters: HashMap<u32, Vec<String>>,
}

impl Default for UserLibsState {
    fn default() -> Self {
        Self {
            procs: Vec::new(),
            s2i_maps: HashMap::new(),
            next_s2i: 1,
            fi_images: HashMap::new(),
            next_fi: 1,
            ini_cache: HashMap::new(),
            json_vals: HashMap::new(),
            json_err: HashMap::new(),
            next_json: 1,
            dir_iters: HashMap::new(),
        }
    }
}

/// Resolves a Windows-style game path (case-insensitively) inside `game_dir`,
/// while preserving real absolute paths (such as `GetEnv("Temp") + "\doc_035_smile.png"`).
pub fn resolve_game_path(game_dir: &Path, raw: &str) -> PathBuf {
    let cleaned = raw.trim().replace('\\', "/");
    let cand = Path::new(&cleaned);
    if cfg!(windows) && cand.is_absolute() {
        return cand.to_path_buf();
    }
    if !cfg!(windows) && cleaned.starts_with('/') {
        let tmp = std::env::temp_dir();
        let tmp_s = tmp.to_string_lossy();
        let tmp_norm = tmp_s.trim_end_matches('/');
        let gd_s = game_dir.to_string_lossy();
        let gd_norm = gd_s.trim_end_matches('/');
        let is_tmp = !tmp_norm.is_empty()
            && (cleaned == tmp_norm || cleaned.starts_with(&format!("{tmp_norm}/")));
        let is_gd = !gd_norm.is_empty()
            && (cleaned == gd_norm || cleaned.starts_with(&format!("{gd_norm}/")));
        let parent_exists = cand
            .parent()
            .is_some_and(|p| p != Path::new("/") && p.exists());
        if is_tmp || is_gd || cand.exists() || parent_exists {
            return cand.to_path_buf();
        }
    }
    let stripped = cleaned.trim_start_matches("./").trim_start_matches('/');
    let direct = game_dir.join(stripped);
    if cfg!(windows) || direct.exists() {
        return direct;
    }
    let mut cur = game_dir.to_path_buf();
    for comp in stripped.split('/').filter(|s| !s.is_empty() && *s != ".") {
        let next = cur.join(comp);
        if next.exists() {
            cur = next;
            continue;
        }
        let target_low = comp.to_ascii_lowercase();
        let mut found = None;
        if let Ok(rd) = fs::read_dir(&cur) {
            for entry in rd.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && name.to_ascii_lowercase() == target_low
                {
                    found = Some(entry.path());
                    break;
                }
            }
        }
        cur = found.unwrap_or(next);
    }
    cur
}

impl UserLibsState {
    pub fn register_proc(&mut self, dll: String, proc_name: String) -> u32 {
        let arg_bytes = proc_name
            .rsplit_once('@')
            .and_then(|(_, n)| n.parse::<u32>().ok())
            .unwrap_or_else(|| match proc_name.as_str() {
                "GetForegroundWindow" => 0,
                "SetWindowPos" => 28,
                _ => 0,
            });
        let idx = self.procs.len() as u32;
        self.procs.push(LibProcEntry {
            dll,
            proc_name,
            arg_bytes,
        });
        0xFF00_0000 | idx
    }

    fn load_ini(
        &mut self,
        game_dir: &Path,
        pak: Option<&crate::pak::PakArchive>,
        path_str: &str,
    ) -> &mut IniFileData {
        let key = path_str.replace('\\', "/").to_ascii_lowercase();
        if !self.ini_cache.contains_key(&key) {
            let p = resolve_game_path(game_dir, path_str);
            let text = fs::read_to_string(&p).ok().or_else(|| {
                pak.and_then(|arc| arc.get_raw(path_str))
                    .map(|b| String::from_utf8_lossy(b.as_ref()).into_owned())
            });
            let parsed = text.map(|s| IniFileData::parse(&s)).unwrap_or_default();
            self.ini_cache.insert(key.clone(), parsed);
        }
        self.ini_cache.get_mut(&key).unwrap()
    }

    /// Dispatches a `__LIBS` indirect call (`stub_addr = 0xFF00_0000 | idx`).
    /// Returns `(eax_result, optional_fpu_float_result, arg_bytes_to_pop)`.
    pub fn dispatch(
        &mut self,
        stub_addr: u32,
        args: &[u32],
        mem: &mut VmMem,
        game_dir: &Path,
        pak: Option<&crate::pak::PakArchive>,
    ) -> (u32, Option<f32>, u32) {
        let idx = (stub_addr & 0x00FF_FFFF) as usize;
        let Some(entry) = self.procs.get(idx).cloned() else {
            return (0, None, 0);
        };
        let pop = entry.arg_bytes;
        let base_name = entry
            .proc_name
            .trim_start_matches('_')
            .split('@')
            .next()
            .unwrap_or(&entry.proc_name);

        let a = |i: usize| -> u32 { args.get(i).copied().unwrap_or(0) };
        let cstr = |i: usize, m: &VmMem| -> String { m.read_cstr(a(i)) };

        match base_name {
            // --- BlitzToolbox.dll ---
            "CreateS2IMap" => {
                let id = self.next_s2i;
                self.next_s2i += 1;
                self.s2i_maps.insert(id, HashMap::new());
                (id, None, pop)
            }
            "DestroyS2IMap" => {
                self.s2i_maps.remove(&a(0));
                (0, None, pop)
            }
            "ClearS2IMap" => {
                if let Some(m) = self.s2i_maps.get_mut(&a(0)) {
                    m.clear();
                }
                (0, None, pop)
            }
            "S2IMapSize" => {
                let sz = self.s2i_maps.get(&a(0)).map_or(0, HashMap::len) as u32;
                (sz, None, pop)
            }
            "S2IMapSet" => {
                let key = cstr(1, mem);
                if let Some(m) = self.s2i_maps.get_mut(&a(0)) {
                    m.insert(key, a(2) as i32);
                }
                (0, None, pop)
            }
            "S2IMapGet" => {
                let key = cstr(1, mem);
                let v = self
                    .s2i_maps
                    .get(&a(0))
                    .and_then(|m| m.get(&key))
                    .copied()
                    .unwrap_or(0) as u32;
                (v, None, pop)
            }
            "S2IMapContains" => {
                let key = cstr(1, mem);
                let has = self
                    .s2i_maps
                    .get(&a(0))
                    .is_some_and(|m| m.contains_key(&key));
                (u32::from(has), None, pop)
            }
            "S2IMapErase" => {
                let key = cstr(1, mem);
                if let Some(m) = self.s2i_maps.get_mut(&a(0)) {
                    m.remove(&key);
                }
                (0, None, pop)
            }
            "FindNextDirectory" => {
                // FindNextDirectory(dirPath$, bufBank, bufSize) -> 1 if found else 0
                let dir_key = a(0);
                let raw_dir = cstr(0, mem);
                let list = self.dir_iters.entry(dir_key).or_insert_with(|| {
                    let path = resolve_game_path(game_dir, &raw_dir);
                    let mut dirs = Vec::new();
                    let mut seen = std::collections::HashSet::new();
                    if let Ok(rd) = fs::read_dir(&path) {
                        for e in rd.flatten() {
                            if e.file_type().is_ok_and(|t| t.is_dir())
                                && let Some(s) = e.file_name().to_str()
                                && seen.insert(s.to_ascii_lowercase())
                            {
                                dirs.push(s.to_owned());
                            }
                        }
                    }
                    if let Some(arc) = pak {
                        for (name, is_dir) in arc.list_dir(&raw_dir) {
                            if is_dir && seen.insert(name.to_ascii_lowercase()) {
                                dirs.push(name);
                            }
                        }
                    }
                    dirs.reverse();
                    dirs
                });
                if let Some(next_dir) = list.pop() {
                    let ptr = mem.alloc_cstr(&next_dir);
                    (ptr, None, pop)
                } else {
                    (mem.alloc_cstr(""), None, pop)
                }
            }
            "DownloadFileThread" | "GetDownloadFileThreadSize" => (0, None, pop),

            // --- FreeImage.dll ---
            "FreeImage_GetFIFFromFilename" => {
                let p = cstr(0, mem).to_ascii_lowercase();
                let fif = if p.ends_with(".png") {
                    13
                } else if p.ends_with(".jpg") || p.ends_with(".jpeg") {
                    2
                } else if p.ends_with(".bmp") {
                    0
                } else if p.ends_with(".tga") {
                    17
                } else {
                    13
                };
                (fif, None, pop)
            }
            "FreeImage_Load" => {
                // (fif, filename$, flags)
                let raw_name = cstr(1, mem);
                let path = resolve_game_path(game_dir, &raw_name);
                let img_opt = crate::runtime::scene::open_image_guessed(&path).ok().or_else(|| {
                    let arc = pak?;
                    if let Some(tex) = arc.get_cooked_texture(&raw_name) {
                        let rgba = tex.decode_rgba();
                        if let Some(buf) = image::RgbaImage::from_raw(
                            tex.header.width,
                            tex.header.height,
                            rgba,
                        ) {
                            return Some(image::DynamicImage::ImageRgba8(buf));
                        }
                    }
                    let raw = arc.get_raw(&raw_name)?;
                    image::load_from_memory(raw.as_ref()).ok()
                });
                match img_opt {
                    Some(img) => {
                        let id = self.next_fi;
                        self.next_fi += 1;
                        self.fi_images.insert(id, img);
                        (id, None, pop)
                    }
                    None => (0, None, pop),
                }
            }
            "FreeImage_Rescale" => {
                // (dib, dst_width, dst_height, filter)
                if let Some(img) = self.fi_images.get(&a(0)) {
                    let nw = a(1).max(1);
                    let nh = a(2).max(1);
                    let resized = img.resize_exact(nw, nh, FilterType::Triangle);
                    let id = self.next_fi;
                    self.next_fi += 1;
                    self.fi_images.insert(id, resized);
                    (id, None, pop)
                } else {
                    (0, None, pop)
                }
            }
            "FreeImage_Save" => {
                // (fif, dib, filename$, flags)
                let fif = a(0);
                let path = resolve_game_path(game_dir, &cstr(2, mem));
                if let Some(img) = self.fi_images.get(&a(1)) {
                    if let Some(parent) = path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let ext = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let is_jpeg = fif == 2 || ext == "jpg" || ext == "jpeg";
                    let res = if is_jpeg {
                        img.to_rgb8().save_with_format(&path, image::ImageFormat::Jpeg)
                    } else {
                        match fif {
                            0 => img.to_rgb8().save_with_format(&path, image::ImageFormat::Bmp),
                            13 => img.save_with_format(&path, image::ImageFormat::Png),
                            17 => img.save_with_format(&path, image::ImageFormat::Tga),
                            _ => img.save(&path),
                        }
                    };
                    (u32::from(res.is_ok()), None, pop)
                } else {
                    (0, None, pop)
                }
            }
            "FreeImage_Unload" => {
                self.fi_images.remove(&a(0));
                (0, None, pop)
            }

            // --- IniController.dll ---
            "IniClearBuffer" => {
                let key = cstr(0, mem).replace('\\', "/").to_ascii_lowercase();
                self.ini_cache.remove(&key);
                (0, None, pop)
            }
            "IniWriteBuffer" => {
                let path_str = cstr(0, mem);
                let key = path_str.replace('\\', "/").to_ascii_lowercase();
                if let Some(data) = self.ini_cache.get(&key) {
                    let p = resolve_game_path(game_dir, &path_str);
                    let _ = fs::write(&p, data.serialize());
                }
                (1, None, pop)
            }
            "IniGetString" => {
                // (file$, section$, key$, default$, outBuf?) -> CStr
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let def = cstr(3, mem);
                let val = self
                    .load_ini(game_dir, pak, &file)
                    .sections
                    .get(&sec)
                    .and_then(|s| s.get(&key))
                    .cloned()
                    .unwrap_or(def);
                let p = mem.alloc_cstr(&val);
                (p, None, pop)
            }
            "IniGetBufferString" => {
                // (file$, section$, key$, default$) -> CStr
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let def = cstr(3, mem);
                let val = self
                    .load_ini(game_dir, pak, &file)
                    .sections
                    .get(&sec)
                    .and_then(|s| s.get(&key))
                    .cloned()
                    .unwrap_or(def);
                let p = mem.alloc_cstr(&val);
                (p, None, pop)
            }
            "IniGetFloat" => {
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let def = f32::from_bits(a(3));
                let val = self
                    .load_ini(game_dir, pak, &file)
                    .sections
                    .get(&sec)
                    .and_then(|s| s.get(&key))
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(def);
                (val.to_bits(), Some(val), pop)
            }
            "IniWriteString" => {
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let val = cstr(3, mem);
                let ini = self.load_ini(game_dir, pak, &file);
                if !ini.sections.contains_key(&sec) {
                    ini.order.push(sec.clone());
                }
                ini.sections.entry(sec).or_default().insert(key, val);
                (1, None, pop)
            }
            "IniWriteInt" => {
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let val = (a(3) as i32).to_string();
                let ini = self.load_ini(game_dir, pak, &file);
                if !ini.sections.contains_key(&sec) {
                    ini.order.push(sec.clone());
                }
                ini.sections.entry(sec).or_default().insert(key, val);
                (1, None, pop)
            }
            "IniWriteFloat" => {
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let val = format!("{}", f32::from_bits(a(3)));
                let ini = self.load_ini(game_dir, pak, &file);
                if !ini.sections.contains_key(&sec) {
                    ini.order.push(sec.clone());
                }
                ini.sections.entry(sec).or_default().insert(key, val);
                (1, None, pop)
            }
            "IniSectionExist" => {
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let exists = self.load_ini(game_dir, pak, &file).sections.contains_key(&sec);
                (u32::from(exists), None, pop)
            }
            "IniKeyExist" => {
                let file = cstr(0, mem);
                let sec = cstr(1, mem).to_ascii_lowercase();
                let key = cstr(2, mem).to_ascii_lowercase();
                let exists = self
                    .load_ini(game_dir, pak, &file)
                    .sections
                    .get(&sec)
                    .is_some_and(|s| s.contains_key(&key));
                (u32::from(exists), None, pop)
            }

            // --- RapidBson.dll (JSON / JSONC) ---
            "JsonParseFromString" => {
                let src = strip_jsonc_comments(&cstr(0, mem));
                let id = self.next_json;
                self.next_json += 1;
                match serde_json::from_str::<Value>(&src) {
                    Ok(v) => {
                        self.json_vals.insert(id, v);
                        self.json_err.insert(id, false);
                    }
                    Err(_) => {
                        self.json_vals.insert(id, Value::Null);
                        self.json_err.insert(id, true);
                    }
                }
                (id, None, pop)
            }
            "JsonParseFromFile" => {
                let raw_path = cstr(0, mem);
                let path = resolve_game_path(game_dir, &raw_path);
                let id = self.next_json;
                self.next_json += 1;
                let text = fs::read_to_string(&path).ok().or_else(|| {
                    pak.and_then(|arc| arc.get_raw(&raw_path))
                        .map(|b| String::from_utf8_lossy(b.as_ref()).into_owned())
                });
                match text
                    .and_then(|s| serde_json::from_str::<Value>(&strip_jsonc_comments(&s)).ok())
                {
                    Some(v) => {
                        self.json_vals.insert(id, v);
                        self.json_err.insert(id, false);
                    }
                    None => {
                        self.json_vals.insert(id, Value::Null);
                        self.json_err.insert(id, true);
                    }
                }
                (id, None, pop)
            }
            "JsonHasParseError" => {
                let err = self.json_err.get(&a(0)).copied().unwrap_or(true);
                (u32::from(err), None, pop)
            }
            "JsonGetValue" => {
                let key = cstr(1, mem);
                if let Some(child) = self.json_vals.get(&a(0)).and_then(|v| v.get(&key)).cloned() {
                    let id = self.next_json;
                    self.next_json += 1;
                    self.json_vals.insert(id, child);
                    (id, None, pop)
                } else {
                    (0, None, pop)
                }
            }
            "JsonIsString" => {
                let ok = self.json_vals.get(&a(0)).is_some_and(Value::is_string);
                (u32::from(ok), None, pop)
            }
            "JsonIsFloat" => {
                let ok = self
                    .json_vals
                    .get(&a(0))
                    .is_some_and(|v| v.is_f64() || v.is_i64() || v.is_u64());
                (u32::from(ok), None, pop)
            }
            "JsonIsArray" => {
                let ok = self.json_vals.get(&a(0)).is_some_and(Value::is_array);
                (u32::from(ok), None, pop)
            }
            "JsonIsNull" => {
                let ok = self.json_vals.get(&a(0)).map_or(true, Value::is_null);
                (u32::from(ok), None, pop)
            }
            "JsonGetString" => {
                let s = self
                    .json_vals
                    .get(&a(0))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                (mem.alloc_cstr(&s), None, pop)
            }
            "JsonGetInt" => {
                let v = self
                    .json_vals
                    .get(&a(0))
                    .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                    .unwrap_or(0) as i32 as u32;
                (v, None, pop)
            }
            "JsonGetFloat" => {
                let v = self
                    .json_vals
                    .get(&a(0))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32;
                (v.to_bits(), Some(v), pop)
            }
            "JsonGetBool" => {
                let v = self
                    .json_vals
                    .get(&a(0))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                (u32::from(v), None, pop)
            }
            "JsonGetArray" => {
                // Returns the handle itself if it's an array
                let ok = self.json_vals.get(&a(0)).is_some_and(Value::is_array);
                (if ok { a(0) } else { 0 }, None, pop)
            }
            "JsonGetArraySize" => {
                let sz = self
                    .json_vals
                    .get(&a(0))
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len) as u32;
                (sz, None, pop)
            }
            "JsonGetArrayValue" => {
                let idx = a(1) as usize;
                if let Some(elem) = self
                    .json_vals
                    .get(&a(0))
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.get(idx))
                    .cloned()
                {
                    let id = self.next_json;
                    self.next_json += 1;
                    self.json_vals.insert(id, elem);
                    (id, None, pop)
                } else {
                    (0, None, pop)
                }
            }
            "JsonFreeDocument" => {
                self.json_vals.remove(&a(0));
                self.json_err.remove(&a(0));
                (0, None, pop)
            }

            // --- uemp.dll ---
            "FileHash" => {
                let raw_path = cstr(0, mem);
                let path = resolve_game_path(game_dir, &raw_path);
                let bytes = fs::read(&path)
                    .ok()
                    .or_else(|| pak.and_then(|arc| arc.get_raw(&raw_path)).map(|b| b.into_owned()))
                    .unwrap_or_default();
                let mut h: u64 = 0xcbf29ce484222325;
                for &b in &bytes {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                let hex = format!("{h:016x}");
                (mem.alloc_cstr(&hex), None, pop)
            }

            // --- user32.dll ---
            "GetForegroundWindow" => (1, None, pop),
            "SetWindowPos" => (1, None, pop),

            _ => (0, None, pop),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_game_path_preserves_temp_absolute_paths_and_resolves_relative() {
        let game_dir = Path::new("/nonexistent/readonly_game");
        let tmp = std::env::temp_dir();
        let temp_file = format!("{}\\doc_035_smile.png", tmp.to_string_lossy().trim_end_matches(['/', '\\']));
        let resolved = resolve_game_path(game_dir, &temp_file);
        assert_eq!(resolved, tmp.join("doc_035_smile.png"));

        let rel = resolve_game_path(game_dir, r"GFX\Items\doc_035_smile.png");
        assert_eq!(rel, game_dir.join("GFX/Items/doc_035_smile.png"));
    }
}

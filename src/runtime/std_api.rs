//! Blitz3D runtime standard library & custom UER deferred/effect/instance APIs (all 365 foreigns).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::PathBuf;
use std::time::Instant;

use crate::runtime::audio::AudioEngine;
use crate::runtime::bbcore::VmMem;
use crate::runtime::font::RasterizedFont;
use crate::runtime::foreign_sigs::Ret;
use crate::runtime::input::InputState;
use crate::runtime::rmesh::{compute_surface_normals_and_tangents, compute_surface_tangents_only};
use crate::runtime::scene::{
    BrushRes, BufferRes, EffectRes, EntityKind, SceneState, Surface, mat4_inverse, mat4_mul,
    mat4_transform_point, mat4_transform_vec, quat_from_euler_deg, quat_mul, quat_norm,
    quat_pitch_deg, quat_roll_deg, quat_rotate_vec, quat_yaw_deg,
};
use crate::runtime::userlibs::resolve_game_path;
use crate::runtime::vk_renderer::{Vertex3D, VkRenderer};
use crate::runtime::vm::RunConfig;

struct BankEntry {
    vm_addr: u32,
    size: usize,
}

enum FileEntry {
    /// In-memory buffer for `ReadFile` (eliminates millions of 1-byte/4-byte kernel read/lseek syscalls!).
    Mem { data: Vec<u8>, pos: usize },
    Disk { file: File, len: u64 },
}

impl FileEntry {
    #[inline]
    fn is_eof(&mut self) -> bool {
        match self {
            FileEntry::Mem { data, pos } => *pos >= data.len(),
            FileEntry::Disk { file, len } => file.stream_position().unwrap_or(*len) >= *len,
        }
    }

    #[inline]
    fn read_u8(&mut self) -> Option<u8> {
        match self {
            FileEntry::Mem { data, pos } => {
                if *pos < data.len() {
                    let b = data[*pos];
                    *pos += 1;
                    Some(b)
                } else {
                    None
                }
            }
            FileEntry::Disk { file, .. } => {
                let mut b = [0u8; 1];
                file.read_exact(&mut b).ok().map(|()| b[0])
            }
        }
    }

    #[inline]
    fn read_u32_le(&mut self) -> Option<u32> {
        match self {
            FileEntry::Mem { data, pos } => {
                if *pos + 4 <= data.len() {
                    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
                    *pos += 4;
                    Some(v)
                } else {
                    None
                }
            }
            FileEntry::Disk { file, .. } => {
                let mut b = [0u8; 4];
                file.read_exact(&mut b).ok().map(|()| u32::from_le_bytes(b))
            }
        }
    }

    #[inline]
    fn read_exact_vec(&mut self, len: usize) -> Option<Vec<u8>> {
        match self {
            FileEntry::Mem { data, pos } => {
                if *pos + len <= data.len() {
                    let out = data[*pos..*pos + len].to_vec();
                    *pos += len;
                    Some(out)
                } else {
                    None
                }
            }
            FileEntry::Disk { file, .. } => {
                let mut buf = vec![0u8; len];
                file.read_exact(&mut buf).ok().map(|()| buf)
            }
        }
    }

    #[inline]
    fn read_line_string(&mut self) -> String {
        match self {
            FileEntry::Mem { data, pos } => {
                if *pos >= data.len() {
                    return String::new();
                }
                let start = *pos;
                let mut end = start;
                while end < data.len() && data[end] != b'\n' {
                    end += 1;
                }
                let next = if end < data.len() { end + 1 } else { end };
                let mut slice = &data[start..end];
                if slice.last() == Some(&b'\r') {
                    slice = &slice[..slice.len() - 1];
                }
                *pos = next;
                String::from_utf8_lossy(slice).into_owned()
            }
            FileEntry::Disk { file, .. } => {
                let mut line = Vec::new();
                let mut b = [0u8; 1];
                while file.read_exact(&mut b).is_ok() {
                    if b[0] == b'\n' {
                        break;
                    }
                    if b[0] != b'\r' {
                        line.push(b[0]);
                    }
                }
                String::from_utf8_lossy(&line).into_owned()
            }
        }
    }

    #[inline]
    fn write_all_bytes(&mut self, buf: &[u8]) {
        if let FileEntry::Disk { file, .. } = self {
            let _ = file.write_all(buf);
        }
    }
}

struct DirEntryIter {
    entries: Vec<String>,
    pos: usize,
}

pub struct StdApiState {
    game_dir: PathBuf,
    start_time: Instant,
    rng_state: u32,
    banks: HashMap<u32, BankEntry>,
    next_bank: u32,
    files: HashMap<u32, FileEntry>,
    next_file: u32,
    dirs: HashMap<u32, DirEntryIter>,
    next_dir: u32,
    audio: AudioEngine,
    movie_open: bool,
    clipboard: String,
    cam_matrix_buf: u32,
    error_msgs: [String; 32],
    pub unhandled_foreigns: HashMap<String, usize>,
}

impl StdApiState {
    pub fn new(game_dir: PathBuf, headless: bool) -> Self {
        Self {
            game_dir,
            start_time: Instant::now(),
            rng_state: 0x1234_5678,
            banks: HashMap::new(),
            next_bank: 1,
            files: HashMap::new(),
            next_file: 1,
            dirs: HashMap::new(),
            next_dir: 1,
            audio: AudioEngine::new(headless),
            movie_open: false,
            clipboard: String::new(),
            cam_matrix_buf: 0,
            error_msgs: std::array::from_fn(|_| String::new()),
            unhandled_foreigns: HashMap::new(),
        }
    }

    fn next_rand_f32(&mut self) -> f32 {
        // Blitz3D Park-Miller LCG
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x.max(1);
        (x & 0x00FF_FFFF) as f32 / 16777216.0
    }

    /// Dispatches any `_f<name>` foreign Blitz3D function with pre-resolved signature
    /// (zero runtime `foreign_sig()` lookups!).
    pub fn dispatch_foreign_resolved(
        &mut self,
        name: &str,
        ret_kind: Ret,
        arg_sig: &str,
        has_str_arg: bool,
        raw_args: &[u32],
        mem: &mut VmMem,
        scene: &mut SceneState,
        vk: &mut VkRenderer,
        input: &mut InputState,
        cfg: &RunConfig,
    ) -> (u32, Option<f32>, u32, bool) {
        let pop_bytes = (arg_sig.len() * 4) as u32;

        let mut s_args: [String; 4] = [const { String::new() }; 4];
        let mut s_extra: Vec<String> = Vec::new();
        let mut s_count = 0usize;
        let mut s_map = [usize::MAX; 16];
        if has_str_arg {
            for (i, b) in arg_sig.bytes().enumerate().take(16) {
                if b == b's' {
                    let val = mem.take_str(raw_args[i]);
                    s_map[i] = s_count;
                    if s_count < 4 {
                        s_args[s_count] = val;
                    } else {
                        s_extra.push(val);
                    }
                    s_count += 1;
                }
            }
        }

        let ai = |i: usize| -> i32 { raw_args.get(i).copied().unwrap_or(0) as i32 };
        let au = |i: usize| -> u32 { raw_args.get(i).copied().unwrap_or(0) };
        let af = |i: usize| -> f32 { f32::from_bits(raw_args.get(i).copied().unwrap_or(0)) };
        let astr = |i: usize| -> &str {
            let idx = s_map[i];
            if idx < 4 {
                s_args[idx].as_str()
            } else if idx != usize::MAX {
                s_extra[idx - 4].as_str()
            } else {
                ""
            }
        };

        let mut halt = false;
        let mut out_eax = 0u32;
        let mut out_flt: Option<f32> = None;

        macro_rules! ret_f {
            ($val:expr) => {{
                let f: f32 = $val;
                out_eax = f.to_bits();
                out_flt = Some(f);
            }};
        }
        macro_rules! ret_s {
            ($val:expr) => {{
                out_eax = mem.alloc_str($val);
            }};
        }

        match name {
            // ======================== MATH ========================
            "sin" => ret_f!(af(0).to_radians().sin()),
            "cos" => ret_f!(af(0).to_radians().cos()),
            "tan" => ret_f!(af(0).to_radians().tan()),
            "atan" => ret_f!(af(0).atan().to_degrees()),
            "atan2" => ret_f!(af(0).atan2(af(1)).to_degrees()),
            "sqr" => ret_f!(af(0).max(0.0).sqrt()),
            "floor" => ret_f!(af(0).floor()),
            "ceil" => ret_f!(af(0).ceil()),
            "min" => ret_f!(af(0).min(af(1))),
            "max" => ret_f!(af(0).max(af(1))),
            "clamp" => ret_f!(af(0).clamp(af(1), af(2))),
            "isnan" => out_eax = u32::from(af(0).is_nan()),
            "distance" => {
                // UER custom Blitz3D Distance(x1, x2, y1, y2, z1, z2) takes interleaved coordinate pairs!
                let (dx, dy, dz) = (af(0) - af(1), af(2) - af(3), af(4) - af(5));
                ret_f!((dx * dx + dy * dy + dz * dz).sqrt());
            }
            "distancesquared" => {
                // UER custom Blitz3D DistanceSquared(x1, x2, y1, y2, z1, z2) takes interleaved coordinate pairs!
                let (dx, dy, dz) = (af(0) - af(1), af(2) - af(3), af(4) - af(5));
                ret_f!(dx * dx + dy * dy + dz * dz);
            }
            "seedrnd" => {
                self.rng_state = au(0).max(1);
            }
            "rnd" => {
                let (a, b) = (af(0), af(1));
                let r = self.next_rand_f32();
                ret_f!(a + r * (b - a));
            }
            "rand" => {
                let (from, to) = (ai(0), ai(1));
                let (lo, hi) = if from <= to { (from, to) } else { (to, from) };
                let span = (hi as i64 - lo as i64 + 1).max(1) as u64;
                let r = (self.next_rand_f32() * span as f32) as u64 % span;
                out_eax = (lo as i64 + r as i64) as i32 as u32;
            }

            // ======================== STRINGS ========================
            "len" => out_eax = astr(0).len() as u32,
            "lower" => ret_s!(astr(0).to_ascii_lowercase()),
            "upper" => ret_s!(astr(0).to_ascii_uppercase()),
            "trim" => ret_s!(astr(0).trim().to_owned()),
            "left" => {
                let n = ai(1).max(0) as usize;
                let s = astr(0);
                if s.is_ascii() {
                    ret_s!(s[..n.min(s.len())].to_owned());
                } else {
                    ret_s!(s.chars().take(n).collect());
                }
            }
            "right" => {
                let n = ai(1).max(0) as usize;
                let s = astr(0);
                if s.is_ascii() {
                    let start = s.len().saturating_sub(n);
                    ret_s!(s[start..].to_owned());
                } else {
                    let chars: Vec<char> = s.chars().collect();
                    let start = chars.len().saturating_sub(n);
                    ret_s!(chars[start..].iter().collect());
                }
            }
            "mid" => {
                let start = (ai(1).max(1) - 1) as usize;
                let count = ai(2);
                let s = astr(0);
                if s.is_ascii() {
                    if start >= s.len() {
                        ret_s!(String::new());
                    } else if count < 0 {
                        ret_s!(s[start..].to_owned());
                    } else {
                        let end = (start + count as usize).min(s.len());
                        ret_s!(s[start..end].to_owned());
                    }
                } else {
                    let chars: Vec<char> = s.chars().collect();
                    if start >= chars.len() {
                        ret_s!(String::new());
                    } else if count < 0 {
                        ret_s!(chars[start..].iter().collect());
                    } else {
                        let end = (start + count as usize).min(chars.len());
                        ret_s!(chars[start..end].iter().collect());
                    }
                }
            }
            "instr" => {
                let hay = astr(0);
                let needle = astr(1);
                let from = (ai(2).max(1) - 1) as usize;
                if from <= hay.len()
                    && let Some(pos) = hay[from..].find(needle)
                {
                    out_eax = (from + pos + 1) as u32;
                }
            }
            "replace" => ret_s!(astr(0).replace(astr(1), astr(2))),
            "string" => {
                let n = ai(1).clamp(0, 65536) as usize;
                ret_s!(astr(0).repeat(n));
            }
            "chr" => {
                let b = (ai(0) & 0xFF) as u8;
                ret_s!((b as char).to_string());
            }
            "asc" => {
                out_eax = astr(0).bytes().next().unwrap_or(0) as u32;
            }
            "converttoutf8" | "converttoansi" => ret_s!(astr(0).to_owned()),

            // ======================== SYSTEM & TIME ========================
            "millisecs" => {
                out_eax = if cfg.headless {
                    (vk.frames_rendered as u32).saturating_mul(16).saturating_add(100)
                } else {
                    self.start_time.elapsed().as_millis() as u32
                };
            }
            "delay" => {
                let ms = ai(0).clamp(0, 100) as u64;
                if !cfg.headless && ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            "currentdate" => ret_s!(format_current_date()),
            "currenttime" => ret_s!("12:00:00".to_owned()),
            "apptitle" => vk.set_window_title(astr(0)),
            "initerrormsgs" | "execfile" => {}
            "seterrormsg" => {
                let slot = ai(0);
                let msg = astr(1);
                if cfg.trace_calls && slot >= 10 {
                    eprintln!("[ErrorMsg #{slot}] {msg}");
                }
                if (0..32).contains(&slot) {
                    let entry = &mut self.error_msgs[slot as usize];
                    entry.clear();
                    entry.push_str(msg);
                }
            }
            "end" => {
                halt = true;
            }
            "runtimeerror" | "memoryaccessviolation" => {
                eprintln!("[Blitz3D RuntimeError] {}", astr(0));
                for (k, v) in self.error_msgs.iter().enumerate() {
                    if !v.is_empty() {
                        eprintln!("  [ErrorMsg #{k}] {v}");
                    }
                }
                halt = true;
            }
            "getenv" => {
                let key = astr(0);
                let mut val = std::env::var(key).ok().or_else(|| {
                    std::env::vars()
                        .find(|(k, _)| k.eq_ignore_ascii_case(key))
                        .map(|(_, v)| v)
                }).unwrap_or_default();
                if val.is_empty()
                    && (key.eq_ignore_ascii_case("TEMP") || key.eq_ignore_ascii_case("TMP"))
                {
                    val = std::env::temp_dir()
                        .to_string_lossy()
                        .trim_end_matches(['/', '\\'])
                        .to_owned();
                }
                ret_s!(val);
            }
            "systemproperty" => {
                let key = astr(0).to_ascii_lowercase();
                let val = match key.as_str() {
                    "appdir" => format!("{}/", self.game_dir.display()),
                    "tempdir" => {
                        let mut s = std::env::temp_dir().to_string_lossy().into_owned();
                        if !s.ends_with(['/', '\\']) {
                            s.push(std::path::MAIN_SEPARATOR);
                        }
                        s
                    }
                    "apphwnd" | "appinstance" | "direct3d7" | "direct3ddevice7" | "directdraw7" => {
                        "1".into()
                    }
                    _ => String::new(),
                };
                ret_s!(val);
            }
            "getuserlanguage" => ret_s!("en".to_owned()),
            "runningonwine" => out_eax = 0,
            "totalphys" => out_eax = 16 * 1024,
            "availphys" => out_eax = 8 * 1024,
            "totalvidmem" => out_eax = 16 * 1024,
            "availvidmem" => out_eax = 12 * 1024,
            "getclipboardcontents" => ret_s!(self.clipboard.clone()),
            "setclipboardcontents" => self.clipboard = astr(0).to_owned(),

            // ======================== BANKS ========================
            "createbank" => {
                let sz = ai(0).max(0) as usize;
                let addr = mem.alloc_heap(sz.max(4));
                let id = self.next_bank;
                self.next_bank += 1;
                self.banks.insert(id, BankEntry { vm_addr: addr, size: sz });
                out_eax = id;
            }
            "freebank" => {
                self.banks.remove(&au(0));
            }
            "bankpointer" => {
                out_eax = self.banks.get(&au(0)).map_or(0, |b| b.vm_addr);
            }
            "pokefloat" => {
                if let Some(b) = self.banks.get(&au(0)) {
                    let off = ai(1).max(0) as usize;
                    if off + 4 <= b.size {
                        mem.write_u32(b.vm_addr + off as u32, au(2));
                    }
                }
            }

            // ======================== FILES & DIRS ========================
            "filetype" => {
                let raw_name = astr(0);
                let p = resolve_game_path(&self.game_dir, raw_name);
                out_eax = if p.is_file() {
                    1
                } else if p.is_dir() {
                    2
                } else if let Some(ref pak) = scene.pak {
                    let pt = pak.file_type(raw_name);
                    if pt != 0 {
                        pt
                    } else if is_builtin_emulated_dll(raw_name) {
                        1
                    } else {
                        0
                    }
                } else if is_builtin_emulated_dll(raw_name) {
                    1
                } else {
                    0
                };
            }
            "filesize" => {
                let raw_name = astr(0);
                let p = resolve_game_path(&self.game_dir, raw_name);
                out_eax = fs::metadata(&p)
                    .ok()
                    .map(|m| m.len() as u32)
                    .or_else(|| scene.pak.as_ref().and_then(|pak| pak.file_size(raw_name)).map(|s| s as u32))
                    .unwrap_or_else(|| if is_builtin_emulated_dll(raw_name) { 65536 } else { 0 });
            }
            "fileextension" => {
                let ext = std::path::Path::new(astr(0))
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_owned();
                ret_s!(ext);
            }
            "readfile" => {
                let raw_name = astr(0);
                let data_opt = if let Some(ref pak) = scene.pak
                    && let Some(raw) = pak.get_raw(raw_name)
                {
                    Some(raw.into_owned())
                } else {
                    let p = resolve_game_path(&self.game_dir, raw_name);
                    fs::read(&p).ok()
                };
                if let Some(data) = data_opt {
                    let id = self.next_file;
                    self.next_file += 1;
                    self.files.insert(id, FileEntry::Mem { data, pos: 0 });
                    out_eax = id;
                }
            }
            "writefile" => {
                let raw = astr(0).to_owned();
                let p = resolve_game_path(&self.game_dir, &raw);
                if let Some(par) = p.parent() {
                    let _ = fs::create_dir_all(par);
                }
                let file_res = File::create(&p).or_else(|_| {
                    let rel = raw.replace('\\', "/");
                    let tmp = std::env::temp_dir().join("uerdecomp_overlay").join(rel.trim_start_matches('/'));
                    if let Some(par) = tmp.parent() {
                        let _ = fs::create_dir_all(par);
                    }
                    File::create(&tmp)
                });
                if let Ok(f) = file_res {
                    let id = self.next_file;
                    self.next_file += 1;
                    self.files.insert(id, FileEntry::Disk { file: f, len: 0 });
                    out_eax = id;
                }
            }
            "openfile" => {
                let raw_name = astr(0);
                let p = resolve_game_path(&self.game_dir, raw_name);
                let file_res = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&p)
                    .or_else(|_| File::open(&p));
                if let Ok(f) = file_res {
                    let len = f.metadata().map_or(0, |m| m.len());
                    let id = self.next_file;
                    self.next_file += 1;
                    self.files.insert(id, FileEntry::Disk { file: f, len });
                    out_eax = id;
                } else if let Some(ref pak) = scene.pak
                    && let Some(raw) = pak.get_raw(raw_name)
                {
                    let id = self.next_file;
                    self.next_file += 1;
                    self.files.insert(
                        id,
                        FileEntry::Mem {
                            data: raw.into_owned(),
                            pos: 0,
                        },
                    );
                    out_eax = id;
                }
            }
            "closefile" => {
                self.files.remove(&au(0));
            }
            "eof" => {
                out_eax = u32::from(self.files.get_mut(&au(0)).map_or(true, FileEntry::is_eof));
            }
            "readbyte" => {
                if let Some(fe) = self.files.get_mut(&au(0))
                    && let Some(b) = fe.read_u8()
                {
                    out_eax = b as u32;
                }
            }
            "readint" => {
                if let Some(fe) = self.files.get_mut(&au(0))
                    && let Some(v) = fe.read_u32_le()
                {
                    out_eax = v;
                }
            }
            "readfloat" => {
                let val = self
                    .files
                    .get_mut(&au(0))
                    .and_then(FileEntry::read_u32_le)
                    .map_or(0.0, f32::from_bits);
                ret_f!(val);
            }
            "readstring" => {
                let mut s = String::new();
                if let Some(fe) = self.files.get_mut(&au(0))
                    && let Some(raw_len) = fe.read_u32_le()
                {
                    let len = raw_len.min(1_048_576) as usize;
                    if let Some(buf) = fe.read_exact_vec(len) {
                        s = String::from_utf8_lossy(&buf).into_owned();
                    }
                }
                ret_s!(s);
            }
            "readline" => {
                let s = self
                    .files
                    .get_mut(&au(0))
                    .map(FileEntry::read_line_string)
                    .unwrap_or_default();
                ret_s!(s);
            }
            "writebyte" => {
                if let Some(fe) = self.files.get_mut(&au(0)) {
                    fe.write_all_bytes(&[(ai(1) & 0xFF) as u8]);
                }
            }
            "writeint" => {
                if let Some(fe) = self.files.get_mut(&au(0)) {
                    fe.write_all_bytes(&au(1).to_le_bytes());
                }
            }
            "writefloat" => {
                if let Some(fe) = self.files.get_mut(&au(0)) {
                    fe.write_all_bytes(&af(1).to_le_bytes());
                }
            }
            "writestring" => {
                if let Some(fe) = self.files.get_mut(&au(0)) {
                    let s = astr(1).as_bytes();
                    fe.write_all_bytes(&(s.len() as u32).to_le_bytes());
                    fe.write_all_bytes(s);
                }
            }
            "readdir" => {
                let raw_dir = astr(0);
                let p = resolve_game_path(&self.game_dir, raw_dir);
                let mut entries = vec![".".to_owned(), "..".to_owned()];
                let mut seen: std::collections::HashSet<String> =
                    [".".to_owned(), "..".to_owned()].into_iter().collect();
                if let Ok(rd) = fs::read_dir(&p) {
                    for e in rd.flatten() {
                        if let Some(name) = e.file_name().to_str()
                            && seen.insert(name.to_ascii_lowercase())
                        {
                            entries.push(name.to_owned());
                        }
                    }
                }
                if let Some(ref pak) = scene.pak {
                    for (name, _is_dir) in pak.list_dir(raw_dir) {
                        if seen.insert(name.to_ascii_lowercase()) {
                            entries.push(name);
                        }
                    }
                }
                let id = self.next_dir;
                self.next_dir += 1;
                self.dirs.insert(id, DirEntryIter { entries, pos: 0 });
                out_eax = id;
            }
            "nextfile" => {
                let s = if let Some(d) = self.dirs.get_mut(&au(0)) {
                    if d.pos < d.entries.len() {
                        let v = d.entries[d.pos].clone();
                        d.pos += 1;
                        v
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                };
                ret_s!(s);
            }
            "closedir" => {
                self.dirs.remove(&au(0));
            }
            "createdir" => {
                let _ = fs::create_dir_all(resolve_game_path(&self.game_dir, astr(0)));
            }
            "deletedir" | "deletefolder" => {
                let _ = fs::remove_dir_all(resolve_game_path(&self.game_dir, astr(0)));
            }
            "deletefile" => {
                let raw_name = astr(0);
                let norm_key = crate::pak::normalize_pak_path(raw_name);
                scene.tex_file_cache.retain(|(k, _), _| k != &norm_key);
                let _ = fs::remove_file(resolve_game_path(&self.game_dir, raw_name));
            }
            "copyfile" => {
                let src_raw = astr(0);
                let dst_raw = astr(1);
                let src = resolve_game_path(&self.game_dir, src_raw);
                let dst = resolve_game_path(&self.game_dir, dst_raw);
                if let Some(par) = dst.parent() {
                    let _ = fs::create_dir_all(par);
                }
                if fs::copy(&src, &dst).is_err()
                    && let Some(ref pak) = scene.pak
                {
                    if let Some(raw) = pak.get_raw(src_raw) {
                        let _ = fs::write(&dst, raw.as_ref());
                    } else if let Some(tex) = pak.get_cooked_texture(src_raw)
                        && let Some(img) = image::RgbaImage::from_raw(
                            tex.header.width,
                            tex.header.height,
                            tex.decode_rgba(),
                        )
                    {
                        let _ = save_rgba_image(&dst, &img);
                    }
                }
            }
            "downloadfile" | "unzip" => out_eax = 0,

            // ======================== DISPLAY & 2D GRAPHICS ========================
            "countgfxdrivers" => out_eax = 1,
            "gfxdrivername" => ret_s!("Vulkan 1.4 DescriptorHeap".to_owned()),
            "setgfxdriver" => {}
            "countgfxmodes3d" => out_eax = vk.gfx_modes.len() as u32,
            "gfxmodewidth" => {
                let idx = (ai(0) - 1).max(0) as usize;
                out_eax = vk.gfx_modes.get(idx).map_or(vk.desktop_size.0, |m| m.0);
            }
            "gfxmodeheight" => {
                let idx = (ai(0) - 1).max(0) as usize;
                out_eax = vk.gfx_modes.get(idx).map_or(vk.desktop_size.1, |m| m.1);
            }
            "desktopwidth" => out_eax = vk.desktop_size.0,
            "desktopheight" => out_eax = vk.desktop_size.1,
            "graphics3d" => {
                let w = (ai(0) as u32).max(64);
                let h = (ai(1) as u32).max(64);
                scene.screen_w = w;
                scene.screen_h = h;
                if let Some(b) = scene.buffers.get_mut(&scene.backbuffer_handle) {
                    b.width = w;
                    b.height = h;
                }
                if let Err(e) = vk.resize_targets(w, h) {
                    eprintln!("[Vk1.4] resize_targets({w}x{h}) error: {e}");
                    vk.set_logical_size(w, h);
                }
            }
            "endgraphics" => {}
            "graphicslevel" => scene.graphics_level = ai(0),
            "getgraphicslevel" => out_eax = scene.graphics_level as u32,
            "backbuffer" => out_eax = scene.backbuffer_handle,
            "graphicsbuffer" => out_eax = scene.cur_buffer,
            "setbuffer" => {
                scene.cur_buffer = au(0);
                out_eax = 1;
            }
            "bufferwidth" => {
                out_eax = scene
                    .buffers
                    .get(&au(0))
                    .map_or(scene.screen_w, |b| b.width);
            }
            "bufferheight" => {
                out_eax = scene
                    .buffers
                    .get(&au(0))
                    .map_or(scene.screen_h, |b| b.height);
            }
            "color" => {
                scene.cur_color = [
                    ai(0).clamp(0, 255) as u8,
                    ai(1).clamp(0, 255) as u8,
                    ai(2).clamp(0, 255) as u8,
                    ai(3).clamp(0, 255) as u8,
                ];
            }
            "clscolor" => {
                scene.cls_color = [
                    ai(0).clamp(0, 255) as u8,
                    ai(1).clamp(0, 255) as u8,
                    ai(2).clamp(0, 255) as u8,
                    ai(3).clamp(0, 255) as u8,
                ];
                if scene.cur_buffer == scene.backbuffer_handle {
                    vk.clear_color = [
                        scene.cls_color[0] as f32 / 255.0,
                        scene.cls_color[1] as f32 / 255.0,
                        scene.cls_color[2] as f32 / 255.0,
                        1.0,
                    ];
                }
            }
            "cls" => {
                if scene.cur_buffer == scene.backbuffer_handle {
                    vk.draw_queue.clear();
                } else if let Some(tid) = scene.buffers.get(&scene.cur_buffer).and_then(|b| b.tex_handle)
                    && let Some(t) = scene.textures.get_mut(&tid)
                    && t.flags == 3
                {
                    // Zero-allocation solid overlay fill for BlackOverlay (blink fade) & WhiteOverlay (flags=3, never DX11 RTs):
                    let c = scene.cls_color;
                    t.heap_idx = if c[0] < 16 && c[1] < 16 && c[2] < 16 {
                        vk.black_tex_idx
                    } else {
                        vk.white_tex_idx
                    };
                    t.drawable_rt = true;
                }
            }
            "colorred" => out_eax = scene.cur_color[0] as u32,
            "colorgreen" => out_eax = scene.cur_color[1] as u32,
            "colorblue" => out_eax = scene.cur_color[2] as u32,
            "getcolor" => {
                let argb = scene.read_pixel_fast(ai(0), ai(1), 0);
                scene.cur_color = [
                    ((argb >> 16) & 0xFF) as u8,
                    ((argb >> 8) & 0xFF) as u8,
                    (argb & 0xFF) as u8,
                    ((argb >> 24) & 0xFF) as u8,
                ];
            }
            "lockbuffer" | "unlockbuffer" => {}
            "writepixelfast" => scene.write_pixel_fast(ai(0), ai(1), au(2), au(3)),
            "readpixelfast" => out_eax = scene.read_pixel_fast(ai(0), ai(1), au(2)),
            "rect" | "oval" => {
                let (x, y, w, h) = (ai(0) as f32, ai(1) as f32, ai(2) as f32, ai(3) as f32);
                let solid = ai(4) != 0;
                if solid {
                    scene.queue_rect(vk, x, y, w, h);
                } else {
                    scene.queue_rect(vk, x, y, w, 1.0);
                    scene.queue_rect(vk, x, y + h - 1.0, w, 1.0);
                    scene.queue_rect(vk, x, y, 1.0, h);
                    scene.queue_rect(vk, x + w - 1.0, y, 1.0, h);
                }
            }
            "line" => {
                let (x1, y1, x2, y2) = (ai(0) as f32, ai(1) as f32, ai(2) as f32, ai(3) as f32);
                scene.queue_rect(
                    vk,
                    x1.min(x2),
                    y1.min(y2),
                    (x2 - x1).abs().max(1.0),
                    (y2 - y1).abs().max(1.0),
                );
            }
            "loadfont" => {
                let font = RasterizedFont::load(
                    vk,
                    &self.game_dir,
                    scene.pak.as_deref(),
                    astr(0),
                    ai(1).max(6),
                );
                out_eax = scene.alloc_font(font);
            }
            "setfont" => scene.cur_font = au(0),
            "freefont" => {
                scene.fonts.remove(&au(0));
            }
            "fontheight" => {
                out_eax = scene
                    .fonts
                    .get(&scene.cur_font)
                    .map_or(14, |f| f.glyph_height) as u32;
            }
            "fontwidth" => {
                out_eax = scene
                    .fonts
                    .get(&scene.cur_font)
                    .map_or(8, |f| f.max_width) as u32;
            }
            "stringwidth" => {
                let s = astr(0);
                let w = scene
                    .fonts
                    .get(&scene.cur_font)
                    .map_or_else(|| (s.chars().count() as i32) * 8, |f| f.string_width(s));
                out_eax = w.max(0) as u32;
            }
            "stringheight" => {
                out_eax = scene
                    .fonts
                    .get(&scene.cur_font)
                    .map_or(14, |f| f.glyph_height) as u32;
            }
            "text" => {
                let s = astr(2);
                if !s.is_empty() {
                    let color = [
                        scene.cur_color[0] as f32 / 255.0,
                        scene.cur_color[1] as f32 / 255.0,
                        scene.cur_color[2] as f32 / 255.0,
                        scene.cur_color[3] as f32 / 255.0,
                    ];
                    if let Some(font) = scene.fonts.get(&scene.cur_font) {
                        font.queue_text(
                            vk,
                            scene.screen_w,
                            scene.screen_h,
                            color,
                            ai(0),
                            ai(1),
                            s,
                            ai(3) != 0,
                            ai(4) != 0,
                        );
                    } else {
                        let fallback = RasterizedFont::fallback(vk, "default", 16);
                        fallback.queue_text(
                            vk,
                            scene.screen_w,
                            scene.screen_h,
                            color,
                            ai(0),
                            ai(1),
                            s,
                            ai(3) != 0,
                            ai(4) != 0,
                        );
                    }
                }
            }
            "flip" => {
                if let Err(e) = vk.render_frame() {
                    eprintln!("[Vk1.4] render_frame error: {e}");
                }
                if let Some(dump_path) = &cfg.dump_frame
                    && (vk.frames_rendered == cfg.max_frames || cfg.max_frames == 0)
                    && let Err(e) = vk.save_frame_png(dump_path)
                {
                    eprintln!("[Vk1.4] save_frame_png error: {e}");
                }
                vk.pump_window_events(input);
                input.begin_frame(vk.frames_rendered);
                if input.close_requested {
                    halt = true;
                }
            }

            // ======================== IMAGES ========================
            "loadimage" => {
                out_eax = scene.load_image_file(vk, &self.game_dir, astr(0));
            }
            "loadanimimage" => {
                out_eax = scene.load_anim_image_file(
                    vk,
                    &self.game_dir,
                    astr(0),
                    ai(1).max(1) as u32,
                    ai(2).max(1) as u32,
                    ai(3).max(0) as u32,
                    ai(4).max(1) as u32,
                );
            }
            "createimage" => {
                let w = ai(0).max(1) as u32;
                let h = ai(1).max(1) as u32;
                let tid = scene.create_empty_texture(vk, w, h, 2);
                if let Some(t) = scene.textures.get_mut(&tid) {
                    t.is_image_tex = true;
                }
                out_eax = scene.alloc_image(crate::runtime::scene::ImageRes {
                    width: w,
                    height: h,
                    handle: [0.0, 0.0],
                    mask_rgb: None,
                    frames: vec![tid],
                    frame_w: w,
                    frame_h: h,
                    angle_deg: 0.0,
                });
            }
            "freeimage" => {
                scene.images.remove(&au(0));
            }
            "imagewidth" => out_eax = scene.images.get(&au(0)).map_or(1, |i| i.width),
            "imageheight" => out_eax = scene.images.get(&au(0)).map_or(1, |i| i.height),
            "handleimage" => {
                if let Some(i) = scene.images.get_mut(&au(0)) {
                    i.handle = [ai(1) as f32, ai(2) as f32];
                }
            }
            "midhandle" => {
                if let Some(i) = scene.images.get_mut(&au(0)) {
                    i.handle = [i.width as f32 * 0.5, i.height as f32 * 0.5];
                }
            }
            "maskimage" => {
                if let Some(i) = scene.images.get_mut(&au(0)) {
                    i.mask_rgb = Some([ai(1) as u8, ai(2) as u8, ai(3) as u8]);
                }
            }
            "resizeimage" => {
                if let Some(i) = scene.images.get_mut(&au(0)) {
                    i.width = ai(1).max(1) as u32;
                    i.height = ai(2).max(1) as u32;
                }
            }
            "scaleimage" => {
                if let Some(i) = scene.images.get_mut(&au(0)) {
                    i.width = ((i.width as f32) * af(1).abs()).max(1.0) as u32;
                    i.height = ((i.height as f32) * af(2).abs()).max(1.0) as u32;
                }
            }
            "rotateimage" => {
                if let Some(img) = scene.images.get_mut(&au(0)) {
                    img.angle_deg = af(1);
                }
            }
            "imagebuffer" => {
                if let Some((w, h, tid)) = scene.images.get(&au(0)).map(|img| {
                    (
                        img.width,
                        img.height,
                        img.frames.get(ai(1).max(0) as usize).copied(),
                    )
                }) {
                    out_eax = scene.alloc_buffer(BufferRes {
                        width: w,
                        height: h,
                        tex_handle: tid,
                    });
                }
            }
            "drawimage" | "drawblock" => {
                scene.queue_draw_image(
                    vk,
                    au(0),
                    ai(1) as f32,
                    ai(2) as f32,
                    ai(3).max(0) as usize,
                    ai(4) != 0,
                    None,
                );
            }
            "drawblockrect" => {
                scene.queue_draw_image(
                    vk,
                    au(0),
                    ai(1) as f32,
                    ai(2) as f32,
                    ai(7).max(0) as usize,
                    ai(8) != 0,
                    Some([ai(3) as f32, ai(4) as f32, ai(5) as f32, ai(6) as f32]),
                );
            }
            "drawbuffer" => {
                scene.queue_draw_buffer(
                    vk,
                    au(0),
                    ai(1) as f32,
                    ai(2) as f32,
                    ai(3) as f32,
                    ai(4) as f32,
                    ai(5),
                    None,
                );
            }
            "drawbufferrect" => {
                scene.queue_draw_buffer(
                    vk,
                    au(0),
                    ai(1) as f32,
                    ai(2) as f32,
                    ai(3) as f32,
                    ai(4) as f32,
                    ai(9),
                    Some([ai(5) as f32, ai(6) as f32, ai(7) as f32, ai(8) as f32]),
                );
            }
            "copyrect" => {
                let dst_buf = if au(7) == 0 { scene.cur_buffer } else { au(7) };
                let src_buf = if au(6) == 0 { scene.cur_buffer } else { au(6) };
                if dst_buf == scene.backbuffer_handle && src_buf != scene.backbuffer_handle {
                    scene.queue_draw_buffer(
                        vk,
                        src_buf,
                        ai(4) as f32,
                        ai(5) as f32,
                        ai(2) as f32,
                        ai(3) as f32,
                        1,
                        Some([ai(0) as f32, ai(1) as f32, ai(2) as f32, ai(3) as f32]),
                    );
                } else if src_buf == scene.backbuffer_handle && dst_buf != scene.backbuffer_handle {
                    // Capture BackBuffer -> TextureBuffer (used by SCP:CB ArkBlur wake-up & stamina blur!)
                    if let Some(tid) = scene.buffers.get(&dst_buf).and_then(|b| b.tex_handle)
                        && let Some(t) = scene.textures.get_mut(&tid)
                    {
                        vk.has_backbuffer_capture = true;
                        t.heap_idx = vk.prev_color_att.heap_idx;
                        t.drawable_rt = true;
                    }
                }
            }
            "copyrectstretch" => {
                let dst_buf = if au(9) == 0 { scene.cur_buffer } else { au(9) };
                let src_buf = if au(8) == 0 { scene.cur_buffer } else { au(8) };
                if dst_buf == scene.backbuffer_handle && src_buf != scene.backbuffer_handle {
                    scene.queue_draw_buffer(
                        vk,
                        src_buf,
                        ai(4) as f32,
                        ai(5) as f32,
                        ai(6) as f32,
                        ai(7) as f32,
                        1,
                        Some([ai(0) as f32, ai(1) as f32, ai(2) as f32, ai(3) as f32]),
                    );
                } else if src_buf == scene.backbuffer_handle && dst_buf != scene.backbuffer_handle {
                    if let Some(tid) = scene.buffers.get(&dst_buf).and_then(|b| b.tex_handle)
                        && let Some(t) = scene.textures.get_mut(&tid)
                    {
                        vk.has_backbuffer_capture = true;
                        t.heap_idx = vk.prev_color_att.heap_idx;
                        t.drawable_rt = true;
                    }
                } else if src_buf != scene.backbuffer_handle && dst_buf != scene.backbuffer_handle {
                    // Propagate cubemap descriptor across CopyRectStretch (_fsetglobalenvironment / _floadcubetexture)
                    let src_cube = scene
                        .buffers
                        .get(&src_buf)
                        .and_then(|b| b.tex_handle)
                        .and_then(|tid| scene.textures.get(&tid))
                        .map_or(0, |t| t.cube_heap_idx);
                    if src_cube != 0
                        && let Some(dtid) = scene.buffers.get(&dst_buf).and_then(|b| b.tex_handle)
                        && let Some(dt) = scene.textures.get_mut(&dtid)
                    {
                        dt.cube_heap_idx = src_cube;
                        scene.env_cube_idx = src_cube;
                    }
                }
            }
            "savebuffer" => {
                let bid = au(0);
                let raw_path = astr(1).to_owned();
                let out_path = resolve_game_path(&self.game_dir, &raw_path);
                if let Some(par) = out_path.parent() {
                    let _ = fs::create_dir_all(par);
                }
                let norm_key = crate::pak::normalize_pak_path(&raw_path);
                scene.tex_file_cache.retain(|(k, _), _| k != &norm_key);
                if bid == scene.backbuffer_handle {
                    out_eax = u32::from(vk.save_frame_png(&out_path).is_ok());
                } else if let Some(tid) = scene.buffers.get(&bid).and_then(|b| b.tex_handle)
                    && let Some(t) = scene.textures.get(&tid)
                {
                    let rgba_buf = if !t.cpu_rgba.is_empty() {
                        t.cpu_rgba.clone()
                    } else if let Some(ref pak) = scene.pak
                        && let Some(ct) = pak.get_cooked_texture(&t.name)
                    {
                        ct.decode_rgba()
                    } else {
                        vec![0u8; (t.width.max(1) * t.height.max(1) * 4) as usize]
                    };
                    if let Some(img) = image::RgbaImage::from_raw(t.width.max(1), t.height.max(1), rgba_buf) {
                        out_eax = u32::from(save_rgba_image(&out_path, &img).is_ok());
                    }
                }
            }
            // OpenMovie must return a valid handle (else UER throws RuntimeError);
            // DrawMovie returns 0 and expires the movie-sync channel so unplayable WMV logos
            // skip cleanly straight to the real startup loading screen!
            "openmovie" => {
                self.movie_open = true;
                out_eax = 1;
            }
            "drawmovie" => {
                if self.movie_open {
                    self.audio.stop_all_channels();
                }
                out_eax = 0;
            }
            "closemovie" => {
                self.movie_open = false;
                out_eax = 0;
            }

            // ======================== TEXTURES & BRUSHES & EFFECTS ========================
            "loadtexture" => {
                out_eax = scene.load_texture_file(vk, &self.game_dir, astr(0), ai(1));
            }
            "loadanimtexture" => {
                out_eax = scene.load_texture_file(vk, &self.game_dir, astr(0), ai(1));
            }
            "createtexture" => {
                out_eax = scene.create_empty_texture(
                    vk,
                    ai(0).max(1) as u32,
                    ai(1).max(1) as u32,
                    ai(2),
                );
            }
            "freetexture" => {
                scene.release_texture(au(0));
            }
            "texturewidth" => out_eax = scene.textures.get(&au(0)).map_or(1, |t| t.width),
            "textureheight" => out_eax = scene.textures.get(&au(0)).map_or(1, |t| t.height),
            "texturename" => {
                let s = scene
                    .textures
                    .get(&au(0))
                    .map(|t| t.name.clone())
                    .unwrap_or_default();
                ret_s!(s);
            }
            "textureblend" => {
                if let Some(t) = scene.textures.get_mut(&au(0)) {
                    t.blend = ai(1);
                }
            }
            "texturecoords" => {
                if let Some(t) = scene.textures.get_mut(&au(0)) {
                    t.coords = ai(1);
                }
            }
            "scaletexture" => {
                if let Some(t) = scene.textures.get_mut(&au(0)) {
                    t.scale = [af(1), af(2)];
                }
            }
            "positiontexture" => {
                if let Some(t) = scene.textures.get_mut(&au(0)) {
                    t.pos = [af(1), af(2)];
                }
            }
            "texturebuffer" => {
                out_eax = scene.texture_buffer_handle(au(0));
            }
            "activetextures" => out_eax = scene.textures.len() as u32,
            "textureanisotropic" => scene.texture_aniso = ai(0),
            "texturedivisor" => scene.texture_divisor = ai(0).max(1),
            "texturelodbias" | "setcubeface" => {}
            "createbrush" => {
                out_eax = scene.alloc_brush(BrushRes {
                    color: [af(0) / 255.0, af(1) / 255.0, af(2) / 255.0, 1.0],
                    ..Default::default()
                });
            }
            "loadbrush" => {
                let tid = scene.load_texture_file(vk, &self.game_dir, astr(0), ai(1));
                if tid != 0 {
                    scene.retain_texture(tid);
                }
                let mut b = BrushRes::default();
                b.textures[0] = tid;
                out_eax = scene.alloc_brush(b);
            }
            "freebrush" => {
                scene.brushes.remove(&au(0));
            }
            "brushtexture" => {
                let tid = au(1);
                let idx = ai(3).clamp(0, 7) as usize;
                if let Some(b) = scene.brushes.get_mut(&au(0)) {
                    b.textures[idx] = tid;
                }
                if tid != 0 {
                    scene.retain_texture(tid);
                }
            }
            "getbrushtexture" => {
                let idx = ai(1).clamp(0, 7) as usize;
                let tid = scene.brushes.get(&au(0)).map_or(0, |b| b.textures[idx]);
                if tid != 0 {
                    scene.retain_texture(tid);
                }
                out_eax = tid;
            }
            "brushblend" => {
                if let Some(b) = scene.brushes.get_mut(&au(0)) {
                    b.blend = au(1);
                }
            }
            "brushfx" => {
                if let Some(b) = scene.brushes.get_mut(&au(0)) {
                    b.fx = au(1);
                }
            }
            "brushshininess" => {
                if let Some(b) = scene.brushes.get_mut(&au(0)) {
                    b.shininess = af(1);
                }
            }
            "brushmaterial" => {
                if let Some(b) = scene.brushes.get_mut(&au(0)) {
                    b.roughness = af(1).clamp(0.0, 1.0);
                    b.metallic = af(2).clamp(0.0, 1.0);
                    b.has_material = true;
                }
            }
            "brusheffect" => {
                if let Some(b) = scene.brushes.get_mut(&au(0)) {
                    b.effect = au(1);
                }
            }
            "loadeffect" => {
                let file = astr(0).to_owned();
                let lf = file.to_ascii_lowercase();
                let is_deferred_skip = lf.contains("shade.fx") || lf.contains("posteffects");
                let id = scene.alloc_effect(EffectRes {
                    file,
                    defs: astr(1).to_owned(),
                    technique: "Main".into(),
                    is_deferred_skip,
                    def_flags: 0,
                    emi_mul: 1.0,
                    floats: HashMap::new(),
                    ints: HashMap::new(),
                    vectors: HashMap::new(),
                    textures: HashMap::new(),
                    matrices: HashMap::new(),
                });
                scene.last_effect_error.clear();
                out_eax = id;
            }
            "effecttechnique" => {
                if let Some(e) = scene.effects.get_mut(&au(0)) {
                    e.technique = astr(1).to_owned();
                }
                out_eax = 1;
            }
            "effectfloat" => {
                if let Some(e) = scene.effects.get_mut(&au(0)) {
                    let k = astr(1).to_owned();
                    let v = af(2);
                    if k.eq_ignore_ascii_case("emissivemultiply") {
                        e.emi_mul = v;
                    }
                    e.floats.insert(k, v);
                }
            }
            "effectint" => {
                if let Some(e) = scene.effects.get_mut(&au(0)) {
                    e.ints.insert(astr(1).to_owned(), ai(2));
                }
            }
            "effectvector" => {
                if let Some(e) = scene.effects.get_mut(&au(0)) {
                    e.vectors
                        .insert(astr(1).to_owned(), [af(2), af(3), af(4), af(5)]);
                }
            }
            "effecttexture" => {
                if let Some(e) = scene.effects.get_mut(&au(0)) {
                    e.textures.insert(astr(1).to_owned(), au(2));
                }
            }
            "effectmatrix" => {
                let ptr = au(2);
                if ptr != 0
                    && let Some(e) = scene.effects.get_mut(&au(0))
                {
                    let mut m = [0.0f32; 16];
                    for (i, slot) in m.iter_mut().enumerate() {
                        *slot = f32::from_bits(mem.read_u32(ptr.wrapping_add((i as u32) * 4)));
                    }
                    e.matrices.insert(astr(1).to_owned(), m);
                }
            }
            "geteffecterror" => ret_s!(scene.last_effect_error.clone()),

            // ======================== 3D ENTITIES & SCENEGRAPH ========================
            "createpivot" => out_eax = scene.alloc_entity(EntityKind::Pivot, au(0)),
            "createcamera" => out_eax = scene.alloc_entity(EntityKind::Camera, au(0)),
            "createmesh" => out_eax = scene.alloc_entity(EntityKind::Mesh, au(0)),
            "createsprite" => out_eax = scene.alloc_entity(EntityKind::Sprite, au(0)),
            "createcube" => out_eax = scene.create_cube(au(0)),
            "createsphere" => out_eax = scene.create_sphere(ai(0), au(1)),
            "loadmesh" | "loadanimmesh" => {
                out_eax = scene.load_mesh_file(vk, &self.game_dir, astr(0), au(1));
            }
            "copyentity" => out_eax = scene.copy_entity(vk, au(0), au(1)),
            "copymesh" => out_eax = scene.copy_mesh(au(0), au(1)),
            "freeentity" => scene.free_entity(vk, au(0)),
            "clearworld" => {
                scene.clear_world(Some(vk), ai(0) != 0, ai(1) != 0, ai(2) != 0, ai(3) != 0);
            }
            "entityparent" => scene.set_parent(au(0), au(1), ai(2) != 0),
            "getparent" => out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.parent),
            "countchildren" => {
                out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.children.len()) as u32;
            }
            "getchild" => {
                let idx = (ai(1).max(1) - 1) as usize;
                out_eax = scene
                    .entities
                    .get(&au(0))
                    .and_then(|e| e.children.get(idx))
                    .copied()
                    .unwrap_or(0);
            }
            "findchild" => {
                let target = astr(1).to_ascii_lowercase();
                let mut stack = vec![au(0)];
                while let Some(id) = stack.pop() {
                    if let Some(e) = scene.entities.get(&id) {
                        if id != au(0) && e.name.to_ascii_lowercase() == target {
                            out_eax = id;
                            break;
                        }
                        stack.extend(e.children.iter().copied());
                    }
                }
            }
            "nameentity" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.name = astr(1).to_owned();
                }
            }
            "entityname" => {
                let s = scene
                    .entities
                    .get(&au(0))
                    .map(|e| e.name.clone())
                    .unwrap_or_default();
                ret_s!(s);
            }
            "entityclass" => {
                let s = scene
                    .entities
                    .get(&au(0))
                    .map(|e| e.class_name().to_owned())
                    .unwrap_or_default();
                ret_s!(s);
            }
            "showentity" => scene.set_entity_hidden(au(0), false),
            "hideentity" => scene.set_entity_hidden(au(0), true),
            "entityhidden" => out_eax = scene.entities.get(&au(0)).map_or(1, |e| u32::from(e.hidden)),
            "positionentity" => {
                let id = au(0);
                let v = [af(1), af(2), af(3)];
                if ai(4) != 0 {
                    scene.set_world_pos(id, v);
                } else {
                    if let Some(e) = scene.entities.get_mut(&id) {
                        e.pos = v;
                    }
                    scene.mark_transform_dirty(id);
                }
            }
            "translateentity" => {
                let id = au(0);
                let d = [af(1), af(2), af(3)];
                if ai(4) != 0 {
                    let wp = scene.world_pos(id);
                    scene.set_world_pos(id, [wp[0] + d[0], wp[1] + d[1], wp[2] + d[2]]);
                } else {
                    if let Some(e) = scene.entities.get_mut(&id) {
                        e.pos[0] += d[0];
                        e.pos[1] += d[1];
                        e.pos[2] += d[2];
                    }
                    scene.mark_transform_dirty(id);
                }
            }
            "moveentity" => {
                let id = au(0);
                if let Some(e) = scene.entities.get_mut(&id) {
                    let delta = quat_rotate_vec(e.rot, [af(1), af(2), af(3)]);
                    e.pos[0] += delta[0];
                    e.pos[1] += delta[1];
                    e.pos[2] += delta[2];
                }
                scene.mark_transform_dirty(id);
            }
            "rotateentity" => {
                let id = au(0);
                let q = quat_from_euler_deg(af(1), af(2), af(3));
                if ai(4) != 0 {
                    scene.set_world_rot(id, q);
                } else {
                    if let Some(e) = scene.entities.get_mut(&id) {
                        e.rot = q;
                    }
                    scene.mark_transform_dirty(id);
                }
            }
            "turnentity" => {
                let id = au(0);
                let rq = quat_from_euler_deg(af(1), af(2), af(3));
                if ai(4) != 0 {
                    let wr = scene.world_rot(id);
                    scene.set_world_rot(id, quat_norm(quat_mul(rq, wr)));
                } else {
                    if let Some(e) = scene.entities.get_mut(&id) {
                        e.rot = quat_norm(quat_mul(e.rot, rq));
                    }
                    scene.mark_transform_dirty(id);
                }
            }
            "scaleentity" => {
                let id = au(0);
                let s = [af(1), af(2), af(3)];
                if ai(4) != 0 {
                    scene.set_world_scale(id, s);
                } else {
                    if let Some(e) = scene.entities.get_mut(&id) {
                        e.scale = s;
                    }
                    scene.mark_transform_dirty(id);
                }
            }
            "scalesprite" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.sprite_scale = [af(1), af(2)];
                }
            }
            "spriteviewmode" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.sprite_view_mode = ai(1);
                }
            }
            "pointentity" => {
                let p0 = scene.world_pos(au(0));
                let p1 = scene.world_pos(au(1));
                let (dx, dy, dz) = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
                let yaw = (-dx).atan2(dz).to_degrees();
                let pitch = (-dy).atan2((dx * dx + dz * dz).sqrt()).to_degrees();
                scene.set_world_rot(au(0), quat_from_euler_deg(pitch, yaw, af(2)));
            }
            "entityx" => {
                let v = if ai(1) != 0 {
                    scene.world_pos(au(0))[0]
                } else {
                    scene.entities.get(&au(0)).map_or(0.0, |e| e.pos[0])
                };
                ret_f!(v);
            }
            "entityy" => {
                let v = if ai(1) != 0 {
                    scene.world_pos(au(0))[1]
                } else {
                    scene.entities.get(&au(0)).map_or(0.0, |e| e.pos[1])
                };
                ret_f!(v);
            }
            "entityz" => {
                let v = if ai(1) != 0 {
                    scene.world_pos(au(0))[2]
                } else {
                    scene.entities.get(&au(0)).map_or(0.0, |e| e.pos[2])
                };
                ret_f!(v);
            }
            "entitypitch" => {
                let q = if ai(1) != 0 {
                    scene.world_rot(au(0))
                } else {
                    scene.entities.get(&au(0)).map_or([1.0, 0.0, 0.0, 0.0], |e| e.rot)
                };
                ret_f!(quat_pitch_deg(q));
            }
            "entityyaw" => {
                let q = if ai(1) != 0 {
                    scene.world_rot(au(0))
                } else {
                    scene.entities.get(&au(0)).map_or([1.0, 0.0, 0.0, 0.0], |e| e.rot)
                };
                ret_f!(quat_yaw_deg(q));
            }
            "entityroll" => {
                let q = if ai(1) != 0 {
                    scene.world_rot(au(0))
                } else {
                    scene.entities.get(&au(0)).map_or([1.0, 0.0, 0.0, 0.0], |e| e.rot)
                };
                ret_f!(quat_roll_deg(q));
            }
            "entityscalex" => {
                let v = if ai(1) != 0 {
                    scene.world_scale(au(0))[0]
                } else {
                    scene.entities.get(&au(0)).map_or(1.0, |e| e.scale[0])
                };
                ret_f!(v);
            }
            "entityscaley" => {
                let v = if ai(1) != 0 {
                    scene.world_scale(au(0))[1]
                } else {
                    scene.entities.get(&au(0)).map_or(1.0, |e| e.scale[1])
                };
                ret_f!(v);
            }
            "entityscalez" => {
                let v = if ai(1) != 0 {
                    scene.world_scale(au(0))[2]
                } else {
                    scene.entities.get(&au(0)).map_or(1.0, |e| e.scale[2])
                };
                ret_f!(v);
            }
            "entitydistance" => {
                let (p0, p1) = (scene.world_pos(au(0)), scene.world_pos(au(1)));
                let (dx, dy, dz) = (p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]);
                ret_f!((dx * dx + dy * dy + dz * dz).sqrt());
            }
            "entitydistancesquared" => {
                let (p0, p1) = (scene.world_pos(au(0)), scene.world_pos(au(1)));
                let (dx, dy, dz) = (p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]);
                ret_f!(dx * dx + dy * dy + dz * dz);
            }
            "deltapitch" => {
                let (p0, p1) = (scene.world_pos(au(0)), scene.world_pos(au(1)));
                let (dx, dy, dz) = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
                let p = (-dy).atan2((dx * dx + dz * dz).sqrt()).to_degrees();
                ret_f!(p - quat_pitch_deg(scene.world_rot(au(0))));
            }
            "deltayaw" => {
                let (p0, p1) = (scene.world_pos(au(0)), scene.world_pos(au(1)));
                let (dx, dz) = (p1[0] - p0[0], p1[2] - p0[2]);
                let mut d = (-dx).atan2(dz).to_degrees() - quat_yaw_deg(scene.world_rot(au(0)));
                while d > 180.0 {
                    d -= 360.0;
                }
                while d < -180.0 {
                    d += 360.0;
                }
                ret_f!(d);
            }
            "vectoryaw" => ret_f!((-af(0)).atan2(af(2)).to_degrees()),
            "tformpoint" => {
                let mut p = [af(0), af(1), af(2)];
                if au(3) != 0 {
                    p = mat4_transform_point(&scene.world_matrix(au(3)), p);
                }
                if au(4) != 0 {
                    let inv = mat4_inverse(scene.world_matrix(au(4)));
                    p = mat4_transform_point(&inv, p);
                }
                scene.tformed = p;
            }
            "tformvector" => {
                let mut v = [af(0), af(1), af(2)];
                if au(3) != 0 {
                    v = mat4_transform_vec(&scene.world_matrix(au(3)), v);
                }
                if au(4) != 0 {
                    let inv = mat4_inverse(scene.world_matrix(au(4)));
                    v = mat4_transform_vec(&inv, v);
                }
                scene.tformed = v;
            }
            "tformedx" => ret_f!(scene.tformed[0]),
            "tformedy" => ret_f!(scene.tformed[1]),
            "tformedz" => ret_f!(scene.tformed[2]),
            "entitycolor" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.color[0] = af(1) / 255.0;
                    e.color[1] = af(2) / 255.0;
                    e.color[2] = af(3) / 255.0;
                }
            }
            "entitycolorr" => {
                out_eax = scene
                    .entities
                    .get(&au(0))
                    .map_or(255, |e| (e.color[0] * 255.0) as u32);
            }
            "entitycolorg" => {
                out_eax = scene
                    .entities
                    .get(&au(0))
                    .map_or(255, |e| (e.color[1] * 255.0) as u32);
            }
            "entitycolorb" => {
                out_eax = scene
                    .entities
                    .get(&au(0))
                    .map_or(255, |e| (e.color[2] * 255.0) as u32);
            }
            "entityalpha" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.color[3] = af(1);
                }
            }
            "getentityalpha" => {
                ret_f!(scene.entities.get(&au(0)).map_or(1.0, |e| e.color[3]));
            }
            "entityblend" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.blend = au(1);
                }
            }
            "getentityblend" => out_eax = scene.entities.get(&au(0)).map_or(1, |e| e.blend),
            "entityfx" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.fx = au(1);
                }
            }
            "entityorder" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.order = ai(1);
                }
            }
            "entityshininess" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.shininess = af(1);
                }
            }
            "entitytexture" => {
                let tid = au(1);
                if tid != 0 {
                    scene.retain_texture(tid);
                }
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    let slot = ai(3).clamp(0, 7) as usize;
                    e.textures[slot] = tid;
                }
            }
            "entityeffect" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.effect = au(1);
                }
            }
            "entityinstance" => {
                scene.set_entity_instance(au(0), au(1));
            }
            "getinstance" => out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.instance_of),
            "entitydestructor" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.destructor_fn = au(1);
                }
            }
            "maskentity" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.mask = ai(1);
                }
            }
            "entitytype" => {
                scene.set_entity_type(au(0), ai(1), ai(2) != 0);
            }
            "getentitytype" => {
                out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.entity_type) as u32;
            }
            "entityradius" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.radius = [af(1), af(2)];
                }
            }
            "entitypickmode" => {
                scene.set_entity_pick_mode(au(0), ai(1), ai(2) != 0);
            }
            "paintentity" => {
                let bdata = scene.brushes.get(&au(1)).cloned();
                if let Some(ref b) = bdata {
                    for &tid in &b.textures {
                        if tid != 0 {
                            scene.retain_texture(tid);
                        }
                    }
                }
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.brush = au(1);
                    if let Some(ref b) = bdata
                        && b.blend != 0
                    {
                        e.blend = b.blend;
                    }
                    e.brush_data = bdata;
                }
            }
            "getentitybrush" => {
                // Exact Blitz3D spec: every entity always has a brush incorporating EntityTexture/Color/FX/Effect
                // (critical for UER _fupdateentitymaterial on doors, keypads, and instanced props!).
                let bdata = scene.entities.get(&au(0)).map(|e| {
                    let mut b = scene
                        .brushes
                        .get(&e.brush)
                        .cloned()
                        .or_else(|| e.brush_data.clone())
                        .or_else(|| {
                            e.surfaces.first().and_then(|s| {
                                scene
                                    .brushes
                                    .get(&s.brush)
                                    .cloned()
                                    .or_else(|| s.brush_data.clone())
                            })
                        })
                        .unwrap_or_default();
                    for k in 0..8 {
                        if e.textures[k] != 0 {
                            b.textures[k] = e.textures[k];
                        }
                    }
                    if e.effect != 0 {
                        b.effect = e.effect;
                    }
                    if e.fx != 0 {
                        b.fx = e.fx;
                    }
                    b.blend = e.blend;
                    b
                });
                if let Some(b) = bdata {
                    for &tid in &b.textures {
                        if tid != 0 {
                            scene.retain_texture(tid);
                        }
                    }
                    out_eax = scene.alloc_brush(b);
                }
            }
            "getentitytexturebuffer" => {
                let slot = ai(1).clamp(0, 7) as usize;
                let tid = scene
                    .entities
                    .get(&au(0))
                    .map(|e| {
                        let direct = e.textures[slot];
                        if direct != 0 {
                            direct
                        } else {
                            scene
                                .brushes
                                .get(&e.brush)
                                .or(e.brush_data.as_ref())
                                .or_else(|| {
                                    e.surfaces.first().and_then(|s| {
                                        scene.brushes.get(&s.brush).or(s.brush_data.as_ref())
                                    })
                                })
                                .map_or(0, |b| b.textures[slot])
                        }
                    })
                    .unwrap_or(0);
                out_eax = scene.texture_buffer_handle(tid);
            }
            "entityinview" => out_eax = u32::from(scene.entity_in_view(au(0), au(1))),
            "entityvisible" => out_eax = u32::from(scene.entity_visible(au(0), au(1))),

            // ======================== MESHES & SURFACES ========================
            "createsurface" => {
                let bdata = scene.brushes.get(&au(1)).cloned();
                if let Some(ref b) = bdata {
                    for &tid in &b.textures {
                        if tid != 0 {
                            scene.retain_texture(tid);
                        }
                    }
                }
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    let s_idx = e.surfaces.len() as u32 + 1;
                    e.surfaces.push(Surface {
                        vertices: Vec::new(),
                        indices: Vec::new(),
                        skin_weights: Vec::new(),
                        brush: au(1),
                        brush_data: bdata,
                        gpu_mesh_id: None,
                        dirty: true,
                        local_aabb: None,
                        bvh: None,
                    });
                    out_eax = (au(0) << 12) | (s_idx & 0xFFF);
                }
            }
            "countsurfaces" => {
                out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.surfaces.len()) as u32;
            }
            "getsurface" => {
                let eid = au(0);
                let s_idx = ai(1).max(1) as u32;
                if scene
                    .entities
                    .get(&eid)
                    .is_some_and(|e| (s_idx as usize) <= e.surfaces.len())
                {
                    out_eax = (eid << 12) | (s_idx & 0xFFF);
                }
            }
            "addvertex" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(s) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                {
                    let idx = s.vertices.len() as u32;
                    s.vertices.push(Vertex3D {
                        pos: [af(1), af(2), af(3)],
                        normal: [0.0, 1.0, 0.0],
                        uv0: [af(4), af(5)],
                        uv1: [af(4), af(5)],
                        color: [1.0; 4],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                    });
                    s.invalidate_geom();
                    out_eax = idx;
                }
            }
            "addtriangle" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(s) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                {
                    let tid = (s.indices.len() / 3) as u32;
                    s.indices.extend_from_slice(&[au(1), au(2), au(3)]);
                    s.invalidate_geom();
                    out_eax = tid;
                }
            }
            "countvertices" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                out_eax = scene
                    .entities
                    .get(&eid)
                    .and_then(|e| e.surfaces.get(s_idx))
                    .map_or(0, |s| s.vertices.len()) as u32;
            }
            "vertexx" | "vertexy" | "vertexz" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                let v = scene
                    .entities
                    .get(&eid)
                    .and_then(|e| e.surfaces.get(s_idx))
                    .and_then(|s| s.vertices.get(ai(1).max(0) as usize))
                    .map_or(0.0, |v| match name {
                        "vertexx" => v.pos[0],
                        "vertexy" => v.pos[1],
                        _ => v.pos[2],
                    });
                ret_f!(v);
            }
            "vertexcoords" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(v) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                    .and_then(|s| s.vertices.get_mut(ai(1).max(0) as usize))
                {
                    v.pos = [af(2), af(3), af(4)];
                }
            }
            "vertexnormal" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(v) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                    .and_then(|s| s.vertices.get_mut(ai(1).max(0) as usize))
                {
                    v.normal = [af(2), af(3), af(4)];
                }
            }
            "vertexcolor" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(v) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                    .and_then(|s| s.vertices.get_mut(ai(1).max(0) as usize))
                {
                    v.color = [af(2) / 255.0, af(3) / 255.0, af(4) / 255.0, af(5)];
                }
            }
            "vertextexcoords" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(v) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                    .and_then(|s| s.vertices.get_mut(ai(1).max(0) as usize))
                {
                    if ai(5) == 0 {
                        v.uv0 = [af(2), af(3)];
                    } else {
                        v.uv1 = [af(2), af(3)];
                    }
                }
            }
            "clearsurface" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                if let Some(s) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                {
                    if ai(1) != 0 {
                        s.vertices.clear();
                    }
                    if ai(2) != 0 {
                        s.indices.clear();
                    }
                    s.invalidate_geom();
                }
            }
            "paintsurface" => {
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                let bdata = scene.brushes.get(&au(1)).cloned();
                if let Some(ref b) = bdata {
                    for &tid in &b.textures {
                        if tid != 0 {
                            scene.retain_texture(tid);
                        }
                    }
                }
                if let Some(s) = scene
                    .entities
                    .get_mut(&eid)
                    .and_then(|e| e.surfaces.get_mut(s_idx))
                {
                    s.brush = au(1);
                    s.brush_data = bdata;
                }
            }
            "getsurfacebrush" => {
                // Exact Blitz3D spec: returns a fresh cloned Brush handle (so caller's FreeBrush
                // never destroys the surface's own brush or textures!).
                let sh = au(0);
                let (eid, s_idx) = (sh >> 12, ((sh & 0xFFF) as usize).saturating_sub(1));
                let bdata = scene
                    .entities
                    .get(&eid)
                    .and_then(|e| e.surfaces.get(s_idx))
                    .and_then(|s| {
                        scene
                            .brushes
                            .get(&s.brush)
                            .cloned()
                            .or_else(|| s.brush_data.clone())
                    });
                if let Some(b) = bdata {
                    for &tid in &b.textures {
                        if tid != 0 {
                            scene.retain_texture(tid);
                        }
                    }
                    out_eax = scene.alloc_brush(b);
                }
            }
            "meshwidth" | "meshheight" | "meshdepth" => {
                let axis = match name {
                    "meshwidth" => 0,
                    "meshheight" => 1,
                    _ => 2,
                };
                let mut lo = f32::MAX;
                let mut hi = f32::MIN;
                if let Some(e) = scene.entities.get(&au(0)) {
                    for s in &e.surfaces {
                        for v in &s.vertices {
                            lo = lo.min(v.pos[axis]);
                            hi = hi.max(v.pos[axis]);
                        }
                    }
                }
                ret_f!(if hi >= lo { hi - lo } else { 0.0 });
            }
            "meshcullbox" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.cull_box = (
                        [af(1), af(2), af(3)],
                        [af(1) + af(4), af(2) + af(5), af(3) + af(6)],
                    );
                }
            }
            "addmesh" => {
                let (src_id, dst_id) = (au(0), au(1));
                if src_id != dst_id
                    && let Some(src_surfs) = scene.entities.get(&src_id).map(|e| e.surfaces.clone())
                    && let Some(dst) = scene.entities.get_mut(&dst_id)
                {
                    for mut s in src_surfs {
                        s.gpu_mesh_id = None;
                        s.invalidate_geom();
                        dst.surfaces.push(s);
                    }
                }
            }
            "flipmesh" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    for s in &mut e.surfaces {
                        for tri in s.indices.chunks_exact_mut(3) {
                            tri.swap(1, 2);
                        }
                        for v in &mut s.vertices {
                            v.normal = [-v.normal[0], -v.normal[1], -v.normal[2]];
                        }
                        s.invalidate_geom();
                    }
                }
            }
            "positionmesh" => {
                let (dx, dy, dz) = (af(1), af(2), af(3));
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    for s in &mut e.surfaces {
                        for v in &mut s.vertices {
                            v.pos[0] += dx;
                            v.pos[1] += dy;
                            v.pos[2] += dz;
                        }
                        s.invalidate_geom();
                    }
                }
            }
            "updatenormals" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    for s in &mut e.surfaces {
                        compute_surface_normals_and_tangents(&mut s.vertices, &s.indices);
                        s.dirty = true;
                    }
                }
            }
            "updatetb" => {
                // UpdateTB computes tangent/bitangent basis ONLY — must preserve authored RoomMesh2 VertexNormals!
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    for s in &mut e.surfaces {
                        compute_surface_tangents_only(&mut s.vertices, &s.indices);
                        s.dirty = true;
                    }
                }
            }
            "animate" => {
                let id = au(0);
                let mut now_anim = false;
                if let Some(e) = scene.entities.get_mut(&id) {
                    let mode = ai(1);
                    let speed = af(2);
                    let seq = ai(3);
                    if mode == 0 && speed == 0.0 {
                        e.anim_mode = 0;
                    } else if seq >= 0 && (seq as usize) < e.anim_seqs.len().max(1) {
                        let seq_len = e
                            .anim_seqs
                            .get(seq as usize)
                            .map_or_else(|| e.anim_len.max(0.0), |&(_, len)| len);
                        e.anim_seq = seq;
                        e.anim_mode = if speed == 0.0 { 0 } else { mode };
                        e.anim_speed = speed;
                        e.anim_time = if speed >= 0.0 { 0.0 } else { seq_len };
                        now_anim = e.anim_mode != 0 && e.anim_speed != 0.0;
                    }
                }
                if now_anim {
                    scene.register_animated_entity(id);
                }
            }
            "setanimtime" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    let seq = ai(2);
                    if seq >= 0 && (seq as usize) < e.anim_seqs.len().max(1) {
                        let seq_len = e
                            .anim_seqs
                            .get(seq as usize)
                            .map_or_else(|| e.anim_len.max(0.0), |&(_, len)| len);
                        e.anim_mode = 0;
                        e.anim_speed = 0.0;
                        e.anim_seq = seq;
                        let mut t = af(1);
                        if seq_len > 0.0 && (t < 0.0 || t > seq_len) {
                            t %= seq_len;
                            if t < 0.0 {
                                t += seq_len;
                            }
                        }
                        e.anim_time = t;
                    }
                }
            }
            "animtime" => ret_f!(scene.entities.get(&au(0)).map_or(0.0, |e| e.anim_time)),
            "animlength" => {
                out_eax = scene
                    .entities
                    .get(&au(0))
                    .map_or(-1i32 as u32, |e| {
                        let len = e
                            .anim_seqs
                            .get(e.anim_seq.max(0) as usize)
                            .map_or(e.anim_len, |&(_, l)| l);
                        (len as i32) as u32
                    });
            }
            "animseq" => out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.anim_seq as u32),
            "extractanimseq" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    let first = ai(1).max(0) as f32;
                    let last = ai(2).max(ai(1)) as f32;
                    let src_seq = ai(3).max(0) as usize;
                    if e.anim_seqs.is_empty() {
                        e.anim_seqs.push((0.0, e.anim_len.max(0.0)));
                    }
                    let src_base = e.anim_seqs.get(src_seq).map_or(0.0, |&(f, _)| f);
                    let new_seq = e.anim_seqs.len() as i32;
                    e.anim_seqs.push((src_base + first, (last - first).max(0.0)));
                    out_eax = new_seq as u32;
                } else {
                    out_eax = 0;
                }
            }

            // ======================== CAMERAS & RENDERING ========================
            "camerazoom" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_zoom = af(1);
                }
            }
            "camerarange" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_near = af(1);
                    c.cam_far = af(2);
                }
            }
            "getcamerarangenear" => ret_f!(scene.entities.get(&au(0)).map_or(0.1, |c| c.cam_near)),
            "getcamerarangefar" => ret_f!(scene.entities.get(&au(0)).map_or(1000.0, |c| c.cam_far)),
            "cameraprojmode" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_proj_mode = ai(1);
                }
            }
            "cameraclscolor" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_cls_color = [af(1) / 255.0, af(2) / 255.0, af(3) / 255.0];
                }
            }
            "cameraclsmode" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_cls_mode = (ai(1) != 0, ai(2) != 0);
                }
            }
            "camerafogmode" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_fog_mode = ai(1);
                }
            }
            "camerafogcolor" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_fog_color = [af(1) / 255.0, af(2) / 255.0, af(3) / 255.0];
                }
            }
            "camerafogrange" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_fog_range = (af(1), af(2));
                }
            }
            "cameraviewport" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_viewport = [ai(1), ai(2), ai(3), ai(4)];
                }
            }
            "camerareversez" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_reverse_z = ai(1) != 0;
                }
            }
            "cameracolorwrite" => {
                if let Some(c) = scene.entities.get_mut(&au(0)) {
                    c.cam_color_write = ai(1) != 0;
                }
            }
            "cameradepthbias" => {}
            "entityautofade" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.auto_fade = Some((af(1), af(2).max(af(1) + 0.001)));
                }
            }
            "aligntovector" => {
                scene.align_to_vector(au(0), af(1), af(2), af(3), ai(4), af(5));
            }
            "cameramatrix" => {
                if self.cam_matrix_buf == 0 {
                    self.cam_matrix_buf = mem.alloc_heap(64);
                }
                let cam_id = au(0);
                let mat = if let Some(cam) = scene.entities.get(&cam_id) {
                    match ai(1) {
                        0 => scene.camera_view_matrix(cam_id),
                        1 => scene.camera_proj_matrix(cam),
                        3 => mat4_inverse(mat4_mul(
                            scene.camera_proj_matrix(cam),
                            scene.camera_view_matrix(cam_id),
                        )),
                        4 => mat4_inverse(scene.camera_view_matrix(cam_id)),
                        5 => mat4_inverse(scene.camera_proj_matrix(cam)),
                        _ => mat4_mul(
                            scene.camera_proj_matrix(cam),
                            scene.camera_view_matrix(cam_id),
                        ),
                    }
                } else {
                    crate::runtime::scene::mat4_identity()
                };
                for (i, &f) in mat.iter().enumerate() {
                    mem.write_u32(self.cam_matrix_buf + (i as u32) * 4, f.to_bits());
                }
                out_eax = self.cam_matrix_buf;
            }
            "cameraproject" => {
                out_eax = u32::from(scene.camera_project(au(0), af(1), af(2), af(3)));
            }
            "projectedx" => ret_f!(scene.projected[0]),
            "projectedy" => ret_f!(scene.projected[1]),
            "ambientlight" => {
                scene.ambient_light = [af(0) / 255.0, af(1) / 255.0, af(2) / 255.0];
            }
            "wireframe" => scene.wireframe = ai(0) != 0,
            "renderworld" => scene.render_world(vk, au(1), ai(2), ai(3)),
            "updateworld" => scene.update_world(af(0)),
            "renderentity" => scene.submit_deferred_light_entity(vk, au(1)),
            "beginrender" | "endrender" | "captureworld" | "batching" | "hardwareskinning" => {}
            "trisrendered" => out_eax = scene.last_tris_rendered,
            "batches" => out_eax = scene.last_batches,

            // ======================== COLLISIONS & PICKING ========================
            "collisions" => scene.add_collision_rule(ai(0), ai(1)),
            "clearcollisions" => scene.clear_collisions(),
            "resetentity" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    e.collisions.clear();
                }
            }
            "entitybox" => {
                if let Some(e) = scene.entities.get_mut(&au(0)) {
                    let (x, y, z) = (af(1), af(2), af(3));
                    let (x2, y2, z2) = (x + af(4), y + af(5), z + af(6));
                    e.coll_box = (
                        [x.min(x2), y.min(y2), z.min(z2)],
                        [x.max(x2), y.max(y2), z.max(z2)],
                    );
                }
            }
            "countcollisions" => {
                out_eax = scene.entities.get(&au(0)).map_or(0, |e| e.collisions.len() as u32);
            }
            "entitycollided" => {
                let want_type = ai(1);
                out_eax = scene
                    .entities
                    .get(&au(0))
                    .and_then(|e| {
                        e.collisions
                            .iter()
                            .find(|h| want_type == 0 || h.entity_type == want_type)
                            .map(|h| h.entity)
                    })
                    .unwrap_or(0);
            }
            "collisionx" => {
                let idx = (ai(1) - 1).max(0) as usize;
                ret_f!(scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0.0, |h| h.pos[0]));
            }
            "collisiony" => {
                let idx = (ai(1) - 1).max(0) as usize;
                ret_f!(scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0.0, |h| h.pos[1]));
            }
            "collisionz" => {
                let idx = (ai(1) - 1).max(0) as usize;
                ret_f!(scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0.0, |h| h.pos[2]));
            }
            "collisionnx" => {
                let idx = (ai(1) - 1).max(0) as usize;
                ret_f!(scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0.0, |h| h.normal[0]));
            }
            "collisionny" => {
                let idx = (ai(1) - 1).max(0) as usize;
                ret_f!(scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0.0, |h| h.normal[1]));
            }
            "collisionnz" => {
                let idx = (ai(1) - 1).max(0) as usize;
                ret_f!(scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0.0, |h| h.normal[2]));
            }
            "collisionentity" => {
                let idx = (ai(1) - 1).max(0) as usize;
                out_eax = scene.entities.get(&au(0)).and_then(|e| e.collisions.get(idx)).map_or(0, |h| h.entity);
            }
            "linepick" => {
                out_eax = scene.line_pick(af(0), af(1), af(2), af(3), af(4), af(5));
            }
            "entitypick" => {
                out_eax = scene.entity_pick(au(0), af(1));
            }
            "camerapick" => {
                out_eax = scene.camera_pick(au(0), af(1), af(2));
            }
            "pickedentity" => out_eax = scene.picked_entity,
            "pickedsurface" => out_eax = scene.picked_surface,
            "pickedx" => ret_f!(scene.picked_pos[0]),
            "pickedy" => ret_f!(scene.picked_pos[1]),
            "pickedz" => ret_f!(scene.picked_pos[2]),
            "pickednx" => ret_f!(scene.picked_norm[0]),
            "pickedny" => ret_f!(scene.picked_norm[1]),
            "pickednz" => ret_f!(scene.picked_norm[2]),

            // ======================== INPUT ========================
            "keydown" => {
                let sc = ai(0);
                out_eax = if (0..256).contains(&sc) {
                    u32::from(input.keys_down[sc as usize])
                } else {
                    0
                };
            }
            "keyhit" => out_eax = input.take_key_hit(ai(0)),
            "getkey" => out_eax = input.key_chars.pop_front().unwrap_or(0) as u32,
            "mousedown" => {
                let b = ai(0);
                out_eax = if (1..4).contains(&b) {
                    u32::from(input.mouse_down[b as usize])
                } else {
                    0
                };
            }
            "mousehit" => out_eax = input.take_mouse_hit(ai(0)),
            "mousex" => out_eax = input.mouse_x as u32,
            "mousey" => out_eax = input.mouse_y as u32,
            "mousexspeed" => out_eax = input.take_mouse_dx() as u32,
            "mouseyspeed" => out_eax = input.take_mouse_dy() as u32,
            "mousezspeed" => out_eax = input.take_mouse_dz() as u32,
            "textinput" => {
                let s = input.apply_text_input(astr(0).to_owned());
                ret_s!(s);
            }
            "flushkeys" => input.flush_keys(),
            "flushmouse" => input.flush_mouse(),
            "movemouse" => input.move_mouse(ai(0), ai(1)),
            "hidepointer" => input.pointer_hidden = true,
            "showpointer" => input.pointer_hidden = false,

            // ======================== AUDIO (real symphonia + cpal stereo mixer!) ========================
            "loadsound" => {
                let raw_name = astr(0);
                if let Some(ref pak) = scene.pak
                    && let Some(bytes) = pak.get_raw(raw_name)
                {
                    let ext = std::path::Path::new(raw_name)
                        .extension()
                        .and_then(|e| e.to_str());
                    let key = crate::pak::normalize_pak_path(raw_name);
                    out_eax = self.audio.load_sound_bytes(&key, ext, bytes.into_owned());
                } else {
                    let path = resolve_game_path(&self.game_dir, raw_name);
                    out_eax = self.audio.load_sound(&path);
                }
            }
            "freesound" => {
                self.audio.free_sound(au(0));
            }
            "playsound" => {
                out_eax = self.audio.play_sound(au(0));
            }
            "playmusic" => {
                let raw_name = astr(0);
                if let Some(ref pak) = scene.pak
                    && let Some(bytes) = pak.get_raw(raw_name)
                {
                    let ext = std::path::Path::new(raw_name)
                        .extension()
                        .and_then(|e| e.to_str());
                    let key = crate::pak::normalize_pak_path(raw_name);
                    out_eax = self
                        .audio
                        .play_music_bytes(&key, ext, bytes.into_owned(), ai(1));
                } else {
                    let path = resolve_game_path(&self.game_dir, raw_name);
                    out_eax = self.audio.play_music(&path, ai(1));
                }
            }
            "stopchannel" => {
                self.audio.stop_channel(au(0));
            }
            "pausechannel" => {
                self.audio.pause_channel(au(0));
            }
            "resumechannel" => {
                self.audio.resume_channel(au(0));
            }
            "channelvolume" => {
                self.audio.channel_volume(au(0), af(1));
            }
            "channelpan" => {
                self.audio.channel_pan(au(0), af(1));
            }
            "channelpitch" => {
                self.audio.channel_pitch(au(0), ai(1));
            }
            "channelplaying" => {
                out_eax = u32::from(self.audio.channel_playing(au(0)));
            }

            other => {
                *self.unhandled_foreigns.entry(other.to_owned()).or_default() += 1;
                match ret_kind {
                    Ret::F => ret_f!(0.0),
                    Ret::S => ret_s!(String::new()),
                    Ret::I | Ret::V => out_eax = 0,
                }
            }
        }

        // Ensure float-returning functions always push onto x87 stack even on default paths.
        if ret_kind == Ret::F && out_flt.is_none() {
            out_flt = Some(0.0);
        }
        if ret_kind == Ret::S && out_eax == 0 {
            out_eax = mem.alloc_str(String::new());
        }

        (out_eax, out_flt, pop_bytes, halt)
    }
}

/// Formats the real system UTC date as Blitz3D `CurrentDate$()` (`"DD Mon YYYY"`),
/// preventing hardcoded `"01 Jan"` from triggering SCP-173's New Year's Easter egg texture!
fn format_current_date() -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    // Howard Hinnant's civil_from_days algorithm (exact Gregorian calendar)
    let z = secs.div_euclid(86400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{:02} {} {:04}", d, MONTHS[(m - 1) as usize], year)
}

/// Runtime DLLs natively emulated by `uerdecomp` / `uer-launcher` (`userlibs.rs`, `audio.rs`,
/// `vk_renderer.rs`). UER's startup script checks `FileType("BlitzToolbox.dll")`, etc. and
/// aborts with `RuntimeError` if any are missing from the working directory.
fn is_builtin_emulated_dll(raw_path: &str) -> bool {
    let norm = raw_path.replace('\\', "/");
    let file_name = norm.rsplit('/').next().unwrap_or(&norm).to_ascii_lowercase();
    matches!(
        file_name.as_str(),
        "blitztoolbox.dll"
            | "d3dx9_43.dll"
            | "d3dx11_43.dll"
            | "d3dcompiler_43.dll"
            | "d3dcompiler_47.dll"
            | "fmod.dll"
            | "inicontroller.dll"
            | "freeimage.dll"
            | "rapidbson.dll"
            | "uemp.dll"
            | "steam_api.dll"
            | "discord-rpc.dll"
    )
}

fn save_rgba_image(path: &std::path::Path, img: &image::RgbaImage) -> image::ImageResult<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "jpg" || ext == "jpeg" {
        image::DynamicImage::ImageRgba8(img.clone())
            .to_rgb8()
            .save_with_format(path, image::ImageFormat::Jpeg)
    } else if ext == "bmp" {
        image::DynamicImage::ImageRgba8(img.clone())
            .to_rgb8()
            .save_with_format(path, image::ImageFormat::Bmp)
    } else {
        img.save(path)
    }
}

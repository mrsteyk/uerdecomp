//! Lightweight user-facing SCP:CB UER Vulkan 1.4 launcher (`uer-launcher`).
//!
//! Ships minimal code (no LLVM, no x86 decompiler/lifter when built with `--no-default-features`),
//! auto-discovers `.uerpak` + prebuilt AoT `.dll`/`.so` + game directory with zero finagle, and
//! defaults to **Forward+ + depth-reconstructed SSAO + MSAA 4x**, all overridable via CLI flags
//! or environment variables.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use uerdecomp::module::BBModule;
use uerdecomp::pak::PakArchive;
use uerdecomp::runtime::aot::LoadedAot;
use uerdecomp::runtime::input::HeadlessEvent;
use uerdecomp::runtime::vk_renderer::{
    RenderPath, SsaoMode, TonemapMode, parse_msaa_samples,
};
use uerdecomp::runtime::vm::{BlitzVm, RunConfig};

fn env_opt(key: &str) -> Option<String> {
    env::var(key).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

fn env_bool(key: &str) -> bool {
    env_opt(key).is_some_and(|v| {
        matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
    })
}

fn print_help() {
    let ext = if cfg!(windows) { "dll" } else { "so" };
    eprintln!(
        "\
uer-launcher - SCP:CB Ultimate Edition Reborn Vulkan 1.4 Launcher

USAGE:
    uer-launcher [pak_or_1111_path] [OPTIONS]

DEFAULTS (no arguments needed when placed next to .uerpak + uer_game.{ext}):
    --renderer forward+   (env: UER_RENDERER=forward+|deferred)
    --ssao depth          (env: UER_SSAO=depth|prepass|off)
    --msaa 4              (env: UER_MSAA=4|8|1|off)
    --tonemap uer         (env: UER_TONEMAP=uer|agx|aces|pbr|reinhard, UER_HDR=1)
    --aa off              (env: UER_AA=off|fxaa-ps|fxaa-cs|smaa-ps|smaa-cs)

OPTIONS:
    --pak <path>          Path to .uerpak archive (env: UER_PAK)
    --aot-lib <path>      Path to prebuilt AoT .{ext} library (env: UER_AOT_LIB)
    --game-dir <dir>      Game directory for saves/options/loose assets (env: UER_GAME_DIR)
    --renderer <mode>     forward+ (default) or deferred
    --ssao <mode>         depth (default), prepass, or off
    --msaa <N>            4 (default), 8, or 1/off (Forward+ only)
    --aa <mode>           off (default), fxaa-ps, fxaa-cs, smaa-ps, smaa-cs
    --hdr                 Enable HDR Bloom + AgX tonemapping
    --tonemap <mode>      uer (default), agx, aces, pbr, reinhard
    --exposure <ev>       HDR exposure bias in EV (env: UER_EXPOSURE)
    --width <px>          Window/framebuffer width (env: UER_WIDTH)
    --height <px>         Window/framebuffer height (env: UER_HEIGHT)
    --headless            Run headless without a window (env: UER_HEADLESS=1)
    --validation          Enable Vulkan validation layers (env: UER_VALIDATION=1)
    --max-frames <N>      Stop after N rendered frames
    --max-steps <N>       Stop after N AoT steps
    --dump-frame <png>    Save final frame as PNG
    --click <f:x:y>       Inject headless mouse click at frame f
    --key <f:sc:ch>       Inject headless key press at frame f
    --trace-calls         Trace foreign API calls
    -h, --help            Show this help"
    );
}

fn search_dirs(exe_dir: Option<&Path>, extra: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };
    if let Some(p) = extra {
        push_unique(p.to_path_buf());
    }
    if let Some(ed) = exe_dir {
        push_unique(ed.to_path_buf());
        if let Some(parent) = ed.parent() {
            push_unique(parent.to_path_buf());
        }
    }
    if let Ok(cwd) = env::current_dir() {
        push_unique(cwd.clone());
        if let Some(parent) = cwd.parent() {
            push_unique(parent.to_path_buf());
        }
    }
    dirs
}

fn find_first_with_ext(dir: &Path, ext: &str, preferred: &[&str]) -> Option<PathBuf> {
    for name in preferred {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    let rd = fs::read_dir(dir).ok()?;
    let mut cands: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        })
        .collect();
    cands.sort();
    cands.into_iter().next()
}

fn discover_pak(exe_dir: Option<&Path>, game_dir: Option<&Path>) -> Option<PathBuf> {
    for dir in search_dirs(exe_dir, game_dir) {
        if let Some(p) = find_first_with_ext(&dir, "uerpak", &["uer_v2.1.uerpak", "game.uerpak"]) {
            return Some(p);
        }
    }
    None
}

fn discover_aot_lib(
    exe_dir: Option<&Path>,
    pak_path: Option<&Path>,
    game_dir: Option<&Path>,
) -> Option<PathBuf> {
    let ext = if cfg!(windows) { "dll" } else { "so" };
    let tag = if cfg!(windows) { "win_x64" } else { "linux_x64" };
    let pref = [format!("uer_game.{ext}"), format!("uer_aot.{ext}")];
    let pref_refs: Vec<&str> = pref.iter().map(String::as_str).collect();

    let mut dirs = search_dirs(exe_dir, game_dir);
    if let Some(pp) = pak_path.and_then(|p| p.parent())
        && !pp.as_os_str().is_empty()
    {
        dirs.insert(0, pp.to_path_buf());
    }
    if let Ok(cwd) = env::current_dir() {
        dirs.push(cwd.join(".cache").join("aot"));
    }
    if let Some(ed) = exe_dir {
        dirs.push(ed.join(".cache").join("aot"));
    }

    for dir in &dirs {
        for name in &pref_refs {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(rd) = fs::read_dir(dir) {
            let mut matching: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with(&format!("aot_v3_{tag}_")))
                })
                .collect();
            matching.sort();
            if let Some(p) = matching.pop() {
                return Some(p);
            }
        }
    }
    None
}

fn discover_game_dir(exe_dir: Option<&Path>, pak_path: Option<&Path>) -> PathBuf {
    let looks_like_game = |d: &Path| {
        d.join("GFX").is_dir() || d.join("Data").is_dir() || d.join("options.ini").is_file()
    };
    let mut cands = search_dirs(exe_dir, pak_path.and_then(|p| p.parent()));
    if let Ok(cwd) = env::current_dir() {
        cands.push(cwd);
    }
    for d in &cands {
        if looks_like_game(d) {
            return d.clone();
        }
    }
    pak_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| exe_dir.map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn read_options_ini_resolution(game_dir: &Path) -> Option<(u32, u32)> {
    let txt = fs::read_to_string(game_dir.join("options.ini")).ok()?;
    let (mut w, mut h) = (None, None);
    for line in txt.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k.trim().to_ascii_lowercase().as_str() {
            "width" => w = v.trim().parse::<u32>().ok(),
            "height" => h = v.trim().parse::<u32>().ok(),
            _ => {}
        }
    }
    match (w, h) {
        (Some(w), Some(h)) if (320..=7680).contains(&w) && (240..=4320).contains(&h) => Some((w, h)),
        _ => None,
    }
}

fn run_launcher(args: &[String]) -> Result<(), String> {
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    // Launcher defaults: Forward+ + depth-reconstructed SSAO + MSAA 4x (env overrides honored first, then CLI).
    let mut render_path = match env_opt("UER_RENDERER") {
        Some(v) => RenderPath::parse(&v)?,
        None => RenderPath::ForwardPlus,
    };
    let mut ssao_mode = match env_opt("UER_SSAO") {
        Some(v) => SsaoMode::parse(&v)?,
        None => SsaoMode::Depth,
    };
    let mut msaa_samples = match env_opt("UER_MSAA") {
        Some(v) => parse_msaa_samples(&v)?,
        None => 4,
    };
    let mut tonemap = TonemapMode::from_env();
    let mut exposure: f32 = env_opt("UER_EXPOSURE")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let mut aa_mode = uer_aa::AaMode::from_env();
    let mut width_override: Option<u32> = env_opt("UER_WIDTH").and_then(|v| v.parse().ok());
    let mut height_override: Option<u32> = env_opt("UER_HEIGHT").and_then(|v| v.parse().ok());
    let mut headless = env_bool("UER_HEADLESS");
    let mut validation = env_bool("UER_VALIDATION");
    let mut trace_calls = false;
    let mut max_frames = 0u64;
    let mut max_steps = 0u64;
    let mut dump_frame: Option<PathBuf> = None;
    let mut events: Vec<HeadlessEvent> = Vec::new();
    let mut pak_path: Option<PathBuf> = env_opt("UER_PAK").map(PathBuf::from);
    let mut aot_lib_path: Option<PathBuf> = env_opt("UER_AOT_LIB").map(PathBuf::from);
    let mut game_dir_override: Option<PathBuf> = env_opt("UER_GAME_DIR").map(PathBuf::from);
    let mut raw_module_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--pak" => {
                i += 1;
                pak_path = Some(PathBuf::from(args.get(i).ok_or("--pak requires a path")?));
            }
            "--aot-lib" => {
                i += 1;
                aot_lib_path = Some(PathBuf::from(args.get(i).ok_or("--aot-lib requires a path")?));
            }
            "--game-dir" => {
                i += 1;
                game_dir_override = Some(PathBuf::from(args.get(i).ok_or("--game-dir requires a path")?));
            }
            "--renderer" => {
                i += 1;
                render_path = RenderPath::parse(args.get(i).ok_or("--renderer requires forward+ or deferred")?)?;
            }
            "--ssao" => {
                i += 1;
                ssao_mode = SsaoMode::parse(args.get(i).ok_or("--ssao requires depth, prepass, or off")?)?;
            }
            "--msaa" => {
                i += 1;
                msaa_samples = parse_msaa_samples(args.get(i).ok_or("--msaa requires 1/off, 4, or 8")?)?;
            }
            "--aa" => {
                i += 1;
                aa_mode = uer_aa::AaMode::parse(args.get(i).ok_or("--aa requires off|fxaa-ps|fxaa-cs|smaa-ps|smaa-cs")?)?;
            }
            "--hdr" => tonemap = TonemapMode::Agx,
            "--tonemap" => {
                i += 1;
                tonemap = TonemapMode::parse(args.get(i).ok_or("--tonemap requires uer|agx|aces|pbr|reinhard")?)?;
            }
            "--exposure" => {
                i += 1;
                exposure = args
                    .get(i)
                    .ok_or("--exposure requires a float")?
                    .parse()
                    .map_err(|_| "invalid --exposure float")?;
            }
            "--width" => {
                i += 1;
                width_override = Some(
                    args.get(i)
                        .ok_or("--width requires a number")?
                        .parse()
                        .map_err(|_| "invalid --width")?,
                );
            }
            "--height" => {
                i += 1;
                height_override = Some(
                    args.get(i)
                        .ok_or("--height requires a number")?
                        .parse()
                        .map_err(|_| "invalid --height")?,
                );
            }
            "--headless" => headless = true,
            "--validation" => validation = true,
            "--trace-calls" => trace_calls = true,
            "--max-frames" => {
                i += 1;
                max_frames = args
                    .get(i)
                    .ok_or("--max-frames requires a number")?
                    .parse()
                    .map_err(|_| "invalid --max-frames")?;
            }
            "--max-steps" => {
                i += 1;
                max_steps = args
                    .get(i)
                    .ok_or("--max-steps requires a number")?
                    .parse()
                    .map_err(|_| "invalid --max-steps")?;
            }
            "--dump-frame" => {
                i += 1;
                dump_frame = Some(PathBuf::from(args.get(i).ok_or("--dump-frame requires a path")?));
            }
            "--click" => {
                i += 1;
                let spec = args.get(i).ok_or("--click requires <frame:x:y>")?;
                let parts: Vec<&str> = spec.split(':').collect();
                if parts.len() != 3 {
                    return Err(format!("invalid --click '{spec}' (expected frame:x:y)"));
                }
                events.push(HeadlessEvent::Click {
                    frame: parts[0].parse().map_err(|_| "invalid click frame")?,
                    x: parts[1].parse().map_err(|_| "invalid click x")?,
                    y: parts[2].parse().map_err(|_| "invalid click y")?,
                });
            }
            "--key" => {
                i += 1;
                let spec = args.get(i).ok_or("--key requires <frame:scancode:char>")?;
                let parts: Vec<&str> = spec.split(':').collect();
                if parts.len() != 3 {
                    return Err(format!("invalid --key '{spec}' (expected frame:scancode:char)"));
                }
                events.push(HeadlessEvent::Key {
                    frame: parts[0].parse().map_err(|_| "invalid key frame")?,
                    scancode: parts[1].parse().map_err(|_| "invalid key scancode")?,
                    ascii: parts[2].parse().map_err(|_| "invalid key ascii")?,
                });
            }
            other if !other.starts_with('-') => {
                let p = PathBuf::from(other);
                if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("uerpak")) {
                    pak_path = Some(p);
                } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dll") || e.eq_ignore_ascii_case("so")) {
                    aot_lib_path = Some(p);
                } else {
                    raw_module_path = Some(p);
                }
            }
            other => return Err(format!("unknown option '{other}' (use --help)")),
        }
        i += 1;
    }

    if pak_path.is_none() {
        pak_path = discover_pak(exe_dir.as_deref(), game_dir_override.as_deref());
    }
    let game_dir = game_dir_override
        .unwrap_or_else(|| discover_game_dir(exe_dir.as_deref(), pak_path.as_deref()));

    if aot_lib_path.is_none() {
        aot_lib_path = discover_aot_lib(exe_dir.as_deref(), pak_path.as_deref(), Some(&game_dir));
    }
    let aot_path = aot_lib_path.ok_or_else(|| {
        let ext = if cfg!(windows) { "dll" } else { "so" };
        format!(
            "no prebuilt AoT .{ext} found (place uer_game.{ext} next to uer-launcher or pass --aot-lib <path>; build with `uerdecomp aot-build <pak> --target {}`)",
            if cfg!(windows) { "windows" } else { "linux" }
        )
    })?;

    let raw_module_bytes: Vec<u8> = if let Some(ref mp) = raw_module_path {
        fs::read(mp).map_err(|e| format!("read '{}': {e}", mp.display()))?
    } else if let Some(ref pp) = pak_path {
        let arc = PakArchive::open(pp)?;
        arc.get_embedded_module()
            .ok_or_else(|| format!("pak '{}' has no embedded 1111 module", pp.display()))?
            .into_owned()
    } else {
        return Err("no .uerpak or 1111 module found (place uer_v2.1.uerpak next to uer-launcher or pass --pak <path>)".into());
    };

    let (ini_w, ini_h) = read_options_ini_resolution(&game_dir).unwrap_or((1920, 1080));
    let width = width_override.unwrap_or(ini_w);
    let height = height_override.unwrap_or(ini_h);

    let module = BBModule::parse(raw_module_bytes)
        .map_err(|e| format!("parse 1111 module: {e}"))?;
    let loaded = LoadedAot::load_prebuilt(&aot_path)?;
    eprintln!(
        "[Launcher] renderer={}, ssao={}, msaa={}x, tm={}, aa={}, {}x{} | game_dir='{}' | aot='{}'",
        render_path.label(),
        ssao_mode.label(),
        msaa_samples,
        tonemap.label(),
        aa_mode.label(),
        width,
        height,
        game_dir.display(),
        loaded.so_path.display(),
    );

    let cfg = RunConfig {
        game_dir,
        width,
        height,
        headless,
        validation,
        max_frames,
        max_steps,
        dump_frame,
        trace_calls,
        events,
        tonemap,
        exposure,
        pak: pak_path,
        use_aot: true,
        aot_rebuild: false,
        aot_single_cgu: false,
        aa_mode,
        ssao_mode,
        render_path,
        msaa_samples,
    };

    let t_start = std::time::Instant::now();
    let mut vm = BlitzVm::new_for_aot(&module, cfg)?;
    loaded.execute_prebuilt(&mut vm)?;

    let total_s = t_start.elapsed().as_secs_f64();
    let load_s = vm
        .vk
        .prof
        .first_deferred_time
        .map(|t| t.duration_since(t_start).as_secs_f64())
        .unwrap_or(total_s);
    let play_s = (total_s - load_s).max(1e-6);
    eprintln!(
        "[Launcher] Done: frames={}, deferred={}, steps={}, total={:.2}s (load={:.2}s, 3d={:.1} FPS)",
        vm.vk.frames_rendered,
        vm.vk.deferred_frames_rendered,
        vm.steps,
        total_s,
        load_s,
        vm.vk.deferred_frames_rendered as f64 / play_s,
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run_launcher(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

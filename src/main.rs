use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use uerdecomp::encode::{encode_ir, pack_data_section};
use uerdecomp::hash::{KnownTable, evil_hash, evil_hash_str_back, evil_hash_to_str};
use uerdecomp::ir::{self, IrOp};
use uerdecomp::lifter::{lift_module, summarize_unhandled};
use uerdecomp::module::BBModule;
use uerdecomp::opt::{deduplicate_strings, optimize_ir};
use uerdecomp::{pak, runtime};
fn print_usage() {
    eprintln!(
        "\
uerdecomp - Blitz3D (ZiYueCommentary fork) 1111 decompiler & symbol tool

USAGE:
    uerdecomp decompile <1111_path> [OPTIONS]
        --known <file>          Load extra hash->name table (.inl, 'hash name', or wordlist); repeatable
        --no-default-known      Do not load embedded known_table.inl
        --no-rewrite            Skip renaming hashed symbols
        --no-opt                Skip IR optimization & string deduplication
        --out-ir <path>         Write encoded binary IR (default: out_ir.bin; pass 'none' to skip)
        --out-data <path>       Write packed data section (default: out_data.bin; pass 'none' to skip)
        --dump-ir <path>        Write human-readable IR listing to file
        --strict                Exit non-zero if any x86 instruction is unhandled or reloc missed

    uerdecomp inspect <1111_path> [OPTIONS]
        --known <file>                Load extra hash->name table; repeatable
        --no-default-known            Do not load embedded known_table.inl
        --dump-unknown-hashes <path>  Write unresolved u32 hashes (one per line, for CUDA cracker)
        --dump-table <path>           Extract plaintext names from unhashed 1111 as .inl table

    uerdecomp fix-dump <1111_path> <out_path>
        Patch internal relocations in-place (replaces FIX_N_DUMP for IDA).

    uerdecomp hash <name>...
        Compute evil_hash and encoded identifier suffix for each name.

    uerdecomp unhash <encoded>...
        Decode obfuscated identifier suffix(es) back to u32 hash.

    uerdecomp dump-ssa <1111_path> [--out <path>] [--no-opt] [--known <file>]
        Lift 1111 into typed CFG + SSA IR (uer-recomp), run optimization passes, and dump stats/listing.

    uerdecomp pack <game_dir> <out.uerpak> [--1111 <path>] [--codec none|zxc|lz4|zstd] [--level <N>]
        Cook game assets into an mmap-ready AAA .uerpak v2 container (BCn mipmaps + meshopt/quantized/BVH rmesh & b3d + static compression).

    uerdecomp pak-info <file.uerpak>
        Inspect TOC & cooked asset breakdown of a .uerpak container.

    uerdecomp run <1111_path> --game-dir <dir> [OPTIONS]
        Run a Blitz3D 1111 module on the IR VM or Cached LLVM AoT + Vulkan 1.4 DescriptorHeap renderer.
        --aot                   Execute via cached LLVM (inkwell + TBAA) AoT native .so (env: UER_AOT=1)
        --aot-rebuild           Force recompilation of cached AoT .so
        --aot-single-cgu        Compile all AoT functions in a single LLVM codegen unit (full IPO; env: UER_AOT_SINGLE_CGU=1)
        --pak <file.uerpak>     Mount cooked AAA .uerpak container for zero-copy asset loading
        --headless              Render offscreen without spawning any OS window
        --width <N>             Render width (default: 1280)
        --height <N>            Render height (default: 720)
        --max-frames <N>        Stop cleanly after rendering N frames (0 = unlimited)
        --max-steps <N>         Stop cleanly after executing N IR instructions (0 = unlimited)
        --dump-frame <path>     Save final rendered frame to PNG
        --hdr                   Enable HDR (R16G16B16A16F) + Bloom + AgX tonemapping (env: UER_HDR=1)
        --tonemap <mode>        Tonemapper: uer (default), agx, aces, pbr-neutral, reinhard (env: UER_TONEMAP)
        --exposure <ev>         HDR exposure offset in stops (default: 0.0; env: UER_EXPOSURE)
        --aa <mode>             Anti-aliasing: off (default), fxaa-ps, fxaa-cs, smaa-ps, smaa-cs (env: UER_AA)
        --ssao <mode>           SSAO mode: prepass (default), depth (reconstructed normals), off (env: UER_SSAO)
        --renderer <path>       3D render path: deferred (default), forward+ (env: UER_RENDERER)
        --msaa <N>              Hardware MSAA for forward+: 1/off (default), 4, 8 (env: UER_MSAA)
        --validation            Enable VK_LAYER_KHRONOS_validation
        --trace-calls           Log foreign runtime calls
        --known <file>          Load extra hash->name table; repeatable"
    );
}

fn load_known_table(extra: &[PathBuf], use_default: bool) -> Result<KnownTable, String> {
    let mut table = if use_default {
        KnownTable::with_default()
    } else {
        KnownTable::new()
    };
    for p in extra {
        let added = table
            .load_file(p)
            .map_err(|e| format!("failed to load known table '{}': {e}", p.display()))?;
        eprintln!("Loaded {added} entries from {}", p.display());
    }
    Ok(table)
}

fn cmd_decompile(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("decompile requires <1111_path>".into());
    }
    let input = PathBuf::from(&args[0]);
    let mut extra_known = Vec::new();
    let mut use_default_known = true;
    let mut do_rewrite = true;
    let mut do_opt = true;
    let mut out_ir: Option<PathBuf> = Some(PathBuf::from("out_ir.bin"));
    let mut out_data: Option<PathBuf> = Some(PathBuf::from("out_data.bin"));
    let mut dump_ir: Option<PathBuf> = None;
    let mut strict = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--known" => {
                i += 1;
                let v = args.get(i).ok_or("--known requires a path")?;
                extra_known.push(PathBuf::from(v));
            }
            "--no-default-known" => use_default_known = false,
            "--no-rewrite" => do_rewrite = false,
            "--no-opt" => do_opt = false,
            "--out-ir" => {
                i += 1;
                let v = args.get(i).ok_or("--out-ir requires a path")?;
                out_ir = if v == "none" { None } else { Some(PathBuf::from(v)) };
            }
            "--out-data" => {
                i += 1;
                let v = args.get(i).ok_or("--out-data requires a path")?;
                out_data = if v == "none" { None } else { Some(PathBuf::from(v)) };
            }
            "--dump-ir" => {
                i += 1;
                let v = args.get(i).ok_or("--dump-ir requires a path")?;
                dump_ir = Some(PathBuf::from(v));
            }
            "--strict" => strict = true,
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let known = load_known_table(&extra_known, use_default_known)?;
    let mut module = BBModule::from_file(&input)
        .map_err(|e| format!("failed to parse '{}': {e}", input.display()))?;

    println!(
        "Loaded {}: code={} B ({} KB), syms={}, rel_relocs={}, abs_relocs={}",
        input.display(),
        module.code.len(),
        module.code.len() >> 10,
        module.syms.len(),
        module.rel_relocs_count,
        module.abs_relocs_count
    );

    if do_rewrite {
        let rw = module.rewrite_known_symbols(&known);
        println!(
            "Symbol rewrite (table={}): local={}/{}, foreign={}/{}",
            known.len(),
            rw.local_matched,
            rw.local_matched + rw.local_unmatched,
            rw.foreign_matched,
            rw.foreign_matched + rw.foreign_unmatched
        );
    }

    let mut lifted = lift_module(&module);
    println!(
        "Lifted code [0x0..0x{:08X}] ({} KB): {} x86 instrs -> {} IR nodes | unhandled={} | missed_relocs={}",
        lifted.code_end,
        lifted.code_end >> 10,
        lifted.decoded_count,
        lifted.ir.len(),
        lifted.unhandled.len(),
        lifted.missed_relocs
    );

    if !lifted.unhandled.is_empty() {
        let summary = summarize_unhandled(&lifted.unhandled);
        eprintln!("Top unhandled x86 instructions (unique={}):", summary.len());
        for (text, count) in summary.iter().take(25) {
            eprintln!("  {count:6}x  {text}");
        }
        eprintln!("First 5 unhandled occurrences:");
        for u in lifted.unhandled.iter().take(5) {
            eprintln!("  @{:08X}  {} (reloc={})", u.offset, u.text, u.has_reloc);
        }
    }

    let mut ignored_syms = std::collections::HashSet::new();
    if do_opt {
        let mut opt_stats = optimize_ir(&mut lifted.ir);
        ignored_syms = deduplicate_strings(&mut lifted.ir, &module, &mut opt_stats);
        println!(
            "Optimized IR: {} -> {} nodes (coalesced={}, dead_reg={}, dead_push={}, str_dedup={} / {} B)",
            opt_stats.before,
            opt_stats.after,
            opt_stats.coalesced,
            opt_stats.dead_reg_removed,
            opt_stats.dead_push_removed,
            opt_stats.strings_deduped,
            opt_stats.string_bytes_saved
        );
    }

    if let Some(dump_path) = dump_ir {
        write_ir_listing(&dump_path, &lifted.ir, &module)
            .map_err(|e| format!("failed to write IR dump '{}': {e}", dump_path.display()))?;
        println!("Wrote IR listing to {}", dump_path.display());
    }

    if let Some(ir_path) = out_ir {
        let encoded = encode_ir(&lifted.ir, &module);
        fs::write(&ir_path, &encoded)
            .map_err(|e| format!("failed to write '{}': {e}", ir_path.display()))?;
        println!(
            "Wrote encoded IR to {} ({} B / {} KB)",
            ir_path.display(),
            encoded.len(),
            encoded.len() >> 10
        );
    }

    if let Some(data_path) = out_data {
        let data = pack_data_section(&module, lifted.code_end, &ignored_syms);
        fs::write(&data_path, &data)
            .map_err(|e| format!("failed to write '{}': {e}", data_path.display()))?;
        println!(
            "Wrote packed data to {} ({} B / {} KB)",
            data_path.display(),
            data.len(),
            data.len() >> 10
        );
    }

    if strict && (!lifted.unhandled.is_empty() || lifted.missed_relocs > 0) {
        return Err(format!(
            "strict mode failed: unhandled={}, missed_relocs={}",
            lifted.unhandled.len(),
            lifted.missed_relocs
        ));
    }

    Ok(())
}

fn write_ir_listing(path: &Path, ir: &[ir::IrNode], module: &BBModule) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    for node in ir {
        if matches!(node.op, IrOp::Enter { .. }) {
            writeln!(w)?;
        }
        for &sym_idx in &node.sym_defs {
            if let Some(sym) = module.syms.get(sym_idx as usize) {
                writeln!(w, "{}:", sym.name)?;
            }
        }
        writeln!(w, "  @{:08X}  {}", node.offset, node.op)?;
    }
    w.flush()
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("inspect requires <1111_path>".into());
    }
    let input = PathBuf::from(&args[0]);
    let mut extra_known = Vec::new();
    let mut use_default_known = true;
    let mut dump_unknown: Option<PathBuf> = None;
    let mut dump_table: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--known" => {
                i += 1;
                let v = args.get(i).ok_or("--known requires a path")?;
                extra_known.push(PathBuf::from(v));
            }
            "--no-default-known" => use_default_known = false,
            "--dump-unknown-hashes" => {
                i += 1;
                let v = args.get(i).ok_or("--dump-unknown-hashes requires a path")?;
                dump_unknown = Some(PathBuf::from(v));
            }
            "--dump-table" => {
                i += 1;
                let v = args.get(i).ok_or("--dump-table requires a path")?;
                dump_table = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let known = load_known_table(&extra_known, use_default_known)?;
    let module = BBModule::from_file(&input)
        .map_err(|e| format!("failed to parse '{}': {e}", input.display()))?;

    let unknowns = module.collect_unknown_hashes(&known);
    let foreign_syms = module.foreign_symbols_sorted();
    let has_sgnzero = module.syms.iter().any(|s| s.name.starts_with("SGNZERO"));
    println!("File: {}", input.display());
    println!(
        "  total={} B, code={} B, syms={}, rel_relocs={}, abs_relocs={}, unique_foreign={}",
        module.raw.len(),
        module.code.len(),
        module.syms.len(),
        module.rel_relocs_count,
        module.abs_relocs_count,
        foreign_syms.len()
    );
    println!(
        "  ZiYue FSGN labels (SGNZERO*): {}",
        if has_sgnzero { "yes" } else { "no" }
    );
    let (mut na, mut nt, mut nf, mut nv, mut nforeign) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for u in &unknowns {
        match u.kind {
            'a' => na += 1,
            't' => nt += 1,
            'f' => nf += 1,
            'v' => nv += 1,
            _ => {}
        }
        if u.foreign {
            nforeign += 1;
        }
    }
    println!(
        "  Unresolved hashed symbols: {} (a={na}, t={nt}, f={nf}, v={nv}; foreign={nforeign})",
        unknowns.len()
    );
    if !unknowns.is_empty() {
        let sample: Vec<String> = unknowns
            .iter()
            .take(5)
            .map(|u| match u.rva {
                Some(rva) => format!("{}@{rva:08X}({})", u.symbol_name, u.hash),
                None => format!("{}[foreign]({})", u.symbol_name, u.hash),
            })
            .collect();
        println!("  Sample unresolved: {}", sample.join(", "));
    }

    if let Some(path) = dump_unknown {
        let mut f = BufWriter::new(
            File::create(&path).map_err(|e| format!("create '{}': {e}", path.display()))?,
        );
        let mut unique_hashes: Vec<u32> = unknowns.iter().map(|u| u.hash).collect();
        unique_hashes.sort_unstable();
        unique_hashes.dedup();
        for h in &unique_hashes {
            writeln!(f, "{h}").map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())?;
        println!(
            "Wrote {} unique unresolved hashes to {}",
            unique_hashes.len(),
            path.display()
        );
    }

    if let Some(path) = dump_table {
        let table = module.extract_plaintext_names();
        let mut f = BufWriter::new(
            File::create(&path).map_err(|e| format!("create '{}': {e}", path.display()))?,
        );
        for (h, name) in &table {
            writeln!(f, "m[{h}] = \"{name}\";").map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())?;
        println!("Wrote {} table entries to {}", table.len(), path.display());
    }

    Ok(())
}

fn cmd_fix_dump(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("fix-dump requires <1111_path> <out_path>".into());
    }
    let input = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    let module = BBModule::from_file(&input)
        .map_err(|e| format!("failed to parse '{}': {e}", input.display()))?;
    let st = module
        .fix_and_dump(&output)
        .map_err(|e| format!("failed to write '{}': {e}", output.display()))?;
    println!(
        "Wrote {} (rel_fixed={}, rel_foreign_stubbed={}, abs_fixed={}, abs_foreign_skipped={})",
        output.display(),
        st.rel_fixed,
        st.rel_foreign_stubbed,
        st.abs_fixed,
        st.abs_foreign_skipped
    );
    Ok(())
}

fn cmd_hash(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("hash requires at least one <name>".into());
    }
    for name in args {
        let h = evil_hash(name);
        let enc = evil_hash_to_str(h);
        println!("{name}\t{h}\t0x{h:08X}\t{enc}");
    }
    Ok(())
}

fn cmd_unhash(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("unhash requires at least one <encoded>".into());
    }
    for raw in args {
        let suffix = if raw.len() >= 3 && raw.starts_with('_') {
            &raw[2..]
        } else {
            raw.as_str()
        };
        match evil_hash_str_back(suffix) {
            Some(h) => println!("{raw}\t{h}\t0x{h:08X}"),
            None => eprintln!("{raw}\tINVALID"),
        }
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("run requires <1111_path>".into());
    }
    let input = PathBuf::from(&args[0]);
    let mut game_dir = PathBuf::from(".");
    let mut extra_known = Vec::new();
    let mut headless = false;
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut max_frames = 0u64;
    let mut max_steps = 0u64;
    let mut dump_frame: Option<PathBuf> = None;
    let mut validation = false;
    let mut trace_calls = false;
    let mut events: Vec<runtime::input::HeadlessEvent> = Vec::new();
    let mut tonemap = runtime::vk_renderer::TonemapMode::from_env();
    let mut exposure: f32 = std::env::var("UER_EXPOSURE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let mut pak: Option<PathBuf> = None;
    let mut use_aot = std::env::var("UER_AOT")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
    let mut aot_rebuild = false;
    let mut aot_single_cgu = std::env::var("UER_AOT_SINGLE_CGU")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
    let mut aa_mode = uer_aa::AaMode::from_env();
    let mut ssao_mode = runtime::vk_renderer::SsaoMode::from_env();
    let mut render_path = runtime::vk_renderer::RenderPath::from_env();
    let mut msaa_samples = runtime::vk_renderer::msaa_samples_from_env();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--game-dir" => {
                i += 1;
                game_dir = PathBuf::from(args.get(i).ok_or("--game-dir requires a path")?);
            }
            "--known" => {
                i += 1;
                extra_known.push(PathBuf::from(args.get(i).ok_or("--known requires a path")?));
            }
            "--headless" => headless = true,
            "--validation" => validation = true,
            "--trace-calls" => trace_calls = true,
            "--aot" => use_aot = true,
            "--vm" => use_aot = false,
            "--aot-rebuild" => {
                use_aot = true;
                aot_rebuild = true;
            }
            "--aot-single-cgu" => {
                use_aot = true;
                aot_single_cgu = true;
            }
            "--pak" => {
                i += 1;
                pak = Some(PathBuf::from(args.get(i).ok_or("--pak requires a .uerpak path")?));
            }
            "--aa" => {
                i += 1;
                let m = args
                    .get(i)
                    .ok_or("--aa requires a mode (off|fxaa-ps|fxaa-cs|smaa-ps|smaa-cs)")?;
                aa_mode = uer_aa::AaMode::parse(m)?;
            }
            "--ssao" => {
                i += 1;
                let s = args.get(i).ok_or("--ssao requires off, prepass, or depth")?;
                ssao_mode = runtime::vk_renderer::SsaoMode::parse(s)?;
            }
            "--renderer" => {
                i += 1;
                let r = args.get(i).ok_or("--renderer requires deferred or forward+")?;
                render_path = runtime::vk_renderer::RenderPath::parse(r)?;
            }
            "--msaa" => {
                i += 1;
                let m = args.get(i).ok_or("--msaa requires 1/off, 4, or 8")?;
                msaa_samples = runtime::vk_renderer::parse_msaa_samples(m)?;
            }
            "--hdr" => {
                if tonemap == runtime::vk_renderer::TonemapMode::Uer {
                    tonemap = runtime::vk_renderer::TonemapMode::Agx;
                }
            }
            "--tonemap" => {
                i += 1;
                let m = args.get(i).ok_or("--tonemap requires a mode (uer|agx|aces|pbr-neutral|reinhard)")?;
                tonemap = runtime::vk_renderer::TonemapMode::parse(m)?;
            }
            "--exposure" => {
                i += 1;
                exposure = args
                    .get(i)
                    .ok_or("--exposure requires a float EV value")?
                    .parse()
                    .map_err(|_| "invalid --exposure")?;
            }
            "--width" => {
                i += 1;
                width = args
                    .get(i)
                    .ok_or("--width requires a number")?
                    .parse()
                    .map_err(|_| "invalid --width")?;
            }
            "--height" => {
                i += 1;
                height = args
                    .get(i)
                    .ok_or("--height requires a number")?
                    .parse()
                    .map_err(|_| "invalid --height")?;
            }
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
                let spec = args.get(i).ok_or("--click requires frame:x:y")?;
                let parts: Vec<&str> = spec.split(':').collect();
                if parts.len() != 3 {
                    return Err("invalid --click (expected frame:x:y)".into());
                }
                let frame: u64 = parts[0].parse().map_err(|_| "invalid click frame")?;
                let x: u32 = parts[1].parse().map_err(|_| "invalid click x")?;
                let y: u32 = parts[2].parse().map_err(|_| "invalid click y")?;
                events.push(runtime::input::HeadlessEvent::Click { frame, x, y });
            }
            "--key" => {
                i += 1;
                let spec = args.get(i).ok_or("--key requires frame:scancode[:ascii]")?;
                let parts: Vec<&str> = spec.split(':').collect();
                if parts.len() < 2 || parts.len() > 3 {
                    return Err("invalid --key (expected frame:scancode[:ascii])".into());
                }
                let frame: u64 = parts[0].parse().map_err(|_| "invalid key frame")?;
                let scancode: u8 = parts[1].parse().map_err(|_| "invalid key scancode")?;
                let ascii: u8 = if parts.len() == 3 {
                    parts[2].parse().map_err(|_| "invalid key ascii")?
                } else {
                    match scancode {
                        1 => 27,
                        28 => 13,
                        57 => b' ',
                        _ => 0,
                    }
                };
                events.push(runtime::input::HeadlessEvent::Key {
                    frame,
                    scancode,
                    ascii,
                });
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let known = load_known_table(&extra_known, true)?;
    let mut module = if input.extension().is_some_and(|e| e.eq_ignore_ascii_case("uerpak")) {
        let arc = pak::PakArchive::open(&input)?;
        let raw = arc
            .get_embedded_module()
            .ok_or_else(|| format!("'{}' has no embedded 1111 module", input.display()))?;
        if pak.is_none() {
            pak = Some(input.clone());
        }
        BBModule::parse(raw.to_vec()).map_err(|e| format!("failed to parse embedded 1111: {e}"))?
    } else {
        BBModule::from_file(&input)
            .map_err(|e| format!("failed to parse '{}': {e}", input.display()))?
    };
    let rw = module.rewrite_known_symbols(&known);
    eprintln!(
        "Loaded {} (local={}/{}, foreign={}/{})",
        input.display(),
        rw.local_matched,
        rw.local_matched + rw.local_unmatched,
        rw.foreign_matched,
        rw.foreign_matched + rw.foreign_unmatched
    );

    let lifted = lift_module(&module);
    if !lifted.unhandled.is_empty() || lifted.missed_relocs > 0 {
        return Err(format!(
            "lift incomplete: unhandled={}, missed_relocs={}",
            lifted.unhandled.len(),
            lifted.missed_relocs
        ));
    }

    let cfg = runtime::vm::RunConfig {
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
        pak,
        use_aot,
        aot_rebuild,
        aot_single_cgu,
        aa_mode,
        ssao_mode,
        render_path,
        msaa_samples,
    };
    let aot_pair = if cfg.use_aot {
        #[cfg(feature = "aot-compiler")]
        {
            let recomp_in = runtime::aot::to_recomp_input(&module, &lifted.ir);
            let ssa = uer_recomp::lift_to_ssa(&recomp_in, true);
            let cache_dir = PathBuf::from(".cache/aot");
            let loaded = runtime::aot::LoadedAot::compile_or_load(
                &ssa,
                &cache_dir,
                uer_recomp::AotBuildOptions {
                    force_rebuild: cfg.aot_rebuild,
                    single_cgu: cfg.aot_single_cgu,
                    target: uer_recomp::AotTarget::Host,
                    out_path: None,
                },
            )?;
            eprintln!(
                "[AoT] {} '{}' in {:.2}s (SSA: {} funcs, {} blocks, {} -> {} insts, folded={}, obj_cse={}, dce={}, shards={})",
                if loaded.cache_hit { "Loaded cached" } else { "Compiled" },
                loaded.so_path.display(),
                loaded.build_secs,
                ssa.stats.functions,
                ssa.stats.blocks,
                ssa.stats.ssa_insts_before_opt,
                ssa.stats.ssa_insts_after_opt,
                ssa.stats.constants_folded,
                ssa.stats.obj_loads_eliminated,
                ssa.stats.dce_removed,
                loaded.shards,
            );
            Some((ssa, loaded))
        }
        #[cfg(not(feature = "aot-compiler"))]
        {
            return Err("--aot requires building uerdecomp with the 'aot-compiler' feature".into());
        }
    } else {
        None
    };
    let t_start = std::time::Instant::now();
    let mut vm = runtime::vm::BlitzVm::new(&module, &lifted.ir, cfg)?;
    #[cfg(feature = "aot-compiler")]
    if let Some((ref ssa, ref loaded)) = aot_pair {
        loaded.execute(&mut vm, ssa)?;
    } else {
        vm.run()?;
    }
    #[cfg(not(feature = "aot-compiler"))]
    {
        let _ = aot_pair;
        vm.run()?;
    }
    let total_s = t_start.elapsed().as_secs_f64();
    let load_s = vm
        .vk
        .prof
        .first_deferred_time
        .map(|t| t.duration_since(t_start).as_secs_f64())
        .unwrap_or(total_s);
    let play_s = (total_s - load_s).max(1e-6);
    let play_fps = vm.vk.deferred_frames_rendered as f64 / play_s;
    eprintln!(
        "[VM] Finished: steps={}, frames={}, deferred_frames={}, bc_textures={}, entities={}, unhandled_foreigns={}",
        vm.steps,
        vm.vk.frames_rendered,
        vm.vk.deferred_frames_rendered,
        vm.vk.total_bc_compressed,
        vm.scene.entities.len(),
        vm.api.unhandled_foreigns.len()
    );
    let p = &vm.vk.prof;
    eprintln!(
        "[PROF] Wall: total={:.2}s, load={:.2}s, 3d_play={:.2}s ({:.1} FPS, {:.2} ms/frame)",
        total_s,
        load_s,
        play_s,
        play_fps,
        if vm.vk.deferred_frames_rendered > 0 {
            (play_s * 1000.0) / vm.vk.deferred_frames_rendered as f64
        } else {
            0.0
        }
    );
    if p.ts_frames > 0 {
        let n = p.ts_frames as f64;
        let df = vm.vk.deferred_frames_rendered.max(1) as f64;
        let (p1_lbl, p2_lbl) = if vm.vk.render_path == runtime::vk_renderer::RenderPath::ForwardPlus {
            ("zpre+cull+ao", "f+shade")
        } else {
            ("gbuf", "shade")
        };
        eprintln!(
            "[PROF] GPU ({} frames, renderer={}, tm={}, ssao={}, msaa={}x, aa={}): total={:.1}us | {}={:.1}us | {}={:.1}us | trans={:.1}us | aa={:.1}us | ui={:.1}us | avg_draws={:.1} | avg_lights={:.1}",
            p.ts_frames,
            vm.vk.render_path.label(),
            vm.vk.tonemap_mode.label(),
            vm.vk.ssao_mode.label(),
            vm.vk.msaa_samples,
            vm.vk.aa_mode.label(),
            p.total_ns / (n * 1000.0),
            p1_lbl,
            p.gbuf_ns / (n * 1000.0),
            p2_lbl,
            p.shade_ns / (n * 1000.0),
            p.trans_ns / (n * 1000.0),
            p.aa_ns / (n * 1000.0),
            p.ui_ns / (n * 1000.0),
            p.total_draws_opaque as f64 / df,
            p.total_lights_sum as f64 / df,
        );
    }
    eprintln!(
        "[PROF] Meshes: uploads={}, verts={}->{}, indices={}->{}, vbuf={:.2}MB, ibuf={:.2}MB",
        p.mesh_uploads,
        p.orig_verts,
        p.opt_verts,
        p.orig_indices,
        p.opt_indices,
        p.vbuf_bytes as f64 / (1024.0 * 1024.0),
        p.ibuf_bytes as f64 / (1024.0 * 1024.0),
    );
    if !vm.api.unhandled_foreigns.is_empty() {
        for (k, v) in &vm.api.unhandled_foreigns {
            eprintln!("  unhandled foreign: {k} ({v}x)");
        }
    }
    Ok(())
}
fn cmd_dump_ssa(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("dump-ssa requires <1111_path>".into());
    }
    let input = PathBuf::from(&args[0]);
    let mut out_path: Option<PathBuf> = None;
    let mut run_opt = true;
    let mut extra_known = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--no-opt" => run_opt = false,
            "--known" => {
                i += 1;
                extra_known.push(PathBuf::from(args.get(i).ok_or("--known requires a path")?));
            }
            other => return Err(format!("unknown dump-ssa option: {other}")),
        }
        i += 1;
    }
    let known = load_known_table(&extra_known, true)?;
    let mut module = BBModule::from_file(&input)
        .map_err(|e| format!("failed to parse '{}': {e}", input.display()))?;
    module.rewrite_known_symbols(&known);
    let lifted = lift_module(&module);
    let recomp_in = runtime::aot::to_recomp_input(&module, &lifted.ir);
    let ssa = uer_recomp::lift_to_ssa(&recomp_in, run_opt);
    eprintln!(
        "[SSA] {} funcs, {} blocks, {} -> {} insts (folded={}, obj_cse={}, dce={}, dead_bbs={})",
        ssa.stats.functions,
        ssa.stats.blocks,
        ssa.stats.ssa_insts_before_opt,
        ssa.stats.ssa_insts_after_opt,
        ssa.stats.constants_folded,
        ssa.stats.obj_loads_eliminated,
        ssa.stats.dce_removed,
        ssa.stats.unreachable_blocks_removed,
    );
    if let Some(p) = out_path {
        let text = uer_recomp::dump_ssa_text(&ssa, None);
        fs::write(&p, text).map_err(|e| format!("write '{}': {e}", p.display()))?;
        eprintln!("[SSA] Wrote {}", p.display());
    }
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("pack requires <game_dir> <out.uerpak>".into());
    }
    let game_dir = PathBuf::from(&args[0]);
    let out_pak = PathBuf::from(&args[1]);
    let mut module_1111: Option<PathBuf> = None;
    let mut opts = pak::PackOptions::default();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--1111" => {
                i += 1;
                module_1111 = Some(PathBuf::from(args.get(i).ok_or("--1111 requires a path")?));
            }
            "--codec" => {
                i += 1;
                let c = args
                    .get(i)
                    .ok_or("--codec requires one of: none, zxc, lz4, zstd")?;
                opts.codec = pak::PakCodec::parse(c)?;
            }
            "--level" => {
                i += 1;
                opts.level = args
                    .get(i)
                    .ok_or("--level requires an integer")?
                    .parse::<i32>()
                    .map_err(|_| "invalid --level value")?;
            }
            other => return Err(format!("unknown pack option: {other}")),
        }
        i += 1;
    }
    let stats = pak::pack_game_dir(&game_dir, &out_pak, module_1111.as_deref(), opts)?;
    let ratio = if stats.uncompressed_bytes > 0 {
        (stats.output_bytes as f64 / stats.uncompressed_bytes as f64) * 100.0
    } else {
        100.0
    };
    eprintln!(
        "[PAK] Packed '{}' in {:.2}s (codec={}, lvl={}): {:.1} MB / {:.1} MB raw ({:.1}%), {} entries ({} BCn tex, {} rmesh, {} b3d, {} raw, module={})",
        out_pak.display(),
        stats.elapsed_secs,
        stats.codec.label(),
        opts.level,
        stats.output_bytes as f64 / (1024.0 * 1024.0),
        stats.uncompressed_bytes as f64 / (1024.0 * 1024.0),
        ratio,
        stats.total_entries,
        stats.cooked_textures,
        stats.cooked_rmeshes,
        stats.cooked_b3ds,
        stats.raw_files,
        stats.has_module,
    );
    Ok(())
}

fn cmd_pak_info(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("pak-info requires <file.uerpak>".into());
    }
    let arc = pak::PakArchive::open(Path::new(&args[0]))?;
    let s = arc.summary();
    let ratio = if s.raw_total_bytes > 0 {
        (s.file_bytes as f64 / s.raw_total_bytes as f64) * 100.0
    } else {
        100.0
    };
    eprintln!(
        "[PAK] '{}' ({:.2} MB / {:.2} MB raw = {:.1}%, codec={}): {} entries | {} BCn tex ({:.2} MB) | {} rmesh ({:.2} MB) | {} b3d ({:.2} MB) | {} raw ({:.2} MB) | embedded_1111={}",
        args[0],
        s.file_bytes as f64 / (1024.0 * 1024.0),
        s.raw_total_bytes as f64 / (1024.0 * 1024.0),
        ratio,
        s.codec.label(),
        s.entry_count,
        s.cooked_textures,
        s.cooked_texture_bytes as f64 / (1024.0 * 1024.0),
        s.cooked_rmeshes,
        s.cooked_rmesh_bytes as f64 / (1024.0 * 1024.0),
        s.cooked_b3ds,
        s.cooked_b3d_bytes as f64 / (1024.0 * 1024.0),
        s.raw_files,
        s.raw_file_bytes as f64 / (1024.0 * 1024.0),
        s.has_embedded_module,
    );
    Ok(())
}
#[cfg(feature = "aot-compiler")]
fn cmd_aot_build(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("aot-build requires <1111_or_pak> [--target host|linux|windows|all] [--out <path_or_dir>] [--single-cgu] [--rebuild]".into());
    }
    let input = PathBuf::from(&args[0]);
    let mut target_arg = "host".to_owned();
    let mut out_arg: Option<PathBuf> = None;
    let mut single_cgu = false;
    let mut force_rebuild = false;
    let mut extra_known: Vec<PathBuf> = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                target_arg = args.get(i).ok_or("--target requires host|linux|windows|all")?.clone();
            }
            "-o" | "--out" => {
                i += 1;
                out_arg = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--single-cgu" => single_cgu = true,
            "--rebuild" | "--force" => force_rebuild = true,
            "--known" => {
                i += 1;
                extra_known.push(PathBuf::from(args.get(i).ok_or("--known requires a path")?));
            }
            other => return Err(format!("unknown aot-build flag: {other}")),
        }
        i += 1;
    }

    let raw_bytes = if input.extension().is_some_and(|e| e.eq_ignore_ascii_case("uerpak")) {
        let archive = pak::PakArchive::open(&input)?;
        archive
            .get_embedded_module()
            .ok_or_else(|| format!("pak '{}' has no embedded 1111 module", input.display()))?
            .into_owned()
    } else {
        fs::read(&input).map_err(|e| format!("read '{}': {e}", input.display()))?
    };

    let known = load_known_table(&extra_known, true)?;
    let mut module = BBModule::parse(raw_bytes)
        .map_err(|e| format!("parse 1111 '{}': {e}", input.display()))?;
    module.rewrite_known_symbols(&known);
    let lifted = lift_module(&module);
    if !lifted.unhandled.is_empty() || lifted.missed_relocs > 0 {
        return Err(format!(
            "lift incomplete: unhandled={}, missed_relocs={}",
            lifted.unhandled.len(),
            lifted.missed_relocs
        ));
    }
    let recomp_in = runtime::aot::to_recomp_input(&module, &lifted.ir);
    let ssa = uer_recomp::lift_to_ssa(&recomp_in, true);

    let targets: Vec<uer_recomp::AotTarget> = if target_arg.eq_ignore_ascii_case("all")
        || target_arg.eq_ignore_ascii_case("both")
    {
        vec![uer_recomp::AotTarget::LinuxX64, uer_recomp::AotTarget::WindowsX64]
    } else {
        vec![uer_recomp::AotTarget::parse(&target_arg)?]
    };

    let cache_dir = PathBuf::from(".cache/aot");
    for t in targets {
        let explicit_out = out_arg.as_ref().map(|p| {
            if p.is_dir() || target_arg.eq_ignore_ascii_case("all") || target_arg.eq_ignore_ascii_case("both") {
                p.join(format!("uer_game.{}", t.ext()))
            } else {
                p.clone()
            }
        });
        let built = uer_recomp::compile_ssa_to_cached_so(
            &ssa,
            &cache_dir,
            uer_recomp::AotBuildOptions {
                force_rebuild: force_rebuild || explicit_out.is_some(),
                single_cgu,
                target: t,
                out_path: explicit_out,
            },
        )?;
        eprintln!(
            "[AoT] Built {} -> '{}' in {:.2}s (shards={}, {} funcs, {} foreigns)",
            t.triple(),
            built.so_path.display(),
            built.build_secs,
            built.shards,
            ssa.funcs.len(),
            ssa.foreign_symbols.len(),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "decompile" => cmd_decompile(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "fix-dump" => cmd_fix_dump(&args[1..]),
        "hash" => cmd_hash(&args[1..]),
        "unhash" => cmd_unhash(&args[1..]),
        "dump-ssa" => cmd_dump_ssa(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "pak-info" => cmd_pak_info(&args[1..]),
        #[cfg(feature = "aot-compiler")]
        "aot-build" => cmd_aot_build(&args[1..]),
        "run" => cmd_run(&args[1..]),
        other => Err(format!("unknown subcommand: {other}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

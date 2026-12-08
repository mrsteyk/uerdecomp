use std::env;
use std::path::{Path, PathBuf};

fn apply_feature_macros(build: &mut cc::Build) {
    let target = env::var("TARGET").unwrap_or_default();
    if target.contains("linux") || target.contains("gnu") {
        build.define("_GNU_SOURCE", None);
        build.define("_FILE_OFFSET_BITS", Some("64"));
    }
    build.define("ZXC_STATIC_DEFINE", None);
}

fn compile_variant(include_dir: &Path, src_lib: &Path, suffix: &str, flags: &[&str]) {
    for unit in ["zxc_compress", "zxc_decompress", "zxc_huffman"] {
        let mut build = cc::Build::new();
        build
            .include(include_dir)
            .include(src_lib)
            .include(src_lib.join("vendors"))
            .file(src_lib.join(format!("{unit}.c")))
            .define("ZXC_FUNCTION_SUFFIX", suffix)
            .opt_level(3)
            .warnings(false);
        apply_feature_macros(&mut build);
        for flag in flags {
            build.flag_if_supported(flag);
        }
        build.compile(&format!("{unit}{suffix}"));
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let zxc_root = manifest_dir.join("vendor/zxc");
    let include_dir = zxc_root.join("include");
    let src_lib = zxc_root.join("src/lib");

    println!("cargo:rerun-if-changed={}", include_dir.display());
    println!("cargo:rerun-if-changed={}", src_lib.display());

    let mut core = cc::Build::new();
    core.include(&include_dir)
        .include(&src_lib)
        .include(src_lib.join("vendors"))
        .file(src_lib.join("zxc_common.c"))
        .file(src_lib.join("zxc_pivco_tables.c"))
        .file(src_lib.join("zxc_dict.c"))
        .file(src_lib.join("zxc_dispatch.c"))
        .file(src_lib.join("zxc_driver.c"))
        .file(src_lib.join("zxc_seekable.c"))
        .file(src_lib.join("zxc_pstream.c"))
        .opt_level(3)
        .warnings(false);
    let target = env::var("TARGET").unwrap_or_default();
    let is_msvc = target.contains("msvc");
    if !is_msvc {
        core.flag_if_supported("-pthread");
    }
    apply_feature_macros(&mut core);
    core.compile("zxc_core");

    // Baseline scalar/SSE2 variant (always required by zxc_dispatch.c)
    compile_variant(&include_dir, &src_lib, "_default", &[]);

    if target.contains("x86_64") {
        if is_msvc {
            compile_variant(&include_dir, &src_lib, "_avx2", &["/arch:AVX2"]);
            compile_variant(&include_dir, &src_lib, "_avx512", &["/arch:AVX512"]);
        } else {
            compile_variant(
                &include_dir,
                &src_lib,
                "_avx2",
                &["-mavx2", "-mbmi", "-mbmi2", "-mlzcnt"],
            );
            compile_variant(
                &include_dir,
                &src_lib,
                "_avx512",
                &[
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512vbmi",
                    "-mavx512vbmi2",
                    "-mbmi",
                    "-mbmi2",
                    "-mlzcnt",
                ],
            );
        }
    }
}

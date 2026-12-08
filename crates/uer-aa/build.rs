use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn parse_c_hex_array(path: &Path, expected_len: usize) -> Vec<u8> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read SMAA LUT '{}': {e}", path.display()));
    let start = text
        .find('{')
        .unwrap_or_else(|| panic!("no '{{' in '{}'", path.display()));
    let end = text
        .rfind('}')
        .unwrap_or_else(|| panic!("no '}}' in '{}'", path.display()));
    let mut out = Vec::with_capacity(expected_len);
    for tok in text[start + 1..end].split([',', ' ', '\n', '\r', '\t']) {
        let t = tok.trim();
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            let v = u8::from_str_radix(hex, 16)
                .unwrap_or_else(|e| panic!("bad hex '{t}' in '{}': {e}", path.display()));
            out.push(v);
        }
    }
    assert_eq!(
        out.len(),
        expected_len,
        "unexpected LUT length in '{}': got {}, expected {}",
        path.display(),
        out.len(),
        expected_len
    );
    out
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // 1. Extract official SMAA AreaTex (160x560 RG8) and SearchTex (64x16 R8) from ../../smaa/Textures/
    let smaa_tex_dir = manifest_dir
        .join("../../../../smaa/Textures")
        .canonicalize()
        .expect("expected ../../smaa/Textures next to SCPCB/");
    let area_h = smaa_tex_dir.join("AreaTex.h");
    let search_h = smaa_tex_dir.join("SearchTex.h");
    println!("cargo:rerun-if-changed={}", area_h.display());
    println!("cargo:rerun-if-changed={}", search_h.display());

    let area_bytes = parse_c_hex_array(&area_h, 160 * 560 * 2);
    let search_bytes = parse_c_hex_array(&search_h, 64 * 16);
    fs::write(out_dir.join("area_tex.bin"), &area_bytes).unwrap();
    fs::write(out_dir.join("search_tex.bin"), &search_bytes).unwrap();

    // 2. Compile all 10 AA Slang shaders to SPIR-V 1.6 (VK_EXT_descriptor_heap + untyped pointers)
    let shader_dir = manifest_dir.join("shaders");
    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("aa_common.slang").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("smaa_core.slang").display()
    );

    let shaders = [
        "fxaa_ps",
        "fxaa_cs_pass1",
        "fxaa_cs_resolve",
        "fxaa_cs_pass2",
        "smaa_ps_edge",
        "smaa_ps_weight",
        "smaa_ps_blend",
        "smaa_cs_edge",
        "smaa_cs_weight",
        "smaa_cs_blend",
    ];

    for name in &shaders {
        let src = shader_dir.join(format!("{name}.slang"));
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out_dir.join(format!("{name}.spv"));
        let status = Command::new("slangc")
            .arg(&src)
            .args([
                "-I",
                shader_dir.to_str().unwrap(),
                "-target",
                "spirv",
                "-profile",
                "spirv_1_6+spvDescriptorHeapEXT+SPV_KHR_untyped_pointers",
                "-fvk-use-scalar-layout",
                "-spirv-unified-descriptor-heap-stride",
                "-emit-spirv-directly",
                "-O2",
                "-o",
            ])
            .arg(&dst)
            .status()
            .expect("failed to invoke slangc");
        assert!(
            status.success(),
            "slangc failed to compile {}",
            src.display()
        );
    }
}

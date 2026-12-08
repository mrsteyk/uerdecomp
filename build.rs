use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shaders = [
        "sprite2d",
        "deferred_gbuffer",
        "deferred_input",
        "deferred_shade",
        "forward_plus_depth",
        "forward_plus_depth_normal",
        "forward_plus_cull",
        "forward_plus",
        "ssao",
        "ssao_blur",
        "bloom",
        "hdr_tonemap",
    ];

    println!("cargo:rerun-if-changed=shaders/common.slang");
    for name in &shaders {
        let src = format!("shaders/{name}.slang");
        println!("cargo:rerun-if-changed={src}");
        let dst = out_dir.join(format!("{name}.spv"));

        let status = Command::new("slangc")
            .args([
                &src,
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
            .expect("failed to invoke slangc (is slang installed?)");

        assert!(
            status.success(),
            "slangc failed to compile {src} -> {}",
            dst.display()
        );
    }
}

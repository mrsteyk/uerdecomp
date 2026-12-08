# SCP:CB Ultimate Edition Reborn v2.1 Static Recompilation

This is a repository for a sloppa recompilation "I" have been working on for a few days. It's not perfect, I don't think I will return to it for the time being so I am making it public.

It first decompiles to Blitz3D esque IR, then recompiles to LLVM IR (loosely based on [Striga](https://github.com/LLVMParty/Striga) and other projects I have in the oven) so it can be architecture agnostic and run on something else other than i486(+x87) compatible CPU.

The graphics stack here is modern Vulkan 1.4 with `VK_EXT_descriptor_heap` with few rendering backend settings:
 * Deferred and Forward+ for rendering tech, default for launcher is Forward+ as it is faster and supports MSAA;
 * SSAO from depth-based reconstruction or normals;
 * UER's original in "SDR" mode or ACES/AgX/Reinhard/Khronos PBR Neutral for tonemapping in HDR mode, with AgX being default for HDR mode;
 * FXAA PS/CS, SMAA PS/CS for screen-space AA, where PS - Pixel Shader (original implementations) or CS - Compute Shader (should be better on most desktop hardware, this was the case for my 5060 Ti).
 * When in Forward+ mode you have MSAA 2x/4x/8x options, with default being 4x;
 * When in HDR mode the specular AA (based on Tokuyoshi & Kaplanyan (2021), which is analytical and **non temporal**) becomes the default, because my guy that specular shimmer is just so ugly and jarring.

There can still be graphical jank even in "faithful" default mode, sorry :(

## Building

I haven't exactly tested everything building on Windows, my dev machine is Linux with [cargo-xwin](https://github.com/rust-cross/cargo-xwin).

```bash
# Launcher for Windows (cross-compiled from Linux)
cargo xwin build --target x86_64-pc-windows-msvc --no-default-features --bin uer-launcher --release

# Launcher for host platform
cargo build --no-default-features --bin uer-launcher --release

# Developer uerdecomp binary which depends on LLVM 21.1
cargo build --bin uerdecomp --release
```

You also have to build the funny custom pack for ultimate speedups of loading (it also preprocesses everything properly):

```bash
# ZXC is vendored with a dumb fix to prevent aliasing for levels>=6 as I started before I made the issue.
# Other codecs include: zstd and lz4
# You have to extract 1111 resource from the EXE yourself as well.
./target/release/uerdecomp pack /PATH/TO/GAME/ROOT /PATH/TO/OUT/DIR/uer_v2.1.uerpak --1111 /PATH/TO/EXTRACTED/1111/RESOURCE/scp_cb_uer_1111 --codec zxc --level 6
```

Now you need to build the AOT binary:

```bash
# If you ommit --target it builds for the host platform
# If you do not want to wait ~3-5m or however long it might take you can ommit --single-cgu
# I recommend running it against the uerpak with packaged 1111 so you can't make a mistake and use something else.
./target/release/uerdecomp aot-build /PATH/TO/OUT/DIR/uer_v2.1.uerpak --out /PATH/TO/OUT/DIR/uer_game.dll --single-cgu --rebuild --target windows
```

## Running

Assuming you have pack file and aot binary in the same folder launcher should automagically pick it up and everything will work. There's a slight jank with fake resolution, but you will manage - I believe in you!

Notable launch options (you can always get everything with `-h`/`--help`):
 * `--hdr` for modern HDR mode with specular AA (this is not the default), this just enables AgX as the tonemapper;
 * `--msaa X`, where X is `off`/`1`/`2`/`4`(default)/`8`, for changing MSAA level from default 4;
 * `--renderer X`, where X is `forward+`(default)/`deferred`, to change the underlying tech, I have mostly tested Forward+;
 * `--ssao X`, where X is `depth`(default)/`prepass`/`off`, to change SSAO mode, note that depth reconstruction mode is also faster for Deferred, at least on my machine;
 * `--tonemap X`, where X is `uer`(default aka no HDR)/`agx`/`aces`/`pbr`(Khronos PBR Neutral)/`reinhard`, to change tonemapper and anything other than `uer` enables HDR and funny stuff;

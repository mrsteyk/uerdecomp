//! Shared library crate for `uerdecomp` (full dev CLI) and `uer-launcher` (lightweight player).
//! When compiled with `--no-default-features`, ships ONLY the Vulkan 1.4 runtime, `.uerpak` mmap
//! loader, and native AoT `.dll`/`.so` dynamic executor — ZERO LLVM and ZERO `iced-x86`!

#[cfg(feature = "decompiler")]
pub mod encode;
#[cfg(feature = "decompiler")]
pub mod hash;
#[cfg(feature = "decompiler")]
pub mod ir;
#[cfg(feature = "decompiler")]
pub mod lifter;
pub mod module;
#[cfg(feature = "decompiler")]
pub mod opt;
pub mod pak;
pub mod runtime;

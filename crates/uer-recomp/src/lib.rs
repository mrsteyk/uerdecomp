//! `uer-recomp`: Standalone Blitz3D `1111` SSA IR optimizer and LLVM (`inkwell` + TBAA) cached AoT recompiler.

pub mod input;
pub mod llvm_backend;
pub mod ssa;

pub use input::{
    BB_CSTR_TYPE_ADDR, BB_FLT_TYPE_ADDR, BB_INT_TYPE_ADDR, BB_STR_TYPE_ADDR, BinOp, Cond,
    DUMMY_PTR_ADDR, FpBinOp, FpUnOp, HEAP_BASE, IMAGE_BASE, InputModule, Node, Op, Operand, Reg,
    RelocDef, STACK_BASE, STACK_SIZE, ShiftAmt, ShiftOp, SymDef, hash_module_content,
};
pub use llvm_backend::{AotBuildOptions, AotBuildResult, AotTarget, compile_ssa_to_cached_so, verify_llvm_ir_module};
pub use ssa::{SsaBlock, SsaFunc, SsaInst, SsaModule, SsaOp, SsaOptStats, SsaTerm, SsaType, ValueId, dump_ssa_text, lift_to_ssa};

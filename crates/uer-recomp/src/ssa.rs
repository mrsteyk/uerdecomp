//! Typed CFG + SSA Intermediate Representation for Blitz3D `1111` modules.
//!
//! Lifts Blitz3D's x86/x87 syntax IR (`crate::input::Node`) into per-function CFGs of typed SSA
//! values with explicit memory address provenance (`Stack`, `GlobalImage`, `Dynamic`), promotes
//! intra-block registers, x87 FPU stack slots, and symbolic comparisons to pure SSA values, and
//! runs constant folding, algebraic simplification, `BBObj` field-base CSE, and iterative DCE.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};

use crate::input::{
    BB_CSTR_TYPE_ADDR, BB_FLT_TYPE_ADDR, BB_INT_TYPE_ADDR, BB_STR_TYPE_ADDR, BinOp, Cond, FpBinOp,
    FpUnOp, IMAGE_BASE, InputModule, Node, Op, Operand, Reg, ShiftAmt, ShiftOp,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub u32);

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaType {
    I32,
    F64,
    I1,
}

#[derive(Debug, Clone, Default)]
pub struct SsaOptStats {
    pub ir_nodes_in: usize,
    pub functions: usize,
    pub blocks: usize,
    pub ssa_insts_before_opt: usize,
    pub ssa_insts_after_opt: usize,
    pub constants_folded: usize,
    pub obj_loads_eliminated: usize,
    pub dce_removed: usize,
    pub unreachable_blocks_removed: usize,
}

#[derive(Debug, Clone)]
pub enum SsaOp {
    // Constants
    ConstI32(u32),
    ConstF64(u64),
    ConstI1(bool),

    // Machine-state boundary ops (tagged with distinct per-field TBAA in LLVM backend!)
    GetReg(u8),
    SetReg(u8, ValueId),
    GetEsp,
    SetEsp(ValueId),
    GetEbp,
    SetEbp(ValueId),
    GetCmpLhs,
    GetCmpRhs,
    SetCmp(ValueId, ValueId),
    FpuPush(ValueId),
    FpuPop,

    // Typed memory with explicit address provenance (tagged with distinct TBAA subtrees!)
    LoadLocal(i32),
    StoreLocal(i32, ValueId),
    LoadStack(ValueId),
    StoreStack(ValueId, ValueId),
    LoadGlobal(u32),
    StoreGlobal(u32, ValueId),
    LoadDyn(ValueId),
    StoreDyn(ValueId, ValueId),
    // Pure Integer ALU
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    And(ValueId, ValueId),
    Or(ValueId, ValueId),
    Xor(ValueId, ValueId),
    Shl(ValueId, ValueId),
    Shr(ValueId, ValueId),
    Sar(ValueId, ValueId),
    SDiv(ValueId, ValueId),
    SRem(ValueId, ValueId),
    Neg(ValueId),
    Abs(ValueId),
    Sgn(ValueId),
    ICmp(Cond, ValueId, ValueId),
    ZExtI1ToI32(ValueId),

    // Pure Floating-Point ALU (f32 arithmetic precision matching Blitz3D D3D9 x87 mode)
    BitsToF64(ValueId),
    F64ToBits(ValueId),
    I32ToF64(ValueId),
    F64ToI32(ValueId),
    FAdd32(ValueId, ValueId),
    FSub32(ValueId, ValueId),
    FMul32(ValueId, ValueId),
    FDiv32(ValueId, ValueId),
    FNeg(ValueId),
    FAbs(ValueId),
    FPowTwo(ValueId),
    FSgn(ValueId),
    FCmp(Cond, ValueId, ValueId),

    // Blitz3D runtime intrinsics
    BbObjLoad(ValueId),
    BbFieldPtrAdd(ValueId, ValueId),
    BbObjCompare(ValueId, ValueId),
    BbObjStore(ValueId, ValueId),
    BbObjRelease(ValueId),
    BbObjNext(ValueId),
    BbObjEachFirst(ValueId, ValueId),
    BbObjEachNext(ValueId),
    BbObjEachFirst2(ValueId, ValueId),
    BbObjEachNext2(ValueId),
    BbStrConst(ValueId),
    BbStrLoad(ValueId),
    BbStrRelease(ValueId),
    BbStrStore(ValueId, ValueId),
    BbObjToHandle(ValueId),
    BbObjFromHandle(ValueId, ValueId),

    // Frame & calls
    EnterFrame(i32),
    LeaveFrame(u16),
    CallLocal(usize, u32),
    CallForeign(u16),
    CallReg(ValueId),
    AddSteps(u32),
}

impl SsaOp {
    pub fn is_pure(&self) -> bool {
        matches!(
            self,
            SsaOp::ConstI32(_)
                | SsaOp::ConstF64(_)
                | SsaOp::ConstI1(_)
                | SsaOp::GetReg(_)
                | SsaOp::GetEsp
                | SsaOp::GetEbp
                | SsaOp::GetCmpLhs
                | SsaOp::GetCmpRhs
                | SsaOp::LoadLocal(_)
                | SsaOp::LoadStack(_)
                | SsaOp::LoadGlobal(_)
                | SsaOp::LoadDyn(_)
                | SsaOp::Add(_, _)
                | SsaOp::Sub(_, _)
                | SsaOp::Mul(_, _)
                | SsaOp::And(_, _)
                | SsaOp::Or(_, _)
                | SsaOp::Xor(_, _)
                | SsaOp::Shl(_, _)
                | SsaOp::Shr(_, _)
                | SsaOp::Sar(_, _)
                | SsaOp::SDiv(_, _)
                | SsaOp::SRem(_, _)
                | SsaOp::Neg(_)
                | SsaOp::Abs(_)
                | SsaOp::Sgn(_)
                | SsaOp::ICmp(_, _, _)
                | SsaOp::ZExtI1ToI32(_)
                | SsaOp::BitsToF64(_)
                | SsaOp::F64ToBits(_)
                | SsaOp::I32ToF64(_)
                | SsaOp::F64ToI32(_)
                | SsaOp::FAdd32(_, _)
                | SsaOp::FSub32(_, _)
                | SsaOp::FMul32(_, _)
                | SsaOp::FDiv32(_, _)
                | SsaOp::FNeg(_)
                | SsaOp::FAbs(_)
                | SsaOp::FPowTwo(_)
                | SsaOp::FSgn(_)
                | SsaOp::FCmp(_, _, _)
                | SsaOp::BbObjLoad(_)
                | SsaOp::BbObjCompare(_, _)
                | SsaOp::BbObjNext(_)
                | SsaOp::BbObjFromHandle(_, _)
        )
    }

    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match *self {
            SsaOp::ConstI32(_)
            | SsaOp::ConstF64(_)
            | SsaOp::ConstI1(_)
            | SsaOp::GetReg(_)
            | SsaOp::GetEsp
            | SsaOp::GetEbp
            | SsaOp::GetCmpLhs
            | SsaOp::GetCmpRhs
            | SsaOp::FpuPop
            | SsaOp::LoadLocal(_)
            | SsaOp::LoadGlobal(_)
            | SsaOp::EnterFrame(_)
            | SsaOp::LeaveFrame(_)
            | SsaOp::CallLocal(_, _)
            | SsaOp::CallForeign(_)
            | SsaOp::AddSteps(_) => {}

            SsaOp::SetReg(_, v)
            | SsaOp::SetEsp(v)
            | SsaOp::SetEbp(v)
            | SsaOp::FpuPush(v)
            | SsaOp::StoreLocal(_, v)
            | SsaOp::LoadStack(v)
            | SsaOp::StoreGlobal(_, v)
            | SsaOp::LoadDyn(v)
            | SsaOp::Neg(v)
            | SsaOp::Abs(v)
            | SsaOp::Sgn(v)
            | SsaOp::ZExtI1ToI32(v)
            | SsaOp::BitsToF64(v)
            | SsaOp::F64ToBits(v)
            | SsaOp::I32ToF64(v)
            | SsaOp::F64ToI32(v)
            | SsaOp::FNeg(v)
            | SsaOp::FAbs(v)
            | SsaOp::FPowTwo(v)
            | SsaOp::FSgn(v)
            | SsaOp::BbObjLoad(v)
            | SsaOp::BbObjRelease(v)
            | SsaOp::BbObjNext(v)
            | SsaOp::BbObjEachNext(v)
            | SsaOp::BbObjEachNext2(v)
            | SsaOp::BbStrConst(v)
            | SsaOp::BbStrLoad(v)
            | SsaOp::BbStrRelease(v)
            | SsaOp::BbObjToHandle(v)
            | SsaOp::CallReg(v) => f(v),

            SsaOp::SetCmp(a, b)
            | SsaOp::StoreStack(a, b)
            | SsaOp::StoreDyn(a, b)
            | SsaOp::Add(a, b)
            | SsaOp::Sub(a, b)
            | SsaOp::Mul(a, b)
            | SsaOp::And(a, b)
            | SsaOp::Or(a, b)
            | SsaOp::Xor(a, b)
            | SsaOp::Shl(a, b)
            | SsaOp::Shr(a, b)
            | SsaOp::Sar(a, b)
            | SsaOp::SDiv(a, b)
            | SsaOp::SRem(a, b)
            | SsaOp::ICmp(_, a, b)
            | SsaOp::FAdd32(a, b)
            | SsaOp::FSub32(a, b)
            | SsaOp::FMul32(a, b)
            | SsaOp::FDiv32(a, b)
            | SsaOp::FCmp(_, a, b)
            | SsaOp::BbFieldPtrAdd(a, b)
            | SsaOp::BbObjCompare(a, b)
            | SsaOp::BbObjStore(a, b)
            | SsaOp::BbObjEachFirst(a, b)
            | SsaOp::BbObjEachFirst2(a, b)
            | SsaOp::BbStrStore(a, b)
            | SsaOp::BbObjFromHandle(a, b) => {
                f(a);
                f(b);
            }
        }
    }

    pub fn remap_uses(&mut self, map: impl Fn(ValueId) -> ValueId) {
        match self {
            SsaOp::ConstI32(_)
            | SsaOp::ConstF64(_)
            | SsaOp::ConstI1(_)
            | SsaOp::GetReg(_)
            | SsaOp::GetEsp
            | SsaOp::GetEbp
            | SsaOp::GetCmpLhs
            | SsaOp::GetCmpRhs
            | SsaOp::FpuPop
            | SsaOp::LoadLocal(_)
            | SsaOp::LoadGlobal(_)
            | SsaOp::EnterFrame(_)
            | SsaOp::LeaveFrame(_)
            | SsaOp::CallLocal(_, _)
            | SsaOp::CallForeign(_)
            | SsaOp::AddSteps(_) => {}

            SsaOp::SetReg(_, v)
            | SsaOp::SetEsp(v)
            | SsaOp::SetEbp(v)
            | SsaOp::FpuPush(v)
            | SsaOp::StoreLocal(_, v)
            | SsaOp::LoadStack(v)
            | SsaOp::StoreGlobal(_, v)
            | SsaOp::LoadDyn(v)
            | SsaOp::Neg(v)
            | SsaOp::Abs(v)
            | SsaOp::Sgn(v)
            | SsaOp::ZExtI1ToI32(v)
            | SsaOp::BitsToF64(v)
            | SsaOp::F64ToBits(v)
            | SsaOp::I32ToF64(v)
            | SsaOp::F64ToI32(v)
            | SsaOp::FNeg(v)
            | SsaOp::FAbs(v)
            | SsaOp::FPowTwo(v)
            | SsaOp::FSgn(v)
            | SsaOp::BbObjLoad(v)
            | SsaOp::BbObjRelease(v)
            | SsaOp::BbObjNext(v)
            | SsaOp::BbObjEachNext(v)
            | SsaOp::BbObjEachNext2(v)
            | SsaOp::BbStrConst(v)
            | SsaOp::BbStrLoad(v)
            | SsaOp::BbStrRelease(v)
            | SsaOp::BbObjToHandle(v)
            | SsaOp::CallReg(v) => *v = map(*v),

            SsaOp::SetCmp(a, b)
            | SsaOp::StoreStack(a, b)
            | SsaOp::StoreDyn(a, b)
            | SsaOp::Add(a, b)
            | SsaOp::Sub(a, b)
            | SsaOp::Mul(a, b)
            | SsaOp::And(a, b)
            | SsaOp::Or(a, b)
            | SsaOp::Xor(a, b)
            | SsaOp::Shl(a, b)
            | SsaOp::Shr(a, b)
            | SsaOp::Sar(a, b)
            | SsaOp::SDiv(a, b)
            | SsaOp::SRem(a, b)
            | SsaOp::ICmp(_, a, b)
            | SsaOp::FAdd32(a, b)
            | SsaOp::FSub32(a, b)
            | SsaOp::FMul32(a, b)
            | SsaOp::FDiv32(a, b)
            | SsaOp::FCmp(_, a, b)
            | SsaOp::BbFieldPtrAdd(a, b)
            | SsaOp::BbObjCompare(a, b)
            | SsaOp::BbObjStore(a, b)
            | SsaOp::BbObjEachFirst(a, b)
            | SsaOp::BbObjEachFirst2(a, b)
            | SsaOp::BbStrStore(a, b)
            | SsaOp::BbObjFromHandle(a, b) => {
                *a = map(*a);
                *b = map(*b);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SsaInst {
    pub res: Option<ValueId>,
    pub op: SsaOp,
}

#[derive(Debug, Clone)]
pub enum SsaTerm {
    Br(u32),
    CondBr {
        cond: ValueId,
        then_bb: u32,
        else_bb: u32,
    },
    Ret,
    Halt,
}

#[derive(Debug, Clone)]
pub struct SsaBlock {
    pub id: u32,
    pub insts: Vec<SsaInst>,
    pub term: SsaTerm,
}

#[derive(Debug, Clone)]
pub struct SsaFunc {
    pub id: usize,
    pub name: String,
    pub vm_addr: u32,
    pub start_ir: usize,
    pub end_ir: usize,
    pub blocks: Vec<SsaBlock>,
    pub value_types: Vec<SsaType>,
    pub is_bare_subroutine: bool,
    /// Entry basic-block IDs (always includes 0, plus any interior `CallLocal` targets like `_2_begin`).
    pub entry_bbs: Vec<u32>,
    /// Non-address-taken Blitz3D local frame offsets (`[ebp - off]`, `off > 0`) promoted to native LLVM `alloca`s.
    pub promoted_locals: Vec<i32>,
    /// True if standard Blitz3D Enter/Leave single-entry function eligible for Striga-style `fastcc` brightening.
    pub is_brightenable: bool,
    /// Callee-cleaned parameter byte count (`pop_sz` from `LeaveFrame(pop_sz)`).
    pub param_bytes: u16,
}

#[derive(Debug, Clone)]
pub struct SsaModule {
    pub content_hash: [u64; 2],
    pub image_len: usize,
    pub funcs: Vec<SsaFunc>,
    pub entry_func: usize,
    /// Ordered foreign symbol names matching `SsaOp::CallForeign(u16)` indices.
    pub foreign_symbols: Vec<String>,
    pub addr_to_func: HashMap<u32, usize>,
    pub sym_addrs: HashMap<String, u32>,
    pub stats: SsaOptStats,
}

#[inline(always)]
fn reg_idx(r: Reg) -> u8 {
    r as u8
}

/// Lifts an `InputModule` into per-function CFG + typed SSA IR and runs SSA optimizations.
pub fn lift_to_ssa(input: &InputModule, run_opt: bool) -> SsaModule {
    let ir = &input.nodes;
    let mut sym_addrs: HashMap<String, u32> = HashMap::with_capacity(input.syms.len() + 4);
    for s in &input.syms {
        sym_addrs.insert(s.name.clone(), IMAGE_BASE + s.rva);
    }
    sym_addrs.insert("__bbIntType".into(), BB_INT_TYPE_ADDR);
    sym_addrs.insert("__bbFltType".into(), BB_FLT_TYPE_ADDR);
    sym_addrs.insert("__bbStrType".into(), BB_STR_TYPE_ADDR);
    sym_addrs.insert("__bbCStrType".into(), BB_CSTR_TYPE_ADDR);

    let mut sym_to_ir: HashMap<String, usize> = HashMap::with_capacity(input.syms.len());
    let mut ir_to_name: HashMap<usize, (String, u32)> = HashMap::new();
    for (idx, node) in ir.iter().enumerate() {
        for &sym_id in &node.sym_defs {
            if let Some(s) = input.syms.get(sym_id as usize) {
                sym_to_ir.insert(s.name.clone(), idx);
                ir_to_name
                    .entry(idx)
                    .or_insert_with(|| (s.name.clone(), IMAGE_BASE + s.rva));
            }
        }
    }

    let entry_ir = sym_to_ir.get("__MAIN").copied().unwrap_or(0);

    let mut func_starts: HashSet<usize> = HashSet::new();
    func_starts.insert(entry_ir);
    if !ir.is_empty() {
        func_starts.insert(0);
    }
    for (idx, node) in ir.iter().enumerate() {
        if matches!(node.op, Op::Enter { .. }) {
            func_starts.insert(idx);
        }
        if let Op::Call { symbol, foreign } = &node.op
            && !*foreign
            && let Some(&t) = sym_to_ir.get(symbol)
        {
            func_starts.insert(t);
        }
        for &sym_id in &node.sym_defs {
            if let Some(s) = input.syms.get(sym_id as usize)
                && (s.name.starts_with("_f") || s.name == "__MAIN" || s.name == "_begin")
            {
                func_starts.insert(idx);
            }
        }
    }

    // Merge any provisional splits crossed by intra-procedural Jump/Jcc/JumpC edges.
    let mut starts_sorted: Vec<usize> = func_starts.into_iter().collect();
    starts_sorted.sort_unstable();
    let mut changed = true;
    while changed {
        changed = false;
        let find_owner = |pos: usize, ss: &[usize]| -> usize {
            match ss.binary_search(&pos) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            }
        };
        let mut to_remove: HashSet<usize> = HashSet::new();
        for (idx, node) in ir.iter().enumerate() {
            let target_sym = match &node.op {
                Op::Jump { symbol }
                | Op::JumpC { symbol, .. }
                | Op::JumpOrNonZero { symbol, .. }
                | Op::Jcc { symbol, .. } => Some(symbol.as_str()),
                _ => None,
            };
            if let Some(sym) = target_sym
                && let Some(&t) = sym_to_ir.get(sym)
                && t < ir.len()
            {
                let o_src = find_owner(idx, &starts_sorted);
                let o_dst = find_owner(t, &starts_sorted);
                if o_src != o_dst {
                    let lo = o_src.min(o_dst);
                    let hi = o_src.max(o_dst);
                    for k in (lo + 1)..=hi {
                        to_remove.insert(starts_sorted[k]);
                    }
                }
            }
        }
        if !to_remove.is_empty() {
            starts_sorted.retain(|s| !to_remove.contains(s));
            changed = true;
        }
    }

    // Collect ALL non-foreign CallLocal targets (including interior entries like `_2_begin` merged into `__MAIN`!).
    let mut all_call_targets: HashSet<usize> = HashSet::new();
    all_call_targets.insert(entry_ir);
    for node in ir {
        if let Op::Call { symbol, foreign } = &node.op
            && !*foreign
            && let Some(&t) = sym_to_ir.get(symbol)
            && t < ir.len()
        {
            all_call_targets.insert(t);
        }
    }

    // Precompute basic-block leaders per function so any `CallLocal` to ANY `t_ir` resolves to `(owner_fid, bb_id)`!
    let mut func_leaders: Vec<Vec<usize>> = Vec::with_capacity(starts_sorted.len());
    let mut func_entry_bbs: Vec<Vec<u32>> = Vec::with_capacity(starts_sorted.len());
    let mut call_target_map: HashMap<usize, (usize, u32)> = HashMap::with_capacity(starts_sorted.len() + 32);
    for (fid, &start_ir) in starts_sorted.iter().enumerate() {
        let end_ir = starts_sorted.get(fid + 1).copied().unwrap_or(ir.len());
        let mut leaders: HashSet<usize> = HashSet::new();
        leaders.insert(start_ir);
        for &ct in &all_call_targets {
            if ct >= start_ir && ct < end_ir {
                leaders.insert(ct);
            }
        }
        for idx in start_ir..end_ir {
            let target_sym = match &ir[idx].op {
                Op::Jump { symbol }
                | Op::JumpC { symbol, .. }
                | Op::JumpOrNonZero { symbol, .. }
                | Op::Jcc { symbol, .. } => Some(symbol.as_str()),
                _ => None,
            };
            if let Some(sym) = target_sym {
                if let Some(&t) = sym_to_ir.get(sym)
                    && t >= start_ir
                    && t < end_ir
                {
                    leaders.insert(t);
                }
                if idx + 1 < end_ir {
                    leaders.insert(idx + 1);
                }
            } else if matches!(ir[idx].op, Op::Leave { .. } | Op::Ret) && idx + 1 < end_ir {
                leaders.insert(idx + 1);
            }
        }
        let mut leader_list: Vec<usize> = leaders.into_iter().collect();
        leader_list.sort_unstable();
        let mut ebbs: Vec<u32> = vec![0];
        for (bb_idx, &l) in leader_list.iter().enumerate() {
            if all_call_targets.contains(&l) || l == start_ir {
                call_target_map.insert(l, (fid, bb_idx as u32));
                if bb_idx > 0 {
                    ebbs.push(bb_idx as u32);
                }
            }
        }
        func_leaders.push(leader_list);
        func_entry_bbs.push(ebbs);
    }
    // Pre-intern all foreign symbols deterministically so per-function SSA lowering & optimization
    // can run in parallel across all CPU cores with zero shared mutable state!
    let mut foreign_symbols: Vec<String> = Vec::new();
    let mut foreign_ids: HashMap<String, u16> = HashMap::new();
    for node in ir {
        if let Op::Call { symbol, foreign } = &node.op {
            let is_direct_local = !*foreign
                && sym_to_ir
                    .get(symbol)
                    .is_some_and(|t| call_target_map.contains_key(t));
            if !is_direct_local && !foreign_ids.contains_key(symbol) {
                let id = foreign_symbols.len() as u16;
                foreign_symbols.push(symbol.clone());
                foreign_ids.insert(symbol.clone(), id);
            }
        }
    }

    let mut addr_to_func: HashMap<u32, usize> = HashMap::with_capacity(starts_sorted.len());
    let mut func_names_addrs: Vec<(String, u32)> = Vec::with_capacity(starts_sorted.len());
    for (fid, &start_ir) in starts_sorted.iter().enumerate() {
        let (name, vm_addr) = ir_to_name
            .get(&start_ir)
            .cloned()
            .unwrap_or_else(|| (format!("fn_{fid}_{start_ir}"), 0));
        if vm_addr != 0 {
            addr_to_func.insert(vm_addr, fid);
        }
        if let Some(node) = ir.get(start_ir) {
            for &sym_id in &node.sym_defs {
                if let Some(s) = input.syms.get(sym_id as usize) {
                    addr_to_func.insert(IMAGE_BASE + s.rva, fid);
                }
            }
        }
        func_names_addrs.push((name, vm_addr));
    }

    let n_funcs = starts_sorted.len();
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_workers = if n_funcs >= 16 {
        cpus.min(n_funcs).max(1)
    } else {
        1
    };
    let chunk_sz = n_funcs.div_ceil(n_workers).max(1);

    let mut funcs: Vec<SsaFunc> = Vec::with_capacity(n_funcs);
    let mut stats = SsaOptStats {
        ir_nodes_in: ir.len(),
        ..Default::default()
    };

    let lower_range = |f_start: usize, f_end: usize| -> (Vec<SsaFunc>, SsaOptStats) {
        let mut local_funcs = Vec::with_capacity(f_end - f_start);
        let mut local_stats = SsaOptStats::default();
        for fid in f_start..f_end {
            let start_ir = starts_sorted[fid];
            let end_ir = starts_sorted.get(fid + 1).copied().unwrap_or(ir.len());
            let (ref name, vm_addr) = func_names_addrs[fid];
            let (mut func, cse_hits) = lift_single_function(
                fid,
                name.clone(),
                vm_addr,
                start_ir,
                end_ir,
                ir,
                &sym_addrs,
                &sym_to_ir,
                &call_target_map,
                &func_leaders[fid],
                func_entry_bbs[fid].clone(),
                &foreign_ids,
            );
            local_stats.obj_loads_eliminated += cse_hits;
            local_stats.ssa_insts_before_opt +=
                func.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
            if run_opt {
                optimize_func(&mut func, &mut local_stats);
            }
            local_stats.ssa_insts_after_opt +=
                func.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
            local_stats.blocks += func.blocks.len();
            local_funcs.push(func);
        }
        (local_funcs, local_stats)
    };

    if n_workers == 1 {
        let (lf, ls) = lower_range(0, n_funcs);
        funcs = lf;
        stats.blocks = ls.blocks;
        stats.ssa_insts_before_opt = ls.ssa_insts_before_opt;
        stats.ssa_insts_after_opt = ls.ssa_insts_after_opt;
        stats.constants_folded = ls.constants_folded;
        stats.obj_loads_eliminated = ls.obj_loads_eliminated;
        stats.dce_removed = ls.dce_removed;
        stats.unreachable_blocks_removed = ls.unreachable_blocks_removed;
    } else {
        let parts: Vec<(Vec<SsaFunc>, SsaOptStats)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            let mut f_start = 0usize;
            while f_start < n_funcs {
                let f_end = (f_start + chunk_sz).min(n_funcs);
                let lr = &lower_range;
                handles.push(scope.spawn(move || lr(f_start, f_end)));
                f_start = f_end;
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("SSA lowering worker panicked"))
                .collect()
        });
        for (lf, ls) in parts {
            funcs.extend(lf);
            stats.blocks += ls.blocks;
            stats.ssa_insts_before_opt += ls.ssa_insts_before_opt;
            stats.ssa_insts_after_opt += ls.ssa_insts_after_opt;
            stats.constants_folded += ls.constants_folded;
            stats.obj_loads_eliminated += ls.obj_loads_eliminated;
            stats.dce_removed += ls.dce_removed;
            stats.unreachable_blocks_removed += ls.unreachable_blocks_removed;
        }
    }
    let (entry_func, _) = call_target_map.get(&entry_ir).copied().unwrap_or((0, 0));
    stats.functions = funcs.len();

    // Mix deterministic `foreign_symbols` table ordering into `content_hash` so cached AoT `.so`
    // files are automatically invalidated whenever foreign call IDs change.
    let mut content_hash = input.content_hash;
    let mut h0 = content_hash[0] ^ 0x517c_c1b7_2722_0a95;
    let mut h1 = content_hash[1] ^ (foreign_symbols.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for sym in &foreign_symbols {
        for &b in sym.as_bytes() {
            h0 = (h0 ^ b as u64).wrapping_mul(0x1000_0000_01b3);
            h1 = h1.rotate_left(7) ^ (b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        h0 = (h0 ^ 0xff).wrapping_mul(0x1000_0000_01b3);
    }
    content_hash[0] = h0;
    content_hash[1] = h1;

    SsaModule {
        content_hash,
        image_len: input.code_len,
        funcs,
        entry_func,
        foreign_symbols,
        addr_to_func,
        sym_addrs,
        stats,
    }
}

struct FuncBuilder {
    value_types: Vec<SsaType>,
    insts: Vec<SsaInst>,
    regs: [Option<ValueId>; 6],
    reg_dirty: [bool; 6],
    esp: Option<ValueId>,
    esp_dirty: bool,
    ebp: Option<ValueId>,
    ebp_dirty: bool,
    cmp: Option<(ValueId, ValueId)>,
    cmp_dirty: bool,
    fpu_vals: Vec<ValueId>,
    obj_fields_cache: HashMap<ValueId, ValueId>,
    cse_hits: usize,
    can_promote_locals: bool,
    addr_taken_locals: HashSet<i32>,
    promoted_locals: HashSet<i32>,
}

impl FuncBuilder {
    fn new(can_promote_locals: bool, addr_taken_locals: HashSet<i32>) -> Self {
        Self {
            value_types: Vec::with_capacity(128),
            insts: Vec::new(),
            regs: [None; 6],
            reg_dirty: [false; 6],
            esp: None,
            esp_dirty: false,
            ebp: None,
            ebp_dirty: false,
            cmp: None,
            cmp_dirty: false,
            fpu_vals: Vec::with_capacity(8),
            obj_fields_cache: HashMap::new(),
            cse_hits: 0,
            can_promote_locals,
            addr_taken_locals,
            promoted_locals: HashSet::new(),
        }
    }

    #[inline]
    fn is_promoted_local(&self, off: i32) -> bool {
        self.can_promote_locals && off > 0 && !self.addr_taken_locals.contains(&off)
    }

    fn begin_block(&mut self) {
        self.insts.clear();
        self.regs = [None; 6];
        self.reg_dirty = [false; 6];
        self.esp = None;
        self.esp_dirty = false;
        self.ebp = None;
        self.ebp_dirty = false;
        self.cmp = None;
        self.cmp_dirty = false;
        self.fpu_vals.clear();
        self.obj_fields_cache.clear();
    }

    fn emit(&mut self, ty: SsaType, op: SsaOp) -> ValueId {
        let id = ValueId(self.value_types.len() as u32);
        self.value_types.push(ty);
        self.insts.push(SsaInst { res: Some(id), op });
        id
    }

    fn emit_void(&mut self, op: SsaOp) {
        self.insts.push(SsaInst { res: None, op });
    }

    fn const_i32(&mut self, c: u32) -> ValueId {
        self.emit(SsaType::I32, SsaOp::ConstI32(c))
    }

    fn get_reg(&mut self, r: u8) -> ValueId {
        if let Some(v) = self.regs[r as usize] {
            v
        } else {
            let v = self.emit(SsaType::I32, SsaOp::GetReg(r));
            self.regs[r as usize] = Some(v);
            v
        }
    }

    fn set_reg(&mut self, r: u8, v: ValueId) {
        self.regs[r as usize] = Some(v);
        self.reg_dirty[r as usize] = true;
    }

    fn get_esp(&mut self) -> ValueId {
        if let Some(v) = self.esp {
            v
        } else {
            let v = self.emit(SsaType::I32, SsaOp::GetEsp);
            self.esp = Some(v);
            v
        }
    }

    fn set_esp(&mut self, v: ValueId) {
        self.esp = Some(v);
        self.esp_dirty = true;
    }

    fn get_ebp(&mut self) -> ValueId {
        if let Some(v) = self.ebp {
            v
        } else {
            let v = self.emit(SsaType::I32, SsaOp::GetEbp);
            self.ebp = Some(v);
            v
        }
    }

    fn fpu_push(&mut self, v: ValueId) {
        self.fpu_vals.push(v);
    }

    fn fpu_pop(&mut self) -> ValueId {
        if let Some(v) = self.fpu_vals.pop() {
            v
        } else {
            self.emit(SsaType::F64, SsaOp::FpuPop)
        }
    }

    fn set_cmp(&mut self, lhs: ValueId, rhs: ValueId) {
        self.cmp = Some((lhs, rhs));
        self.cmp_dirty = true;
    }

    fn eval_cmp(&mut self, cond: Cond) -> ValueId {
        let (lhs, rhs) = if let Some(pair) = self.cmp {
            pair
        } else {
            let l = self.emit(SsaType::I32, SsaOp::GetCmpLhs);
            let r = self.emit(SsaType::I32, SsaOp::GetCmpRhs);
            self.cmp = Some((l, r));
            (l, r)
        };
        self.emit(SsaType::I1, SsaOp::ICmp(cond, lhs, rhs))
    }

    fn flush_all(&mut self, invalidate_cache: bool) {
        for r in 0..6u8 {
            if self.reg_dirty[r as usize] {
                if let Some(v) = self.regs[r as usize] {
                    self.emit_void(SsaOp::SetReg(r, v));
                }
                self.reg_dirty[r as usize] = false;
            }
            if invalidate_cache {
                self.regs[r as usize] = None;
            }
        }
        if self.esp_dirty {
            if let Some(v) = self.esp {
                self.emit_void(SsaOp::SetEsp(v));
            }
            self.esp_dirty = false;
        }
        if invalidate_cache {
            self.esp = None;
        }
        if self.ebp_dirty {
            if let Some(v) = self.ebp {
                self.emit_void(SsaOp::SetEbp(v));
            }
            self.ebp_dirty = false;
        }
        if invalidate_cache {
            self.ebp = None;
        }
        if self.cmp_dirty {
            if let Some((l, r)) = self.cmp {
                self.emit_void(SsaOp::SetCmp(l, r));
            }
            self.cmp_dirty = false;
        }
        if invalidate_cache {
            self.cmp = None;
        }
        let pending_fpu: Vec<ValueId> = self.fpu_vals.drain(..).collect();
        for v in pending_fpu {
            self.emit_void(SsaOp::FpuPush(v));
        }
        if invalidate_cache {
            self.obj_fields_cache.clear();
        }
    }

    fn read_operand(&mut self, op: &Operand, sym_addrs: &HashMap<String, u32>) -> ValueId {
        match op {
            Operand::Arg(o) => {
                let sp = self.get_esp();
                let addr = if *o == 0 {
                    sp
                } else {
                    let c = self.const_i32(*o as u32);
                    self.emit(SsaType::I32, SsaOp::Add(sp, c))
                };
                self.emit(SsaType::I32, SsaOp::LoadStack(addr))
            }
            Operand::Local(o) => {
                if self.is_promoted_local(*o) {
                    self.promoted_locals.insert(*o);
                    self.emit(SsaType::I32, SsaOp::LoadLocal(*o))
                } else {
                    let bp = self.get_ebp();
                    let addr = if *o == 0 {
                        bp
                    } else {
                        let c = self.const_i32(*o as u32);
                        self.emit(SsaType::I32, SsaOp::Sub(bp, c))
                    };
                    self.emit(SsaType::I32, SsaOp::LoadStack(addr))
                }
            }
            Operand::Global(s) => {
                let addr = sym_addrs.get(s).copied().unwrap_or(0);
                self.const_i32(addr)
            }
            Operand::GlobalDeref(s) => {
                let addr = sym_addrs.get(s).copied().unwrap_or(0);
                self.emit(SsaType::I32, SsaOp::LoadGlobal(addr))
            }
            Operand::Reg(r) => self.get_reg(reg_idx(*r)),
            Operand::RegPtr(r) => {
                let ptr = self.get_reg(reg_idx(*r));
                self.emit(SsaType::I32, SsaOp::LoadDyn(ptr))
            }
            Operand::Const(c) => self.const_i32(*c),
        }
    }

    fn write_operand(&mut self, op: &Operand, val: ValueId, sym_addrs: &HashMap<String, u32>) {
        match op {
            Operand::Arg(o) => {
                let sp = self.get_esp();
                let addr = if *o == 0 {
                    sp
                } else {
                    let c = self.const_i32(*o as u32);
                    self.emit(SsaType::I32, SsaOp::Add(sp, c))
                };
                self.emit_void(SsaOp::StoreStack(addr, val));
            }
            Operand::Local(o) => {
                if self.is_promoted_local(*o) {
                    self.promoted_locals.insert(*o);
                    self.emit_void(SsaOp::StoreLocal(*o, val));
                } else {
                    let bp = self.get_ebp();
                    let addr = if *o == 0 {
                        bp
                    } else {
                        let c = self.const_i32(*o as u32);
                        self.emit(SsaType::I32, SsaOp::Sub(bp, c))
                    };
                    self.emit_void(SsaOp::StoreStack(addr, val));
                }
            }
            Operand::Global(s) | Operand::GlobalDeref(s) => {
                let addr = sym_addrs.get(s).copied().unwrap_or(0);
                self.emit_void(SsaOp::StoreGlobal(addr, val));
            }
            Operand::Reg(r) => self.set_reg(reg_idx(*r), val),
            Operand::RegPtr(r) => {
                let ptr = self.get_reg(reg_idx(*r));
                self.emit_void(SsaOp::StoreDyn(ptr, val));
                self.obj_fields_cache.clear();
            }
            Operand::Const(_) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lift_single_function(
    fid: usize,
    name: String,
    vm_addr: u32,
    start_ir: usize,
    end_ir: usize,
    ir: &[Node],
    sym_addrs: &HashMap<String, u32>,
    sym_to_ir: &HashMap<String, usize>,
    call_target_map: &HashMap<usize, (usize, u32)>,
    leader_list: &[usize],
    entry_bbs: Vec<u32>,
    foreign_ids: &HashMap<String, u16>,
) -> (SsaFunc, usize) {
    let is_bare_subroutine = ir
        .get(start_ir)
        .is_none_or(|n| !matches!(n.op, Op::Enter { .. }));

    let mut ir_to_bb: HashMap<usize, u32> = HashMap::with_capacity(leader_list.len());
    for (bb_idx, &l) in leader_list.iter().enumerate() {
        ir_to_bb.insert(l, bb_idx as u32);
    }
    // Analyze Blitz3D frame invariants for Striga-style brightening & non-escaping local promotion:
    // 1) Collect all address-taken local offsets (`LeaLocal`), bail if `disp == 0` (frame base escape).
    // 2) Verify single Enter at start_ir, uniform Leave(pop_sz), and no bare Ret.
    let mut addr_taken_locals = HashSet::new();
    let mut has_frame_base_lea = false;
    let mut enter_count = 0usize;
    let mut has_bare_ret = false;
    let mut leave_pop_sz: Option<u16> = None;
    let mut uniform_leave = true;
    for idx in start_ir..end_ir {
        match &ir[idx].op {
            Op::LeaLocal { disp, .. } => {
                if *disp == 0 {
                    has_frame_base_lea = true;
                } else {
                    addr_taken_locals.insert(*disp);
                }
            }
            Op::Enter { .. } => enter_count += 1,
            Op::Leave { pop_sz } => {
                if let Some(prev) = leave_pop_sz {
                    if prev != *pop_sz {
                        uniform_leave = false;
                    }
                } else {
                    leave_pop_sz = Some(*pop_sz);
                }
            }
            Op::Ret => has_bare_ret = true,
            _ => {}
        }
    }
    let is_brightenable = !is_bare_subroutine
        && entry_bbs.len() == 1
        && enter_count == 1
        && !has_frame_base_lea
        && !has_bare_ret
        && uniform_leave
        && leave_pop_sz.is_some();
    let can_promote_locals = is_brightenable;
    let param_bytes = leave_pop_sz.unwrap_or(0);

    let mut b = FuncBuilder::new(can_promote_locals, addr_taken_locals);
    let mut blocks = Vec::with_capacity(leader_list.len());

    for (bb_idx, &bb_start) in leader_list.iter().enumerate() {
        let bb_end = leader_list.get(bb_idx + 1).copied().unwrap_or(end_ir);
        b.begin_block();
        let mut term: Option<SsaTerm> = None;
        let mut step_count = 0u32;

        for idx in bb_start..bb_end {
            step_count += 1;
            match &ir[idx].op {
                Op::Enter { max_frame } => {
                    b.flush_all(true);
                    b.emit_void(SsaOp::EnterFrame(*max_frame));
                }
                Op::Leave { pop_sz } => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    b.flush_all(true);
                    b.emit_void(SsaOp::LeaveFrame(*pop_sz));
                    term = Some(SsaTerm::Ret);
                    break;
                }
                Op::Ret => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    let sp = b.get_esp();
                    let four = b.const_i32(4);
                    let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                    b.set_esp(nsp);
                    b.flush_all(true);
                    term = Some(SsaTerm::Ret);
                    break;
                }
                Op::FixEsp { delta } => {
                    let sp = b.get_esp();
                    let d = b.const_i32(*delta as u32);
                    let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, d));
                    b.set_esp(nsp);
                }
                Op::Call { symbol, foreign } => {
                    if *foreign {
                        match symbol.as_str() {
                            "__bbObjLoad" => {
                                let sp = b.get_esp();
                                let obj = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let fields = if let Some(&cached) = b.obj_fields_cache.get(&obj) {
                                    b.cse_hits += 1;
                                    cached
                                } else {
                                    let f = b.emit(SsaType::I32, SsaOp::BbObjLoad(obj));
                                    b.obj_fields_cache.insert(obj, f);
                                    f
                                };
                                b.set_reg(0, fields);
                            }
                            "__bbFieldPtrAdd" => {
                                let sp = b.get_esp();
                                let fields = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let off = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                let ptr = b.emit(SsaType::I32, SsaOp::BbFieldPtrAdd(fields, off));
                                b.set_reg(0, ptr);
                            }
                            "__bbObjCompare" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let a1 = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjCompare(a0, a1));
                                b.set_reg(0, r);
                            }
                            "__bbObjStore" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let a1 = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                b.emit_void(SsaOp::BbObjStore(a0, a1));
                                b.obj_fields_cache.clear();
                                let z = b.const_i32(0);
                                b.set_reg(0, z);
                            }
                            "__bbObjRelease" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                b.emit_void(SsaOp::BbObjRelease(a0));
                                b.obj_fields_cache.clear();
                                let z = b.const_i32(0);
                                b.set_reg(0, z);
                            }
                            "__bbObjNext" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjNext(a0));
                                b.set_reg(0, r);
                            }
                            "__bbObjEachFirst" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let a1 = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjEachFirst(a0, a1));
                                b.obj_fields_cache.clear();
                                b.set_reg(0, r);
                            }
                            "__bbObjEachNext" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjEachNext(a0));
                                b.obj_fields_cache.clear();
                                b.set_reg(0, r);
                            }
                            "__bbObjEachFirst2" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let a1 = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjEachFirst2(a0, a1));
                                b.obj_fields_cache.clear();
                                b.set_reg(0, r);
                            }
                            "__bbObjEachNext2" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjEachNext2(a0));
                                b.obj_fields_cache.clear();
                                b.set_reg(0, r);
                            }
                            "__bbStrConst" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbStrConst(a0));
                                b.set_reg(0, r);
                            }
                            "__bbStrLoad" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbStrLoad(a0));
                                b.set_reg(0, r);
                            }
                            "__bbStrRelease" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                b.emit_void(SsaOp::BbStrRelease(a0));
                                let z = b.const_i32(0);
                                b.set_reg(0, z);
                            }
                            "__bbStrStore" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let a1 = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                b.emit_void(SsaOp::BbStrStore(a0, a1));
                                let z = b.const_i32(0);
                                b.set_reg(0, z);
                            }
                            "__bbObjToHandle" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjToHandle(a0));
                                b.set_reg(0, r);
                            }
                            "__bbObjFromHandle" => {
                                let sp = b.get_esp();
                                let a0 = b.emit(SsaType::I32, SsaOp::LoadStack(sp));
                                let four = b.const_i32(4);
                                let sp4 = b.emit(SsaType::I32, SsaOp::Add(sp, four));
                                let a1 = b.emit(SsaType::I32, SsaOp::LoadStack(sp4));
                                let eight = b.const_i32(8);
                                let nsp = b.emit(SsaType::I32, SsaOp::Add(sp, eight));
                                b.set_esp(nsp);
                                let r = b.emit(SsaType::I32, SsaOp::BbObjFromHandle(a0, a1));
                                b.set_reg(0, r);
                            }
                            _ => {
                                if step_count > 0 {
                                    b.emit_void(SsaOp::AddSteps(step_count));
                                    step_count = 0;
                                }
                                b.flush_all(true);
                                let fidx = foreign_ids[symbol.as_str()];
                                b.emit_void(SsaOp::CallForeign(fidx));
                            }
                        }
                    } else if let Some(&t_ir) = sym_to_ir.get(symbol)
                        && let Some(&(target_fn, target_bb)) = call_target_map.get(&t_ir)
                    {
                        if step_count > 0 {
                            b.emit_void(SsaOp::AddSteps(step_count));
                            step_count = 0;
                        }
                        let sp = b.get_esp();
                        let four = b.const_i32(4);
                        let nsp = b.emit(SsaType::I32, SsaOp::Sub(sp, four));
                        b.set_esp(nsp);
                        b.flush_all(true);
                        b.emit_void(SsaOp::CallLocal(target_fn, target_bb));
                    } else {
                        if step_count > 0 {
                            b.emit_void(SsaOp::AddSteps(step_count));
                            step_count = 0;
                        }
                        b.flush_all(true);
                        let fidx = foreign_ids[symbol.as_str()];
                        b.emit_void(SsaOp::CallForeign(fidx));
                    }
                }
                Op::CallReg { reg } => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    let target = b.get_reg(reg_idx(*reg));
                    b.flush_all(true);
                    b.emit_void(SsaOp::CallReg(target));
                }
                Op::Jump { symbol } => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    b.flush_all(false);
                    if let Some(&t) = sym_to_ir.get(symbol)
                        && let Some(&t_bb) = ir_to_bb.get(&t)
                    {
                        term = Some(SsaTerm::Br(t_bb));
                    } else {
                        term = Some(SsaTerm::Halt);
                    }
                    break;
                }
                Op::JumpC {
                    reg,
                    jump_if_true,
                    symbol,
                } => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    let v = b.get_reg(reg_idx(*reg));
                    let z = b.const_i32(0);
                    let cond = b.emit(
                        SsaType::I1,
                        SsaOp::ICmp(if *jump_if_true { Cond::Ne } else { Cond::Eq }, v, z),
                    );
                    b.flush_all(false);
                    let fall_bb = (bb_idx + 1) as u32;
                    if let Some(&t) = sym_to_ir.get(symbol)
                        && let Some(&t_bb) = ir_to_bb.get(&t)
                    {
                        term = Some(SsaTerm::CondBr {
                            cond,
                            then_bb: t_bb,
                            else_bb: fall_bb,
                        });
                    } else {
                        term = Some(SsaTerm::Br(fall_bb));
                    }
                    break;
                }
                Op::JumpOrNonZero { reg, symbol } => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    let v = b.get_reg(reg_idx(*reg));
                    let z = b.const_i32(0);
                    let cond = b.emit(SsaType::I1, SsaOp::ICmp(Cond::Ne, v, z));
                    b.flush_all(false);
                    let fall_bb = (bb_idx + 1) as u32;
                    if let Some(&t) = sym_to_ir.get(symbol)
                        && let Some(&t_bb) = ir_to_bb.get(&t)
                    {
                        term = Some(SsaTerm::CondBr {
                            cond,
                            then_bb: t_bb,
                            else_bb: fall_bb,
                        });
                    } else {
                        term = Some(SsaTerm::Br(fall_bb));
                    }
                    break;
                }
                Op::JumpGe { .. } => {}
                Op::Jcc { cond, symbol } => {
                    if step_count > 0 {
                        b.emit_void(SsaOp::AddSteps(step_count));
                        step_count = 0;
                    }
                    let c = b.eval_cmp(*cond);
                    b.flush_all(false);
                    let fall_bb = (bb_idx + 1) as u32;
                    if let Some(&t) = sym_to_ir.get(symbol)
                        && let Some(&t_bb) = ir_to_bb.get(&t)
                    {
                        term = Some(SsaTerm::CondBr {
                            cond: c,
                            then_bb: t_bb,
                            else_bb: fall_bb,
                        });
                    } else {
                        term = Some(SsaTerm::Br(fall_bb));
                    }
                    break;
                }
                Op::Cmp { lhs, rhs } => {
                    let a = b.read_operand(lhs, sym_addrs);
                    let c = b.read_operand(rhs, sym_addrs);
                    b.set_cmp(a, c);
                }
                Op::SetEax { cond } => {
                    let c = b.eval_cmp(*cond);
                    let z = b.emit(SsaType::I32, SsaOp::ZExtI1ToI32(c));
                    b.set_reg(0, z);
                }
                Op::PushReg { reg, off } => {
                    let v = b.get_reg(reg_idx(*reg));
                    if b.is_promoted_local(*off) {
                        b.promoted_locals.insert(*off);
                        b.emit_void(SsaOp::StoreLocal(*off, v));
                    } else {
                        let bp = b.get_ebp();
                        let addr = if *off == 0 {
                            bp
                        } else {
                            let c = b.const_i32(*off as u32);
                            b.emit(SsaType::I32, SsaOp::Sub(bp, c))
                        };
                        b.emit_void(SsaOp::StoreStack(addr, v));
                    }
                }
                Op::PopReg { reg, off } => {
                    let v = if b.is_promoted_local(*off) {
                        b.promoted_locals.insert(*off);
                        b.emit(SsaType::I32, SsaOp::LoadLocal(*off))
                    } else {
                        let bp = b.get_ebp();
                        let addr = if *off == 0 {
                            bp
                        } else {
                            let c = b.const_i32(*off as u32);
                            b.emit(SsaType::I32, SsaOp::Sub(bp, c))
                        };
                        b.emit(SsaType::I32, SsaOp::LoadStack(addr))
                    };
                    b.set_reg(reg_idx(*reg), v);
                }
                Op::Move { dst, src } => {
                    let v = b.read_operand(src, sym_addrs);
                    b.write_operand(dst, v, sym_addrs);
                }
                Op::SwapReg { r1, r2 } => {
                    let i1 = reg_idx(*r1);
                    let i2 = reg_idx(*r2);
                    let v1 = b.get_reg(i1);
                    let v2 = b.get_reg(i2);
                    b.set_reg(i1, v2);
                    b.set_reg(i2, v1);
                }
                Op::LeaLocal { reg, disp } => {
                    let bp = b.get_ebp();
                    let addr = if *disp == 0 {
                        bp
                    } else {
                        let c = b.const_i32(*disp as u32);
                        b.emit(SsaType::I32, SsaOp::Sub(bp, c))
                    };
                    b.set_reg(reg_idx(*reg), addr);
                }
                Op::LeaArg { reg, disp } => {
                    let sp = b.get_esp();
                    let addr = if *disp == 0 {
                        sp
                    } else {
                        let c = b.const_i32(*disp as u32);
                        b.emit(SsaType::I32, SsaOp::Add(sp, c))
                    };
                    b.set_reg(reg_idx(*reg), addr);
                }
                Op::Neg { reg } => {
                    let r = reg_idx(*reg);
                    let v = b.get_reg(r);
                    let nv = b.emit(SsaType::I32, SsaOp::Neg(v));
                    b.set_reg(r, nv);
                }
                Op::PowTwo { reg } => {
                    let r = reg_idx(*reg);
                    let v = b.get_reg(r);
                    let sq = b.emit(SsaType::I32, SsaOp::Mul(v, v));
                    b.set_reg(r, sq);
                }
                Op::Abs { reg } => {
                    let r = reg_idx(*reg);
                    let v = b.get_reg(r);
                    let av = b.emit(SsaType::I32, SsaOp::Abs(v));
                    let s31 = b.const_i32(31);
                    let sign = b.emit(SsaType::I32, SsaOp::Sar(v, s31));
                    b.set_reg(r, av);
                    b.set_reg(3, sign);
                }
                Op::Sgn { reg } => {
                    let r = reg_idx(*reg);
                    let v = b.get_reg(r);
                    let s = b.emit(SsaType::I32, SsaOp::Sgn(v));
                    b.set_reg(r, s);
                    b.set_reg(3, s);
                }
                Op::BinOp { op, dst, src } => {
                    let a = b.read_operand(dst, sym_addrs);
                    let c = b.read_operand(src, sym_addrs);
                    let res = match op {
                        BinOp::Add => b.emit(SsaType::I32, SsaOp::Add(a, c)),
                        BinOp::Sub => b.emit(SsaType::I32, SsaOp::Sub(a, c)),
                        BinOp::Mul => b.emit(SsaType::I32, SsaOp::Mul(a, c)),
                        BinOp::And => b.emit(SsaType::I32, SsaOp::And(a, c)),
                        BinOp::Or => b.emit(SsaType::I32, SsaOp::Or(a, c)),
                        BinOp::Xor => b.emit(SsaType::I32, SsaOp::Xor(a, c)),
                    };
                    b.write_operand(dst, res, sym_addrs);
                }
                Op::Div => {
                    let a = b.get_reg(0);
                    let c = b.get_reg(2);
                    let q = b.emit(SsaType::I32, SsaOp::SDiv(a, c));
                    let rem = b.emit(SsaType::I32, SsaOp::SRem(a, c));
                    b.set_reg(0, q);
                    b.set_reg(3, rem);
                }
                Op::Mod { dst, divisor } => {
                    let a = b.get_reg(0);
                    let d = b.get_reg(reg_idx(*divisor));
                    let rem = b.emit(SsaType::I32, SsaOp::SRem(a, d));
                    b.set_reg(reg_idx(*dst), rem);
                    b.set_reg(3, rem);
                }
                Op::Shift { op, reg, count } => {
                    let r = reg_idx(*reg);
                    let v = b.get_reg(r);
                    let sh = match count {
                        ShiftAmt::Imm(n) => b.const_i32((n & 31) as u32),
                        ShiftAmt::Cl => {
                            let cl = b.get_reg(2);
                            let mask = b.const_i32(31);
                            b.emit(SsaType::I32, SsaOp::And(cl, mask))
                        }
                    };
                    let res = match op {
                        ShiftOp::Shl => b.emit(SsaType::I32, SsaOp::Shl(v, sh)),
                        ShiftOp::Shr => b.emit(SsaType::I32, SsaOp::Shr(v, sh)),
                        ShiftOp::Sar => b.emit(SsaType::I32, SsaOp::Sar(v, sh)),
                    };
                    b.set_reg(r, res);
                }
                Op::CastFloatToInt { reg } => {
                    let fv = b.fpu_pop();
                    let iv = b.emit(SsaType::I32, SsaOp::F64ToI32(fv));
                    b.set_reg(reg_idx(*reg), iv);
                }
                Op::CastIntToFloat { reg } => {
                    let iv = b.get_reg(reg_idx(*reg));
                    let fv = b.emit(SsaType::F64, SsaOp::I32ToF64(iv));
                    b.fpu_push(fv);
                }
                Op::LoadFloat { reg } => {
                    let iv = b.get_reg(reg_idx(*reg));
                    let fv = b.emit(SsaType::F64, SsaOp::BitsToF64(iv));
                    b.fpu_push(fv);
                }
                Op::StoreFloat { reg } => {
                    let fv = b.fpu_pop();
                    let bits = b.emit(SsaType::I32, SsaOp::F64ToBits(fv));
                    b.set_reg(reg_idx(*reg), bits);
                }
                Op::FpUnOp { op } => {
                    let v = b.fpu_pop();
                    let r = match op {
                        FpUnOp::FNeg => b.emit(SsaType::F64, SsaOp::FNeg(v)),
                        FpUnOp::FAbs => b.emit(SsaType::F64, SsaOp::FAbs(v)),
                        FpUnOp::FPowTwo => b.emit(SsaType::F64, SsaOp::FPowTwo(v)),
                    };
                    b.fpu_push(r);
                }
                Op::FpBinOp { op } => {
                    let st0 = b.fpu_pop();
                    let st1 = b.fpu_pop();
                    let r = match op {
                        FpBinOp::FAdd => b.emit(SsaType::F64, SsaOp::FAdd32(st1, st0)),
                        FpBinOp::FMul => b.emit(SsaType::F64, SsaOp::FMul32(st1, st0)),
                        FpBinOp::FSubR => b.emit(SsaType::F64, SsaOp::FSub32(st0, st1)),
                        FpBinOp::FSub => b.emit(SsaType::F64, SsaOp::FSub32(st1, st0)),
                        FpBinOp::FDivR => b.emit(SsaType::F64, SsaOp::FDiv32(st0, st1)),
                        FpBinOp::FDiv => b.emit(SsaType::F64, SsaOp::FDiv32(st1, st0)),
                    };
                    b.fpu_push(r);
                }
                Op::FSetEax { cond } => {
                    let st0 = b.fpu_pop();
                    let st1 = b.fpu_pop();
                    let cmp = b.emit(SsaType::I1, SsaOp::FCmp(*cond, st0, st1));
                    let z = b.emit(SsaType::I32, SsaOp::ZExtI1ToI32(cmp));
                    b.set_reg(0, z);
                }
                Op::FSgn => {
                    let v = b.fpu_pop();
                    let s = b.emit(SsaType::F64, SsaOp::FSgn(v));
                    b.fpu_push(s);
                }
            }
        }

        let final_term = if let Some(t) = term {
            t
        } else {
            if step_count > 0 {
                b.emit_void(SsaOp::AddSteps(step_count));
            }
            b.flush_all(false);
            if bb_idx + 1 < leader_list.len() {
                SsaTerm::Br((bb_idx + 1) as u32)
            } else {
                SsaTerm::Ret
            }
        };

        blocks.push(SsaBlock {
            id: bb_idx as u32,
            insts: std::mem::take(&mut b.insts),
            term: final_term,
        });
    }

    let mut promoted_locals: Vec<i32> = b.promoted_locals.into_iter().collect();
    promoted_locals.sort_unstable();
    (
        SsaFunc {
            id: fid,
            name,
            vm_addr,
            start_ir,
            end_ir,
            blocks,
            value_types: b.value_types,
            is_bare_subroutine,
            entry_bbs,
            promoted_locals,
            is_brightenable,
            param_bytes,
        },
        b.cse_hits,
    )
}

fn optimize_func(func: &mut SsaFunc, stats: &mut SsaOptStats) {
    let n_vals = func.value_types.len();
    let mut const_i32: Vec<Option<u32>> = vec![None; n_vals];
    let mut const_i1: Vec<Option<bool>> = vec![None; n_vals];
    let mut copy_of: Vec<Option<ValueId>> = vec![None; n_vals];

    let resolve = |mut v: ValueId, copy_of: &[Option<ValueId>]| -> ValueId {
        while let Some(next) = copy_of.get(v.0 as usize).copied().flatten() {
            if next == v {
                break;
            }
            v = next;
        }
        v
    };

    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.op.remap_uses(|v| resolve(v, &copy_of));
            let Some(res) = inst.res else {
                continue;
            };
            let ri = res.0 as usize;
            match inst.op {
                SsaOp::ConstI32(c) => const_i32[ri] = Some(c),
                SsaOp::ConstI1(b) => const_i1[ri] = Some(b),
                SsaOp::Add(a, b) => match (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                    (Some(x), Some(y)) => {
                        let r = x.wrapping_add(y);
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                    (Some(0), None) => {
                        copy_of[ri] = Some(b);
                        stats.constants_folded += 1;
                    }
                    (None, Some(0)) => {
                        copy_of[ri] = Some(a);
                        stats.constants_folded += 1;
                    }
                    _ => {}
                },
                SsaOp::Sub(a, b) => match (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                    (Some(x), Some(y)) => {
                        let r = x.wrapping_sub(y);
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                    (None, Some(0)) => {
                        copy_of[ri] = Some(a);
                        stats.constants_folded += 1;
                    }
                    _ if a == b => {
                        inst.op = SsaOp::ConstI32(0);
                        const_i32[ri] = Some(0);
                        stats.constants_folded += 1;
                    }
                    _ => {}
                },
                SsaOp::Mul(a, b) => match (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                    (Some(x), Some(y)) => {
                        let r = (x as i32).wrapping_mul(y as i32) as u32;
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                    (Some(0), _) | (_, Some(0)) => {
                        inst.op = SsaOp::ConstI32(0);
                        const_i32[ri] = Some(0);
                        stats.constants_folded += 1;
                    }
                    (Some(1), None) => {
                        copy_of[ri] = Some(b);
                        stats.constants_folded += 1;
                    }
                    (None, Some(1)) => {
                        copy_of[ri] = Some(a);
                        stats.constants_folded += 1;
                    }
                    _ => {}
                },
                SsaOp::And(a, b) => match (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                    (Some(x), Some(y)) => {
                        let r = x & y;
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                    (Some(0), _) | (_, Some(0)) => {
                        inst.op = SsaOp::ConstI32(0);
                        const_i32[ri] = Some(0);
                        stats.constants_folded += 1;
                    }
                    _ if a == b => {
                        copy_of[ri] = Some(a);
                        stats.constants_folded += 1;
                    }
                    _ => {}
                },
                SsaOp::Or(a, b) => match (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                    (Some(x), Some(y)) => {
                        let r = x | y;
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                    (Some(0), None) => {
                        copy_of[ri] = Some(b);
                        stats.constants_folded += 1;
                    }
                    (None, Some(0)) => {
                        copy_of[ri] = Some(a);
                        stats.constants_folded += 1;
                    }
                    _ if a == b => {
                        copy_of[ri] = Some(a);
                        stats.constants_folded += 1;
                    }
                    _ => {}
                },
                SsaOp::Xor(a, b) => match (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                    (Some(x), Some(y)) => {
                        let r = x ^ y;
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                    _ if a == b => {
                        inst.op = SsaOp::ConstI32(0);
                        const_i32[ri] = Some(0);
                        stats.constants_folded += 1;
                    }
                    _ => {}
                },
                SsaOp::ICmp(cond, a, b) => {
                    if let (Some(x), Some(y)) = (const_i32[a.0 as usize], const_i32[b.0 as usize]) {
                        let (sx, sy) = (x as i32, y as i32);
                        let r = match cond {
                            Cond::Eq => sx == sy,
                            Cond::Ne => sx != sy,
                            Cond::Lt => sx < sy,
                            Cond::Gt => sx > sy,
                            Cond::Le => sx <= sy,
                            Cond::Ge => sx >= sy,
                        };
                        inst.op = SsaOp::ConstI1(r);
                        const_i1[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                }
                SsaOp::ZExtI1ToI32(c) => {
                    if let Some(bval) = const_i1[c.0 as usize] {
                        let r = u32::from(bval);
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                }
                SsaOp::Neg(a) => {
                    if let Some(x) = const_i32[a.0 as usize] {
                        let r = (x as i32).wrapping_neg() as u32;
                        inst.op = SsaOp::ConstI32(r);
                        const_i32[ri] = Some(r);
                        stats.constants_folded += 1;
                    }
                }
                _ => {}
            }
        }
        if let SsaTerm::CondBr {
            cond,
            then_bb,
            else_bb,
        } = &mut bb.term
        {
            *cond = resolve(*cond, &copy_of);
            if let Some(bval) = const_i1[cond.0 as usize] {
                let target = if bval { *then_bb } else { *else_bb };
                bb.term = SsaTerm::Br(target);
                stats.constants_folded += 1;
            }
        }
    }

    // Simplify `ICmp(Eq/Ne, ZExtI1ToI32(c), 0)` directly to `c` / `!c`.
    let mut zext_src: Vec<Option<ValueId>> = vec![None; n_vals];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(res) = inst.res
                && let SsaOp::ZExtI1ToI32(src) = inst.op
            {
                zext_src[res.0 as usize] = Some(src);
            }
        }
    }
    for bb in &mut func.blocks {
        if let SsaTerm::CondBr {
            cond,
            then_bb,
            else_bb,
        } = bb.term
            && let Some(inst) = bb.insts.iter().rev().find(|i| i.res == Some(cond))
            && let SsaOp::ICmp(ic, a, b) = inst.op
            && const_i32[b.0 as usize] == Some(0)
            && let Some(inner_i1) = zext_src[a.0 as usize]
        {
            match ic {
                Cond::Ne => {
                    bb.term = SsaTerm::CondBr {
                        cond: inner_i1,
                        then_bb,
                        else_bb,
                    };
                    stats.constants_folded += 1;
                }
                Cond::Eq => {
                    bb.term = SsaTerm::CondBr {
                        cond: inner_i1,
                        then_bb: else_bb,
                        else_bb: then_bb,
                    };
                    stats.constants_folded += 1;
                }
                _ => {}
            }
        }
    }

    // Prune unreachable basic blocks via BFS from bb0.
    if !func.blocks.is_empty() {
        let mut reachable = vec![false; func.blocks.len()];
        let mut queue = Vec::new();
        for &ebb in &func.entry_bbs {
            let ei = ebb as usize;
            if ei < reachable.len() && !reachable[ei] {
                reachable[ei] = true;
                queue.push(ei);
            }
        }
        let mut qh = 0usize;
        while qh < queue.len() {
            let cur = queue[qh];
            qh += 1;
            match func.blocks[cur].term {
                SsaTerm::Br(t) => {
                    let ti = t as usize;
                    if ti < reachable.len() && !reachable[ti] {
                        reachable[ti] = true;
                        queue.push(ti);
                    }
                }
                SsaTerm::CondBr {
                    then_bb, else_bb, ..
                } => {
                    for t in [then_bb as usize, else_bb as usize] {
                        if t < reachable.len() && !reachable[t] {
                            reachable[t] = true;
                            queue.push(t);
                        }
                    }
                }
                SsaTerm::Ret | SsaTerm::Halt => {}
            }
        }
        for (idx, bb) in func.blocks.iter_mut().enumerate() {
            if !reachable[idx] && !bb.insts.is_empty() {
                stats.unreachable_blocks_removed += 1;
                bb.insts.clear();
                bb.term = SsaTerm::Halt;
            }
        }
    }

    // Iterative DCE on pure SSA ops.
    let mut used = vec![0u32; n_vals];
    loop {
        used.fill(0);
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.op.for_each_use(|v| used[v.0 as usize] += 1);
            }
            if let SsaTerm::CondBr { cond, .. } = bb.term {
                used[cond.0 as usize] += 1;
            }
        }
        let mut removed_any = false;
        for bb in &mut func.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| {
                if let Some(res) = inst.res
                    && inst.op.is_pure()
                    && used[res.0 as usize] == 0
                {
                    if matches!(inst.op, SsaOp::BbObjLoad(_)) {
                        stats.obj_loads_eliminated += 1;
                    }
                    return false;
                }
                true
            });
            let diff = before - bb.insts.len();
            if diff > 0 {
                stats.dce_removed += diff;
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }
}

pub fn dump_ssa_text(m: &SsaModule, max_funcs: Option<usize>) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "; SSA Module: funcs={}, blocks={}, insts={} -> {} (folded={}, obj_cse/dce={}, dce={}, dead_bbs={})",
        m.stats.functions,
        m.stats.blocks,
        m.stats.ssa_insts_before_opt,
        m.stats.ssa_insts_after_opt,
        m.stats.constants_folded,
        m.stats.obj_loads_eliminated,
        m.stats.dce_removed,
        m.stats.unreachable_blocks_removed,
    );
    let limit = max_funcs.unwrap_or(m.funcs.len());
    for f in m.funcs.iter().take(limit) {
        let _ = writeln!(
            out,
            "\nfunc @{} (id={}, addr=0x{:08X}, bare={}) {{",
            f.name, f.id, f.vm_addr, f.is_bare_subroutine
        );
        for bb in &f.blocks {
            if bb.insts.is_empty() && matches!(bb.term, SsaTerm::Halt) && bb.id != 0 {
                continue;
            }
            let _ = writeln!(out, "  bb{}:", bb.id);
            for inst in &bb.insts {
                if let Some(r) = inst.res {
                    let ty = match f.value_types[r.0 as usize] {
                        SsaType::I32 => "i32",
                        SsaType::F64 => "f64",
                        SsaType::I1 => "i1",
                    };
                    let _ = writeln!(out, "    {r}: {ty} = {:?}", inst.op);
                } else {
                    let _ = writeln!(out, "    {:?}", inst.op);
                }
            }
            let _ = writeln!(out, "    {:?}", bb.term);
        }
        let _ = writeln!(out, "}}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{BinOp, InputModule, Node, Op, Operand, Reg};

    #[test]
    fn ssa_folds_constants_and_eliminates_dead_code() {
        let nodes = vec![
            Node { op: Op::Enter { max_frame: 16 }, sym_defs: vec![], offset: 0 },
            Node { op: Op::Move { dst: Operand::Reg(Reg::Eax), src: Operand::Const(10) }, sym_defs: vec![], offset: 4 },
            Node { op: Op::BinOp { op: BinOp::Add, dst: Operand::Reg(Reg::Eax), src: Operand::Const(32) }, sym_defs: vec![], offset: 8 },
            Node { op: Op::Move { dst: Operand::Reg(Reg::Ecx), src: Operand::Const(999) }, sym_defs: vec![], offset: 12 },
            Node { op: Op::Move { dst: Operand::Reg(Reg::Ecx), src: Operand::Reg(Reg::Eax) }, sym_defs: vec![], offset: 16 },
            Node { op: Op::Leave { pop_sz: 0 }, sym_defs: vec![], offset: 20 },
        ];
        let input = InputModule {
            code_len: 64,
            content_hash: [1, 2],
            syms: vec![],
            nodes,
        };
        let m = lift_to_ssa(&input, true);
        assert_eq!(m.funcs.len(), 1);
        assert!(m.stats.constants_folded >= 1);
        assert!(m.stats.dce_removed >= 1);
        assert!(dump_ssa_text(&m, None).contains("ConstI32(42)"));
    }
}

use std::collections::{HashMap, HashSet};

use crate::ir::{IrNode, IrOp, IrOperand, IrReg};
use crate::module::BBModule;

#[derive(Debug, Default, Clone, Copy)]
pub struct OptStats {
    pub before: usize,
    pub after: usize,
    pub coalesced: usize,
    pub dead_reg_removed: usize,
    pub dead_push_removed: usize,
    pub strings_deduped: usize,
    pub string_bytes_saved: usize,
}

#[inline]
fn is_side_effecting(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Enter { .. }
            | IrOp::Leave { .. }
            | IrOp::Ret
            | IrOp::FixEsp { .. }
            | IrOp::Call { .. }
            | IrOp::CallReg { .. }
            | IrOp::Jump { .. }
            | IrOp::JumpC { .. }
            | IrOp::JumpOrNonZero { .. }
            | IrOp::JumpGe { .. }
            | IrOp::Jcc { .. }
            | IrOp::Cmp { .. }
            | IrOp::Div
            | IrOp::Mod { .. }
            | IrOp::CastFloatToInt { .. }
            | IrOp::CastIntToFloat { .. }
            | IrOp::LoadFloat { .. }
            | IrOp::StoreFloat { .. }
            | IrOp::FpUnOp { .. }
            | IrOp::FpBinOp { .. }
            | IrOp::FSetEax { .. }
            | IrOp::FSgn
    )
}

/// Peephole register-coalescing & dead-write elimination inside basic blocks.
///
/// Runs in O(N) per fixpoint iteration by marking dead nodes in a bitmask and
/// compacting once at the end of each pass (instead of O(N^2) `Vec::remove`).
pub fn optimize_ir(ir: &mut Vec<IrNode>) -> OptStats {
    let mut stats = OptStats {
        before: ir.len(),
        ..Default::default()
    };

    let mut alive: Vec<bool> = Vec::with_capacity(ir.len());

    loop {
        let mut changed = false;
        alive.clear();
        alive.resize(ir.len(), true);

        // Pass A: Forward move-coalescing inside each basic block.
        let mut last_live: Option<usize> = None;
        for idx in 0..ir.len() {
            if !ir[idx].sym_defs.is_empty() {
                last_live = Some(idx);
                continue;
            }
            if let Some(prev_idx) = last_live
                && !is_side_effecting(&ir[idx].op)
                && let IrOp::Move {
                    dst: cur_dst,
                    src: IrOperand::Reg(src_reg),
                } = &ir[idx].op
            {
                let cur_dst_is_mem = !matches!(cur_dst, IrOperand::Reg(_));
                let src_reg = *src_reg;
                let replacement = match &ir[prev_idx].op {
                    IrOp::Move {
                        dst: IrOperand::Reg(prev_dst),
                        src: prev_src,
                    } if *prev_dst == src_reg && !ir[prev_idx].reads_reg(src_reg) => {
                        let prev_is_mem = matches!(
                            prev_src,
                            IrOperand::Arg(_)
                                | IrOperand::Local(_)
                                | IrOperand::GlobalDeref(_)
                                | IrOperand::RegPtr(_)
                        );
                        if !cur_dst_is_mem || !prev_is_mem {
                            Some(prev_src.clone())
                        } else {
                            None
                        }
                    }
                    IrOp::PopReg { reg, off } if *reg == src_reg && !cur_dst_is_mem => {
                        Some(IrOperand::Local(*off))
                    }
                    _ => None,
                };
                if let Some(new_src) = replacement
                    && let IrOp::Move { src, .. } = &mut ir[idx].op
                {
                    *src = new_src;
                    stats.coalesced += 1;
                    changed = true;
                }
            }
            last_live = Some(idx);
        }

        // Pass B: Backward liveness within each basic block (O(N)!).
        //
        // For each basic block (delimited by labels and control-flow instructions):
        // - `reg_live[r]` = true if register `r` may be read before being overwritten.
        //   At the end of a basic block:
        //     * Before `Call`/`CallReg`: caller-saved EAX/ECX/EDX are dead unless read by CallReg;
        //       callee-saved EBX/EDI/ESI remain live.
        //     * Before `Leave`/`Ret`/`Jump`/`Jcc`/`JumpC`/label: conservatively all regs live.
        // - `dead_locals`: local offsets unconditionally overwritten before any read
        //   (or dead on `Leave` when no `LeaLocal` / branch intervenes).
        const ALL_LIVE: u8 = 0b0011_1111;
        let mut reg_live: u8 = ALL_LIVE;
        let mut at_leave = false;
        let mut dead_locals: HashSet<i32> = HashSet::new();
        let mut live_locals: HashSet<i32> = HashSet::new();
        let mut min_lea_disp: Option<i32> = None;

        for idx in (0..ir.len()).rev() {
            let node = &ir[idx];

            // Check if this node can be eliminated (never eliminate labeled or side-effecting nodes).
            let mut remove = false;
            if node.sym_defs.is_empty() && !is_side_effecting(&node.op) {
                let writes_memory = matches!(
                    &node.op,
                    IrOp::Move { dst, .. } | IrOp::BinOp { dst, .. } if !matches!(dst, IrOperand::Reg(_))
                );
                let writes_flags_needed = matches!(
                    &node.op,
                    IrOp::BinOp { .. }
                        | IrOp::Neg { .. }
                        | IrOp::Shift { .. }
                        | IrOp::Abs { .. }
                        | IrOp::Sgn { .. }
                );

                if let IrOp::PushReg { off, .. } = node.op {
                    let aliased = min_lea_disp.is_some_and(|d| d >= off);
                    if !aliased
                        && !live_locals.contains(&off)
                        && (at_leave || dead_locals.contains(&off))
                    {
                        remove = true;
                        stats.dead_push_removed += 1;
                    }
                } else if !writes_memory && !writes_flags_needed {
                    let mut writes_any = false;
                    let mut any_live = false;
                    for (bit, &reg) in IrReg::ALL.iter().enumerate() {
                        if node.writes_reg(reg) {
                            writes_any = true;
                            if (reg_live & (1 << bit)) != 0 {
                                any_live = true;
                                break;
                            }
                        }
                    }
                    if writes_any && !any_live {
                        remove = true;
                        stats.dead_reg_removed += 1;
                    }
                }
            }

            if remove {
                alive[idx] = false;
                changed = true;
                continue;
            }

            // Update backward liveness state for this surviving node.
            if node.is_control_flow() {
                match &node.op {
                    IrOp::Call { .. } => {
                        // Caller-saved EAX/ECX/EDX are clobbered by the call; callee-saved stay live.
                        reg_live &= !((1 << 0) | (1 << 2) | (1 << 3)); // EAX=0, ECX=2, EDX=3
                        at_leave = false;
                        dead_locals.clear();
                        live_locals.clear();
                        min_lea_disp = None;
                    }
                    IrOp::CallReg { reg } => {
                        reg_live &= !((1 << 0) | (1 << 2) | (1 << 3));
                        let bit = IrReg::ALL.iter().position(|r| r == reg).unwrap();
                        reg_live |= 1 << bit;
                        at_leave = false;
                        dead_locals.clear();
                        live_locals.clear();
                        min_lea_disp = None;
                    }
                    IrOp::Leave { .. } => {
                        reg_live = ALL_LIVE;
                        at_leave = true;
                        dead_locals.clear();
                        live_locals.clear();
                        min_lea_disp = None;
                    }
                    _ => {
                        reg_live = ALL_LIVE;
                        at_leave = false;
                        dead_locals.clear();
                        live_locals.clear();
                        min_lea_disp = None;
                    }
                }
            } else {
                // Kill registers overwritten by this node, then mark registers read by it as live.
                for (bit, &reg) in IrReg::ALL.iter().enumerate() {
                    if node.writes_reg(reg) {
                        reg_live &= !(1 << bit);
                    }
                }
                for (bit, &reg) in IrReg::ALL.iter().enumerate() {
                    if node.reads_reg(reg) {
                        reg_live |= 1 << bit;
                    }
                }

                // Track local stack slot liveness within this basic block.
                match &node.op {
                    IrOp::LeaLocal { disp, .. } => {
                        min_lea_disp = Some(match min_lea_disp {
                            Some(cur) => cur.max(*disp),
                            None => *disp,
                        });
                    }
                    IrOp::PushReg { off, .. } => {
                        live_locals.remove(off);
                        dead_locals.insert(*off);
                    }
                    IrOp::PopReg { off, .. } => {
                        dead_locals.remove(off);
                        live_locals.insert(*off);
                    }
                    IrOp::Move { dst, src } => {
                        if let IrOperand::Local(off) = dst {
                            live_locals.remove(off);
                            dead_locals.insert(*off);
                        }
                        if let IrOperand::Local(off) = src {
                            dead_locals.remove(off);
                            live_locals.insert(*off);
                        }
                    }
                    IrOp::Cmp { lhs, rhs } => {
                        if let IrOperand::Local(off) = lhs {
                            dead_locals.remove(off);
                            live_locals.insert(*off);
                        }
                        if let IrOperand::Local(off) = rhs {
                            dead_locals.remove(off);
                            live_locals.insert(*off);
                        }
                    }
                    IrOp::BinOp { dst, src, .. } => {
                        if let IrOperand::Local(off) = dst {
                            dead_locals.remove(off);
                            live_locals.insert(*off);
                        }
                        if let IrOperand::Local(off) = src {
                            dead_locals.remove(off);
                            live_locals.insert(*off);
                        }
                    }
                    _ => {}
                }
            }

            // A label starts a new basic block: predecessors before this label must assume
            // everything is live into the merge point.
            if !node.sym_defs.is_empty() {
                reg_live = ALL_LIVE;
                at_leave = false;
                dead_locals.clear();
                live_locals.clear();
                min_lea_disp = None;
            }
        }

        if !changed {
            break;
        }

        // Single linear compaction pass.
        let mut iter = alive.iter();
        ir.retain(|_| *iter.next().unwrap());
    }

    stats.after = ir.len();
    stats
}

/// Deduplicates constant strings passed to `__bbStrConst`.
/// Returns the set of local symbol indices that became unused duplicates.
pub fn deduplicate_strings(
    ir: &mut [IrNode],
    module: &BBModule,
    stats: &mut OptStats,
) -> HashSet<usize> {
    let sym_rva: HashMap<&str, (usize, u32)> = module
        .syms
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.name.as_str(), (idx, s.rva)))
        .collect();

    let mut first_sym_for_str: HashMap<Vec<u8>, String> = HashMap::new();
    let mut ignored_syms: HashSet<usize> = HashSet::new();

    let mut i = 0usize;
    while i < ir.len() {
        // Match either:
        //  (a) 2-node coalesced form: Move(Arg(0), Global(s)); Call(__bbStrConst)
        //  (b) 3-node uncoalesced form: Move(Reg(r), Global(s)); Move(Arg(0), Reg(r)); Call(__bbStrConst)
        let sym_name = if i + 1 < ir.len()
            && matches!(
                &ir[i + 1].op,
                IrOp::Call { symbol, foreign: true } if symbol == "__bbStrConst"
            )
            && let IrOp::Move {
                dst: IrOperand::Arg(0),
                src: IrOperand::Global(s),
            } = &ir[i].op
        {
            Some(s.clone())
        } else if i + 2 < ir.len()
            && matches!(
                &ir[i + 2].op,
                IrOp::Call { symbol, foreign: true } if symbol == "__bbStrConst"
            )
            && let IrOp::Move {
                dst: IrOperand::Reg(r1),
                src: IrOperand::Global(s),
            } = &ir[i].op
            && matches!(
                &ir[i + 1].op,
                IrOp::Move { dst: IrOperand::Arg(0), src: IrOperand::Reg(r2) } if r1 == r2
            )
        {
            Some(s.clone())
        } else {
            None
        };

        if let Some(sym_name) = sym_name
            && let Some(&(sym_idx, rva)) = sym_rva.get(sym_name.as_str())
        {
            let start = rva as usize;
            if start < module.code.len()
                && let Some(nul) = module.code[start..].iter().position(|&b| b == 0)
            {
                let bytes = module.code[start..start + nul].to_vec();
                if let Some(canonical) = first_sym_for_str.get(&bytes) {
                    if canonical != &sym_name {
                        if let IrOp::Move { src, .. } = &mut ir[i].op {
                            *src = IrOperand::Global(canonical.clone());
                        }
                        ignored_syms.insert(sym_idx);
                        stats.strings_deduped += 1;
                        stats.string_bytes_saved += nul + 1;
                    }
                } else {
                    first_sym_for_str.insert(bytes, sym_name);
                }
            }
        }
        i += 1;
    }
    ignored_syms
}

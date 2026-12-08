use std::collections::{HashMap, HashSet};

use crate::ir::{IrNode, IrOp, IrOperand, ShiftCount};
use crate::module::BBModule;

const MAGIC_IR: &[u8; 4] = b"BBIR";
const VERSION_IR: u32 = 2;

struct SymEncoder<'a> {
    local_idx: HashMap<&'a str, u32>,
    foreign_idx: HashMap<&'a str, u32>,
}

impl<'a> SymEncoder<'a> {
    fn new(module: &'a BBModule, foreign_syms: &'a [String]) -> Self {
        let local_idx = module
            .syms
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.as_str(), i as u32))
            .collect();
        let foreign_idx = foreign_syms
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i as u32))
            .collect();
        Self {
            local_idx,
            foreign_idx,
        }
    }

    fn encode_sym(&self, out: &mut Vec<u8>, name: &str) {
        let encoded = if let Some(&idx) = self.local_idx.get(name) {
            idx
        } else if let Some(&idx) = self.foreign_idx.get(name) {
            idx | (1 << 31)
        } else {
            u32::MAX
        };
        out.extend_from_slice(&encoded.to_le_bytes());
    }

    fn encode_operand(&self, out: &mut Vec<u8>, op: &IrOperand) {
        match op {
            IrOperand::Arg(off) => {
                out.push(1);
                out.extend_from_slice(&off.to_le_bytes());
            }
            IrOperand::Local(off) => {
                out.push(2);
                out.extend_from_slice(&off.to_le_bytes());
            }
            IrOperand::Global(s) => {
                out.push(3);
                self.encode_sym(out, s);
            }
            IrOperand::GlobalDeref(s) => {
                out.push(4);
                self.encode_sym(out, s);
            }
            IrOperand::Reg(r) => {
                out.push(5);
                out.push(*r as u8);
            }
            IrOperand::RegPtr(r) => {
                out.push(6);
                out.push(*r as u8);
            }
            IrOperand::Const(v) => {
                out.push(7);
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn encode_node(&self, out: &mut Vec<u8>, node: &IrNode) {
        // Store symbol definition count + indices so labels survive binary serialization.
        let n_defs = node.sym_defs.len().min(u8::MAX as usize) as u8;
        out.push(n_defs);
        for &sym_id in node.sym_defs.iter().take(n_defs as usize) {
            out.extend_from_slice(&sym_id.to_le_bytes());
        }

        match &node.op {
            IrOp::Enter { max_frame } => {
                out.push(1);
                out.extend_from_slice(&max_frame.to_le_bytes());
            }
            IrOp::Leave { pop_sz } => {
                out.push(2);
                out.extend_from_slice(&pop_sz.to_le_bytes());
            }
            IrOp::Ret => {
                out.push(3);
            }
            IrOp::FixEsp { delta } => {
                out.push(4);
                out.extend_from_slice(&delta.to_le_bytes());
            }
            IrOp::Call { symbol, .. } => {
                out.push(5);
                self.encode_sym(out, symbol);
            }
            IrOp::CallReg { reg } => {
                out.push(6);
                out.push(*reg as u8);
            }
            IrOp::Jump { symbol } => {
                out.push(7);
                self.encode_sym(out, symbol);
            }
            IrOp::JumpC {
                reg,
                jump_if_true,
                symbol,
            } => {
                out.push(8);
                out.push(*reg as u8);
                out.push(u8::from(*jump_if_true));
                self.encode_sym(out, symbol);
            }
            IrOp::JumpOrNonZero { reg, symbol } => {
                out.push(9);
                out.push(*reg as u8);
                self.encode_sym(out, symbol);
            }
            IrOp::JumpGe { lhs, rhs, symbol } => {
                out.push(10);
                out.push(*lhs as u8);
                out.push(*rhs as u8);
                self.encode_sym(out, symbol);
            }
            IrOp::Jcc { cond, symbol } => {
                out.push(11);
                out.push(*cond as u8);
                self.encode_sym(out, symbol);
            }
            IrOp::Cmp { lhs, rhs } => {
                out.push(12);
                self.encode_operand(out, lhs);
                self.encode_operand(out, rhs);
            }
            IrOp::SetEax { cond } => {
                out.push(13);
                out.push(*cond as u8);
            }
            IrOp::PushReg { reg, off } => {
                out.push(14);
                out.push(*reg as u8);
                out.extend_from_slice(&off.to_le_bytes());
            }
            IrOp::PopReg { reg, off } => {
                out.push(15);
                out.push(*reg as u8);
                out.extend_from_slice(&off.to_le_bytes());
            }
            IrOp::Move { dst, src } => {
                out.push(16);
                self.encode_operand(out, dst);
                self.encode_operand(out, src);
            }
            IrOp::SwapReg { r1, r2 } => {
                out.push(17);
                out.push(*r1 as u8);
                out.push(*r2 as u8);
            }
            IrOp::LeaLocal { reg, disp } => {
                out.push(18);
                out.push(*reg as u8);
                out.extend_from_slice(&disp.to_le_bytes());
            }
            IrOp::LeaArg { reg, disp } => {
                out.push(19);
                out.push(*reg as u8);
                out.extend_from_slice(&disp.to_le_bytes());
            }
            IrOp::Neg { reg } => {
                out.push(20);
                out.push(*reg as u8);
            }
            IrOp::PowTwo { reg } => {
                out.push(21);
                out.push(*reg as u8);
            }
            IrOp::Abs { reg } => {
                out.push(22);
                out.push(*reg as u8);
            }
            IrOp::Sgn { reg } => {
                out.push(23);
                out.push(*reg as u8);
            }
            IrOp::BinOp { op, dst, src } => {
                out.push(24);
                out.push(*op as u8);
                self.encode_operand(out, dst);
                self.encode_operand(out, src);
            }
            IrOp::Div => {
                out.push(25);
            }
            IrOp::Mod { dst, divisor } => {
                out.push(26);
                out.push(*dst as u8);
                out.push(*divisor as u8);
            }
            IrOp::Shift { op, reg, count } => {
                out.push(27);
                out.push(*op as u8);
                out.push(*reg as u8);
                match count {
                    ShiftCount::Imm(v) => {
                        out.push(0);
                        out.push(*v);
                    }
                    ShiftCount::Cl => {
                        out.push(1);
                    }
                }
            }
            IrOp::CastFloatToInt { reg } => {
                out.push(28);
                out.push(*reg as u8);
            }
            IrOp::CastIntToFloat { reg } => {
                out.push(29);
                out.push(*reg as u8);
            }
            IrOp::LoadFloat { reg } => {
                out.push(30);
                out.push(*reg as u8);
            }
            IrOp::StoreFloat { reg } => {
                out.push(31);
                out.push(*reg as u8);
            }
            IrOp::FpUnOp { op } => {
                out.push(32);
                out.push(*op as u8);
            }
            IrOp::FpBinOp { op } => {
                out.push(33);
                out.push(*op as u8);
            }
            IrOp::FSetEax { cond } => {
                out.push(34);
                out.push(*cond as u8);
            }
            IrOp::FSgn => {
                out.push(35);
            }
        }
    }
}

/// Encodes the full IR stream (with header + local/foreign symbol tables) into a compact binary.
pub fn encode_ir(ir: &[IrNode], module: &BBModule) -> Vec<u8> {
    let foreign_syms = module.foreign_symbols_sorted();
    let enc = SymEncoder::new(module, &foreign_syms);

    let mut out = Vec::with_capacity(module.code.len());
    out.extend_from_slice(MAGIC_IR);
    out.extend_from_slice(&VERSION_IR.to_le_bytes());

    // Local symbol table
    out.extend_from_slice(&(module.syms.len() as u32).to_le_bytes());
    for s in &module.syms {
        out.extend_from_slice(s.name.as_bytes());
        out.push(0);
        out.extend_from_slice(&s.rva.to_le_bytes());
    }

    // Foreign symbol table
    out.extend_from_slice(&(foreign_syms.len() as u32).to_le_bytes());
    for s in &foreign_syms {
        out.extend_from_slice(s.as_bytes());
        out.push(0);
    }

    // IR node stream
    out.extend_from_slice(&(ir.len() as u32).to_le_bytes());
    for node in ir {
        enc.encode_node(&mut out, node);
    }
    out
}

/// Extracts data-section bytes (from `code_end` onward), dropping deduplicated string symbols.
pub fn pack_data_section(
    module: &BBModule,
    code_end: u32,
    ignored_syms: &HashSet<usize>,
) -> Vec<u8> {
    let mut data = Vec::new();
    let syms = &module.syms;
    for i in 0..syms.len() {
        let start = syms[i].rva;
        if start < code_end || ignored_syms.contains(&i) {
            continue;
        }
        let end = if i + 1 < syms.len() {
            syms[i + 1].rva as usize
        } else {
            module.code.len()
        };
        let start_us = start as usize;
        if end > start_us && end <= module.code.len() {
            data.extend_from_slice(&module.code[start_us..end]);
        }
    }
    data
}

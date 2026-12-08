use std::collections::{BTreeMap, HashMap};

use iced_x86::{
    ConstantOffsets, Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, Mnemonic,
    OpKind, Register,
};

use crate::ir::{
    IrBinOp, IrCond, IrFpBinOp, IrFpUnOp, IrNode, IrOp, IrOperand, IrReg, IrShiftOp, ShiftCount,
};
use crate::module::{BBModule, TypedRelocation};

#[derive(Debug, Clone)]
pub struct DecodedInstr {
    pub offset: u32,
    pub instr: Instruction,
    pub const_offsets: ConstantOffsets,
}

#[derive(Debug, Clone)]
pub struct UnhandledInstr {
    pub offset: u32,
    pub text: String,
    pub has_reloc: bool,
}

#[derive(Debug, Clone)]
pub struct LiftResult {
    pub code_end: u32,
    pub decoded_count: usize,
    pub ir: Vec<IrNode>,
    pub unhandled: Vec<UnhandledInstr>,
    pub missed_relocs: usize,
}

#[inline]
fn reg_to_ir(r: Register) -> Option<IrReg> {
    match r {
        Register::EAX => Some(IrReg::Eax),
        Register::EBX => Some(IrReg::Ebx),
        Register::ECX => Some(IrReg::Ecx),
        Register::EDX => Some(IrReg::Edx),
        Register::EDI => Some(IrReg::Edi),
        Register::ESI => Some(IrReg::Esi),
        _ => None,
    }
}

#[inline]
fn is_imm_kind(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
    )
}

#[inline]
fn imm_u32(instr: &Instruction, op: u32) -> Option<u32> {
    match instr.op_kind(op) {
        OpKind::Immediate8 => Some(instr.immediate8() as u32),
        OpKind::Immediate16 => Some(instr.immediate16() as u32),
        OpKind::Immediate32 => Some(instr.immediate32()),
        OpKind::Immediate8to16 => Some((instr.immediate8to16() as i32) as u32),
        OpKind::Immediate8to32 => Some(instr.immediate8to32() as u32),
        OpKind::Immediate8to64 => Some(instr.immediate8to64() as u32),
        _ => None,
    }
}

#[inline]
fn imm_i32(instr: &Instruction, op: u32) -> Option<i32> {
    imm_u32(instr, op).map(|v| v as i32)
}

#[inline]
fn jcc_cond(m: Mnemonic) -> Option<IrCond> {
    match m {
        Mnemonic::Je => Some(IrCond::Eq),
        Mnemonic::Jne => Some(IrCond::Ne),
        Mnemonic::Jl => Some(IrCond::Lt),
        Mnemonic::Jg => Some(IrCond::Gt),
        Mnemonic::Jle => Some(IrCond::Le),
        Mnemonic::Jge => Some(IrCond::Ge),
        _ => None,
    }
}

#[inline]
fn setcc_int_cond(m: Mnemonic) -> Option<IrCond> {
    match m {
        Mnemonic::Sete => Some(IrCond::Eq),
        Mnemonic::Setne => Some(IrCond::Ne),
        Mnemonic::Setl => Some(IrCond::Lt),
        Mnemonic::Setg => Some(IrCond::Gt),
        Mnemonic::Setle => Some(IrCond::Le),
        Mnemonic::Setge => Some(IrCond::Ge),
        _ => None,
    }
}

#[inline]
fn setcc_fp_cond(m: Mnemonic) -> Option<IrCond> {
    match m {
        Mnemonic::Sete => Some(IrCond::Eq),
        Mnemonic::Setne => Some(IrCond::Ne),
        Mnemonic::Setb => Some(IrCond::Lt),
        Mnemonic::Seta => Some(IrCond::Gt),
        Mnemonic::Setbe => Some(IrCond::Le),
        Mnemonic::Setae => Some(IrCond::Ge),
        _ => None,
    }
}

#[inline]
fn format_instr(formatter: &mut IntelFormatter, instr: &Instruction) -> String {
    let mut s = String::new();
    formatter.format(instr, &mut s);
    s
}

/// Maps relocations falling inside `[start, end)` to memory-displacement or immediate slots.
struct InstrRelocs<'a> {
    slice: &'a [TypedRelocation],
    disp: Option<&'a TypedRelocation>,
    imm: Option<&'a TypedRelocation>,
}

impl<'a> InstrRelocs<'a> {
    fn from_slice(di: &DecodedInstr, slice: &'a [TypedRelocation]) -> Self {
        let mut disp = None;
        let mut imm = None;
        let off = di.offset;
        let co = &di.const_offsets;

        if slice.len() == 1 {
            let r = &slice[0];
            if co.has_displacement() && r.rva == off + co.displacement_offset() as u32 {
                disp = Some(r);
            } else if co.has_immediate() && r.rva == off + co.immediate_offset() as u32 {
                imm = Some(r);
            } else if co.has_displacement() && !co.has_immediate() {
                disp = Some(r);
            } else {
                imm = Some(r);
            }
        } else if slice.len() >= 2 {
            for r in slice {
                if co.has_displacement() && r.rva == off + co.displacement_offset() as u32 {
                    disp = Some(r);
                } else if co.has_immediate() && r.rva == off + co.immediate_offset() as u32 {
                    imm = Some(r);
                }
            }
        }
        Self { slice, disp, imm }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.slice.is_empty()
    }

    #[inline]
    fn single(&self) -> Option<&'a TypedRelocation> {
        if self.slice.len() == 1 {
            Some(&self.slice[0])
        } else {
            None
        }
    }
}

fn relocs_in_range<'a>(
    relocs: &'a [TypedRelocation],
    start: u32,
    end: u32,
) -> &'a [TypedRelocation] {
    let lo = relocs.partition_point(|r| r.rva < start);
    let hi = relocs[lo..].partition_point(|r| r.rva < end) + lo;
    &relocs[lo..hi]
}

fn lift_mem_operand(instr: &Instruction, disp_reloc: Option<&TypedRelocation>) -> Option<IrOperand> {
    if instr.memory_index() != Register::None {
        return None;
    }
    let base = instr.memory_base();
    let disp = instr.memory_displacement32() as i32;
    if base == Register::None {
        let r = disp_reloc?;
        return Some(IrOperand::GlobalDeref(r.symbol_name.clone()));
    }
    if disp_reloc.is_some() {
        return None;
    }
    if base == Register::EBP {
        // Blitz3D stores locals at [ebp - off] and params at [ebp + off].
        return Some(IrOperand::Local(-disp));
    }
    if base == Register::ESP {
        return Some(IrOperand::Arg(disp));
    }
    if disp == 0 {
        return reg_to_ir(base).map(IrOperand::RegPtr);
    }
    None
}

fn lift_operand(
    instr: &Instruction,
    op_idx: u32,
    relocs: &InstrRelocs<'_>,
) -> Option<(IrOperand, usize)> {
    match instr.op_kind(op_idx) {
        OpKind::Register => {
            let r = reg_to_ir(instr.op_register(op_idx))?;
            Some((IrOperand::Reg(r), 0))
        }
        OpKind::Memory => {
            let op = lift_mem_operand(instr, relocs.disp)?;
            let used = usize::from(relocs.disp.is_some());
            Some((op, used))
        }
        k if is_imm_kind(k) => {
            if let Some(r) = relocs.imm {
                Some((IrOperand::Global(r.symbol_name.clone()), 1))
            } else {
                let v = imm_u32(instr, op_idx)?;
                Some((IrOperand::Const(v), 0))
            }
        }
        _ => None,
    }
}

/// Disassembles the Blitz3D code blob and lifts all recognized x86 sequences to IR.
pub fn lift_module(module: &BBModule) -> LiftResult {
    let code = &module.code;

    // Build offset -> symbol indices lookup for O(1) label checks.
    let mut syms_at: HashMap<u32, Vec<u32>> = HashMap::with_capacity(module.syms.len());
    for (idx, sym) in module.syms.iter().enumerate() {
        syms_at.entry(sym.rva).or_default().push(idx as u32);
    }
    let sym_rva = module.symbol_rva_map();

    // Disassemble contiguous code region from offset 0 until the data section (`0x00` byte
    // at an instruction boundary, or invalid instruction).
    let mut ins: Vec<DecodedInstr> = Vec::with_capacity(code.len() / 4);
    let mut decoder = Decoder::with_ip(32, code, 0, DecoderOptions::NONE);
    let mut code_end = code.len() as u32;
    while decoder.can_decode() {
        let offset = decoder.ip() as u32;
        if code[offset as usize] == 0 {
            code_end = offset;
            break;
        }
        let instr = decoder.decode();
        if instr.is_invalid() {
            code_end = offset;
            break;
        }
        let const_offsets = decoder.get_constant_offsets(&instr);
        ins.push(DecodedInstr {
            offset,
            instr,
            const_offsets,
        });
    }

    let decoded_count = ins.len();
    let mut ir: Vec<IrNode> = Vec::with_capacity(decoded_count);
    let mut unhandled: Vec<UnhandledInstr> = Vec::new();
    let mut missed_relocs = 0usize;
    let mut formatter = IntelFormatter::new();
    let relocs = &module.relocs;

    let has_label_at = |off: u32| -> bool { syms_at.contains_key(&off) };

    let mut i = 0usize;
    while i < ins.len() {
        let d1 = &ins[i];
        let i1 = &d1.instr;
        let offset = d1.offset;
        let len1 = i1.len() as u32;

        // Skip alignment NOPs (but preserve labels if any exist on a NOP!).
        if i1.mnemonic() == Mnemonic::Nop && !has_label_at(offset) {
            i += 1;
            continue;
        }

        let sym_defs = syms_at.get(&offset).cloned().unwrap_or_default();
        let r1_slice = relocs_in_range(relocs, offset, offset + len1);
        let r1 = InstrRelocs::from_slice(d1, r1_slice);

        // ------------------------------------------------------------------
        // 1. Function Enter prologue:
        //    push ebx; push esi; push edi; push ebp; mov ebp, esp; [sub esp, imm]
        // ------------------------------------------------------------------
        if i + 4 < ins.len()
            && offset % 16 == 0
            && (offset as usize) + 6 <= code.len()
            && code[offset as usize..offset as usize + 6] == [0x53, 0x56, 0x57, 0x55, 0x89, 0xE5]
            && r1.is_empty()
        {
            let mut max_frame = 0i32;
            let mut consumed = 5usize;
            if i + 5 < ins.len() && !has_label_at(ins[i + 5].offset) {
                let i6 = &ins[i + 5].instr;
                if i6.mnemonic() == Mnemonic::Sub
                    && i6.op0_kind() == OpKind::Register
                    && i6.op0_register() == Register::ESP
                    && is_imm_kind(i6.op1_kind())
                    && let Some(imm) = imm_i32(i6, 1)
                {
                    max_frame = imm;
                    consumed = 6;
                }
            }
            let span_end = ins[i + consumed - 1].offset + ins[i + consumed - 1].instr.len() as u32;
            if !relocs_in_range(relocs, offset, span_end).is_empty() {
                missed_relocs += relocs_in_range(relocs, offset, span_end).len();
            }
            ir.push(IrNode {
                op: IrOp::Enter { max_frame },
                sym_defs,
                offset,
            });
            i += consumed;
            continue;
        }

        // ------------------------------------------------------------------
        // 2. Function Leave epilogue:
        //    mov esp, ebp; pop ebp; pop edi; pop esi; pop ebx; ret imm16
        // ------------------------------------------------------------------
        if i + 5 < ins.len()
            && (offset as usize) + 7 <= code.len()
            && code[offset as usize..offset as usize + 7]
                == [0x89, 0xEC, 0x5D, 0x5F, 0x5E, 0x5B, 0xC2]
            && r1.is_empty()
        {
            let pop_sz = ins[i + 5].instr.immediate16();
            ir.push(IrNode {
                op: IrOp::Leave { pop_sz },
                sym_defs,
                offset,
            });
            i += 6;
            continue;
        }

        // ------------------------------------------------------------------
        // 3. FPU IR_FSGN (10 instructions):
        //    fldz; fucompp; fnstsw ax; sahf; je SGNZERO; fld1; jbe SGNEND;
        //    fchs; jmp SGNEND; SGNZERO: fldz
        // ------------------------------------------------------------------
        if i + 9 < ins.len()
            && i1.mnemonic() == Mnemonic::Fldz
            && ins[i + 1].instr.mnemonic() == Mnemonic::Fucompp
            && ins[i + 2].instr.mnemonic() == Mnemonic::Fnstsw
            && ins[i + 2].instr.op0_register() == Register::AX
            && ins[i + 3].instr.mnemonic() == Mnemonic::Sahf
            && ins[i + 4].instr.mnemonic() == Mnemonic::Je
            && ins[i + 5].instr.mnemonic() == Mnemonic::Fld1
            && ins[i + 6].instr.mnemonic() == Mnemonic::Jbe
            && ins[i + 7].instr.mnemonic() == Mnemonic::Fchs
            && ins[i + 8].instr.mnemonic() == Mnemonic::Jmp
            && ins[i + 9].instr.mnemonic() == Mnemonic::Fldz
        {
            ir.push(IrNode {
                op: IrOp::FSgn,
                sym_defs,
                offset,
            });
            i += 10;
            continue;
        }

        // ------------------------------------------------------------------
        // 4. FPU relop (5 instructions):
        //    fucompp; fnstsw ax; sahf; setcc al; movzx eax, al
        // ------------------------------------------------------------------
        if i + 4 < ins.len()
            && i1.mnemonic() == Mnemonic::Fucompp
            && ins[i + 1].instr.mnemonic() == Mnemonic::Fnstsw
            && ins[i + 1].instr.op0_register() == Register::AX
            && ins[i + 2].instr.mnemonic() == Mnemonic::Sahf
            && ins[i + 3].instr.op0_kind() == OpKind::Register
            && ins[i + 3].instr.op0_register() == Register::AL
            && let Some(cond) = setcc_fp_cond(ins[i + 3].instr.mnemonic())
            && ins[i + 4].instr.mnemonic() == Mnemonic::Movzx
            && ins[i + 4].instr.op0_register() == Register::EAX
            && ins[i + 4].instr.op1_register() == Register::AL
        {
            ir.push(IrNode {
                op: IrOp::FSetEax { cond },
                sym_defs,
                offset,
            });
            i += 5;
            continue;
        }

        // ------------------------------------------------------------------
        // 5. Integer IR_SGN (5-instr newer / 6-instr older):
        //    Newer: cdq; cmp eax, 1; sbb edx, 1; adc edx, 1; mov eax, edx
        //    Older: mov eax, r; cdq; cmp eax, 1; sbb edx, 1; adc edx, 1; mov r, edx
        // ------------------------------------------------------------------
        if i + 4 < ins.len()
            && i1.mnemonic() == Mnemonic::Cdq
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Cmp
            && ins[i + 1].instr.op0_register() == Register::EAX
            && imm_i32(&ins[i + 1].instr, 1) == Some(1)
            && ins[i + 2].instr.mnemonic() == Mnemonic::Sbb
            && ins[i + 2].instr.op0_register() == Register::EDX
            && imm_i32(&ins[i + 2].instr, 1) == Some(1)
            && ins[i + 3].instr.mnemonic() == Mnemonic::Adc
            && ins[i + 3].instr.op0_register() == Register::EDX
            && imm_i32(&ins[i + 3].instr, 1) == Some(1)
            && ins[i + 4].instr.mnemonic() == Mnemonic::Mov
            && ins[i + 4].instr.op0_register() == Register::EAX
            && ins[i + 4].instr.op1_register() == Register::EDX
        {
            ir.push(IrNode {
                op: IrOp::Sgn { reg: IrReg::Eax },
                sym_defs,
                offset,
            });
            i += 5;
            continue;
        }
        if i + 5 < ins.len()
            && i1.mnemonic() == Mnemonic::Mov
            && i1.op0_kind() == OpKind::Register
            && i1.op0_register() == Register::EAX
            && i1.op1_kind() == OpKind::Register
            && let Some(reg) = reg_to_ir(i1.op1_register())
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Cdq
            && ins[i + 2].instr.mnemonic() == Mnemonic::Cmp
            && ins[i + 2].instr.op0_register() == Register::EAX
            && imm_i32(&ins[i + 2].instr, 1) == Some(1)
            && ins[i + 3].instr.mnemonic() == Mnemonic::Sbb
            && ins[i + 3].instr.op0_register() == Register::EDX
            && imm_i32(&ins[i + 3].instr, 1) == Some(1)
            && ins[i + 4].instr.mnemonic() == Mnemonic::Adc
            && ins[i + 4].instr.op0_register() == Register::EDX
            && imm_i32(&ins[i + 4].instr, 1) == Some(1)
            && ins[i + 5].instr.mnemonic() == Mnemonic::Mov
            && ins[i + 5].instr.op0_register() == i1.op1_register()
            && ins[i + 5].instr.op1_register() == Register::EDX
        {
            ir.push(IrNode {
                op: IrOp::Sgn { reg },
                sym_defs,
                offset,
            });
            i += 6;
            continue;
        }

        // ------------------------------------------------------------------
        // 6. Integer IR_ABS (3-instr newer, 4-instr older, 5-instr oldest):
        //    Newer:  cdq; xor eax, edx; sub eax, edx
        //    Older:  mov eax, r; cdq; xor r, edx; sub r, edx
        //    Oldest: mov ebx, r; shr ebx, 31; cmp ebx, 0; je ABSJMPSYM; neg r
        // ------------------------------------------------------------------
        if i + 2 < ins.len()
            && i1.mnemonic() == Mnemonic::Cdq
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Xor
            && ins[i + 1].instr.op0_register() == Register::EAX
            && ins[i + 1].instr.op1_register() == Register::EDX
            && ins[i + 2].instr.mnemonic() == Mnemonic::Sub
            && ins[i + 2].instr.op0_register() == Register::EAX
            && ins[i + 2].instr.op1_register() == Register::EDX
        {
            ir.push(IrNode {
                op: IrOp::Abs { reg: IrReg::Eax },
                sym_defs,
                offset,
            });
            i += 3;
            continue;
        }
        if i + 3 < ins.len()
            && i1.mnemonic() == Mnemonic::Mov
            && i1.op0_kind() == OpKind::Register
            && i1.op0_register() == Register::EAX
            && i1.op1_kind() == OpKind::Register
            && let Some(reg) = reg_to_ir(i1.op1_register())
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Cdq
            && ins[i + 2].instr.mnemonic() == Mnemonic::Xor
            && ins[i + 2].instr.op0_register() == i1.op1_register()
            && ins[i + 2].instr.op1_register() == Register::EDX
            && ins[i + 3].instr.mnemonic() == Mnemonic::Sub
            && ins[i + 3].instr.op0_register() == i1.op1_register()
            && ins[i + 3].instr.op1_register() == Register::EDX
        {
            ir.push(IrNode {
                op: IrOp::Abs { reg },
                sym_defs,
                offset,
            });
            i += 4;
            continue;
        }
        if i + 4 < ins.len()
            && i1.mnemonic() == Mnemonic::Mov
            && i1.op0_kind() == OpKind::Register
            && i1.op0_register() == Register::EBX
            && i1.op1_kind() == OpKind::Register
            && let Some(reg) = reg_to_ir(i1.op1_register())
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Shr
            && ins[i + 1].instr.op0_register() == Register::EBX
            && imm_u32(&ins[i + 1].instr, 1) == Some(31)
            && ins[i + 2].instr.mnemonic() == Mnemonic::Cmp
            && ins[i + 2].instr.op0_register() == Register::EBX
            && imm_i32(&ins[i + 2].instr, 1) == Some(0)
            && ins[i + 3].instr.mnemonic() == Mnemonic::Je
            && ins[i + 4].instr.mnemonic() == Mnemonic::Neg
            && ins[i + 4].instr.op0_register() == i1.op1_register()
        {
            ir.push(IrNode {
                op: IrOp::Abs { reg },
                sym_defs,
                offset,
            });
            i += 5;
            continue;
        }

        // ------------------------------------------------------------------
        // 7. Integer IR_MOD and IR_DIV:
        //    Newer MOD: cdq; idiv ecx; mov eax, edx
        //    Older MOD: mov ecx, r; cdq; idiv ecx; mov dst, edx
        //    DIV:       cdq; idiv ecx
        // ------------------------------------------------------------------
        if i + 2 < ins.len()
            && i1.mnemonic() == Mnemonic::Cdq
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Idiv
            && ins[i + 1].instr.op0_register() == Register::ECX
            && !has_label_at(ins[i + 2].offset)
            && ins[i + 2].instr.mnemonic() == Mnemonic::Mov
            && ins[i + 2].instr.op0_kind() == OpKind::Register
            && ins[i + 2].instr.op0_register() == Register::EAX
            && ins[i + 2].instr.op1_kind() == OpKind::Register
            && ins[i + 2].instr.op1_register() == Register::EDX
        {
            ir.push(IrNode {
                op: IrOp::Mod {
                    dst: IrReg::Eax,
                    divisor: IrReg::Ecx,
                },
                sym_defs,
                offset,
            });
            i += 3;
            continue;
        }
        if i + 3 < ins.len()
            && i1.mnemonic() == Mnemonic::Mov
            && i1.op0_kind() == OpKind::Register
            && i1.op0_register() == Register::ECX
            && i1.op1_kind() == OpKind::Register
            && let Some(divisor) = reg_to_ir(i1.op1_register())
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Cdq
            && !has_label_at(ins[i + 2].offset)
            && ins[i + 2].instr.mnemonic() == Mnemonic::Idiv
            && ins[i + 2].instr.op0_register() == Register::ECX
            && !has_label_at(ins[i + 3].offset)
            && ins[i + 3].instr.mnemonic() == Mnemonic::Mov
            && ins[i + 3].instr.op0_kind() == OpKind::Register
            && let Some(dst) = reg_to_ir(ins[i + 3].instr.op0_register())
            && ins[i + 3].instr.op1_kind() == OpKind::Register
            && ins[i + 3].instr.op1_register() == Register::EDX
        {
            ir.push(IrNode {
                op: IrOp::Mod { dst, divisor },
                sym_defs,
                offset,
            });
            i += 4;
            continue;
        }
        if i + 1 < ins.len()
            && i1.mnemonic() == Mnemonic::Cdq
            && !has_label_at(ins[i + 1].offset)
            && ins[i + 1].instr.mnemonic() == Mnemonic::Idiv
            && ins[i + 1].instr.op0_register() == Register::ECX
        {
            ir.push(IrNode {
                op: IrOp::Div,
                sym_defs,
                offset,
            });
            i += 2;
            continue;
        }

        // ------------------------------------------------------------------
        // 8. Float <-> Register transfer via stack (3 instructions):
        //    push reg; fistp/fild/fld/fstp [esp]; pop reg
        // ------------------------------------------------------------------
        if i + 2 < ins.len()
            && i1.mnemonic() == Mnemonic::Push
            && i1.op0_kind() == OpKind::Register
            && !has_label_at(ins[i + 1].offset)
            && !has_label_at(ins[i + 2].offset)
            && ins[i + 2].instr.mnemonic() == Mnemonic::Pop
            && ins[i + 2].instr.op0_kind() == OpKind::Register
            && i1.op0_register() == ins[i + 2].instr.op0_register()
            && let Some(reg) = reg_to_ir(i1.op0_register())
        {
            let op = match ins[i + 1].instr.mnemonic() {
                Mnemonic::Fistp => Some(IrOp::CastFloatToInt { reg }),
                Mnemonic::Fild => Some(IrOp::CastIntToFloat { reg }),
                Mnemonic::Fld => Some(IrOp::LoadFloat { reg }),
                Mnemonic::Fstp => Some(IrOp::StoreFloat { reg }),
                _ => None,
            };
            if let Some(op) = op {
                ir.push(IrNode {
                    op,
                    sym_defs,
                    offset,
                });
                i += 3;
                continue;
            }
        }

        // ------------------------------------------------------------------
        // 9. Two-instruction control-flow & relop idioms:
        //    - and reg, reg; jnz/jz sym     -> JumpC
        //    - or  reg, reg; jnz    sym     -> JumpOrNonZero (IR_LOR short-circuit)
        //    - cmp r1, r2;   jae    sym     -> JumpGe (array bounds check)
        //    - setcc al;     movzx eax, al  -> SetEax
        // ------------------------------------------------------------------
        if i + 1 < ins.len() && !has_label_at(ins[i + 1].offset) {
            let d2 = &ins[i + 1];
            let i2 = &d2.instr;
            let r2_slice = relocs_in_range(relocs, d2.offset, d2.offset + i2.len() as u32);
            let r2 = InstrRelocs::from_slice(d2, r2_slice);

            if i1.mnemonic() == Mnemonic::And
                && i1.op0_kind() == OpKind::Register
                && i1.op1_kind() == OpKind::Register
                && i1.op0_register() == i1.op1_register()
                && let Some(reg) = reg_to_ir(i1.op0_register())
                && matches!(i2.mnemonic(), Mnemonic::Jne | Mnemonic::Je)
                && let Some(rel) = r2.single()
                && r1.is_empty()
            {
                ir.push(IrNode {
                    op: IrOp::JumpC {
                        reg,
                        jump_if_true: i2.mnemonic() == Mnemonic::Jne,
                        symbol: rel.symbol_name.clone(),
                    },
                    sym_defs,
                    offset,
                });
                i += 2;
                continue;
            }

            if i1.mnemonic() == Mnemonic::Or
                && i1.op0_kind() == OpKind::Register
                && i1.op1_kind() == OpKind::Register
                && i1.op0_register() == i1.op1_register()
                && let Some(reg) = reg_to_ir(i1.op0_register())
                && i2.mnemonic() == Mnemonic::Jne
                && let Some(rel) = r2.single()
                && r1.is_empty()
            {
                ir.push(IrNode {
                    op: IrOp::JumpOrNonZero {
                        reg,
                        symbol: rel.symbol_name.clone(),
                    },
                    sym_defs,
                    offset,
                });
                i += 2;
                continue;
            }

            if i1.mnemonic() == Mnemonic::Cmp
                && i1.op0_kind() == OpKind::Register
                && i1.op1_kind() == OpKind::Register
                && i2.mnemonic() == Mnemonic::Jae
                && let Some(lhs) = reg_to_ir(i1.op0_register())
                && let Some(rhs) = reg_to_ir(i1.op1_register())
                && let Some(rel) = r2.single()
                && r1.is_empty()
            {
                ir.push(IrNode {
                    op: IrOp::JumpGe {
                        lhs,
                        rhs,
                        symbol: rel.symbol_name.clone(),
                    },
                    sym_defs,
                    offset,
                });
                i += 2;
                continue;
            }

            if i1.op0_kind() == OpKind::Register
                && i1.op0_register() == Register::AL
                && let Some(cond) = setcc_int_cond(i1.mnemonic())
                && i2.mnemonic() == Mnemonic::Movzx
                && i2.op0_kind() == OpKind::Register
                && i2.op0_register() == Register::EAX
                && i2.op1_kind() == OpKind::Register
                && i2.op1_register() == Register::AL
                && r1.is_empty()
                && r2.is_empty()
            {
                ir.push(IrNode {
                    op: IrOp::SetEax { cond },
                    sym_defs,
                    offset,
                });
                i += 2;
                continue;
            }
        }

        // ------------------------------------------------------------------
        // 10. Single-instruction patterns
        // ------------------------------------------------------------------
        let single_op: Option<(IrOp, usize)> = match i1.mnemonic() {
            // IR_RET (near return without immediate)
            Mnemonic::Ret if i1.op_count() == 0 && r1.is_empty() => Some((IrOp::Ret, 0)),

            // LEA reg, [ebp+disp] / [esp+disp]
            Mnemonic::Lea
                if i1.op0_kind() == OpKind::Register
                    && i1.op1_kind() == OpKind::Memory
                    && i1.memory_index() == Register::None
                    && r1.is_empty() =>
            {
                reg_to_ir(i1.op0_register()).and_then(|reg| {
                    let disp = i1.memory_displacement32() as i32;
                    match i1.memory_base() {
                        Register::EBP => Some((IrOp::LeaLocal { reg, disp: -disp }, 0)),
                        Register::ESP => Some((IrOp::LeaArg { reg, disp }, 0)),
                        _ => None,
                    }
                })
            }

            // MOV (PushReg, PopReg, generic Move)
            Mnemonic::Mov => {
                // Check PushReg (`mov [ebp-off], reg`, disp <= 0) and PopReg (`mov reg, [ebp-off]`, disp <= 0)
                // to preserve register-spill semantics from `tile.cpp`.
                if i1.op0_kind() == OpKind::Memory
                    && i1.op1_kind() == OpKind::Register
                    && i1.memory_base() == Register::EBP
                    && i1.memory_index() == Register::None
                    && (i1.memory_displacement32() as i32) <= 0
                    && r1.is_empty()
                {
                    let disp = -(i1.memory_displacement32() as i32);
                    reg_to_ir(i1.op1_register()).map(|reg| (IrOp::PushReg { reg, off: disp }, 0))
                } else if i1.op0_kind() == OpKind::Register
                    && i1.op1_kind() == OpKind::Memory
                    && i1.memory_base() == Register::EBP
                    && i1.memory_index() == Register::None
                    && (i1.memory_displacement32() as i32) <= 0
                    && r1.is_empty()
                {
                    let disp = -(i1.memory_displacement32() as i32);
                    reg_to_ir(i1.op0_register()).map(|reg| (IrOp::PopReg { reg, off: disp }, 0))
                } else if let Some((dst, u0)) = lift_operand(i1, 0, &r1)
                    && let Some((src, u1)) = lift_operand(i1, 1, &r1)
                {
                    Some((IrOp::Move { dst, src }, u0 + u1))
                } else {
                    None
                }
            }

            // XCHG reg, reg
            Mnemonic::Xchg
                if i1.op0_kind() == OpKind::Register
                    && i1.op1_kind() == OpKind::Register
                    && r1.is_empty() =>
            {
                reg_to_ir(i1.op0_register()).and_then(|r1_reg| {
                    reg_to_ir(i1.op1_register())
                        .map(|r2_reg| (IrOp::SwapReg { r1: r1_reg, r2: r2_reg }, 0))
                })
            }

            // ADD / SUB esp, imm -> FixEsp; otherwise BinOp (handles both reg and fused mem dst!)
            Mnemonic::Add | Mnemonic::Sub
                if i1.op0_kind() == OpKind::Register
                    && i1.op0_register() == Register::ESP
                    && is_imm_kind(i1.op1_kind())
                    && r1.is_empty() =>
            {
                imm_i32(i1, 1).map(|imm| {
                    let delta = if i1.mnemonic() == Mnemonic::Sub {
                        -imm
                    } else {
                        imm
                    };
                    (IrOp::FixEsp { delta }, 0)
                })
            }

            Mnemonic::Add | Mnemonic::Sub | Mnemonic::And | Mnemonic::Or | Mnemonic::Xor => {
                let op = match i1.mnemonic() {
                    Mnemonic::Add => IrBinOp::Add,
                    Mnemonic::Sub => IrBinOp::Sub,
                    Mnemonic::And => IrBinOp::And,
                    Mnemonic::Or => IrBinOp::Or,
                    Mnemonic::Xor => IrBinOp::Xor,
                    _ => unreachable!(),
                };
                if let Some((dst, u0)) = lift_operand(i1, 0, &r1)
                    && let Some((src, u1)) = lift_operand(i1, 1, &r1)
                {
                    Some((IrOp::BinOp { op, dst, src }, u0 + u1))
                } else {
                    None
                }
            }

            // IMUL: 2-op `imul r, r/m` (including `imul r, r` = PowTwo) and 3-op `imul r, r, imm`
            Mnemonic::Imul => {
                if i1.op_count() == 2
                    && i1.op0_kind() == OpKind::Register
                    && i1.op1_kind() == OpKind::Register
                    && i1.op0_register() == i1.op1_register()
                    && r1.is_empty()
                {
                    reg_to_ir(i1.op0_register()).map(|reg| (IrOp::PowTwo { reg }, 0))
                } else if i1.op_count() == 2 {
                    if let Some((dst, u0)) = lift_operand(i1, 0, &r1)
                        && let Some((src, u1)) = lift_operand(i1, 1, &r1)
                    {
                        Some((
                            IrOp::BinOp {
                                op: IrBinOp::Mul,
                                dst,
                                src,
                            },
                            u0 + u1,
                        ))
                    } else {
                        None
                    }
                } else if i1.op_count() == 3
                    && i1.op0_kind() == OpKind::Register
                    && i1.op1_kind() == OpKind::Register
                    && i1.op0_register() == i1.op1_register()
                {
                    if let Some(reg) = reg_to_ir(i1.op0_register())
                        && let Some((src, u2)) = lift_operand(i1, 2, &r1)
                    {
                        Some((
                            IrOp::BinOp {
                                op: IrBinOp::Mul,
                                dst: IrOperand::Reg(reg),
                                src,
                            },
                            u2,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }

            // NEG reg
            Mnemonic::Neg if i1.op0_kind() == OpKind::Register && r1.is_empty() => {
                reg_to_ir(i1.op0_register()).map(|reg| (IrOp::Neg { reg }, 0))
            }

            // Shifts: SHL / SHR / SAR reg, imm8 | cl
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar
                if i1.op0_kind() == OpKind::Register && r1.is_empty() =>
            {
                let op = match i1.mnemonic() {
                    Mnemonic::Shl => IrShiftOp::Shl,
                    Mnemonic::Shr => IrShiftOp::Shr,
                    Mnemonic::Sar => IrShiftOp::Sar,
                    _ => unreachable!(),
                };
                reg_to_ir(i1.op0_register()).and_then(|reg| {
                    let count = if i1.op1_kind() == OpKind::Register
                        && i1.op1_register() == Register::CL
                    {
                        Some(ShiftCount::Cl)
                    } else {
                        imm_u32(i1, 1).map(|v| ShiftCount::Imm(v as u8))
                    }?;
                    Some((IrOp::Shift { op, reg, count }, 0))
                })
            }

            // CMP lhs, rhs
            Mnemonic::Cmp => {
                if let Some((lhs, u0)) = lift_operand(i1, 0, &r1)
                    && let Some((rhs, u1)) = lift_operand(i1, 1, &r1)
                {
                    Some((IrOp::Cmp { lhs, rhs }, u0 + u1))
                } else {
                    None
                }
            }

            // CALL reg | sym
            Mnemonic::Call => {
                if i1.op0_kind() == OpKind::Register && r1.is_empty() {
                    reg_to_ir(i1.op0_register()).map(|reg| (IrOp::CallReg { reg }, 0))
                } else if let Some(rel) = r1.single() {
                    Some((
                        IrOp::Call {
                            symbol: rel.symbol_name.clone(),
                            foreign: rel.foreign,
                        },
                        1,
                    ))
                } else {
                    None
                }
            }

            // JMP sym (drop no-op jump to immediately next instruction if unlabeled!)
            Mnemonic::Jmp => {
                if let Some(rel) = r1.single() {
                    if !rel.foreign
                        && sym_defs.is_empty()
                        && sym_rva.get(rel.symbol_name.as_str()).copied() == Some(offset + len1)
                    {
                        i += 1;
                        continue;
                    }
                    Some((
                        IrOp::Jump {
                            symbol: rel.symbol_name.clone(),
                        },
                        1,
                    ))
                } else {
                    None
                }
            }

            // Conditional Jcc sym
            m if jcc_cond(m).is_some() => {
                let cond = jcc_cond(m).unwrap();
                r1.single().map(|rel| {
                    (
                        IrOp::Jcc {
                            cond,
                            symbol: rel.symbol_name.clone(),
                        },
                        1,
                    )
                })
            }

            // FPU unary & binary ops
            Mnemonic::Fchs if r1.is_empty() => Some((
                IrOp::FpUnOp {
                    op: IrFpUnOp::FNeg,
                },
                0,
            )),
            Mnemonic::Fabs if r1.is_empty() => Some((
                IrOp::FpUnOp {
                    op: IrFpUnOp::FAbs,
                },
                0,
            )),
            Mnemonic::Fmul if r1.is_empty() => Some((
                IrOp::FpUnOp {
                    op: IrFpUnOp::FPowTwo,
                },
                0,
            )),
            Mnemonic::Fmulp if r1.is_empty() => {
                // `fmulp st(0), st(0)` was old IR_FPOWTWO (commit 5390fe8); `fmulp st(1), st(0)` is IR_FMUL.
                if i1.op0_register() == Register::ST0 {
                    Some((
                        IrOp::FpUnOp {
                            op: IrFpUnOp::FPowTwo,
                        },
                        0,
                    ))
                } else {
                    Some((
                        IrOp::FpBinOp {
                            op: IrFpBinOp::FMul,
                        },
                        0,
                    ))
                }
            }
            Mnemonic::Faddp if r1.is_empty() => Some((
                IrOp::FpBinOp {
                    op: IrFpBinOp::FAdd,
                },
                0,
            )),
            Mnemonic::Fsubrp if r1.is_empty() => Some((
                IrOp::FpBinOp {
                    op: IrFpBinOp::FSubR,
                },
                0,
            )),
            Mnemonic::Fsubp if r1.is_empty() => Some((
                IrOp::FpBinOp {
                    op: IrFpBinOp::FSub,
                },
                0,
            )),
            Mnemonic::Fdivrp if r1.is_empty() => Some((
                IrOp::FpBinOp {
                    op: IrFpBinOp::FDivR,
                },
                0,
            )),
            Mnemonic::Fdivp if r1.is_empty() => Some((
                IrOp::FpBinOp {
                    op: IrFpBinOp::FDiv,
                },
                0,
            )),

            _ => None,
        };

        if let Some((op, used_relocs)) = single_op {
            if used_relocs != r1_slice.len() {
                missed_relocs += r1_slice.len().abs_diff(used_relocs);
            }
            ir.push(IrNode {
                op,
                sym_defs,
                offset,
            });
            i += 1;
            continue;
        }

        // Unhandled instruction
        unhandled.push(UnhandledInstr {
            offset,
            text: format_instr(&mut formatter, i1),
            has_reloc: !r1_slice.is_empty(),
        });
        i += 1;
    }

    LiftResult {
        code_end,
        decoded_count,
        ir,
        unhandled,
        missed_relocs,
    }
}

/// Summarizes unhandled instruction mnemonics/texts for quick diagnostics.
pub fn summarize_unhandled(unhandled: &[UnhandledInstr]) -> Vec<(String, usize)> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for u in unhandled {
        *counts.entry(u.text.clone()).or_default() += 1;
    }
    let mut items: Vec<(String, usize)> = counts.into_iter().collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::{Symbol, TypedRelocation};

    fn make_module(code: Vec<u8>, syms: Vec<Symbol>, relocs: Vec<TypedRelocation>) -> BBModule {
        BBModule {
            raw: Vec::new(),
            code,
            syms,
            relocs,
            rel_relocs_count: 0,
            abs_relocs_count: 0,
        }
    }

    #[test]
    fn lifts_arith_div_mod_abs_sgn_shift_ret() {
        // cdq; idiv ecx; mov eax, edx  -> Mod(Eax, Ecx)
        // cdq; idiv ecx                -> Div
        // cdq; xor eax, edx; sub eax, edx -> Abs(Eax)
        // cdq; cmp eax, 1; sbb edx, 1; adc edx, 1; mov eax, edx -> Sgn(Eax)
        // imul eax, eax                -> PowTwo(Eax)
        // imul ebx, ebx, 12            -> BinOp(Mul, Reg(Ebx), Const(12))
        // shl eax, 3; sar ebx, cl      -> Shift(Shl, Eax, Imm(3)), Shift(Sar, Ebx, Cl)
        // neg esi                      -> Neg(Esi)
        // ret                          -> Ret
        let code = vec![
            0x99, 0xF7, 0xF9, 0x89, 0xD0, // Mod
            0x99, 0xF7, 0xF9, // Div
            0x99, 0x31, 0xD0, 0x29, 0xD0, // Abs
            0x99, 0x83, 0xF8, 0x01, 0x83, 0xDA, 0x01, 0x83, 0xD2, 0x01, 0x89, 0xD0, // Sgn
            0x0F, 0xAF, 0xC0, // imul eax, eax
            0x6B, 0xDB, 0x0C, // imul ebx, ebx, 12
            0xC1, 0xE0, 0x03, // shl eax, 3
            0xD3, 0xFB, // sar ebx, cl
            0xF7, 0xDE, // neg esi
            0xC3, // ret
        ];
        let m = make_module(code, vec![], vec![]);
        let res = lift_module(&m);
        assert!(res.unhandled.is_empty(), "unhandled: {:?}", res.unhandled);
        assert_eq!(res.missed_relocs, 0);
        let ops: Vec<&IrOp> = res.ir.iter().map(|n| &n.op).collect();
        assert_eq!(
            ops,
            vec![
                &IrOp::Mod { dst: IrReg::Eax, divisor: IrReg::Ecx },
                &IrOp::Div,
                &IrOp::Abs { reg: IrReg::Eax },
                &IrOp::Sgn { reg: IrReg::Eax },
                &IrOp::PowTwo { reg: IrReg::Eax },
                &IrOp::BinOp { op: IrBinOp::Mul, dst: IrOperand::Reg(IrReg::Ebx), src: IrOperand::Const(12) },
                &IrOp::Shift { op: IrShiftOp::Shl, reg: IrReg::Eax, count: ShiftCount::Imm(3) },
                &IrOp::Shift { op: IrShiftOp::Sar, reg: IrReg::Ebx, count: ShiftCount::Cl },
                &IrOp::Neg { reg: IrReg::Esi },
                &IrOp::Ret,
            ]
        );
    }

    #[test]
    fn lifts_dual_reloc_mov_and_lor_short_circuit() {
        // mov dword ptr [sym_dst], sym_src  -> C7 05 <disp32@+2> <imm32@+6>
        // or eax, eax; jnz target           -> 09 C0  0F 85 <rel32@+14>
        let code = vec![
            0xC7, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // len 10
            0x09, 0xC0, // or eax, eax (@10)
            0x0F, 0x85, 0x00, 0x00, 0x00, 0x00, // jnz target (@12, rel32 @14)
        ];
        let relocs = vec![
            TypedRelocation { symbol_name: "_vDst".into(), rva: 2, foreign: false, relative: false },
            TypedRelocation { symbol_name: "_vSrc".into(), rva: 6, foreign: false, relative: false },
            TypedRelocation { symbol_name: "_L1".into(), rva: 14, foreign: false, relative: true },
        ];
        let m = make_module(code, vec![], relocs);
        let res = lift_module(&m);
        assert!(res.unhandled.is_empty());
        assert_eq!(res.missed_relocs, 0);
        assert_eq!(res.ir.len(), 2);
        assert_eq!(
            res.ir[0].op,
            IrOp::Move {
                dst: IrOperand::GlobalDeref("_vDst".into()),
                src: IrOperand::Global("_vSrc".into()),
            }
        );
        assert_eq!(
            res.ir[1].op,
            IrOp::JumpOrNonZero {
                reg: IrReg::Eax,
                symbol: "_L1".into(),
            }
        );
    }
}

use std::fmt;

/// Original Blitz3D x86 register allocator order: { EAX=1, ECX=2, EDX=3, EDI=4, ESI=5, EBX=6 }.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrReg {
    Eax = 1,
    Ebx = 2,
    Ecx = 3,
    Edx = 4,
    Edi = 5,
    Esi = 6,
}

impl IrReg {
    pub const ALL: [IrReg; 6] = [
        IrReg::Eax,
        IrReg::Ebx,
        IrReg::Ecx,
        IrReg::Edx,
        IrReg::Edi,
        IrReg::Esi,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            IrReg::Eax => "EAX",
            IrReg::Ebx => "EBX",
            IrReg::Ecx => "ECX",
            IrReg::Edx => "EDX",
            IrReg::Edi => "EDI",
            IrReg::Esi => "ESI",
        }
    }
}

impl fmt::Display for IrReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrCond {
    Eq = 1,
    Ne = 2,
    Lt = 3,
    Gt = 4,
    Le = 5,
    Ge = 6,
}

impl IrCond {
    pub fn as_str(self) -> &'static str {
        match self {
            IrCond::Eq => "EQ",
            IrCond::Ne => "NE",
            IrCond::Lt => "LT",
            IrCond::Gt => "GT",
            IrCond::Le => "LE",
            IrCond::Ge => "GE",
        }
    }
}

impl fmt::Display for IrCond {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrBinOp {
    Add = 1,
    Sub = 2,
    Mul = 3,
    And = 4,
    Or = 5,
    Xor = 6,
}

impl IrBinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            IrBinOp::Add => "ADD",
            IrBinOp::Sub => "SUB",
            IrBinOp::Mul => "MUL",
            IrBinOp::And => "AND",
            IrBinOp::Or => "OR",
            IrBinOp::Xor => "XOR",
        }
    }
}

impl fmt::Display for IrBinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrShiftOp {
    Shl = 1,
    Shr = 2,
    Sar = 3,
}

impl IrShiftOp {
    pub fn as_str(self) -> &'static str {
        match self {
            IrShiftOp::Shl => "SHL",
            IrShiftOp::Shr => "SHR",
            IrShiftOp::Sar => "SAR",
        }
    }
}

impl fmt::Display for IrShiftOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftCount {
    Imm(u8),
    Cl,
}

impl fmt::Display for ShiftCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShiftCount::Imm(n) => write!(f, "{n}"),
            ShiftCount::Cl => f.write_str("CL"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrFpUnOp {
    FNeg = 1,
    FAbs = 2,
    FPowTwo = 3,
}

impl IrFpUnOp {
    pub fn as_str(self) -> &'static str {
        match self {
            IrFpUnOp::FNeg => "FNEG",
            IrFpUnOp::FAbs => "FABS",
            IrFpUnOp::FPowTwo => "FPOWTWO",
        }
    }
}

impl fmt::Display for IrFpUnOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrFpBinOp {
    FAdd = 1,
    FMul = 2,
    /// `fsubrp st(1)` (`l - r` when `r` evaluated second, `assem`)
    FSubR = 3,
    /// `fsubp st(1)` (`l - r` when `l` evaluated second, `assem2`)
    FSub = 4,
    /// `fdivrp st(1)` (`l / r` when `r` evaluated second, `assem`)
    FDivR = 5,
    /// `fdivp st(1)` (`l / r` when `l` evaluated second, `assem2`)
    FDiv = 6,
}

impl IrFpBinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            IrFpBinOp::FAdd => "FADD",
            IrFpBinOp::FMul => "FMUL",
            IrFpBinOp::FSubR => "FSUBR",
            IrFpBinOp::FSub => "FSUB",
            IrFpBinOp::FDivR => "FDIVR",
            IrFpBinOp::FDiv => "FDIV",
        }
    }
}

impl fmt::Display for IrFpBinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrOperand {
    /// `[ESP + off]`
    Arg(i32),
    /// `[EBP - off]` (positive for locals `[ebp-4]`, negative for params `[ebp+20]`)
    Local(i32),
    /// Address of a symbol (`IR_GLOBAL`)
    Global(String),
    /// Value stored at a symbol (`IR_MEM(IR_GLOBAL)`)
    GlobalDeref(String),
    /// Native register
    Reg(IrReg),
    /// Dereference register (`[reg]`)
    RegPtr(IrReg),
    /// 32-bit immediate constant
    Const(u32),
}

impl IrOperand {
    pub fn reads_reg(&self, reg: IrReg) -> bool {
        matches!(self, IrOperand::Reg(r) | IrOperand::RegPtr(r) if *r == reg)
    }

    pub fn reads_reg_as_dst(&self, reg: IrReg) -> bool {
        // Writing to `[reg]` reads `reg` (pointer address), whereas writing to `reg` overwrites it.
        matches!(self, IrOperand::RegPtr(r) if *r == reg)
    }

    pub fn writes_reg(&self, reg: IrReg) -> bool {
        matches!(self, IrOperand::Reg(r) if *r == reg)
    }

}

impl fmt::Display for IrOperand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrOperand::Arg(off) => write!(f, "ARG({off})"),
            IrOperand::Local(off) => write!(f, "LOCAL({off})"),
            IrOperand::Global(s) => f.write_str(s),
            IrOperand::GlobalDeref(s) => write!(f, "[{s}]"),
            IrOperand::Reg(r) => write!(f, "{r}"),
            IrOperand::RegPtr(r) => write!(f, "[{r}]"),
            IrOperand::Const(v) => write!(f, "0x{v:08X}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrOp {
    /// Function prologue (`push ebx/esi/edi/ebp; mov ebp,esp; [sub esp, max_frame]`)
    Enter { max_frame: i32 },
    /// Function epilogue (`mov esp,ebp; pop ebp/edi/esi/ebx; ret imm16`)
    Leave { pop_sz: u16 },
    /// Near `ret` (`IR_RET`, used at end of `__MAIN`'s `_begin` subroutine)
    Ret,
    /// `add/sub esp, imm` for stdcall argFrame adjustment
    FixEsp { delta: i32 },

    /// Direct call (`IR_JSR` / `IR_CALL` / `IR_FCALL`)
    Call { symbol: String, foreign: bool },
    /// Indirect call through register (`call eax` or `call %l`)
    CallReg { reg: IrReg },

    /// Unconditional jump (`IR_JUMP` / `IR_RETURN` / `IR_FRETURN`)
    Jump { symbol: String },
    /// `and reg, reg; jnz/jz symbol` (`IR_JUMPT`, `IR_JUMPF`, or `IR_AND` short-circuit)
    JumpC {
        reg: IrReg,
        jump_if_true: bool,
        symbol: String,
    },
    /// `or reg, reg; jnz symbol` (`IR_LOR` short-circuit in ZiYueCommentary Blitz3D)
    JumpOrNonZero { reg: IrReg, symbol: String },
    /// `cmp lhs, rhs; jae/jnb symbol` (`IR_JUMPGE`, typically `__bbArrayBoundsEx`)
    JumpGe {
        lhs: IrReg,
        rhs: IrReg,
        symbol: String,
    },
    /// Conditional jump after `Cmp` (`jz/jnz/jl/jg/jle/jge`)
    Jcc { cond: IrCond, symbol: String },

    /// Integer compare (`genCompare`)
    Cmp { lhs: IrOperand, rhs: IrOperand },
    /// `setcc al; movzx eax, al` (`IR_SET*`)
    SetEax { cond: IrCond },

    /// Spill register to `[ebp - off]` (or store reg to local)
    PushReg { reg: IrReg, off: i32 },
    /// Restore register from `[ebp - off]` (or load local into reg)
    PopReg { reg: IrReg, off: i32 },

    /// Generic move (`IR_MOVE`, `IR_MEM`, `IR_CONST`, `IR_GLOBAL`, `moveReg`)
    Move { dst: IrOperand, src: IrOperand },
    /// `xchg r1, r2` (`swapRegs`)
    SwapReg { r1: IrReg, r2: IrReg },

    /// `lea reg, [ebp - disp]` (`IR_LOCAL`)
    LeaLocal { reg: IrReg, disp: i32 },
    /// `lea reg, [esp + disp]` (`IR_ARG`)
    LeaArg { reg: IrReg, disp: i32 },

    // --- Integer ALU (previously missing in C++ prototype) ---
    /// `neg reg` (`IR_NEG`)
    Neg { reg: IrReg },
    /// `imul reg, reg` (`IR_POWTWO`)
    PowTwo { reg: IrReg },
    /// `IR_ABS` (matches all 3 Blitz3D codegen_x86 variants)
    Abs { reg: IrReg },
    /// `IR_SGN` (matches both Blitz3D codegen_x86 variants)
    Sgn { reg: IrReg },
    /// Integer binary arithmetic / logic (`IR_ADD`, `IR_SUB`, `IR_MUL`, `IR_AND`, `IR_OR`, `IR_XOR`,
    /// including fused memory `add/sub [mem], rhs` from `munch`)
    BinOp {
        op: IrBinOp,
        dst: IrOperand,
        src: IrOperand,
    },
    /// `cdq; idiv ecx` (`IR_DIV`: `eax = eax / ecx`, clobbers `edx`)
    Div,
    /// `IR_MOD`: `dst = eax % divisor` (or older `mov ecx, r; cdq; idiv ecx; mov dst, edx`)
    Mod { dst: IrReg, divisor: IrReg },
    /// `shl/shr/sar reg, imm8|cl` (`IR_SHL`, `IR_SHR`, `IR_SAR`, or strength-reduced `IR_MUL`/`IR_DIV`)
    Shift {
        op: IrShiftOp,
        reg: IrReg,
        count: ShiftCount,
    },

    // --- Floating-Point (x87 stack) ---
    /// `push reg; fistp [esp]; pop reg` (`IR_CAST`)
    CastFloatToInt { reg: IrReg },
    /// `push reg; fild [esp]; pop reg` (`IR_FCAST`)
    CastIntToFloat { reg: IrReg },
    /// `push reg; fld [esp]; pop reg` (`_LOAD_FLOAT`)
    LoadFloat { reg: IrReg },
    /// `push reg; fstp [esp]; pop reg` (`_FLOAT_TO_REG`)
    StoreFloat { reg: IrReg },
    /// `fchs` / `fabs` / `fmul st(0)` (`IR_FNEG`, `IR_FABS`, `IR_FPOWTWO`)
    FpUnOp { op: IrFpUnOp },
    /// `faddp` / `fmulp` / `fsubrp` / `fsubp` / `fdivrp` / `fdivp` (`IR_FADD/FMUL/FSUB/FDIV`)
    FpBinOp { op: IrFpBinOp },
    /// `fucompp; fnstsw ax; sahf; setcc al; movzx eax, al` (`IR_FSET*`)
    FSetEax { cond: IrCond },
    /// 10-instruction `IR_FSGN` sequence
    FSgn,
}

#[derive(Debug, Clone)]
pub struct IrNode {
    pub op: IrOp,
    /// Indices into the sorted local symbol table that label this IR node.
    pub sym_defs: Vec<u32>,
    /// Byte offset in the original code blob.
    pub offset: u32,
}

impl IrNode {

    pub fn is_control_flow(&self) -> bool {
        matches!(
            self.op,
            IrOp::Enter { .. }
                | IrOp::Leave { .. }
                | IrOp::Ret
                | IrOp::Call { .. }
                | IrOp::CallReg { .. }
                | IrOp::Jump { .. }
                | IrOp::JumpC { .. }
                | IrOp::JumpOrNonZero { .. }
                | IrOp::JumpGe { .. }
                | IrOp::Jcc { .. }
        )
    }

    pub fn reads_reg(&self, reg: IrReg) -> bool {
        match &self.op {
            IrOp::Enter { .. } | IrOp::Leave { .. } | IrOp::Ret => true,
            IrOp::FixEsp { .. } | IrOp::Jump { .. } | IrOp::Jcc { .. } | IrOp::SetEax { .. } => {
                false
            }
            IrOp::Call { .. } => false,
            IrOp::CallReg { reg: r } => *r == reg,
            IrOp::JumpC { reg: r, .. } | IrOp::JumpOrNonZero { reg: r, .. } => *r == reg,
            IrOp::JumpGe { lhs, rhs, .. } => *lhs == reg || *rhs == reg,
            IrOp::PushReg { reg: r, .. } => *r == reg,
            IrOp::PopReg { .. } | IrOp::LeaLocal { .. } | IrOp::LeaArg { .. } => false,
            IrOp::SwapReg { r1, r2 } => *r1 == reg || *r2 == reg,
            IrOp::Cmp { lhs, rhs } => lhs.reads_reg(reg) || rhs.reads_reg(reg),
            IrOp::Move { dst, src } => dst.reads_reg_as_dst(reg) || src.reads_reg(reg),
            IrOp::Neg { reg: r }
            | IrOp::PowTwo { reg: r }
            | IrOp::Abs { reg: r }
            | IrOp::Sgn { reg: r } => *r == reg,
            IrOp::BinOp { dst, src, .. } => dst.reads_reg(reg) || src.reads_reg(reg),
            IrOp::Div => reg == IrReg::Eax || reg == IrReg::Ecx,
            IrOp::Mod { divisor, .. } => reg == IrReg::Eax || reg == *divisor,
            IrOp::Shift { reg: r, count, .. } => {
                *r == reg || (matches!(count, ShiftCount::Cl) && reg == IrReg::Ecx)
            }
            IrOp::CastFloatToInt { .. } | IrOp::StoreFloat { .. } => false,
            IrOp::CastIntToFloat { reg: r } | IrOp::LoadFloat { reg: r } => *r == reg,
            IrOp::FpUnOp { .. } | IrOp::FpBinOp { .. } | IrOp::FSetEax { .. } | IrOp::FSgn => false,
        }
    }

    pub fn writes_reg(&self, reg: IrReg) -> bool {
        match &self.op {
            IrOp::Enter { .. }
            | IrOp::Leave { .. }
            | IrOp::Ret
            | IrOp::Jump { .. }
            | IrOp::JumpC { .. }
            | IrOp::JumpOrNonZero { .. }
            | IrOp::Jcc { .. } => true,
            IrOp::FixEsp { .. } | IrOp::JumpGe { .. } | IrOp::PushReg { .. } | IrOp::Cmp { .. } => {
                false
            }
            IrOp::Call { .. } | IrOp::CallReg { .. } => {
                matches!(reg, IrReg::Eax | IrReg::Ecx | IrReg::Edx)
            }
            IrOp::SetEax { .. } | IrOp::FSetEax { .. } | IrOp::FSgn => reg == IrReg::Eax,
            IrOp::PopReg { reg: r, .. }
            | IrOp::LeaLocal { reg: r, .. }
            | IrOp::LeaArg { reg: r, .. }
            | IrOp::Neg { reg: r }
            | IrOp::PowTwo { reg: r }
            | IrOp::Shift { reg: r, .. }
            | IrOp::CastFloatToInt { reg: r }
            | IrOp::StoreFloat { reg: r } => *r == reg,
            IrOp::CastIntToFloat { .. } | IrOp::LoadFloat { .. } => false,
            IrOp::SwapReg { r1, r2 } => *r1 == reg || *r2 == reg,
            IrOp::Move { dst, .. } | IrOp::BinOp { dst, .. } => dst.writes_reg(reg),
            IrOp::Abs { reg: r } | IrOp::Sgn { reg: r } => {
                *r == reg || reg == IrReg::Eax || reg == IrReg::Edx
            }
            IrOp::Div => reg == IrReg::Eax || reg == IrReg::Edx,
            IrOp::Mod { dst, .. } => {
                *dst == reg || reg == IrReg::Eax || reg == IrReg::Ecx || reg == IrReg::Edx
            }
            IrOp::FpUnOp { .. } | IrOp::FpBinOp { .. } => false,
        }
    }
}

impl fmt::Display for IrOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrOp::Enter { max_frame } => write!(f, "ENTER({max_frame})"),
            IrOp::Leave { pop_sz } => write!(f, "LEAVE({pop_sz})"),
            IrOp::Ret => f.write_str("RET"),
            IrOp::FixEsp { delta } => write!(f, "FIX_ESP({delta:+})"),
            IrOp::Call { symbol, foreign } => write!(f, "Call({symbol}, foreign={foreign})"),
            IrOp::CallReg { reg } => write!(f, "CallReg({reg})"),
            IrOp::Jump { symbol } => write!(f, "Jump({symbol})"),
            IrOp::JumpC {
                reg,
                jump_if_true,
                symbol,
            } => write!(
                f,
                "{}({reg}, {symbol})",
                if *jump_if_true { "JumpT" } else { "JumpF" }
            ),
            IrOp::JumpOrNonZero { reg, symbol } => write!(f, "JumpOrNZ({reg}, {symbol})"),
            IrOp::JumpGe { lhs, rhs, symbol } => write!(f, "JumpGE({lhs}, {rhs}, {symbol})"),
            IrOp::Jcc { cond, symbol } => write!(f, "JCC({cond}, {symbol})"),
            IrOp::Cmp { lhs, rhs } => write!(f, "CMP({lhs}, {rhs})"),
            IrOp::SetEax { cond } => write!(f, "SetEAX({cond})"),
            IrOp::PushReg { reg, off } => write!(f, "PushReg({reg}, {off})"),
            IrOp::PopReg { reg, off } => write!(f, "PopReg({reg}, {off})"),
            IrOp::Move { dst, src } => write!(f, "Move({dst}, {src})"),
            IrOp::SwapReg { r1, r2 } => write!(f, "SwapReg({r1}, {r2})"),
            IrOp::LeaLocal { reg, disp } => write!(f, "LeaLocal({reg}, {disp})"),
            IrOp::LeaArg { reg, disp } => write!(f, "LeaArg({reg}, {disp})"),
            IrOp::Neg { reg } => write!(f, "NEG({reg})"),
            IrOp::PowTwo { reg } => write!(f, "POWTWO({reg})"),
            IrOp::Abs { reg } => write!(f, "ABS({reg})"),
            IrOp::Sgn { reg } => write!(f, "SGN({reg})"),
            IrOp::BinOp { op, dst, src } => write!(f, "{op}({dst}, {src})"),
            IrOp::Div => f.write_str("DIV(EAX, ECX)"),
            IrOp::Mod { dst, divisor } => write!(f, "MOD({dst}, {divisor})"),
            IrOp::Shift { op, reg, count } => write!(f, "{op}({reg}, {count})"),
            IrOp::CastFloatToInt { reg } => write!(f, "IR_CAST({reg})"),
            IrOp::CastIntToFloat { reg } => write!(f, "IR_FCAST({reg})"),
            IrOp::LoadFloat { reg } => write!(f, "LOAD_FLOAT({reg})"),
            IrOp::StoreFloat { reg } => write!(f, "STORE_FLOAT({reg})"),
            IrOp::FpUnOp { op } => write!(f, "{op}"),
            IrOp::FpBinOp { op } => write!(f, "{op}"),
            IrOp::FSetEax { cond } => write!(f, "FSetEAX({cond})"),
            IrOp::FSgn => f.write_str("IR_FSGN"),
        }
    }
}

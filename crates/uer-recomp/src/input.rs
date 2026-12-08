//! Input IR and module descriptors accepted by `uer-recomp` (decoupled from the VM runtime crate).

/// VM virtual address-space constants shared with the runtime bridge (`AotCtx`).
pub const IMAGE_BASE: u32 = 0x0000_0004;
pub const TYPE_TABLE_BASE: u32 = 0x00F0_0000;
pub const HEAP_BASE: u32 = 0x0100_0000;
pub const STACK_BASE: u32 = 0x7F00_0000;
pub const STACK_SIZE: usize = 16 * 1024 * 1024;
pub const BB_INT_TYPE_ADDR: u32 = TYPE_TABLE_BASE;
pub const BB_FLT_TYPE_ADDR: u32 = TYPE_TABLE_BASE + 4;
pub const BB_STR_TYPE_ADDR: u32 = TYPE_TABLE_BASE + 8;
pub const BB_CSTR_TYPE_ADDR: u32 = TYPE_TABLE_BASE + 12;
pub const DUMMY_PTR_ADDR: u32 = TYPE_TABLE_BASE + 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reg {
    Eax = 0,
    Ebx = 1,
    Ecx = 2,
    Edx = 3,
    Edi = 4,
    Esi = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Gt = 3,
    Le = 4,
    Ge = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShiftOp {
    Shl,
    Shr,
    Sar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftAmt {
    Imm(u8),
    Cl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpUnOp {
    FNeg,
    FAbs,
    FPowTwo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpBinOp {
    FAdd,
    FMul,
    FSubR,
    FSub,
    FDivR,
    FDiv,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    Arg(i32),
    Local(i32),
    Global(String),
    GlobalDeref(String),
    Reg(Reg),
    RegPtr(Reg),
    Const(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Enter { max_frame: i32 },
    Leave { pop_sz: u16 },
    Ret,
    FixEsp { delta: i32 },
    Call { symbol: String, foreign: bool },
    CallReg { reg: Reg },
    Jump { symbol: String },
    JumpC { reg: Reg, jump_if_true: bool, symbol: String },
    JumpOrNonZero { reg: Reg, symbol: String },
    JumpGe { lhs: Reg, rhs: Reg, symbol: String },
    Jcc { cond: Cond, symbol: String },
    Cmp { lhs: Operand, rhs: Operand },
    SetEax { cond: Cond },
    PushReg { reg: Reg, off: i32 },
    PopReg { reg: Reg, off: i32 },
    Move { dst: Operand, src: Operand },
    SwapReg { r1: Reg, r2: Reg },
    LeaLocal { reg: Reg, disp: i32 },
    LeaArg { reg: Reg, disp: i32 },
    Neg { reg: Reg },
    PowTwo { reg: Reg },
    Abs { reg: Reg },
    Sgn { reg: Reg },
    BinOp { op: BinOp, dst: Operand, src: Operand },
    Div,
    Mod { dst: Reg, divisor: Reg },
    Shift { op: ShiftOp, reg: Reg, count: ShiftAmt },
    CastFloatToInt { reg: Reg },
    CastIntToFloat { reg: Reg },
    LoadFloat { reg: Reg },
    StoreFloat { reg: Reg },
    FpUnOp { op: FpUnOp },
    FpBinOp { op: FpBinOp },
    FSetEax { cond: Cond },
    FSgn,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub op: Op,
    pub sym_defs: Vec<u32>,
    pub offset: u32,
}

#[derive(Debug, Clone)]
pub struct SymDef {
    pub name: String,
    pub rva: u32,
}

#[derive(Debug, Clone)]
pub struct RelocDef {
    pub rva: u32,
    pub relative: bool,
    pub symbol_name: String,
}

#[derive(Debug, Clone)]
pub struct InputModule {
    pub code_len: usize,
    pub content_hash: [u64; 2],
    pub syms: Vec<SymDef>,
    pub nodes: Vec<Node>,
}
/// Computes a deterministic 128-bit content hash over the original module bytes + symbols + relocs.
pub fn hash_module_content(code: &[u8], syms: &[SymDef], relocs: &[RelocDef]) -> [u64; 2] {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= (b as u64).wrapping_add(0x9e37_79b9);
        }
    };
    mix(b"uer-recomp-inkwell-tbaa-v2");
    mix(&(code.len() as u64).to_le_bytes());
    mix(code);
    for s in syms {
        mix(&s.rva.to_le_bytes());
        mix(s.name.as_bytes());
    }
    for r in relocs {
        mix(&r.rva.to_le_bytes());
        mix(&[u8::from(r.relative)]);
        mix(r.symbol_name.as_bytes());
    }
    [h1, h2]
}

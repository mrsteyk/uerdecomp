//! Blitz3D IR Virtual Machine: compiles lifted `Vec<IrNode>` into a compact 8-byte fixed-width
//! bytecode stream (`Bc`) with peephole superinstruction fusion, sentinel termination, and a
//! register-resident hot execution loop over a 32-bit virtual address space (`VmMem`).

use std::collections::HashMap;
use std::path::PathBuf;

#[cfg(feature = "decompiler")]
use crate::ir::{
    IrBinOp, IrCond, IrFpBinOp, IrFpUnOp, IrNode, IrOp, IrOperand, IrReg, IrShiftOp, ShiftCount,
};
use crate::module::BBModule;
use crate::runtime::bbcore::{
    BB_CSTR_TYPE_ADDR, BB_FLT_TYPE_ADDR, BB_INT_TYPE_ADDR, BB_STR_TYPE_ADDR, IMAGE_BASE,
    STACK_TOP, VmMem,
};
use crate::runtime::input::{HeadlessEvent, InputState};
use crate::runtime::scene::SceneState;
use crate::runtime::std_api::StdApiState;
use crate::runtime::userlibs::UserLibsState;
use crate::runtime::vk_renderer::{RenderPath, SsaoMode, TonemapMode, VkRenderer};

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub game_dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub headless: bool,
    pub validation: bool,
    pub max_frames: u64,
    pub max_steps: u64,
    pub dump_frame: Option<PathBuf>,
    pub trace_calls: bool,
    pub events: Vec<HeadlessEvent>,
    pub tonemap: TonemapMode,
    pub pak: Option<PathBuf>,
    pub use_aot: bool,
    pub aot_rebuild: bool,
    pub aot_single_cgu: bool,
    pub exposure: f32,
    pub aa_mode: uer_aa::AaMode,
    pub ssao_mode: SsaoMode,
    pub render_path: RenderPath,
    pub msaa_samples: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    zf: bool,
    sf: bool,
    of: bool,
    cf: bool,
}

impl Flags {
    #[inline(always)]
    fn set_cmp(&mut self, a: u32, b: u32) {
        let res = a.wrapping_sub(b);
        self.zf = res == 0;
        self.sf = (res as i32) < 0;
        self.cf = a < b;
        let sa = a as i32;
        let sb = b as i32;
        let sr = res as i32;
        self.of = ((sa ^ sb) & (sa ^ sr)) < 0;
    }

    #[inline(always)]
    fn eval(&self, cond: u8) -> bool {
        match cond {
            0 => self.zf,                       // Eq
            1 => !self.zf,                      // Ne
            2 => self.sf != self.of,            // Lt
            3 => !self.zf && (self.sf == self.of), // Gt
            4 => self.zf || (self.sf != self.of),  // Le
            _ => self.sf == self.of,            // Ge
        }
    }
}

#[cfg(feature = "decompiler")]
#[inline(always)]
fn cond_code(c: IrCond) -> u8 {
    match c {
        IrCond::Eq => 0,
        IrCond::Ne => 1,
        IrCond::Lt => 2,
        IrCond::Gt => 3,
        IrCond::Le => 4,
        IrCond::Ge => 5,
    }
}

/// x87 8-entry FPU stack (matches Blitz3D's `fld`/`fstp`/`faddp`/`fucompp`).
#[derive(Clone, Copy)]
struct FpuStack {
    slots: [f64; 16],
    top: usize,
}

impl FpuStack {
    fn new() -> Self {
        Self {
            slots: [0.0; 16],
            top: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, v: f64) {
        let idx = self.top.min(15);
        self.slots[idx] = v;
        if self.top < 16 {
            self.top += 1;
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> f64 {
        if self.top > 0 {
            self.top -= 1;
            self.slots[self.top]
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn st0_mut(&mut self) -> &mut f64 {
        let idx = self.top.saturating_sub(1);
        &mut self.slots[idx]
    }
}

/// Pre-resolved operand used during lowering and in the rare `ExtInstr` side pool.
#[derive(Debug, Clone, Copy)]
enum FastOp {
    Arg(i32),
    Local(i32),
    GlobalAddr(u32),
    GlobalDeref(u32),
    Reg(u8),
    RegPtr(u8),
    Const(u32),
}

/// Rare multi-immediate instructions spilled out-of-line so hot `Bc` stays strictly 8 bytes!
#[cfg(feature = "decompiler")]
#[derive(Debug, Clone, Copy)]
enum ExtInstr {
    Move(FastOp, FastOp),
    BinOp(IrBinOp, FastOp, FastOp),
    Cmp(FastOp, FastOp),
    CmpRegConstJcc(u8, u32, u8, u32),
    MoveArgConst(i32, u32),
    GlobalObjFieldLoad(u32, u32),
    GlobalObjFieldFloat(u32, u32),
    LocalObjFieldLoad(i32, u32),
    LocalObjFieldFloat(i32, u32),
}

/// Fixed 8-byte (1 `u64` load!) bytecode instruction: 8 instructions per 64-byte L1 cache line
/// (5x denser than the previous 40-byte enum, with single-load decode).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Bc {
    op: u8,
    a: u8,
    b: u8,
    c: u8,
    imm: u32,
}

const _: () = assert!(std::mem::size_of::<Bc>() == 8);

impl Bc {
    #[inline(always)]
    const fn new(op: u8, a: u8, b: u8, c: u8, imm: u32) -> Self {
        Self { op, a, b, c, imm }
    }
}

// Compact opcode table (dense 0..83 for a single clean LLVM jump table).
const OP_HALT: u8 = 0;
const OP_ENTER: u8 = 1;
const OP_LEAVE: u8 = 2;
const OP_RET: u8 = 3;
const OP_FIX_ESP: u8 = 4;
const OP_CALL_LOCAL: u8 = 5;
const OP_CALL_FOREIGN: u8 = 6;
const OP_CALL_REG: u8 = 7;
const OP_BB_OBJ_LOAD: u8 = 8;
const OP_BB_FIELD_PTR_ADD: u8 = 9;
const OP_BB_OBJ_COMPARE: u8 = 10;
const OP_BB_OBJ_STORE: u8 = 11;
const OP_BB_OBJ_RELEASE: u8 = 12;
const OP_BB_OBJ_NEXT: u8 = 13;
const OP_BB_OBJ_EACH_FIRST: u8 = 14;
const OP_BB_OBJ_EACH_NEXT: u8 = 15;
const OP_BB_OBJ_EACH_FIRST2: u8 = 16;
const OP_BB_OBJ_EACH_NEXT2: u8 = 17;
const OP_BB_STR_CONST: u8 = 18;
const OP_BB_STR_LOAD: u8 = 19;
const OP_BB_STR_RELEASE: u8 = 20;
const OP_BB_STR_STORE: u8 = 21;
const OP_BB_OBJ_TO_HANDLE: u8 = 22;
const OP_BB_OBJ_FROM_HANDLE: u8 = 23;
const OP_JUMP: u8 = 24;
const OP_JUMP_C: u8 = 25;
const OP_JUMP_OR_NZ: u8 = 26;
const OP_JUMP_GE: u8 = 27;
const OP_JCC: u8 = 28;
const OP_SET_EAX: u8 = 29;
const OP_PUSH_REG: u8 = 30;
const OP_POP_REG: u8 = 31;
const OP_MOVE_REG_REG: u8 = 32;
const OP_MOVE_REG_CONST: u8 = 33;
const OP_MOVE_REG_LOCAL: u8 = 34;
const OP_MOVE_LOCAL_REG: u8 = 35;
const OP_MOVE_REG_ARG: u8 = 36;
const OP_MOVE_ARG_REG: u8 = 37;
const OP_MOVE_ARG_CONST: u8 = 38;
const OP_MOVE_REG_GLOBAL: u8 = 39;
const OP_MOVE_GLOBAL_REG: u8 = 40;
const OP_MOVE_REG_PTR: u8 = 41;
const OP_MOVE_PTR_REG: u8 = 42;
const OP_ADD_REG_CONST: u8 = 43;
const OP_ADD_REG_REG: u8 = 44;
const OP_SUB_REG_CONST: u8 = 45;
const OP_SUB_REG_REG: u8 = 46;
const OP_MUL_REG_REG: u8 = 47;
const OP_CMP_REG_CONST: u8 = 48;
const OP_CMP_REG_REG: u8 = 49;
const OP_SWAP_REG: u8 = 50;
const OP_LEA_LOCAL: u8 = 51;
const OP_LEA_ARG: u8 = 52;
const OP_NEG: u8 = 53;
const OP_POW_TWO: u8 = 54;
const OP_ABS: u8 = 55;
const OP_SGN: u8 = 56;
const OP_DIV: u8 = 57;
const OP_MOD: u8 = 58;
const OP_SHIFT: u8 = 59;
const OP_CAST_F2I: u8 = 60;
const OP_CAST_I2F: u8 = 61;
const OP_LOAD_FLOAT: u8 = 62;
const OP_STORE_FLOAT: u8 = 63;
const OP_FP_UNOP: u8 = 64;
const OP_FP_BINOP: u8 = 65;
const OP_FSET_EAX: u8 = 66;
const OP_FSGN: u8 = 67;
// Fused superinstructions (all fit in 8 bytes!)
const OP_OBJ_FIELD_PTR: u8 = 68;
const OP_OBJ_FIELD_LOAD: u8 = 69;
const OP_OBJ_FIELD_FLOAT: u8 = 70;
const OP_GLOBAL_OBJ_FIELD_LOAD: u8 = 71;
const OP_GLOBAL_OBJ_FIELD_FLOAT: u8 = 72;
const OP_LOCAL_OBJ_FIELD_LOAD: u8 = 73;
const OP_LOCAL_OBJ_FIELD_FLOAT: u8 = 74;
const OP_FSET_EAX_JUMPF: u8 = 75;
const OP_CMP_REG_I8_JCC: u8 = 76;
const OP_CMP_REG_REG_JCC: u8 = 77;
const OP_LOCAL_LOAD_FLOAT: u8 = 78;
const OP_GLOBAL_LOAD_FLOAT: u8 = 79;
const OP_CONST_LOAD_FLOAT: u8 = 80;
const OP_STORE_FLOAT_LOCAL: u8 = 81;
const OP_STORE_FLOAT_GLOBAL: u8 = 82;
const OP_EXT: u8 = 83;

/// High-level pre-pack IR used only during `BlitzVm::new` for label-safe peephole fusion.
#[cfg(feature = "decompiler")]
#[derive(Debug, Clone, Copy)]
enum FastInstr {
    Enter(i32),
    Leave(u16),
    Ret,
    FixEsp(i32),
    CallLocal(usize),
    CallForeign(u16),
    CallReg(u8),
    BbObjLoad,
    BbFieldPtrAdd,
    BbObjCompare,
    BbObjStore,
    BbObjRelease,
    BbObjNext,
    BbObjEachFirst,
    BbObjEachNext,
    BbObjEachFirst2,
    BbObjEachNext2,
    BbStrConst,
    BbStrLoad,
    BbStrRelease,
    BbStrStore,
    BbObjToHandle,
    BbObjFromHandle,
    Jump(usize),
    JumpC { reg: u8, jump_if_true: bool, target: usize },
    JumpOrNz { reg: u8, target: usize },
    JumpGe { lhs: u8, rhs: u8 },
    Jcc { cond: IrCond, target: usize },
    Cmp(FastOp, FastOp),
    SetEax(IrCond),
    PushReg(u8, i32),
    PopReg(u8, i32),
    Move(FastOp, FastOp),
    MoveRegReg(u8, u8),
    MoveRegConst(u8, u32),
    MoveRegLocal(u8, i32),
    MoveLocalReg(i32, u8),
    MoveRegArg(u8, i32),
    MoveArgReg(i32, u8),
    MoveArgConst(i32, u32),
    MoveRegGlobal(u8, u32),
    MoveGlobalReg(u32, u8),
    MoveRegPtr(u8, u8),
    MovePtrReg(u8, u8),
    ObjFieldPtr(u8, u32),
    ObjFieldLoad(u8, u32),
    ObjFieldFloat(u8, u32),
    GlobalObjFieldLoad(u32, u32),
    GlobalObjFieldFloat(u32, u32),
    LocalObjFieldLoad(i32, u32),
    LocalObjFieldFloat(i32, u32),
    FSetEaxJumpF(IrCond, usize),
    CmpRegConstJcc(u8, u32, IrCond, usize),
    CmpRegRegJcc(u8, u8, IrCond, usize),
    LocalLoadFloat(i32),
    GlobalLoadFloat(u32),
    ConstLoadFloat(u32),
    StoreFloatLocal(i32),
    StoreFloatGlobal(u32),
    AddRegConst(u8, u32),
    AddRegReg(u8, u8),
    SubRegConst(u8, u32),
    SubRegReg(u8, u8),
    MulRegReg(u8, u8),
    CmpRegConst(u8, u32),
    CmpRegReg(u8, u8),
    SwapReg(u8, u8),
    LeaLocal(u8, i32),
    LeaArg(u8, i32),
    Neg(u8),
    PowTwo(u8),
    Abs(u8),
    Sgn(u8),
    BinOp(IrBinOp, FastOp, FastOp),
    Div,
    Mod(u8, u8),
    Shift(IrShiftOp, u8, ShiftCount),
    CastFloatToInt(u8),
    CastIntToFloat(u8),
    LoadFloat(u8),
    StoreFloat(u8),
    FpUnOp(IrFpUnOp),
    FpBinOp(IrFpBinOp),
    FSetEax(IrCond),
    FSgn,
}

#[cfg(feature = "decompiler")]
#[inline(always)]
fn reg_idx(r: IrReg) -> u8 {
    match r {
        IrReg::Eax => 0,
        IrReg::Ebx => 1,
        IrReg::Ecx => 2,
        IrReg::Edx => 3,
        IrReg::Edi => 4,
        IrReg::Esi => 5,
    }
}

struct ResolvedForeign {
    raw: String,
    short: String,
    ret_kind: crate::runtime::foreign_sigs::Ret,
    arg_sig: &'static str,
    has_str_arg: bool,
    arg_count: usize,
    is_bbcore: bool,
}

pub struct BlitzVm {
    #[cfg(feature = "decompiler")]
    bc: Vec<Bc>,
    #[cfg(feature = "decompiler")]
    ext: Vec<ExtInstr>,
    #[cfg(feature = "decompiler")]
    foreigns: Vec<ResolvedForeign>,
    #[cfg(feature = "decompiler")]
    pc: usize,
    #[cfg(feature = "decompiler")]
    regs: [u32; 6], // 0=EAX, 1=EBX, 2=ECX, 3=EDX, 4=EDI, 5=ESI
    #[cfg(feature = "decompiler")]
    esp: u32,
    #[cfg(feature = "decompiler")]
    ebp: u32,
    #[cfg(feature = "decompiler")]
    flags: Flags,
    #[cfg(feature = "decompiler")]
    fpu: FpuStack,
    #[cfg(feature = "decompiler")]
    call_stack: Vec<usize>,
    #[cfg(feature = "decompiler")]
    addr_to_ir: HashMap<u32, usize>,

    pub mem: VmMem,
    pub userlibs: UserLibsState,
    pub scene: SceneState,
    pub api: StdApiState,
    pub vk: VkRenderer,
    pub input: InputState,
    pub cfg: RunConfig,
    pub halted: bool,
    pub steps: u64,
}

#[inline(always)]
fn read_op_raw(mem: &VmMem, regs: &[u32; 6], esp: u32, ebp: u32, op: FastOp) -> u32 {
    match op {
        FastOp::Arg(o) => mem.read_stack_u32(esp.wrapping_add(o as u32)),
        FastOp::Local(o) => mem.read_stack_u32(ebp.wrapping_sub(o as u32)),
        FastOp::GlobalAddr(a) => a,
        FastOp::GlobalDeref(a) => mem.read_image_u32(a),
        FastOp::Reg(r) => regs[r as usize],
        FastOp::RegPtr(r) => mem.read_u32(regs[r as usize]),
        FastOp::Const(c) => c,
    }
}

#[inline(always)]
fn write_op_raw(mem: &mut VmMem, regs: &mut [u32; 6], esp: u32, ebp: u32, op: FastOp, val: u32) {
    match op {
        FastOp::Arg(o) => mem.write_stack_u32(esp.wrapping_add(o as u32), val),
        FastOp::Local(o) => mem.write_stack_u32(ebp.wrapping_sub(o as u32), val),
        FastOp::GlobalDeref(a) | FastOp::GlobalAddr(a) => mem.write_image_u32(a, val),
        FastOp::Reg(r) => regs[r as usize] = val,
        FastOp::RegPtr(r) => mem.write_u32(regs[r as usize], val),
        FastOp::Const(_) => {}
    }
}

impl BlitzVm {
    /// Initializes runtime memory, Vulkan 1.4 renderer, scene, audio, and input for running a
    /// prebuilt AoT `.dll`/`.so` library with ZERO decompiler / IR / bytecode overhead!
    pub fn new_for_aot(module: &BBModule, cfg: RunConfig) -> Result<Self, String> {
        let mut sym_addrs: HashMap<String, u32> = HashMap::with_capacity(module.syms.len() + 4);
        for s in &module.syms {
            sym_addrs.insert(s.name.clone(), IMAGE_BASE + s.rva);
        }
        sym_addrs.insert("__bbIntType".into(), BB_INT_TYPE_ADDR);
        sym_addrs.insert("__bbFltType".into(), BB_FLT_TYPE_ADDR);
        sym_addrs.insert("__bbStrType".into(), BB_STR_TYPE_ADDR);
        sym_addrs.insert("__bbCStrType".into(), BB_CSTR_TYPE_ADDR);

        let mut mem = VmMem::new(module, &sym_addrs);
        let mut vk = VkRenderer::new(cfg.width, cfg.height, cfg.headless, cfg.validation)?;
        vk.tonemap_mode = cfg.tonemap;
        vk.hdr_exposure = cfg.exposure;
        vk.aa_mode = cfg.aa_mode;
        vk.ssao_mode = cfg.ssao_mode;
        vk.set_render_config(cfg.render_path, cfg.msaa_samples)?;
        let mut scene = SceneState::new(cfg.width, cfg.height);
        if let Some(ref pak_path) = cfg.pak {
            let arc = std::sync::Arc::new(crate::pak::PakArchive::open(pak_path)?);
            let sum = arc.summary();
            eprintln!(
                "[PAK] Mounted '{}' ({:.1}MB / {:.1}MB raw, codec={}, {} entries: {} BCn tex, {} rmesh, {} b3d, {} raw)",
                pak_path.display(),
                sum.file_bytes as f64 / (1024.0 * 1024.0),
                sum.raw_total_bytes as f64 / (1024.0 * 1024.0),
                sum.codec.label(),
                sum.entry_count,
                sum.cooked_textures,
                sum.cooked_rmeshes,
                sum.cooked_b3ds,
                sum.raw_files,
            );
            scene.pak = Some(arc);
        }
        let api = StdApiState::new(cfg.game_dir.clone(), cfg.headless);
        let mut input = InputState::new(cfg.width, cfg.height, cfg.events.clone());
        input.begin_frame(0);
        mem.write_stack_u32(STACK_TOP - 68, 0xDEAD_0000);
        Ok(Self {
            #[cfg(feature = "decompiler")]
            bc: Vec::new(),
            #[cfg(feature = "decompiler")]
            ext: Vec::new(),
            #[cfg(feature = "decompiler")]
            foreigns: Vec::new(),
            #[cfg(feature = "decompiler")]
            pc: 0,
            #[cfg(feature = "decompiler")]
            regs: [0; 6],
            #[cfg(feature = "decompiler")]
            esp: STACK_TOP - 68,
            #[cfg(feature = "decompiler")]
            ebp: STACK_TOP - 64,
            #[cfg(feature = "decompiler")]
            flags: Flags::default(),
            #[cfg(feature = "decompiler")]
            fpu: FpuStack::new(),
            #[cfg(feature = "decompiler")]
            call_stack: vec![usize::MAX],
            #[cfg(feature = "decompiler")]
            addr_to_ir: HashMap::new(),
            mem,
            userlibs: UserLibsState::default(),
            scene,
            api,
            vk,
            input,
            cfg,
            halted: false,
            steps: 0,
        })
    }

    #[cfg(feature = "decompiler")]
    pub fn new(module: &BBModule, ir: &[IrNode], cfg: RunConfig) -> Result<Self, String> {
        let mut sym_addrs: HashMap<String, u32> = HashMap::with_capacity(module.syms.len());
        for s in &module.syms {
            sym_addrs.insert(s.name.clone(), IMAGE_BASE + s.rva);
        }
        sym_addrs.insert("__bbIntType".into(), BB_INT_TYPE_ADDR);
        sym_addrs.insert("__bbFltType".into(), BB_FLT_TYPE_ADDR);
        sym_addrs.insert("__bbStrType".into(), BB_STR_TYPE_ADDR);
        sym_addrs.insert("__bbCStrType".into(), BB_CSTR_TYPE_ADDR);

        let mut sym_to_ir: HashMap<String, usize> = HashMap::with_capacity(module.syms.len());
        let mut addr_to_ir: HashMap<u32, usize> = HashMap::with_capacity(module.syms.len());
        for (idx, node) in ir.iter().enumerate() {
            for &sym_id in &node.sym_defs {
                if let Some(s) = module.syms.get(sym_id as usize) {
                    sym_to_ir.insert(s.name.clone(), idx);
                    addr_to_ir.insert(IMAGE_BASE + s.rva, idx);
                }
            }
        }

        let resolve_op = |op: &IrOperand| -> FastOp {
            match op {
                IrOperand::Arg(o) => FastOp::Arg(*o),
                IrOperand::Local(o) => FastOp::Local(*o),
                IrOperand::Global(s) => FastOp::GlobalAddr(sym_addrs.get(s).copied().unwrap_or(0)),
                IrOperand::GlobalDeref(s) => {
                    FastOp::GlobalDeref(sym_addrs.get(s).copied().unwrap_or(0))
                }
                IrOperand::Reg(r) => FastOp::Reg(reg_idx(*r)),
                IrOperand::RegPtr(r) => FastOp::RegPtr(reg_idx(*r)),
                IrOperand::Const(c) => FastOp::Const(*c),
            }
        };

        let mut foreigns: Vec<ResolvedForeign> = Vec::new();
        let mut foreign_ids: HashMap<String, u16> = HashMap::new();
        let mut intern_foreign = |sym: &str| -> u16 {
            if let Some(&id) = foreign_ids.get(sym) {
                id
            } else {
                let id = foreigns.len() as u16;
                let is_bbcore = sym.starts_with("__bb") || sym.starts_with("_bb");
                let short = sym.strip_prefix("_f").unwrap_or(sym).to_owned();
                let (ret_kind, arg_sig) =
                    crate::runtime::foreign_sigs::foreign_sig(&short)
                        .unwrap_or((crate::runtime::foreign_sigs::Ret::I, ""));
                let arg_count = if is_bbcore { 8 } else { arg_sig.len().min(16) };
                foreigns.push(ResolvedForeign {
                    raw: sym.to_owned(),
                    short,
                    ret_kind,
                    arg_sig,
                    has_str_arg: arg_sig.as_bytes().contains(&b's'),
                    arg_count,
                    is_bbcore,
                });
                foreign_ids.insert(sym.to_owned(), id);
                id
            }
        };

        let mut fast = Vec::with_capacity(ir.len());
        for node in ir {
            let fi = match &node.op {
                IrOp::Enter { max_frame } => FastInstr::Enter(*max_frame),
                IrOp::Leave { pop_sz } => FastInstr::Leave(*pop_sz),
                IrOp::Ret => FastInstr::Ret,
                IrOp::FixEsp { delta } => FastInstr::FixEsp(*delta),
                IrOp::Call { symbol, foreign } => {
                    if *foreign {
                        match symbol.as_str() {
                            "__bbObjLoad" => FastInstr::BbObjLoad,
                            "__bbFieldPtrAdd" => FastInstr::BbFieldPtrAdd,
                            "__bbObjCompare" => FastInstr::BbObjCompare,
                            "__bbObjStore" => FastInstr::BbObjStore,
                            "__bbObjRelease" => FastInstr::BbObjRelease,
                            "__bbObjNext" => FastInstr::BbObjNext,
                            "__bbObjEachFirst" => FastInstr::BbObjEachFirst,
                            "__bbObjEachNext" => FastInstr::BbObjEachNext,
                            "__bbObjEachFirst2" => FastInstr::BbObjEachFirst2,
                            "__bbObjEachNext2" => FastInstr::BbObjEachNext2,
                            "__bbStrConst" => FastInstr::BbStrConst,
                            "__bbStrLoad" => FastInstr::BbStrLoad,
                            "__bbStrRelease" => FastInstr::BbStrRelease,
                            "__bbStrStore" => FastInstr::BbStrStore,
                            "__bbObjToHandle" => FastInstr::BbObjToHandle,
                            "__bbObjFromHandle" => FastInstr::BbObjFromHandle,
                            _ => FastInstr::CallForeign(intern_foreign(symbol)),
                        }
                    } else if let Some(&target) = sym_to_ir.get(symbol) {
                        FastInstr::CallLocal(target)
                    } else {
                        FastInstr::CallForeign(intern_foreign(symbol))
                    }
                }
                IrOp::CallReg { reg } => FastInstr::CallReg(reg_idx(*reg)),
                IrOp::Jump { symbol } => {
                    FastInstr::Jump(sym_to_ir.get(symbol).copied().unwrap_or(ir.len()))
                }
                IrOp::JumpC {
                    reg,
                    jump_if_true,
                    symbol,
                } => FastInstr::JumpC {
                    reg: reg_idx(*reg),
                    jump_if_true: *jump_if_true,
                    target: sym_to_ir.get(symbol).copied().unwrap_or(ir.len()),
                },
                IrOp::JumpOrNonZero { reg, symbol } => FastInstr::JumpOrNz {
                    reg: reg_idx(*reg),
                    target: sym_to_ir.get(symbol).copied().unwrap_or(ir.len()),
                },
                IrOp::JumpGe { lhs, rhs, .. } => FastInstr::JumpGe {
                    lhs: reg_idx(*lhs),
                    rhs: reg_idx(*rhs),
                },
                IrOp::Jcc { cond, symbol } => FastInstr::Jcc {
                    cond: *cond,
                    target: sym_to_ir.get(symbol).copied().unwrap_or(ir.len()),
                },
                IrOp::Cmp { lhs, rhs } => match (resolve_op(lhs), resolve_op(rhs)) {
                    (FastOp::Reg(r), FastOp::Const(c)) => FastInstr::CmpRegConst(r, c),
                    (FastOp::Reg(a), FastOp::Reg(b)) => FastInstr::CmpRegReg(a, b),
                    (l, r) => FastInstr::Cmp(l, r),
                },
                IrOp::SetEax { cond } => FastInstr::SetEax(*cond),
                IrOp::PushReg { reg, off } => FastInstr::PushReg(reg_idx(*reg), *off),
                IrOp::PopReg { reg, off } => FastInstr::PopReg(reg_idx(*reg), *off),
                IrOp::Move { dst, src } => match (resolve_op(dst), resolve_op(src)) {
                    (FastOp::Reg(d), FastOp::Reg(s)) => FastInstr::MoveRegReg(d, s),
                    (FastOp::Reg(d), FastOp::Const(c)) => FastInstr::MoveRegConst(d, c),
                    (FastOp::Reg(d), FastOp::Local(o)) => FastInstr::MoveRegLocal(d, o),
                    (FastOp::Local(o), FastOp::Reg(s)) => FastInstr::MoveLocalReg(o, s),
                    (FastOp::Reg(d), FastOp::Arg(o)) => FastInstr::MoveRegArg(d, o),
                    (FastOp::Arg(o), FastOp::Reg(s)) => FastInstr::MoveArgReg(o, s),
                    (FastOp::Arg(o), FastOp::Const(c)) => FastInstr::MoveArgConst(o, c),
                    (FastOp::Reg(d), FastOp::GlobalDeref(a)) => FastInstr::MoveRegGlobal(d, a),
                    (FastOp::GlobalDeref(a), FastOp::Reg(s)) => FastInstr::MoveGlobalReg(a, s),
                    (FastOp::Reg(d), FastOp::RegPtr(s)) => FastInstr::MoveRegPtr(d, s),
                    (FastOp::RegPtr(d), FastOp::Reg(s)) => FastInstr::MovePtrReg(d, s),
                    (d, s) => FastInstr::Move(d, s),
                },
                IrOp::SwapReg { r1, r2 } => FastInstr::SwapReg(reg_idx(*r1), reg_idx(*r2)),
                IrOp::LeaLocal { reg, disp } => FastInstr::LeaLocal(reg_idx(*reg), *disp),
                IrOp::LeaArg { reg, disp } => FastInstr::LeaArg(reg_idx(*reg), *disp),
                IrOp::Neg { reg } => FastInstr::Neg(reg_idx(*reg)),
                IrOp::PowTwo { reg } => FastInstr::PowTwo(reg_idx(*reg)),
                IrOp::Abs { reg } => FastInstr::Abs(reg_idx(*reg)),
                IrOp::Sgn { reg } => FastInstr::Sgn(reg_idx(*reg)),
                IrOp::BinOp { op, dst, src } => match (*op, resolve_op(dst), resolve_op(src)) {
                    (IrBinOp::Add, FastOp::Reg(d), FastOp::Const(c)) => FastInstr::AddRegConst(d, c),
                    (IrBinOp::Add, FastOp::Reg(d), FastOp::Reg(s)) => FastInstr::AddRegReg(d, s),
                    (IrBinOp::Sub, FastOp::Reg(d), FastOp::Const(c)) => FastInstr::SubRegConst(d, c),
                    (IrBinOp::Sub, FastOp::Reg(d), FastOp::Reg(s)) => FastInstr::SubRegReg(d, s),
                    (IrBinOp::Mul, FastOp::Reg(d), FastOp::Reg(s)) => FastInstr::MulRegReg(d, s),
                    (op, d, s) => FastInstr::BinOp(op, d, s),
                },
                IrOp::Div => FastInstr::Div,
                IrOp::Mod { dst, divisor } => FastInstr::Mod(reg_idx(*dst), reg_idx(*divisor)),
                IrOp::Shift { op, reg, count } => FastInstr::Shift(*op, reg_idx(*reg), *count),
                IrOp::CastFloatToInt { reg } => FastInstr::CastFloatToInt(reg_idx(*reg)),
                IrOp::CastIntToFloat { reg } => FastInstr::CastIntToFloat(reg_idx(*reg)),
                IrOp::LoadFloat { reg } => FastInstr::LoadFloat(reg_idx(*reg)),
                IrOp::StoreFloat { reg } => FastInstr::StoreFloat(reg_idx(*reg)),
                IrOp::FpUnOp { op } => FastInstr::FpUnOp(*op),
                IrOp::FpBinOp { op } => FastInstr::FpBinOp(*op),
                IrOp::FSetEax { cond } => FastInstr::FSetEax(*cond),
                IrOp::FSgn => FastInstr::FSgn,
            };
            fast.push(fi);
        }

        let mut entry_pc = sym_to_ir.get("__MAIN").copied().unwrap_or(0);

        // Label-safe peephole superinstruction fusion pass (bit-exact register/FPU/stack state!).
        let n_orig = fast.len();
        let mut is_label = vec![false; n_orig + 1];
        is_label[entry_pc.min(n_orig)] = true;
        for (idx, node) in ir.iter().enumerate() {
            if !node.sym_defs.is_empty() {
                is_label[idx] = true;
            }
        }
        for &t in addr_to_ir.values() {
            if t < n_orig {
                is_label[t] = true;
            }
        }
        for fi in &fast {
            match *fi {
                FastInstr::Jump(t)
                | FastInstr::CallLocal(t)
                | FastInstr::JumpC { target: t, .. }
                | FastInstr::JumpOrNz { target: t, .. }
                | FastInstr::Jcc { target: t, .. } => {
                    if t < n_orig {
                        is_label[t] = true;
                    }
                }
                _ => {}
            }
        }

        let mut fused = Vec::with_capacity(n_orig);
        let mut old_to_new = vec![0usize; n_orig + 1];
        let mut i = 0usize;
        while i < n_orig {
            old_to_new[i] = fused.len();
            let no_mid_label = |start: usize, len: usize| -> bool {
                start + len <= n_orig && (1..len).all(|k| !is_label[start + k])
            };
            // 9-instr fusion: GlobalObjFieldLoad + LoadFloat(0)
            if no_mid_label(i, 9)
                && let FastInstr::FixEsp(-12) = fast[i]
                && let FastInstr::MoveRegGlobal(0, addr) = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::BbObjLoad = fast[i + 3]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 4]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 5]
                && let FastInstr::BbFieldPtrAdd = fast[i + 6]
                && let FastInstr::MoveRegPtr(0, 0) = fast[i + 7]
                && let FastInstr::LoadFloat(0) = fast[i + 8]
            {
                fused.push(FastInstr::GlobalObjFieldFloat(addr, off));
                for k in 1..9 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 9;
                continue;
            }
            // 8-instr fusion: GlobalObjFieldLoad
            if no_mid_label(i, 8)
                && let FastInstr::FixEsp(-12) = fast[i]
                && let FastInstr::MoveRegGlobal(0, addr) = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::BbObjLoad = fast[i + 3]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 4]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 5]
                && let FastInstr::BbFieldPtrAdd = fast[i + 6]
                && let FastInstr::MoveRegPtr(0, 0) = fast[i + 7]
            {
                fused.push(FastInstr::GlobalObjFieldLoad(addr, off));
                for k in 1..8 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 8;
                continue;
            }
            // 9-instr fusion: LocalObjFieldLoad + LoadFloat(0)
            if no_mid_label(i, 9)
                && let FastInstr::FixEsp(-12) = fast[i]
                && let FastInstr::MoveRegLocal(0, loc) = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::BbObjLoad = fast[i + 3]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 4]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 5]
                && let FastInstr::BbFieldPtrAdd = fast[i + 6]
                && let FastInstr::MoveRegPtr(0, 0) = fast[i + 7]
                && let FastInstr::LoadFloat(0) = fast[i + 8]
            {
                fused.push(FastInstr::LocalObjFieldFloat(loc, off));
                for k in 1..9 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 9;
                continue;
            }
            // 8-instr fusion: LocalObjFieldLoad
            if no_mid_label(i, 8)
                && let FastInstr::FixEsp(-12) = fast[i]
                && let FastInstr::MoveRegLocal(0, loc) = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::BbObjLoad = fast[i + 3]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 4]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 5]
                && let FastInstr::BbFieldPtrAdd = fast[i + 6]
                && let FastInstr::MoveRegPtr(0, 0) = fast[i + 7]
            {
                fused.push(FastInstr::LocalObjFieldLoad(loc, off));
                for k in 1..8 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 8;
                continue;
            }
            // 7-instr fusion: ObjFieldLoad + LoadFloat(0)
            if no_mid_label(i, 7)
                && let FastInstr::MoveArgReg(0, src) = fast[i]
                && let FastInstr::BbObjLoad = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 3]
                && let FastInstr::BbFieldPtrAdd = fast[i + 4]
                && let FastInstr::MoveRegPtr(0, 0) = fast[i + 5]
                && let FastInstr::LoadFloat(0) = fast[i + 6]
            {
                fused.push(FastInstr::ObjFieldFloat(src, off));
                for k in 1..7 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 7;
                continue;
            }
            // 6-instr fusion: ObjFieldLoad
            if no_mid_label(i, 6)
                && let FastInstr::MoveArgReg(0, src) = fast[i]
                && let FastInstr::BbObjLoad = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 3]
                && let FastInstr::BbFieldPtrAdd = fast[i + 4]
                && let FastInstr::MoveRegPtr(0, 0) = fast[i + 5]
            {
                fused.push(FastInstr::ObjFieldLoad(src, off));
                for k in 1..6 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 6;
                continue;
            }
            // 5-instr fusion: ObjFieldPtr
            if no_mid_label(i, 5)
                && let FastInstr::MoveArgReg(0, src) = fast[i]
                && let FastInstr::BbObjLoad = fast[i + 1]
                && let FastInstr::MoveArgReg(0, 0) = fast[i + 2]
                && let FastInstr::MoveArgConst(4, off) = fast[i + 3]
                && let FastInstr::BbFieldPtrAdd = fast[i + 4]
            {
                fused.push(FastInstr::ObjFieldPtr(src, off));
                for k in 1..5 {
                    old_to_new[i + k] = fused.len() - 1;
                }
                i += 5;
                continue;
            }
            // 2-instr fusions: FPU & integer branches + float load/store pairs
            if no_mid_label(i, 2) {
                match (fast[i], fast[i + 1]) {
                    (
                        FastInstr::FSetEax(cond),
                        FastInstr::JumpC {
                            reg: 0,
                            jump_if_true: false,
                            target,
                        },
                    ) => {
                        fused.push(FastInstr::FSetEaxJumpF(cond, target));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::CmpRegConst(r, c), FastInstr::Jcc { cond, target }) => {
                        fused.push(FastInstr::CmpRegConstJcc(r, c, cond, target));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::CmpRegReg(r1, r2), FastInstr::Jcc { cond, target }) => {
                        fused.push(FastInstr::CmpRegRegJcc(r1, r2, cond, target));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::MoveRegLocal(0, loc), FastInstr::LoadFloat(0)) => {
                        fused.push(FastInstr::LocalLoadFloat(loc));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::MoveRegGlobal(0, addr), FastInstr::LoadFloat(0)) => {
                        fused.push(FastInstr::GlobalLoadFloat(addr));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::MoveRegConst(0, bits), FastInstr::LoadFloat(0)) => {
                        fused.push(FastInstr::ConstLoadFloat(bits));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::StoreFloat(0), FastInstr::MoveLocalReg(loc, 0)) => {
                        fused.push(FastInstr::StoreFloatLocal(loc));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    (FastInstr::StoreFloat(0), FastInstr::MoveGlobalReg(addr, 0)) => {
                        fused.push(FastInstr::StoreFloatGlobal(addr));
                        old_to_new[i + 1] = fused.len() - 1;
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            fused.push(fast[i]);
            i += 1;
        }
        old_to_new[n_orig] = fused.len();
        for fi in &mut fused {
            match fi {
                FastInstr::Jump(t)
                | FastInstr::CallLocal(t)
                | FastInstr::JumpC { target: t, .. }
                | FastInstr::JumpOrNz { target: t, .. }
                | FastInstr::Jcc { target: t, .. }
                | FastInstr::FSetEaxJumpF(_, t)
                | FastInstr::CmpRegConstJcc(_, _, _, t)
                | FastInstr::CmpRegRegJcc(_, _, _, t) => {
                    *t = old_to_new[(*t).min(n_orig)];
                }
                _ => {}
            }
        }
        for v in addr_to_ir.values_mut() {
            *v = old_to_new[(*v).min(n_orig)];
        }
        entry_pc = old_to_new[entry_pc.min(n_orig)];

        // Pack into dense 8-byte `Bc` stream + out-of-line `ExtInstr` pool + `OP_HALT` sentinel.
        let mut bc = Vec::with_capacity(fused.len() + 1);
        let mut ext: Vec<ExtInstr> = Vec::new();
        let mut push_ext = |e: ExtInstr| -> Bc {
            let idx = ext.len() as u32;
            ext.push(e);
            Bc::new(OP_EXT, 0, 0, 0, idx)
        };
        for fi in fused {
            let enc = match fi {
                FastInstr::Enter(mf) => Bc::new(OP_ENTER, 0, 0, 0, mf as u32),
                FastInstr::Leave(ps) => Bc::new(OP_LEAVE, 0, 0, 0, ps as u32),
                FastInstr::Ret => Bc::new(OP_RET, 0, 0, 0, 0),
                FastInstr::FixEsp(d) => Bc::new(OP_FIX_ESP, 0, 0, 0, d as u32),
                FastInstr::CallLocal(t) => Bc::new(OP_CALL_LOCAL, 0, 0, 0, t as u32),
                FastInstr::CallForeign(fid) => Bc::new(OP_CALL_FOREIGN, 0, 0, 0, fid as u32),
                FastInstr::CallReg(r) => Bc::new(OP_CALL_REG, r, 0, 0, 0),
                FastInstr::BbObjLoad => Bc::new(OP_BB_OBJ_LOAD, 0, 0, 0, 0),
                FastInstr::BbFieldPtrAdd => Bc::new(OP_BB_FIELD_PTR_ADD, 0, 0, 0, 0),
                FastInstr::BbObjCompare => Bc::new(OP_BB_OBJ_COMPARE, 0, 0, 0, 0),
                FastInstr::BbObjStore => Bc::new(OP_BB_OBJ_STORE, 0, 0, 0, 0),
                FastInstr::BbObjRelease => Bc::new(OP_BB_OBJ_RELEASE, 0, 0, 0, 0),
                FastInstr::BbObjNext => Bc::new(OP_BB_OBJ_NEXT, 0, 0, 0, 0),
                FastInstr::BbObjEachFirst => Bc::new(OP_BB_OBJ_EACH_FIRST, 0, 0, 0, 0),
                FastInstr::BbObjEachNext => Bc::new(OP_BB_OBJ_EACH_NEXT, 0, 0, 0, 0),
                FastInstr::BbObjEachFirst2 => Bc::new(OP_BB_OBJ_EACH_FIRST2, 0, 0, 0, 0),
                FastInstr::BbObjEachNext2 => Bc::new(OP_BB_OBJ_EACH_NEXT2, 0, 0, 0, 0),
                FastInstr::BbStrConst => Bc::new(OP_BB_STR_CONST, 0, 0, 0, 0),
                FastInstr::BbStrLoad => Bc::new(OP_BB_STR_LOAD, 0, 0, 0, 0),
                FastInstr::BbStrRelease => Bc::new(OP_BB_STR_RELEASE, 0, 0, 0, 0),
                FastInstr::BbStrStore => Bc::new(OP_BB_STR_STORE, 0, 0, 0, 0),
                FastInstr::BbObjToHandle => Bc::new(OP_BB_OBJ_TO_HANDLE, 0, 0, 0, 0),
                FastInstr::BbObjFromHandle => Bc::new(OP_BB_OBJ_FROM_HANDLE, 0, 0, 0, 0),
                FastInstr::Jump(t) => Bc::new(OP_JUMP, 0, 0, 0, t as u32),
                FastInstr::JumpC {
                    reg,
                    jump_if_true,
                    target,
                } => Bc::new(OP_JUMP_C, reg, u8::from(jump_if_true), 0, target as u32),
                FastInstr::JumpOrNz { reg, target } => Bc::new(OP_JUMP_OR_NZ, reg, 0, 0, target as u32),
                FastInstr::JumpGe { lhs, rhs } => Bc::new(OP_JUMP_GE, lhs, rhs, 0, 0),
                FastInstr::Jcc { cond, target } => Bc::new(OP_JCC, cond_code(cond), 0, 0, target as u32),
                FastInstr::SetEax(cond) => Bc::new(OP_SET_EAX, cond_code(cond), 0, 0, 0),
                FastInstr::PushReg(r, off) => Bc::new(OP_PUSH_REG, r, 0, 0, off as u32),
                FastInstr::PopReg(r, off) => Bc::new(OP_POP_REG, r, 0, 0, off as u32),
                FastInstr::MoveRegReg(d, s) => Bc::new(OP_MOVE_REG_REG, d, s, 0, 0),
                FastInstr::MoveRegConst(d, c) => Bc::new(OP_MOVE_REG_CONST, d, 0, 0, c),
                FastInstr::MoveRegLocal(d, o) => Bc::new(OP_MOVE_REG_LOCAL, d, 0, 0, o as u32),
                FastInstr::MoveLocalReg(o, s) => Bc::new(OP_MOVE_LOCAL_REG, s, 0, 0, o as u32),
                FastInstr::MoveRegArg(d, o) => Bc::new(OP_MOVE_REG_ARG, d, 0, 0, o as u32),
                FastInstr::MoveArgReg(o, s) => Bc::new(OP_MOVE_ARG_REG, s, 0, 0, o as u32),
                FastInstr::MoveArgConst(o, c) => {
                    if (0..=255).contains(&o) {
                        Bc::new(OP_MOVE_ARG_CONST, o as u8, 0, 0, c)
                    } else {
                        push_ext(ExtInstr::MoveArgConst(o, c))
                    }
                }
                FastInstr::MoveRegGlobal(d, a) => Bc::new(OP_MOVE_REG_GLOBAL, d, 0, 0, a),
                FastInstr::MoveGlobalReg(a, s) => Bc::new(OP_MOVE_GLOBAL_REG, s, 0, 0, a),
                FastInstr::MoveRegPtr(d, s) => Bc::new(OP_MOVE_REG_PTR, d, s, 0, 0),
                FastInstr::MovePtrReg(d, s) => Bc::new(OP_MOVE_PTR_REG, d, s, 0, 0),
                FastInstr::AddRegConst(d, c) => Bc::new(OP_ADD_REG_CONST, d, 0, 0, c),
                FastInstr::AddRegReg(d, s) => Bc::new(OP_ADD_REG_REG, d, s, 0, 0),
                FastInstr::SubRegConst(d, c) => Bc::new(OP_SUB_REG_CONST, d, 0, 0, c),
                FastInstr::SubRegReg(d, s) => Bc::new(OP_SUB_REG_REG, d, s, 0, 0),
                FastInstr::MulRegReg(d, s) => Bc::new(OP_MUL_REG_REG, d, s, 0, 0),
                FastInstr::CmpRegConst(r, c) => Bc::new(OP_CMP_REG_CONST, r, 0, 0, c),
                FastInstr::CmpRegReg(a, b) => Bc::new(OP_CMP_REG_REG, a, b, 0, 0),
                FastInstr::SwapReg(r1, r2) => Bc::new(OP_SWAP_REG, r1, r2, 0, 0),
                FastInstr::LeaLocal(r, d) => Bc::new(OP_LEA_LOCAL, r, 0, 0, d as u32),
                FastInstr::LeaArg(r, d) => Bc::new(OP_LEA_ARG, r, 0, 0, d as u32),
                FastInstr::Neg(r) => Bc::new(OP_NEG, r, 0, 0, 0),
                FastInstr::PowTwo(r) => Bc::new(OP_POW_TWO, r, 0, 0, 0),
                FastInstr::Abs(r) => Bc::new(OP_ABS, r, 0, 0, 0),
                FastInstr::Sgn(r) => Bc::new(OP_SGN, r, 0, 0, 0),
                FastInstr::Div => Bc::new(OP_DIV, 0, 0, 0, 0),
                FastInstr::Mod(d, s) => Bc::new(OP_MOD, d, s, 0, 0),
                FastInstr::Shift(op, r, count) => {
                    let sop = match op {
                        IrShiftOp::Shl => 0,
                        IrShiftOp::Shr => 1,
                        IrShiftOp::Sar => 2,
                    };
                    match count {
                        ShiftCount::Imm(n) => Bc::new(OP_SHIFT, sop, r, 0, (n & 31) as u32),
                        ShiftCount::Cl => Bc::new(OP_SHIFT, sop, r, 1, 0),
                    }
                }
                FastInstr::CastFloatToInt(r) => Bc::new(OP_CAST_F2I, r, 0, 0, 0),
                FastInstr::CastIntToFloat(r) => Bc::new(OP_CAST_I2F, r, 0, 0, 0),
                FastInstr::LoadFloat(r) => Bc::new(OP_LOAD_FLOAT, r, 0, 0, 0),
                FastInstr::StoreFloat(r) => Bc::new(OP_STORE_FLOAT, r, 0, 0, 0),
                FastInstr::FpUnOp(op) => {
                    let u = match op {
                        IrFpUnOp::FNeg => 0,
                        IrFpUnOp::FAbs => 1,
                        IrFpUnOp::FPowTwo => 2,
                    };
                    Bc::new(OP_FP_UNOP, u, 0, 0, 0)
                }
                FastInstr::FpBinOp(op) => {
                    let b = match op {
                        IrFpBinOp::FAdd => 0,
                        IrFpBinOp::FMul => 1,
                        IrFpBinOp::FSubR => 2,
                        IrFpBinOp::FSub => 3,
                        IrFpBinOp::FDivR => 4,
                        IrFpBinOp::FDiv => 5,
                    };
                    Bc::new(OP_FP_BINOP, b, 0, 0, 0)
                }
                FastInstr::FSetEax(cond) => Bc::new(OP_FSET_EAX, cond_code(cond), 0, 0, 0),
                FastInstr::FSgn => Bc::new(OP_FSGN, 0, 0, 0, 0),
                FastInstr::ObjFieldPtr(src, off) => Bc::new(OP_OBJ_FIELD_PTR, src, 0, 0, off),
                FastInstr::ObjFieldLoad(src, off) => Bc::new(OP_OBJ_FIELD_LOAD, src, 0, 0, off),
                FastInstr::ObjFieldFloat(src, off) => Bc::new(OP_OBJ_FIELD_FLOAT, src, 0, 0, off),
                FastInstr::GlobalObjFieldLoad(addr, off) => {
                    if off <= 0xFFFF {
                        Bc::new(OP_GLOBAL_OBJ_FIELD_LOAD, 0, (off & 0xFF) as u8, (off >> 8) as u8, addr)
                    } else {
                        push_ext(ExtInstr::GlobalObjFieldLoad(addr, off))
                    }
                }
                FastInstr::GlobalObjFieldFloat(addr, off) => {
                    if off <= 0xFFFF {
                        Bc::new(OP_GLOBAL_OBJ_FIELD_FLOAT, 0, (off & 0xFF) as u8, (off >> 8) as u8, addr)
                    } else {
                        push_ext(ExtInstr::GlobalObjFieldFloat(addr, off))
                    }
                }
                FastInstr::LocalObjFieldLoad(loc, off) => {
                    if off <= 0xFFFF {
                        Bc::new(OP_LOCAL_OBJ_FIELD_LOAD, 0, (off & 0xFF) as u8, (off >> 8) as u8, loc as u32)
                    } else {
                        push_ext(ExtInstr::LocalObjFieldLoad(loc, off))
                    }
                }
                FastInstr::LocalObjFieldFloat(loc, off) => {
                    if off <= 0xFFFF {
                        Bc::new(OP_LOCAL_OBJ_FIELD_FLOAT, 0, (off & 0xFF) as u8, (off >> 8) as u8, loc as u32)
                    } else {
                        push_ext(ExtInstr::LocalObjFieldFloat(loc, off))
                    }
                }
                FastInstr::FSetEaxJumpF(cond, target) => {
                    Bc::new(OP_FSET_EAX_JUMPF, cond_code(cond), 0, 0, target as u32)
                }
                FastInstr::CmpRegConstJcc(r, c, cond, target) => {
                    let ci = c as i32;
                    if (-128..=127).contains(&ci) {
                        Bc::new(OP_CMP_REG_I8_JCC, r, cond_code(cond), (ci as i8) as u8, target as u32)
                    } else {
                        push_ext(ExtInstr::CmpRegConstJcc(r, c, cond_code(cond), target as u32))
                    }
                }
                FastInstr::CmpRegRegJcc(r1, r2, cond, target) => {
                    Bc::new(OP_CMP_REG_REG_JCC, r1, r2, cond_code(cond), target as u32)
                }
                FastInstr::LocalLoadFloat(loc) => Bc::new(OP_LOCAL_LOAD_FLOAT, 0, 0, 0, loc as u32),
                FastInstr::GlobalLoadFloat(addr) => Bc::new(OP_GLOBAL_LOAD_FLOAT, 0, 0, 0, addr),
                FastInstr::ConstLoadFloat(bits) => Bc::new(OP_CONST_LOAD_FLOAT, 0, 0, 0, bits),
                FastInstr::StoreFloatLocal(loc) => Bc::new(OP_STORE_FLOAT_LOCAL, 0, 0, 0, loc as u32),
                FastInstr::StoreFloatGlobal(addr) => Bc::new(OP_STORE_FLOAT_GLOBAL, 0, 0, 0, addr),
                FastInstr::Move(d, s) => push_ext(ExtInstr::Move(d, s)),
                FastInstr::BinOp(op, d, s) => push_ext(ExtInstr::BinOp(op, d, s)),
                FastInstr::Cmp(l, r) => push_ext(ExtInstr::Cmp(l, r)),
            };
            bc.push(enc);
        }
        // Sentinel terminates the loop cleanly with zero `pc < bc.len()` check per instruction!
        bc.push(Bc::new(OP_HALT, 0, 0, 0, 0));

        let mem = VmMem::new(module, &sym_addrs);
        let mut vk = VkRenderer::new(cfg.width, cfg.height, cfg.headless, cfg.validation)?;
        vk.tonemap_mode = cfg.tonemap;
        vk.hdr_exposure = cfg.exposure;
        vk.aa_mode = cfg.aa_mode;
        vk.ssao_mode = cfg.ssao_mode;
        vk.set_render_config(cfg.render_path, cfg.msaa_samples)?;
        let mut scene = SceneState::new(cfg.width, cfg.height);
        if let Some(ref pak_path) = cfg.pak {
            let arc = std::sync::Arc::new(crate::pak::PakArchive::open(pak_path)?);
            let sum = arc.summary();
            eprintln!(
                "[PAK] Mounted '{}' ({:.1}MB / {:.1}MB raw, codec={}, {} entries: {} BCn tex, {} rmesh, {} b3d, {} raw)",
                pak_path.display(),
                sum.file_bytes as f64 / (1024.0 * 1024.0),
                sum.raw_total_bytes as f64 / (1024.0 * 1024.0),
                sum.codec.label(),
                sum.entry_count,
                sum.cooked_textures,
                sum.cooked_rmeshes,
                sum.cooked_b3ds,
                sum.raw_files,
            );
            scene.pak = Some(arc);
        }
        let api = StdApiState::new(cfg.game_dir.clone(), cfg.headless);
        let mut input = InputState::new(cfg.width, cfg.height, cfg.events.clone());
        input.begin_frame(0);
        let mut vm = Self {
            bc,
            ext,
            foreigns,
            pc: entry_pc,
            regs: [0; 6],
            esp: STACK_TOP - 64,
            ebp: STACK_TOP - 64,
            flags: Flags::default(),
            fpu: FpuStack::new(),
            call_stack: vec![usize::MAX],
            addr_to_ir,
            mem,
            userlibs: UserLibsState::default(),
            scene,
            api,
            vk,
            input,
            cfg,
            halted: false,
            steps: 0,
        };
        vm.esp = vm.esp.wrapping_sub(4);
        vm.mem.write_stack_u32(vm.esp, 0xDEAD_0000);
        Ok(vm)
    }

    /// Executes the Blitz3D program until `End`, `max_frames` rendered, or `max_steps` reached.
    #[cfg(feature = "decompiler")]
    pub fn run(&mut self) -> Result<(), String> {
        let mut call_depth = 0usize;
        let max_steps = self.cfg.max_steps;
        let max_frames = self.cfg.max_frames;
        let trace_calls = self.cfg.trace_calls;

        // Register-resident VM hot state: eliminates per-instruction self.pc / self.steps
        // store-to-load forwarding stalls and `pc < len` bounds checks!
        let mut pc = self.pc;
        let mut regs = self.regs;
        let mut esp = self.esp;
        let mut ebp = self.ebp;
        let mut flags = self.flags;
        let mut fpu = self.fpu;
        let mut steps = self.steps;
        let mut block_start = pc;
        let mut halted = self.halted;

        let bc_ptr = self.bc.as_ptr();
        let ext_ptr = self.ext.as_ptr();

        macro_rules! reg {
            ($idx:expr) => {
                // SAFETY: `reg_idx` only ever produces 0..=5.
                unsafe { *regs.get_unchecked($idx as usize) }
            };
        }
        macro_rules! reg_mut {
            ($idx:expr) => {
                // SAFETY: `reg_idx` only ever produces 0..=5.
                unsafe { regs.get_unchecked_mut($idx as usize) }
            };
        }
        macro_rules! jump_to {
            ($target:expr) => {{
                steps += (pc - block_start) as u64;
                let t = $target;
                let back = t <= pc;
                pc = t;
                block_start = t;
                if back && max_steps > 0 && steps >= max_steps {
                    break;
                }
            }};
        }

        if !halted {
        loop {
            // SAFETY: every valid jump target is in `0..self.bc.len()` and `bc` ends with `OP_HALT`.
            let ins = unsafe { *bc_ptr.add(pc) };
            pc += 1;

            match ins.op {
                OP_HALT => {
                    steps += (pc - block_start) as u64;
                    halted = true;
                    break;
                }
                OP_ENTER => {
                    esp = esp.wrapping_sub(16);
                    self.mem.write_stack_u32(esp.wrapping_add(12), regs[1]);
                    self.mem.write_stack_u32(esp.wrapping_add(8), regs[5]);
                    self.mem.write_stack_u32(esp.wrapping_add(4), regs[4]);
                    self.mem.write_stack_u32(esp, ebp);
                    ebp = esp;
                    esp = esp.wrapping_sub(ins.imm);
                }
                OP_LEAVE => {
                    steps += (pc - block_start) as u64;
                    let old_ebp = ebp;
                    ebp = self.mem.read_stack_u32(old_ebp);
                    regs[4] = self.mem.read_stack_u32(old_ebp.wrapping_add(4));
                    regs[5] = self.mem.read_stack_u32(old_ebp.wrapping_add(8));
                    regs[1] = self.mem.read_stack_u32(old_ebp.wrapping_add(12));
                    esp = old_ebp.wrapping_add(20).wrapping_add(ins.imm);
                    call_depth = call_depth.saturating_sub(1);
                    match self.call_stack.pop() {
                        Some(usize::MAX) | None => {
                            halted = true;
                            break;
                        }
                        Some(ret_pc) => {
                            pc = ret_pc;
                            block_start = ret_pc;
                        }
                    }
                    if (max_steps > 0 && steps >= max_steps)
                        || (max_frames > 0 && self.vk.frames_rendered >= max_frames)
                    {
                        break;
                    }
                }
                OP_RET => {
                    steps += (pc - block_start) as u64;
                    esp = esp.wrapping_add(4);
                    match self.call_stack.pop() {
                        Some(usize::MAX) | None => {
                            halted = true;
                            break;
                        }
                        Some(ret_pc) => {
                            pc = ret_pc;
                            block_start = ret_pc;
                        }
                    }
                }
                OP_FIX_ESP => {
                    esp = esp.wrapping_add(ins.imm);
                }
                OP_CALL_LOCAL => {
                    steps += (pc - block_start) as u64;
                    self.call_stack.push(pc);
                    esp = esp.wrapping_sub(4);
                    self.mem.write_stack_u32(esp, 0xDEAD_1000);
                    pc = ins.imm as usize;
                    block_start = pc;
                    call_depth += 1;
                }
                OP_CALL_FOREIGN => {
                    steps += (pc - block_start) as u64;
                    block_start = pc;
                    let entry = &self.foreigns[ins.imm as usize];
                    if trace_calls {
                        eprintln!("[Call depth={call_depth}] {}", entry.raw);
                    }
                    let mut args = [0u32; 16];
                    for (i, slot) in args.iter_mut().enumerate().take(entry.arg_count.min(16)) {
                        *slot = self.mem.read_stack_u32(esp.wrapping_add((i * 4) as u32));
                    }
                    if entry.is_bbcore
                        && let Some((eax, fpu_res, pop_bytes)) =
                            self.mem.dispatch_bbcore(&entry.raw, &args, &mut self.userlibs)
                    {
                        regs[0] = eax;
                        if let Some(fv) = fpu_res {
                            fpu.push(fv as f64);
                        }
                        esp = esp.wrapping_add(pop_bytes);
                    } else {
                        let (eax, fpu_res, pop_bytes, should_halt) =
                            self.api.dispatch_foreign_resolved(
                                &entry.short,
                                entry.ret_kind,
                                entry.arg_sig,
                                entry.has_str_arg,
                                &args,
                                &mut self.mem,
                                &mut self.scene,
                                &mut self.vk,
                                &mut self.input,
                                &self.cfg,
                            );
                        regs[0] = eax;
                        if let Some(fv) = fpu_res {
                            fpu.push(fv as f64);
                        }
                        esp = esp.wrapping_add(pop_bytes);
                        if should_halt {
                            halted = true;
                            break;
                        }
                    }
                    if !self.scene.pending_destructors.is_empty()
                        && let Some((fn_addr, ent_id)) = self.scene.pending_destructors.pop()
                        && let Some(&target_ir) = self.addr_to_ir.get(&fn_addr)
                    {
                        esp = esp.wrapping_sub(8);
                        self.mem.write_stack_u32(esp.wrapping_add(4), ent_id);
                        self.mem.write_stack_u32(esp, 0xDEAD_CB00);
                        self.call_stack.push(pc);
                        pc = target_ir;
                        block_start = pc;
                        call_depth += 1;
                    }
                    if (max_steps > 0 && steps >= max_steps)
                        || (max_frames > 0 && self.vk.frames_rendered >= max_frames)
                    {
                        break;
                    }
                }
                OP_CALL_REG => {
                    let target_addr = reg!(ins.a);
                    if (target_addr & 0xFF00_0000) == 0xFF00_0000 {
                        let mut args = [0u32; 16];
                        for (i, slot) in args.iter_mut().enumerate().take(12) {
                            *slot = self.mem.read_stack_u32(esp.wrapping_add((i * 4) as u32));
                        }
                        let (eax, fpu_res, pop_bytes) = self.userlibs.dispatch(
                            target_addr,
                            &args,
                            &mut self.mem,
                            &self.cfg.game_dir,
                            self.scene.pak.as_deref(),
                        );
                        regs[0] = eax;
                        if let Some(fv) = fpu_res {
                            fpu.push(fv as f64);
                        }
                        esp = esp.wrapping_add(pop_bytes);
                    } else if let Some(&target_ir) = self.addr_to_ir.get(&target_addr) {
                        steps += (pc - block_start) as u64;
                        self.call_stack.push(pc);
                        esp = esp.wrapping_sub(4);
                        self.mem.write_stack_u32(esp, 0xDEAD_2000);
                        pc = target_ir;
                        block_start = pc;
                        call_depth += 1;
                    }
                }
                OP_BB_OBJ_LOAD => {
                    let obj = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    regs[0] = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                }
                OP_BB_FIELD_PTR_ADD => {
                    let fields = self.mem.read_stack_u32(esp);
                    let off = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    regs[0] = if fields != 0 {
                        fields.wrapping_add(off)
                    } else {
                        self.mem.write_u32(crate::runtime::bbcore::DUMMY_PTR_ADDR, 0);
                        crate::runtime::bbcore::DUMMY_PTR_ADDR
                    };
                }
                OP_BB_OBJ_COMPARE => {
                    let a0 = self.mem.read_stack_u32(esp);
                    let a1 = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    let f1 = if a0 != 0 { self.mem.read_u32(a0) } else { 0 };
                    let f2 = if a1 != 0 { self.mem.read_u32(a1) } else { 0 };
                    regs[0] = u32::from(f1 != f2);
                }
                OP_BB_OBJ_STORE => {
                    let a0 = self.mem.read_stack_u32(esp);
                    let a1 = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    self.mem.bb_obj_store(a0, a1);
                    regs[0] = 0;
                }
                OP_BB_OBJ_RELEASE => {
                    let a0 = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    self.mem.bb_obj_release(a0);
                    regs[0] = 0;
                }
                OP_BB_OBJ_NEXT => {
                    let a0 = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    regs[0] = self.mem.bb_obj_next(a0);
                }
                OP_BB_OBJ_EACH_FIRST => {
                    let var = self.mem.read_stack_u32(esp);
                    let ty = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    self.mem.ensure_obj_type_init(ty);
                    let first = self.mem.bb_obj_next(ty + 4);
                    self.mem.bb_obj_store(var, first);
                    regs[0] = u32::from(first != 0);
                }
                OP_BB_OBJ_EACH_NEXT => {
                    let var = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    let cur = self.mem.read_u32(var);
                    let next = self.mem.bb_obj_next(cur);
                    self.mem.bb_obj_store(var, next);
                    regs[0] = u32::from(next != 0);
                }
                OP_BB_OBJ_EACH_FIRST2 => {
                    let var = self.mem.read_stack_u32(esp);
                    let ty = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    self.mem.ensure_obj_type_init(ty);
                    let first = self.mem.bb_obj_next(ty + 4);
                    self.mem.write_u32(var, first);
                    regs[0] = u32::from(first != 0);
                }
                OP_BB_OBJ_EACH_NEXT2 => {
                    let var = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    let cur = self.mem.read_u32(var);
                    let next = self.mem.bb_obj_next(cur);
                    self.mem.write_u32(var, next);
                    regs[0] = u32::from(next != 0);
                }
                OP_BB_STR_CONST => {
                    let p = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    let s = self.mem.read_cstr(p);
                    regs[0] = self.mem.alloc_str(s);
                }
                OP_BB_STR_LOAD => {
                    let var_ptr = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    let handle = self.mem.read_u32(var_ptr);
                    let s = self.mem.get_str(handle).to_owned();
                    regs[0] = self.mem.alloc_str(s);
                }
                OP_BB_STR_RELEASE => {
                    let handle = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    self.mem.release_str(handle);
                    regs[0] = 0;
                }
                OP_BB_STR_STORE => {
                    let var_ptr = self.mem.read_stack_u32(esp);
                    let new_h = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    let old = self.mem.read_u32(var_ptr);
                    self.mem.release_str(old);
                    self.mem.write_u32(var_ptr, new_h);
                    regs[0] = 0;
                }
                OP_BB_OBJ_TO_HANDLE => {
                    let obj = self.mem.read_stack_u32(esp);
                    esp = esp.wrapping_add(4);
                    regs[0] = self.mem.bb_obj_to_handle(obj) as u32;
                }
                OP_BB_OBJ_FROM_HANDLE => {
                    let h = self.mem.read_stack_u32(esp) as i32;
                    let ty = self.mem.read_stack_u32(esp.wrapping_add(4));
                    esp = esp.wrapping_add(8);
                    regs[0] = self.mem.bb_obj_from_handle(h, ty);
                }
                OP_JUMP => {
                    jump_to!(ins.imm as usize);
                }
                OP_JUMP_C => {
                    let v = reg!(ins.a);
                    if (v != 0) == (ins.b != 0) {
                        jump_to!(ins.imm as usize);
                    }
                }
                OP_JUMP_OR_NZ => {
                    if reg!(ins.a) != 0 {
                        jump_to!(ins.imm as usize);
                    }
                }
                OP_JUMP_GE => {}
                OP_JCC => {
                    if flags.eval(ins.a) {
                        jump_to!(ins.imm as usize);
                    }
                }
                OP_SET_EAX => {
                    regs[0] = u32::from(flags.eval(ins.a));
                }
                OP_PUSH_REG => {
                    self.mem.write_stack_u32(ebp.wrapping_sub(ins.imm), reg!(ins.a));
                }
                OP_POP_REG => {
                    *reg_mut!(ins.a) = self.mem.read_stack_u32(ebp.wrapping_sub(ins.imm));
                }
                OP_MOVE_REG_REG => {
                    *reg_mut!(ins.a) = reg!(ins.b);
                }
                OP_MOVE_REG_CONST => {
                    *reg_mut!(ins.a) = ins.imm;
                }
                OP_MOVE_REG_LOCAL => {
                    *reg_mut!(ins.a) = self.mem.read_stack_u32(ebp.wrapping_sub(ins.imm));
                }
                OP_MOVE_LOCAL_REG => {
                    self.mem.write_stack_u32(ebp.wrapping_sub(ins.imm), reg!(ins.a));
                }
                OP_MOVE_REG_ARG => {
                    *reg_mut!(ins.a) = self.mem.read_stack_u32(esp.wrapping_add(ins.imm));
                }
                OP_MOVE_ARG_REG => {
                    self.mem.write_stack_u32(esp.wrapping_add(ins.imm), reg!(ins.a));
                }
                OP_MOVE_ARG_CONST => {
                    self.mem.write_stack_u32(esp.wrapping_add(ins.a as u32), ins.imm);
                }
                OP_MOVE_REG_GLOBAL => {
                    *reg_mut!(ins.a) = self.mem.read_image_u32(ins.imm);
                }
                OP_MOVE_GLOBAL_REG => {
                    self.mem.write_image_u32(ins.imm, reg!(ins.a));
                }
                OP_MOVE_REG_PTR => {
                    *reg_mut!(ins.a) = self.mem.read_u32(reg!(ins.b));
                }
                OP_MOVE_PTR_REG => {
                    self.mem.write_u32(reg!(ins.a), reg!(ins.b));
                }
                OP_ADD_REG_CONST => {
                    let r = reg_mut!(ins.a);
                    *r = r.wrapping_add(ins.imm);
                }
                OP_ADD_REG_REG => {
                    let v = reg!(ins.b);
                    let r = reg_mut!(ins.a);
                    *r = r.wrapping_add(v);
                }
                OP_SUB_REG_CONST => {
                    let r = reg_mut!(ins.a);
                    *r = r.wrapping_sub(ins.imm);
                }
                OP_SUB_REG_REG => {
                    let v = reg!(ins.b);
                    let r = reg_mut!(ins.a);
                    *r = r.wrapping_sub(v);
                }
                OP_MUL_REG_REG => {
                    let v = reg!(ins.b) as i32;
                    let r = reg_mut!(ins.a);
                    *r = (*r as i32).wrapping_mul(v) as u32;
                }
                OP_CMP_REG_CONST => {
                    flags.set_cmp(reg!(ins.a), ins.imm);
                }
                OP_CMP_REG_REG => {
                    flags.set_cmp(reg!(ins.a), reg!(ins.b));
                }
                OP_SWAP_REG => {
                    regs.swap(ins.a as usize, ins.b as usize);
                }
                OP_LEA_LOCAL => {
                    *reg_mut!(ins.a) = ebp.wrapping_sub(ins.imm);
                }
                OP_LEA_ARG => {
                    *reg_mut!(ins.a) = esp.wrapping_add(ins.imm);
                }
                OP_NEG => {
                    let r = reg_mut!(ins.a);
                    *r = (*r as i32).wrapping_neg() as u32;
                }
                OP_POW_TWO => {
                    let v = reg!(ins.a) as i32;
                    *reg_mut!(ins.a) = v.wrapping_mul(v) as u32;
                }
                OP_ABS => {
                    let v = reg!(ins.a) as i32;
                    *reg_mut!(ins.a) = v.wrapping_abs() as u32;
                    regs[3] = (v >> 31) as u32;
                }
                OP_SGN => {
                    let v = reg!(ins.a) as i32;
                    let s = if v > 0 { 1 } else if v < 0 { -1 } else { 0 };
                    *reg_mut!(ins.a) = s as u32;
                    regs[3] = s as u32;
                }
                OP_DIV => {
                    let a = regs[0] as i32;
                    let b = regs[2] as i32;
                    if b != 0 {
                        regs[0] = a.wrapping_div(b) as u32;
                        regs[3] = a.wrapping_rem(b) as u32;
                    } else {
                        regs[0] = 0;
                        regs[3] = 0;
                    }
                }
                OP_MOD => {
                    let a = regs[0] as i32;
                    let b = reg!(ins.b) as i32;
                    let rem = if b != 0 { a.wrapping_rem(b) } else { 0 };
                    *reg_mut!(ins.a) = rem as u32;
                    regs[3] = rem as u32;
                }
                OP_SHIFT => {
                    let sh = if ins.c != 0 { regs[2] & 31 } else { ins.imm };
                    let v = reg!(ins.b);
                    *reg_mut!(ins.b) = match ins.a {
                        0 => v.wrapping_shl(sh),
                        1 => v.wrapping_shr(sh),
                        _ => ((v as i32).wrapping_shr(sh)) as u32,
                    };
                }
                OP_CAST_F2I => {
                    let v = fpu.pop();
                    *reg_mut!(ins.a) = (v.round() as i32) as u32;
                }
                OP_CAST_I2F => {
                    fpu.push((reg!(ins.a) as i32) as f64);
                }
                OP_LOAD_FLOAT => {
                    fpu.push(f32::from_bits(reg!(ins.a)) as f64);
                }
                OP_STORE_FLOAT => {
                    *reg_mut!(ins.a) = (fpu.pop() as f32).to_bits();
                }
                OP_FP_UNOP => {
                    let top = fpu.st0_mut();
                    match ins.a {
                        0 => *top = -*top,
                        1 => *top = top.abs(),
                        _ => *top = (*top) * (*top),
                    }
                }
                OP_FP_BINOP => {
                    let st0 = fpu.pop() as f32;
                    let st1 = fpu.pop() as f32;
                    let r: f32 = match ins.a {
                        0 => st1 + st0,
                        1 => st1 * st0,
                        2 => st0 - st1,
                        3 => st1 - st0,
                        4 => if st1 == 0.0 { 0.0 } else { st0 / st1 },
                        _ => if st0 == 0.0 { 0.0 } else { st1 / st0 },
                    };
                    fpu.push(r as f64);
                }
                OP_FSET_EAX => {
                    let st0 = fpu.pop();
                    let st1 = fpu.pop();
                    let res = match ins.a {
                        0 => st0 == st1,
                        1 => st0 != st1,
                        2 => st0 < st1,
                        3 => st0 > st1,
                        4 => st0 <= st1,
                        _ => st0 >= st1,
                    };
                    regs[0] = u32::from(res);
                }
                OP_FSGN => {
                    let v = fpu.pop();
                    let s = if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
                    fpu.push(s);
                }
                // --- Fused 8-byte superinstructions ---
                OP_OBJ_FIELD_PTR => {
                    esp = esp.wrapping_add(12);
                    let obj = reg!(ins.a);
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    regs[0] = if fields != 0 {
                        fields.wrapping_add(ins.imm)
                    } else {
                        self.mem.write_u32(crate::runtime::bbcore::DUMMY_PTR_ADDR, 0);
                        crate::runtime::bbcore::DUMMY_PTR_ADDR
                    };
                }
                OP_OBJ_FIELD_LOAD => {
                    esp = esp.wrapping_add(12);
                    let obj = reg!(ins.a);
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    regs[0] = if fields != 0 {
                        self.mem.read_u32(fields.wrapping_add(ins.imm))
                    } else {
                        0
                    };
                }
                OP_OBJ_FIELD_FLOAT => {
                    esp = esp.wrapping_add(12);
                    let obj = reg!(ins.a);
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    let val = if fields != 0 {
                        self.mem.read_u32(fields.wrapping_add(ins.imm))
                    } else {
                        0
                    };
                    regs[0] = val;
                    fpu.push(f32::from_bits(val) as f64);
                }
                OP_GLOBAL_OBJ_FIELD_LOAD => {
                    let off = (ins.b as u32) | ((ins.c as u32) << 8);
                    let obj = self.mem.read_image_u32(ins.imm);
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    regs[0] = if fields != 0 {
                        self.mem.read_u32(fields.wrapping_add(off))
                    } else {
                        0
                    };
                }
                OP_GLOBAL_OBJ_FIELD_FLOAT => {
                    let off = (ins.b as u32) | ((ins.c as u32) << 8);
                    let obj = self.mem.read_image_u32(ins.imm);
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    let val = if fields != 0 {
                        self.mem.read_u32(fields.wrapping_add(off))
                    } else {
                        0
                    };
                    regs[0] = val;
                    fpu.push(f32::from_bits(val) as f64);
                }
                OP_LOCAL_OBJ_FIELD_LOAD => {
                    let off = (ins.b as u32) | ((ins.c as u32) << 8);
                    let obj = self.mem.read_stack_u32(ebp.wrapping_sub(ins.imm));
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    regs[0] = if fields != 0 {
                        self.mem.read_u32(fields.wrapping_add(off))
                    } else {
                        0
                    };
                }
                OP_LOCAL_OBJ_FIELD_FLOAT => {
                    let off = (ins.b as u32) | ((ins.c as u32) << 8);
                    let obj = self.mem.read_stack_u32(ebp.wrapping_sub(ins.imm));
                    let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                    let val = if fields != 0 {
                        self.mem.read_u32(fields.wrapping_add(off))
                    } else {
                        0
                    };
                    regs[0] = val;
                    fpu.push(f32::from_bits(val) as f64);
                }
                OP_FSET_EAX_JUMPF => {
                    let st0 = fpu.pop();
                    let st1 = fpu.pop();
                    let res = match ins.a {
                        0 => st0 == st1,
                        1 => st0 != st1,
                        2 => st0 < st1,
                        3 => st0 > st1,
                        4 => st0 <= st1,
                        _ => st0 >= st1,
                    };
                    regs[0] = u32::from(res);
                    if !res {
                        jump_to!(ins.imm as usize);
                    }
                }
                OP_CMP_REG_I8_JCC => {
                    let c = (ins.c as i8) as i32 as u32;
                    flags.set_cmp(reg!(ins.a), c);
                    if flags.eval(ins.b) {
                        jump_to!(ins.imm as usize);
                    }
                }
                OP_CMP_REG_REG_JCC => {
                    flags.set_cmp(reg!(ins.a), reg!(ins.b));
                    if flags.eval(ins.c) {
                        jump_to!(ins.imm as usize);
                    }
                }
                OP_LOCAL_LOAD_FLOAT => {
                    let val = self.mem.read_stack_u32(ebp.wrapping_sub(ins.imm));
                    regs[0] = val;
                    fpu.push(f32::from_bits(val) as f64);
                }
                OP_GLOBAL_LOAD_FLOAT => {
                    let val = self.mem.read_image_u32(ins.imm);
                    regs[0] = val;
                    fpu.push(f32::from_bits(val) as f64);
                }
                OP_CONST_LOAD_FLOAT => {
                    regs[0] = ins.imm;
                    fpu.push(f32::from_bits(ins.imm) as f64);
                }
                OP_STORE_FLOAT_LOCAL => {
                    let bits = (fpu.pop() as f32).to_bits();
                    regs[0] = bits;
                    self.mem.write_stack_u32(ebp.wrapping_sub(ins.imm), bits);
                }
                OP_STORE_FLOAT_GLOBAL => {
                    let bits = (fpu.pop() as f32).to_bits();
                    regs[0] = bits;
                    self.mem.write_image_u32(ins.imm, bits);
                }
                OP_EXT => {
                    // SAFETY: `ins.imm` was produced by `push_ext` into `self.ext`.
                    let ex = unsafe { *ext_ptr.add(ins.imm as usize) };
                    match ex {
                        ExtInstr::Move(dst, src) => {
                            let v = read_op_raw(&self.mem, &regs, esp, ebp, src);
                            write_op_raw(&mut self.mem, &mut regs, esp, ebp, dst, v);
                        }
                        ExtInstr::BinOp(op, dst, src) => {
                            let a = read_op_raw(&self.mem, &regs, esp, ebp, dst);
                            let b = read_op_raw(&self.mem, &regs, esp, ebp, src);
                            let res = match op {
                                IrBinOp::Add => a.wrapping_add(b),
                                IrBinOp::Sub => a.wrapping_sub(b),
                                IrBinOp::Mul => (a as i32).wrapping_mul(b as i32) as u32,
                                IrBinOp::And => a & b,
                                IrBinOp::Or => a | b,
                                IrBinOp::Xor => a ^ b,
                            };
                            write_op_raw(&mut self.mem, &mut regs, esp, ebp, dst, res);
                        }
                        ExtInstr::Cmp(lhs, rhs) => {
                            let a = read_op_raw(&self.mem, &regs, esp, ebp, lhs);
                            let b = read_op_raw(&self.mem, &regs, esp, ebp, rhs);
                            flags.set_cmp(a, b);
                        }
                        ExtInstr::CmpRegConstJcc(r, c, cond, target) => {
                            flags.set_cmp(reg!(r), c);
                            if flags.eval(cond) {
                                jump_to!(target as usize);
                            }
                        }
                        ExtInstr::MoveArgConst(o, c) => {
                            self.mem.write_stack_u32(esp.wrapping_add(o as u32), c);
                        }
                        ExtInstr::GlobalObjFieldLoad(addr, off) => {
                            let obj = self.mem.read_image_u32(addr);
                            let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                            regs[0] = if fields != 0 {
                                self.mem.read_u32(fields.wrapping_add(off))
                            } else {
                                0
                            };
                        }
                        ExtInstr::GlobalObjFieldFloat(addr, off) => {
                            let obj = self.mem.read_image_u32(addr);
                            let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                            let val = if fields != 0 {
                                self.mem.read_u32(fields.wrapping_add(off))
                            } else {
                                0
                            };
                            regs[0] = val;
                            fpu.push(f32::from_bits(val) as f64);
                        }
                        ExtInstr::LocalObjFieldLoad(loc, off) => {
                            let obj = self.mem.read_stack_u32(ebp.wrapping_sub(loc as u32));
                            let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                            regs[0] = if fields != 0 {
                                self.mem.read_u32(fields.wrapping_add(off))
                            } else {
                                0
                            };
                        }
                        ExtInstr::LocalObjFieldFloat(loc, off) => {
                            let obj = self.mem.read_stack_u32(ebp.wrapping_sub(loc as u32));
                            let fields = if obj != 0 { self.mem.read_u32(obj) } else { 0 };
                            let val = if fields != 0 {
                                self.mem.read_u32(fields.wrapping_add(off))
                            } else {
                                0
                            };
                            regs[0] = val;
                            fpu.push(f32::from_bits(val) as f64);
                        }
                    }
                }
                // SAFETY: all `Bc::op` values emitted in `BlitzVm::new` are in `0..=83`.
                _ => unsafe { std::hint::unreachable_unchecked() },
            }
        }
        }
        self.pc = pc;
        self.regs = regs;
        self.esp = esp;
        self.ebp = ebp;
        self.flags = flags;
        self.fpu = fpu;
        self.steps = steps;
        self.halted = halted;
        if let Some(ref path) = self.cfg.dump_frame {
            self.vk.save_frame_png(path)?;
        }
        Ok(())
    }
}

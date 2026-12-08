//! Runtime bridge between `uerdecomp` (`BlitzVm`) and cached native shared libraries compiled
//! by the standalone `uer-recomp` crate (`inkwell` + TBAA LLVM 21.1 AoT backend).

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

#[cfg(feature = "aot-compiler")]
use crate::ir::{
    IrBinOp, IrCond, IrFpBinOp, IrFpUnOp, IrNode, IrOp, IrOperand, IrReg, IrShiftOp, ShiftCount,
};
#[cfg(feature = "aot-compiler")]
use crate::module::BBModule;
use crate::runtime::bbcore::STACK_TOP;
use crate::runtime::vm::BlitzVm;

#[cfg(unix)]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flags: std::ffi::c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> std::ffi::c_int;
    fn dlerror() -> *const std::ffi::c_char;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(unix)]
fn open_dynlib(path: &Path) -> Result<*mut c_void, String> {
    use std::ffi::{CStr, CString};
    let cpath = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "invalid AoT library path")?;
    let handle = unsafe { dlopen(cpath.as_ptr(), 2 /* RTLD_NOW */) };
    if handle.is_null() {
        let err = unsafe {
            let p = dlerror();
            if p.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(format!("dlopen('{}') failed: {err}", path.display()));
    }
    Ok(handle)
}

#[cfg(windows)]
fn open_dynlib(path: &Path) -> Result<*mut c_void, String> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        return Err(format!(
            "LoadLibraryW('{}') failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    Ok(handle)
}

#[cfg(unix)]
unsafe fn load_sym(handle: *mut c_void, name: &std::ffi::CStr) -> *mut c_void {
    unsafe { dlsym(handle, name.as_ptr()) }
}

#[cfg(windows)]
unsafe fn load_sym(handle: *mut c_void, name: &std::ffi::CStr) -> *mut c_void {
    unsafe { GetProcAddress(handle, name.as_ptr().cast()) }
}

#[cfg(unix)]
unsafe fn close_dynlib(handle: *mut c_void) {
    unsafe {
        dlclose(handle);
    }
}

#[cfg(windows)]
unsafe fn close_dynlib(handle: *mut c_void) {
    unsafe {
        FreeLibrary(handle);
    }
}

/// Self-contained AoT metadata decoded from `bb_aot_meta` inside a `.dll`/`.so` (zero LLVM needed!).
#[derive(Debug, Clone)]
pub struct AotMeta {
    pub content_hash: [u64; 2],
    pub foreign_symbols: Vec<String>,
    pub addr_to_func: HashMap<u32, usize>,
}

fn decode_aot_metadata(bytes: &[u8]) -> Result<AotMeta, String> {
    if bytes.len() < 28 || &bytes[0..8] != b"UERAOT01" {
        return Err("invalid UERAOT01 metadata header".into());
    }
    let mut p = 8usize;
    let rd_u64 = |p: &mut usize| -> Result<u64, String> {
        if *p + 8 > bytes.len() { return Err("truncated AoT metadata".into()); }
        let v = u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap());
        *p += 8;
        Ok(v)
    };
    let rd_u32 = |p: &mut usize| -> Result<u32, String> {
        if *p + 4 > bytes.len() { return Err("truncated AoT metadata".into()); }
        let v = u32::from_le_bytes(bytes[*p..*p + 4].try_into().unwrap());
        *p += 4;
        Ok(v)
    };
    let rd_u16 = |p: &mut usize| -> Result<u16, String> {
        if *p + 2 > bytes.len() { return Err("truncated AoT metadata".into()); }
        let v = u16::from_le_bytes(bytes[*p..*p + 2].try_into().unwrap());
        *p += 2;
        Ok(v)
    };
    let content_hash = [rd_u64(&mut p)?, rd_u64(&mut p)?];
    let n_foreigns = rd_u32(&mut p)? as usize;
    let mut foreign_symbols = Vec::with_capacity(n_foreigns);
    for _ in 0..n_foreigns {
        let len = rd_u16(&mut p)? as usize;
        if p + len > bytes.len() { return Err("truncated foreign symbol in AoT metadata".into()); }
        let s = String::from_utf8_lossy(&bytes[p..p + len]).into_owned();
        p += len;
        foreign_symbols.push(s);
    }
    let n_addrs = rd_u32(&mut p)? as usize;
    let mut addr_to_func = HashMap::with_capacity(n_addrs);
    for _ in 0..n_addrs {
        let addr = rd_u32(&mut p)?;
        let fid = rd_u32(&mut p)? as usize;
        addr_to_func.insert(addr, fid);
    }
    Ok(AotMeta {
        content_hash,
        foreign_symbols,
        addr_to_func,
    })
}
/// Exact C ABI context matching `uer-recomp::llvm_backend`'s `%AotCtx` struct field-by-field.
#[repr(C)]
pub struct AotCtx {
    pub stack_ptr: *mut u8,        // 0
    pub image_ptr: *mut u8,        // 1
    pub image_len: u32,            // 2
    pub heap_len: u32,             // 3
    pub heap_ptr: *mut u8,         // 4
    pub esp: u32,                  // 5
    pub ebp: u32,                  // 6
    pub regs: [u32; 6],            // 7
    pub cmp_lhs: u32,              // 8
    pub cmp_rhs: u32,              // 9
    pub fpu_top: u32,              // 10
    pub pad_fpu: u32,              // 11
    pub fpu_slots: [f64; 16],      // 12
    pub stop_requested: u32,       // 13
    pub halted: u32,               // 14
    pub steps: u64,                // 15
    pub max_steps: u64,            // 16
    pub vm_opaque: *mut c_void,    // 17
    pub fn_call_foreign: extern "C" fn(*mut AotCtx, u32),                  // 18
    pub fn_call_reg: extern "C" fn(*mut AotCtx, u32),                      // 19
    pub fn_bb_obj_store: extern "C" fn(*mut AotCtx, u32, u32),             // 20
    pub fn_bb_obj_release: extern "C" fn(*mut AotCtx, u32),                // 21
    pub fn_bb_obj_each_first: extern "C" fn(*mut AotCtx, u32, u32) -> u32, // 22
    pub fn_bb_obj_each_next: extern "C" fn(*mut AotCtx, u32) -> u32,       // 23
    pub fn_bb_obj_each_first2: extern "C" fn(*mut AotCtx, u32, u32) -> u32,// 24
    pub fn_bb_obj_each_next2: extern "C" fn(*mut AotCtx, u32) -> u32,      // 25
    pub fn_bb_str_const: extern "C" fn(*mut AotCtx, u32) -> u32,           // 26
    pub fn_bb_str_load: extern "C" fn(*mut AotCtx, u32) -> u32,            // 27
    pub fn_bb_str_release: extern "C" fn(*mut AotCtx, u32),                // 28
    pub fn_bb_str_store: extern "C" fn(*mut AotCtx, u32, u32),             // 29
    pub fn_bb_obj_to_handle: extern "C" fn(*mut AotCtx, u32) -> u32,       // 30
    pub fn_bb_obj_from_handle: extern "C" fn(*mut AotCtx, i32, u32) -> u32,// 31
    pub fn_mem_read32: extern "C" fn(*mut AotCtx, u32) -> u32,             // 32
    pub fn_mem_write32: extern "C" fn(*mut AotCtx, u32, u32),              // 33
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

struct AotBridge<'a> {
    vm: &'a mut BlitzVm,
    addr_to_func: &'a HashMap<u32, usize>,
    foreigns: Vec<ResolvedForeign>,
    call_fn: extern "C" fn(*mut AotCtx, u32),
}
#[inline(always)]
unsafe fn sync_heap_ptrs(ctx: *mut AotCtx, vm: &mut BlitzVm) {
    unsafe {
        (*ctx).heap_ptr = vm.mem.heap.as_mut_ptr();
        (*ctx).heap_len = vm.mem.heap.len() as u32;
    }
}

extern "C" fn rt_call_foreign(ctx: *mut AotCtx, fid: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let vm = &mut *bridge.vm;
        let entry = &bridge.foreigns[fid as usize];
        if vm.cfg.trace_calls {
            eprintln!("[AoT Call] {}", entry.raw);
        }
        let esp = (*ctx).esp;
        let mut args = [0u32; 16];
        for (i, slot) in args.iter_mut().enumerate().take(entry.arg_count.min(16)) {
            *slot = vm.mem.read_stack_u32(esp.wrapping_add((i * 4) as u32));
        }
        if entry.is_bbcore
            && let Some((eax, fpu_res, pop_bytes)) =
                vm.mem.dispatch_bbcore(&entry.raw, &args, &mut vm.userlibs)
        {
            (*ctx).regs[0] = eax;
            if let Some(fv) = fpu_res {
                let top = ((*ctx).fpu_top as usize).min(15);
                (*ctx).fpu_slots[top] = fv as f64;
                if (*ctx).fpu_top < 16 {
                    (*ctx).fpu_top += 1;
                }
            }
            (*ctx).esp = esp.wrapping_add(pop_bytes);
        } else {
            let (eax, fpu_res, pop_bytes, should_halt) = vm.api.dispatch_foreign_resolved(
                &entry.short,
                entry.ret_kind,
                entry.arg_sig,
                entry.has_str_arg,
                &args,
                &mut vm.mem,
                &mut vm.scene,
                &mut vm.vk,
                &mut vm.input,
                &vm.cfg,
            );
            (*ctx).regs[0] = eax;
            if let Some(fv) = fpu_res {
                let top = ((*ctx).fpu_top as usize).min(15);
                (*ctx).fpu_slots[top] = fv as f64;
                if (*ctx).fpu_top < 16 {
                    (*ctx).fpu_top += 1;
                }
            }
            (*ctx).esp = esp.wrapping_add(pop_bytes);
            if should_halt {
                (*ctx).halted = 1;
                (*ctx).stop_requested = 1;
            }
        }
        sync_heap_ptrs(ctx, vm);
        if !vm.scene.pending_destructors.is_empty()
            && let Some((fn_addr, ent_id)) = vm.scene.pending_destructors.pop()
            && let Some(&target_fn) = bridge.addr_to_func.get(&fn_addr)
        {
            let sp = (*ctx).esp.wrapping_sub(8);
            vm.mem.write_stack_u32(sp.wrapping_add(4), ent_id);
            vm.mem.write_stack_u32(sp, 0xDEAD_CB00);
            (*ctx).esp = sp;
            (bridge.call_fn)(ctx, target_fn as u32);
            sync_heap_ptrs(ctx, vm);
        }
        let max_steps = (*ctx).max_steps;
        let max_frames = vm.cfg.max_frames;
        if (max_steps > 0 && (*ctx).steps >= max_steps)
            || (max_frames > 0 && vm.vk.frames_rendered >= max_frames)
        {
            (*ctx).stop_requested = 1;
        }
    }
}

extern "C" fn rt_call_reg(ctx: *mut AotCtx, target_addr: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let vm = &mut *bridge.vm;
        if (target_addr & 0xFF00_0000) == 0xFF00_0000 {
            let esp = (*ctx).esp;
            let mut args = [0u32; 16];
            for (i, slot) in args.iter_mut().enumerate().take(12) {
                *slot = vm.mem.read_stack_u32(esp.wrapping_add((i * 4) as u32));
            }
            let (eax, fpu_res, pop_bytes) = vm.userlibs.dispatch(
                target_addr,
                &args,
                &mut vm.mem,
                &vm.cfg.game_dir,
                vm.scene.pak.as_deref(),
            );
            (*ctx).regs[0] = eax;
            if let Some(fv) = fpu_res {
                let top = ((*ctx).fpu_top as usize).min(15);
                (*ctx).fpu_slots[top] = fv as f64;
                if (*ctx).fpu_top < 16 {
                    (*ctx).fpu_top += 1;
                }
            }
            (*ctx).esp = esp.wrapping_add(pop_bytes);
            sync_heap_ptrs(ctx, vm);
        } else if let Some(&target_fn) = bridge.addr_to_func.get(&target_addr) {
            let sp = (*ctx).esp.wrapping_sub(4);
            vm.mem.write_stack_u32(sp, 0xDEAD_2000);
            (*ctx).esp = sp;
            (bridge.call_fn)(ctx, target_fn as u32);
            sync_heap_ptrs(ctx, vm);
        }
    }
}

extern "C" fn rt_bb_obj_store(ctx: *mut AotCtx, var_addr: u32, obj: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.bb_obj_store(var_addr, obj);
    }
}

extern "C" fn rt_bb_obj_release(ctx: *mut AotCtx, obj: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.bb_obj_release(obj);
    }
}

extern "C" fn rt_bb_obj_each_first(ctx: *mut AotCtx, var: u32, ty: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let mem = &mut bridge.vm.mem;
        mem.ensure_obj_type_init(ty);
        let first = mem.bb_obj_next(ty + 4);
        mem.bb_obj_store(var, first);
        u32::from(first != 0)
    }
}

extern "C" fn rt_bb_obj_each_next(ctx: *mut AotCtx, var: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let mem = &mut bridge.vm.mem;
        let cur = mem.read_u32(var);
        let next = mem.bb_obj_next(cur);
        mem.bb_obj_store(var, next);
        u32::from(next != 0)
    }
}

extern "C" fn rt_bb_obj_each_first2(ctx: *mut AotCtx, var: u32, ty: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let mem = &mut bridge.vm.mem;
        mem.ensure_obj_type_init(ty);
        let first = mem.bb_obj_next(ty + 4);
        mem.write_u32(var, first);
        u32::from(first != 0)
    }
}

extern "C" fn rt_bb_obj_each_next2(ctx: *mut AotCtx, var: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let mem = &mut bridge.vm.mem;
        let cur = mem.read_u32(var);
        let next = mem.bb_obj_next(cur);
        mem.write_u32(var, next);
        u32::from(next != 0)
    }
}

extern "C" fn rt_bb_str_const(ctx: *mut AotCtx, ptr: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let s = bridge.vm.mem.read_cstr(ptr);
        bridge.vm.mem.alloc_str(s)
    }
}

extern "C" fn rt_bb_str_load(ctx: *mut AotCtx, var_ptr: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let mem = &mut bridge.vm.mem;
        let handle = mem.read_u32(var_ptr);
        let s = mem.get_str(handle).to_owned();
        mem.alloc_str(s)
    }
}

extern "C" fn rt_bb_str_release(ctx: *mut AotCtx, handle: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.release_str(handle);
    }
}

extern "C" fn rt_bb_str_store(ctx: *mut AotCtx, var_ptr: u32, new_h: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        let mem = &mut bridge.vm.mem;
        let old = mem.read_u32(var_ptr);
        mem.release_str(old);
        mem.write_u32(var_ptr, new_h);
    }
}

extern "C" fn rt_bb_obj_to_handle(ctx: *mut AotCtx, obj: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.bb_obj_to_handle(obj) as u32
    }
}

extern "C" fn rt_bb_obj_from_handle(ctx: *mut AotCtx, h: i32, ty: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.bb_obj_from_handle(h, ty)
    }
}

extern "C" fn rt_mem_read32(ctx: *mut AotCtx, addr: u32) -> u32 {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.read_u32(addr)
    }
}

extern "C" fn rt_mem_write32(ctx: *mut AotCtx, addr: u32, val: u32) {
    unsafe {
        let bridge = &mut *((*ctx).vm_opaque as *mut AotBridge<'_>);
        bridge.vm.mem.write_u32(addr, val);
    }
}

#[cfg(feature = "aot-compiler")]
fn cvt_reg(r: IrReg) -> uer_recomp::Reg {
    match r {
        IrReg::Eax => uer_recomp::Reg::Eax,
        IrReg::Ebx => uer_recomp::Reg::Ebx,
        IrReg::Ecx => uer_recomp::Reg::Ecx,
        IrReg::Edx => uer_recomp::Reg::Edx,
        IrReg::Edi => uer_recomp::Reg::Edi,
        IrReg::Esi => uer_recomp::Reg::Esi,
    }
}

#[cfg(feature = "aot-compiler")]
fn cvt_cond(c: IrCond) -> uer_recomp::Cond {
    match c {
        IrCond::Eq => uer_recomp::Cond::Eq,
        IrCond::Ne => uer_recomp::Cond::Ne,
        IrCond::Lt => uer_recomp::Cond::Lt,
        IrCond::Gt => uer_recomp::Cond::Gt,
        IrCond::Le => uer_recomp::Cond::Le,
        IrCond::Ge => uer_recomp::Cond::Ge,
    }
}

#[cfg(feature = "aot-compiler")]
fn cvt_opnd(op: &IrOperand) -> uer_recomp::Operand {
    match op {
        IrOperand::Arg(o) => uer_recomp::Operand::Arg(*o),
        IrOperand::Local(o) => uer_recomp::Operand::Local(*o),
        IrOperand::Global(s) => uer_recomp::Operand::Global(s.clone()),
        IrOperand::GlobalDeref(s) => uer_recomp::Operand::GlobalDeref(s.clone()),
        IrOperand::Reg(r) => uer_recomp::Operand::Reg(cvt_reg(*r)),
        IrOperand::RegPtr(r) => uer_recomp::Operand::RegPtr(cvt_reg(*r)),
        IrOperand::Const(c) => uer_recomp::Operand::Const(*c),
    }
}

/// Converts a lifted `BBModule` + `&[IrNode]` into `uer_recomp::InputModule`.
#[cfg(feature = "aot-compiler")]
pub fn to_recomp_input(module: &BBModule, ir: &[IrNode]) -> uer_recomp::InputModule {
    let syms: Vec<uer_recomp::SymDef> = module
        .syms
        .iter()
        .map(|s| uer_recomp::SymDef {
            name: s.name.clone(),
            rva: s.rva,
        })
        .collect();
    let relocs: Vec<uer_recomp::RelocDef> = module
        .relocs
        .iter()
        .map(|r| uer_recomp::RelocDef {
            rva: r.rva,
            relative: r.relative,
            symbol_name: r.symbol_name.clone(),
        })
        .collect();
    let content_hash = uer_recomp::hash_module_content(&module.code, &syms, &relocs);
    let nodes: Vec<uer_recomp::Node> = ir
        .iter()
        .map(|n| {
            let op = match &n.op {
                IrOp::Enter { max_frame } => uer_recomp::Op::Enter { max_frame: *max_frame },
                IrOp::Leave { pop_sz } => uer_recomp::Op::Leave { pop_sz: *pop_sz },
                IrOp::Ret => uer_recomp::Op::Ret,
                IrOp::FixEsp { delta } => uer_recomp::Op::FixEsp { delta: *delta },
                IrOp::Call { symbol, foreign } => uer_recomp::Op::Call {
                    symbol: symbol.clone(),
                    foreign: *foreign,
                },
                IrOp::CallReg { reg } => uer_recomp::Op::CallReg { reg: cvt_reg(*reg) },
                IrOp::Jump { symbol } => uer_recomp::Op::Jump { symbol: symbol.clone() },
                IrOp::JumpC {
                    reg,
                    jump_if_true,
                    symbol,
                } => uer_recomp::Op::JumpC {
                    reg: cvt_reg(*reg),
                    jump_if_true: *jump_if_true,
                    symbol: symbol.clone(),
                },
                IrOp::JumpOrNonZero { reg, symbol } => uer_recomp::Op::JumpOrNonZero {
                    reg: cvt_reg(*reg),
                    symbol: symbol.clone(),
                },
                IrOp::JumpGe { lhs, rhs, symbol } => uer_recomp::Op::JumpGe {
                    lhs: cvt_reg(*lhs),
                    rhs: cvt_reg(*rhs),
                    symbol: symbol.clone(),
                },
                IrOp::Jcc { cond, symbol } => uer_recomp::Op::Jcc {
                    cond: cvt_cond(*cond),
                    symbol: symbol.clone(),
                },
                IrOp::Cmp { lhs, rhs } => uer_recomp::Op::Cmp {
                    lhs: cvt_opnd(lhs),
                    rhs: cvt_opnd(rhs),
                },
                IrOp::SetEax { cond } => uer_recomp::Op::SetEax { cond: cvt_cond(*cond) },
                IrOp::PushReg { reg, off } => uer_recomp::Op::PushReg {
                    reg: cvt_reg(*reg),
                    off: *off,
                },
                IrOp::PopReg { reg, off } => uer_recomp::Op::PopReg {
                    reg: cvt_reg(*reg),
                    off: *off,
                },
                IrOp::Move { dst, src } => uer_recomp::Op::Move {
                    dst: cvt_opnd(dst),
                    src: cvt_opnd(src),
                },
                IrOp::SwapReg { r1, r2 } => uer_recomp::Op::SwapReg {
                    r1: cvt_reg(*r1),
                    r2: cvt_reg(*r2),
                },
                IrOp::LeaLocal { reg, disp } => uer_recomp::Op::LeaLocal {
                    reg: cvt_reg(*reg),
                    disp: *disp,
                },
                IrOp::LeaArg { reg, disp } => uer_recomp::Op::LeaArg {
                    reg: cvt_reg(*reg),
                    disp: *disp,
                },
                IrOp::Neg { reg } => uer_recomp::Op::Neg { reg: cvt_reg(*reg) },
                IrOp::PowTwo { reg } => uer_recomp::Op::PowTwo { reg: cvt_reg(*reg) },
                IrOp::Abs { reg } => uer_recomp::Op::Abs { reg: cvt_reg(*reg) },
                IrOp::Sgn { reg } => uer_recomp::Op::Sgn { reg: cvt_reg(*reg) },
                IrOp::BinOp { op, dst, src } => uer_recomp::Op::BinOp {
                    op: match op {
                        IrBinOp::Add => uer_recomp::BinOp::Add,
                        IrBinOp::Sub => uer_recomp::BinOp::Sub,
                        IrBinOp::Mul => uer_recomp::BinOp::Mul,
                        IrBinOp::And => uer_recomp::BinOp::And,
                        IrBinOp::Or => uer_recomp::BinOp::Or,
                        IrBinOp::Xor => uer_recomp::BinOp::Xor,
                    },
                    dst: cvt_opnd(dst),
                    src: cvt_opnd(src),
                },
                IrOp::Div => uer_recomp::Op::Div,
                IrOp::Mod { dst, divisor } => uer_recomp::Op::Mod {
                    dst: cvt_reg(*dst),
                    divisor: cvt_reg(*divisor),
                },
                IrOp::Shift { op, reg, count } => uer_recomp::Op::Shift {
                    op: match op {
                        IrShiftOp::Shl => uer_recomp::ShiftOp::Shl,
                        IrShiftOp::Shr => uer_recomp::ShiftOp::Shr,
                        IrShiftOp::Sar => uer_recomp::ShiftOp::Sar,
                    },
                    reg: cvt_reg(*reg),
                    count: match count {
                        ShiftCount::Imm(n) => uer_recomp::ShiftAmt::Imm(*n),
                        ShiftCount::Cl => uer_recomp::ShiftAmt::Cl,
                    },
                },
                IrOp::CastFloatToInt { reg } => uer_recomp::Op::CastFloatToInt { reg: cvt_reg(*reg) },
                IrOp::CastIntToFloat { reg } => uer_recomp::Op::CastIntToFloat { reg: cvt_reg(*reg) },
                IrOp::LoadFloat { reg } => uer_recomp::Op::LoadFloat { reg: cvt_reg(*reg) },
                IrOp::StoreFloat { reg } => uer_recomp::Op::StoreFloat { reg: cvt_reg(*reg) },
                IrOp::FpUnOp { op } => uer_recomp::Op::FpUnOp {
                    op: match op {
                        IrFpUnOp::FNeg => uer_recomp::FpUnOp::FNeg,
                        IrFpUnOp::FAbs => uer_recomp::FpUnOp::FAbs,
                        IrFpUnOp::FPowTwo => uer_recomp::FpUnOp::FPowTwo,
                    },
                },
                IrOp::FpBinOp { op } => uer_recomp::Op::FpBinOp {
                    op: match op {
                        IrFpBinOp::FAdd => uer_recomp::FpBinOp::FAdd,
                        IrFpBinOp::FMul => uer_recomp::FpBinOp::FMul,
                        IrFpBinOp::FSubR => uer_recomp::FpBinOp::FSubR,
                        IrFpBinOp::FSub => uer_recomp::FpBinOp::FSub,
                        IrFpBinOp::FDivR => uer_recomp::FpBinOp::FDivR,
                        IrFpBinOp::FDiv => uer_recomp::FpBinOp::FDiv,
                    },
                },
                IrOp::FSetEax { cond } => uer_recomp::Op::FSetEax { cond: cvt_cond(*cond) },
                IrOp::FSgn => uer_recomp::Op::FSgn,
            };
            uer_recomp::Node {
                op,
                sym_defs: n.sym_defs.clone(),
                offset: n.offset,
            }
        })
        .collect();
    uer_recomp::InputModule {
        code_len: module.code.len(),
        content_hash,
        syms,
        nodes,
    }
}

pub struct LoadedAot {
    handle: *mut c_void,
    pub so_path: PathBuf,
    pub cache_hit: bool,
    pub build_secs: f64,
    pub shards: usize,
    pub meta: Option<AotMeta>,
    run_entry: extern "C" fn(*mut AotCtx),
    call_fn: extern "C" fn(*mut AotCtx, u32),
}

impl Drop for LoadedAot {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                close_dynlib(self.handle);
            }
        }
    }
}

impl LoadedAot {
    /// Loads a prebuilt self-contained `.so` (Linux) or `.dll` (Windows) AoT library
    /// without needing LLVM or `SsaModule` (decodes embedded `bb_aot_meta`).
    pub fn load_prebuilt(path: &Path) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let handle = open_dynlib(path)?;
        let p_entry = unsafe { load_sym(handle, c"bb_aot_run_entry") };
        let p_call = unsafe { load_sym(handle, c"bb_aot_call_fn") };
        let p_meta = unsafe { load_sym(handle, c"bb_aot_meta") };
        if p_entry.is_null() || p_call.is_null() {
            unsafe { close_dynlib(handle) };
            return Err(format!(
                "AoT library '{}' missing bb_aot_run_entry or bb_aot_call_fn",
                path.display()
            ));
        }
        let meta = if !p_meta.is_null() {
            let get_meta: extern "C" fn(*mut u32) -> *const u8 = unsafe { std::mem::transmute(p_meta) };
            let mut len = 0u32;
            let ptr = get_meta(&mut len);
            if ptr.is_null() || len == 0 {
                unsafe { close_dynlib(handle) };
                return Err(format!("AoT library '{}' returned empty metadata", path.display()));
            }
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            match decode_aot_metadata(bytes) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe { close_dynlib(handle) };
                    return Err(format!("AoT library '{}' metadata error: {e}", path.display()));
                }
            }
        } else {
            None
        };
        let run_entry: extern "C" fn(*mut AotCtx) = unsafe { std::mem::transmute(p_entry) };
        let call_fn: extern "C" fn(*mut AotCtx, u32) = unsafe { std::mem::transmute(p_call) };
        Ok(Self {
            handle,
            so_path: path.to_path_buf(),
            cache_hit: true,
            build_secs: t0.elapsed().as_secs_f64(),
            shards: 0,
            meta,
            run_entry,
            call_fn,
        })
    }

    #[cfg(feature = "aot-compiler")]
    pub fn compile_or_load(
        ssa: &uer_recomp::SsaModule,
        cache_dir: &Path,
        opts: uer_recomp::AotBuildOptions,
    ) -> Result<Self, String> {
        let built = uer_recomp::compile_ssa_to_cached_so(ssa, cache_dir, opts)?;
        let mut loaded = Self::load_prebuilt(&built.so_path)?;
        loaded.cache_hit = built.cache_hit;
        loaded.build_secs = built.build_secs;
        loaded.shards = built.shards;
        Ok(loaded)
    }

    /// Executes a prebuilt self-contained AoT library using its embedded `bb_aot_meta` table.
    pub fn execute_prebuilt(&self, vm: &mut BlitzVm) -> Result<(), String> {
        let meta = self
            .meta
            .as_ref()
            .ok_or("AoT library missing embedded bb_aot_meta (rebuild with `uerdecomp aot-build`)")?;
        self.execute_with_tables(vm, &meta.foreign_symbols, &meta.addr_to_func)
    }

    #[cfg(feature = "aot-compiler")]
    pub fn execute(&self, vm: &mut BlitzVm, ssa: &uer_recomp::SsaModule) -> Result<(), String> {
        self.execute_with_tables(vm, &ssa.foreign_symbols, &ssa.addr_to_func)
    }

    fn execute_with_tables(
        &self,
        vm: &mut BlitzVm,
        foreign_symbols: &[String],
        addr_to_func: &HashMap<u32, usize>,
    ) -> Result<(), String> {
        let foreigns: Vec<ResolvedForeign> = foreign_symbols
            .iter()
            .map(|sym| {
                let is_bbcore = sym.starts_with("__bb") || sym.starts_with("_bb");
                let short = sym.strip_prefix("_f").unwrap_or(sym).to_owned();
                let (ret_kind, arg_sig) = crate::runtime::foreign_sigs::foreign_sig(&short)
                    .unwrap_or((crate::runtime::foreign_sigs::Ret::I, ""));
                let arg_count = if is_bbcore { 8 } else { arg_sig.len().min(16) };
                ResolvedForeign {
                    raw: sym.clone(),
                    short,
                    ret_kind,
                    arg_sig,
                    has_str_arg: arg_sig.as_bytes().contains(&b's'),
                    arg_count,
                    is_bbcore,
                }
            })
            .collect();
        let stack_ptr = vm.mem.stack.as_mut_ptr();
        let image_ptr = vm.mem.image.as_mut_ptr();
        let image_len = vm.mem.image.len() as u32;
        let heap_ptr = vm.mem.heap.as_mut_ptr();
        let heap_len = vm.mem.heap.len() as u32;
        let max_steps = vm.cfg.max_steps;
        let esp = STACK_TOP - 68;
        let ebp = STACK_TOP - 64;

        let mut bridge = AotBridge {
            vm,
            addr_to_func,
            foreigns,
            call_fn: self.call_fn,
        };
        let mut ctx = AotCtx {
            stack_ptr,
            image_ptr,
            image_len,
            heap_len,
            heap_ptr,
            esp,
            ebp,
            regs: [0; 6],
            cmp_lhs: 0,
            cmp_rhs: 0,
            fpu_top: 0,
            pad_fpu: 0,
            fpu_slots: [0.0; 16],
            stop_requested: 0,
            halted: 0,
            steps: 0,
            max_steps,
            vm_opaque: (&mut bridge as *mut AotBridge<'_>).cast::<c_void>(),
            fn_call_foreign: rt_call_foreign,
            fn_call_reg: rt_call_reg,
            fn_bb_obj_store: rt_bb_obj_store,
            fn_bb_obj_release: rt_bb_obj_release,
            fn_bb_obj_each_first: rt_bb_obj_each_first,
            fn_bb_obj_each_next: rt_bb_obj_each_next,
            fn_bb_obj_each_first2: rt_bb_obj_each_first2,
            fn_bb_obj_each_next2: rt_bb_obj_each_next2,
            fn_bb_str_const: rt_bb_str_const,
            fn_bb_str_load: rt_bb_str_load,
            fn_bb_str_release: rt_bb_str_release,
            fn_bb_str_store: rt_bb_str_store,
            fn_bb_obj_to_handle: rt_bb_obj_to_handle,
            fn_bb_obj_from_handle: rt_bb_obj_from_handle,
            fn_mem_read32: rt_mem_read32,
            fn_mem_write32: rt_mem_write32,
        };

        (self.run_entry)(&mut ctx);

        bridge.vm.steps = ctx.steps;
        bridge.vm.halted = ctx.halted != 0;
        if let Some(ref path) = bridge.vm.cfg.dump_frame {
            bridge.vm.vk.save_frame_png(path)?;
        }
        Ok(())
    }
}

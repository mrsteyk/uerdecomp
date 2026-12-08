//! Native LLVM (`inkwell` 0.11 / LLVM 21.1) AoT backend for `uer-recomp` with Striga-style
//! Blitz3D Brightening.
//!
//! Key architectural properties:
//! - **Striga-style Brightening (`bb_bright_N`, `fastcc`)**: standard Blitz3D `Enter`/`Leave`
//!   functions allocate local `alloca`s for CPU registers (`eax..esi`), flags (`cmp_lhs/rhs`),
//!   `esp`/`ebp`, and all non-address-taken Blitz3D locals (`[ebp - k]`), enabling LLVM `SROA`/
//!   `mem2reg` to promote registers & locals straight into native x86-64 hardware registers with
//!   zero `AotCtx` spilling and zero `Enter`/`Leave` callee-save stack traffic.
//! - **Alias-safe memory provenance without `@RAM` pitfalls**: instead of a 0-byte `@RAM` global
//!   requiring late `inttoptr` rewrites, `stack_ptr` and `image_ptr` are loaded once per function
//!   with `!invariant.load` and tagged with disjoint `!tbaa` subtrees (`vm_stack`, `vm_global`,
//!   `vm_heap`, `ctx_*`). Unescaped local `alloca`s are `noalias` by construction, preserving full
//!   LLVM `GVN`/`LICM`/`DSE`/`SROA` across the entire `default<O2>` pipeline.
//! - **Compact codegen**: out-of-line shared `noinline` cold helpers (`read_dyn`, `write_dyn`,
//!   `bb_obj_load`, `bb_field_ptr_add`, `bb_obj_next`, `fpu_push/pop`, `sdiv/srem`) emitted once
//!   in shard 0, plus a single shared `early_ret` block per function.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::intrinsics::Intrinsic;
use inkwell::module::{Linkage, Module};
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{
    CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetMachine, TargetTriple,
};
use inkwell::types::{BasicMetadataTypeEnum, FunctionType, IntType, PointerType, StructType};
use inkwell::values::{
    BasicMetadataValueEnum, BasicValue, BasicValueEnum, FloatValue, FunctionValue, IntValue,
    MetadataValue, PointerValue,
};
use inkwell::{AddressSpace, FloatPredicate, GlobalVisibility, IntPredicate, OptimizationLevel};

use crate::input::{Cond, DUMMY_PTR_ADDR, HEAP_BASE, IMAGE_BASE, STACK_BASE, STACK_SIZE};
use crate::ssa::{SsaFunc, SsaModule, SsaOp, SsaTerm, ValueId};

const STACK_MAX_OFF: u32 = (STACK_SIZE - 4) as u32;
const CC_FASTCC: u32 = 8; // LLVM CallingConv::Fast

// Exact `%AotCtx` struct field indices matching `src/runtime/aot.rs::AotCtx` (`#[repr(C)]`).
const F_STACK_PTR: u32 = 0;
const F_IMAGE_PTR: u32 = 1;
const F_IMAGE_LEN: u32 = 2;
const F_HEAP_LEN: u32 = 3;
const F_HEAP_PTR: u32 = 4;
const F_ESP: u32 = 5;
const F_EBP: u32 = 6;
const F_REGS: u32 = 7;
const F_CMP_LHS: u32 = 8;
const F_CMP_RHS: u32 = 9;
const F_FPU_TOP: u32 = 10;
const F_FPU_SLOTS: u32 = 12;
const F_STOP_REQ: u32 = 13;
const F_STEPS: u32 = 15;
const F_FN_CALL_FOREIGN: u32 = 18;
const F_FN_CALL_REG: u32 = 19;
const F_FN_BB_OBJ_STORE: u32 = 20;
const F_FN_BB_OBJ_RELEASE: u32 = 21;
const F_FN_BB_OBJ_EACH_FIRST: u32 = 22;
const F_FN_BB_OBJ_EACH_NEXT: u32 = 23;
const F_FN_BB_OBJ_EACH_FIRST2: u32 = 24;
const F_FN_BB_OBJ_EACH_NEXT2: u32 = 25;
const F_FN_BB_STR_CONST: u32 = 26;
const F_FN_BB_STR_LOAD: u32 = 27;
const F_FN_BB_STR_RELEASE: u32 = 28;
const F_FN_BB_STR_STORE: u32 = 29;
const F_FN_BB_OBJ_TO_HANDLE: u32 = 30;
const F_FN_BB_OBJ_FROM_HANDLE: u32 = 31;
const F_FN_MEM_READ32: u32 = 32;
const F_FN_MEM_WRITE32: u32 = 33;

/// Target OS/ABI for AoT compilation (supports cross-compiling Linux <-> Windows from any host).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AotTarget {
    #[default]
    Host,
    LinuxX64,
    WindowsX64,
}

impl AotTarget {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "host" | "native" => Ok(Self::Host),
            "linux" | "linux-x64" | "linux-x86_64" | "x86_64-unknown-linux-gnu" => {
                Ok(Self::LinuxX64)
            }
            "windows" | "win" | "win64" | "win-x64" | "windows-x64"
            | "x86_64-pc-windows-msvc" => Ok(Self::WindowsX64),
            other => Err(format!(
                "unknown AoT target '{other}' (expected host, linux, or windows)"
            )),
        }
    }

    pub fn resolved(self) -> Self {
        match self {
            Self::Host => {
                if cfg!(windows) {
                    Self::WindowsX64
                } else {
                    Self::LinuxX64
                }
            }
            other => other,
        }
    }

    pub fn triple(self) -> &'static str {
        match self.resolved() {
            Self::WindowsX64 => "x86_64-pc-windows-msvc",
            Self::LinuxX64 | Self::Host => "x86_64-unknown-linux-gnu",
        }
    }

    pub fn ext(self) -> &'static str {
        match self.resolved() {
            Self::WindowsX64 => "dll",
            Self::LinuxX64 | Self::Host => "so",
        }
    }

    pub fn cache_tag(self) -> &'static str {
        match self.resolved() {
            Self::WindowsX64 => "win_x64",
            Self::LinuxX64 | Self::Host => "linux_x64",
        }
    }

    pub fn is_windows(self) -> bool {
        matches!(self.resolved(), Self::WindowsX64)
    }
}

/// Options controlling AoT LLVM compilation.
#[derive(Debug, Clone, Default)]
pub struct AotBuildOptions {
    pub force_rebuild: bool,
    /// Compile all functions into a single LLVM Module / codegen unit for whole-program IPO.
    pub single_cgu: bool,
    /// Target platform (`Host`, `LinuxX64`, or `WindowsX64`).
    pub target: AotTarget,
    /// Optional explicit output file path (overrides default `cache_dir/aot_v3_<target>_<hash>.<ext>`).
    pub out_path: Option<PathBuf>,
}

/// Result metadata from `compile_ssa_to_cached_so`.
#[derive(Debug, Clone)]
pub struct AotBuildResult {
    pub so_path: PathBuf,
    pub cache_hit: bool,
    pub build_secs: f64,
    pub shards: usize,
}
#[derive(Clone, Copy)]
struct FuncMeta {
    is_brightenable: bool,
    param_bytes: u16,
}

/// Complete TBAA metadata hierarchy proving non-aliasing between:
/// - Every individual `AotCtx` field (`stack_ptr`, `image_ptr`, `regs[0..6]`, `esp`, `ebp`, `fpu`, etc.)
/// - Disjoint VM memory spaces (`vm_stack`, `vm_global`, `vm_heap`) under `vm_mem`
struct Tbaa<'ctx> {
    kind: u32,
    inv_load_kind: u32,
    empty_md: MetadataValue<'ctx>,
    ctx_stack_ptr: MetadataValue<'ctx>,
    ctx_image_ptr: MetadataValue<'ctx>,
    ctx_image_len: MetadataValue<'ctx>,
    ctx_heap_len: MetadataValue<'ctx>,
    ctx_heap_ptr: MetadataValue<'ctx>,
    ctx_esp: MetadataValue<'ctx>,
    ctx_ebp: MetadataValue<'ctx>,
    ctx_regs: [MetadataValue<'ctx>; 6],
    ctx_cmp_lhs: MetadataValue<'ctx>,
    ctx_cmp_rhs: MetadataValue<'ctx>,
    ctx_fpu_top: MetadataValue<'ctx>,
    ctx_fpu_slots: MetadataValue<'ctx>,
    ctx_stop_req: MetadataValue<'ctx>,
    ctx_steps: MetadataValue<'ctx>,
    ctx_callbacks: MetadataValue<'ctx>,
    vm_stack: MetadataValue<'ctx>,
    vm_global: MetadataValue<'ctx>,
    vm_heap: MetadataValue<'ctx>,
}

impl<'ctx> Tbaa<'ctx> {
    fn new(ctx: &'ctx Context) -> Self {
        let kind = ctx.get_kind_id("tbaa");
        let inv_load_kind = ctx.get_kind_id("invariant.load");
        let empty_md = ctx.metadata_node(&[]);
        let zero = BasicMetadataValueEnum::IntValue(ctx.i64_type().const_int(0, false));
        let md_str = |s: &str| BasicMetadataValueEnum::MetadataValue(ctx.metadata_string(s));
        let root = ctx.metadata_node(&[md_str("uer_tbaa_root")]);

        let make_tag = |name: &str, parent: MetadataValue<'ctx>| -> MetadataValue<'ctx> {
            let ty = ctx.metadata_node(&[md_str(name), BasicMetadataValueEnum::MetadataValue(parent)]);
            ctx.metadata_node(&[
                BasicMetadataValueEnum::MetadataValue(ty),
                BasicMetadataValueEnum::MetadataValue(ty),
                zero,
            ])
        };

        let vm_mem = ctx.metadata_node(&[
            md_str("vm_mem"),
            BasicMetadataValueEnum::MetadataValue(root),
        ]);

        Self {
            kind,
            inv_load_kind,
            empty_md,
            ctx_stack_ptr: make_tag("ctx_stack_ptr", root),
            ctx_image_ptr: make_tag("ctx_image_ptr", root),
            ctx_image_len: make_tag("ctx_image_len", root),
            ctx_heap_len: make_tag("ctx_heap_len", root),
            ctx_heap_ptr: make_tag("ctx_heap_ptr", root),
            ctx_esp: make_tag("ctx_esp", root),
            ctx_ebp: make_tag("ctx_ebp", root),
            ctx_regs: [
                make_tag("ctx_reg_eax", root),
                make_tag("ctx_reg_ebx", root),
                make_tag("ctx_reg_ecx", root),
                make_tag("ctx_reg_edx", root),
                make_tag("ctx_reg_edi", root),
                make_tag("ctx_reg_esi", root),
            ],
            ctx_cmp_lhs: make_tag("ctx_cmp_lhs", root),
            ctx_cmp_rhs: make_tag("ctx_cmp_rhs", root),
            ctx_fpu_top: make_tag("ctx_fpu_top", root),
            ctx_fpu_slots: make_tag("ctx_fpu_slots", root),
            ctx_stop_req: make_tag("ctx_stop_req", root),
            ctx_steps: make_tag("ctx_steps", root),
            ctx_callbacks: make_tag("ctx_callbacks", root),
            vm_stack: make_tag("vm_stack", vm_mem),
            vm_global: make_tag("vm_global", vm_mem),
            vm_heap: make_tag("vm_heap", vm_mem),
        }
    }
}

struct Helpers<'ctx> {
    read_global: FunctionValue<'ctx>,
    write_global: FunctionValue<'ctx>,
    read_dyn: FunctionValue<'ctx>,
    write_dyn: FunctionValue<'ctx>,
    bb_obj_load: FunctionValue<'ctx>,
    bb_field_ptr_add: FunctionValue<'ctx>,
    bb_obj_next: FunctionValue<'ctx>,
    fpu_push: FunctionValue<'ctx>,
    fpu_pop: FunctionValue<'ctx>,
    sdiv: FunctionValue<'ctx>,
    srem: FunctionValue<'ctx>,
    intr_round_f64: FunctionValue<'ctx>,
    intr_fabs_f64: FunctionValue<'ctx>,
    intr_abs_i32: FunctionValue<'ctx>,
}

/// Per-function local `alloca` state for Striga-style brightening (promoted to registers by SROA/mem2reg).
struct BrightLocalState<'ctx> {
    regs: [PointerValue<'ctx>; 6],
    esp: PointerValue<'ctx>,
    ebp: PointerValue<'ctx>,
    cmp_lhs: PointerValue<'ctx>,
    cmp_rhs: PointerValue<'ctx>,
    locals: HashMap<i32, PointerValue<'ctx>>,
    entry_esp: IntValue<'ctx>,
}

struct Codegen<'ctx> {
    ctx: &'ctx Context,
    module: Module<'ctx>,
    builder: Builder<'ctx>,
    tbaa: Tbaa<'ctx>,
    i1_ty: IntType<'ctx>,
    i8_ty: IntType<'ctx>,
    i32_ty: IntType<'ctx>,
    i64_ty: IntType<'ctx>,
    ptr_ty: PointerType<'ctx>,
    ctx_ty: StructType<'ctx>,
    cb_void_u32_ty: FunctionType<'ctx>,
    cb_void_u32_u32_ty: FunctionType<'ctx>,
    cb_u32_u32_ty: FunctionType<'ctx>,
    cb_u32_u32_u32_ty: FunctionType<'ctx>,
    image_len: u32,
    helpers: Helpers<'ctx>,
    all_bb_fns: Vec<FunctionValue<'ctx>>,
    all_bright_fns: Vec<Option<FunctionValue<'ctx>>>,
    func_meta: Vec<FuncMeta>,
}

impl<'ctx> Codegen<'ctx> {
    fn new(
        ctx: &'ctx Context,
        mod_name: &str,
        func_meta: &[FuncMeta],
        image_len: u32,
        define_helpers: bool,
        internal_linkage: bool,
    ) -> Result<Self, String> {
        let module = ctx.create_module(mod_name);
        let builder = ctx.create_builder();
        let tbaa = Tbaa::new(ctx);

        let i1_ty = ctx.bool_type();
        let i8_ty = ctx.i8_type();
        let i32_ty = ctx.i32_type();
        let i64_ty = ctx.i64_type();
        let f64_ty = ctx.f64_type();
        let void_ty = ctx.void_type();
        let ptr_ty = ctx.ptr_type(AddressSpace::default());

        let ctx_ty = ctx.opaque_struct_type("AotCtx");
        ctx_ty.set_body(
            &[
                ptr_ty.into(),                // 0: stack_ptr
                ptr_ty.into(),                // 1: image_ptr
                i32_ty.into(),                // 2: image_len
                i32_ty.into(),                // 3: heap_len
                ptr_ty.into(),                // 4: heap_ptr
                i32_ty.into(),                // 5: esp
                i32_ty.into(),                // 6: ebp
                i32_ty.array_type(6).into(),  // 7: regs[6]
                i32_ty.into(),                // 8: cmp_lhs
                i32_ty.into(),                // 9: cmp_rhs
                i32_ty.into(),                // 10: fpu_top
                i32_ty.into(),                // 11: pad_fpu
                f64_ty.array_type(16).into(), // 12: fpu_slots[16]
                i32_ty.into(),                // 13: stop_requested
                i32_ty.into(),                // 14: halted
                i64_ty.into(),                // 15: steps
                i64_ty.into(),                // 16: max_steps
                ptr_ty.into(),                // 17: vm_opaque
                ptr_ty.into(),                // 18: fn_call_foreign
                ptr_ty.into(),                // 19: fn_call_reg
                ptr_ty.into(),                // 20: fn_bb_obj_store
                ptr_ty.into(),                // 21: fn_bb_obj_release
                ptr_ty.into(),                // 22: fn_bb_obj_each_first
                ptr_ty.into(),                // 23: fn_bb_obj_each_next
                ptr_ty.into(),                // 24: fn_bb_obj_each_first2
                ptr_ty.into(),                // 25: fn_bb_obj_each_next2
                ptr_ty.into(),                // 26: fn_bb_str_const
                ptr_ty.into(),                // 27: fn_bb_str_load
                ptr_ty.into(),                // 28: fn_bb_str_release
                ptr_ty.into(),                // 29: fn_bb_str_store
                ptr_ty.into(),                // 30: fn_bb_obj_to_handle
                ptr_ty.into(),                // 31: fn_bb_obj_from_handle
                ptr_ty.into(),                // 32: fn_mem_read32
                ptr_ty.into(),                // 33: fn_mem_write32
            ],
            false,
        );

        let bb_fn_ty = void_ty.fn_type(&[ptr_ty.into(), i32_ty.into()], false);
        let bright_fn_ty = i32_ty.fn_type(&[ptr_ty.into(), i32_ty.into()], false);
        let cb_void_u32_ty = void_ty.fn_type(&[ptr_ty.into(), i32_ty.into()], false);
        let cb_void_u32_u32_ty =
            void_ty.fn_type(&[ptr_ty.into(), i32_ty.into(), i32_ty.into()], false);
        let cb_u32_u32_ty = i32_ty.fn_type(&[ptr_ty.into(), i32_ty.into()], false);
        let cb_u32_u32_u32_ty =
            i32_ty.fn_type(&[ptr_ty.into(), i32_ty.into(), i32_ty.into()], false);

        // Use `llvm.roundeven` (exact x87 fistp round-to-nearest-even): lowers to a single
        // inline SSE4.1 `roundsd` instruction on x86-64-v2 with ZERO libm/ucrtbase calls!
        let intr_round_f64 = Intrinsic::find("llvm.roundeven")
            .ok_or("missing llvm.roundeven intrinsic")?
            .get_declaration(&module, &[f64_ty.into()])
            .ok_or("failed to declare llvm.roundeven.f64")?;
        let intr_fabs_f64 = Intrinsic::find("llvm.fabs")
            .ok_or("missing llvm.fabs intrinsic")?
            .get_declaration(&module, &[f64_ty.into()])
            .ok_or("failed to declare llvm.fabs.f64")?;
        let intr_abs_i32 = Intrinsic::find("llvm.abs")
            .ok_or("missing llvm.abs intrinsic")?
            .get_declaration(&module, &[i32_ty.into()])
            .ok_or("failed to declare llvm.abs.i32")?;

        let noinline =
            ctx.create_enum_attribute(Attribute::get_named_enum_kind_id("noinline"), 0);
        let noalias =
            ctx.create_enum_attribute(Attribute::get_named_enum_kind_id("noalias"), 0);
        // Suppress external `__chkstk` calls on x86_64-pc-windows-msvc so output DLLs need 0 CRT imports.
        let no_stack_probe = ctx.create_string_attribute("no-stack-arg-probe", "");
        let helper_linkage = if internal_linkage {
            Linkage::Internal
        } else {
            Linkage::External
        };
        let fn_linkage = if internal_linkage {
            Some(Linkage::Internal)
        } else {
            None
        };
        let add_cold_helper = |name: &str, ty: FunctionType<'ctx>| -> FunctionValue<'ctx> {
            let f = module.add_function(name, ty, Some(helper_linkage));
            if !internal_linkage {
                f.as_global_value().set_visibility(GlobalVisibility::Hidden);
            }
            f.set_call_conventions(CC_FASTCC);
            f.add_attribute(AttributeLoc::Function, noinline);
            f.add_attribute(AttributeLoc::Function, no_stack_probe);
            f
        };
        let read_global = add_cold_helper("__uer_rt_read_global", cb_u32_u32_ty);
        let write_global = add_cold_helper("__uer_rt_write_global", cb_void_u32_u32_ty);
        let read_dyn = add_cold_helper("__uer_rt_read_dyn", cb_u32_u32_ty);
        let write_dyn = add_cold_helper("__uer_rt_write_dyn", cb_void_u32_u32_ty);
        let bb_obj_load = add_cold_helper("__uer_rt_bb_obj_load", cb_u32_u32_ty);
        let bb_field_ptr_add = add_cold_helper("__uer_rt_bb_field_ptr_add", cb_u32_u32_u32_ty);
        let bb_obj_next = add_cold_helper("__uer_rt_bb_obj_next", cb_u32_u32_ty);
        let fpu_push = add_cold_helper(
            "__uer_rt_fpu_push",
            void_ty.fn_type(&[ptr_ty.into(), f64_ty.into()], false),
        );
        let fpu_pop = add_cold_helper("__uer_rt_fpu_pop", f64_ty.fn_type(&[ptr_ty.into()], false));
        let sdiv = add_cold_helper(
            "__uer_rt_sdiv",
            i32_ty.fn_type(&[i32_ty.into(), i32_ty.into()], false),
        );
        let srem = add_cold_helper(
            "__uer_rt_srem",
            i32_ty.fn_type(&[i32_ty.into(), i32_ty.into()], false),
        );

        let total_funcs = func_meta.len();
        let mut all_bb_fns = Vec::with_capacity(total_funcs);
        let mut all_bright_fns = Vec::with_capacity(total_funcs);
        for (id, meta) in func_meta.iter().enumerate() {
            let f = module.add_function(&format!("bb_fn_{id}"), bb_fn_ty, fn_linkage);
            if !internal_linkage {
                f.as_global_value().set_visibility(GlobalVisibility::Hidden);
            }
            f.add_attribute(AttributeLoc::Function, no_stack_probe);
            all_bb_fns.push(f);
            if meta.is_brightenable {
                let bf = module.add_function(&format!("bb_bright_{id}"), bright_fn_ty, fn_linkage);
                if !internal_linkage {
                    bf.as_global_value().set_visibility(GlobalVisibility::Hidden);
                }
                bf.set_call_conventions(CC_FASTCC);
                bf.add_attribute(AttributeLoc::Param(0), noalias);
                bf.add_attribute(AttributeLoc::Function, no_stack_probe);
                all_bright_fns.push(Some(bf));
            } else {
                all_bright_fns.push(None);
            }
        }

        let cg = Self {
            ctx,
            module,
            builder,
            tbaa,
            i1_ty,
            i8_ty,
            i32_ty,
            i64_ty,
            ptr_ty,
            ctx_ty,
            cb_void_u32_ty,
            cb_void_u32_u32_ty,
            cb_u32_u32_ty,
            cb_u32_u32_u32_ty,
            image_len,
            helpers: Helpers {
                read_global,
                write_global,
                read_dyn,
                write_dyn,
                bb_obj_load,
                bb_field_ptr_add,
                bb_obj_next,
                fpu_push,
                fpu_pop,
                sdiv,
                srem,
                intr_round_f64,
                intr_fabs_f64,
                intr_abs_i32,
            },
            all_bb_fns,
            all_bright_fns,
            func_meta: func_meta.to_vec(),
        };
        if define_helpers {
            cg.build_helpers()?;
        }
        Ok(cg)
    }

    fn gep_ctx(&self, ctx_p: PointerValue<'ctx>, field: u32) -> Result<PointerValue<'ctx>, String> {
        self.builder
            .build_struct_gep(self.ctx_ty, ctx_p, field, "")
            .map_err(|e| format!("gep_ctx({field}): {e}"))
    }

    fn load_tbaa_i32(
        &self,
        ptr: PointerValue<'ctx>,
        tag: MetadataValue<'ctx>,
        align: u32,
    ) -> Result<IntValue<'ctx>, String> {
        let v = self
            .builder
            .build_load(self.i32_ty, ptr, "")
            .map_err(|e| format!("load i32: {e}"))?;
        if let Some(inst) = v.as_instruction_value() {
            let _ = inst.set_alignment(align);
            let _ = inst.set_metadata(tag, self.tbaa.kind);
        }
        Ok(v.into_int_value())
    }

    fn load_tbaa_i64(
        &self,
        ptr: PointerValue<'ctx>,
        tag: MetadataValue<'ctx>,
    ) -> Result<IntValue<'ctx>, String> {
        let v = self
            .builder
            .build_load(self.i64_ty, ptr, "")
            .map_err(|e| format!("load i64: {e}"))?;
        if let Some(inst) = v.as_instruction_value() {
            let _ = inst.set_alignment(8);
            let _ = inst.set_metadata(tag, self.tbaa.kind);
        }
        Ok(v.into_int_value())
    }

    fn load_tbaa_ptr(
        &self,
        ptr: PointerValue<'ctx>,
        tag: MetadataValue<'ctx>,
        invariant: bool,
    ) -> Result<PointerValue<'ctx>, String> {
        let v = self
            .builder
            .build_load(self.ptr_ty, ptr, "")
            .map_err(|e| format!("load ptr: {e}"))?;
        if let Some(inst) = v.as_instruction_value() {
            let _ = inst.set_alignment(8);
            let _ = inst.set_metadata(tag, self.tbaa.kind);
            if invariant {
                let _ = inst.set_metadata(self.tbaa.empty_md, self.tbaa.inv_load_kind);
            }
        }
        Ok(v.into_pointer_value())
    }

    fn load_tbaa_f64(
        &self,
        ptr: PointerValue<'ctx>,
        tag: MetadataValue<'ctx>,
    ) -> Result<FloatValue<'ctx>, String> {
        let v = self
            .builder
            .build_load(self.ctx.f64_type(), ptr, "")
            .map_err(|e| format!("load f64: {e}"))?;
        if let Some(inst) = v.as_instruction_value() {
            let _ = inst.set_alignment(8);
            let _ = inst.set_metadata(tag, self.tbaa.kind);
        }
        Ok(v.into_float_value())
    }

    fn store_tbaa<V: inkwell::values::BasicValue<'ctx>>(
        &self,
        ptr: PointerValue<'ctx>,
        val: V,
        tag: MetadataValue<'ctx>,
        align: u32,
    ) -> Result<(), String> {
        let st = self
            .builder
            .build_store(ptr, val)
            .map_err(|e| format!("store: {e}"))?;
        let _ = st.set_alignment(align);
        let _ = st.set_metadata(tag, self.tbaa.kind);
        Ok(())
    }

    fn load_alloca_i32(&self, ptr: PointerValue<'ctx>) -> IntValue<'ctx> {
        let v = self.builder.build_load(self.i32_ty, ptr, "").unwrap();
        if let Some(inst) = v.as_instruction_value() {
            let _ = inst.set_alignment(4);
        }
        v.into_int_value()
    }

    fn store_alloca_i32(&self, ptr: PointerValue<'ctx>, val: IntValue<'ctx>) {
        let st = self.builder.build_store(ptr, val).unwrap();
        let _ = st.set_alignment(4);
    }

    fn call_fast(
        &self,
        func: FunctionValue<'ctx>,
        args: &[BasicMetadataValueEnum<'ctx>],
    ) -> inkwell::values::CallSiteValue<'ctx> {
        let cs = self.builder.build_call(func, args, "").unwrap();
        cs.set_call_convention(CC_FASTCC);
        cs
    }

    fn emit_inline_read_stack(
        &self,
        stack_ptr: PointerValue<'ctx>,
        addr: IntValue<'ctx>,
    ) -> Result<IntValue<'ctx>, String> {
        let off = self
            .builder
            .build_int_sub(addr, self.i32_ty.const_int(STACK_BASE as u64, false), "")
            .unwrap();
        let masked = self
            .builder
            .build_and(off, self.i32_ty.const_int(STACK_MAX_OFF as u64, false), "")
            .unwrap();
        let off64 = self.builder.build_int_z_extend(masked, self.i64_ty, "").unwrap();
        let p = unsafe {
            self.builder
                .build_in_bounds_gep(self.i8_ty, stack_ptr, &[off64], "")
                .unwrap()
        };
        self.load_tbaa_i32(p, self.tbaa.vm_stack, 1)
    }

    fn emit_inline_write_stack(
        &self,
        stack_ptr: PointerValue<'ctx>,
        addr: IntValue<'ctx>,
        val: IntValue<'ctx>,
    ) -> Result<(), String> {
        let off = self
            .builder
            .build_int_sub(addr, self.i32_ty.const_int(STACK_BASE as u64, false), "")
            .unwrap();
        let masked = self
            .builder
            .build_and(off, self.i32_ty.const_int(STACK_MAX_OFF as u64, false), "")
            .unwrap();
        let off64 = self.builder.build_int_z_extend(masked, self.i64_ty, "").unwrap();
        let p = unsafe {
            self.builder
                .build_in_bounds_gep(self.i8_ty, stack_ptr, &[off64], "")
                .unwrap()
        };
        self.store_tbaa(p, val, self.tbaa.vm_stack, 1)
    }

    fn gep_reg(&self, ctx_p: PointerValue<'ctx>, reg: u8) -> Result<PointerValue<'ctx>, String> {
        let arr = self.gep_ctx(ctx_p, F_REGS)?;
        unsafe {
            self.builder
                .build_in_bounds_gep(
                    self.i32_ty.array_type(6),
                    arr,
                    &[self.i32_ty.const_zero(), self.i32_ty.const_int(reg as u64, false)],
                    "",
                )
                .map_err(|e| format!("gep_reg: {e}"))
        }
    }

    fn gep_fpu_slot(
        &self,
        ctx_p: PointerValue<'ctx>,
        idx: IntValue<'ctx>,
    ) -> Result<PointerValue<'ctx>, String> {
        let arr = self.gep_ctx(ctx_p, F_FPU_SLOTS)?;
        unsafe {
            self.builder
                .build_in_bounds_gep(
                    self.ctx.f64_type().array_type(16),
                    arr,
                    &[self.i32_ty.const_zero(), idx],
                    "",
                )
                .map_err(|e| format!("gep_fpu_slot: {e}"))
        }
    }

    fn call_ctx_cb_void_u32(
        &self,
        ctx_p: PointerValue<'ctx>,
        field: u32,
        a0: IntValue<'ctx>,
    ) -> Result<(), String> {
        let fp = self.load_tbaa_ptr(self.gep_ctx(ctx_p, field)?, self.tbaa.ctx_callbacks, true)?;
        self.builder
            .build_indirect_call(self.cb_void_u32_ty, fp, &[ctx_p.into(), a0.into()], "")
            .map_err(|e| format!("indirect call: {e}"))?;
        Ok(())
    }

    fn call_ctx_cb_void_u32_u32(
        &self,
        ctx_p: PointerValue<'ctx>,
        field: u32,
        a0: IntValue<'ctx>,
        a1: IntValue<'ctx>,
    ) -> Result<(), String> {
        let fp = self.load_tbaa_ptr(self.gep_ctx(ctx_p, field)?, self.tbaa.ctx_callbacks, true)?;
        self.builder
            .build_indirect_call(
                self.cb_void_u32_u32_ty,
                fp,
                &[ctx_p.into(), a0.into(), a1.into()],
                "",
            )
            .map_err(|e| format!("indirect call: {e}"))?;
        Ok(())
    }

    fn call_ctx_cb_u32_u32(
        &self,
        ctx_p: PointerValue<'ctx>,
        field: u32,
        a0: IntValue<'ctx>,
    ) -> Result<IntValue<'ctx>, String> {
        let fp = self.load_tbaa_ptr(self.gep_ctx(ctx_p, field)?, self.tbaa.ctx_callbacks, true)?;
        let cs = self
            .builder
            .build_indirect_call(self.cb_u32_u32_ty, fp, &[ctx_p.into(), a0.into()], "")
            .map_err(|e| format!("indirect call: {e}"))?;
        Ok(cs.try_as_basic_value().unwrap_basic().into_int_value())
    }

    fn call_ctx_cb_u32_u32_u32(
        &self,
        ctx_p: PointerValue<'ctx>,
        field: u32,
        a0: IntValue<'ctx>,
        a1: IntValue<'ctx>,
    ) -> Result<IntValue<'ctx>, String> {
        let fp = self.load_tbaa_ptr(self.gep_ctx(ctx_p, field)?, self.tbaa.ctx_callbacks, true)?;
        let cs = self
            .builder
            .build_indirect_call(
                self.cb_u32_u32_u32_ty,
                fp,
                &[ctx_p.into(), a0.into(), a1.into()],
                "",
            )
            .map_err(|e| format!("indirect call: {e}"))?;
        Ok(cs.try_as_basic_value().unwrap_basic().into_int_value())
    }

    fn build_mem_read_helper(
        &self,
        func: FunctionValue<'ctx>,
        base: u32,
        ptr_field: u32,
        ptr_tag: MetadataValue<'ctx>,
        len_field: (u32, MetadataValue<'ctx>),
        mem_tag: MetadataValue<'ctx>,
    ) -> Result<(), String> {
        let entry = self.ctx.append_basic_block(func, "entry");
        let fast = self.ctx.append_basic_block(func, "fast");
        let slow = self.ctx.append_basic_block(func, "slow");
        self.builder.position_at_end(entry);
        let ctx_p = func.get_nth_param(0).unwrap().into_pointer_value();
        let addr = func.get_nth_param(1).unwrap().into_int_value();
        let off = self
            .builder
            .build_int_sub(addr, self.i32_ty.const_int(base as u64, false), "off")
            .unwrap();
        let len = self.load_tbaa_i32(self.gep_ctx(ctx_p, len_field.0)?, len_field.1, 4)?;
        let has = self
            .builder
            .build_int_compare(IntPredicate::UGE, len, self.i32_ty.const_int(4, false), "")
            .unwrap();
        let lim = self
            .builder
            .build_int_sub(len, self.i32_ty.const_int(4, false), "")
            .unwrap();
        let inb = self
            .builder
            .build_int_compare(IntPredicate::ULE, off, lim, "")
            .unwrap();
        let ok = self.builder.build_and(has, inb, "").unwrap();
        self.builder.build_conditional_branch(ok, fast, slow).unwrap();

        self.builder.position_at_end(fast);
        let base_p = self.load_tbaa_ptr(self.gep_ctx(ctx_p, ptr_field)?, ptr_tag, false)?;
        let off64 = self.builder.build_int_z_extend(off, self.i64_ty, "").unwrap();
        let p = unsafe { self.builder.build_in_bounds_gep(self.i8_ty, base_p, &[off64], "").unwrap() };
        let v = self.load_tbaa_i32(p, mem_tag, 1)?;
        self.builder.build_return(Some(&v)).unwrap();

        self.builder.position_at_end(slow);
        let sv = self.call_ctx_cb_u32_u32(ctx_p, F_FN_MEM_READ32, addr)?;
        self.builder.build_return(Some(&sv)).unwrap();
        Ok(())
    }

    fn build_mem_write_helper(
        &self,
        func: FunctionValue<'ctx>,
        base: u32,
        ptr_field: u32,
        ptr_tag: MetadataValue<'ctx>,
        len_field: (u32, MetadataValue<'ctx>),
        mem_tag: MetadataValue<'ctx>,
    ) -> Result<(), String> {
        let entry = self.ctx.append_basic_block(func, "entry");
        let fast = self.ctx.append_basic_block(func, "fast");
        let slow = self.ctx.append_basic_block(func, "slow");
        self.builder.position_at_end(entry);
        let ctx_p = func.get_nth_param(0).unwrap().into_pointer_value();
        let addr = func.get_nth_param(1).unwrap().into_int_value();
        let val = func.get_nth_param(2).unwrap().into_int_value();
        let off = self
            .builder
            .build_int_sub(addr, self.i32_ty.const_int(base as u64, false), "off")
            .unwrap();
        let len = self.load_tbaa_i32(self.gep_ctx(ctx_p, len_field.0)?, len_field.1, 4)?;
        let has = self
            .builder
            .build_int_compare(IntPredicate::UGE, len, self.i32_ty.const_int(4, false), "")
            .unwrap();
        let lim = self
            .builder
            .build_int_sub(len, self.i32_ty.const_int(4, false), "")
            .unwrap();
        let inb = self
            .builder
            .build_int_compare(IntPredicate::ULE, off, lim, "")
            .unwrap();
        let ok = self.builder.build_and(has, inb, "").unwrap();
        self.builder.build_conditional_branch(ok, fast, slow).unwrap();

        self.builder.position_at_end(fast);
        let base_p = self.load_tbaa_ptr(self.gep_ctx(ctx_p, ptr_field)?, ptr_tag, false)?;
        let off64 = self.builder.build_int_z_extend(off, self.i64_ty, "").unwrap();
        let p = unsafe { self.builder.build_in_bounds_gep(self.i8_ty, base_p, &[off64], "").unwrap() };
        self.store_tbaa(p, val, mem_tag, 1)?;
        self.builder.build_return(None).unwrap();

        self.builder.position_at_end(slow);
        self.call_ctx_cb_void_u32_u32(ctx_p, F_FN_MEM_WRITE32, addr, val)?;
        self.builder.build_return(None).unwrap();
        Ok(())
    }

    fn build_helpers(&self) -> Result<(), String> {
        self.build_mem_read_helper(
            self.helpers.read_global,
            IMAGE_BASE,
            F_IMAGE_PTR,
            self.tbaa.ctx_image_ptr,
            (F_IMAGE_LEN, self.tbaa.ctx_image_len),
            self.tbaa.vm_global,
        )?;
        self.build_mem_write_helper(
            self.helpers.write_global,
            IMAGE_BASE,
            F_IMAGE_PTR,
            self.tbaa.ctx_image_ptr,
            (F_IMAGE_LEN, self.tbaa.ctx_image_len),
            self.tbaa.vm_global,
        )?;
        self.build_mem_read_helper(
            self.helpers.read_dyn,
            HEAP_BASE,
            F_HEAP_PTR,
            self.tbaa.ctx_heap_ptr,
            (F_HEAP_LEN, self.tbaa.ctx_heap_len),
            self.tbaa.vm_heap,
        )?;
        self.build_mem_write_helper(
            self.helpers.write_dyn,
            HEAP_BASE,
            F_HEAP_PTR,
            self.tbaa.ctx_heap_ptr,
            (F_HEAP_LEN, self.tbaa.ctx_heap_len),
            self.tbaa.vm_heap,
        )?;

        // __uer_rt_bb_obj_load(ctx, obj)
        {
            let f = self.helpers.bb_obj_load;
            let entry = self.ctx.append_basic_block(f, "entry");
            let do_load = self.ctx.append_basic_block(f, "do_load");
            let ret0 = self.ctx.append_basic_block(f, "ret0");
            self.builder.position_at_end(entry);
            let ctx_p = f.get_nth_param(0).unwrap().into_pointer_value();
            let obj = f.get_nth_param(1).unwrap().into_int_value();
            let nz = self
                .builder
                .build_int_compare(IntPredicate::NE, obj, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(nz, do_load, ret0).unwrap();
            self.builder.position_at_end(do_load);
            let v = self
                .call_fast(self.helpers.read_dyn, &[ctx_p.into(), obj.into()])
                .try_as_basic_value()
                .unwrap_basic();
            self.builder.build_return(Some(&v)).unwrap();
            self.builder.position_at_end(ret0);
            self.builder.build_return(Some(&self.i32_ty.const_zero())).unwrap();
        }

        // __uer_rt_bb_field_ptr_add(ctx, fields, off)
        {
            let f = self.helpers.bb_field_ptr_add;
            let entry = self.ctx.append_basic_block(f, "entry");
            let ok = self.ctx.append_basic_block(f, "ok");
            let null_bb = self.ctx.append_basic_block(f, "null");
            self.builder.position_at_end(entry);
            let ctx_p = f.get_nth_param(0).unwrap().into_pointer_value();
            let fields = f.get_nth_param(1).unwrap().into_int_value();
            let off = f.get_nth_param(2).unwrap().into_int_value();
            let nz = self
                .builder
                .build_int_compare(IntPredicate::NE, fields, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(nz, ok, null_bb).unwrap();
            self.builder.position_at_end(ok);
            let sum = self.builder.build_int_add(fields, off, "").unwrap();
            self.builder.build_return(Some(&sum)).unwrap();
            self.builder.position_at_end(null_bb);
            let dummy = self.i32_ty.const_int(DUMMY_PTR_ADDR as u64, false);
            self.call_fast(
                self.helpers.write_dyn,
                &[ctx_p.into(), dummy.into(), self.i32_ty.const_zero().into()],
            );
            self.builder.build_return(Some(&dummy)).unwrap();
        }

        // __uer_rt_bb_obj_next(ctx, obj0)
        {
            let f = self.helpers.bb_obj_next;
            let entry = self.ctx.append_basic_block(f, "entry");
            let loop_bb = self.ctx.append_basic_block(f, "loop");
            let chk_ty = self.ctx.append_basic_block(f, "chk_ty");
            let loop_cont = self.ctx.append_basic_block(f, "loop_cont");
            let done_ok = self.ctx.append_basic_block(f, "done_ok");
            let done0 = self.ctx.append_basic_block(f, "done0");

            self.builder.position_at_end(entry);
            let ctx_p = f.get_nth_param(0).unwrap().into_pointer_value();
            let obj0 = f.get_nth_param(1).unwrap().into_int_value();
            let z0 = self
                .builder
                .build_int_compare(IntPredicate::EQ, obj0, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(z0, done0, loop_bb).unwrap();

            self.builder.position_at_end(loop_bb);
            let cur_phi = self.builder.build_phi(self.i32_ty, "cur").unwrap();
            let cur = cur_phi.as_basic_value().into_int_value();
            let p4 = self
                .builder
                .build_int_add(cur, self.i32_ty.const_int(4, false), "")
                .unwrap();
            let nxt = self
                .call_fast(self.helpers.read_dyn, &[ctx_p.into(), p4.into()])
                .try_as_basic_value()
                .unwrap_basic()
                .into_int_value();
            let nz = self
                .builder
                .build_int_compare(IntPredicate::EQ, nxt, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(nz, done0, chk_ty).unwrap();

            self.builder.position_at_end(chk_ty);
            let p12 = self
                .builder
                .build_int_add(nxt, self.i32_ty.const_int(12, false), "")
                .unwrap();
            let ty = self
                .call_fast(self.helpers.read_dyn, &[ctx_p.into(), p12.into()])
                .try_as_basic_value()
                .unwrap_basic()
                .into_int_value();
            let tz = self
                .builder
                .build_int_compare(IntPredicate::EQ, ty, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(tz, done0, loop_cont).unwrap();

            self.builder.position_at_end(loop_cont);
            let fld = self
                .call_fast(self.helpers.read_dyn, &[ctx_p.into(), nxt.into()])
                .try_as_basic_value()
                .unwrap_basic()
                .into_int_value();
            let fz = self
                .builder
                .build_int_compare(IntPredicate::NE, fld, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(fz, done_ok, loop_bb).unwrap();
            cur_phi.add_incoming(&[(&obj0, entry), (&nxt, loop_cont)]);

            self.builder.position_at_end(done_ok);
            self.builder.build_return(Some(&nxt)).unwrap();
            self.builder.position_at_end(done0);
            self.builder.build_return(Some(&self.i32_ty.const_zero())).unwrap();
        }

        // __uer_rt_fpu_push(ctx, double)
        {
            let f = self.helpers.fpu_push;
            let entry = self.ctx.append_basic_block(f, "entry");
            self.builder.position_at_end(entry);
            let ctx_p = f.get_nth_param(0).unwrap().into_pointer_value();
            let v = f.get_nth_param(1).unwrap().into_float_value();
            let tp = self.gep_ctx(ctx_p, F_FPU_TOP)?;
            let t = self.load_tbaa_i32(tp, self.tbaa.ctx_fpu_top, 4)?;
            let lt15 = self
                .builder
                .build_int_compare(IntPredicate::ULT, t, self.i32_ty.const_int(15, false), "")
                .unwrap();
            let idx = self
                .builder
                .build_select(lt15, t, self.i32_ty.const_int(15, false), "")
                .unwrap()
                .into_int_value();
            let sp = self.gep_fpu_slot(ctx_p, idx)?;
            self.store_tbaa(sp, v, self.tbaa.ctx_fpu_slots, 8)?;
            let lt16 = self
                .builder
                .build_int_compare(IntPredicate::ULT, t, self.i32_ty.const_int(16, false), "")
                .unwrap();
            let nt = self
                .builder
                .build_int_add(t, self.i32_ty.const_int(1, false), "")
                .unwrap();
            let ft = self
                .builder
                .build_select(lt16, nt, t, "")
                .unwrap()
                .into_int_value();
            self.store_tbaa(tp, ft, self.tbaa.ctx_fpu_top, 4)?;
            self.builder.build_return(None).unwrap();
        }

        // __uer_rt_fpu_pop(ctx) -> double
        {
            let f = self.helpers.fpu_pop;
            let entry = self.ctx.append_basic_block(f, "entry");
            let pop = self.ctx.append_basic_block(f, "pop");
            let empty = self.ctx.append_basic_block(f, "empty");
            self.builder.position_at_end(entry);
            let ctx_p = f.get_nth_param(0).unwrap().into_pointer_value();
            let tp = self.gep_ctx(ctx_p, F_FPU_TOP)?;
            let t = self.load_tbaa_i32(tp, self.tbaa.ctx_fpu_top, 4)?;
            let gt0 = self
                .builder
                .build_int_compare(IntPredicate::UGT, t, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(gt0, pop, empty).unwrap();
            self.builder.position_at_end(pop);
            let nt = self
                .builder
                .build_int_sub(t, self.i32_ty.const_int(1, false), "")
                .unwrap();
            self.store_tbaa(tp, nt, self.tbaa.ctx_fpu_top, 4)?;
            let sp = self.gep_fpu_slot(ctx_p, nt)?;
            let v = self.load_tbaa_f64(sp, self.tbaa.ctx_fpu_slots)?;
            self.builder.build_return(Some(&v)).unwrap();
            self.builder.position_at_end(empty);
            self.builder
                .build_return(Some(&self.ctx.f64_type().const_float(0.0)))
                .unwrap();
        }

        // __uer_rt_sdiv / __uer_rt_srem (safe zero and INT_MIN/-1 guarded)
        for (f, is_rem) in [(self.helpers.sdiv, false), (self.helpers.srem, true)] {
            let entry = self.ctx.append_basic_block(f, "entry");
            let chk_ovf = self.ctx.append_basic_block(f, "chk_ovf");
            let do_op = self.ctx.append_basic_block(f, "do_op");
            let ret_ovf = self.ctx.append_basic_block(f, "ret_ovf");
            let ret0 = self.ctx.append_basic_block(f, "ret0");
            self.builder.position_at_end(entry);
            let a = f.get_nth_param(0).unwrap().into_int_value();
            let b = f.get_nth_param(1).unwrap().into_int_value();
            let bz = self
                .builder
                .build_int_compare(IntPredicate::EQ, b, self.i32_ty.const_zero(), "")
                .unwrap();
            self.builder.build_conditional_branch(bz, ret0, chk_ovf).unwrap();
            self.builder.position_at_end(chk_ovf);
            let amin = self
                .builder
                .build_int_compare(
                    IntPredicate::EQ,
                    a,
                    self.i32_ty.const_int(i32::MIN as u32 as u64, false),
                    "",
                )
                .unwrap();
            let bm1 = self
                .builder
                .build_int_compare(IntPredicate::EQ, b, self.i32_ty.const_all_ones(), "")
                .unwrap();
            let ovf = self.builder.build_and(amin, bm1, "").unwrap();
            self.builder.build_conditional_branch(ovf, ret_ovf, do_op).unwrap();
            self.builder.position_at_end(do_op);
            let res = if is_rem {
                self.builder.build_int_signed_rem(a, b, "").unwrap()
            } else {
                self.builder.build_int_signed_div(a, b, "").unwrap()
            };
            self.builder.build_return(Some(&res)).unwrap();
            self.builder.position_at_end(ret_ovf);
            let ovf_val = if is_rem {
                self.i32_ty.const_zero()
            } else {
                self.i32_ty.const_int(i32::MIN as u32 as u64, false)
            };
            self.builder.build_return(Some(&ovf_val)).unwrap();
            self.builder.position_at_end(ret0);
            self.builder.build_return(Some(&self.i32_ty.const_zero())).unwrap();
        }
        Ok(())
    }

    fn emit_stop_check(
        &self,
        func: FunctionValue<'ctx>,
        ctx_p: PointerValue<'ctx>,
        early_ret_bb: inkwell::basic_block::BasicBlock<'ctx>,
    ) -> Result<(), String> {
        let st_v = self.load_tbaa_i32(self.gep_ctx(ctx_p, F_STOP_REQ)?, self.tbaa.ctx_stop_req, 4)?;
        let nz = self
            .builder
            .build_int_compare(IntPredicate::NE, st_v, self.i32_ty.const_zero(), "")
            .unwrap();
        let cont = self.ctx.append_basic_block(func, "cont");
        self.builder.build_conditional_branch(nz, early_ret_bb, cont).unwrap();
        self.builder.position_at_end(cont);
        Ok(())
    }

    fn emit_func(&self, f: &SsaFunc) -> Result<(), String> {
        if let Some(bright_fn) = self.all_bright_fns[f.id] {
            self.emit_func_body(f, bright_fn, true)?;
            // Emit thin C-ABI trampoline `bb_fn_N(ctx, entry_bb)` for dynamic dispatch (`bb_aot_call_fn`)
            let wrap_fn = self.all_bb_fns[f.id];
            let entry = self.ctx.append_basic_block(wrap_fn, "entry");
            self.builder.position_at_end(entry);
            let ctx_p = wrap_fn.get_nth_param(0).unwrap().into_pointer_value();
            let sp_p = self.gep_ctx(ctx_p, F_ESP)?;
            let sp = self.load_tbaa_i32(sp_p, self.tbaa.ctx_esp, 4)?;
            let ret_eax = self
                .call_fast(bright_fn, &[ctx_p.into(), sp.into()])
                .try_as_basic_value()
                .unwrap_basic()
                .into_int_value();
            self.store_tbaa(self.gep_reg(ctx_p, 0)?, ret_eax, self.tbaa.ctx_regs[0], 4)?;
            let nsp = self
                .builder
                .build_int_add(sp, self.i32_ty.const_int(4 + f.param_bytes as u64, false), "")
                .unwrap();
            self.store_tbaa(sp_p, nsp, self.tbaa.ctx_esp, 4)?;
            self.builder.build_return(None).unwrap();
            Ok(())
        } else {
            self.emit_func_body(f, self.all_bb_fns[f.id], false)
        }
    }

    fn emit_func_body(
        &self,
        f: &SsaFunc,
        ll_fn: FunctionValue<'ctx>,
        bright: bool,
    ) -> Result<(), String> {
        let ctx_p = ll_fn.get_nth_param(0).unwrap().into_pointer_value();

        let entry_bb = self.ctx.append_basic_block(ll_fn, "entry");
        let early_ret_bb = self.ctx.append_basic_block(ll_fn, "early_ret");
        self.builder.position_at_end(early_ret_bb);
        if bright {
            self.builder
                .build_return(Some(&self.i32_ty.const_zero()))
                .unwrap();
        } else {
            self.builder.build_return(None).unwrap();
        }

        let mut ll_bbs = Vec::with_capacity(f.blocks.len());
        for bb in &f.blocks {
            ll_bbs.push(self.ctx.append_basic_block(ll_fn, &format!("bb{}", bb.id)));
        }

        self.builder.position_at_end(entry_bb);
        if ll_bbs.is_empty() {
            if bright {
                self.builder
                    .build_return(Some(&self.i32_ty.const_zero()))
                    .unwrap();
            } else {
                self.builder.build_return(None).unwrap();
            }
            return Ok(());
        }

        // Load process-invariant memory bases ONCE per function (zero post-call reloads!)
        let stack_ptr = self.load_tbaa_ptr(
            self.gep_ctx(ctx_p, F_STACK_PTR)?,
            self.tbaa.ctx_stack_ptr,
            true,
        )?;
        let image_ptr = self.load_tbaa_ptr(
            self.gep_ctx(ctx_p, F_IMAGE_PTR)?,
            self.tbaa.ctx_image_ptr,
            true,
        )?;

        // Striga-style local `alloca` state for brightened Blitz3D functions!
        let local_state = if bright {
            let entry_esp = ll_fn.get_nth_param(1).unwrap().into_int_value();
            let regs = [
                self.builder.build_alloca(self.i32_ty, "r_eax").unwrap(),
                self.builder.build_alloca(self.i32_ty, "r_ebx").unwrap(),
                self.builder.build_alloca(self.i32_ty, "r_ecx").unwrap(),
                self.builder.build_alloca(self.i32_ty, "r_edx").unwrap(),
                self.builder.build_alloca(self.i32_ty, "r_edi").unwrap(),
                self.builder.build_alloca(self.i32_ty, "r_esi").unwrap(),
            ];
            let esp = self.builder.build_alloca(self.i32_ty, "r_esp").unwrap();
            let ebp = self.builder.build_alloca(self.i32_ty, "r_ebp").unwrap();
            let cmp_lhs = self.builder.build_alloca(self.i32_ty, "cmp_l").unwrap();
            let cmp_rhs = self.builder.build_alloca(self.i32_ty, "cmp_r").unwrap();
            self.store_alloca_i32(esp, entry_esp);
            // Zero-init eax so void functions have deterministic return value
            self.store_alloca_i32(regs[0], self.i32_ty.const_zero());
            let mut locals = HashMap::with_capacity(f.promoted_locals.len());
            for &off in &f.promoted_locals {
                let a = self
                    .builder
                    .build_alloca(self.i32_ty, &format!("loc_{off}"))
                    .unwrap();
                locals.insert(off, a);
            }
            Some(BrightLocalState {
                regs,
                esp,
                ebp,
                cmp_lhs,
                cmp_rhs,
                locals,
                entry_esp,
            })
        } else {
            None
        };

        if bright || f.entry_bbs.len() <= 1 {
            self.builder.build_unconditional_branch(ll_bbs[0]).unwrap();
        } else {
            let entry_arg = ll_fn.get_nth_param(1).unwrap().into_int_value();
            let cases: Vec<_> = f
                .entry_bbs
                .iter()
                .filter(|&&b| b != 0 && (b as usize) < ll_bbs.len())
                .map(|&b| (self.i32_ty.const_int(b as u64, false), ll_bbs[b as usize]))
                .collect();
            self.builder.build_switch(entry_arg, ll_bbs[0], &cases).unwrap();
        }

        let mut vals: Vec<Option<BasicValueEnum<'ctx>>> = vec![None; f.value_types.len()];
        let get_i32 = |vals: &[Option<BasicValueEnum<'ctx>>], v: ValueId| -> IntValue<'ctx> {
            vals[v.0 as usize].unwrap().into_int_value()
        };
        let get_f64 = |vals: &[Option<BasicValueEnum<'ctx>>], v: ValueId| -> FloatValue<'ctx> {
            vals[v.0 as usize].unwrap().into_float_value()
        };
        let get_i1 = |vals: &[Option<BasicValueEnum<'ctx>>], v: ValueId| -> IntValue<'ctx> {
            vals[v.0 as usize].unwrap().into_int_value()
        };

        let f32_ty = self.ctx.f32_type();
        let f64_ty = self.ctx.f64_type();

        for (bb_idx, bb) in f.blocks.iter().enumerate() {
            self.builder.position_at_end(ll_bbs[bb_idx]);
            for inst in &bb.insts {
                let produced: Option<BasicValueEnum<'ctx>> = match inst.op {
                    SsaOp::ConstI32(c) => Some(self.i32_ty.const_int(c as u64, false).into()),
                    SsaOp::ConstF64(bits) => Some(f64_ty.const_float(f64::from_bits(bits)).into()),
                    SsaOp::ConstI1(b) => Some(self.i1_ty.const_int(u64::from(b), false).into()),
                    SsaOp::GetReg(r) => {
                        if let Some(ref st) = local_state {
                            Some(self.load_alloca_i32(st.regs[r as usize]).into())
                        } else {
                            Some(
                                self.load_tbaa_i32(
                                    self.gep_reg(ctx_p, r)?,
                                    self.tbaa.ctx_regs[r as usize],
                                    4,
                                )?
                                .into(),
                            )
                        }
                    }
                    SsaOp::SetReg(r, v) => {
                        if let Some(ref st) = local_state {
                            self.store_alloca_i32(st.regs[r as usize], get_i32(&vals, v));
                        } else {
                            self.store_tbaa(
                                self.gep_reg(ctx_p, r)?,
                                get_i32(&vals, v),
                                self.tbaa.ctx_regs[r as usize],
                                4,
                            )?;
                        }
                        None
                    }
                    SsaOp::GetEsp => {
                        if let Some(ref st) = local_state {
                            Some(self.load_alloca_i32(st.esp).into())
                        } else {
                            Some(
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_ESP)?,
                                    self.tbaa.ctx_esp,
                                    4,
                                )?
                                .into(),
                            )
                        }
                    }
                    SsaOp::SetEsp(v) => {
                        if let Some(ref st) = local_state {
                            self.store_alloca_i32(st.esp, get_i32(&vals, v));
                        } else {
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_ESP)?,
                                get_i32(&vals, v),
                                self.tbaa.ctx_esp,
                                4,
                            )?;
                        }
                        None
                    }
                    SsaOp::GetEbp => {
                        if let Some(ref st) = local_state {
                            Some(self.load_alloca_i32(st.ebp).into())
                        } else {
                            Some(
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_EBP)?,
                                    self.tbaa.ctx_ebp,
                                    4,
                                )?
                                .into(),
                            )
                        }
                    }
                    SsaOp::SetEbp(v) => {
                        if let Some(ref st) = local_state {
                            self.store_alloca_i32(st.ebp, get_i32(&vals, v));
                        } else {
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_EBP)?,
                                get_i32(&vals, v),
                                self.tbaa.ctx_ebp,
                                4,
                            )?;
                        }
                        None
                    }
                    SsaOp::GetCmpLhs => {
                        if let Some(ref st) = local_state {
                            Some(self.load_alloca_i32(st.cmp_lhs).into())
                        } else {
                            Some(
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_CMP_LHS)?,
                                    self.tbaa.ctx_cmp_lhs,
                                    4,
                                )?
                                .into(),
                            )
                        }
                    }
                    SsaOp::GetCmpRhs => {
                        if let Some(ref st) = local_state {
                            Some(self.load_alloca_i32(st.cmp_rhs).into())
                        } else {
                            Some(
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_CMP_RHS)?,
                                    self.tbaa.ctx_cmp_rhs,
                                    4,
                                )?
                                .into(),
                            )
                        }
                    }
                    SsaOp::SetCmp(l, r) => {
                        if let Some(ref st) = local_state {
                            self.store_alloca_i32(st.cmp_lhs, get_i32(&vals, l));
                            self.store_alloca_i32(st.cmp_rhs, get_i32(&vals, r));
                        } else {
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_CMP_LHS)?,
                                get_i32(&vals, l),
                                self.tbaa.ctx_cmp_lhs,
                                4,
                            )?;
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_CMP_RHS)?,
                                get_i32(&vals, r),
                                self.tbaa.ctx_cmp_rhs,
                                4,
                            )?;
                        }
                        None
                    }
                    SsaOp::FpuPush(v) => {
                        self.call_fast(
                            self.helpers.fpu_push,
                            &[ctx_p.into(), get_f64(&vals, v).into()],
                        );
                        None
                    }
                    SsaOp::FpuPop => Some(
                        self.call_fast(self.helpers.fpu_pop, &[ctx_p.into()])
                            .try_as_basic_value()
                            .unwrap_basic(),
                    ),
                    SsaOp::LoadLocal(off) => {
                        let slot = local_state
                            .as_ref()
                            .and_then(|st| st.locals.get(&off).copied())
                            .ok_or_else(|| format!("missing promoted local {off}"))?;
                        Some(self.load_alloca_i32(slot).into())
                    }
                    SsaOp::StoreLocal(off, v) => {
                        let slot = local_state
                            .as_ref()
                            .and_then(|st| st.locals.get(&off).copied())
                            .ok_or_else(|| format!("missing promoted local {off}"))?;
                        self.store_alloca_i32(slot, get_i32(&vals, v));
                        None
                    }
                    SsaOp::LoadStack(a) => {
                        Some(self.emit_inline_read_stack(stack_ptr, get_i32(&vals, a))?.into())
                    }
                    SsaOp::StoreStack(a, v) => {
                        self.emit_inline_write_stack(
                            stack_ptr,
                            get_i32(&vals, a),
                            get_i32(&vals, v),
                        )?;
                        None
                    }
                    SsaOp::LoadGlobal(addr) => {
                        let off = addr.wrapping_sub(IMAGE_BASE);
                        if self.image_len >= 4 && off <= self.image_len - 4 {
                            let p = unsafe {
                                self.builder
                                    .build_in_bounds_gep(
                                        self.i8_ty,
                                        image_ptr,
                                        &[self.i64_ty.const_int(off as u64, false)],
                                        "",
                                    )
                                    .unwrap()
                            };
                            Some(self.load_tbaa_i32(p, self.tbaa.vm_global, 1)?.into())
                        } else {
                            Some(
                                self.call_fast(
                                    self.helpers.read_global,
                                    &[ctx_p.into(), self.i32_ty.const_int(addr as u64, false).into()],
                                )
                                .try_as_basic_value()
                                .unwrap_basic(),
                            )
                        }
                    }
                    SsaOp::StoreGlobal(addr, v) => {
                        let off = addr.wrapping_sub(IMAGE_BASE);
                        if self.image_len >= 4 && off <= self.image_len - 4 {
                            let p = unsafe {
                                self.builder
                                    .build_in_bounds_gep(
                                        self.i8_ty,
                                        image_ptr,
                                        &[self.i64_ty.const_int(off as u64, false)],
                                        "",
                                    )
                                    .unwrap()
                            };
                            self.store_tbaa(p, get_i32(&vals, v), self.tbaa.vm_global, 1)?;
                        } else {
                            self.call_fast(
                                self.helpers.write_global,
                                &[
                                    ctx_p.into(),
                                    self.i32_ty.const_int(addr as u64, false).into(),
                                    get_i32(&vals, v).into(),
                                ],
                            );
                        }
                        None
                    }
                    SsaOp::LoadDyn(a) => Some(
                        self.call_fast(
                            self.helpers.read_dyn,
                            &[ctx_p.into(), get_i32(&vals, a).into()],
                        )
                        .try_as_basic_value()
                        .unwrap_basic(),
                    ),
                    SsaOp::StoreDyn(a, v) => {
                        self.call_fast(
                            self.helpers.write_dyn,
                            &[ctx_p.into(), get_i32(&vals, a).into(), get_i32(&vals, v).into()],
                        );
                        None
                    }
                    SsaOp::Add(a, b) => Some(
                        self.builder
                            .build_int_add(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Sub(a, b) => Some(
                        self.builder
                            .build_int_sub(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Mul(a, b) => Some(
                        self.builder
                            .build_int_mul(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::And(a, b) => Some(
                        self.builder
                            .build_and(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Or(a, b) => Some(
                        self.builder
                            .build_or(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Xor(a, b) => Some(
                        self.builder
                            .build_xor(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Shl(a, b) => Some(
                        self.builder
                            .build_left_shift(get_i32(&vals, a), get_i32(&vals, b), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Shr(a, b) => Some(
                        self.builder
                            .build_right_shift(get_i32(&vals, a), get_i32(&vals, b), false, "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Sar(a, b) => Some(
                        self.builder
                            .build_right_shift(get_i32(&vals, a), get_i32(&vals, b), true, "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::SDiv(a, b) => Some(
                        self.call_fast(
                            self.helpers.sdiv,
                            &[get_i32(&vals, a).into(), get_i32(&vals, b).into()],
                        )
                        .try_as_basic_value()
                        .unwrap_basic(),
                    ),
                    SsaOp::SRem(a, b) => Some(
                        self.call_fast(
                            self.helpers.srem,
                            &[get_i32(&vals, a).into(), get_i32(&vals, b).into()],
                        )
                        .try_as_basic_value()
                        .unwrap_basic(),
                    ),
                    SsaOp::Neg(a) => Some(
                        self.builder
                            .build_int_neg(get_i32(&vals, a), "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::Abs(a) => Some(
                        self.builder
                            .build_call(
                                self.helpers.intr_abs_i32,
                                &[get_i32(&vals, a).into(), self.i1_ty.const_zero().into()],
                                "",
                            )
                            .unwrap()
                            .try_as_basic_value()
                            .unwrap_basic(),
                    ),
                    SsaOp::Sgn(a) => {
                        let av = get_i32(&vals, a);
                        let gt = self
                            .builder
                            .build_int_compare(IntPredicate::SGT, av, self.i32_ty.const_zero(), "")
                            .unwrap();
                        let lt = self
                            .builder
                            .build_int_compare(IntPredicate::SLT, av, self.i32_ty.const_zero(), "")
                            .unwrap();
                        let s1 = self
                            .builder
                            .build_select(
                                lt,
                                self.i32_ty.const_all_ones(),
                                self.i32_ty.const_zero(),
                                "",
                            )
                            .unwrap()
                            .into_int_value();
                        let s2 = self
                            .builder
                            .build_select(gt, self.i32_ty.const_int(1, false), s1, "")
                            .unwrap();
                        Some(s2)
                    }
                    SsaOp::ICmp(c, a, b) => {
                        let pred = match c {
                            Cond::Eq => IntPredicate::EQ,
                            Cond::Ne => IntPredicate::NE,
                            Cond::Lt => IntPredicate::SLT,
                            Cond::Gt => IntPredicate::SGT,
                            Cond::Le => IntPredicate::SLE,
                            Cond::Ge => IntPredicate::SGE,
                        };
                        Some(
                            self.builder
                                .build_int_compare(pred, get_i32(&vals, a), get_i32(&vals, b), "")
                                .unwrap()
                                .into(),
                        )
                    }
                    SsaOp::ZExtI1ToI32(c) => Some(
                        self.builder
                            .build_int_z_extend(get_i1(&vals, c), self.i32_ty, "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::BitsToF64(a) => {
                        let fv = self
                            .builder
                            .build_bit_cast(get_i32(&vals, a), f32_ty, "")
                            .unwrap()
                            .into_float_value();
                        Some(self.builder.build_float_ext(fv, f64_ty, "").unwrap().into())
                    }
                    SsaOp::F64ToBits(a) => {
                        let fv = self
                            .builder
                            .build_float_trunc(get_f64(&vals, a), f32_ty, "")
                            .unwrap();
                        Some(self.builder.build_bit_cast(fv, self.i32_ty, "").unwrap())
                    }
                    SsaOp::I32ToF64(a) => Some(
                        self.builder
                            .build_signed_int_to_float(get_i32(&vals, a), f64_ty, "")
                            .unwrap()
                            .into(),
                    ),
                    SsaOp::F64ToI32(a) => {
                        let rnd = self
                            .builder
                            .build_call(self.helpers.intr_round_f64, &[get_f64(&vals, a).into()], "")
                            .unwrap()
                            .try_as_basic_value()
                            .unwrap_basic()
                            .into_float_value();
                        Some(
                            self.builder
                                .build_float_to_signed_int(rnd, self.i32_ty, "")
                                .unwrap()
                                .into(),
                        )
                    }
                    SsaOp::FAdd32(a, b) => {
                        let x = self
                            .builder
                            .build_float_trunc(get_f64(&vals, a), f32_ty, "")
                            .unwrap();
                        let y = self
                            .builder
                            .build_float_trunc(get_f64(&vals, b), f32_ty, "")
                            .unwrap();
                        let r = self.builder.build_float_add(x, y, "").unwrap();
                        Some(self.builder.build_float_ext(r, f64_ty, "").unwrap().into())
                    }
                    SsaOp::FSub32(a, b) => {
                        let x = self
                            .builder
                            .build_float_trunc(get_f64(&vals, a), f32_ty, "")
                            .unwrap();
                        let y = self
                            .builder
                            .build_float_trunc(get_f64(&vals, b), f32_ty, "")
                            .unwrap();
                        let r = self.builder.build_float_sub(x, y, "").unwrap();
                        Some(self.builder.build_float_ext(r, f64_ty, "").unwrap().into())
                    }
                    SsaOp::FMul32(a, b) => {
                        let x = self
                            .builder
                            .build_float_trunc(get_f64(&vals, a), f32_ty, "")
                            .unwrap();
                        let y = self
                            .builder
                            .build_float_trunc(get_f64(&vals, b), f32_ty, "")
                            .unwrap();
                        let r = self.builder.build_float_mul(x, y, "").unwrap();
                        Some(self.builder.build_float_ext(r, f64_ty, "").unwrap().into())
                    }
                    SsaOp::FDiv32(a, b) => {
                        let x = self
                            .builder
                            .build_float_trunc(get_f64(&vals, a), f32_ty, "")
                            .unwrap();
                        let y = self
                            .builder
                            .build_float_trunc(get_f64(&vals, b), f32_ty, "")
                            .unwrap();
                        let z = f32_ty.const_float(0.0);
                        let isz = self
                            .builder
                            .build_float_compare(FloatPredicate::OEQ, y, z, "")
                            .unwrap();
                        let q = self.builder.build_float_div(x, y, "").unwrap();
                        let r = self
                            .builder
                            .build_select(isz, z, q, "")
                            .unwrap()
                            .into_float_value();
                        Some(self.builder.build_float_ext(r, f64_ty, "").unwrap().into())
                    }
                    SsaOp::FNeg(a) => {
                        Some(self.builder.build_float_neg(get_f64(&vals, a), "").unwrap().into())
                    }
                    SsaOp::FAbs(a) => Some(
                        self.builder
                            .build_call(self.helpers.intr_fabs_f64, &[get_f64(&vals, a).into()], "")
                            .unwrap()
                            .try_as_basic_value()
                            .unwrap_basic(),
                    ),
                    SsaOp::FPowTwo(a) => {
                        let av = get_f64(&vals, a);
                        Some(self.builder.build_float_mul(av, av, "").unwrap().into())
                    }
                    SsaOp::FSgn(a) => {
                        let av = get_f64(&vals, a);
                        let z = f64_ty.const_float(0.0);
                        let gt = self
                            .builder
                            .build_float_compare(FloatPredicate::OGT, av, z, "")
                            .unwrap();
                        let lt = self
                            .builder
                            .build_float_compare(FloatPredicate::OLT, av, z, "")
                            .unwrap();
                        let s1 = self
                            .builder
                            .build_select(lt, f64_ty.const_float(-1.0), z, "")
                            .unwrap()
                            .into_float_value();
                        let s2 = self
                            .builder
                            .build_select(gt, f64_ty.const_float(1.0), s1, "")
                            .unwrap();
                        Some(s2)
                    }
                    SsaOp::FCmp(c, a, b) => {
                        let pred = match c {
                            Cond::Eq => FloatPredicate::OEQ,
                            Cond::Ne => FloatPredicate::UNE,
                            Cond::Lt => FloatPredicate::OLT,
                            Cond::Gt => FloatPredicate::OGT,
                            Cond::Le => FloatPredicate::OLE,
                            Cond::Ge => FloatPredicate::OGE,
                        };
                        Some(
                            self.builder
                                .build_float_compare(pred, get_f64(&vals, a), get_f64(&vals, b), "")
                                .unwrap()
                                .into(),
                        )
                    }
                    SsaOp::BbObjLoad(obj) => Some(
                        self.call_fast(
                            self.helpers.bb_obj_load,
                            &[ctx_p.into(), get_i32(&vals, obj).into()],
                        )
                        .try_as_basic_value()
                        .unwrap_basic(),
                    ),
                    SsaOp::BbFieldPtrAdd(fields, off) => Some(
                        self.call_fast(
                            self.helpers.bb_field_ptr_add,
                            &[
                                ctx_p.into(),
                                get_i32(&vals, fields).into(),
                                get_i32(&vals, off).into(),
                            ],
                        )
                        .try_as_basic_value()
                        .unwrap_basic(),
                    ),
                    SsaOp::BbObjCompare(a0, a1) => {
                        let f1 = self
                            .call_fast(
                                self.helpers.bb_obj_load,
                                &[ctx_p.into(), get_i32(&vals, a0).into()],
                            )
                            .try_as_basic_value()
                            .unwrap_basic()
                            .into_int_value();
                        let f2 = self
                            .call_fast(
                                self.helpers.bb_obj_load,
                                &[ctx_p.into(), get_i32(&vals, a1).into()],
                            )
                            .try_as_basic_value()
                            .unwrap_basic()
                            .into_int_value();
                        let ne = self.builder.build_int_compare(IntPredicate::NE, f1, f2, "").unwrap();
                        Some(self.builder.build_int_z_extend(ne, self.i32_ty, "").unwrap().into())
                    }
                    SsaOp::BbObjStore(a0, a1) => {
                        self.call_ctx_cb_void_u32_u32(
                            ctx_p,
                            F_FN_BB_OBJ_STORE,
                            get_i32(&vals, a0),
                            get_i32(&vals, a1),
                        )?;
                        None
                    }
                    SsaOp::BbObjRelease(a0) => {
                        self.call_ctx_cb_void_u32(ctx_p, F_FN_BB_OBJ_RELEASE, get_i32(&vals, a0))?;
                        None
                    }
                    SsaOp::BbObjNext(a0) => Some(
                        self.call_fast(
                            self.helpers.bb_obj_next,
                            &[ctx_p.into(), get_i32(&vals, a0).into()],
                        )
                        .try_as_basic_value()
                        .unwrap_basic(),
                    ),
                    SsaOp::BbObjEachFirst(a0, a1) => Some(
                        self.call_ctx_cb_u32_u32_u32(
                            ctx_p,
                            F_FN_BB_OBJ_EACH_FIRST,
                            get_i32(&vals, a0),
                            get_i32(&vals, a1),
                        )?
                        .into(),
                    ),
                    SsaOp::BbObjEachNext(a0) => Some(
                        self.call_ctx_cb_u32_u32(ctx_p, F_FN_BB_OBJ_EACH_NEXT, get_i32(&vals, a0))?
                            .into(),
                    ),
                    SsaOp::BbObjEachFirst2(a0, a1) => Some(
                        self.call_ctx_cb_u32_u32_u32(
                            ctx_p,
                            F_FN_BB_OBJ_EACH_FIRST2,
                            get_i32(&vals, a0),
                            get_i32(&vals, a1),
                        )?
                        .into(),
                    ),
                    SsaOp::BbObjEachNext2(a0) => Some(
                        self.call_ctx_cb_u32_u32(
                            ctx_p,
                            F_FN_BB_OBJ_EACH_NEXT2,
                            get_i32(&vals, a0),
                        )?
                        .into(),
                    ),
                    SsaOp::BbStrConst(a0) => Some(
                        self.call_ctx_cb_u32_u32(ctx_p, F_FN_BB_STR_CONST, get_i32(&vals, a0))?
                            .into(),
                    ),
                    SsaOp::BbStrLoad(a0) => Some(
                        self.call_ctx_cb_u32_u32(ctx_p, F_FN_BB_STR_LOAD, get_i32(&vals, a0))?
                            .into(),
                    ),
                    SsaOp::BbStrRelease(a0) => {
                        self.call_ctx_cb_void_u32(ctx_p, F_FN_BB_STR_RELEASE, get_i32(&vals, a0))?;
                        None
                    }
                    SsaOp::BbStrStore(a0, a1) => {
                        self.call_ctx_cb_void_u32_u32(
                            ctx_p,
                            F_FN_BB_STR_STORE,
                            get_i32(&vals, a0),
                            get_i32(&vals, a1),
                        )?;
                        None
                    }
                    SsaOp::BbObjToHandle(a0) => Some(
                        self.call_ctx_cb_u32_u32(ctx_p, F_FN_BB_OBJ_TO_HANDLE, get_i32(&vals, a0))?
                            .into(),
                    ),
                    SsaOp::BbObjFromHandle(a0, a1) => Some(
                        self.call_ctx_cb_u32_u32_u32(
                            ctx_p,
                            F_FN_BB_OBJ_FROM_HANDLE,
                            get_i32(&vals, a0),
                            get_i32(&vals, a1),
                        )?
                        .into(),
                    ),
                    SsaOp::EnterFrame(max_frame) => {
                        if let Some(ref st) = local_state {
                            // Brightened EnterFrame: ZERO VM stack saves! Callee-saved regs live in caller's allocas!
                            let my_ebp = self
                                .builder
                                .build_int_sub(
                                    st.entry_esp,
                                    self.i32_ty.const_int(16, false),
                                    "",
                                )
                                .unwrap();
                            let my_esp = self
                                .builder
                                .build_int_sub(
                                    my_ebp,
                                    self.i32_ty.const_int(max_frame as u32 as u64, false),
                                    "",
                                )
                                .unwrap();
                            self.store_alloca_i32(st.ebp, my_ebp);
                            self.store_alloca_i32(st.esp, my_esp);
                        } else {
                            let sp_p = self.gep_ctx(ctx_p, F_ESP)?;
                            let bp_p = self.gep_ctx(ctx_p, F_EBP)?;
                            let sp = self.load_tbaa_i32(sp_p, self.tbaa.ctx_esp, 4)?;
                            let bp = self.load_tbaa_i32(bp_p, self.tbaa.ctx_ebp, 4)?;
                            let sp16 = self
                                .builder
                                .build_int_sub(sp, self.i32_ty.const_int(16, false), "")
                                .unwrap();
                            let r1 = self.load_tbaa_i32(
                                self.gep_reg(ctx_p, 1)?,
                                self.tbaa.ctx_regs[1],
                                4,
                            )?;
                            let r5 = self.load_tbaa_i32(
                                self.gep_reg(ctx_p, 5)?,
                                self.tbaa.ctx_regs[5],
                                4,
                            )?;
                            let r4 = self.load_tbaa_i32(
                                self.gep_reg(ctx_p, 4)?,
                                self.tbaa.ctx_regs[4],
                                4,
                            )?;
                            let a12 = self
                                .builder
                                .build_int_add(sp16, self.i32_ty.const_int(12, false), "")
                                .unwrap();
                            let a8 = self
                                .builder
                                .build_int_add(sp16, self.i32_ty.const_int(8, false), "")
                                .unwrap();
                            let a4 = self
                                .builder
                                .build_int_add(sp16, self.i32_ty.const_int(4, false), "")
                                .unwrap();
                            self.emit_inline_write_stack(stack_ptr, a12, r1)?;
                            self.emit_inline_write_stack(stack_ptr, a8, r5)?;
                            self.emit_inline_write_stack(stack_ptr, a4, r4)?;
                            self.emit_inline_write_stack(stack_ptr, sp16, bp)?;
                            self.store_tbaa(bp_p, sp16, self.tbaa.ctx_ebp, 4)?;
                            let nsp = self
                                .builder
                                .build_int_sub(
                                    sp16,
                                    self.i32_ty.const_int(max_frame as u32 as u64, false),
                                    "",
                                )
                                .unwrap();
                            self.store_tbaa(sp_p, nsp, self.tbaa.ctx_esp, 4)?;
                        }
                        None
                    }
                    SsaOp::LeaveFrame(pop_sz) => {
                        if local_state.is_some() {
                            // Brightened LeaveFrame: zero VM stack restores! `SsaTerm::Ret` returns `a_regs[0]`!
                        } else {
                            let bp_p = self.gep_ctx(ctx_p, F_EBP)?;
                            let sp_p = self.gep_ctx(ctx_p, F_ESP)?;
                            let obp = self.load_tbaa_i32(bp_p, self.tbaa.ctx_ebp, 4)?;
                            let nbp = self.emit_inline_read_stack(stack_ptr, obp)?;
                            let a4 = self
                                .builder
                                .build_int_add(obp, self.i32_ty.const_int(4, false), "")
                                .unwrap();
                            let a8 = self
                                .builder
                                .build_int_add(obp, self.i32_ty.const_int(8, false), "")
                                .unwrap();
                            let a12 = self
                                .builder
                                .build_int_add(obp, self.i32_ty.const_int(12, false), "")
                                .unwrap();
                            let r4 = self.emit_inline_read_stack(stack_ptr, a4)?;
                            let r5 = self.emit_inline_read_stack(stack_ptr, a8)?;
                            let r1 = self.emit_inline_read_stack(stack_ptr, a12)?;
                            self.store_tbaa(bp_p, nbp, self.tbaa.ctx_ebp, 4)?;
                            self.store_tbaa(
                                self.gep_reg(ctx_p, 4)?,
                                r4,
                                self.tbaa.ctx_regs[4],
                                4,
                            )?;
                            self.store_tbaa(
                                self.gep_reg(ctx_p, 5)?,
                                r5,
                                self.tbaa.ctx_regs[5],
                                4,
                            )?;
                            self.store_tbaa(
                                self.gep_reg(ctx_p, 1)?,
                                r1,
                                self.tbaa.ctx_regs[1],
                                4,
                            )?;
                            let nsp = self
                                .builder
                                .build_int_add(
                                    obp,
                                    self.i32_ty.const_int(20 + pop_sz as u64, false),
                                    "",
                                )
                                .unwrap();
                            self.store_tbaa(sp_p, nsp, self.tbaa.ctx_esp, 4)?;
                        }
                        None
                    }
                    SsaOp::CallLocal(target_fn, target_bb) => {
                        if target_bb == 0
                            && let Some(callee_bright) = self.all_bright_fns[target_fn]
                        {
                            // Direct brightened fastcc call: pass cur_esp in register, receive eax in register!
                            let param_bytes = self.func_meta[target_fn].param_bytes;
                            if let Some(ref st) = local_state {
                                let cur_esp = self.load_alloca_i32(st.esp);
                                let ret_eax = self
                                    .call_fast(callee_bright, &[ctx_p.into(), cur_esp.into()])
                                    .try_as_basic_value()
                                    .unwrap_basic()
                                    .into_int_value();
                                self.store_alloca_i32(st.regs[0], ret_eax);
                                let after_esp = self
                                    .builder
                                    .build_int_add(
                                        cur_esp,
                                        self.i32_ty.const_int(4 + param_bytes as u64, false),
                                        "",
                                    )
                                    .unwrap();
                                self.store_alloca_i32(st.esp, after_esp);
                            } else {
                                let sp_p = self.gep_ctx(ctx_p, F_ESP)?;
                                let cur_esp = self.load_tbaa_i32(sp_p, self.tbaa.ctx_esp, 4)?;
                                let ret_eax = self
                                    .call_fast(callee_bright, &[ctx_p.into(), cur_esp.into()])
                                    .try_as_basic_value()
                                    .unwrap_basic()
                                    .into_int_value();
                                self.store_tbaa(
                                    self.gep_reg(ctx_p, 0)?,
                                    ret_eax,
                                    self.tbaa.ctx_regs[0],
                                    4,
                                )?;
                                let after_esp = self
                                    .builder
                                    .build_int_add(
                                        cur_esp,
                                        self.i32_ty.const_int(4 + param_bytes as u64, false),
                                        "",
                                    )
                                    .unwrap();
                                self.store_tbaa(sp_p, after_esp, self.tbaa.ctx_esp, 4)?;
                            }
                        } else if let Some(ref st) = local_state {
                            // Unbrightened callee (bare subroutine / interior entry): full state sync
                            for r in 0..6u8 {
                                let v = self.load_alloca_i32(st.regs[r as usize]);
                                self.store_tbaa(
                                    self.gep_reg(ctx_p, r)?,
                                    v,
                                    self.tbaa.ctx_regs[r as usize],
                                    4,
                                )?;
                            }
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_ESP)?,
                                self.load_alloca_i32(st.esp),
                                self.tbaa.ctx_esp,
                                4,
                            )?;
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_EBP)?,
                                self.load_alloca_i32(st.ebp),
                                self.tbaa.ctx_ebp,
                                4,
                            )?;
                            self.builder
                                .build_call(
                                    self.all_bb_fns[target_fn],
                                    &[
                                        ctx_p.into(),
                                        self.i32_ty.const_int(target_bb as u64, false).into(),
                                    ],
                                    "",
                                )
                                .unwrap();
                            for r in 0..6u8 {
                                let v = self.load_tbaa_i32(
                                    self.gep_reg(ctx_p, r)?,
                                    self.tbaa.ctx_regs[r as usize],
                                    4,
                                )?;
                                self.store_alloca_i32(st.regs[r as usize], v);
                            }
                            self.store_alloca_i32(
                                st.esp,
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_ESP)?,
                                    self.tbaa.ctx_esp,
                                    4,
                                )?,
                            );
                            self.store_alloca_i32(
                                st.ebp,
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_EBP)?,
                                    self.tbaa.ctx_ebp,
                                    4,
                                )?,
                            );
                        } else {
                            self.builder
                                .build_call(
                                    self.all_bb_fns[target_fn],
                                    &[
                                        ctx_p.into(),
                                        self.i32_ty.const_int(target_bb as u64, false).into(),
                                    ],
                                    "",
                                )
                                .unwrap();
                        }
                        self.emit_stop_check(ll_fn, ctx_p, early_ret_bb)?;
                        None
                    }
                    SsaOp::CallForeign(fidx) => {
                        if let Some(ref st) = local_state {
                            // rt_call_foreign ONLY reads ctx->esp and writes ctx->regs[0] + ctx->esp!
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_ESP)?,
                                self.load_alloca_i32(st.esp),
                                self.tbaa.ctx_esp,
                                4,
                            )?;
                            self.call_ctx_cb_void_u32(
                                ctx_p,
                                F_FN_CALL_FOREIGN,
                                self.i32_ty.const_int(fidx as u64, false),
                            )?;
                            self.store_alloca_i32(
                                st.regs[0],
                                self.load_tbaa_i32(
                                    self.gep_reg(ctx_p, 0)?,
                                    self.tbaa.ctx_regs[0],
                                    4,
                                )?,
                            );
                            self.store_alloca_i32(
                                st.esp,
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_ESP)?,
                                    self.tbaa.ctx_esp,
                                    4,
                                )?,
                            );
                        } else {
                            self.call_ctx_cb_void_u32(
                                ctx_p,
                                F_FN_CALL_FOREIGN,
                                self.i32_ty.const_int(fidx as u64, false),
                            )?;
                        }
                        self.emit_stop_check(ll_fn, ctx_p, early_ret_bb)?;
                        None
                    }
                    SsaOp::CallReg(target) => {
                        if let Some(ref st) = local_state {
                            self.store_tbaa(
                                self.gep_ctx(ctx_p, F_ESP)?,
                                self.load_alloca_i32(st.esp),
                                self.tbaa.ctx_esp,
                                4,
                            )?;
                            self.call_ctx_cb_void_u32(
                                ctx_p,
                                F_FN_CALL_REG,
                                get_i32(&vals, target),
                            )?;
                            self.store_alloca_i32(
                                st.regs[0],
                                self.load_tbaa_i32(
                                    self.gep_reg(ctx_p, 0)?,
                                    self.tbaa.ctx_regs[0],
                                    4,
                                )?,
                            );
                            self.store_alloca_i32(
                                st.esp,
                                self.load_tbaa_i32(
                                    self.gep_ctx(ctx_p, F_ESP)?,
                                    self.tbaa.ctx_esp,
                                    4,
                                )?,
                            );
                        } else {
                            self.call_ctx_cb_void_u32(
                                ctx_p,
                                F_FN_CALL_REG,
                                get_i32(&vals, target),
                            )?;
                        }
                        self.emit_stop_check(ll_fn, ctx_p, early_ret_bb)?;
                        None
                    }
                    SsaOp::AddSteps(n) => {
                        let sp = self.gep_ctx(ctx_p, F_STEPS)?;
                        let cur = self.load_tbaa_i64(sp, self.tbaa.ctx_steps)?;
                        let nxt = self
                            .builder
                            .build_int_add(cur, self.i64_ty.const_int(n as u64, false), "")
                            .unwrap();
                        self.store_tbaa(sp, nxt, self.tbaa.ctx_steps, 8)?;
                        None
                    }
                };
                if let Some(res) = inst.res {
                    vals[res.0 as usize] = produced;
                }
            }

            match bb.term {
                SsaTerm::Br(t) => {
                    self.builder
                        .build_unconditional_branch(ll_bbs[t as usize])
                        .unwrap();
                }
                SsaTerm::CondBr {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    self.builder
                        .build_conditional_branch(
                            get_i1(&vals, cond),
                            ll_bbs[then_bb as usize],
                            ll_bbs[else_bb as usize],
                        )
                        .unwrap();
                }
                SsaTerm::Ret | SsaTerm::Halt => {
                    if let Some(ref st) = local_state {
                        let rv = self.load_alloca_i32(st.regs[0]);
                        self.builder.build_return(Some(&rv)).unwrap();
                    } else {
                        self.builder.build_return(None).unwrap();
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_entry_exports(&self, ssa: &SsaModule) -> Result<(), String> {
        let no_stack_probe = self.ctx.create_string_attribute("no-stack-arg-probe", "");
        let entry_fn = ssa.entry_func;
        let total_funcs = ssa.funcs.len();

        // Export `bb_aot_run_entry(AotCtx*)`
        let entry_export_ty = self.ctx.void_type().fn_type(&[self.ptr_ty.into()], false);
        let run_entry = self
            .module
            .add_function("bb_aot_run_entry", entry_export_ty, None);
        run_entry.add_attribute(AttributeLoc::Function, no_stack_probe);
        let bb = self.ctx.append_basic_block(run_entry, "entry");
        self.builder.position_at_end(bb);
        let ctx_p = run_entry.get_nth_param(0).unwrap().into_pointer_value();
        self.builder
            .build_call(
                self.all_bb_fns[entry_fn],
                &[ctx_p.into(), self.i32_ty.const_zero().into()],
                "",
            )
            .unwrap();
        self.builder.build_return(None).unwrap();

        // Export `bb_aot_call_fn(AotCtx*, u32)` dynamic dispatch switch
        let call_fn = self.module.add_function(
            "bb_aot_call_fn",
            self.ctx
                .void_type()
                .fn_type(&[BasicMetadataTypeEnum::from(self.ptr_ty), self.i32_ty.into()], false),
            None,
        );
        call_fn.add_attribute(AttributeLoc::Function, no_stack_probe);
        let entry = self.ctx.append_basic_block(call_fn, "entry");
        let done = self.ctx.append_basic_block(call_fn, "done");
        let mut cases = Vec::with_capacity(total_funcs);
        let ctx_p2 = call_fn.get_nth_param(0).unwrap().into_pointer_value();
        let fid_v = call_fn.get_nth_param(1).unwrap().into_int_value();
        for id in 0..total_funcs {
            let cbb = self.ctx.append_basic_block(call_fn, &format!("f{id}"));
            self.builder.position_at_end(cbb);
            self.builder
                .build_call(
                    self.all_bb_fns[id],
                    &[ctx_p2.into(), self.i32_ty.const_zero().into()],
                    "",
                )
                .unwrap();
            self.builder.build_return(None).unwrap();
            cases.push((self.i32_ty.const_int(id as u64, false), cbb));
        }
        self.builder.position_at_end(done);
        self.builder.build_return(None).unwrap();
        self.builder.position_at_end(entry);
        self.builder.build_switch(fid_v, done, &cases).unwrap();

        // Embed self-contained AoT metadata blob (`UERAOT01`) and export `bb_aot_meta(u32* out_len) -> *const u8`
        // so lightweight launchers can run prebuilt `.dll`/`.so` modules with ZERO LLVM / ZERO iced-x86!
        let meta_bytes = encode_aot_metadata(ssa);
        let arr_ty = self.i8_ty.array_type(meta_bytes.len() as u32);
        let init_vals: Vec<_> = meta_bytes
            .iter()
            .map(|&b| self.i8_ty.const_int(b as u64, false))
            .collect();
        let meta_global = self.module.add_global(arr_ty, None, "__uer_aot_meta_blob");
        meta_global.set_linkage(Linkage::Private);
        meta_global.set_constant(true);
        meta_global.set_initializer(&self.i8_ty.const_array(&init_vals));

        let meta_fn = self.module.add_function(
            "bb_aot_meta",
            self.ptr_ty.fn_type(&[self.ptr_ty.into()], false),
            None,
        );
        meta_fn.add_attribute(AttributeLoc::Function, no_stack_probe);
        let mbb = self.ctx.append_basic_block(meta_fn, "entry");
        self.builder.position_at_end(mbb);
        let out_len_p = meta_fn.get_nth_param(0).unwrap().into_pointer_value();
        let is_nonnull = self
            .builder
            .build_is_not_null(out_len_p, "nonnull")
            .unwrap();
        let store_bb = self.ctx.append_basic_block(meta_fn, "store_len");
        let ret_bb = self.ctx.append_basic_block(meta_fn, "ret");
        self.builder
            .build_conditional_branch(is_nonnull, store_bb, ret_bb)
            .unwrap();
        self.builder.position_at_end(store_bb);
        self.builder
            .build_store(out_len_p, self.i32_ty.const_int(meta_bytes.len() as u64, false))
            .unwrap();
        self.builder.build_unconditional_branch(ret_bb).unwrap();
        self.builder.position_at_end(ret_bb);
        self.builder
            .build_return(Some(&meta_global.as_pointer_value()))
            .unwrap();
        Ok(())
    }
}

fn encode_aot_metadata(ssa: &SsaModule) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(b"UERAOT01");
    out.extend_from_slice(&ssa.content_hash[0].to_le_bytes());
    out.extend_from_slice(&ssa.content_hash[1].to_le_bytes());
    out.extend_from_slice(&(ssa.foreign_symbols.len() as u32).to_le_bytes());
    for sym in &ssa.foreign_symbols {
        let b = sym.as_bytes();
        out.extend_from_slice(&(b.len() as u16).to_le_bytes());
        out.extend_from_slice(b);
    }
    let mut addrs: Vec<(u32, u32)> = ssa
        .addr_to_func
        .iter()
        .map(|(&addr, &fid)| (addr, fid as u32))
        .collect();
    addrs.sort_unstable_by_key(|&(a, _)| a);
    out.extend_from_slice(&(addrs.len() as u32).to_le_bytes());
    for (addr, fid) in addrs {
        out.extend_from_slice(&addr.to_le_bytes());
        out.extend_from_slice(&fid.to_le_bytes());
    }
    out
}

fn create_target_machine(target_kind: AotTarget, opt: OptimizationLevel) -> Result<TargetMachine, String> {
    Target::initialize_x86(&InitializationConfig::default());
    let (triple, cpu, features): (TargetTriple, String, String) = match target_kind {
        AotTarget::Host => {
            let t = TargetMachine::get_default_triple();
            let c = TargetMachine::get_host_cpu_name()
                .to_str()
                .unwrap_or("x86-64-v2")
                .to_owned();
            let f = TargetMachine::get_host_cpu_features()
                .to_str()
                .unwrap_or("")
                .to_owned();
            (t, c, f)
        }
        AotTarget::LinuxX64 | AotTarget::WindowsX64 => (
            TargetTriple::create(target_kind.triple()),
            // x86-64-v2 guarantees SSE4.1 (`roundsd` for llvm.roundeven) on every modern x64 CPU & Wine.
            "x86-64-v2".to_owned(),
            String::new(),
        ),
    };
    let target =
        Target::from_triple(&triple).map_err(|e| format!("LLVM target from triple '{triple}': {e}"))?;
    target
        .create_target_machine(
            &triple,
            &cpu,
            &features,
            opt,
            RelocMode::PIC,
            CodeModel::Default,
        )
        .ok_or_else(|| format!("LLVM TargetMachine creation failed for '{triple}'"))
}
fn collect_func_meta(ssa: &SsaModule) -> Vec<FuncMeta> {
    ssa.funcs
        .iter()
        .map(|f| FuncMeta {
            is_brightenable: f.is_brightenable,
            param_bytes: f.param_bytes,
        })
        .collect()
}

/// Builds and verifies an in-memory LLVM IR module (with Striga brightening + TBAA) for unit testing.
pub fn verify_llvm_ir_module(ssa: &SsaModule, run_o2: bool) -> Result<String, String> {
    let ctx = Context::create();
    let machine = create_target_machine(AotTarget::Host, OptimizationLevel::Default)?;
    let fmeta = collect_func_meta(ssa);
    let cg = Codegen::new(&ctx, "uer_verify", &fmeta, ssa.image_len as u32, true, false)?;
    cg.module.set_triple(&machine.get_triple());
    cg.module
        .set_data_layout(&machine.get_target_data().get_data_layout());
    for f in &ssa.funcs {
        cg.emit_func(f)?;
    }
    cg.emit_entry_exports(ssa)?;
    cg.module
        .verify()
        .map_err(|e| format!("LLVM verify failed: {}", e.to_string()))?;
    if run_o2 {
        let opts = PassBuilderOptions::create();
        cg.module
            .run_passes("default<O2>", &machine, opts)
            .map_err(|e| format!("LLVM default<O2> failed: {}", e.to_string()))?;
    }
    Ok(cg.module.print_to_string().to_string())
}

/// Cross-platform LLD linker invocation (works identically on Linux AND Windows hosts with 0 CRT/sysroot!).
fn link_aot_library(target: AotTarget, obj_paths: &[PathBuf], out_path: &Path) -> Result<(), String> {
    let try_run = |program: &str, args: &[String]| -> Option<Result<(), String>> {
        let out = Command::new(program).args(args).output().ok()?;
        if out.status.success() {
            Some(Ok(()))
        } else {
            Some(Err(format!(
                "{program} failed:\n{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            )))
        }
    };

    if target.is_windows() {
        let mut args = vec![
            "/DLL".to_owned(),
            "/NOENTRY".to_owned(),
            "/MACHINE:X64".to_owned(),
            "/OPT:REF".to_owned(),
            "/OPT:ICF".to_owned(),
            "/EXPORT:bb_aot_run_entry".to_owned(),
            "/EXPORT:bb_aot_call_fn".to_owned(),
            "/EXPORT:bb_aot_meta".to_owned(),
            format!("/OUT:{}", out_path.display()),
        ];
        for p in obj_paths {
            args.push(p.to_string_lossy().into_owned());
        }
        if let Some(res) = try_run("lld-link", &args) {
            return res;
        }
        let mut lld_args = vec!["-flavor".to_owned(), "link".to_owned()];
        lld_args.extend(args.iter().cloned());
        for prog in ["lld", "rust-lld"] {
            if let Some(res) = try_run(prog, &lld_args) {
                return res;
            }
        }
        Err("failed to invoke Windows DLL linker (install lld-link or lld)".into())
    } else {
        let mut args = vec![
            "-shared".to_owned(),
            "-Bsymbolic".to_owned(),
            "--gc-sections".to_owned(),
            "-o".to_owned(),
            out_path.to_string_lossy().into_owned(),
        ];
        for p in obj_paths {
            args.push(p.to_string_lossy().into_owned());
        }
        if let Some(res) = try_run("ld.lld", &args) {
            return res;
        }
        let mut lld_args = vec!["-flavor".to_owned(), "gnu".to_owned()];
        lld_args.extend(args.iter().cloned());
        for prog in ["lld", "rust-lld"] {
            if let Some(res) = try_run(prog, &lld_args) {
                return res;
            }
        }
        // Last-resort fallback on Linux hosts with clang installed
        let mut clang_args = vec![
            "-shared".to_owned(),
            "-fuse-ld=lld".to_owned(),
            "-Wl,-Bsymbolic".to_owned(),
            "-Wl,--gc-sections".to_owned(),
            "-o".to_owned(),
            out_path.to_string_lossy().into_owned(),
        ];
        for p in obj_paths {
            clang_args.push(p.to_string_lossy().into_owned());
        }
        try_run("clang", &clang_args)
            .unwrap_or_else(|| Err("failed to invoke Linux ELF linker (install ld.lld, lld, or clang)".into()))
    }
}

/// Compiles `ssa` via parallel brightened `inkwell` LLVM IR shards (`default<O2>` + TBAA)
/// and links a self-contained cached `.so` (Linux) or `.dll` (Windows) with embedded `bb_aot_meta`.
pub fn compile_ssa_to_cached_so(
    ssa: &SsaModule,
    cache_dir: &Path,
    opts: AotBuildOptions,
) -> Result<AotBuildResult, String> {
    let t0 = std::time::Instant::now();
    let target = opts.target;
    let key = if opts.single_cgu {
        format!(
            "aot_v3_{}_cgu1_{:016x}{:016x}",
            target.cache_tag(),
            ssa.content_hash[0],
            ssa.content_hash[1]
        )
    } else {
        format!(
            "aot_v3_{}_{:016x}{:016x}",
            target.cache_tag(),
            ssa.content_hash[0],
            ssa.content_hash[1]
        )
    };
    let so_path = opts
        .out_path
        .clone()
        .unwrap_or_else(|| cache_dir.join(format!("{key}.{}", target.ext())));
    if let Some(parent) = so_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create AoT output dir '{}': {e}", parent.display()))?;
    }
    if !opts.force_rebuild && so_path.exists() {
        return Ok(AotBuildResult {
            so_path,
            cache_hit: true,
            build_secs: t0.elapsed().as_secs_f64(),
            shards: if opts.single_cgu { 1 } else { 0 },
        });
    }

    Target::initialize_x86(&InitializationConfig::default());

    let fmeta = collect_func_meta(ssa);
    let n_funcs = ssa.funcs.len();
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_shards = if opts.single_cgu {
        1
    } else {
        cpus.min(12).min(n_funcs.max(1)).max(1)
    };
    let mut shard_funcs: Vec<Vec<usize>> = vec![Vec::new(); n_shards];
    let mut shard_load: Vec<usize> = vec![0; n_shards];
    let mut func_order: Vec<(usize, usize)> = ssa
        .funcs
        .iter()
        .enumerate()
        .map(|(id, f)| (id, f.blocks.iter().map(|b| b.insts.len()).sum::<usize>()))
        .collect();
    func_order.sort_by(|a, b| b.1.cmp(&a.1));
    for (fid, weight) in func_order {
        let min_s = shard_load
            .iter()
            .enumerate()
            .min_by_key(|&(_, &w)| w)
            .map(|(i, _)| i)
            .unwrap_or(0);
        shard_funcs[min_s].push(fid);
        shard_load[min_s] += weight.max(1);
    }

    let work_dir = std::env::temp_dir().join(format!("uerdecomp_aot_{key}"));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir)
        .map_err(|e| format!("create AoT work dir '{}': {e}", work_dir.display()))?;

    let obj_ext = if target.is_windows() { "obj" } else { "o" };
    let obj_paths: Vec<PathBuf> = (0..n_shards)
        .map(|s| work_dir.join(format!("shard_{s}.{obj_ext}")))
        .collect();

    let mut errors: Vec<String> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_shards);
        for s in 0..n_shards {
            let fids = &shard_funcs[s];
            let obj_p = &obj_paths[s];
            let shard_insts = shard_load[s];
            let image_len = ssa.image_len as u32;
            let fmeta_ref = &fmeta;
            let single_cgu = opts.single_cgu;
            handles.push(scope.spawn(move || -> Result<(), String> {
                let ctx = Context::create();
                let is_mega = !single_cgu && shard_insts > 500_000;
                let machine = create_target_machine(
                    target,
                    if is_mega {
                        OptimizationLevel::Less
                    } else {
                        OptimizationLevel::Default
                    },
                )?;
                let cg = Codegen::new(
                    &ctx,
                    &format!("uer_shard_{s}"),
                    fmeta_ref,
                    image_len,
                    s == 0,
                    single_cgu,
                )?;
                cg.module.set_triple(&machine.get_triple());
                cg.module
                    .set_data_layout(&machine.get_target_data().get_data_layout());
                for &fid in fids {
                    cg.emit_func(&ssa.funcs[fid])?;
                }
                if s == 0 {
                    cg.emit_entry_exports(ssa)?;
                    if target.is_windows() {
                        // MSVC COFF objects using FP reference `_fltused`; define it locally so the DLL has 0 CRT imports!
                        let fltused = cg.module.add_global(cg.i32_ty, None, "_fltused");
                        fltused.set_initializer(&cg.i32_ty.const_zero());
                    }
                }
                cg.module
                    .verify()
                    .map_err(|e| format!("LLVM verify failed (shard {s}): {}", e.to_string()))?;
                let pb_opts = PassBuilderOptions::create();
                let pipeline = if is_mega { "default<O1>" } else { "default<O2>" };
                cg.module
                    .run_passes(pipeline, &machine, pb_opts)
                    .map_err(|e| format!("LLVM {pipeline} failed (shard {s}): {}", e.to_string()))?;
                machine
                    .write_to_file(&cg.module, FileType::Object, obj_p)
                    .map_err(|e| format!("LLVM write_to_file(shard {s}): {}", e.to_string()))?;
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => errors.push(e),
                Err(_) => errors.push("LLVM shard worker panicked".into()),
            }
        }
    });
    if !errors.is_empty() {
        let _ = fs::remove_dir_all(&work_dir);
        return Err(errors.join("\n"));
    }

    let tmp_out = work_dir.join(format!("out.{}", target.ext()));
    if let Err(e) = link_aot_library(target, &obj_paths, &tmp_out) {
        let _ = fs::remove_dir_all(&work_dir);
        return Err(e);
    }
    fs::copy(&tmp_out, &so_path)
        .map_err(|e| format!("install AoT library '{}': {e}", so_path.display()))?;
    let _ = fs::remove_dir_all(&work_dir);

    Ok(AotBuildResult {
        so_path,
        cache_hit: false,
        build_secs: t0.elapsed().as_secs_f64(),
        shards: n_shards,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{BinOp, InputModule, Node, Op, Operand, Reg};
    use crate::ssa::lift_to_ssa;

    #[test]
    fn inkwell_emits_verified_ir_with_tbaa_metadata_and_compiles_o2() {
        let nodes = vec![
            Node { op: Op::Enter { max_frame: 16 }, sym_defs: vec![], offset: 0 },
            Node { op: Op::Move { dst: Operand::Reg(Reg::Eax), src: Operand::Const(20) }, sym_defs: vec![], offset: 4 },
            Node { op: Op::BinOp { op: BinOp::Add, dst: Operand::Reg(Reg::Eax), src: Operand::Const(22) }, sym_defs: vec![], offset: 8 },
            Node { op: Op::Move { dst: Operand::Local(4), src: Operand::Reg(Reg::Eax) }, sym_defs: vec![], offset: 12 },
            Node { op: Op::Move { dst: Operand::Reg(Reg::Eax), src: Operand::Local(4) }, sym_defs: vec![], offset: 16 },
            Node { op: Op::Leave { pop_sz: 0 }, sym_defs: vec![], offset: 20 },
        ];
        let input = InputModule {
            code_len: 64,
            content_hash: [0x1111, 0x2222],
            syms: vec![],
            nodes,
        };
        let ssa = lift_to_ssa(&input, true);
        assert!(ssa.funcs[0].is_brightenable, "standard Enter/Leave func must be brightenable");
        assert_eq!(ssa.funcs[0].promoted_locals, vec![4]);
        let ir = verify_llvm_ir_module(&ssa, true).expect("LLVM verify + O2");
        assert!(ir.contains("!tbaa"), "expected TBAA metadata in emitted LLVM IR:\n{ir}");
        assert!(
            ir.contains("define fastcc noundef i32 @bb_bright_0") || ir.contains("@bb_bright_0"),
            "expected brightened fastcc function:\n{ir}"
        );
        assert!(
            ir.contains("ret i32 42"),
            "expected Striga brightening + SROA to fold local store/load to `ret i32 42`:\n{ir}"
        );
    }
}

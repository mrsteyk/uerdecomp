//! 32-bit virtual-memory space and all 46 Blitz3D `__bb*` core runtime primitives
//! (strings, ref-counted BBObj linked lists, arrays, vectors, DATA/Read, math).

use std::collections::HashMap;

use crate::module::BBModule;
use crate::runtime::userlibs::UserLibsState;

pub const IMAGE_BASE: u32 = 0x0000_0004;
pub const TYPE_TABLE_BASE: u32 = 0x00F0_0000;
pub const HEAP_BASE: u32 = 0x0100_0000;
pub const STACK_BASE: u32 = 0x7F00_0000;
pub const STACK_SIZE: usize = 16 * 1024 * 1024;
pub const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;

pub const BB_INT_TYPE_ADDR: u32 = TYPE_TABLE_BASE;
pub const BB_FLT_TYPE_ADDR: u32 = TYPE_TABLE_BASE + 4;
pub const BB_STR_TYPE_ADDR: u32 = TYPE_TABLE_BASE + 8;
pub const BB_CSTR_TYPE_ADDR: u32 = TYPE_TABLE_BASE + 12;
pub const DUMMY_PTR_ADDR: u32 = TYPE_TABLE_BASE + 16;

pub const BBTYPE_END: i32 = 0;
pub const BBTYPE_INT: i32 = 1;
pub const BBTYPE_FLT: i32 = 2;
pub const BBTYPE_STR: i32 = 3;
pub const BBTYPE_CSTR: i32 = 4;
pub const BBTYPE_OBJ: i32 = 5;
pub const BBTYPE_VEC: i32 = 6;

const STR_HANDLE_TAG: u32 = 0x4000_0000;

/// 32-bit segmented virtual memory for the Blitz3D IR VM:
/// - `[IMAGE_BASE .. IMAGE_BASE + image.len())`: original `BBModule` code/data image with abs32 relocs fixed
/// - `[TYPE_TABLE_BASE .. TYPE_TABLE_BASE + 64)`: built-in `_bbIntType/_bbFltType/_bbStrType/_bbCStrType/dummyPtr`
/// - `[HEAP_BASE .. HEAP_BASE + heap.len())`: bump/arena heap for `BBObj`, arrays, vectors, banks, C-strings
/// - `[STACK_BASE .. STACK_TOP)`: 16 MB call stack
pub struct VmMem {
    pub image: Vec<u8>,
    pub type_table: [u8; 64],
    pub heap: Vec<u8>,
    pub stack: Vec<u8>,
    strings: Vec<Option<String>>,
    free_str_ids: Vec<u32>,
    pub obj_to_handle: HashMap<u32, i32>,
    pub handle_to_obj: Vec<u32>,
    pub data_ptr: u32,
}

impl VmMem {
    pub fn new(module: &BBModule, sym_addrs: &HashMap<String, u32>) -> Self {
        let mut image = module.code.clone();

        // Patch all absolute relocations inside the data section (and code) so pointers inside
        // type descriptors, __DATA, __LIBS, and vtables point to valid 32-bit VM addresses!
        for r in &module.relocs {
            if r.relative {
                continue;
            }
            let off = r.rva as usize;
            if off + 4 > image.len() {
                continue;
            }
            let target_addr = if let Some(&addr) = sym_addrs.get(&r.symbol_name) {
                Some(addr)
            } else {
                match r.symbol_name.as_str() {
                    "__bbIntType" => Some(BB_INT_TYPE_ADDR),
                    "__bbFltType" => Some(BB_FLT_TYPE_ADDR),
                    "__bbStrType" => Some(BB_STR_TYPE_ADDR),
                    "__bbCStrType" => Some(BB_CSTR_TYPE_ADDR),
                    _ => None,
                }
            };
            if let Some(addr) = target_addr {
                let cur = u32::from_le_bytes(image[off..off + 4].try_into().unwrap());
                let patched = cur.wrapping_add(addr);
                image[off..off + 4].copy_from_slice(&patched.to_le_bytes());
            }
        }

        let mut type_table = [0u8; 64];
        type_table[0..4].copy_from_slice(&BBTYPE_INT.to_le_bytes());
        type_table[4..8].copy_from_slice(&BBTYPE_FLT.to_le_bytes());
        type_table[8..12].copy_from_slice(&BBTYPE_STR.to_le_bytes());
        type_table[12..16].copy_from_slice(&BBTYPE_CSTR.to_le_bytes());

        Self {
            image,
            type_table,
            heap: Vec::with_capacity(16 * 1024 * 1024),
            stack: vec![0u8; STACK_SIZE],
            strings: vec![None], // slot 0 unused so handle 0 is always empty
            free_str_ids: Vec::with_capacity(4096),
            obj_to_handle: HashMap::new(),
            handle_to_obj: vec![0], // handle 0 = null
            data_ptr: 0,
        }
    }

    pub fn alloc_heap(&mut self, size: usize) -> u32 {
        let aligned = (size + 3) & !3;
        let off = self.heap.len();
        self.heap.resize(off + aligned.max(4), 0);
        HEAP_BASE + off as u32
    }

    pub fn alloc_cstr(&mut self, s: &str) -> u32 {
        let bytes = s.as_bytes();
        let addr = self.alloc_heap(bytes.len() + 1);
        let off = (addr - HEAP_BASE) as usize;
        self.heap[off..off + bytes.len()].copy_from_slice(bytes);
        self.heap[off + bytes.len()] = 0;
        addr
    }

    #[inline(always)]
    pub fn slice_at(&self, addr: u32, len: usize) -> Option<&[u8]> {
        let so = addr.wrapping_sub(STACK_BASE) as usize;
        if so.saturating_add(len) <= self.stack.len() {
            return Some(&self.stack[so..so + len]);
        }
        let ho = addr.wrapping_sub(HEAP_BASE) as usize;
        if ho.saturating_add(len) <= self.heap.len() {
            return Some(&self.heap[ho..ho + len]);
        }
        let to = addr.wrapping_sub(TYPE_TABLE_BASE) as usize;
        if to.saturating_add(len) <= self.type_table.len() {
            return Some(&self.type_table[to..to + len]);
        }
        let io = addr.wrapping_sub(IMAGE_BASE) as usize;
        if io.saturating_add(len) <= self.image.len() {
            return Some(&self.image[io..io + len]);
        }
        None
    }

    #[inline(always)]
    pub fn slice_at_mut(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        let so = addr.wrapping_sub(STACK_BASE) as usize;
        if so.saturating_add(len) <= self.stack.len() {
            return Some(&mut self.stack[so..so + len]);
        }
        let ho = addr.wrapping_sub(HEAP_BASE) as usize;
        if ho.saturating_add(len) <= self.heap.len() {
            return Some(&mut self.heap[ho..ho + len]);
        }
        let to = addr.wrapping_sub(TYPE_TABLE_BASE) as usize;
        if to.saturating_add(len) <= self.type_table.len() {
            return Some(&mut self.type_table[to..to + len]);
        }
        let io = addr.wrapping_sub(IMAGE_BASE) as usize;
        if io.saturating_add(len) <= self.image.len() {
            return Some(&mut self.image[io..io + len]);
        }
        None
    }

    #[inline(always)]
    pub fn read_u32(&self, addr: u32) -> u32 {
        let ho = addr.wrapping_sub(HEAP_BASE) as usize;
        if ho + 4 <= self.heap.len() {
            return unsafe { (self.heap.as_ptr().add(ho) as *const u32).read_unaligned().to_le() };
        }
        let so = addr.wrapping_sub(STACK_BASE) as usize;
        if so + 4 <= self.stack.len() {
            return unsafe { (self.stack.as_ptr().add(so) as *const u32).read_unaligned().to_le() };
        }
        let io = addr.wrapping_sub(IMAGE_BASE) as usize;
        if io + 4 <= self.image.len() {
            return unsafe { (self.image.as_ptr().add(io) as *const u32).read_unaligned().to_le() };
        }
        let to = addr.wrapping_sub(TYPE_TABLE_BASE) as usize;
        if to + 4 <= self.type_table.len() {
            return unsafe {
                (self.type_table.as_ptr().add(to) as *const u32)
                    .read_unaligned()
                    .to_le()
            };
        }
        0
    }

    #[inline(always)]
    pub fn write_u32(&mut self, addr: u32, val: u32) {
        let ho = addr.wrapping_sub(HEAP_BASE) as usize;
        if ho + 4 <= self.heap.len() {
            unsafe { (self.heap.as_mut_ptr().add(ho) as *mut u32).write_unaligned(val.to_le()) };
            return;
        }
        let so = addr.wrapping_sub(STACK_BASE) as usize;
        if so + 4 <= self.stack.len() {
            unsafe { (self.stack.as_mut_ptr().add(so) as *mut u32).write_unaligned(val.to_le()) };
            return;
        }
        let io = addr.wrapping_sub(IMAGE_BASE) as usize;
        if io + 4 <= self.image.len() {
            unsafe { (self.image.as_mut_ptr().add(io) as *mut u32).write_unaligned(val.to_le()) };
            return;
        }
        let to = addr.wrapping_sub(TYPE_TABLE_BASE) as usize;
        if to + 4 <= self.type_table.len() {
            unsafe {
                (self.type_table.as_mut_ptr().add(to) as *mut u32).write_unaligned(val.to_le())
            };
        }
    }

    #[inline(always)]
    pub fn read_image_u32(&self, addr: u32) -> u32 {
        let io = addr.wrapping_sub(IMAGE_BASE) as usize;
        if io + 4 <= self.image.len() {
            unsafe { (self.image.as_ptr().add(io) as *const u32).read_unaligned().to_le() }
        } else {
            self.read_u32(addr)
        }
    }

    #[inline(always)]
    pub fn write_image_u32(&mut self, addr: u32, val: u32) {
        let io = addr.wrapping_sub(IMAGE_BASE) as usize;
        if io + 4 <= self.image.len() {
            unsafe { (self.image.as_mut_ptr().add(io) as *mut u32).write_unaligned(val.to_le()) };
        } else {
            self.write_u32(addr, val);
        }
    }

    #[inline(always)]
    pub fn read_stack_u32(&self, addr: u32) -> u32 {
        let off = addr.wrapping_sub(STACK_BASE) as usize;
        if off <= STACK_SIZE - 4 {
            unsafe { (self.stack.as_ptr().add(off) as *const u32).read_unaligned().to_le() }
        } else {
            self.read_u32(addr)
        }
    }

    #[inline(always)]
    pub fn write_stack_u32(&mut self, addr: u32, val: u32) {
        let off = addr.wrapping_sub(STACK_BASE) as usize;
        if off <= STACK_SIZE - 4 {
            unsafe { (self.stack.as_mut_ptr().add(off) as *mut u32).write_unaligned(val.to_le()) };
        } else {
            self.write_u32(addr, val);
        }
    }
    pub fn read_u8(&self, addr: u32) -> u8 {
        self.slice_at(addr, 1).map(|s| s[0]).unwrap_or(0)
    }

    #[inline]
    pub fn write_u8(&mut self, addr: u32, val: u8) {
        if let Some(s) = self.slice_at_mut(addr, 1) {
            s[0] = val;
        }
    }

    pub fn read_cstr(&self, addr: u32) -> String {
        if addr == 0 {
            return String::new();
        }
        if (addr & 0xF000_0000) == STR_HANDLE_TAG {
            return self.get_str(addr).to_owned();
        }
        // Zero-copy slice fast path for static image & heap C-strings
        let slice = if addr >= HEAP_BASE && ((addr - HEAP_BASE) as usize) < self.heap.len() {
            Some(&self.heap[(addr - HEAP_BASE) as usize..])
        } else if addr >= IMAGE_BASE && ((addr - IMAGE_BASE) as usize) < self.image.len() {
            Some(&self.image[(addr - IMAGE_BASE) as usize..])
        } else if addr >= STACK_BASE && ((addr - STACK_BASE) as usize) < self.stack.len() {
            Some(&self.stack[(addr - STACK_BASE) as usize..])
        } else {
            None
        };
        if let Some(s) = slice {
            let max_len = s.len().min(65536);
            let len = s[..max_len].iter().position(|&b| b == 0).unwrap_or(max_len);
            return String::from_utf8_lossy(&s[..len]).into_owned();
        }
        String::new()
    }

    // --- O(1) slab BBStr handle helpers (zero SipHash overhead) ---
    #[inline]
    pub fn alloc_str(&mut self, s: String) -> u32 {
        if let Some(idx) = self.free_str_ids.pop() {
            self.strings[idx as usize] = Some(s);
            STR_HANDLE_TAG | idx
        } else {
            let idx = self.strings.len() as u32;
            self.strings.push(Some(s));
            STR_HANDLE_TAG | idx
        }
    }

    #[inline]
    pub fn get_str(&self, handle: u32) -> &str {
        if (handle & 0xF000_0000) != STR_HANDLE_TAG {
            return "";
        }
        let idx = (handle & 0x0FFF_FFFF) as usize;
        self.strings
            .get(idx)
            .and_then(|o| o.as_deref())
            .unwrap_or("")
    }

    #[inline]
    pub fn take_str(&mut self, handle: u32) -> String {
        if (handle & 0xF000_0000) != STR_HANDLE_TAG {
            return String::new();
        }
        let idx = (handle & 0x0FFF_FFFF) as usize;
        if let Some(slot) = self.strings.get_mut(idx)
            && let Some(s) = slot.take()
        {
            self.free_str_ids.push(idx as u32);
            return s;
        }
        String::new()
    }

    #[inline]
    pub fn release_str(&mut self, handle: u32) {
        if (handle & 0xF000_0000) != STR_HANDLE_TAG {
            return;
        }
        let idx = (handle & 0x0FFF_FFFF) as usize;
        if let Some(slot) = self.strings.get_mut(idx)
            && slot.take().is_some()
        {
            self.free_str_ids.push(idx as u32);
        }
    }

    // --- BBObj doubly-linked list helpers (matches basic.cpp 1:1) ---
    // BBObj layout: +0: fields, +4: next, +8: prev, +12: type, +16: ref_cnt
    // BBObjType layout: +0: type(5), +4..24: used(BBObj), +24..44: free(BBObj), +44: fieldCnt, +48..: fieldTypes[]
    fn unlink_obj(&mut self, obj: u32) {
        let next = self.read_u32(obj + 4);
        let prev = self.read_u32(obj + 8);
        if next != 0 {
            self.write_u32(next + 8, prev);
        }
        if prev != 0 {
            self.write_u32(prev + 4, next);
        }
    }

    fn insert_obj(&mut self, obj: u32, next: u32) {
        let prev = self.read_u32(next + 8);
        self.write_u32(obj + 4, next);
        self.write_u32(obj + 8, prev);
        if prev != 0 {
            self.write_u32(prev + 4, obj);
        }
        self.write_u32(next + 8, obj);
    }

    /// Ensures a BBObjType's `used` and `free` sentinel rings are initialized (if zeroed in data image).
    pub fn ensure_obj_type_init(&mut self, ty: u32) {
        let used = ty + 4;
        let free = ty + 24;
        if self.read_u32(used + 4) == 0 {
            self.write_u32(used + 4, used);
            self.write_u32(used + 8, used);
        }
        if self.read_u32(free + 4) == 0 {
            self.write_u32(free + 4, free);
            self.write_u32(free + 8, free);
        }
    }

    pub fn bb_vec_alloc(&mut self, vec_type: u32) -> u32 {
        let size = self.read_u32(vec_type + 4) as usize;
        self.alloc_heap(size * 4)
    }

    pub fn bb_vec_free(&mut self, vec: u32, vec_type: u32) {
        if vec == 0 || vec_type == 0 {
            return;
        }
        let size = self.read_u32(vec_type + 4) as usize;
        let elem_type_ptr = self.read_u32(vec_type + 8);
        let elem_type = self.read_u32(elem_type_ptr) as i32;
        if elem_type == BBTYPE_STR {
            for k in 0..size {
                let s = self.read_u32(vec + (k as u32) * 4);
                self.release_str(s);
            }
        } else if elem_type == BBTYPE_OBJ {
            for k in 0..size {
                let o = self.read_u32(vec + (k as u32) * 4);
                self.bb_obj_release(o);
            }
        }
    }

    pub fn bb_obj_new(&mut self, ty: u32) -> u32 {
        self.ensure_obj_type_init(ty);
        let field_cnt = self.read_u32(ty + 44) as usize;
        let obj = self.alloc_heap(20 + field_cnt * 4);
        let fields = obj + 20;
        self.write_u32(obj, fields);
        self.write_u32(obj + 12, ty);
        self.write_u32(obj + 16, 1); // ref_cnt = 1
        for k in 0..field_cnt {
            let ft_ptr = self.read_u32(ty + 48 + (k as u32) * 4);
            let ft = self.read_u32(ft_ptr) as i32;
            let val = if ft == BBTYPE_VEC {
                self.bb_vec_alloc(ft_ptr)
            } else {
                0
            };
            self.write_u32(fields + (k as u32) * 4, val);
        }
        self.insert_obj(obj, ty + 4);
        obj
    }

    pub fn bb_obj_delete(&mut self, obj: u32) {
        if obj == 0 {
            return;
        }
        let fields = self.read_u32(obj);
        if fields == 0 {
            return;
        }
        let ty = self.read_u32(obj + 12);
        let field_cnt = self.read_u32(ty + 44) as usize;
        for k in 0..field_cnt {
            let ft_ptr = self.read_u32(ty + 48 + (k as u32) * 4);
            let ft = self.read_u32(ft_ptr) as i32;
            let fval = self.read_u32(fields + (k as u32) * 4);
            match ft {
                BBTYPE_STR => self.release_str(fval),
                BBTYPE_OBJ => self.bb_obj_release(fval),
                BBTYPE_VEC => self.bb_vec_free(fval, ft_ptr),
                _ => {}
            }
        }
        if let Some(h) = self.obj_to_handle.remove(&obj) {
            if let Some(slot) = self.handle_to_obj.get_mut(h as usize) {
                *slot = 0;
            }
        }
        self.write_u32(obj, 0); // fields = null
        self.bb_obj_release(obj);
    }

    #[inline]
    pub fn bb_obj_to_handle(&mut self, obj: u32) -> i32 {
        if obj == 0 || self.read_u32(obj) == 0 {
            return 0;
        }
        if let Some(&existing) = self.obj_to_handle.get(&obj) {
            existing
        } else {
            let id = self.handle_to_obj.len() as i32;
            self.handle_to_obj.push(obj);
            self.obj_to_handle.insert(obj, id);
            id
        }
    }

    #[inline]
    pub fn bb_obj_from_handle(&self, h: i32, ty: u32) -> u32 {
        if h <= 0 {
            return 0;
        }
        let Some(&obj) = self.handle_to_obj.get(h as usize) else {
            return 0;
        };
        if obj != 0 && self.read_u32(obj + 12) == ty {
            obj
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn bb_obj_release(&mut self, obj: u32) {
        if obj == 0 {
            return;
        }
        let rc = self.read_u32(obj + 16) as i32 - 1;
        self.write_u32(obj + 16, rc as u32);
        if rc == 0 {
            let ty = self.read_u32(obj + 12);
            self.unlink_obj(obj);
            if ty != 0 {
                self.insert_obj(obj, ty + 24);
            }
        }
    }

    #[inline(always)]
    pub fn bb_obj_store(&mut self, var_addr: u32, obj: u32) {
        if obj != 0 {
            let rc = self.read_u32(obj + 16).wrapping_add(1);
            self.write_u32(obj + 16, rc);
        }
        let old = self.read_u32(var_addr);
        if old != 0 {
            self.bb_obj_release(old);
        }
        self.write_u32(var_addr, obj);
    }

    #[inline(always)]
    pub fn bb_obj_next(&self, mut obj: u32) -> u32 {
        if obj == 0 {
            return 0;
        }
        loop {
            obj = self.read_u32(obj + 4);
            if obj == 0 || self.read_u32(obj + 12) == 0 {
                return 0;
            }
            if self.read_u32(obj) != 0 {
                return obj;
            }
        }
    }

    pub fn bb_obj_prev(&self, mut obj: u32) -> u32 {
        if obj == 0 {
            return 0;
        }
        loop {
            obj = self.read_u32(obj + 8);
            if obj == 0 || self.read_u32(obj + 12) == 0 {
                return 0;
            }
            if self.read_u32(obj) != 0 {
                return obj;
            }
        }
    }

    /// Dispatches any `__bb*` core runtime symbol.
    /// Returns `Some((eax, optional_fpu_result, arg_bytes_pop))` if handled.
    pub fn dispatch_bbcore(
        &mut self,
        name: &str,
        args: &[u32],
        userlibs: &mut UserLibsState,
    ) -> Option<(u32, Option<f32>, u32)> {
        let a = |i: usize| -> u32 { args.get(i).copied().unwrap_or(0) };
        let res = match name {
            "__bbStrConst" => {
                let s = self.read_cstr(a(0));
                (self.alloc_str(s), None, 4)
            }
            "__bbStrLoad" => {
                let var = self.read_u32(a(0));
                let s = self.get_str(var).to_owned();
                (self.alloc_str(s), None, 4)
            }
            "__bbStrRelease" => {
                self.release_str(a(0));
                (0, None, 4)
            }
            "__bbStrStore" => {
                let old = self.read_u32(a(0));
                self.release_str(old);
                self.write_u32(a(0), a(1));
                (0, None, 8)
            }
            "__bbStrConcat" => {
                let mut s1 = self.take_str(a(0));
                let s2 = self.take_str(a(1));
                s1.push_str(&s2);
                (self.alloc_str(s1), None, 8)
            }
            "__bbStrCompare" => {
                let s1 = self.take_str(a(0));
                let s2 = self.take_str(a(1));
                let cmp = match s1.as_bytes().cmp(s2.as_bytes()) {
                    std::cmp::Ordering::Less => -1i32,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                };
                (cmp as u32, None, 8)
            }
            "__bbStrToInt" => {
                let s = self.take_str(a(0));
                let n = parse_c_atoi(&s);
                (n as u32, None, 4)
            }
            "__bbStrFromInt" => {
                let s = (a(0) as i32).to_string();
                (self.alloc_str(s), None, 4)
            }
            "__bbStrToFloat" => {
                let s = self.take_str(a(0));
                let f = parse_c_atof(&s);
                (f.to_bits(), Some(f), 4)
            }
            "__bbStrFromFloat" => {
                let f = f32::from_bits(a(0));
                let s = format_bb_float(f);
                (self.alloc_str(s), None, 4)
            }
            "__bbStrToCStr" => {
                let s = self.take_str(a(0));
                let p = self.alloc_cstr(&s);
                (p, None, 4)
            }
            "__bbCStrToStr" => {
                let s = self.read_cstr(a(0));
                (self.alloc_str(s), None, 4)
            }
            "__bbDimArray" => {
                let arr = a(0);
                let dims = self.read_u32(arr + 8) as usize;
                let mut prev = 1u32;
                for k in 0..dims {
                    let sc = self.read_u32(arr + 12 + (k as u32) * 4).wrapping_add(1);
                    let total = if k == 0 { sc } else { sc.wrapping_mul(prev) };
                    self.write_u32(arr + 12 + (k as u32) * 4, total);
                    prev = total;
                }
                let data = self.alloc_heap((prev as usize) * 4);
                self.write_u32(arr, data);
                (0, None, 4)
            }
            "__bbUndimArray" => {
                let arr = a(0);
                let data = self.read_u32(arr);
                if data != 0 {
                    let et = self.read_u32(arr + 4) as i32;
                    let dims = self.read_u32(arr + 8) as usize;
                    let size = if dims > 0 {
                        self.read_u32(arr + 12 + ((dims - 1) as u32) * 4) as usize
                    } else {
                        0
                    };
                    if et == BBTYPE_STR {
                        for k in 0..size {
                            let s = self.read_u32(data + (k as u32) * 4);
                            self.release_str(s);
                        }
                    } else if et == BBTYPE_OBJ {
                        for k in 0..size {
                            let o = self.read_u32(data + (k as u32) * 4);
                            self.bb_obj_release(o);
                        }
                    }
                    self.write_u32(arr, 0);
                }
                (0, None, 4)
            }
            "__bbArrayBoundsEx" | "__bbVecBoundsEx" => {
                eprintln!("[VM] Array/Vec bounds exception!");
                (0, None, 0)
            }
            "__bbVecAlloc" => (self.bb_vec_alloc(a(0)), None, 4),
            "__bbVecFree" => {
                self.bb_vec_free(a(0), a(1));
                (0, None, 8)
            }
            "__bbObjNew" => (self.bb_obj_new(a(0)), None, 4),
            "__bbObjDelete" => {
                self.bb_obj_delete(a(0));
                (0, None, 4)
            }
            "__bbObjDeleteEach" => {
                let ty = a(0);
                self.ensure_obj_type_init(ty);
                let mut obj = self.read_u32(ty + 4 + 4);
                while obj != 0 && self.read_u32(obj + 12) != 0 {
                    let next = self.read_u32(obj + 4);
                    if self.read_u32(obj) != 0 {
                        self.bb_obj_delete(obj);
                    }
                    obj = next;
                }
                (0, None, 4)
            }
            "__bbObjRelease" => {
                self.bb_obj_release(a(0));
                (0, None, 4)
            }
            "__bbObjStore" => {
                self.bb_obj_store(a(0), a(1));
                (0, None, 8)
            }
            "__bbObjLoad" => {
                let obj = a(0);
                let fields = if obj != 0 { self.read_u32(obj) } else { 0 };
                (fields, None, 4)
            }
            "__bbFieldPtrAdd" => {
                let fields = a(0);
                let off = a(1);
                let ret = if fields != 0 {
                    fields.wrapping_add(off)
                } else {
                    self.write_u32(DUMMY_PTR_ADDR, 0);
                    DUMMY_PTR_ADDR
                };
                (ret, None, 8)
            }
            "__bbObjCompare" => {
                let f1 = if a(0) != 0 { self.read_u32(a(0)) } else { 0 };
                let f2 = if a(1) != 0 { self.read_u32(a(1)) } else { 0 };
                (u32::from(f1 != f2), None, 8)
            }
            "__bbObjFirst" => {
                let ty = a(0);
                self.ensure_obj_type_init(ty);
                (self.bb_obj_next(ty + 4), None, 4)
            }
            "__bbObjLast" => {
                let ty = a(0);
                self.ensure_obj_type_init(ty);
                (self.bb_obj_prev(ty + 4), None, 4)
            }
            "__bbObjNext" => (self.bb_obj_next(a(0)), None, 4),
            "__bbObjPrev" => (self.bb_obj_prev(a(0)), None, 4),
            "__bbObjInsBefore" => {
                let (o1, o2) = (a(0), a(1));
                if o1 != 0 && o2 != 0 && o1 != o2 {
                    self.unlink_obj(o1);
                    self.insert_obj(o1, o2);
                }
                (0, None, 8)
            }
            "__bbObjInsAfter" => {
                let (o1, o2) = (a(0), a(1));
                if o1 != 0 && o2 != 0 && o1 != o2 {
                    let next = self.read_u32(o2 + 4);
                    self.unlink_obj(o1);
                    self.insert_obj(o1, next);
                }
                (0, None, 8)
            }
            "__bbObjEachFirst" => {
                let (var, ty) = (a(0), a(1));
                self.ensure_obj_type_init(ty);
                let first = self.bb_obj_next(ty + 4);
                self.bb_obj_store(var, first);
                (u32::from(first != 0), None, 8)
            }
            "__bbObjEachNext" => {
                let var = a(0);
                let cur = self.read_u32(var);
                let next = self.bb_obj_next(cur);
                self.bb_obj_store(var, next);
                (u32::from(next != 0), None, 4)
            }
            "__bbObjEachFirst2" => {
                let (var, ty) = (a(0), a(1));
                self.ensure_obj_type_init(ty);
                let first = self.bb_obj_next(ty + 4);
                self.write_u32(var, first);
                (u32::from(first != 0), None, 8)
            }
            "__bbObjEachNext2" => {
                let var = a(0);
                let cur = self.read_u32(var);
                let next = self.bb_obj_next(cur);
                self.write_u32(var, next);
                (u32::from(next != 0), None, 4)
            }
            "__bbObjToHandle" => (self.bb_obj_to_handle(a(0)) as u32, None, 4),
            "__bbObjFromHandle" => (self.bb_obj_from_handle(a(0) as i32, a(1)), None, 8),
            "__bbRestore" => {
                self.data_ptr = a(0);
                (0, None, 4)
            }
            "__bbReadInt" => {
                let ft = self.read_u32(self.data_ptr) as i32;
                let val = self.read_u32(self.data_ptr + 4);
                self.data_ptr = self.data_ptr.wrapping_add(8);
                let out = match ft {
                    BBTYPE_INT => val as i32,
                    BBTYPE_FLT => f32::from_bits(val) as i32,
                    BBTYPE_CSTR => parse_c_atoi(&self.read_cstr(val)),
                    _ => 0,
                };
                (out as u32, None, 0)
            }
            "__bbReadFloat" => {
                let ft = self.read_u32(self.data_ptr) as i32;
                let val = self.read_u32(self.data_ptr + 4);
                self.data_ptr = self.data_ptr.wrapping_add(8);
                let out = match ft {
                    BBTYPE_INT => (val as i32) as f32,
                    BBTYPE_FLT => f32::from_bits(val),
                    BBTYPE_CSTR => parse_c_atof(&self.read_cstr(val)),
                    _ => 0.0,
                };
                (out.to_bits(), Some(out), 0)
            }
            "__bbReadStr" => {
                let ft = self.read_u32(self.data_ptr) as i32;
                let val = self.read_u32(self.data_ptr + 4);
                self.data_ptr = self.data_ptr.wrapping_add(8);
                let s = match ft {
                    BBTYPE_INT => (val as i32).to_string(),
                    BBTYPE_FLT => format_bb_float(f32::from_bits(val)),
                    BBTYPE_CSTR => self.read_cstr(val),
                    _ => String::new(),
                };
                (self.alloc_str(s), None, 0)
            }
            "__bbFMod" => {
                let x = f32::from_bits(a(0));
                let y = f32::from_bits(a(1));
                let r = if y == 0.0 { 0.0 } else { x % y };
                (r.to_bits(), Some(r), 8)
            }
            "__bbFPow" => {
                let x = f32::from_bits(a(0));
                let y = f32::from_bits(a(1));
                let r = x.powf(y);
                (r.to_bits(), Some(r), 8)
            }
            "__bbLoadLibs" => {
                let mut p = a(0);
                while self.read_u8(p) != 0 {
                    let dll = self.read_cstr(p);
                    p += dll.len() as u32 + 1;
                    while self.read_u8(p) != 0 {
                        let proc_name = self.read_cstr(p);
                        p += proc_name.len() as u32 + 1;
                        let slot_ptr = self.read_u32(p);
                        p += 4;
                        let stub = userlibs.register_proc(dll.clone(), proc_name);
                        self.write_u32(slot_ptr, stub);
                    }
                    p += 1;
                }
                (0, None, 4)
            }
            _ => return None,
        };
        Some(res)
    }
}

pub fn parse_c_atoi(s: &str) -> i32 {
    let t = s.trim_start();
    let mut chars = t.chars().peekable();
    let mut neg = false;
    if let Some(&c) = chars.peek() {
        if c == '-' {
            neg = true;
            chars.next();
        } else if c == '+' {
            chars.next();
        }
    }
    let mut val: i64 = 0;
    for c in chars {
        if let Some(d) = c.to_digit(10) {
            val = val.saturating_mul(10).saturating_add(d as i64);
        } else {
            break;
        }
    }
    if neg { (-val) as i32 } else { val as i32 }
}

pub fn parse_c_atof(s: &str) -> f32 {
    let t = s.trim_start();
    let mut end = 0usize;
    let bytes = t.as_bytes();
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let mut seen_dot = false;
    let mut seen_exp = false;
    while end < bytes.len() {
        let b = bytes[end];
        if b.is_ascii_digit() {
            end += 1;
        } else if b == b'.' && !seen_dot && !seen_exp {
            seen_dot = true;
            end += 1;
        } else if (b == b'e' || b == b'E') && !seen_exp && end > 0 {
            seen_exp = true;
            end += 1;
            if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
                end += 1;
            }
        } else {
            break;
        }
    }
    t[..end].parse::<f32>().unwrap_or(0.0)
}

pub fn format_bb_float(f: f32) -> String {
    if f.is_nan() {
        "NaN".into()
    } else if f.is_infinite() {
        if f.is_sign_negative() { "-Infinity".into() } else { "Infinity".into() }
    } else {
        format!("{f}")
    }
}

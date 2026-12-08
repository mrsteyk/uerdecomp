//! Modern AAA cooked asset container (`.uerpak` v2): 64-byte-aligned, `mmap`-backed binary
//! archive with an O(1) open-addressing FNV-1a TOC hash table, optional per-entry statically-linked
//! compression (`none` zero-copy mmap, `zxc`, `lz4`, `zstd`), and pre-converted GPU-ready
//! memory-dumped asset structs:
//! - `CookedTexture`: pre-decoded (magic-byte sniffed) & pre-BC1/BC5/BC7 compressed full mipchains
//!   (direct `memcpy` into Vulkan staging, zero runtime PNG decode or BCn compression!)
//! - `CookedRmesh`: pre-parsed `.rmesh` rooms with pre-meshopt-optimized 28B `PackedVertex3D[]`,
//!   `u16`/`u32` indices, and pre-built `#[repr(C)]` `BvhNode[]` + `tri_offsets[]`
//! - `CookedB3d`: pre-parsed `.b3d` props/NPCs (static & skeletal) with pre-computed tangents,
//!   pre-meshopt-optimized 28B `PackedVertex3D[]`, remapped skin weights, `u16`/`u32` indices,
//!   pre-built `SurfaceBvh`, and pre-parsed `Skeleton` + `BoneNode` keyframes
//! - `RawFile`: zero-copy (or compressed) slices for `.ini`, `.ogg`, `.ttf`, `.fx`, etc.
//! - `CookedModule1111`: optional embedded `1111` Blitz3D bytecode module

use std::borrow::Cow;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::Write as _;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};

use crate::runtime::bcn::{BcFormat, choose_bc_format, compress_rgba_with_mips};
use crate::runtime::bvh::{BvhNode, SurfaceBvh};
use crate::runtime::rmesh::{
    compute_surface_normals_and_tangents, compute_surface_tangents_only, parse_rmesh,
};
use crate::runtime::scene::{
    BoneNode, QUAT_IDENTITY, mat4_from_trs_quat, mat4_identity, mat4_inverse, mat4_mul,
    open_image_guessed, quat_norm,
};
use crate::runtime::userlibs::resolve_game_path;
use crate::runtime::vk_renderer::{PackedVertex3D, Vertex3D};

pub use uer_pak_codec::Codec as PakCodec;

pub const PAK_MAGIC: [u8; 8] = *b"UERPAK01";
pub const PAK_VERSION: u32 = 2;

pub const KIND_RAW_FILE: u8 = 0;
pub const KIND_COOKED_TEXTURE: u8 = 1;
pub const KIND_COOKED_RMESH: u8 = 2;
pub const KIND_MODULE_1111: u8 = 3;
pub const KIND_COOKED_B3D: u8 = 4;

const EMPTY_BUCKET: u32 = u32::MAX;

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 2;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        h_file: *mut c_void,
        lp_attrs: *mut c_void,
        fl_protect: u32,
        dw_max_size_high: u32,
        dw_max_size_low: u32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        h_file_mapping_object: *mut c_void,
        dw_desired_access: u32,
        dw_file_offset_high: u32,
        dw_file_offset_low: u32,
        dw_number_of_bytes_to_map: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
}

/// Read-only OS `mmap` region (`munmap`ped / `UnmapViewOfFile`d automatically on drop).
pub struct MmapRegion {
    ptr: *mut c_void,
    len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn map_file(file: &File) -> Result<Self, String> {
        let len = file
            .metadata()
            .map_err(|e| format!("stat pak file: {e}"))?
            .len() as usize;
        if len == 0 {
            return Err("empty pak file".into());
        }
        #[cfg(unix)]
        {
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == (-1isize as *mut c_void) {
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }
            Ok(Self { ptr, len })
        }
        #[cfg(windows)]
        {
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x04;
            let mapping = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle(),
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(format!(
                    "CreateFileMappingW failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            unsafe {
                CloseHandle(mapping);
            }
            if ptr.is_null() {
                return Err(format!(
                    "MapViewOfFile failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self { ptr, len })
        }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            #[cfg(unix)]
            unsafe {
                munmap(self.ptr, self.len);
            }
            #[cfg(windows)]
            unsafe {
                UnmapViewOfFile(self.ptr);
            }
        }
    }
}

/// 64-byte file header at offset 0.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PakHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32, // low byte = default PakCodec
    pub entry_count: u32,
    pub hash_bucket_count: u32,
    pub toc_offset: u64,
    pub hash_table_offset: u64,
    pub string_pool_offset: u64,
    pub string_pool_size: u64,
    pub module_entry_idx: u32,
    pub _pad: u32,
}
const _: () = assert!(std::mem::size_of::<PakHeader>() == 64);

/// 40-byte TOC entry (8-byte aligned, cast directly from mmap!).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PakTocEntry {
    pub path_hash: u64,
    pub kind: u8,
    pub codec: u8, // 0=None, 1=LZ4, 2=Zstd, 3=ZXC
    pub name_len: u16,
    pub name_off: u32,
    pub data_off: u64,
    pub data_size: u64, // stored (possibly compressed) byte size in file
    pub raw_size: u64,  // uncompressed byte size
}
const _: () = assert!(std::mem::size_of::<PakTocEntry>() == 40);

/// 24-byte cooked texture header followed by `CookedMipDesc[mip_count]`, BCn bytes, optional `cpu_rgba`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedTexHeader {
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub bc_format: u8, // 0=Bc1, 1=Bc5, 2=Bc7, 255=RawCubeRgba
    pub is_cube: u8,
    pub has_cpu_rgba: u8,
    pub _pad: u8,
    pub bc_data_size: u32,
    pub cpu_rgba_size: u32,
}
const _: () = assert!(std::mem::size_of::<CookedTexHeader>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedMipDesc {
    pub width: u32,
    pub height: u32,
    pub offset: u32,
    pub size: u32,
}
const _: () = assert!(std::mem::size_of::<CookedMipDesc>() == 16);

/// 16-byte cooked `.rmesh` header followed by `CookedRmeshSurfHeader[surface_count]` and payload blobs.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedRmeshHeader {
    pub surface_count: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}
const _: () = assert!(std::mem::size_of::<CookedRmeshHeader>() == 16);

/// 72-byte cooked `.rmesh` surface descriptor pointing directly into flat aligned memory-dumped arrays!
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedRmeshSurfHeader {
    pub tex0_off: u32,
    pub tex0_len: u32,
    pub tex0_flags: u8,
    pub is_alpha: u8,
    pub is_u16: u8,
    pub _pad: u8,
    pub vertex_count: u32,
    pub index_count: u32,
    pub bvh_node_count: u32,
    pub bvh_tri_count: u32,
    pub verts_off: u32,     // PackedVertex3D[vertex_count] (28B each, pre-meshopt!)
    pub indices_off: u32,   // u16[index_count] or u32[index_count] (pre-meshopt!)
    pub bvh_nodes_off: u32, // BvhNode[bvh_node_count] (32B each)
    pub bvh_tris_off: u32,  // u32[bvh_tri_count]
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub _pad2: u32,
}
const _: () = assert!(std::mem::size_of::<CookedRmeshSurfHeader>() == 72);

/// 56-byte cooked `.b3d` header (static & skinned meshes, pre-meshopt + quantized + pre-BVH!).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedB3dHeader {
    pub tex_count: u32,
    pub brush_count: u32,
    pub node_count: u32,
    pub surf_count: u32,
    pub bone_count: u32,
    pub root_mesh_node: i32,
    pub anim_frames: f32,
    pub anim_fps: f32,
    pub tex_off: u32,
    pub brush_off: u32,
    pub node_off: u32,
    pub surf_off: u32,
    pub bone_off: u32,
    pub _pad0: u32,
}
const _: () = assert!(std::mem::size_of::<CookedB3dHeader>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedB3dTex {
    pub path_off: u32,
    pub path_len: u32,
    pub flags: i32,
}
const _: () = assert!(std::mem::size_of::<CookedB3dTex>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedB3dBrush {
    pub color: [f32; 4],
    pub shininess: f32,
    pub fx: u32,
    pub textures: [i32; 8],
}
const _: () = assert!(std::mem::size_of::<CookedB3dBrush>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedB3dNode {
    pub parent_node: i32,
    pub name_off: u32,
    pub name_len: u32,
    pub pos: [f32; 3],
    pub scale: [f32; 3],
    pub rot: [f32; 4],
    pub first_surf: u32,
    pub surf_count: u32,
}
const _: () = assert!(std::mem::size_of::<CookedB3dNode>() == 60);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedB3dSurfHeader {
    pub brush_idx: i32,
    pub is_u16: u8,
    pub has_skin: u8,
    pub _pad: [u8; 2],
    pub vertex_count: u32,
    pub index_count: u32,
    pub bvh_node_count: u32,
    pub bvh_tri_count: u32,
    pub verts_off: u32,     // PackedVertex3D[vertex_count] (28B each, pre-meshopt!)
    pub skin_off: u32,      // [u32; 2][vertex_count] when has_skin != 0
    pub indices_off: u32,   // u16[index_count] or u32[index_count]
    pub bvh_nodes_off: u32, // BvhNode[bvh_node_count] (32B each)
    pub bvh_tris_off: u32,  // u32[bvh_tri_count]
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}
const _: () = assert!(std::mem::size_of::<CookedB3dSurfHeader>() == 68);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CookedB3dBoneHeader {
    pub parent_bone: i32,
    pub bind_pos: [f32; 3],
    pub bind_scale: [f32; 3],
    pub bind_rot: [f32; 4],
    pub inv_bind_world: [f32; 16],
    pub pos_keys_off: u32,
    pub pos_keys_count: u32,
    pub scale_keys_off: u32,
    pub scale_keys_count: u32,
    pub rot_keys_off: u32,
    pub rot_keys_count: u32,
}
const _: () = assert!(std::mem::size_of::<CookedB3dBoneHeader>() == 132);

#[inline]
pub fn normalize_pak_path(raw: &str) -> String {
    let mut s = raw.replace('\\', "/").replace('|', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    while let Some(rest) = s.strip_prefix('/') {
        s = rest.to_owned();
    }
    s.to_ascii_lowercase()
}

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn bc_to_u8(f: BcFormat) -> u8 {
    match f {
        BcFormat::Bc1 => 0,
        BcFormat::Bc5 => 1,
        BcFormat::Bc7 => 2,
    }
}

fn u8_to_bc(v: u8) -> Option<BcFormat> {
    match v {
        0 => Some(BcFormat::Bc1),
        1 => Some(BcFormat::Bc5),
        2 => Some(BcFormat::Bc7),
        _ => None,
    }
}

#[inline]
fn align_vec(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

#[inline]
fn push_pod<T: Copy>(buf: &mut Vec<u8>, val: &T) {
    let bytes = unsafe {
        std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>())
    };
    buf.extend_from_slice(bytes);
}

#[inline]
fn push_pod_slice<T: Copy>(buf: &mut Vec<u8>, slice: &[T]) {
    if slice.is_empty() {
        return;
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    };
    buf.extend_from_slice(bytes);
}

#[inline]
fn read_pod<T: Copy>(bytes: &[u8], off: usize) -> Option<T> {
    let sz = std::mem::size_of::<T>();
    if off.checked_add(sz)? > bytes.len() {
        return None;
    }
    Some(unsafe { (bytes.as_ptr().add(off) as *const T).read_unaligned() })
}

#[inline]
fn cast_pod_slice<T: Copy>(bytes: &[u8], off: usize, count: usize) -> Option<&[T]> {
    let sz = count.checked_mul(std::mem::size_of::<T>())?;
    if off.checked_add(sz)? > bytes.len() {
        return None;
    }
    if count == 0 {
        return Some(&[]);
    }
    let ptr = unsafe { bytes.as_ptr().add(off) };
    if (ptr as usize) % std::mem::align_of::<T>() != 0 {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr as *const T, count) })
}

/// Zero-copy (when uncompressed) or decompressed view of a cooked texture inside `.uerpak`.
pub struct CookedTextureData<'a> {
    blob: Cow<'a, [u8]>,
    pub header: CookedTexHeader,
    mips_off: usize,
    bc_off: usize,
    bc_end: usize,
    cpu_off: usize,
    cpu_end: usize,
}

impl<'a> CookedTextureData<'a> {
    fn from_blob(blob: Cow<'a, [u8]>) -> Option<Self> {
        let b = blob.as_ref();
        let header: CookedTexHeader = read_pod(b, 0)?;
        let mips_off = std::mem::size_of::<CookedTexHeader>();
        let _mips: &[CookedMipDesc] = cast_pod_slice(b, mips_off, header.mip_count as usize)?;
        let bc_off =
            (mips_off + header.mip_count as usize * std::mem::size_of::<CookedMipDesc>() + 15)
                & !15;
        let bc_end = bc_off.checked_add(header.bc_data_size as usize)?;
        if bc_end > b.len() {
            return None;
        }
        let cpu_off = (bc_end + 15) & !15;
        let cpu_end = if header.has_cpu_rgba != 0 && header.cpu_rgba_size > 0 {
            let e = cpu_off.checked_add(header.cpu_rgba_size as usize)?;
            if e > b.len() {
                return None;
            }
            e
        } else {
            cpu_off
        };
        Some(Self {
            blob,
            header,
            mips_off,
            bc_off,
            bc_end,
            cpu_off,
            cpu_end,
        })
    }

    pub fn bc_format(&self) -> Option<BcFormat> {
        u8_to_bc(self.header.bc_format)
    }

    pub fn mips(&self) -> &[CookedMipDesc] {
        cast_pod_slice(self.blob.as_ref(), self.mips_off, self.header.mip_count as usize)
            .unwrap_or(&[])
    }

    pub fn bc_data(&self) -> &[u8] {
        &self.blob.as_ref()[self.bc_off..self.bc_end]
    }

    pub fn cpu_rgba(&self) -> &[u8] {
        if self.cpu_end > self.cpu_off {
            &self.blob.as_ref()[self.cpu_off..self.cpu_end]
        } else {
            &[]
        }
    }

    /// Returns tight `width * height * 4` RGBA8 bytes for this cooked texture,
    /// using stored `cpu_rgba` when present or decoding BC1/BC5/BC7 mip 0 on demand
    /// (handles `>512x512` textures like `doc_035_smile.png` without storing uncompressed copies).
    pub fn decode_rgba(&self) -> Vec<u8> {
        let cpu = self.cpu_rgba();
        let expected = (self.header.width as usize) * (self.header.height as usize) * 4;
        if !cpu.is_empty() && cpu.len() == expected {
            return cpu.to_vec();
        }
        if self.header.is_cube != 0 {
            return self.bc_data().to_vec();
        }
        if let (Some(fmt), Some(mip0)) = (self.bc_format(), self.mips().first()) {
            let bc = self.bc_data();
            let start = mip0.offset as usize;
            let end = start.saturating_add(mip0.size as usize);
            if end <= bc.len() {
                return crate::runtime::bcn::decompress_bcn_to_rgba(
                    self.header.width,
                    self.header.height,
                    fmt,
                    &bc[start..end],
                );
            }
        }
        Vec::new()
    }
}

/// Zero-copy view into one cooked `.rmesh` surface.
pub struct CookedRmeshSurfView<'a> {
    pub header: CookedRmeshSurfHeader,
    pub tex0_rel: &'a str,
    pub packed_verts: &'a [PackedVertex3D],
    pub index_bytes: &'a [u8],
    pub bvh_nodes: &'a [BvhNode],
    pub bvh_tris: &'a [u32],
}

pub struct CookedRmeshData<'a> {
    blob: Cow<'a, [u8]>,
    surface_count: usize,
}

impl<'a> CookedRmeshData<'a> {
    fn from_blob(blob: Cow<'a, [u8]>) -> Option<Self> {
        let hdr: CookedRmeshHeader = read_pod(blob.as_ref(), 0)?;
        let surfs_off = std::mem::size_of::<CookedRmeshHeader>();
        let _: &[CookedRmeshSurfHeader] =
            cast_pod_slice(blob.as_ref(), surfs_off, hdr.surface_count as usize)?;
        Some(Self {
            blob,
            surface_count: hdr.surface_count as usize,
        })
    }

    pub fn surface_count(&self) -> usize {
        self.surface_count
    }

    pub fn surface(&self, idx: usize) -> Option<CookedRmeshSurfView<'_>> {
        let b = self.blob.as_ref();
        let surfs_off = std::mem::size_of::<CookedRmeshHeader>();
        let surf_hdrs: &[CookedRmeshSurfHeader] =
            cast_pod_slice(b, surfs_off, self.surface_count)?;
        let sh = surf_hdrs.get(idx)?;
        let tex0_rel = if sh.tex0_len > 0 {
            let s = b.get(sh.tex0_off as usize..(sh.tex0_off + sh.tex0_len) as usize)?;
            std::str::from_utf8(s).unwrap_or("")
        } else {
            ""
        };
        let packed_verts: &[PackedVertex3D] =
            cast_pod_slice(b, sh.verts_off as usize, sh.vertex_count as usize)?;
        let idx_stride = if sh.is_u16 != 0 { 2usize } else { 4usize };
        let idx_len = sh.index_count as usize * idx_stride;
        let index_bytes = b.get(sh.indices_off as usize..sh.indices_off as usize + idx_len)?;
        let bvh_nodes: &[BvhNode] =
            cast_pod_slice(b, sh.bvh_nodes_off as usize, sh.bvh_node_count as usize)?;
        let bvh_tris: &[u32] =
            cast_pod_slice(b, sh.bvh_tris_off as usize, sh.bvh_tri_count as usize)?;
        Some(CookedRmeshSurfView {
            header: *sh,
            tex0_rel,
            packed_verts,
            index_bytes,
            bvh_nodes,
            bvh_tris,
        })
    }
}

pub struct CookedB3dSurfView<'a> {
    pub header: CookedB3dSurfHeader,
    pub packed_verts: &'a [PackedVertex3D],
    pub skin_weights: &'a [[u32; 2]],
    pub index_bytes: &'a [u8],
    pub bvh_nodes: &'a [BvhNode],
    pub bvh_tris: &'a [u32],
}

pub struct CookedB3dData<'a> {
    blob: Cow<'a, [u8]>,
    pub header: CookedB3dHeader,
}

impl<'a> CookedB3dData<'a> {
    fn from_blob(blob: Cow<'a, [u8]>) -> Option<Self> {
        let b = blob.as_ref();
        let header: CookedB3dHeader = read_pod(b, 0)?;
        let _: &[CookedB3dTex] = cast_pod_slice(b, header.tex_off as usize, header.tex_count as usize)?;
        let _: &[CookedB3dBrush] =
            cast_pod_slice(b, header.brush_off as usize, header.brush_count as usize)?;
        let _: &[CookedB3dNode] =
            cast_pod_slice(b, header.node_off as usize, header.node_count as usize)?;
        let _: &[CookedB3dSurfHeader] =
            cast_pod_slice(b, header.surf_off as usize, header.surf_count as usize)?;
        let _: &[CookedB3dBoneHeader] =
            cast_pod_slice(b, header.bone_off as usize, header.bone_count as usize)?;
        Some(Self { blob, header })
    }

    #[inline]
    pub fn str_at(&self, off: u32, len: u32) -> &str {
        if len == 0 {
            return "";
        }
        self.blob
            .as_ref()
            .get(off as usize..(off as usize + len as usize))
            .and_then(|s| std::str::from_utf8(s).ok())
            .unwrap_or("")
    }

    pub fn textures(&self) -> &[CookedB3dTex] {
        cast_pod_slice(
            self.blob.as_ref(),
            self.header.tex_off as usize,
            self.header.tex_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn brushes(&self) -> &[CookedB3dBrush] {
        cast_pod_slice(
            self.blob.as_ref(),
            self.header.brush_off as usize,
            self.header.brush_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn nodes(&self) -> &[CookedB3dNode] {
        cast_pod_slice(
            self.blob.as_ref(),
            self.header.node_off as usize,
            self.header.node_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn bones(&self) -> &[CookedB3dBoneHeader] {
        cast_pod_slice(
            self.blob.as_ref(),
            self.header.bone_off as usize,
            self.header.bone_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn bone_pos_keys(&self, bone: &CookedB3dBoneHeader) -> &[[f32; 4]] {
        cast_pod_slice(
            self.blob.as_ref(),
            bone.pos_keys_off as usize,
            bone.pos_keys_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn bone_scale_keys(&self, bone: &CookedB3dBoneHeader) -> &[[f32; 4]] {
        cast_pod_slice(
            self.blob.as_ref(),
            bone.scale_keys_off as usize,
            bone.scale_keys_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn bone_rot_keys(&self, bone: &CookedB3dBoneHeader) -> &[[f32; 5]] {
        cast_pod_slice(
            self.blob.as_ref(),
            bone.rot_keys_off as usize,
            bone.rot_keys_count as usize,
        )
        .unwrap_or(&[])
    }

    pub fn surface(&self, idx: usize) -> Option<CookedB3dSurfView<'_>> {
        let b = self.blob.as_ref();
        let surfs: &[CookedB3dSurfHeader] =
            cast_pod_slice(b, self.header.surf_off as usize, self.header.surf_count as usize)?;
        let sh = surfs.get(idx)?;
        let packed_verts: &[PackedVertex3D] =
            cast_pod_slice(b, sh.verts_off as usize, sh.vertex_count as usize)?;
        let skin_weights: &[[u32; 2]] = if sh.has_skin != 0 {
            cast_pod_slice(b, sh.skin_off as usize, sh.vertex_count as usize)?
        } else {
            &[]
        };
        let idx_stride = if sh.is_u16 != 0 { 2usize } else { 4usize };
        let idx_len = sh.index_count as usize * idx_stride;
        let index_bytes = b.get(sh.indices_off as usize..sh.indices_off as usize + idx_len)?;
        let bvh_nodes: &[BvhNode] =
            cast_pod_slice(b, sh.bvh_nodes_off as usize, sh.bvh_node_count as usize)?;
        let bvh_tris: &[u32] =
            cast_pod_slice(b, sh.bvh_tris_off as usize, sh.bvh_tri_count as usize)?;
        Some(CookedB3dSurfView {
            header: *sh,
            packed_verts,
            skin_weights,
            index_bytes,
            bvh_nodes,
            bvh_tris,
        })
    }
}

/// Zero-copy (or compressed) `mmap`-backed AAA `.uerpak` container reader.
pub struct PakArchive {
    mmap: MmapRegion,
    header: PakHeader,
}

#[derive(Debug, Clone)]
pub struct PakSummary {
    pub file_bytes: usize,
    pub raw_total_bytes: u64,
    pub codec: PakCodec,
    pub entry_count: usize,
    pub cooked_textures: usize,
    pub cooked_texture_bytes: u64,
    pub cooked_rmeshes: usize,
    pub cooked_rmesh_bytes: u64,
    pub cooked_b3ds: usize,
    pub cooked_b3d_bytes: u64,
    pub raw_files: usize,
    pub raw_file_bytes: u64,
    pub has_embedded_module: bool,
}

impl PakArchive {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open pak '{}': {e}", path.display()))?;
        let mmap = MmapRegion::map_file(&file)?;
        let bytes = mmap.as_bytes();
        let header: PakHeader =
            read_pod(bytes, 0).ok_or_else(|| "pak file too small for PakHeader".to_owned())?;
        if header.magic != PAK_MAGIC {
            return Err("invalid .uerpak magic (expected UERPAK01)".into());
        }
        if header.version != PAK_VERSION {
            return Err(format!(
                "unsupported .uerpak version {} (expected {}; repack with `uerdecomp pack`)",
                header.version, PAK_VERSION
            ));
        }
        if header.hash_bucket_count == 0 || !header.hash_bucket_count.is_power_of_two() {
            return Err("invalid .uerpak hash bucket count".into());
        }
        let toc_end = (header.toc_offset as usize)
            .checked_add(header.entry_count as usize * std::mem::size_of::<PakTocEntry>())
            .ok_or("toc overflow")?;
        let hash_end = (header.hash_table_offset as usize)
            .checked_add(header.hash_bucket_count as usize * 4)
            .ok_or("hash table overflow")?;
        let str_end = (header.string_pool_offset as usize)
            .checked_add(header.string_pool_size as usize)
            .ok_or("string pool overflow")?;
        if toc_end > bytes.len() || hash_end > bytes.len() || str_end > bytes.len() {
            return Err("corrupt .uerpak offsets exceed file size".into());
        }
        Ok(Self { mmap, header })
    }

    #[inline]
    fn toc(&self) -> &[PakTocEntry] {
        cast_pod_slice(
            self.mmap.as_bytes(),
            self.header.toc_offset as usize,
            self.header.entry_count as usize,
        )
        .unwrap_or(&[])
    }

    #[inline]
    fn hash_table(&self) -> &[u32] {
        cast_pod_slice(
            self.mmap.as_bytes(),
            self.header.hash_table_offset as usize,
            self.header.hash_bucket_count as usize,
        )
        .unwrap_or(&[])
    }

    #[inline]
    fn entry_name(&self, e: &PakTocEntry) -> &str {
        let base = self.header.string_pool_offset as usize + e.name_off as usize;
        let end = base + e.name_len as usize;
        let bytes = self.mmap.as_bytes();
        if end <= bytes.len() {
            std::str::from_utf8(&bytes[base..end]).unwrap_or("")
        } else {
            ""
        }
    }

    #[inline]
    fn read_entry_blob(&self, e: &PakTocEntry) -> Option<Cow<'_, [u8]>> {
        let s = e.data_off as usize;
        let end = s.checked_add(e.data_size as usize)?;
        let stored = self.mmap.as_bytes().get(s..end)?;
        let codec = PakCodec::from_u8(e.codec)?;
        if codec == PakCodec::None {
            Some(Cow::Borrowed(stored))
        } else {
            uer_pak_codec::decompress(codec, stored, e.raw_size as usize)
                .ok()
                .map(Cow::Owned)
        }
    }

    /// O(1) open-addressing lookup by game-relative path (case- and slash-insensitive).
    pub fn lookup(&self, raw_path: &str) -> Option<&PakTocEntry> {
        let norm = normalize_pak_path(raw_path);
        let h = fnv1a_64(norm.as_bytes());
        let ht = self.hash_table();
        let toc = self.toc();
        let mask = ht.len().saturating_sub(1);
        let mut slot = (h as usize) & mask;
        for _ in 0..ht.len() {
            let idx = ht[slot];
            if idx == EMPTY_BUCKET {
                return None;
            }
            if let Some(e) = toc.get(idx as usize)
                && e.path_hash == h
                && self.entry_name(e) == norm
            {
                return Some(e);
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    pub fn get_raw(&self, raw_path: &str) -> Option<Cow<'_, [u8]>> {
        let e = self.lookup(raw_path)?;
        if e.kind != KIND_RAW_FILE {
            return None;
        }
        self.read_entry_blob(e)
    }

    pub fn get_embedded_module(&self) -> Option<Cow<'_, [u8]>> {
        let idx = self.header.module_entry_idx;
        if idx == u32::MAX {
            return None;
        }
        let e = self.toc().get(idx as usize)?;
        if e.kind != KIND_MODULE_1111 {
            return None;
        }
        self.read_entry_blob(e)
    }

    pub fn get_cooked_texture(&self, raw_path: &str) -> Option<CookedTextureData<'_>> {
        let e = self.lookup(raw_path)?;
        if e.kind != KIND_COOKED_TEXTURE {
            return None;
        }
        CookedTextureData::from_blob(self.read_entry_blob(e)?)
    }

    pub fn get_cooked_rmesh(&self, raw_path: &str) -> Option<CookedRmeshData<'_>> {
        let e = self.lookup(raw_path)?;
        if e.kind != KIND_COOKED_RMESH {
            return None;
        }
        CookedRmeshData::from_blob(self.read_entry_blob(e)?)
    }

    pub fn get_cooked_b3d(&self, raw_path: &str) -> Option<CookedB3dData<'_>> {
        let e = self.lookup(raw_path)?;
        if e.kind != KIND_COOKED_B3D {
            return None;
        }
        CookedB3dData::from_blob(self.read_entry_blob(e)?)
    }

    /// Virtual filesystem `FileType`: `1` = file, `2` = directory, `0` = not found.
    pub fn file_type(&self, raw_path: &str) -> u32 {
        let norm = normalize_pak_path(raw_path);
        if norm.is_empty() {
            return 2;
        }
        if self.lookup(&norm).is_some() {
            return 1;
        }
        let prefix = format!("{norm}/");
        for e in self.toc() {
            if e.kind == KIND_MODULE_1111 {
                continue;
            }
            if self.entry_name(e).starts_with(&prefix) {
                return 2;
            }
        }
        0
    }

    /// Virtual filesystem `FileSize`: returns uncompressed entry size if present.
    pub fn file_size(&self, raw_path: &str) -> Option<u64> {
        self.lookup(raw_path).map(|e| e.raw_size)
    }

    /// Lists unique direct children `(name, is_dir)` under `raw_dir`.
    pub fn list_dir(&self, raw_dir: &str) -> Vec<(String, bool)> {
        let norm = normalize_pak_path(raw_dir);
        let prefix = if norm.is_empty() {
            String::new()
        } else {
            format!("{norm}/")
        };
        let mut seen: std::collections::BTreeMap<String, bool> = std::collections::BTreeMap::new();
        for e in self.toc() {
            if e.kind == KIND_MODULE_1111 {
                continue;
            }
            let name = self.entry_name(e);
            let rest = if prefix.is_empty() {
                name
            } else if let Some(r) = name.strip_prefix(&prefix) {
                r
            } else {
                continue;
            };
            if rest.is_empty() {
                continue;
            }
            if let Some((dir_part, _)) = rest.split_once('/') {
                seen.entry(dir_part.to_owned()).or_insert(true);
            } else {
                seen.entry(rest.to_owned()).or_insert(false);
            }
        }
        seen.into_iter().collect()
    }

    pub fn summary(&self) -> PakSummary {
        let mut s = PakSummary {
            file_bytes: self.mmap.as_bytes().len(),
            raw_total_bytes: 0,
            codec: PakCodec::from_u8((self.header.flags & 0xFF) as u8).unwrap_or(PakCodec::None),
            entry_count: self.header.entry_count as usize,
            cooked_textures: 0,
            cooked_texture_bytes: 0,
            cooked_rmeshes: 0,
            cooked_rmesh_bytes: 0,
            cooked_b3ds: 0,
            cooked_b3d_bytes: 0,
            raw_files: 0,
            raw_file_bytes: 0,
            has_embedded_module: self.header.module_entry_idx != u32::MAX,
        };
        for e in self.toc() {
            s.raw_total_bytes += e.raw_size;
            match e.kind {
                KIND_COOKED_TEXTURE => {
                    s.cooked_textures += 1;
                    s.cooked_texture_bytes += e.data_size;
                }
                KIND_COOKED_RMESH => {
                    s.cooked_rmeshes += 1;
                    s.cooked_rmesh_bytes += e.data_size;
                }
                KIND_COOKED_B3D => {
                    s.cooked_b3ds += 1;
                    s.cooked_b3d_bytes += e.data_size;
                }
                KIND_RAW_FILE => {
                    s.raw_files += 1;
                    s.raw_file_bytes += e.data_size;
                }
                _ => {}
            }
        }
        s
    }
}

fn cook_texture_bytes(rel_norm: &str, full_path: &Path) -> Option<Vec<u8>> {
    let img = open_image_guessed(full_path).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let raw = rgba.into_raw();

    let is_cube = rel_norm.contains("envmaps/") && w >= 4 && h >= 4 && (w == h * 6 || w == h);
    let is_ui = rel_norm.starts_with("gfx/menu/")
        || rel_norm.starts_with("gfx/loadingscreens/")
        || rel_norm.starts_with("gfx/hud/")
        || rel_norm.starts_with("gfx/items/");
    let generate_mips = !is_ui && !is_cube && w >= 8 && h >= 8;

    let mut out = Vec::new();
    if is_cube {
        let hdr = CookedTexHeader {
            width: w,
            height: h,
            mip_count: 0,
            bc_format: 255,
            is_cube: 1,
            has_cpu_rgba: 0,
            _pad: 0,
            bc_data_size: raw.len() as u32,
            cpu_rgba_size: 0,
        };
        push_pod(&mut out, &hdr);
        align_vec(&mut out, 16);
        out.extend_from_slice(&raw);
        return Some(out);
    }

    let bc = choose_bc_format(rel_norm, &raw, false);
    let comp = compress_rgba_with_mips(w, h, &raw, bc, generate_mips);
    let mut mip_descs = Vec::with_capacity(comp.mips.len());
    let mut bc_blob = Vec::new();
    for m in &comp.mips {
        let off = bc_blob.len() as u32;
        bc_blob.extend_from_slice(&m.data);
        mip_descs.push(CookedMipDesc {
            width: m.width,
            height: m.height,
            offset: off,
            size: m.data.len() as u32,
        });
    }
    let keep_cpu = w <= 512 && h <= 512;
    let hdr = CookedTexHeader {
        width: w,
        height: h,
        mip_count: mip_descs.len() as u32,
        bc_format: bc_to_u8(bc),
        is_cube: 0,
        has_cpu_rgba: u8::from(keep_cpu),
        _pad: 0,
        bc_data_size: bc_blob.len() as u32,
        cpu_rgba_size: if keep_cpu { raw.len() as u32 } else { 0 },
    };
    push_pod(&mut out, &hdr);
    push_pod_slice(&mut out, &mip_descs);
    align_vec(&mut out, 16);
    out.extend_from_slice(&bc_blob);
    if keep_cpu {
        align_vec(&mut out, 16);
        out.extend_from_slice(&raw);
    }
    Some(out)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SkinnedPackedVert {
    v: PackedVertex3D,
    skin: [u32; 2],
}

impl meshopt::DecodePosition for SkinnedPackedVert {
    #[inline]
    fn decode_position(&self) -> [f32; 3] {
        self.v.pos
    }
}

/// Offline `meshopt` (vertex remap + post-transform cache + overdraw + vertex fetch) +
/// 28-byte `PackedVertex3D` quantization + `SurfaceBvh` builder.
fn optimize_and_quantize_surface(
    verts: &[Vertex3D],
    indices: &[u32],
    skin_weights: &[[u32; 2]],
) -> (
    Vec<PackedVertex3D>,
    Vec<[u32; 2]>,
    Vec<u32>,
    SurfaceBvh,
    [f32; 3],
    [f32; 3],
) {
    let packed_raw: Vec<PackedVertex3D> = verts.iter().map(PackedVertex3D::pack).collect();
    let has_skin = !skin_weights.is_empty() && skin_weights.len() == verts.len();

    let (opt_v, opt_skin, opt_idx): (Vec<PackedVertex3D>, Vec<[u32; 2]>, Vec<u32>) =
        if indices.len() >= 3 && indices.len() % 3 == 0 {
            if has_skin {
                let comb: Vec<SkinnedPackedVert> = packed_raw
                    .iter()
                    .zip(skin_weights.iter())
                    .map(|(&v, &skin)| SkinnedPackedVert { v, skin })
                    .collect();
                let (unique_v, remap) = meshopt::generate_vertex_remap(&comb, Some(indices));
                let mut oi = meshopt::remap_index_buffer(Some(indices), indices.len(), &remap);
                let mut ov = meshopt::remap_vertex_buffer(&comb, unique_v, &remap);
                meshopt::optimize_vertex_cache_in_place(&mut oi, ov.len());
                meshopt::optimize_overdraw_in_place_decoder(&mut oi, &ov, 1.05);
                meshopt::optimize_vertex_fetch_in_place(&mut oi, &mut ov);
                let pv = ov.iter().map(|s| s.v).collect();
                let ps = ov.iter().map(|s| s.skin).collect();
                (pv, ps, oi)
            } else {
                let (unique_v, remap) = meshopt::generate_vertex_remap(&packed_raw, Some(indices));
                let mut oi = meshopt::remap_index_buffer(Some(indices), indices.len(), &remap);
                let mut ov = meshopt::remap_vertex_buffer(&packed_raw, unique_v, &remap);
                meshopt::optimize_vertex_cache_in_place(&mut oi, ov.len());
                meshopt::optimize_overdraw_in_place_decoder(&mut oi, &ov, 1.05);
                meshopt::optimize_vertex_fetch_in_place(&mut oi, &mut ov);
                (ov, Vec::new(), oi)
            }
        } else {
            (
                packed_raw,
                if has_skin { skin_weights.to_vec() } else { Vec::new() },
                indices.to_vec(),
            )
        };

    let bvh_verts: Vec<Vertex3D> = opt_v
        .iter()
        .map(|pv| Vertex3D {
            pos: pv.pos,
            normal: [0.0, 1.0, 0.0],
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            color: [1.0; 4],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let bvh = SurfaceBvh::build(&bvh_verts, &opt_idx);
    let (aabb_min, aabb_max) = bvh.root_aabb().unwrap_or(([0.0; 3], [0.0; 3]));
    (opt_v, opt_skin, opt_idx, bvh, aabb_min, aabb_max)
}

#[allow(dead_code)]
fn cook_rmesh_bytes(rel_norm: &str, bytes: &[u8]) -> Option<Vec<u8>> {
    let mut parsed = parse_rmesh(bytes).ok()?;
    let parent_dir = Path::new(rel_norm)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut surf_hdrs = Vec::with_capacity(parsed.surfaces.len());
    let mut payload = Vec::new();
    let header_base = std::mem::size_of::<CookedRmeshHeader>()
        + parsed.surfaces.len() * std::mem::size_of::<CookedRmeshSurfHeader>();

    for rs in &mut parsed.surfaces {
        if rs.vertices.is_empty() || rs.indices.is_empty() {
            continue;
        }
        compute_surface_normals_and_tangents(&mut rs.vertices, &rs.indices);

        let (opt_v, _opt_skin, opt_idx, bvh, aabb_min, aabb_max) =
            optimize_and_quantize_surface(&rs.vertices, &rs.indices, &[]);

        let (tex0_flags, tex0_str) = if let Some((fl, ref name)) = rs.tex0 {
            let clean = name.replace('\\', "/");
            let rel = if clean.contains('/') {
                normalize_pak_path(&clean)
            } else if !parent_dir.is_empty() {
                normalize_pak_path(&format!("{parent_dir}/{clean}"))
            } else {
                normalize_pak_path(&clean)
            };
            (fl, rel)
        } else {
            (0, String::new())
        };

        let tex0_off = (header_base + payload.len()) as u32;
        payload.extend_from_slice(tex0_str.as_bytes());
        let tex0_len = tex0_str.len() as u32;

        align_vec(&mut payload, 4);
        let verts_off = (header_base + payload.len()) as u32;
        push_pod_slice(&mut payload, &opt_v);

        align_vec(&mut payload, 4);
        let indices_off = (header_base + payload.len()) as u32;
        let is_u16 = opt_v.len() <= u16::MAX as usize;
        if is_u16 {
            let idx16: Vec<u16> = opt_idx.iter().map(|&i| i as u16).collect();
            push_pod_slice(&mut payload, &idx16);
        } else {
            push_pod_slice(&mut payload, &opt_idx);
        }

        align_vec(&mut payload, 4);
        let bvh_nodes_off = (header_base + payload.len()) as u32;
        push_pod_slice(&mut payload, &bvh.nodes);

        align_vec(&mut payload, 4);
        let bvh_tris_off = (header_base + payload.len()) as u32;
        push_pod_slice(&mut payload, &bvh.tri_offsets);

        surf_hdrs.push(CookedRmeshSurfHeader {
            tex0_off,
            tex0_len,
            tex0_flags,
            is_alpha: u8::from(rs.is_alpha),
            is_u16: u8::from(is_u16),
            _pad: 0,
            vertex_count: opt_v.len() as u32,
            index_count: opt_idx.len() as u32,
            bvh_node_count: bvh.nodes.len() as u32,
            bvh_tri_count: bvh.tri_offsets.len() as u32,
            verts_off,
            indices_off,
            bvh_nodes_off,
            bvh_tris_off,
            aabb_min,
            aabb_max,
            _pad2: 0,
        });
    }

    let actual_header_base = std::mem::size_of::<CookedRmeshHeader>()
        + surf_hdrs.len() * std::mem::size_of::<CookedRmeshSurfHeader>();
    let delta = header_base as i64 - actual_header_base as i64;
    if delta != 0 {
        for sh in &mut surf_hdrs {
            sh.tex0_off = (sh.tex0_off as i64 - delta) as u32;
            sh.verts_off = (sh.verts_off as i64 - delta) as u32;
            sh.indices_off = (sh.indices_off as i64 - delta) as u32;
            sh.bvh_nodes_off = (sh.bvh_nodes_off as i64 - delta) as u32;
            sh.bvh_tris_off = (sh.bvh_tris_off as i64 - delta) as u32;
        }
    }

    let mut out = Vec::with_capacity(actual_header_base + payload.len());
    let hdr = CookedRmeshHeader {
        surface_count: surf_hdrs.len() as u32,
        flags: 0,
        _pad0: 0,
        _pad1: 0,
    };
    push_pod(&mut out, &hdr);
    push_pod_slice(&mut out, &surf_hdrs);
    out.extend_from_slice(&payload);
    Some(out)
}

// ---------------------------------------------------------------------------
// Offline `.b3d` Cooker (pre-meshopt + 28B PackedVertex3D + u16/u32 + BVH + Skeleton)
// ---------------------------------------------------------------------------

struct RawB3dSurf {
    node_idx: usize,
    brush_idx: i32,
    verts: Vec<Vertex3D>,
    indices: Vec<u32>,
}

struct RawB3dNode {
    parent_node: i32,
    name: String,
    pos: [f32; 3],
    scale: [f32; 3],
    rot: [f32; 4],
}

struct B3dCookCtx {
    nodes: Vec<RawB3dNode>,
    surfs: Vec<RawB3dSurf>,
    bones: Vec<BoneNode>,
    vert_influences: Vec<Vec<(u8, f32)>>,
    root_mesh_node: i32,
    anim_frames: f32,
    anim_fps: f32,
}

fn rd_u32_le(b: &[u8], p: &mut usize) -> u32 {
    if *p + 4 > b.len() {
        *p = b.len();
        return 0;
    }
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}

fn rd_f32_le(b: &[u8], p: &mut usize) -> f32 {
    f32::from_bits(rd_u32_le(b, p))
}

fn rd_cstr(b: &[u8], p: &mut usize) -> String {
    let start = *p;
    while *p < b.len() && b[*p] != 0 {
        *p += 1;
    }
    let s = String::from_utf8_lossy(&b[start..*p]).into_owned();
    if *p < b.len() {
        *p += 1;
    }
    s
}

fn cook_b3d_parse_node(
    buf: &[u8],
    parent_node: i32,
    parent_bone: Option<usize>,
    parent_bind_world: [f32; 16],
    ctx: &mut B3dCookCtx,
) {
    let mut p = 0usize;
    let node_name = rd_cstr(buf, &mut p);
    let pos = [
        rd_f32_le(buf, &mut p),
        rd_f32_le(buf, &mut p),
        rd_f32_le(buf, &mut p),
    ];
    let raw_scale = [
        rd_f32_le(buf, &mut p),
        rd_f32_le(buf, &mut p),
        rd_f32_le(buf, &mut p),
    ];
    let scale = if raw_scale[0].abs() > 1e-6 || raw_scale[1].abs() > 1e-6 || raw_scale[2].abs() > 1e-6 {
        raw_scale
    } else {
        [1.0, 1.0, 1.0]
    };
    let qw = rd_f32_le(buf, &mut p);
    let qx = rd_f32_le(buf, &mut p);
    let qy = rd_f32_le(buf, &mut p);
    let qz = rd_f32_le(buf, &mut p);
    let qlen = qw * qw + qx * qx + qy * qy + qz * qz;
    let rot = if qlen > 1e-6 {
        quat_norm([qw, qx, qy, qz])
    } else {
        QUAT_IDENTITY
    };

    let node_idx = ctx.nodes.len();
    ctx.nodes.push(RawB3dNode {
        parent_node,
        name: node_name,
        pos,
        scale,
        rot,
    });

    let bind_local = mat4_from_trs_quat(pos, rot, scale);
    let bind_world = mat4_mul(parent_bind_world, bind_local);
    let bone_idx = if ctx.bones.len() < 255 {
        let idx = ctx.bones.len();
        ctx.bones.push(BoneNode {
            parent: parent_bone,
            bind_pos: pos,
            bind_scale: scale,
            bind_rot: rot,
            inv_bind_world: mat4_inverse(bind_world),
            pos_keys: Vec::new(),
            scale_keys: Vec::new(),
            rot_keys: Vec::new(),
        });
        Some(idx)
    } else {
        None
    };

    while p + 8 <= buf.len() {
        let tag = &buf[p..p + 4];
        let sz = u32::from_le_bytes(buf[p + 4..p + 8].try_into().unwrap()) as usize;
        let end = (p + 8 + sz).min(buf.len());
        if tag == b"MESH" {
            let mut mp = p + 8;
            let mesh_brush_idx = rd_u32_le(buf, &mut mp) as i32;
            let mut verts: Vec<Vertex3D> = Vec::new();
            while mp + 8 <= end {
                let mtag = &buf[mp..mp + 4];
                let msz = u32::from_le_bytes(buf[mp + 4..mp + 8].try_into().unwrap()) as usize;
                let mend = (mp + 8 + msz).min(end);
                let mut sp = mp + 8;
                if mtag == b"VRTS" {
                    let flags = rd_u32_le(buf, &mut sp);
                    let tc_sets = rd_u32_le(buf, &mut sp) as usize;
                    let tc_size = rd_u32_le(buf, &mut sp) as usize;
                    while sp + 12 <= mend {
                        let px = rd_f32_le(buf, &mut sp);
                        let py = rd_f32_le(buf, &mut sp);
                        let pz = rd_f32_le(buf, &mut sp);
                        let normal = if (flags & 1) != 0 {
                            [
                                rd_f32_le(buf, &mut sp),
                                rd_f32_le(buf, &mut sp),
                                rd_f32_le(buf, &mut sp),
                            ]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let color = if (flags & 2) != 0 {
                            [
                                rd_f32_le(buf, &mut sp),
                                rd_f32_le(buf, &mut sp),
                                rd_f32_le(buf, &mut sp),
                                rd_f32_le(buf, &mut sp),
                            ]
                        } else {
                            [1.0; 4]
                        };
                        let mut uv0 = [0.0f32; 2];
                        let mut uv1 = [0.0f32; 2];
                        for s_i in 0..tc_sets {
                            let mut tc = [0.0f32; 4];
                            for c in 0..tc_size.min(4) {
                                tc[c] = rd_f32_le(buf, &mut sp);
                            }
                            if s_i == 0 {
                                uv0 = [tc[0], tc[1]];
                            } else if s_i == 1 {
                                uv1 = [tc[0], tc[1]];
                            }
                        }
                        verts.push(Vertex3D {
                            pos: [px, py, pz],
                            normal,
                            uv0,
                            uv1,
                            color,
                            tangent: [1.0, 0.0, 0.0, 1.0],
                        });
                    }
                    if ctx.vert_influences.is_empty() && !verts.is_empty() {
                        ctx.vert_influences = vec![Vec::new(); verts.len()];
                        ctx.root_mesh_node = node_idx as i32;
                    }
                } else if mtag == b"TRIS" {
                    let b_idx = rd_u32_le(buf, &mut sp) as i32;
                    let eff_idx = if b_idx >= 0 { b_idx } else { mesh_brush_idx };
                    let mut indices = Vec::new();
                    while sp + 12 <= mend {
                        let i0 = rd_u32_le(buf, &mut sp);
                        let i1 = rd_u32_le(buf, &mut sp);
                        let i2 = rd_u32_le(buf, &mut sp);
                        if (i0 as usize) < verts.len()
                            && (i1 as usize) < verts.len()
                            && (i2 as usize) < verts.len()
                        {
                            indices.extend_from_slice(&[i0, i1, i2]);
                        }
                    }
                    if !indices.is_empty() {
                        let mut surf_verts = verts.clone();
                        compute_surface_tangents_only(&mut surf_verts, &indices);
                        ctx.surfs.push(RawB3dSurf {
                            node_idx,
                            brush_idx: eff_idx,
                            verts: surf_verts,
                            indices,
                        });
                    }
                }
                mp = mend;
            }
        } else if tag == b"ANIM" {
            let mut ap = p + 8;
            if ap + 12 <= end {
                let _flags = rd_u32_le(buf, &mut ap);
                let frames = rd_u32_le(buf, &mut ap);
                let fps = rd_f32_le(buf, &mut ap);
                ctx.anim_frames = frames as f32;
                if fps > 0.0 {
                    ctx.anim_fps = fps;
                }
            }
        } else if tag == b"BONE" {
            if let Some(bi) = bone_idx {
                let mut bp = p + 8;
                while bp + 8 <= end {
                    let vid = rd_u32_le(buf, &mut bp) as usize;
                    let wt = rd_f32_le(buf, &mut bp);
                    if vid < ctx.vert_influences.len() && wt > 1e-5 {
                        ctx.vert_influences[vid].push((bi as u8, wt));
                    }
                }
            }
        } else if tag == b"KEYS" {
            if let Some(bi) = bone_idx {
                let mut kp = p + 8;
                if kp + 4 <= end {
                    let flags = rd_u32_le(buf, &mut kp);
                    let stride = 4
                        + if (flags & 1) != 0 { 12 } else { 0 }
                        + if (flags & 2) != 0 { 12 } else { 0 }
                        + if (flags & 4) != 0 { 16 } else { 0 };
                    if stride > 4 {
                        let bone = &mut ctx.bones[bi];
                        while kp + stride <= end {
                            let frame = rd_u32_le(buf, &mut kp) as f32;
                            if (flags & 1) != 0 {
                                bone.pos_keys.push((
                                    frame,
                                    [
                                        rd_f32_le(buf, &mut kp),
                                        rd_f32_le(buf, &mut kp),
                                        rd_f32_le(buf, &mut kp),
                                    ],
                                ));
                            }
                            if (flags & 2) != 0 {
                                bone.scale_keys.push((
                                    frame,
                                    [
                                        rd_f32_le(buf, &mut kp),
                                        rd_f32_le(buf, &mut kp),
                                        rd_f32_le(buf, &mut kp),
                                    ],
                                ));
                            }
                            if (flags & 4) != 0 {
                                let r = quat_norm([
                                    rd_f32_le(buf, &mut kp),
                                    rd_f32_le(buf, &mut kp),
                                    rd_f32_le(buf, &mut kp),
                                    rd_f32_le(buf, &mut kp),
                                ]);
                                bone.rot_keys.push((frame, r));
                            }
                        }
                    }
                }
            }
        } else if tag == b"NODE" {
            cook_b3d_parse_node(&buf[p + 8..end], node_idx as i32, bone_idx, bind_world, ctx);
        }
        p = end;
    }
}

fn cook_b3d_bytes(game_dir: &Path, full_path: &Path, bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 12 || &bytes[0..4] != b"BB3D" {
        return None;
    }
    let dir = full_path.parent().unwrap_or(game_dir);
    let mut raw_texs: Vec<(String, i32)> = Vec::new();
    let mut brushes: Vec<CookedB3dBrush> = Vec::new();
    let mut ctx = B3dCookCtx {
        nodes: Vec::new(),
        surfs: Vec::new(),
        bones: Vec::new(),
        vert_influences: Vec::new(),
        root_mesh_node: 0,
        anim_frames: 0.0,
        anim_fps: 30.0,
    };

    let mut cur = 12usize;
    while cur + 8 <= bytes.len() {
        let tag = &bytes[cur..cur + 4];
        let sz = u32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap()) as usize;
        let end = (cur + 8 + sz).min(bytes.len());
        let mut p = cur + 8;
        match tag {
            b"TEXS" => {
                while p < end {
                    let name = rd_cstr(bytes, &mut p);
                    let flags = rd_u32_le(bytes, &mut p) as i32;
                    let _blend = rd_u32_le(bytes, &mut p);
                    for _ in 0..5 {
                        let _ = rd_f32_le(bytes, &mut p);
                    }
                    let clean_name = name.replace('\\', "/").replace('|', "/");
                    let rel = {
                        let p_dir = resolve_game_path(dir, &clean_name);
                        if p_dir.exists() {
                            p_dir
                                .strip_prefix(game_dir)
                                .map(|r| r.to_string_lossy().into_owned())
                                .unwrap_or_else(|_| clean_name.clone())
                        } else {
                            let p_root = resolve_game_path(game_dir, &clean_name);
                            if p_root.exists() {
                                clean_name.clone()
                            } else if let Some(base) =
                                Path::new(&clean_name).file_name().and_then(|f| f.to_str())
                            {
                                let mut found = format!("GFX/Map/Textures/{base}");
                                for cand_dir in [
                                    "GFX/Map/Textures",
                                    "GFX/Items",
                                    "GFX/Items/HUD Textures",
                                    "GFX/Map/Props",
                                    "GFX/NPCs",
                                ] {
                                    let cand = format!("{cand_dir}/{base}");
                                    if resolve_game_path(game_dir, &cand).exists() {
                                        found = cand;
                                        break;
                                    }
                                }
                                found
                            } else {
                                clean_name.clone()
                            }
                        }
                    };
                    raw_texs.push((normalize_pak_path(&rel), flags));
                }
            }
            b"BRUS" => {
                let n_texs = rd_u32_le(bytes, &mut p) as usize;
                while p < end {
                    let _name = rd_cstr(bytes, &mut p);
                    let r = rd_f32_le(bytes, &mut p);
                    let g = rd_f32_le(bytes, &mut p);
                    let b = rd_f32_le(bytes, &mut p);
                    let a = rd_f32_le(bytes, &mut p);
                    let shine = rd_f32_le(bytes, &mut p);
                    let _blend = rd_u32_le(bytes, &mut p);
                    let fx = rd_u32_le(bytes, &mut p);
                    let mut textures = [-1i32; 8];
                    for slot in 0..n_texs {
                        let tid = rd_u32_le(bytes, &mut p) as i32;
                        if slot < 8 {
                            textures[slot] = tid;
                        }
                    }
                    brushes.push(CookedB3dBrush {
                        color: [r, g, b, a],
                        shininess: shine,
                        fx,
                        textures,
                    });
                }
            }
            b"NODE" => {
                cook_b3d_parse_node(&bytes[cur + 8..end], -1, None, mat4_identity(), &mut ctx);
            }
            _ => {}
        }
        cur = end;
    }

    if ctx.nodes.is_empty() {
        return None;
    }

    // Pack bone influences if skeletal
    let has_skel = !ctx.bones.is_empty()
        && !ctx.vert_influences.is_empty()
        && ctx.vert_influences.iter().any(|v| !v.is_empty());
    let packed_weights: Vec<[u32; 2]> = if has_skel {
        for bone in &mut ctx.bones {
            bone.pos_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
            bone.scale_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
            bone.rot_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        ctx.vert_influences
            .iter()
            .map(|infs| {
                let mut sorted = infs.clone();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut bidx = [0u8; 4];
                let mut wts = [0.0f32; 4];
                let mut sum = 0.0f32;
                for (k, &(bi, w)) in sorted.iter().take(4).enumerate() {
                    bidx[k] = bi;
                    wts[k] = w.max(0.0);
                    sum += wts[k];
                }
                let mut wb = [0u8; 4];
                if sum > 1e-6 {
                    for k in 0..4 {
                        wb[k] = ((wts[k] / sum) * 255.0).round().clamp(0.0, 255.0) as u8;
                    }
                }
                [u32::from_le_bytes(bidx), u32::from_le_bytes(wb)]
            })
            .collect()
    } else {
        Vec::new()
    };

    // Group surfaces by node_idx so each node has a contiguous [first_surf .. first_surf + surf_count)
    let mut ordered_surfs: Vec<RawB3dSurf> = Vec::with_capacity(ctx.surfs.len());
    let mut node_surf_ranges: Vec<(u32, u32)> = vec![(0, 0); ctx.nodes.len()];
    let mut by_node: Vec<Vec<RawB3dSurf>> = (0..ctx.nodes.len()).map(|_| Vec::new()).collect();
    for s in ctx.surfs {
        by_node[s.node_idx].push(s);
    }
    for (ni, list) in by_node.into_iter().enumerate() {
        let first = ordered_surfs.len() as u32;
        let cnt = list.len() as u32;
        node_surf_ranges[ni] = (first, cnt);
        ordered_surfs.extend(list);
    }

    let bone_count = if has_skel { ctx.bones.len() } else { 0 };

    // Compute fixed table layout offsets up front!
    let mut table_cursor = std::mem::size_of::<CookedB3dHeader>();
    let tex_off = table_cursor as u32;
    table_cursor += raw_texs.len() * std::mem::size_of::<CookedB3dTex>();
    let brush_off = table_cursor as u32;
    table_cursor += brushes.len() * std::mem::size_of::<CookedB3dBrush>();
    let node_off = table_cursor as u32;
    table_cursor += ctx.nodes.len() * std::mem::size_of::<CookedB3dNode>();
    let surf_off = table_cursor as u32;
    table_cursor += ordered_surfs.len() * std::mem::size_of::<CookedB3dSurfHeader>();
    let bone_off = table_cursor as u32;
    table_cursor += bone_count * std::mem::size_of::<CookedB3dBoneHeader>();
    let payload_base = (table_cursor + 3) & !3;

    let mut payload = Vec::new();

    // 1. Textures (paths)
    let mut cooked_texs = Vec::with_capacity(raw_texs.len());
    for (path, flags) in &raw_texs {
        let path_off = (payload_base + payload.len()) as u32;
        payload.extend_from_slice(path.as_bytes());
        cooked_texs.push(CookedB3dTex {
            path_off,
            path_len: path.len() as u32,
            flags: *flags,
        });
    }

    // 2. Nodes (names)
    let mut cooked_nodes = Vec::with_capacity(ctx.nodes.len());
    for (ni, n) in ctx.nodes.iter().enumerate() {
        let name_off = (payload_base + payload.len()) as u32;
        payload.extend_from_slice(n.name.as_bytes());
        let (first_surf, surf_count) = node_surf_ranges[ni];
        cooked_nodes.push(CookedB3dNode {
            parent_node: n.parent_node,
            name_off,
            name_len: n.name.len() as u32,
            pos: n.pos,
            scale: n.scale,
            rot: n.rot,
            first_surf,
            surf_count,
        });
    }

    // 3. Surfaces (pre-meshopt + 28B PackedVertex3D + skin weights + u16/u32 indices + pre-built BVH!)
    let mut cooked_surfs = Vec::with_capacity(ordered_surfs.len());
    for s in &ordered_surfs {
        let surf_skin: &[[u32; 2]] = if has_skel
            && s.node_idx as i32 == ctx.root_mesh_node
            && s.verts.len() == packed_weights.len()
        {
            &packed_weights
        } else {
            &[]
        };
        let (opt_v, opt_skin, opt_idx, bvh, aabb_min, aabb_max) =
            optimize_and_quantize_surface(&s.verts, &s.indices, surf_skin);

        align_vec(&mut payload, 4);
        let verts_off = (payload_base + payload.len()) as u32;
        push_pod_slice(&mut payload, &opt_v);

        let has_skin_u8 = u8::from(!opt_skin.is_empty());
        let skin_off = if !opt_skin.is_empty() {
            align_vec(&mut payload, 4);
            let o = (payload_base + payload.len()) as u32;
            push_pod_slice(&mut payload, &opt_skin);
            o
        } else {
            0
        };

        align_vec(&mut payload, 4);
        let indices_off = (payload_base + payload.len()) as u32;
        let is_u16 = opt_v.len() <= u16::MAX as usize;
        if is_u16 {
            let idx16: Vec<u16> = opt_idx.iter().map(|&i| i as u16).collect();
            push_pod_slice(&mut payload, &idx16);
        } else {
            push_pod_slice(&mut payload, &opt_idx);
        }

        align_vec(&mut payload, 4);
        let bvh_nodes_off = (payload_base + payload.len()) as u32;
        push_pod_slice(&mut payload, &bvh.nodes);

        align_vec(&mut payload, 4);
        let bvh_tris_off = (payload_base + payload.len()) as u32;
        push_pod_slice(&mut payload, &bvh.tri_offsets);

        cooked_surfs.push(CookedB3dSurfHeader {
            brush_idx: s.brush_idx,
            is_u16: u8::from(is_u16),
            has_skin: has_skin_u8,
            _pad: [0; 2],
            vertex_count: opt_v.len() as u32,
            index_count: opt_idx.len() as u32,
            bvh_node_count: bvh.nodes.len() as u32,
            bvh_tri_count: bvh.tri_offsets.len() as u32,
            verts_off,
            skin_off,
            indices_off,
            bvh_nodes_off,
            bvh_tris_off,
            aabb_min,
            aabb_max,
        });
    }

    // 4. Bones + keyframes
    let mut cooked_bones = Vec::with_capacity(bone_count);
    if has_skel {
        for bone in &ctx.bones {
            align_vec(&mut payload, 4);
            let pos_keys_off = (payload_base + payload.len()) as u32;
            for &(f, v) in &bone.pos_keys {
                push_pod(&mut payload, &[f, v[0], v[1], v[2]]);
            }
            align_vec(&mut payload, 4);
            let scale_keys_off = (payload_base + payload.len()) as u32;
            for &(f, v) in &bone.scale_keys {
                push_pod(&mut payload, &[f, v[0], v[1], v[2]]);
            }
            align_vec(&mut payload, 4);
            let rot_keys_off = (payload_base + payload.len()) as u32;
            for &(f, r) in &bone.rot_keys {
                push_pod(&mut payload, &[f, r[0], r[1], r[2], r[3]]);
            }
            cooked_bones.push(CookedB3dBoneHeader {
                parent_bone: bone.parent.map_or(-1, |i| i as i32),
                bind_pos: bone.bind_pos,
                bind_scale: bone.bind_scale,
                bind_rot: bone.bind_rot,
                inv_bind_world: bone.inv_bind_world,
                pos_keys_off,
                pos_keys_count: bone.pos_keys.len() as u32,
                scale_keys_off,
                scale_keys_count: bone.scale_keys.len() as u32,
                rot_keys_off,
                rot_keys_count: bone.rot_keys.len() as u32,
            });
        }
    }

    let hdr = CookedB3dHeader {
        tex_count: cooked_texs.len() as u32,
        brush_count: brushes.len() as u32,
        node_count: cooked_nodes.len() as u32,
        surf_count: cooked_surfs.len() as u32,
        bone_count: cooked_bones.len() as u32,
        root_mesh_node: ctx.root_mesh_node,
        anim_frames: ctx.anim_frames,
        anim_fps: ctx.anim_fps,
        tex_off,
        brush_off,
        node_off,
        surf_off,
        bone_off,
        _pad0: 0,
    };

    let mut out = Vec::with_capacity(payload_base + payload.len());
    push_pod(&mut out, &hdr);
    push_pod_slice(&mut out, &cooked_texs);
    push_pod_slice(&mut out, &brushes);
    push_pod_slice(&mut out, &cooked_nodes);
    push_pod_slice(&mut out, &cooked_surfs);
    push_pod_slice(&mut out, &cooked_bones);
    align_vec(&mut out, 4);
    debug_assert_eq!(out.len(), payload_base);
    out.extend_from_slice(&payload);
    Some(out)
}

fn should_skip_pack_dir(dir_name: &str) -> bool {
    matches!(
        dir_name.to_ascii_lowercase().as_str(),
        "save" | "saves" | "screenshots" | "screenshot" | "map creator" | ".git" | ".cache"
    )
}

fn should_skip_pack_file(norm_rel: &str, file_name: &str) -> bool {
    let low = file_name.to_ascii_lowercase();
    if low.starts_with('.') {
        return true;
    }
    let ext = Path::new(&low)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    matches!(
        ext,
        "exe" | "dll" | "so" | "dylib" | "pdb" | "lib" | "log" | "dmp" | "uerpak" | "cb" | "sav"
    ) || norm_rel.starts_with("saves/")
        || norm_rel.starts_with("save/")
        || norm_rel.starts_with("screenshots/")
        || norm_rel.starts_with("map creator/")
}

fn collect_files_recursive(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let fname = ent.file_name();
        let fname_s = fname.to_string_lossy();
        if p.is_dir() {
            if dir == root && should_skip_pack_dir(&fname_s) {
                continue;
            }
            collect_files_recursive(root, &p, out);
        } else if p.is_file()
            && let Ok(rel) = p.strip_prefix(root)
        {
            let norm = normalize_pak_path(&rel.to_string_lossy());
            if should_skip_pack_file(&norm, &fname_s) {
                continue;
            }
            out.push((norm, p));
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PackOptions {
    pub codec: PakCodec,
    pub level: i32,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            codec: PakCodec::Zxc,
            level: 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackStats {
    pub total_entries: usize,
    pub cooked_textures: usize,
    pub cooked_rmeshes: usize,
    pub cooked_b3ds: usize,
    pub raw_files: usize,
    pub has_module: bool,
    pub codec: PakCodec,
    pub uncompressed_bytes: u64,
    pub output_bytes: u64,
    pub elapsed_secs: f64,
}

fn maybe_compress(raw: Vec<u8>, opts: PackOptions) -> (u8, u64, Vec<u8>) {
    let raw_len = raw.len() as u64;
    if opts.codec == PakCodec::None || raw.len() < 64 {
        return (PakCodec::None as u8, raw_len, raw);
    }
    match uer_pak_codec::compress(opts.codec, &raw, Some(opts.level)) {
        Ok(comp) if comp.len() < raw.len() => (opts.codec as u8, raw_len, comp),
        _ => (PakCodec::None as u8, raw_len, raw),
    }
}

/// Multi-threaded AAA asset cooker: walks `game_dir`, pre-compresses textures to BC1/BC5/BC7
/// mipchains, pre-optimizes `.rmesh` rooms & `.b3d` meshes/NPCs with `meshopt` + 28B
/// `PackedVertex3D` + `SurfaceBvh`, applies optional statically-linked per-entry compression
/// (`none` / `zxc` / `lz4` / `zstd`), and emits a single `.uerpak` v2 container.
pub fn pack_game_dir(
    game_dir: &Path,
    out_path: &Path,
    module_1111: Option<&Path>,
    opts: PackOptions,
) -> Result<PackStats, String> {
    let t0 = std::time::Instant::now();
    let mut files = Vec::new();
    collect_files_recursive(game_dir, game_dir, &mut files);
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_sz = files.len().div_ceil(cpus).max(1);

    // Parallel cooking + compression across all CPU cores!
    // Tuple: (norm_path, kind, entry_codec, raw_len, stored_bytes)
    let mut cooked_all: Vec<(String, u8, u8, u64, Vec<u8>)> = Vec::with_capacity(files.len() + 1);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in files.chunks(chunk_sz) {
            handles.push(scope.spawn(move || -> Vec<(String, u8, u8, u64, Vec<u8>)> {
                let mut local = Vec::with_capacity(chunk.len());
                for (norm, full) in chunk {
                    let is_tex_ext = norm.ends_with(".png")
                        || norm.ends_with(".jpg")
                        || norm.ends_with(".jpeg")
                        || norm.ends_with(".bmp")
                        || norm.ends_with(".tga");
                    if is_tex_ext && norm.starts_with("gfx/") && !norm.starts_with("gfx/shaders/") {
                        if let Some(blob) = cook_texture_bytes(norm, full) {
                            let (c, rlen, stored) = maybe_compress(blob, opts);
                            local.push((norm.clone(), KIND_COOKED_TEXTURE, c, rlen, stored));
                            continue;
                        }
                    }
                    // Note: `.rmesh` files are read directly by SCP:CB UER's Blitz3D `LoadRMesh()`
                    // via `ReadFile` (which parses surfaces, lightmaps, collision meshes, trigger
                    // boxes, waypoints, and point entities), so keep them as `KIND_RAW_FILE`!
                    if norm.ends_with(".b3d")
                        && let Ok(raw) = fs::read(full)
                        && let Some(blob) = cook_b3d_bytes(game_dir, full, &raw)
                    {
                        let (c, rlen, stored) = maybe_compress(blob, opts);
                        local.push((norm.clone(), KIND_COOKED_B3D, c, rlen, stored));
                        continue;
                    }
                    if let Ok(raw) = fs::read(full) {
                        let (c, rlen, stored) = maybe_compress(raw, opts);
                        local.push((norm.clone(), KIND_RAW_FILE, c, rlen, stored));
                    }
                }
                local
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                cooked_all.extend(part);
            }
        }
    });

    let mut module_entry_idx = u32::MAX;
    if let Some(mpath) = module_1111 {
        let mbytes = fs::read(mpath)
            .map_err(|e| format!("read 1111 module '{}': {e}", mpath.display()))?;
        let (c, rlen, stored) = maybe_compress(mbytes, opts);
        module_entry_idx = cooked_all.len() as u32;
        cooked_all.push(("__module_1111".to_owned(), KIND_MODULE_1111, c, rlen, stored));
    }

    let mut f = File::create(out_path)
        .map_err(|e| format!("create pak '{}': {e}", out_path.display()))?;
    let mut cursor = std::mem::size_of::<PakHeader>() as u64;
    let zero_hdr = [0u8; 64];
    f.write_all(&zero_hdr)
        .map_err(|e| format!("write hdr: {e}"))?;

    let mut toc = Vec::with_capacity(cooked_all.len());
    let mut str_pool = Vec::new();
    let mut cooked_textures = 0usize;
    let mut cooked_rmeshes = 0usize;
    let mut cooked_b3ds = 0usize;
    let mut raw_files = 0usize;
    let mut uncompressed_bytes = 0u64;
    let pad_zeros = [0u8; 64];

    for (norm, kind, entry_codec, raw_len, stored) in &cooked_all {
        // Uncompressed entries stay 64B-aligned for direct zero-copy mmap casts;
        // compressed entries align to 8B to minimize file padding overhead.
        let align = if *entry_codec == PakCodec::None as u8 { 64 } else { 8 };
        let rem = (cursor as usize) % align;
        if rem != 0 {
            let p = align - rem;
            f.write_all(&pad_zeros[..p])
                .map_err(|e| format!("write pad: {e}"))?;
            cursor += p as u64;
        }
        let data_off = cursor;
        f.write_all(stored)
            .map_err(|e| format!("write blob: {e}"))?;
        cursor += stored.len() as u64;
        uncompressed_bytes += *raw_len;

        let name_off = str_pool.len() as u32;
        str_pool.extend_from_slice(norm.as_bytes());
        match *kind {
            KIND_COOKED_TEXTURE => cooked_textures += 1,
            KIND_COOKED_RMESH => cooked_rmeshes += 1,
            KIND_COOKED_B3D => cooked_b3ds += 1,
            KIND_RAW_FILE => raw_files += 1,
            _ => {}
        }
        toc.push(PakTocEntry {
            path_hash: fnv1a_64(norm.as_bytes()),
            kind: *kind,
            codec: *entry_codec,
            name_len: norm.len() as u16,
            name_off,
            data_off,
            data_size: stored.len() as u64,
            raw_size: *raw_len,
        });
    }

    let bucket_count = (toc.len().max(1) * 2).next_power_of_two();
    let mut hash_table = vec![EMPTY_BUCKET; bucket_count];
    let mask = bucket_count - 1;
    for (idx, e) in toc.iter().enumerate() {
        let mut slot = (e.path_hash as usize) & mask;
        while hash_table[slot] != EMPTY_BUCKET {
            slot = (slot + 1) & mask;
        }
        hash_table[slot] = idx as u32;
    }

    // Write TOC (64B aligned)
    let rem = (cursor as usize) % 64;
    if rem != 0 {
        let p = 64 - rem;
        f.write_all(&pad_zeros[..p])
            .map_err(|e| format!("write pad: {e}"))?;
        cursor += p as u64;
    }
    let toc_offset = cursor;
    let toc_bytes = unsafe {
        std::slice::from_raw_parts(
            toc.as_ptr().cast::<u8>(),
            std::mem::size_of_val(toc.as_slice()),
        )
    };
    f.write_all(toc_bytes)
        .map_err(|e| format!("write toc: {e}"))?;
    cursor += toc_bytes.len() as u64;

    // Write hash table (64B aligned)
    let rem = (cursor as usize) % 64;
    if rem != 0 {
        let p = 64 - rem;
        f.write_all(&pad_zeros[..p])
            .map_err(|e| format!("write pad: {e}"))?;
        cursor += p as u64;
    }
    let hash_table_offset = cursor;
    let ht_bytes = unsafe {
        std::slice::from_raw_parts(
            hash_table.as_ptr().cast::<u8>(),
            std::mem::size_of_val(hash_table.as_slice()),
        )
    };
    f.write_all(ht_bytes)
        .map_err(|e| format!("write ht: {e}"))?;
    cursor += ht_bytes.len() as u64;

    // Write string pool
    let string_pool_offset = cursor;
    f.write_all(&str_pool)
        .map_err(|e| format!("write str_pool: {e}"))?;
    cursor += str_pool.len() as u64;

    use std::io::{Seek, SeekFrom};
    let hdr = PakHeader {
        magic: PAK_MAGIC,
        version: PAK_VERSION,
        flags: opts.codec as u32,
        entry_count: toc.len() as u32,
        hash_bucket_count: bucket_count as u32,
        toc_offset,
        hash_table_offset,
        string_pool_offset,
        string_pool_size: str_pool.len() as u64,
        module_entry_idx,
        _pad: 0,
    };
    f.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek 0: {e}"))?;
    let hdr_bytes = unsafe {
        std::slice::from_raw_parts(
            (&hdr as *const PakHeader).cast::<u8>(),
            std::mem::size_of::<PakHeader>(),
        )
    };
    f.write_all(hdr_bytes)
        .map_err(|e| format!("write final hdr: {e}"))?;
    f.flush().map_err(|e| format!("flush pak: {e}"))?;

    Ok(PackStats {
        total_entries: toc.len(),
        cooked_textures,
        cooked_rmeshes,
        cooked_b3ds,
        raw_files,
        has_module: module_entry_idx != u32::MAX,
        codec: opts.codec,
        uncompressed_bytes,
        output_bytes: cursor,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_mmap_roundtrip_all_codecs() {
        let dir = std::env::temp_dir().join("uerdecomp_pak_unit_test_v2");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("GFX/Map/Textures")).unwrap();
        let img = image::RgbaImage::from_pixel(32, 32, image::Rgba([40, 80, 120, 255]));
        img.save_with_format(
            dir.join("GFX/Map/Textures/Door01.jpg"),
            image::ImageFormat::Png,
        )
        .unwrap();
        fs::create_dir_all(dir.join("Saves/1")).unwrap();
        fs::write(dir.join("Saves/1/save.cb"), b"user save data").unwrap();
        fs::create_dir_all(dir.join("Screenshots")).unwrap();
        fs::write(dir.join("Screenshots/s.png"), b"png").unwrap();
        fs::write(dir.join("fmod.dll"), b"MZ").unwrap();
        fs::write(
            dir.join("options.ini"),
            b"[options]\nwidth=1920\nheight=1080\naa=smaa-cs\n".repeat(16),
        )
        .unwrap();
        for codec in [PakCodec::None, PakCodec::Lz4, PakCodec::Zstd, PakCodec::Zxc] {
            let pak_path = dir.join(format!("test_{}.uerpak", codec.label()));
            let stats = pack_game_dir(
                &dir,
                &pak_path,
                None,
                PackOptions { codec, level: 3 },
            )
            .expect("pack_game_dir");
            assert_eq!(stats.cooked_textures, 1);
            assert!(stats.raw_files >= 1);

            let arc = PakArchive::open(&pak_path).expect("open pak");
            let tex = arc
                .get_cooked_texture("GFX\\Map\\Textures\\Door01.jpg")
                .expect("lookup cooked Door01.jpg");
            assert_eq!(tex.header.width, 32);
            assert_eq!(tex.header.height, 32);
            assert!(tex.mips().len() >= 4);
            assert_eq!(tex.bc_format(), Some(BcFormat::Bc7));
            assert_eq!(tex.cpu_rgba().len(), 32 * 32 * 4);

            let ini = arc.get_raw("options.ini").expect("lookup options.ini");
            assert_eq!(
                ini.as_ref(),
                b"[options]\nwidth=1920\nheight=1080\naa=smaa-cs\n"
                    .repeat(16)
                    .as_slice()
            );
            assert!(arc.get_raw("Saves/1/save.cb").is_none());
            assert!(arc.get_raw("Screenshots/s.png").is_none());
            assert!(arc.get_raw("fmod.dll").is_none());
            let _ = fs::remove_file(&pak_path);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

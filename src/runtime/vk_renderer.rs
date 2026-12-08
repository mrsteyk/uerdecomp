//! Modern Vulkan 1.4 renderer using:
//! - `VK_EXT_descriptor_heap` (Resource + Sampler descriptor heaps, zero descriptor sets / pipeline layouts)
//! - `VK_KHR_shader_untyped_pointers` + `VK_KHR_buffer_device_address` + `scalarBlockLayout`
//! - Per-frame GPU scratch ring buffer: push data (`vkCmdPushDataEXT`) carries ONLY a `u64` GPU pointer
//! - Full Deferred MRT G-Buffer (Albedo+Metallic, Normal+Roughness, Emissive+Ambient, Depth) + PBR Shade Pass
//! - Dynamic rendering (`vkCmdBeginRendering`) + Synchronization2
//! - Runtime BC1/BC5/BC7 compressed texture uploads via `bcn`
//! - True headless offscreen rendering + PNG screenshot dump AND optional windowed swapchain presentation

use std::ffi::{CStr, c_void};
use std::path::Path;

use ash::vk;

use crate::runtime::bcn::{BcFormat, compress_rgba_with_mips};
use crate::runtime::input::InputState;
use crate::runtime::vk_heap::{
    BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT, BindHeapInfoEXT, DescriptorHeapFn,
    DeviceAddressRangeEXT, HostAddressRangeConstEXT, HostAddressRangeEXT, ImageDescriptorInfoEXT,
    PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT, PhysicalDeviceDescriptorHeapFeaturesEXT,
    PhysicalDeviceDescriptorHeapPropertiesEXT, PhysicalDeviceShaderUntypedPointersFeaturesKHR,
    PushDataInfoEXT, ResourceDescriptorDataEXT, ResourceDescriptorInfoEXT,
    STRUCTURE_TYPE_BIND_HEAP_INFO_EXT, STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
    STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
    VK_EXT_DESCRIPTOR_HEAP_NAME, VK_KHR_SHADER_UNTYPED_POINTERS_NAME,
};
use crate::runtime::vk_window::{SwapchainPresenter, WindowHandleHolder};

const SPRITE2D_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sprite2d.spv"));
const DEFERRED_GBUFFER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deferred_gbuffer.spv"));
const DEFERRED_INPUT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deferred_input.spv"));
const DEFERRED_SHADE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deferred_shade.spv"));
const FORWARD_PLUS_DEPTH_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/forward_plus_depth.spv"));
const FORWARD_PLUS_DEPTH_NORMAL_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/forward_plus_depth_normal.spv"));
const FORWARD_PLUS_CULL_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/forward_plus_cull.spv"));
const FORWARD_PLUS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/forward_plus.spv"));
const SSAO_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ssao.spv"));
const SSAO_BLUR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ssao_blur.spv"));
const BLOOM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bloom.spv"));
const HDR_TONEMAP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hdr_tonemap.spv"));

/// Primary 3D rendering path: Deferred MRT or Forward+ (with native hardware MSAA 1x/4x/8x).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderPath {
    #[default]
    Deferred,
    ForwardPlus,
}

impl RenderPath {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "deferred" | "def" => Ok(Self::Deferred),
            "forward+" | "forwardplus" | "forward-plus" | "f+" | "fplus" => Ok(Self::ForwardPlus),
            other => Err(format!(
                "unknown renderer '{other}' (expected: deferred, forward+)"
            )),
        }
    }

    pub fn from_env() -> Self {
        std::env::var("UER_RENDERER")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
            .unwrap_or(Self::Deferred)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Deferred => "deferred",
            Self::ForwardPlus => "forward+",
        }
    }
}

pub fn parse_msaa_samples(s: &str) -> Result<u32, String> {
    let t = s.trim().to_ascii_lowercase();
    let stripped = t.strip_suffix('x').unwrap_or(&t);
    match stripped {
        "off" | "none" | "0" | "1" => Ok(1),
        "4" => Ok(4),
        "8" => Ok(8),
        other => Err(format!(
            "unsupported --msaa '{other}' (expected: 1/off, 4, or 8)"
        )),
    }
}

pub fn msaa_samples_from_env() -> u32 {
    std::env::var("UER_MSAA")
        .ok()
        .and_then(|v| parse_msaa_samples(&v).ok())
        .unwrap_or(1)
}

/// Screen-space ambient occlusion mode (works in both Deferred and Forward+, including MSAA 4x/8x).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SsaoMode {
    /// Disabled (zero SSAO cost).
    Off,
    /// Write octahedral packed normals during Forward+ depth prepass (or G-Buffer in Deferred).
    #[default]
    Prepass,
    /// Depth-only prepass; reconstruct edge-preserving normals directly from Reversed-Z depth.
    Depth,
}

impl SsaoMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" | "false" => Ok(Self::Off),
            "prepass" | "normal" | "normals" | "on" | "1" | "true" => Ok(Self::Prepass),
            "depth" | "reconstruct" | "depth-only" => Ok(Self::Depth),
            other => Err(format!(
                "unknown --ssao mode '{other}' (expected: off, prepass, depth)"
            )),
        }
    }

    pub fn from_env() -> Self {
        std::env::var("UER_SSAO")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
            .unwrap_or(Self::Prepass)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Prepass => "prepass",
            Self::Depth => "depth",
        }
    }
}
/// Rendering tone mapping / HDR mode.
/// Default is `Uer` (faithful SCP:CB UER look); HDR modes are gated behind `--hdr` / `--tonemap` / `UER_HDR` / `UER_TONEMAP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TonemapMode {
    /// Faithful UER SDR look (Shade.fx + Fog.fx + ColorCorrection.fx).
    #[default]
    Uer,
    /// HDR R16G16B16A16_SFLOAT + Bloom + AgX tonemapping.
    Agx,
    /// HDR R16G16B16A16_SFLOAT + Bloom + ACES Filmic tonemapping.
    Aces,
    /// HDR R16G16B16A16_SFLOAT + Bloom + Khronos PBR Neutral tonemapping.
    PbrNeutral,
    /// HDR R16G16B16A16_SFLOAT + Bloom + Extended Reinhard luminance tonemapping.
    Reinhard,
}

impl TonemapMode {
    pub fn is_hdr(self) -> bool {
        self != Self::Uer
    }

    pub fn shader_mode(self) -> u32 {
        match self {
            Self::Uer => 0,
            Self::Agx => 1,
            Self::Aces => 2,
            Self::PbrNeutral => 3,
            Self::Reinhard => 4,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "uer" | "sdr" | "none" | "off" => Ok(Self::Uer),
            "agx" => Ok(Self::Agx),
            "aces" | "aces-filmic" | "filmic" => Ok(Self::Aces),
            "pbr-neutral" | "pbr_neutral" | "neutral" | "khronos" => Ok(Self::PbrNeutral),
            "reinhard" => Ok(Self::Reinhard),
            other => Err(format!(
                "unknown tonemap mode '{other}' (expected: uer, agx, aces, pbr-neutral, reinhard)"
            )),
        }
    }

    pub fn from_env() -> Self {
        if let Ok(tm) = std::env::var("UER_TONEMAP")
            && let Ok(parsed) = Self::parse(&tm)
        {
            return parsed;
        }
        if let Ok(hdr) = std::env::var("UER_HDR") {
            let v = hdr.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "1" | "true" | "on" | "yes") {
                return Self::Agx;
            }
        }
        Self::Uer
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Uer => "uer",
            Self::Agx => "hdr:agx",
            Self::Aces => "hdr:aces",
            Self::PbrNeutral => "hdr:pbr-neutral",
            Self::Reinhard => "hdr:reinhard",
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Draw2DArgs {
    pub rect_ndc: [f32; 4],
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
    pub tex_idx: u32,
    pub sampler_idx: u32,
    pub flags: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub color: [f32; 4],
    pub tangent: [f32; 4],
}

/// Quantized 28-byte GPU vertex (2.57x smaller than uncompressed 72B `Vertex3D`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PackedVertex3D {
    pub pos: [f32; 3],
    pub normal_oct: u32,
    pub tang_oct: u32,
    pub uv0_half: u32,
    pub color_rgba: u32,
}

impl meshopt::DecodePosition for PackedVertex3D {
    #[inline]
    fn decode_position(&self) -> [f32; 3] {
        self.pos
    }
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7BFF; // clamp to max finite f16 (65504.0)
    }
    if exp < -14 {
        if exp < -24 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> ((-14 - exp) + 13);
        return sign | (m as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = ((mant + 0x1000) >> 13) as u16;
    sign | h_exp.wrapping_add(h_mant)
}

#[inline]
fn pack_oct_snorm16(v: [f32; 3], sign_lsb: Option<bool>) -> u32 {
    let l1 = v[0].abs() + v[1].abs() + v[2].abs();
    let (mut ox, mut oy, z) = if l1 > 1e-8 {
        (v[0] / l1, v[1] / l1, v[2] / l1)
    } else {
        (0.0, 1.0, 0.0)
    };
    if z < 0.0 {
        let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = nx;
        oy = ny;
    }
    let mut ix = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    let iy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    if let Some(neg) = sign_lsb {
        ix = (ix & !1) | if neg { 1 } else { 0 };
    }
    (ix as u16 as u32) | ((iy as u16 as u32) << 16)
}

impl PackedVertex3D {
    #[inline]
    pub fn pack(v: &Vertex3D) -> Self {
        let u_h = f32_to_f16(v.uv0[0]) as u32;
        let v_h = f32_to_f16(v.uv0[1]) as u32;
        let r = (v.color[0].clamp(0.0, 1.0) * 255.0).round() as u32;
        let g = (v.color[1].clamp(0.0, 1.0) * 255.0).round() as u32;
        let b = (v.color[2].clamp(0.0, 1.0) * 255.0).round() as u32;
        let a = (v.color[3].clamp(0.0, 1.0) * 255.0).round() as u32;
        Self {
            pos: v.pos,
            normal_oct: pack_oct_snorm16(v.normal, None),
            tang_oct: pack_oct_snorm16([v.tangent[0], v.tangent[1], v.tangent[2]], Some(v.tangent[3] < 0.0)),
            uv0_half: u_h | (v_h << 16),
            color_rgba: r | (g << 8) | (b << 16) | (a << 24),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Draw3DArgs {
    pub world: [f32; 16],
    pub view_proj: [f32; 16],
    pub entity_color: [f32; 4],
    pub ambient_and_fog_near: [f32; 4],
    pub fog_color_and_far: [f32; 4],
    pub material_params: [f32; 4],
    pub eye_pos_and_flags: [f32; 4],
    pub vertex_buf_ptr: u64,
    pub skin_buf_ptr: u64,
    pub bone_mats_ptr: u64,
    pub diffuse_tex_idx: u32,
    pub normal_tex_idx: u32,
    pub material_tex_idx: u32,
    pub emissive_tex_idx: u32,
    pub sampler_idx: u32,
    pub flags: u32,
    pub env_cube_idx: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeferredLight {
    pub pos_and_inv_range: [f32; 4],
    pub color_and_type: [f32; 4],
    pub dir_and_scatter: [f32; 4],
    pub spot_view_proj: [f32; 16],
    pub spot_tex_idx: u32,
    pub ramp_tex_idx: u32,
    pub flags: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeferredShadeArgs {
    pub inv_view_proj: [f32; 16],
    pub eye_pos_and_fog_near: [f32; 4],
    pub fog_color_and_far: [f32; 4],
    pub clear_color: [f32; 4],
    pub ao_size_and_inv: [f32; 4],
    pub lights_ptr: u64,
    pub light_count: u32,
    pub albedo_tex_idx: u32,
    pub normal_tex_idx: u32,
    pub emissive_tex_idx: u32,
    pub depth_tex_idx: u32,
    pub sampler_idx: u32,
    pub fog_enabled: u32,
    pub linear_sampler_idx: u32,
    pub ao_tex_idx: u32,
    pub hdr_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SsaoArgs {
    inv_view_proj: [f32; 16],
    eye_pos_and_radius: [f32; 4],
    screen_size_and_inv: [f32; 4],
    full_size_and_inv: [f32; 4],
    depth_tex_idx: u32,
    normal_tex_idx: u32,
    sampler_idx: u32,
    flags: u32, // bit0 = msaa > 1 (Texture2DMS), bit1 = reconstruct normal from depth
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SsaoBlurArgs {
    step_uv_and_full_size: [f32; 4],
    ao_tex_idx: u32,
    normal_tex_idx: u32,
    sampler_idx: u32,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BloomArgs {
    step_uv_and_params: [f32; 4],
    src_tex_idx: u32,
    sampler_idx: u32,
    mode: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HdrTonemapArgs {
    params: [f32; 4],
    hdr_tex_idx: u32,
    bloom_tex_idx: u32,
    sampler_idx: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ForwardPlusCullArgs {
    inv_view_proj: [f32; 16],
    lights_ptr: u64,
    tile_list_ptr: u64,
    light_count: u32,
    screen_w: u32,
    screen_h: u32,
    tiles_x: u32,
    tiles_y: u32,
    depth_tex_idx: u32,
    msaa_samples: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ForwardPlusFrameArgs {
    ao_size_and_inv: [f32; 4],
    full_size_and_inv: [f32; 4],
    draws_ptr: u64,
    lights_ptr: u64,
    tile_list_ptr: u64,
    light_count: u32,
    tiles_x: u32,
    tiles_y: u32,
    linear_sampler_idx: u32,
    hdr_mode: u32,
    ao_tex_idx: u32,
    ao_normal_tex_idx: u32,
    nearest_sampler_idx: u32,
    msaa_samples: u32,
    pad0: u32,
}

/// Pipelines for Forward+ rendering at the configured MSAA sample count (1x, 4x, or 8x).
struct ForwardPlusPipelines {
    depth: vk::Pipeline,
    depth_nocull: vk::Pipeline,
    depth_nrm: vk::Pipeline,
    depth_nrm_nocull: vk::Pipeline,
    cull: vk::Pipeline,
    opaque_sdr: vk::Pipeline,
    opaque_sdr_nocull: vk::Pipeline,
    opaque_hdr: vk::Pipeline,
    opaque_hdr_nocull: vk::Pipeline,
    trans_fwd_sdr: vk::Pipeline,
    trans_add_sdr: vk::Pipeline,
    trans_mul_sdr: vk::Pipeline,
    trans_fwd_nodepth_sdr: vk::Pipeline,
    trans_add_nodepth_sdr: vk::Pipeline,
    trans_mul_nodepth_sdr: vk::Pipeline,
    trans_fwd_hdr: vk::Pipeline,
    trans_add_hdr: vk::Pipeline,
    trans_mul_hdr: vk::Pipeline,
    trans_fwd_nodepth_hdr: vk::Pipeline,
    trans_add_nodepth_hdr: vk::Pipeline,
    trans_mul_nodepth_hdr: vk::Pipeline,
}

const FPLUS_MAX_TILES: usize = 256 * 144; // covers up to 4096x2304 at 16x16 tiles
const FPLUS_TILE_BYTES: usize = 256; // struct TileLights { u32 count; u32 indices[63]; }

#[derive(Clone, Copy, Debug)]
pub struct DeferredFrameContext {
    pub inv_view_proj: [f32; 16],
    pub eye_pos: [f32; 3],
    pub fog_enabled: bool,
    pub fog_near: f32,
    pub fog_far: f32,
    pub fog_color: [f32; 3],
}

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub device_addr: vk::DeviceAddress,
    pub mapped: *mut u8,
}

pub struct GpuTexture {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub heap_idx: u32,
    pub bc_format: Option<BcFormat>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMesh {
    pub vertex_addr: u64,
    pub skin_addr: u64,
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub is_u16: bool,
    pub(crate) vb_alloc: (usize, usize),
    pub(crate) skin_alloc: (usize, usize),
    pub(crate) ib_alloc: (usize, usize),
}

/// Coalescing free-list sub-allocator for VRAM megabuffers (O(1) bump fast path + full reuse!).
#[derive(Debug, Clone)]
struct ArenaAllocator {
    capacity: usize,
    cursor: usize,
    free_blocks: Vec<(usize, usize)>, // sorted by offset, non-overlapping
}

impl ArenaAllocator {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            cursor: 0,
            free_blocks: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.cursor = 0;
        self.free_blocks.clear();
    }

    fn alloc(&mut self, size: usize, align: usize) -> Option<usize> {
        if size == 0 {
            return Some(0);
        }
        // First-fit from coalesced free list (recycles dynamic ClearSurface/FreeEntity churn!)
        for i in 0..self.free_blocks.len() {
            let (off, len) = self.free_blocks[i];
            let aligned = align_up(off, align);
            let pad = aligned - off;
            if len >= pad + size {
                let rem_after = len - (pad + size);
                let end_after = aligned + size;
                self.free_blocks.remove(i);
                if pad > 0 {
                    self.insert_free(off, pad);
                }
                if rem_after > 0 {
                    self.insert_free(end_after, rem_after);
                }
                return Some(aligned);
            }
        }
        // Fast bump path
        let aligned = align_up(self.cursor, align);
        if aligned.checked_add(size)? <= self.capacity {
            if aligned > self.cursor {
                self.insert_free(self.cursor, aligned - self.cursor);
            }
            self.cursor = aligned + size;
            return Some(aligned);
        }
        None
    }

    fn free(&mut self, off: usize, size: usize) {
        if size == 0 {
            return;
        }
        self.insert_free(off, size);
        // Pull back bump cursor if the tail block touches it
        while let Some(&(lo, ll)) = self.free_blocks.last() {
            if lo + ll == self.cursor {
                self.cursor = lo;
                self.free_blocks.pop();
            } else {
                break;
            }
        }
    }

    fn insert_free(&mut self, off: usize, size: usize) {
        let pos = self.free_blocks.partition_point(|&(o, _)| o < off);
        self.free_blocks.insert(pos, (off, size));
        // Coalesce with next
        if pos + 1 < self.free_blocks.len() {
            let (o1, l1) = self.free_blocks[pos];
            let (o2, l2) = self.free_blocks[pos + 1];
            if o1 + l1 == o2 {
                self.free_blocks[pos].1 = l1 + l2;
                self.free_blocks.remove(pos + 1);
            }
        }
        // Coalesce with previous
        if pos > 0 {
            let (o0, l0) = self.free_blocks[pos - 1];
            let (o1, l1) = self.free_blocks[pos];
            if o0 + l0 == o1 {
                self.free_blocks[pos - 1].1 = l0 + l1;
                self.free_blocks.remove(pos);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum QueuedDraw {
    Sprite2D(Draw2DArgs),
    Sprite2DAdd(Draw2DArgs),
    Sprite2DMul(Draw2DArgs),
    Mesh3D {
        args: Draw3DArgs,
        first_index: u32,
        index_count: u32,
        is_u16: bool,
        order: i32,
        blend: u32,
        transparent: bool,
        double_sided: bool,
    },
}

const FRAMES_IN_FLIGHT: usize = 2;
const SCRATCH_PER_FRAME: usize = 8 * 1024 * 1024;
const MESH_VB_ARENA_BYTES: usize = 128 * 1024 * 1024;
const MESH_IB16_ARENA_BYTES: usize = 32 * 1024 * 1024;
const MESH_IB32_ARENA_BYTES: usize = 16 * 1024 * 1024;
const BONE_SCRATCH_PER_FRAME: usize = 1024 * 1024;

struct FrameSlot {
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    present_cb: vk::CommandBuffer,
    completed_val: u64,
    scratch_base: usize,
    scratch_end: usize,
    ts_deferred: bool,
}

#[derive(Debug, Clone, Default)]
pub struct GpuProfileStats {
    pub ts_frames: u64,
    pub gbuf_ns: f64,
    pub shade_ns: f64,
    pub trans_ns: f64,
    pub aa_ns: f64,
    pub ui_ns: f64,
    pub total_ns: f64,
    pub total_draws_opaque: u64,
    pub total_lights_sum: u64,
    pub orig_verts: u64,
    pub opt_verts: u64,
    pub orig_indices: u64,
    pub opt_indices: u64,
    pub vbuf_bytes: u64,
    pub ibuf_bytes: u64,
    pub mesh_uploads: u64,
    pub first_deferred_time: Option<std::time::Instant>,
}

pub(crate) struct AttachmentImg {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    pub(crate) heap_idx: u32,
    pub(crate) uav_heap_idx: u32,
}

pub struct VkRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device: ash::Device,
    queue: vk::Queue,
    _queue_family: u32,
    heap_fn: DescriptorHeapFn,

    // Modern Timeline Semaphore + 2 Frames in Flight + dedicated upload pool
    timeline_sem: vk::Semaphore,
    timeline_value: u64,
    ts_pool: vk::QueryPool,
    ts_period_ns: f64,
    frames: [FrameSlot; FRAMES_IN_FLIGHT],
    upload_pool: vk::CommandPool,
    upload_cb: vk::CommandBuffer,
    // Reusable per-frame staging vecs (zero dynamic allocation per frame!)
    scratch_opaque_u16_args: Vec<Draw3DArgs>,
    scratch_opaque_u16_cmds: Vec<vk::DrawIndexedIndirectCommand>,
    scratch_opaque_u32_args: Vec<Draw3DArgs>,
    scratch_opaque_u32_cmds: Vec<vk::DrawIndexedIndirectCommand>,
    scratch_opaque_nc_u16_args: Vec<Draw3DArgs>,
    scratch_opaque_nc_u16_cmds: Vec<vk::DrawIndexedIndirectCommand>,
    scratch_opaque_nc_u32_args: Vec<Draw3DArgs>,
    scratch_opaque_nc_u32_cmds: Vec<vk::DrawIndexedIndirectCommand>,
    scratch_trans: Vec<(u64, u32, u32, bool, u8, i32)>,
    scratch_overlays: Vec<(u8, u64)>, // 0=pipe_2d, 2=pipe_2d_add, 3=pipe_2d_mul
    bone_scratch: GpuBuffer,
    bone_scratch_cursor: usize,
    // Static VRAM megabuffer arenas (eliminates thousands of per-mesh vkAllocateMemory ioctls!)
    mesh_vb_arena: GpuBuffer,
    mesh_vb_alloc: ArenaAllocator,
    mesh_ib16_arena: GpuBuffer,
    mesh_ib16_alloc: ArenaAllocator,
    mesh_ib32_arena: GpuBuffer,
    mesh_ib32_alloc: ArenaAllocator,
    mesh_refcounts: Vec<u32>,
    free_mesh_ids: Vec<usize>,
    pending_mesh_frees: Vec<(u64, GpuMesh)>,
    resource_heap: GpuBuffer,
    resource_heap_usable_size: vk::DeviceSize,
    resource_stride: usize,
    next_resource_slot: u32,
    max_resource_slots: u32,
    free_resource_slots: Vec<u32>,
    reserved_textures_end: usize,
    sampler_heap: GpuBuffer,
    sampler_heap_usable_size: vk::DeviceSize,
    sampler_stride: usize,
    pub sampler_linear_repeat: u32,
    pub sampler_linear_clamp: u32,
    pub sampler_nearest_clamp: u32,

    // Per-frame GPU Scratch Buffer (untyped GPU pointers written here, u64 pushed via vkCmdPushDataEXT!)
    scratch: GpuBuffer,
    scratch_cursor: usize,

    // Final Color + 3-MRT Deferred G-Buffer + Depth (all registered in Resource Descriptor Heap!)
    pub width: u32,
    pub height: u32,
    /// Logical Blitz3D framebuffer size set by `Graphics3D(w, h)` (drives aspect-preserving letterboxing).
    pub logical_w: u32,
    pub logical_h: u32,
    /// Detected monitor desktop size and available 3D display resolutions (1-based in Blitz3D).
    pub desktop_size: (u32, u32),
    pub gfx_modes: Vec<(u32, u32)>,
    color_att: AttachmentImg,
    pub(crate) prev_color_att: AttachmentImg,
    pub has_backbuffer_capture: bool,
    gbuf_albedo: AttachmentImg,
    gbuf_normal: AttachmentImg,
    gbuf_emissive: AttachmentImg,
    depth_att: AttachmentImg,
    ssao_a: AttachmentImg,
    ssao_b: AttachmentImg,
    hdr_color_att: AttachmentImg,
    bloom_a: AttachmentImg,
    bloom_b: AttachmentImg,
    aa_scratch: AttachmentImg,
    aa_luma_edges: AttachmentImg,
    aa_smaa_blend: AttachmentImg,
    aa_fxaa_buf: GpuBuffer,
    smaa_area_tex_idx: u32,
    smaa_search_tex_idx: u32,
    pub tonemap_mode: TonemapMode,
    pub hdr_exposure: f32,
    pub aa_mode: uer_aa::AaMode,
    pub ssao_mode: SsaoMode,
    pub render_path: RenderPath,
    pub msaa_samples: u32,
    fplus_msaa_built: u32,
    msaa_color_sdr: Option<AttachmentImg>,
    msaa_color_hdr: Option<AttachmentImg>,
    msaa_normal: Option<AttachmentImg>,
    msaa_depth: Option<AttachmentImg>,
    fplus_tile_buf: Option<GpuBuffer>,
    fplus_pipes: Option<ForwardPlusPipelines>,
    readback_buf: Option<GpuBuffer>,
    presenter: Option<SwapchainPresenter>,

    // Pipelines (zero VkPipelineLayout / zero VkRenderPass!)
    pipe_2d: vk::Pipeline,
    pipe_2d_add: vk::Pipeline,
    pipe_2d_mul: vk::Pipeline,
    pipe_gbuffer: vk::Pipeline,
    pipe_gbuffer_nocull: vk::Pipeline,
    pipe_ssao: vk::Pipeline,
    pipe_ssao_blur: vk::Pipeline,
    pipe_shade: vk::Pipeline,
    pipe_shade_hdr: vk::Pipeline,
    pipe_3d_fwd: vk::Pipeline,
    pipe_3d_add: vk::Pipeline,
    pipe_3d_mul: vk::Pipeline,
    pipe_3d_fwd_nodepth: vk::Pipeline,
    pipe_3d_add_nodepth: vk::Pipeline,
    pipe_3d_mul_nodepth: vk::Pipeline,
    pipe_3d_fwd_hdr: vk::Pipeline,
    pipe_3d_add_hdr: vk::Pipeline,
    pipe_3d_mul_hdr: vk::Pipeline,
    pipe_3d_fwd_nodepth_hdr: vk::Pipeline,
    pipe_3d_add_nodepth_hdr: vk::Pipeline,
    pipe_3d_mul_nodepth_hdr: vk::Pipeline,
    pipe_bloom: vk::Pipeline,
    pipe_hdr_tonemap: vk::Pipeline,
    pipe_fxaa_ps: vk::Pipeline,
    pipe_fxaa_cs_pass1: vk::Pipeline,
    pipe_fxaa_cs_resolve: vk::Pipeline,
    pipe_fxaa_cs_pass2: vk::Pipeline,
    pipe_smaa_ps_edge: vk::Pipeline,
    pipe_smaa_ps_weight: vk::Pipeline,
    pipe_smaa_ps_blend: vk::Pipeline,
    pipe_smaa_cs_edge: vk::Pipeline,
    pipe_smaa_cs_weight: vk::Pipeline,
    pipe_smaa_cs_blend: vk::Pipeline,
    pub textures: Vec<Option<GpuTexture>>,
    pub white_tex_idx: u32,
    pub black_tex_idx: u32,
    pub font_tex_idx: u32,
    pub default_cube_idx: u32,
    pub meshes: Vec<GpuMesh>,
    pub clear_color: [f32; 4],
    pub draw_queue: Vec<QueuedDraw>,
    pub deferred_ctx: Option<DeferredFrameContext>,
    pub deferred_lights: Vec<DeferredLight>,
    pub frames_rendered: u64,
    pub deferred_frames_rendered: u64,
    pub total_bc_compressed: usize,
    pub prof: GpuProfileStats,
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(flags)
        {
            return Ok(i);
        }
    }
    Err(format!(
        "no matching Vulkan memory type (bits={type_bits:#x}, flags={flags:?})"
    ))
}

const COLOR_SUB: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};
const DEPTH_SUB: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::DEPTH,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

#[inline(always)]
fn img_bar(
    image: vk::Image,
    sub: vk::ImageSubresourceRange,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(sub)
}

#[inline(always)]
fn bar_to_color_att(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    img_bar(
        image,
        COLOR_SUB,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::empty(),
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    )
}

#[inline(always)]
fn bar_color_to_fs_read(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    img_bar(
        image,
        COLOR_SUB,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::FRAGMENT_SHADER,
        vk::AccessFlags2::SHADER_SAMPLED_READ,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
}

#[inline(always)]
fn att_info(
    view: vk::ImageView,
    layout: vk::ImageLayout,
    load_op: vk::AttachmentLoadOp,
    store_op: vk::AttachmentStoreOp,
) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(layout)
        .load_op(load_op)
        .store_op(store_op)
}

#[inline(always)]
unsafe fn cmd_img_barriers(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    bars: &[vk::ImageMemoryBarrier2<'_>],
) {
    unsafe {
        dev.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().image_memory_barriers(bars),
        );
    }
}

#[inline(always)]
unsafe fn draw_fullscreen_pass<F: Fn(&u64)>(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    area: vk::Rect2D,
    view: vk::ImageView,
    pipe: vk::Pipeline,
    push_ptr: &F,
    ptr: &u64,
) {
    let att = [att_info(
        view,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::AttachmentLoadOp::DONT_CARE,
        vk::AttachmentStoreOp::STORE,
    )];
    let ri = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .color_attachments(&att);
    unsafe {
        dev.cmd_begin_rendering(cb, &ri);
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
        push_ptr(ptr);
        dev.cmd_draw(cb, 3, 1, 0, 0);
        dev.cmd_end_rendering(cb);
    }
}

#[inline(always)]
unsafe fn copy_color_2d(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src: vk::Image,
    dst: vk::Image,
    width: u32,
    height: u32,
) {
    let pre = [
        img_bar(
            src,
            COLOR_SUB,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ),
        img_bar(
            dst,
            COLOR_SUB,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        ),
    ];
    let layers = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    let reg = vk::ImageCopy {
        src_subresource: layers,
        src_offset: vk::Offset3D::default(),
        dst_subresource: layers,
        dst_offset: vk::Offset3D::default(),
        extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
    };
    unsafe {
        cmd_img_barriers(dev, cb, &pre);
        dev.cmd_copy_image(
            cb,
            src,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[reg],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn write_image_descriptor(
    device: &ash::Device,
    heap_fn: &DescriptorHeapFn,
    heap_mapped: *mut u8,
    stride: usize,
    slot: u32,
    ivci: &vk::ImageViewCreateInfo<'_>,
    ty: vk::DescriptorType,
    layout: vk::ImageLayout,
) -> Result<(), String> {
    let img_desc = ImageDescriptorInfoEXT {
        s_type: STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
        p_next: std::ptr::null(),
        p_view: (ivci as *const vk::ImageViewCreateInfo<'_>).cast(),
        layout,
    };
    let res_info = ResourceDescriptorInfoEXT {
        s_type: STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
        p_next: std::ptr::null(),
        ty,
        data: ResourceDescriptorDataEXT { p_image: &img_desc },
    };
    let dst_range = HostAddressRangeEXT {
        address: unsafe { heap_mapped.add(slot as usize * stride) }.cast(),
        size: stride,
    };
    let res = unsafe { (heap_fn.write_resource_descriptors)(device.handle(), 1, &res_info, &dst_range) };
    if res != vk::Result::SUCCESS {
        return Err(format!("vkWriteResourceDescriptorsEXT: {res:?}"));
    }
    Ok(())
}

#[inline]
unsafe fn destroy_attachment(device: &ash::Device, a: &AttachmentImg) {
    unsafe {
        device.destroy_image_view(a.view, None);
        device.destroy_image(a.image, None);
        device.free_memory(a.memory, None);
    }
}

#[inline]
unsafe fn destroy_buffer(device: &ash::Device, b: &GpuBuffer) {
    unsafe {
        if !b.mapped.is_null() {
            device.unmap_memory(b.memory);
        }
        device.destroy_buffer(b.buffer, None);
        device.free_memory(b.memory, None);
    }
}

fn create_shader_module(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    assert_eq!(bytes.len() % 4, 0);
    let code: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let smci = vk::ShaderModuleCreateInfo::default().code(&code);
    unsafe { device.create_shader_module(&smci, None) }
        .map_err(|e| format!("create_shader_module: {e}"))
}

fn optimize_meshopt<V: Copy + Default + meshopt::DecodePosition>(
    raw_verts: Vec<V>,
    raw_indices: Vec<u32>,
) -> (Vec<V>, Vec<u32>) {
    if raw_indices.len() < 3 || raw_indices.len() % 3 != 0 {
        return (raw_verts, raw_indices);
    }
    let (unique_v, remap) = meshopt::generate_vertex_remap(&raw_verts, Some(&raw_indices));
    let mut opt_idx = meshopt::remap_index_buffer(Some(&raw_indices), raw_indices.len(), &remap);
    let mut opt_v = meshopt::remap_vertex_buffer(&raw_verts, unique_v, &remap);
    meshopt::optimize_vertex_cache_in_place(&mut opt_idx, opt_v.len());
    meshopt::optimize_overdraw_in_place_decoder(&mut opt_idx, &opt_v, 1.05);
    meshopt::optimize_vertex_fetch_in_place(&mut opt_idx, &mut opt_v);
    (opt_v, opt_idx)
}

fn base_attachment_specs(
    w: u32,
    h: u32,
) -> [(u32, u32, vk::Format, vk::ImageUsageFlags, vk::ImageAspectFlags); 14] {
    let hw = w.div_ceil(2).max(1);
    let hh = h.div_ceil(2).max(1);
    let ca = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
    let ca_uav = ca | vk::ImageUsageFlags::STORAGE;
    let col = vk::ImageAspectFlags::COLOR;
    [
        (w, h, vk::Format::R8G8B8A8_UNORM, ca_uav | vk::ImageUsageFlags::TRANSFER_SRC, col),
        (w, h, vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED, col),
        (w, h, vk::Format::R8G8B8A8_UNORM, ca, col),
        (w, h, vk::Format::A2B10G10R10_UNORM_PACK32, ca, col),
        (w, h, vk::Format::B10G11R11_UFLOAT_PACK32, ca, col),
        (w, h, vk::Format::D32_SFLOAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED, vk::ImageAspectFlags::DEPTH),
        (hw, hh, vk::Format::R16G16_SFLOAT, ca, col),
        (hw, hh, vk::Format::R16G16_SFLOAT, ca, col),
        (w, h, vk::Format::R16G16B16A16_SFLOAT, ca, col),
        (hw, hh, vk::Format::B10G11R11_UFLOAT_PACK32, ca, col),
        (hw, hh, vk::Format::B10G11R11_UFLOAT_PACK32, ca, col),
        (w, h, vk::Format::R8G8B8A8_UNORM, ca_uav | vk::ImageUsageFlags::TRANSFER_DST, col),
        (w, h, vk::Format::R8G8_UNORM, ca_uav, col),
        (w, h, vk::Format::R8G8B8A8_UNORM, ca_uav, col),
    ]
}
impl VkRenderer {
    pub fn new(width: u32, height: u32, headless: bool, validation: bool) -> Result<Self, String> {
        let width = width.max(64);
        let height = height.max(64);

        // Only create a winit window when NOT headless!
        let win_holder = if headless {
            None
        } else {
            Some(WindowHandleHolder::create(
                "SCP:CB UER (Blitz3D Vulkan 1.4)",
                width,
                height,
            )?)
        };

        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("load libvulkan: {e}"))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"uerdecomp-blitz3d")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"Blitz3D-Vk14")
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::make_api_version(0, 1, 4, 0));

        let mut layers: Vec<*const i8> = Vec::new();
        if validation {
            let avail = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
            let has_val = avail.iter().any(|l| {
                let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
                name == c"VK_LAYER_KHRONOS_validation"
            });
            if has_val {
                layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
            }
        }
        let mut inst_exts: Vec<*const i8> = Vec::new();
        if let Some(ref h) = win_holder {
            for e in &h.required_instance_exts {
                inst_exts.push(e.as_ptr());
            }
        }

        let inst_ci = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&inst_exts);
        let instance = unsafe { entry.create_instance(&inst_ci, None) }
            .map_err(|e| format!("vkCreateInstance(1.4): {e}"))?;

        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let mut chosen = None;
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            if props.api_version < vk::make_api_version(0, 1, 4, 0) {
                continue;
            }
            let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
                .unwrap_or_default();
            let has_ext = |target: &CStr| {
                exts.iter()
                    .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == target)
            };
            if has_ext(VK_EXT_DESCRIPTOR_HEAP_NAME) && has_ext(VK_KHR_SHADER_UNTYPED_POINTERS_NAME)
            {
                let dev_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                chosen = Some((pd, dev_name));
                if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    break;
                }
            }
        }
        let (physical_device, dev_name) = chosen.ok_or_else(|| {
            "no Vulkan 1.4 GPU with VK_EXT_descriptor_heap + VK_KHR_shader_untyped_pointers found"
                .to_owned()
        })?;

        let mut heap_props = PhysicalDeviceDescriptorHeapPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        props2.p_next = (&mut heap_props as *mut PhysicalDeviceDescriptorHeapPropertiesEXT).cast();
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let ts_period_ns = props2.properties.limits.timestamp_period as f64;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let qf_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family = qf_props
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|(i, _)| i as u32)
            .ok_or("no graphics queue family")?;

        let priorities = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];

        let mut dev_exts = vec![
            VK_EXT_DESCRIPTOR_HEAP_NAME.as_ptr(),
            VK_KHR_SHADER_UNTYPED_POINTERS_NAME.as_ptr(),
        ];
        if win_holder.is_some() {
            dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }

        let mut feat_untyped = PhysicalDeviceShaderUntypedPointersFeaturesKHR {
            shader_untyped_pointers: vk::TRUE,
            ..Default::default()
        };
        let mut feat_heap = PhysicalDeviceDescriptorHeapFeaturesEXT {
            descriptor_heap: vk::TRUE,
            p_next: (&mut feat_untyped as *mut PhysicalDeviceShaderUntypedPointersFeaturesKHR).cast(),
            ..Default::default()
        };
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true);
        feat13.p_next = (&mut feat_heap as *mut PhysicalDeviceDescriptorHeapFeaturesEXT).cast();
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .runtime_descriptor_array(true)
            .timeline_semaphore(true)
            .shader_float16(true);
        feat12.p_next = (&mut feat13 as *mut vk::PhysicalDeviceVulkan13Features).cast();
        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        feat11.p_next = (&mut feat12 as *mut vk::PhysicalDeviceVulkan12Features).cast();

        let feat_core = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_int16(true)
            .sampler_anisotropy(true)
            .texture_compression_bc(true)
            .multi_draw_indirect(true)
            .shader_storage_image_read_without_format(true)
            .shader_storage_image_write_without_format(true);
        let mut feat2 = vk::PhysicalDeviceFeatures2::default().features(feat_core);
        feat2.p_next = (&mut feat11 as *mut vk::PhysicalDeviceVulkan11Features).cast();

        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dev_exts);
        dci.p_next = (&mut feat2 as *mut vk::PhysicalDeviceFeatures2).cast();

        let device = unsafe { instance.create_device(physical_device, &dci, None) }
            .map_err(|e| format!("vkCreateDevice: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let heap_fn = unsafe { DescriptorHeapFn::load(&instance, device.handle()) }?;

        let presenter = if let Some(holder) = win_holder {
            Some(unsafe {
                SwapchainPresenter::new(
                    holder,
                    &entry,
                    &instance,
                    physical_device,
                    &device,
                    width,
                    height,
                )
            }?)
        } else {
            None
        };

        // Timeline Semaphore (Vulkan 1.2+ core)
        let mut tl_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline_sem = unsafe {
            device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl_type), None)
        }
        .map_err(|e| format!("create_semaphore(timeline): {e}"))?;

        let make_pool_cbs = |count: u32| -> Result<(vk::CommandPool, Vec<vk::CommandBuffer>), String> {
            let cp_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = unsafe { device.create_command_pool(&cp_ci, None) }
                .map_err(|e| format!("create_command_pool: {e}"))?;
            let cb_ai = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(count);
            let cbs = unsafe { device.allocate_command_buffers(&cb_ai) }
                .map_err(|e| format!("allocate_command_buffers: {e}"))?;
            Ok((pool, cbs))
        };
        let (p0, cbs0) = make_pool_cbs(2)?;
        let (p1, cbs1) = make_pool_cbs(2)?;
        let (upload_pool, u_cbs) = make_pool_cbs(1)?;
        let upload_cb = u_cbs[0];
        let ts_pool = unsafe {
            device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count((FRAMES_IN_FLIGHT * 7) as u32),
                    None,
                )
                .map_err(|e| format!("create_query_pool(timestamp): {e}"))?
        };
        let frames = [
            FrameSlot {
                cmd_pool: p0,
                cmd_buf: cbs0[0],
                present_cb: cbs0[1],
                completed_val: 0,
                scratch_base: 0,
                scratch_end: SCRATCH_PER_FRAME,
                ts_deferred: false,
            },
            FrameSlot {
                cmd_pool: p1,
                cmd_buf: cbs1[0],
                present_cb: cbs1[1],
                completed_val: 0,
                scratch_base: SCRATCH_PER_FRAME,
                scratch_end: SCRATCH_PER_FRAME * 2,
                ts_deferred: false,
            },
        ];
        // --- Descriptor Heaps (VK_EXT_descriptor_heap) ---
        let resource_stride = heap_props
            .image_descriptor_size
            .max(heap_props.buffer_descriptor_size)
            .max(heap_props.image_descriptor_alignment) as usize;
        let max_resource_slots: u32 = 8192;
        let resource_usable = (max_resource_slots as usize * resource_stride) as vk::DeviceSize;
        let resource_reserved = align_up(
            heap_props.min_resource_heap_reserved_range as usize,
            heap_props.resource_heap_alignment.max(64) as usize,
        ) as vk::DeviceSize;
        let resource_heap = Self::create_host_buffer(
            &device,
            &mem_props,
            resource_usable + resource_reserved,
            BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        let sampler_stride = heap_props
            .sampler_descriptor_size
            .max(heap_props.sampler_descriptor_alignment) as usize;
        let sampler_usable = (64 * sampler_stride) as vk::DeviceSize;
        let sampler_reserved = align_up(
            heap_props.min_sampler_heap_reserved_range as usize,
            heap_props.sampler_heap_alignment.max(32) as usize,
        ) as vk::DeviceSize;
        let sampler_heap = Self::create_host_buffer(
            &device,
            &mem_props,
            sampler_usable + sampler_reserved,
            BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        let sampler_linear_repeat = 0u32;
        let sampler_linear_clamp = 1u32;
        let sampler_nearest_clamp = 2u32;
        let sampler_infos = [
            vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::REPEAT)
                .anisotropy_enable(true)
                .max_anisotropy(16.0)
                .mip_lod_bias(-0.2)
                .max_lod(16.0),
            vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(16.0),
            vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(16.0),
        ];
        let mut sampler_ranges = [HostAddressRangeEXT {
            address: std::ptr::null_mut(),
            size: 0,
        }; 3];
        for i in 0..3 {
            sampler_ranges[i] = HostAddressRangeEXT {
                address: unsafe { sampler_heap.mapped.add(i * sampler_stride) }.cast(),
                size: sampler_stride,
            };
        }
        let sres = unsafe {
            (heap_fn.write_sampler_descriptors)(
                device.handle(),
                3,
                sampler_infos.as_ptr().cast(),
                sampler_ranges.as_ptr(),
            )
        };
        if sres != vk::Result::SUCCESS {
            return Err(format!("vkWriteSamplerDescriptorsEXT: {sres:?}"));
        }

        // --- 16 MB GPU Scratch Ring Buffer ---
        let scratch = Self::create_host_buffer(
            &device,
            &mem_props,
            16 * 1024 * 1024,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let bone_scratch = Self::create_host_buffer(
            &device,
            &mem_props,
            (BONE_SCRATCH_PER_FRAME * FRAMES_IN_FLIGHT) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        // MiniEngine Compute FXAA work queue + color queue + indirect args buffer in DEVICE_LOCAL VRAM!
        let (aa_fxaa_buf, _) = Self::create_vram_arena(
            &device,
            &mem_props,
            128 + 1_048_576 * 8,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        unsafe {
            std::ptr::write_bytes(aa_fxaa_buf.mapped, 0, 128);
        }
        // --- Static VRAM Megabuffer Arenas (ReBAR DEVICE_LOCAL | HOST_VISIBLE fast path) ---
        let (mesh_vb_arena, vb_rebar) = Self::create_vram_arena(
            &device,
            &mem_props,
            MESH_VB_ARENA_BYTES as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let (mesh_ib16_arena, _) = Self::create_vram_arena(
            &device,
            &mem_props,
            MESH_IB16_ARENA_BYTES as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let (mesh_ib32_arena, _) = Self::create_vram_arena(
            &device,
            &mem_props,
            MESH_IB32_ARENA_BYTES as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        // --- Create Color + 3-MRT Deferred G-Buffer + Depth + SSAO + HDR + AA Attachments ---
        let color_fmt = vk::Format::R8G8B8A8_UNORM;
        let gbuf_albedo_fmt = vk::Format::R8G8B8A8_UNORM;
        let gbuf_normal_fmt = vk::Format::A2B10G10R10_UNORM_PACK32;
        let gbuf_emissive_fmt = vk::Format::B10G11R11_UFLOAT_PACK32;
        let depth_fmt = vk::Format::D32_SFLOAT;
        let hdr_fmt = vk::Format::R16G16B16A16_SFLOAT;
        let ssao_fmt = vk::Format::R16G16_SFLOAT;
        let bloom_fmt = vk::Format::B10G11R11_UFLOAT_PACK32;
        let rg8_fmt = vk::Format::R8G8_UNORM;

        let mut next_resource_slot = 0u32;
        let mut base_atts = Vec::with_capacity(14);
        for &(aw, ah, fmt, usage, aspect) in &base_attachment_specs(width, height) {
            let (image, memory, view, ivci) =
                Self::create_attachment_image(&device, &mem_props, aw, ah, fmt, usage, aspect)?;
            let slot = next_resource_slot;
            next_resource_slot += 1;
            write_image_descriptor(
                &device,
                &heap_fn,
                resource_heap.mapped,
                resource_stride,
                slot,
                &ivci,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )?;
            let uav_heap_idx = if usage.contains(vk::ImageUsageFlags::STORAGE) {
                let uslot = next_resource_slot;
                next_resource_slot += 1;
                write_image_descriptor(
                    &device,
                    &heap_fn,
                    resource_heap.mapped,
                    resource_stride,
                    uslot,
                    &ivci,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ImageLayout::GENERAL,
                )?;
                uslot
            } else {
                0
            };
            base_atts.push(AttachmentImg {
                image,
                memory,
                view,
                heap_idx: slot,
                uav_heap_idx,
            });
        }
        let mut atts_it = base_atts.into_iter();
        let color_att = atts_it.next().unwrap();
        let prev_color_att = atts_it.next().unwrap();
        let gbuf_albedo = atts_it.next().unwrap();
        let gbuf_normal = atts_it.next().unwrap();
        let gbuf_emissive = atts_it.next().unwrap();
        let depth_att = atts_it.next().unwrap();
        let ssao_a = atts_it.next().unwrap();
        let ssao_b = atts_it.next().unwrap();
        let hdr_color_att = atts_it.next().unwrap();
        let bloom_a = atts_it.next().unwrap();
        let bloom_b = atts_it.next().unwrap();
        let aa_scratch = atts_it.next().unwrap();
        let aa_luma_edges = atts_it.next().unwrap();
        let aa_smaa_blend = atts_it.next().unwrap();

        // --- Descriptor-Heap Pipelines (ZERO VkPipelineLayout, ZERO VkRenderPass!) ---
        // Compile shared SPIR-V modules once per shader instead of per pipeline variant.
        let mod_2d = create_shader_module(&device, SPRITE2D_SPV)?;
        let mod_gbuf = create_shader_module(&device, DEFERRED_GBUFFER_SPV)?;
        let mod_shade = create_shader_module(&device, DEFERRED_SHADE_SPV)?;
        let mod_input = create_shader_module(&device, DEFERRED_INPUT_SPV)?;
        let mk_fs = |spv: &[u8], fmt: vk::Format| {
            Self::create_heap_pipeline_ex(
                &device, spv, &[fmt], None, false, false,
                vk::CompareOp::GREATER_OR_EQUAL, 0, false, vk::CullModeFlags::NONE,
                vk::SampleCountFlags::TYPE_1,
            )
        };
        let mk_2d = |blend: u8| {
            Self::create_heap_pipeline_from_module(
                &device, mod_2d, &[color_fmt], None, false, false,
                vk::CompareOp::GREATER_OR_EQUAL, blend, false, vk::CullModeFlags::NONE,
                vk::SampleCountFlags::TYPE_1,
            )
        };
        let mk_gb = |cull: vk::CullModeFlags| {
            Self::create_heap_pipeline_from_module(
                &device, mod_gbuf, &[gbuf_albedo_fmt, gbuf_normal_fmt, gbuf_emissive_fmt],
                Some(depth_fmt), true, true, vk::CompareOp::GREATER_OR_EQUAL, 0, false, cull,
                vk::SampleCountFlags::TYPE_1,
            )
        };
        let mk_sh = |fmt: vk::Format| {
            Self::create_heap_pipeline_from_module(
                &device, mod_shade, &[fmt], None, false, false,
                vk::CompareOp::GREATER_OR_EQUAL, 0, false, vk::CullModeFlags::NONE,
                vk::SampleCountFlags::TYPE_1,
            )
        };
        // Positive Reversed-Z depth bias on transparent/additive 3D pipelines lifts decals off coplanar walls!
        let mk_3d = |fmt: vk::Format, dt: bool, blend: u8, bias: bool| {
            Self::create_heap_pipeline_from_module(
                &device, mod_input, &[fmt], Some(depth_fmt), dt, false,
                vk::CompareOp::GREATER_OR_EQUAL, blend, bias, vk::CullModeFlags::NONE,
                vk::SampleCountFlags::TYPE_1,
            )
        };
        let pipe_2d = mk_2d(1)?;
        let pipe_2d_add = mk_2d(3)?;
        let pipe_2d_mul = mk_2d(2)?;
        let pipe_gbuffer = mk_gb(vk::CullModeFlags::BACK)?;
        let pipe_gbuffer_nocull = mk_gb(vk::CullModeFlags::NONE)?;
        let pipe_ssao = mk_fs(SSAO_SPV, ssao_fmt)?;
        let pipe_ssao_blur = mk_fs(SSAO_BLUR_SPV, ssao_fmt)?;
        let pipe_shade = mk_sh(color_fmt)?;
        let pipe_shade_hdr = mk_sh(hdr_fmt)?;
        let pipe_3d_fwd = mk_3d(color_fmt, true, 1, true)?;
        let pipe_3d_add = mk_3d(color_fmt, true, 3, true)?;
        let pipe_3d_mul = mk_3d(color_fmt, true, 2, true)?;
        let pipe_3d_fwd_nodepth = mk_3d(color_fmt, false, 1, false)?;
        let pipe_3d_add_nodepth = mk_3d(color_fmt, false, 3, false)?;
        let pipe_3d_mul_nodepth = mk_3d(color_fmt, false, 2, false)?;
        let pipe_3d_fwd_hdr = mk_3d(hdr_fmt, true, 1, true)?;
        let pipe_3d_add_hdr = mk_3d(hdr_fmt, true, 3, true)?;
        let pipe_3d_mul_hdr = mk_3d(hdr_fmt, true, 2, true)?;
        let pipe_3d_fwd_nodepth_hdr = mk_3d(hdr_fmt, false, 1, false)?;
        let pipe_3d_add_nodepth_hdr = mk_3d(hdr_fmt, false, 3, false)?;
        let pipe_3d_mul_nodepth_hdr = mk_3d(hdr_fmt, false, 2, false)?;
        unsafe {
            for m in [mod_2d, mod_gbuf, mod_shade, mod_input] {
                device.destroy_shader_module(m, None);
            }
        }
        let pipe_bloom = mk_fs(BLOOM_SPV, bloom_fmt)?;
        let pipe_hdr_tonemap = mk_fs(HDR_TONEMAP_SPV, color_fmt)?;
        let pipe_fxaa_ps = mk_fs(uer_aa::FXAA_PS_SPV, color_fmt)?;
        let pipe_fxaa_cs_pass1 = Self::create_compute_pipeline(&device, uer_aa::FXAA_CS_PASS1_SPV)?;
        let pipe_fxaa_cs_resolve =
            Self::create_compute_pipeline(&device, uer_aa::FXAA_CS_RESOLVE_SPV)?;
        let pipe_fxaa_cs_pass2 = Self::create_compute_pipeline(&device, uer_aa::FXAA_CS_PASS2_SPV)?;
        let pipe_smaa_ps_edge = mk_fs(uer_aa::SMAA_PS_EDGE_SPV, rg8_fmt)?;
        let pipe_smaa_ps_weight = mk_fs(uer_aa::SMAA_PS_WEIGHT_SPV, color_fmt)?;
        let pipe_smaa_ps_blend = mk_fs(uer_aa::SMAA_PS_BLEND_SPV, color_fmt)?;
        let pipe_smaa_cs_edge = Self::create_compute_pipeline(&device, uer_aa::SMAA_CS_EDGE_SPV)?;
        let pipe_smaa_cs_weight =
            Self::create_compute_pipeline(&device, uer_aa::SMAA_CS_WEIGHT_SPV)?;
        let pipe_smaa_cs_blend = Self::create_compute_pipeline(&device, uer_aa::SMAA_CS_BLEND_SPV)?;
        eprintln!(
            "[Vk1.4] Initialized on {} ({}x{}, headless={}, MRT=3(16B/px)+D32, FIF=2, rebar={}, res_stride={}B, smp_stride={}B, push_data={}B)",
            dev_name,
            width,
            height,
            headless,
            vb_rebar,
            resource_stride,
            sampler_stride,
            heap_props.max_push_data_size
        );

        let mut renderer = Self {
            _entry: entry,
            instance,
            physical_device,
            mem_props,
            device,
            queue,
            _queue_family: queue_family,
            heap_fn,
            timeline_sem,
            timeline_value: 0,
            ts_pool,
            ts_period_ns,
            frames,
            upload_pool,
            upload_cb,
            scratch_opaque_u16_args: Vec::with_capacity(512),
            scratch_opaque_u16_cmds: Vec::with_capacity(512),
            scratch_opaque_u32_args: Vec::with_capacity(32),
            scratch_opaque_u32_cmds: Vec::with_capacity(32),
            scratch_opaque_nc_u16_args: Vec::with_capacity(64),
            scratch_opaque_nc_u16_cmds: Vec::with_capacity(64),
            scratch_opaque_nc_u32_args: Vec::with_capacity(16),
            scratch_opaque_nc_u32_cmds: Vec::with_capacity(16),
            scratch_trans: Vec::with_capacity(64),
            scratch_overlays: Vec::with_capacity(256),
            bone_scratch,
            bone_scratch_cursor: 0,
            mesh_vb_arena,
            mesh_vb_alloc: ArenaAllocator::new(MESH_VB_ARENA_BYTES),
            mesh_ib16_arena,
            mesh_ib16_alloc: ArenaAllocator::new(MESH_IB16_ARENA_BYTES),
            mesh_ib32_arena,
            mesh_ib32_alloc: ArenaAllocator::new(MESH_IB32_ARENA_BYTES),
            mesh_refcounts: Vec::new(),
            free_mesh_ids: Vec::new(),
            pending_mesh_frees: Vec::new(),
            resource_heap,
            resource_heap_usable_size: resource_usable,
            resource_stride,
            next_resource_slot,
            max_resource_slots,
            free_resource_slots: Vec::new(),
            reserved_textures_end: 0,
            sampler_heap,
            sampler_heap_usable_size: sampler_usable,
            sampler_stride,
            sampler_linear_repeat,
            sampler_linear_clamp,
            sampler_nearest_clamp,
            scratch,
            scratch_cursor: 0,
            width,
            height,
            logical_w: width,
            logical_h: height,
            desktop_size: presenter
                .as_ref()
                .map(|p| p.display_modes((width, height)).0)
                .unwrap_or_else(|| crate::runtime::vk_window::query_display_modes(None, (width, height)).0),
            gfx_modes: presenter
                .as_ref()
                .map(|p| p.display_modes((width, height)).1)
                .unwrap_or_else(|| crate::runtime::vk_window::query_display_modes(None, (width, height)).1),
            color_att,
            prev_color_att,
            has_backbuffer_capture: false,
            gbuf_albedo,
            gbuf_normal,
            gbuf_emissive,
            depth_att,
            ssao_a,
            ssao_b,
            hdr_color_att,
            bloom_a,
            bloom_b,
            aa_scratch,
            aa_luma_edges,
            aa_smaa_blend,
            aa_fxaa_buf,
            smaa_area_tex_idx: 0,
            smaa_search_tex_idx: 0,
            tonemap_mode: TonemapMode::Uer,
            hdr_exposure: 0.0,
            aa_mode: uer_aa::AaMode::Off,
            ssao_mode: SsaoMode::Prepass,
            render_path: RenderPath::Deferred,
            msaa_samples: 1,
            fplus_msaa_built: 0,
            msaa_color_sdr: None,
            msaa_color_hdr: None,
            msaa_normal: None,
            msaa_depth: None,
            fplus_tile_buf: None,
            fplus_pipes: None,
            readback_buf: None,
            presenter,
            pipe_2d,
            pipe_2d_add,
            pipe_2d_mul,
            pipe_gbuffer,
            pipe_gbuffer_nocull,
            pipe_ssao,
            pipe_ssao_blur,
            pipe_shade,
            pipe_shade_hdr,
            pipe_3d_fwd,
            pipe_3d_add,
            pipe_3d_mul,
            pipe_3d_fwd_nodepth,
            pipe_3d_add_nodepth,
            pipe_3d_mul_nodepth,
            pipe_3d_fwd_hdr,
            pipe_3d_add_hdr,
            pipe_3d_mul_hdr,
            pipe_3d_fwd_nodepth_hdr,
            pipe_3d_add_nodepth_hdr,
            pipe_3d_mul_nodepth_hdr,
            pipe_bloom,
            pipe_hdr_tonemap,
            pipe_fxaa_ps,
            pipe_fxaa_cs_pass1,
            pipe_fxaa_cs_resolve,
            pipe_fxaa_cs_pass2,
            pipe_smaa_ps_edge,
            pipe_smaa_ps_weight,
            pipe_smaa_ps_blend,
            pipe_smaa_cs_edge,
            pipe_smaa_cs_weight,
            pipe_smaa_cs_blend,
            textures: Vec::new(),
            white_tex_idx: 0,
            black_tex_idx: 0,
            font_tex_idx: 0,
            default_cube_idx: 0,
            meshes: Vec::new(),
            clear_color: [0.0, 0.0, 0.0, 1.0],
            draw_queue: Vec::with_capacity(512),
            deferred_ctx: None,
            deferred_lights: Vec::with_capacity(64),
            frames_rendered: 0,
            deferred_frames_rendered: 0,
            total_bc_compressed: 0,
            prof: GpuProfileStats::default(),
        };

        let white_rgba = [255u8; 4 * 4 * 4];
        let white_id = renderer.upload_rgba_compressed(4, 4, &white_rgba, BcFormat::Bc1, false)?;
        renderer.white_tex_idx = renderer.textures[white_id].as_ref().unwrap().heap_idx;
        let mut black_rgba = [0u8; 4 * 4 * 4];
        for px in black_rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let black_id = renderer.upload_rgba_compressed(4, 4, &black_rgba, BcFormat::Bc1, false)?;
        renderer.black_tex_idx = renderer.textures[black_id].as_ref().unwrap().heap_idx;
        let font_rgba = crate::runtime::font8x8::build_font_atlas_rgba();
        let font_id = renderer.upload_rgba_compressed(
            crate::runtime::font8x8::ATLAS_W,
            crate::runtime::font8x8::ATLAS_H,
            &font_rgba,
            BcFormat::Bc7,
            false,
        )?;
        renderer.font_tex_idx = renderer.textures[font_id].as_ref().unwrap().heap_idx;
        let mut def_cube_rgba = vec![96u8; 4 * 4 * 4];
        for px in def_cube_rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let cube_id = renderer.upload_cubemap_strip(4, 4, &def_cube_rgba)?;
        let area_id = renderer.upload_raw_2d_unorm(
            uer_aa::AREA_TEX_WIDTH,
            uer_aa::AREA_TEX_HEIGHT,
            vk::Format::R8G8_UNORM,
            uer_aa::AREA_TEX_RG8,
        )?;
        renderer.smaa_area_tex_idx = renderer.textures[area_id].as_ref().unwrap().heap_idx;
        let search_id = renderer.upload_raw_2d_unorm(
            uer_aa::SEARCH_TEX_WIDTH,
            uer_aa::SEARCH_TEX_HEIGHT,
            vk::Format::R8_UNORM,
            uer_aa::SEARCH_TEX_R8,
        )?;
        renderer.smaa_search_tex_idx = renderer.textures[search_id].as_ref().unwrap().heap_idx;
        renderer.default_cube_idx = renderer.textures[cube_id].as_ref().unwrap().heap_idx;
        renderer.reserved_textures_end = renderer.textures.len();

        Ok(renderer)
    }

    /// Configures the 3D render path (`Deferred` vs `ForwardPlus`) and hardware MSAA sample count (`1`, `4`, or `8`).
    /// Allocates Forward+ tile buffer, MSAA attachments (when `msaa > 1`), and MSAA-matched pipelines on demand.
    pub fn set_render_config(
        &mut self,
        render_path: RenderPath,
        requested_msaa: u32,
    ) -> Result<(), String> {
        let props = unsafe { self.instance.get_physical_device_properties(self.physical_device) };
        let supported = props.limits.framebuffer_color_sample_counts
            & props.limits.framebuffer_depth_sample_counts
            & props.limits.sampled_image_depth_sample_counts;
        let msaa_samples = if render_path == RenderPath::ForwardPlus {
            match requested_msaa {
                8 if supported.contains(vk::SampleCountFlags::TYPE_8) => 8,
                8 | 4 if supported.contains(vk::SampleCountFlags::TYPE_4) => 4,
                _ => 1,
            }
        } else {
            if requested_msaa > 1 {
                eprintln!(
                    "[Vk1.4] Note: --msaa {requested_msaa}x requires --renderer forward+; ignoring MSAA in deferred mode"
                );
            }
            1
        };
        self.render_path = render_path;
        self.msaa_samples = msaa_samples;
        if render_path != RenderPath::ForwardPlus {
            return Ok(());
        }
        let sample_flag = Self::sample_count_flag(msaa_samples);

        // Allocate DEVICE_LOCAL tile light list buffer (16x16 tiles, 256B/tile, up to 4K)
        if self.fplus_tile_buf.is_none() {
            let size = (FPLUS_MAX_TILES * FPLUS_TILE_BYTES) as vk::DeviceSize;
            let (buf, _) = Self::create_vram_arena(
                &self.device,
                &self.mem_props,
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )?;
            self.fplus_tile_buf = Some(buf);
        }

        if self.fplus_msaa_built == msaa_samples && self.fplus_pipes.is_some() {
            return Ok(());
        }
        if self.fplus_pipes.is_some() || self.msaa_depth.is_some() {
            unsafe { let _ = self.device.device_wait_idle(); }
            self.destroy_forward_plus_pipelines();
        }

        // Allocate / recreate MSAA attachments when msaa_samples > 1 (reusing descriptor slots if already allocated)
        if msaa_samples > 1 {
            let (w, h) = (self.width, self.height);
            self.rebuild_msaa_attachments(w, h, sample_flag)?;
        }

        // Build Forward+ graphics & compute pipelines for `sample_flag` using 1 shader module per SPIR-V blob
        let dev = &self.device;
        let color_fmt = vk::Format::R8G8B8A8_UNORM;
        let hdr_fmt = vk::Format::R16G16B16A16_SFLOAT;
        let nrm_fmt = vk::Format::A2B10G10R10_UNORM_PACK32;
        let depth_fmt = vk::Format::D32_SFLOAT;
        let mod_z = create_shader_module(dev, FORWARD_PLUS_DEPTH_SPV)?;
        let mod_zn = create_shader_module(dev, FORWARD_PLUS_DEPTH_NORMAL_SPV)?;
        let mod_fp = create_shader_module(dev, FORWARD_PLUS_SPV)?;
        let mod_tr = create_shader_module(dev, DEFERRED_INPUT_SPV)?;
        let mk = |m: vk::ShaderModule, cf: &[vk::Format], dt: bool, dw: bool, blend: u8, bias: bool, cull: vk::CullModeFlags| {
            Self::create_heap_pipeline_from_module(
                dev, m, cf, Some(depth_fmt), dt, dw, vk::CompareOp::GREATER_OR_EQUAL,
                blend, bias, cull, sample_flag,
            )
        };
        let mk_tr = |fmt: vk::Format, dt: bool, blend: u8, bias: bool| {
            mk(mod_tr, &[fmt], dt, false, blend, bias, vk::CullModeFlags::NONE)
        };
        let res = (|| -> Result<ForwardPlusPipelines, String> {
            Ok(ForwardPlusPipelines {
                depth: mk(mod_z, &[], true, true, 0, false, vk::CullModeFlags::BACK)?,
                depth_nocull: mk(mod_z, &[], true, true, 0, false, vk::CullModeFlags::NONE)?,
                depth_nrm: mk(mod_zn, &[nrm_fmt], true, true, 0, false, vk::CullModeFlags::BACK)?,
                depth_nrm_nocull: mk(mod_zn, &[nrm_fmt], true, true, 0, false, vk::CullModeFlags::NONE)?,
                cull: Self::create_compute_pipeline(dev, FORWARD_PLUS_CULL_SPV)?,
                opaque_sdr: mk(mod_fp, &[color_fmt], true, false, 0, false, vk::CullModeFlags::BACK)?,
                opaque_sdr_nocull: mk(mod_fp, &[color_fmt], true, false, 0, false, vk::CullModeFlags::NONE)?,
                opaque_hdr: mk(mod_fp, &[hdr_fmt], true, false, 0, false, vk::CullModeFlags::BACK)?,
                opaque_hdr_nocull: mk(mod_fp, &[hdr_fmt], true, false, 0, false, vk::CullModeFlags::NONE)?,
                trans_fwd_sdr: mk_tr(color_fmt, true, 1, true)?,
                trans_add_sdr: mk_tr(color_fmt, true, 3, true)?,
                trans_mul_sdr: mk_tr(color_fmt, true, 2, true)?,
                trans_fwd_nodepth_sdr: mk_tr(color_fmt, false, 1, false)?,
                trans_add_nodepth_sdr: mk_tr(color_fmt, false, 3, false)?,
                trans_mul_nodepth_sdr: mk_tr(color_fmt, false, 2, false)?,
                trans_fwd_hdr: mk_tr(hdr_fmt, true, 1, true)?,
                trans_add_hdr: mk_tr(hdr_fmt, true, 3, true)?,
                trans_mul_hdr: mk_tr(hdr_fmt, true, 2, true)?,
                trans_fwd_nodepth_hdr: mk_tr(hdr_fmt, false, 1, false)?,
                trans_add_nodepth_hdr: mk_tr(hdr_fmt, false, 3, false)?,
                trans_mul_nodepth_hdr: mk_tr(hdr_fmt, false, 2, false)?,
            })
        })();
        unsafe {
            for m in [mod_z, mod_zn, mod_fp, mod_tr] {
                dev.destroy_shader_module(m, None);
            }
        }
        self.fplus_pipes = Some(res?);
        self.fplus_msaa_built = msaa_samples;
        Ok(())
    }

    fn destroy_forward_plus_pipelines(&mut self) {
        if let Some(fp) = self.fplus_pipes.take() {
            unsafe {
                for p in [
                    fp.depth, fp.depth_nocull, fp.depth_nrm, fp.depth_nrm_nocull, fp.cull,
                    fp.opaque_sdr, fp.opaque_sdr_nocull, fp.opaque_hdr, fp.opaque_hdr_nocull,
                    fp.trans_fwd_sdr, fp.trans_add_sdr, fp.trans_mul_sdr,
                    fp.trans_fwd_nodepth_sdr, fp.trans_add_nodepth_sdr, fp.trans_mul_nodepth_sdr,
                    fp.trans_fwd_hdr, fp.trans_add_hdr, fp.trans_mul_hdr,
                    fp.trans_fwd_nodepth_hdr, fp.trans_add_nodepth_hdr, fp.trans_mul_nodepth_hdr,
                ] {
                    self.device.destroy_pipeline(p, None);
                }
            }
        }
    }

    fn rebuild_msaa_attachments(
        &mut self,
        w: u32,
        h: u32,
        sample_flag: vk::SampleCountFlags,
    ) -> Result<(), String> {
        let old_sdr = self.msaa_color_sdr.take();
        let old_hdr = self.msaa_color_hdr.take();
        let old_nrm = self.msaa_normal.take();
        let old_dep = self.msaa_depth.take();

        let dep_slot = match &old_dep {
            Some(d) => d.heap_idx,
            None => self.alloc_resource_slot()?,
        };
        let nrm_slot = match &old_nrm {
            Some(n) => n.heap_idx,
            None => self.alloc_resource_slot()?,
        };
        let (sc_img, sc_mem, sc_view, _) = Self::create_attachment_image_msaa(
            &self.device, &self.mem_props, w, h, vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::ImageAspectFlags::COLOR, sample_flag,
        )?;
        let (hc_img, hc_mem, hc_view, _) = Self::create_attachment_image_msaa(
            &self.device, &self.mem_props, w, h, vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::ImageAspectFlags::COLOR, sample_flag,
        )?;
        let (mn_img, mn_mem, mn_view, mn_ivci) = Self::create_attachment_image_msaa(
            &self.device, &self.mem_props, w, h, vk::Format::A2B10G10R10_UNORM_PACK32,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR, sample_flag,
        )?;
        let (d_img, d_mem, d_view, d_ivci) = Self::create_attachment_image_msaa(
            &self.device, &self.mem_props, w, h, vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH, sample_flag,
        )?;
        write_image_descriptor(
            &self.device, &self.heap_fn, self.resource_heap.mapped, self.resource_stride,
            nrm_slot, &mn_ivci, vk::DescriptorType::SAMPLED_IMAGE, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        write_image_descriptor(
            &self.device, &self.heap_fn, self.resource_heap.mapped, self.resource_stride,
            dep_slot, &d_ivci, vk::DescriptorType::SAMPLED_IMAGE, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        self.msaa_color_sdr = Some(AttachmentImg { image: sc_img, memory: sc_mem, view: sc_view, heap_idx: 0, uav_heap_idx: 0 });
        self.msaa_color_hdr = Some(AttachmentImg { image: hc_img, memory: hc_mem, view: hc_view, heap_idx: 0, uav_heap_idx: 0 });
        self.msaa_normal = Some(AttachmentImg { image: mn_img, memory: mn_mem, view: mn_view, heap_idx: nrm_slot, uav_heap_idx: 0 });
        self.msaa_depth = Some(AttachmentImg { image: d_img, memory: d_mem, view: d_view, heap_idx: dep_slot, uav_heap_idx: 0 });
        unsafe {
            for a in [old_sdr, old_hdr, old_nrm, old_dep].into_iter().flatten() {
                destroy_attachment(&self.device, &a);
            }
        }
        Ok(())
    }
    #[inline]
    fn sample_count_flag(samples: u32) -> vk::SampleCountFlags {
        match samples {
            8 => vk::SampleCountFlags::TYPE_8,
            4 => vk::SampleCountFlags::TYPE_4,
            _ => vk::SampleCountFlags::TYPE_1,
        }
    }

    #[inline]
    fn alloc_resource_slot(&mut self) -> Result<u32, String> {
        if let Some(slot) = self.free_resource_slots.pop() {
            return Ok(slot);
        }
        if self.next_resource_slot >= self.max_resource_slots {
            return Err("resource descriptor heap exhausted".into());
        }
        let slot = self.next_resource_slot;
        self.next_resource_slot += 1;
        Ok(slot)
    }

    /// Waits for all in-flight GPU work on the timeline semaphore to finish.
    pub fn wait_idle(&self) -> Result<(), String> {
        if self.timeline_value > 0 {
            self.wait_timeline(self.timeline_value)?;
        }
        Ok(())
    }

    /// Reclaims VRAM slices of all retired meshes whose GPU timeline value has completed.
    pub fn reclaim_retired_meshes(&mut self, completed_val: u64) {
        let mut i = 0;
        while i < self.pending_mesh_frees.len() {
            if self.pending_mesh_frees[i].0 <= completed_val {
                let (_, gm) = self.pending_mesh_frees.swap_remove(i);
                self.mesh_vb_alloc.free(gm.vb_alloc.0, gm.vb_alloc.1);
                self.mesh_vb_alloc.free(gm.skin_alloc.0, gm.skin_alloc.1);
                if gm.is_u16 {
                    self.mesh_ib16_alloc.free(gm.ib_alloc.0, gm.ib_alloc.1);
                } else {
                    self.mesh_ib32_alloc.free(gm.ib_alloc.0, gm.ib_alloc.1);
                }
            } else {
                i += 1;
            }
        }
    }

    #[inline]
    pub fn retain_mesh(&mut self, id: usize) {
        if let Some(rc) = self.mesh_refcounts.get_mut(id)
            && *rc > 0
        {
            *rc = rc.saturating_add(1);
        }
    }

    /// Decrements mesh refcount; once 0, schedules its VB/IB VRAM for reuse after in-flight frames finish.
    pub fn release_mesh(&mut self, id: usize) {
        let Some(rc) = self.mesh_refcounts.get_mut(id) else {
            return;
        };
        if *rc == 0 {
            return;
        }
        *rc -= 1;
        if *rc == 0 {
            let old = std::mem::take(&mut self.meshes[id]);
            self.free_mesh_ids.push(id);
            if old.vb_alloc.1 > 0 || old.skin_alloc.1 > 0 || old.ib_alloc.1 > 0 {
                if self.timeline_value == 0 {
                    self.mesh_vb_alloc.free(old.vb_alloc.0, old.vb_alloc.1);
                    self.mesh_vb_alloc.free(old.skin_alloc.0, old.skin_alloc.1);
                    if old.is_u16 {
                        self.mesh_ib16_alloc.free(old.ib_alloc.0, old.ib_alloc.1);
                    } else {
                        self.mesh_ib32_alloc.free(old.ib_alloc.0, old.ib_alloc.1);
                    }
                } else {
                    self.pending_mesh_frees.push((self.timeline_value, old));
                }
            }
        }
    }

    /// Resets all mesh VRAM megabuffers cleanly (called by `ClearWorld` when starting a new game).
    pub fn reset_mesh_arenas(&mut self) {
        let _ = self.wait_idle();
        // Drop any queued draws from earlier in the same frame that could reference freed meshes.
        self.draw_queue.clear();
        self.deferred_ctx = None;
        self.deferred_lights.clear();
        self.meshes.clear();
        self.mesh_refcounts.clear();
        self.free_mesh_ids.clear();
        self.pending_mesh_frees.clear();
        self.mesh_vb_alloc.reset();
        self.mesh_ib16_alloc.reset();
        self.mesh_ib32_alloc.reset();
    }

    /// Frees all 3D world GPU textures not in `keep_ids` and recycles their descriptor heap slots.
    pub fn free_unused_textures(&mut self, keep_ids: &std::collections::HashSet<usize>) {
        let _ = self.wait_idle();
        // Clear any queued draws referencing soon-to-be-freed textures.
        self.draw_queue.clear();
        self.deferred_ctx = None;
        let white_off = (self.white_tex_idx as usize) * self.resource_stride;
        for i in self.reserved_textures_end..self.textures.len() {
            if keep_ids.contains(&i) {
                continue;
            }
            if let Some(tex) = self.textures[i].take() {
                // Overwrite the freed descriptor heap slot with the valid white_tex descriptor
                // BEFORE destroying the VkImage so a stale heap_idx can never GPU page-fault.
                let dst_off = (tex.heap_idx as usize) * self.resource_stride;
                if !self.resource_heap.mapped.is_null() && dst_off != white_off {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.resource_heap.mapped.add(white_off),
                            self.resource_heap.mapped.add(dst_off),
                            self.resource_stride,
                        );
                    }
                }
                unsafe {
                    self.device.destroy_image_view(tex.view, None);
                    self.device.destroy_image(tex.image, None);
                    self.device.free_memory(tex.memory, None);
                }
                self.free_resource_slots.push(tex.heap_idx);
            }
        }
    }

    fn insert_gpu_mesh(&mut self, gm: GpuMesh) -> usize {
        if let Some(id) = self.free_mesh_ids.pop() {
            self.meshes[id] = gm;
            self.mesh_refcounts[id] = 1;
            id
        } else {
            let id = self.meshes.len();
            self.meshes.push(gm);
            self.mesh_refcounts.push(1);
            id
        }
    }

    fn alloc_vb_slice(&mut self, bytes: usize) -> Result<usize, String> {
        if let Some(off) = self.mesh_vb_alloc.alloc(bytes, 16) {
            return Ok(off);
        }
        if !self.pending_mesh_frees.is_empty() {
            self.wait_idle()?;
            self.reclaim_retired_meshes(u64::MAX);
            if let Some(off) = self.mesh_vb_alloc.alloc(bytes, 16) {
                return Ok(off);
            }
        }
        Err(format!(
            "mesh_vb_arena out of memory (requested {bytes}B, capacity {}MB)",
            MESH_VB_ARENA_BYTES / (1024 * 1024)
        ))
    }

    fn alloc_ib_slice(&mut self, bytes: usize, is_u16: bool) -> Result<usize, String> {
        let alloc = if is_u16 {
            &mut self.mesh_ib16_alloc
        } else {
            &mut self.mesh_ib32_alloc
        };
        if let Some(off) = alloc.alloc(bytes, 4) {
            return Ok(off);
        }
        if !self.pending_mesh_frees.is_empty() {
            self.wait_idle()?;
            self.reclaim_retired_meshes(u64::MAX);
            let alloc = if is_u16 {
                &mut self.mesh_ib16_alloc
            } else {
                &mut self.mesh_ib32_alloc
            };
            if let Some(off) = alloc.alloc(bytes, 4) {
                return Ok(off);
            }
        }
        Err(format!(
            "mesh_ib{}_arena out of memory (requested {bytes}B)",
            if is_u16 { "16" } else { "32" }
        ))
    }

    pub fn set_logical_size(&mut self, w: u32, h: u32) {
        self.logical_w = w.max(1);
        self.logical_h = h.max(1);
    }

    pub fn set_window_title(&self, title: &str) {
        if let Some(p) = &self.presenter {
            p.set_title(title);
        }
    }

    /// Resizes Color + 3-MRT Deferred G-Buffer + Depth render targets natively on `Graphics3D(w, h)`
    /// and updates their existing Resource Descriptor Heap slots in-place.
    pub fn resize_targets(&mut self, w: u32, h: u32) -> Result<(), String> {
        let nw = w.clamp(64, 4096);
        let nh = h.clamp(64, 4096);
        self.logical_w = nw;
        self.logical_h = nh;
        if nw == self.width && nh == self.height {
            return Ok(());
        }
        unsafe { let _ = self.device.device_wait_idle(); }

        let slots = [
            (self.color_att.heap_idx, self.color_att.uav_heap_idx),
            (self.prev_color_att.heap_idx, 0),
            (self.gbuf_albedo.heap_idx, 0),
            (self.gbuf_normal.heap_idx, 0),
            (self.gbuf_emissive.heap_idx, 0),
            (self.depth_att.heap_idx, 0),
            (self.ssao_a.heap_idx, 0),
            (self.ssao_b.heap_idx, 0),
            (self.hdr_color_att.heap_idx, 0),
            (self.bloom_a.heap_idx, 0),
            (self.bloom_b.heap_idx, 0),
            (self.aa_scratch.heap_idx, self.aa_scratch.uav_heap_idx),
            (self.aa_luma_edges.heap_idx, self.aa_luma_edges.uav_heap_idx),
            (self.aa_smaa_blend.heap_idx, self.aa_smaa_blend.uav_heap_idx),
        ];
        let mut rebuilt = Vec::with_capacity(14);
        for (&(aw, ah, fmt, usage, aspect), &(slot, uav_slot)) in
            base_attachment_specs(nw, nh).iter().zip(slots.iter())
        {
            let (image, memory, view, ivci) = Self::create_attachment_image(
                &self.device, &self.mem_props, aw, ah, fmt, usage, aspect,
            )?;
            write_image_descriptor(
                &self.device, &self.heap_fn, self.resource_heap.mapped, self.resource_stride,
                slot, &ivci, vk::DescriptorType::SAMPLED_IMAGE, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )?;
            if usage.contains(vk::ImageUsageFlags::STORAGE) {
                write_image_descriptor(
                    &self.device, &self.heap_fn, self.resource_heap.mapped, self.resource_stride,
                    uav_slot, &ivci, vk::DescriptorType::STORAGE_IMAGE, vk::ImageLayout::GENERAL,
                )?;
            }
            rebuilt.push(AttachmentImg { image, memory, view, heap_idx: slot, uav_heap_idx: uav_slot });
        }
        let mut it = rebuilt.into_iter();
        let old = [
            std::mem::replace(&mut self.color_att, it.next().unwrap()),
            std::mem::replace(&mut self.prev_color_att, it.next().unwrap()),
            std::mem::replace(&mut self.gbuf_albedo, it.next().unwrap()),
            std::mem::replace(&mut self.gbuf_normal, it.next().unwrap()),
            std::mem::replace(&mut self.gbuf_emissive, it.next().unwrap()),
            std::mem::replace(&mut self.depth_att, it.next().unwrap()),
            std::mem::replace(&mut self.ssao_a, it.next().unwrap()),
            std::mem::replace(&mut self.ssao_b, it.next().unwrap()),
            std::mem::replace(&mut self.hdr_color_att, it.next().unwrap()),
            std::mem::replace(&mut self.bloom_a, it.next().unwrap()),
            std::mem::replace(&mut self.bloom_b, it.next().unwrap()),
            std::mem::replace(&mut self.aa_scratch, it.next().unwrap()),
            std::mem::replace(&mut self.aa_luma_edges, it.next().unwrap()),
            std::mem::replace(&mut self.aa_smaa_blend, it.next().unwrap()),
        ];
        unsafe {
            for a in &old {
                destroy_attachment(&self.device, a);
            }
        }
        if self.msaa_samples > 1 && self.msaa_depth.is_some() {
            let sf = Self::sample_count_flag(self.msaa_samples);
            self.rebuild_msaa_attachments(nw, nh, sf)?;
        }
        if let Some(rb) = self.readback_buf.take() {
            unsafe { destroy_buffer(&self.device, &rb); }
        }
        self.width = nw;
        self.height = nh;
        Ok(())
    }

    pub fn pump_window_events(&mut self, input: &mut InputState) {
        if let Some(p) = &mut self.presenter {
            p.pump_events(input, (self.logical_w, self.logical_h));
        }
    }

    fn create_mapped_buffer(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        prefer_rebar: bool,
    ) -> Result<(GpuBuffer, bool), String> {
        let bci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&bci, None) }
            .map_err(|e| format!("create_buffer: {e}"))?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let host_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (mem_idx, is_rebar) = if prefer_rebar {
            match find_memory_type(
                mem_props,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL | host_flags,
            ) {
                Ok(idx) => (idx, true),
                Err(_) => (find_memory_type(mem_props, req.memory_type_bits, host_flags)?, false),
            }
        } else {
            (find_memory_type(mem_props, req.memory_type_bits, host_flags)?, false)
        };
        let mut alloc_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx)
            .push_next(&mut alloc_flags);
        let memory = unsafe { device.allocate_memory(&mai, None) }
            .map_err(|e| format!("allocate_memory: {e}"))?;
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("bind_buffer_memory: {e}"))?;
        let mapped = unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("map_memory: {e}"))? as *mut u8;
        let device_addr = unsafe {
            device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        Ok((GpuBuffer { buffer, memory, size, device_addr, mapped }, is_rebar))
    }

    fn create_host_buffer(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer, String> {
        Ok(Self::create_mapped_buffer(device, mem_props, size, usage, false)?.0)
    }

    /// Allocates a static GPU arena preferring ReBAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`)
    /// for full GDDR7 GPU read bandwidth with zero-copy CPU memcpy, falling back to host-visible memory.
    fn create_vram_arena(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<(GpuBuffer, bool), String> {
        Self::create_mapped_buffer(device, mem_props, size, usage, true)
    }

    fn create_attachment_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<
        (
            vk::Image,
            vk::DeviceMemory,
            vk::ImageView,
            vk::ImageViewCreateInfo<'static>,
        ),
        String,
    > {
        Self::create_attachment_image_msaa(
            device,
            mem_props,
            width,
            height,
            format,
            usage,
            aspect,
            vk::SampleCountFlags::TYPE_1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_attachment_image_msaa(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        samples: vk::SampleCountFlags,
    ) -> Result<
        (
            vk::Image,
            vk::DeviceMemory,
            vk::ImageView,
            vk::ImageViewCreateInfo<'static>,
        ),
        String,
    > {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image =
            unsafe { device.create_image(&ici, None) }.map_err(|e| format!("create_image: {e}"))?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_idx = find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        let memory = unsafe { device.allocate_memory(&mai, None) }
            .map_err(|e| format!("allocate_memory(img): {e}"))?;
        unsafe { device.bind_image_memory(image, memory, 0) }
            .map_err(|e| format!("bind_image_memory: {e}"))?;
        let ivci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&ivci, None) }
            .map_err(|e| format!("create_image_view: {e}"))?;
        Ok((image, memory, view, ivci))
    }

    /// Full graphics pipeline builder supporting MSAA sample counts, custom depth-write/compare,
    /// and blend modes: `0 = opaque`, `1 = alpha`, `2 = multiply`, `3 = additive`.
    #[allow(clippy::too_many_arguments)]
    fn create_heap_pipeline_ex(
        device: &ash::Device,
        spv_bytes: &[u8],
        color_fmts: &[vk::Format],
        depth_fmt: Option<vk::Format>,
        depth_test: bool,
        depth_write: bool,
        depth_compare: vk::CompareOp,
        blend_mode: u8,
        depth_bias: bool,
        cull_mode: vk::CullModeFlags,
        samples: vk::SampleCountFlags,
    ) -> Result<vk::Pipeline, String> {
        let module = create_shader_module(device, spv_bytes)?;
        let res = Self::create_heap_pipeline_from_module(
            device, module, color_fmts, depth_fmt, depth_test, depth_write,
            depth_compare, blend_mode, depth_bias, cull_mode, samples,
        );
        unsafe { device.destroy_shader_module(module, None) };
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn create_heap_pipeline_from_module(
        device: &ash::Device,
        module: vk::ShaderModule,
        color_fmts: &[vk::Format],
        depth_fmt: Option<vk::Format>,
        depth_test: bool,
        depth_write: bool,
        depth_compare: vk::CompareOp,
        blend_mode: u8,
        depth_bias: bool,
        cull_mode: vk::CullModeFlags,
        samples: vk::SampleCountFlags,
    ) -> Result<vk::Pipeline, String> {
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vsMain"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"fsMain"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(cull_mode)
            .front_face(vk::FrontFace::CLOCKWISE)
            .depth_bias_enable(depth_bias)
            // Reversed-Z: larger depth is CLOSER to camera, so positive bias lifts decals cleanly off walls!
            .depth_bias_constant_factor(if depth_bias { 3.0 } else { 0.0 })
            .depth_bias_slope_factor(if depth_bias { 1.5 } else { 0.0 })
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_test)
            .depth_write_enable(depth_write)
            .depth_compare_op(depth_compare);
        let blend_att = match blend_mode {
            3 => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            2 => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
                .dst_color_blend_factor(vk::BlendFactor::ZERO)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            1 => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            _ => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        };
        debug_assert!(color_fmts.len() <= 4);
        let blend_arr = [blend_att; 4];
        let cb = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&blend_arr[..color_fmts.len()]);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let mut rendering_ci =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(color_fmts);
        if let Some(df) = depth_fmt {
            rendering_ci = rendering_ci.depth_attachment_format(df);
        }
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT);
        let gp_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(vk::PipelineLayout::null())
            .push_next(&mut rendering_ci)
            .push_next(&mut flags2);

        let pipe = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &[gp_ci], None)
        }
        .map_err(|(_, e)| format!("create_graphics_pipelines(descriptor_heap): {e}"))?[0];
        Ok(pipe)
    }

    fn create_compute_pipeline(
        device: &ash::Device,
        spv_bytes: &[u8],
    ) -> Result<vk::Pipeline, String> {
        let module = create_shader_module(device, spv_bytes)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT);
        let cp_ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(vk::PipelineLayout::null())
            .push_next(&mut flags2);
        let res = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_ci], None)
        }
        .map_err(|(_, e)| format!("create_compute_pipelines: {e}"));
        unsafe { device.destroy_shader_module(module, None) };
        Ok(res?[0])
    }

    fn write_scratch_in_range<T: Copy>(&mut self, val: &T, base: usize, end: usize) -> u64 {
        let size = std::mem::size_of::<T>();
        let off = align_up(self.scratch_cursor, 16);
        let off = if off + size > end { base } else { off };
        unsafe {
            std::ptr::copy_nonoverlapping(
                (val as *const T).cast::<u8>(),
                self.scratch.mapped.add(off),
                size,
            );
        }
        self.scratch_cursor = off + size;
        self.scratch.device_addr + off as u64
    }

    fn write_scratch_slice_raw<T: Copy>(
        cursor: &mut usize,
        scratch: &GpuBuffer,
        slice: &[T],
        base: usize,
        end: usize,
    ) -> u64 {
        if slice.is_empty() {
            return 0;
        }
        let size = std::mem::size_of_val(slice);
        let off = align_up(*cursor, 16);
        let off = if off + size > end { base } else { off };
        unsafe {
            std::ptr::copy_nonoverlapping(
                slice.as_ptr().cast::<u8>(),
                scratch.mapped.add(off),
                size,
            );
        }
        *cursor = off + size;
        scratch.device_addr + off as u64
    }

    fn wait_timeline(&self, value: u64) -> Result<(), String> {
        if value == 0 {
            return Ok(());
        }
        let sems = [self.timeline_sem];
        let vals = [value];
        let wi = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.wait_semaphores(&wi, u64::MAX) }
            .map_err(|e| format!("wait_semaphores(timeline={value}): {e}"))
    }

    /// Submits a synchronous one-shot upload/readback command buffer using the Timeline Semaphore + `vkQueueSubmit2`.
    fn run_one_shot<F: FnOnce(&ash::Device, vk::CommandBuffer)>(&mut self, f: F) -> Result<(), String> {
        // Wait for any prior GPU work so upload_cb and shared images are idle.
        self.wait_timeline(self.timeline_value)?;
        let cb = self.upload_cb;
        unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_cb: {e}"))?;
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_cb: {e}"))?;
        }
        f(&self.device, cb);
        self.timeline_value += 1;
        let sig_val = self.timeline_value;
        unsafe {
            self.device
                .end_command_buffer(cb)
                .map_err(|e| format!("end_cb: {e}"))?;
            let cb_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let sig_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_sem)
                .value(sig_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let sub = vk::SubmitInfo2::default()
                .command_buffer_infos(&cb_infos)
                .signal_semaphore_infos(&sig_infos);
            self.device
                .queue_submit2(self.queue, &[sub], vk::Fence::null())
                .map_err(|e| format!("queue_submit2(one_shot): {e}"))?;
        }
        self.wait_timeline(sig_val)
    }

    pub fn upload_rgba_compressed(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
        bc_format: BcFormat,
        generate_mips: bool,
    ) -> Result<usize, String> {
        let comp = compress_rgba_with_mips(width, height, rgba, bc_format, generate_mips);
        let mut mips = Vec::with_capacity(comp.mips.len());
        let mut blob = Vec::new();
        for m in &comp.mips {
            let off = blob.len();
            blob.extend_from_slice(&m.data);
            mips.push((m.width, m.height, off, m.data.len()));
        }
        self.upload_precompressed_bcn(comp.width, comp.height, comp.format, &mips, &blob)
    }

    /// Uploads pre-compressed BC1/BC5/BC7 mipchains directly from an `mmap`-backed `.uerpak`
    /// without any CPU PNG decoding or BCn block compression!
    #[allow(clippy::too_many_arguments)]
    fn upload_device_image(
        &mut self,
        width: u32,
        height: u32,
        vk_fmt: vk::Format,
        mip_levels: u32,
        array_layers: u32,
        is_cube: bool,
        bc_format: Option<BcFormat>,
        staging: GpuBuffer,
        copy_regions: &[vk::BufferImageCopy],
        dst_stage: vk::PipelineStageFlags2,
    ) -> Result<usize, String> {
        let mut ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_fmt)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if is_cube {
            ici = ici.flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
        }
        let image = unsafe { self.device.create_image(&ici, None) }
            .map_err(|e| format!("create_image: {e}"))?;
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let mem_idx = find_memory_type(
            &self.mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
        }
        .map_err(|e| format!("allocate_memory(img): {e}"))?;
        unsafe { self.device.bind_image_memory(image, memory, 0) }
            .map_err(|e| format!("bind_image_memory(img): {e}"))?;

        let sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: array_layers,
        };
        let upload_res = self.run_one_shot(|dev, cb| unsafe {
            cmd_img_barriers(
                dev,
                cb,
                &[img_bar(
                    image,
                    sub,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::empty(),
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                )],
            );
            dev.cmd_copy_buffer_to_image(
                cb,
                staging.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                copy_regions,
            );
            cmd_img_barriers(
                dev,
                cb,
                &[img_bar(
                    image,
                    sub,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )],
            );
        });
        unsafe { destroy_buffer(&self.device, &staging); }
        upload_res?;

        let ivci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(if is_cube { vk::ImageViewType::CUBE } else { vk::ImageViewType::TYPE_2D })
            .format(vk_fmt)
            .subresource_range(sub);
        let view = unsafe { self.device.create_image_view(&ivci, None) }
            .map_err(|e| format!("create_image_view: {e}"))?;
        let slot = self.alloc_resource_slot()?;
        write_image_descriptor(
            &self.device,
            &self.heap_fn,
            self.resource_heap.mapped,
            self.resource_stride,
            slot,
            &ivci,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        if bc_format.is_some() {
            self.total_bc_compressed += 1;
        }
        let id = self.textures.len();
        self.textures.push(Some(GpuTexture {
            image,
            memory,
            view,
            format: vk_fmt,
            width,
            height,
            mip_levels,
            heap_idx: slot,
            bc_format,
        }));
        Ok(id)
    }

    /// Uploads pre-compressed BC1/BC5/BC7 mipchains directly from an `mmap`-backed `.uerpak`
    /// without any CPU PNG decoding or BCn block compression!
    pub fn upload_precompressed_bcn(
        &mut self,
        width: u32,
        height: u32,
        bc_format: BcFormat,
        mips: &[(u32, u32, usize, usize)],
        bc_blob: &[u8],
    ) -> Result<usize, String> {
        if self.free_resource_slots.is_empty() && self.next_resource_slot >= self.max_resource_slots {
            return Err("resource descriptor heap exhausted".into());
        }
        if mips.is_empty() {
            return Err("empty BCn mipchain".into());
        }
        let total_bytes: usize = mips.iter().map(|m| m.3).sum();
        let staging = Self::create_host_buffer(
            &self.device,
            &self.mem_props,
            total_bytes.max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let mut copy_regions = Vec::with_capacity(mips.len());
        let mut cursor = 0usize;
        for (lvl, &(mw, mh, off, len)) in mips.iter().enumerate() {
            if off + len > bc_blob.len() {
                unsafe { destroy_buffer(&self.device, &staging); }
                return Err("BCn mip slice out of bounds".into());
            }
            unsafe {
                std::ptr::copy_nonoverlapping(bc_blob.as_ptr().add(off), staging.mapped.add(cursor), len);
            }
            copy_regions.push(vk::BufferImageCopy {
                buffer_offset: cursor as vk::DeviceSize,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: lvl as u32,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D { width: mw, height: mh, depth: 1 },
            });
            cursor += len;
        }
        self.upload_device_image(
            width,
            height,
            bc_format.vk_format(),
            mips.len() as u32,
            1,
            false,
            Some(bc_format),
            staging,
            &copy_regions,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
        )
    }

    /// Uploads an uncompressed 2D lookup texture (e.g. SMAA `AreaTex` R8G8_UNORM, `SearchTex` R8_UNORM).
    fn upload_raw_2d_unorm(
        &mut self,
        width: u32,
        height: u32,
        vk_fmt: vk::Format,
        bytes: &[u8],
    ) -> Result<usize, String> {
        if self.free_resource_slots.is_empty() && self.next_resource_slot >= self.max_resource_slots {
            return Err("resource descriptor heap exhausted".into());
        }
        let staging = Self::create_host_buffer(
            &self.device,
            &self.mem_props,
            bytes.len().max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, bytes.len());
        }
        let copy_reg = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width, height, depth: 1 },
        };
        self.upload_device_image(
            width,
            height,
            vk_fmt,
            1,
            1,
            false,
            None,
            staging,
            &[copy_reg],
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
    }

    /// Uploads a Blitz3D cubemap (`6x1` horizontal strip or square fallback) as a real mipmapped
    /// BC1 `VK_IMAGE_VIEW_TYPE_CUBE` texture in the Vulkan 1.4 resource descriptor heap.
    pub fn upload_cubemap_strip(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<usize, String> {
        if self.free_resource_slots.is_empty() && self.next_resource_slot >= self.max_resource_slots {
            return Err("resource descriptor heap exhausted".into());
        }
        let is_strip = width == height * 6 && height >= 4;
        let src_face = if is_strip { height } else { width.min(height).max(4) };
        let face_dim = src_face.min(256).max(4).next_power_of_two().min(256);
        // Blitz3D 6x1 cubemap strip order: [0:-X, 1:+Z, 2:+X, 3:-Z, 4:+Y, 5:-Y]
        // Vulkan cube array layer order:   [0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z]
        const B3D_FOR_VK_LAYER: [usize; 6] = [2, 0, 4, 5, 1, 3];

        let mut face_comps = Vec::with_capacity(6);
        let mut total_bytes = 0usize;
        for &b3d_face in &B3D_FOR_VK_LAYER {
            let face_rgba = if is_strip {
                let mut raw = vec![0u8; (src_face * src_face * 4) as usize];
                let x_off = b3d_face * src_face as usize;
                let row_bytes = src_face as usize * 4;
                for y in 0..src_face as usize {
                    let src_row = (y * width as usize + x_off) * 4;
                    raw[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(&rgba[src_row..src_row + row_bytes]);
                }
                if src_face != face_dim {
                    let img = image::RgbaImage::from_raw(src_face, src_face, raw).unwrap();
                    image::imageops::resize(&img, face_dim, face_dim, image::imageops::FilterType::Triangle).into_raw()
                } else {
                    raw
                }
            } else if width == face_dim && height == face_dim {
                rgba.to_vec()
            } else {
                let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
                    .unwrap_or_else(|| image::RgbaImage::new(face_dim, face_dim));
                image::imageops::resize(&img, face_dim, face_dim, image::imageops::FilterType::Triangle).into_raw()
            };
            let comp = compress_rgba_with_mips(face_dim, face_dim, &face_rgba, BcFormat::Bc1, true);
            total_bytes += comp.mips.iter().map(|m| m.data.len()).sum::<usize>();
            face_comps.push(comp);
        }
        let mip_levels = face_comps[0].mips.len() as u32;
        let staging = Self::create_host_buffer(
            &self.device,
            &self.mem_props,
            total_bytes.max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let mut copy_regions = Vec::with_capacity(6 * mip_levels as usize);
        let mut cursor = 0usize;
        for (layer, comp) in face_comps.iter().enumerate() {
            for (lvl, mip) in comp.mips.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(mip.data.as_ptr(), staging.mapped.add(cursor), mip.data.len());
                }
                copy_regions.push(vk::BufferImageCopy {
                    buffer_offset: cursor as vk::DeviceSize,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: lvl as u32,
                        base_array_layer: layer as u32,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: mip.width, height: mip.height, depth: 1 },
                });
                cursor += mip.data.len();
            }
        }
        self.upload_device_image(
            face_dim,
            face_dim,
            BcFormat::Bc1.vk_format(),
            mip_levels,
            6,
            true,
            Some(BcFormat::Bc1),
            staging,
            &copy_regions,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
        )
    }

    /// Writes a frame's bone palette (`mat4[]`) into the per-frame GPU bone scratch ring and returns its GPU address.
    pub fn write_bone_matrices(&mut self, mats: &[[f32; 16]]) -> u64 {
        if mats.is_empty() {
            return 0;
        }
        let slot_idx = (self.frames_rendered as usize) % FRAMES_IN_FLIGHT;
        let base = slot_idx * BONE_SCRATCH_PER_FRAME;
        let end = base + BONE_SCRATCH_PER_FRAME;
        let bytes = std::mem::size_of_val(mats);
        let mut off = align_up(self.bone_scratch_cursor, 16);
        if off < base || off + bytes > end {
            off = base;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                mats.as_ptr().cast::<u8>(),
                self.bone_scratch.mapped.add(off),
                bytes,
            );
        }
        self.bone_scratch_cursor = off + bytes;
        self.bone_scratch.device_addr + off as u64
    }

    /// Quantizes vertices to 28B `PackedVertex3D`, runs full `meshopt` optimization
    /// (dedup remap -> vertex cache -> overdraw -> vertex fetch), preserves aligned per-vertex
    /// GPU skinning weights when present, packs 16-bit indices when `verts <= 65535`,
    /// and sub-allocates into static VRAM megabuffers (zero per-mesh ioctls!).
    pub fn upload_mesh(
        &mut self,
        verts: &[Vertex3D],
        indices: &[u32],
        skin_weights: &[[u32; 2]],
    ) -> Result<usize, String> {
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct SkinnedPacked {
            v: PackedVertex3D,
            skin: [u32; 2],
        }
        impl meshopt::DecodePosition for SkinnedPacked {
            #[inline]
            fn decode_position(&self) -> [f32; 3] {
                self.v.pos
            }
        }

        let orig_verts = verts.len();
        let raw_indices: Vec<u32> = if !indices.is_empty() {
            indices.to_vec()
        } else {
            (0..orig_verts as u32).collect()
        };
        let orig_indices = raw_indices.len();
        if orig_verts == 0 || orig_indices == 0 {
            return Ok(self.insert_gpu_mesh(GpuMesh {
                vertex_addr: self.mesh_vb_arena.device_addr,
                is_u16: true,
                ..Default::default()
            }));
        }

        let (opt_verts, opt_skin, opt_indices): (Vec<PackedVertex3D>, Vec<[u32; 2]>, Vec<u32>) =
            if skin_weights.len() == orig_verts {
                let raw_sk: Vec<SkinnedPacked> = verts
                    .iter()
                    .zip(skin_weights.iter())
                    .map(|(v, &s)| SkinnedPacked { v: PackedVertex3D::pack(v), skin: s })
                    .collect();
                let (opt_sk, opt_idx) = optimize_meshopt(raw_sk, raw_indices);
                let (ov, os) = opt_sk.into_iter().map(|s| (s.v, s.skin)).unzip();
                (ov, os, opt_idx)
            } else {
                let packed_raw: Vec<PackedVertex3D> = verts.iter().map(PackedVertex3D::pack).collect();
                let (opt_v, opt_idx) = optimize_meshopt(packed_raw, raw_indices);
                (opt_v, Vec::new(), opt_idx)
            };

        let is_u16 = opt_verts.len() <= u16::MAX as usize;
        let ibytes = opt_indices.len() * if is_u16 { 2 } else { 4 };
        self.commit_packed_mesh(
            &opt_verts,
            &opt_skin,
            is_u16,
            ibytes,
            opt_indices.len() as u32,
            orig_verts as u64,
            orig_indices as u64,
            |dst| unsafe {
                if is_u16 {
                    let out = dst.cast::<u16>();
                    for (i, &idx) in opt_indices.iter().enumerate() {
                        out.add(i).write(idx as u16);
                    }
                } else {
                    std::ptr::copy_nonoverlapping(opt_indices.as_ptr().cast::<u8>(), dst, ibytes);
                }
            },
        )
    }

    /// Zero-deserialization ReBAR upload for pre-meshopt-optimized `PackedVertex3D` + index bytes
    /// directly from an `mmap`-backed `.uerpak` container!
    pub fn upload_prepacked_mesh(
        &mut self,
        packed_verts: &[PackedVertex3D],
        skin_weights: &[[u32; 2]],
        idx_bytes: &[u8],
        is_u16: bool,
        index_count: u32,
    ) -> Result<usize, String> {
        if packed_verts.is_empty() || index_count == 0 {
            return Ok(self.insert_gpu_mesh(GpuMesh { is_u16: true, ..Default::default() }));
        }
        self.commit_packed_mesh(
            packed_verts,
            skin_weights,
            is_u16,
            idx_bytes.len(),
            index_count,
            packed_verts.len() as u64,
            index_count as u64,
            |dst| unsafe {
                std::ptr::copy_nonoverlapping(idx_bytes.as_ptr(), dst, idx_bytes.len());
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_packed_mesh<F: FnOnce(*mut u8)>(
        &mut self,
        packed_verts: &[PackedVertex3D],
        skin_weights: &[[u32; 2]],
        is_u16: bool,
        ibytes: usize,
        index_count: u32,
        orig_verts: u64,
        orig_indices: u64,
        write_indices: F,
    ) -> Result<usize, String> {
        let vbytes = std::mem::size_of_val(packed_verts);
        let voff = self.alloc_vb_slice(vbytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                packed_verts.as_ptr().cast::<u8>(),
                self.mesh_vb_arena.mapped.add(voff),
                vbytes,
            );
        }
        let vertex_addr = self.mesh_vb_arena.device_addr + voff as u64;

        let (skin_addr, skin_alloc) = if !skin_weights.is_empty() {
            let sbytes = std::mem::size_of_val(skin_weights);
            let soff = match self.alloc_vb_slice(sbytes) {
                Ok(o) => o,
                Err(e) => {
                    self.mesh_vb_alloc.free(voff, vbytes);
                    return Err(e);
                }
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    skin_weights.as_ptr().cast::<u8>(),
                    self.mesh_vb_arena.mapped.add(soff),
                    sbytes,
                );
            }
            (self.mesh_vb_arena.device_addr + soff as u64, (soff, sbytes))
        } else {
            (0, (0, 0))
        };

        let ib_off = match self.alloc_ib_slice(ibytes, is_u16) {
            Ok(o) => o,
            Err(e) => {
                self.mesh_vb_alloc.free(voff, vbytes);
                self.mesh_vb_alloc.free(skin_alloc.0, skin_alloc.1);
                return Err(e);
            }
        };
        let ib_ptr = unsafe {
            if is_u16 {
                self.mesh_ib16_arena.mapped.add(ib_off)
            } else {
                self.mesh_ib32_arena.mapped.add(ib_off)
            }
        };
        write_indices(ib_ptr);
        let first_index = (ib_off / if is_u16 { 2 } else { 4 }) as u32;

        self.prof.mesh_uploads += 1;
        self.prof.orig_verts += orig_verts;
        self.prof.opt_verts += packed_verts.len() as u64;
        self.prof.orig_indices += orig_indices;
        self.prof.opt_indices += index_count as u64;
        self.prof.vbuf_bytes += vbytes as u64;
        self.prof.ibuf_bytes += ibytes as u64;
        Ok(self.insert_gpu_mesh(GpuMesh {
            vertex_addr,
            skin_addr,
            first_index,
            index_count,
            vertex_count: packed_verts.len() as u32,
            is_u16,
            vb_alloc: (voff, vbytes),
            skin_alloc,
            ib_alloc: (ib_off, ibytes),
        }))
    }

    /// Renders one complete frame through:
    /// 1. Deferred 3-MRT G-Buffer pass (albedo+metallic, normal+roughness, emissive+ambient, depth)
    /// 2. Deferred PBR lighting resolve pass (sampling all 4 G-Buffer images from Resource Descriptor Heap
    ///    and reading `DeferredLight[]` via untyped GPU scratch pointer)
    /// 3. Forward transparent/additive 3D pass
    /// 4. 2D UI & PostFX overlays
    /// 5. Swapchain blit + present (if windowed) OR transfer-src ready for headless PNG readback.
    pub fn render_frame(&mut self) -> Result<(), String> {
        // 2 Frames in Flight: wait ONLY on the oldest slot's timeline semaphore value!
        let slot_idx = (self.frames_rendered as usize) % FRAMES_IN_FLIGHT;
        let prev_val = self.frames[slot_idx].completed_val;
        self.wait_timeline(prev_val)?;
        if prev_val > 0 {
            self.reclaim_retired_meshes(prev_val);
        }
        if prev_val > 0 && self.frames[slot_idx].ts_deferred && self.ts_period_ns > 0.0 {
            let mut ts = [0u64; 7];
            let qbase = (slot_idx * 7) as u32;
            let ok = unsafe {
                self.device.get_query_pool_results(
                    self.ts_pool,
                    qbase,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if ok.is_ok() && ts[6] >= ts[0] {
                let p = self.ts_period_ns;
                self.prof.ts_frames += 1;
                self.prof.gbuf_ns += ts[1].saturating_sub(ts[0]) as f64 * p;
                self.prof.shade_ns += ts[2].saturating_sub(ts[1]) as f64 * p;
                self.prof.trans_ns += ts[3].saturating_sub(ts[2]) as f64 * p;
                self.prof.aa_ns += ts[4].saturating_sub(ts[3]) as f64 * p;
                self.prof.ui_ns += ts[5].saturating_sub(ts[4]) as f64 * p;
                self.prof.total_ns += ts[6].saturating_sub(ts[0]) as f64 * p;
            }
        }

        let s_base = self.frames[slot_idx].scratch_base;
        let s_end = self.frames[slot_idx].scratch_end;
        self.scratch_cursor = s_base;

        // Zero-allocation reuse of per-frame staging vecs!
        self.scratch_opaque_u16_args.clear();
        self.scratch_opaque_u16_cmds.clear();
        self.scratch_opaque_u32_args.clear();
        self.scratch_opaque_u32_cmds.clear();
        self.scratch_opaque_nc_u16_args.clear();
        self.scratch_opaque_nc_u16_cmds.clear();
        self.scratch_opaque_nc_u32_args.clear();
        self.scratch_opaque_nc_u32_cmds.clear();
        self.scratch_trans.clear();
        self.scratch_overlays.clear();

        let draw_count = self.draw_queue.len();
        for i in 0..draw_count {
            match self.draw_queue[i] {
                QueuedDraw::Sprite2D(args) => {
                    let ptr = self.write_scratch_in_range(&args, s_base, s_end);
                    self.scratch_overlays.push((0, ptr));
                }
                QueuedDraw::Sprite2DAdd(args) => {
                    let ptr = self.write_scratch_in_range(&args, s_base, s_end);
                    self.scratch_overlays.push((2, ptr));
                }
                QueuedDraw::Sprite2DMul(args) => {
                    let ptr = self.write_scratch_in_range(&args, s_base, s_end);
                    self.scratch_overlays.push((3, ptr));
                }
                QueuedDraw::Mesh3D {
                    args,
                    first_index,
                    index_count,
                    is_u16,
                    order,
                    blend,
                    transparent,
                    double_sided,
                    ..
                } => {
                    if transparent || blend == 2 || blend == 3 || order < 0 {
                        let ptr = self.write_scratch_in_range(&args, s_base, s_end);
                        let bcode = if blend == 2 || blend == 3 { blend as u8 } else { 1u8 };
                        self.scratch_trans
                            .push((ptr, first_index, index_count, is_u16, bcode, order));
                    } else {
                        let cmd = vk::DrawIndexedIndirectCommand {
                            index_count,
                            instance_count: 1,
                            first_index,
                            vertex_offset: 0,
                            first_instance: 0,
                        };
                        match (double_sided, is_u16) {
                            (false, true) => {
                                self.scratch_opaque_u16_args.push(args);
                                self.scratch_opaque_u16_cmds.push(cmd);
                            }
                            (false, false) => {
                                self.scratch_opaque_u32_args.push(args);
                                self.scratch_opaque_u32_cmds.push(cmd);
                            }
                            (true, true) => {
                                self.scratch_opaque_nc_u16_args.push(args);
                                self.scratch_opaque_nc_u16_cmds.push(cmd);
                            }
                            (true, false) => {
                                self.scratch_opaque_nc_u32_args.push(args);
                                self.scratch_opaque_nc_u32_cmds.push(cmd);
                            }
                        }
                    }
                }
            }
        }
        self.draw_queue.clear();
        // Exact Blitz3D EntityOrder: higher order drawn first, negative overlays drawn last on top!
        if self.scratch_trans.len() > 1 {
            self.scratch_trans.sort_by(|a, b| b.5.cmp(&a.5));
        }

        let opaque_u16_count = self.scratch_opaque_u16_cmds.len() as u32;
        let opaque_u32_count = self.scratch_opaque_u32_cmds.len() as u32;
        let opaque_nc_u16_count = self.scratch_opaque_nc_u16_cmds.len() as u32;
        let opaque_nc_u32_count = self.scratch_opaque_nc_u32_cmds.len() as u32;
        let opaque_total =
            (opaque_u16_count + opaque_u32_count + opaque_nc_u16_count + opaque_nc_u32_count) as u64;
        let use_deferred = opaque_total > 0;
        let use_hdr = self.tonemap_mode.is_hdr();
        if use_deferred {
            self.prof.first_deferred_time.get_or_insert_with(std::time::Instant::now);
            self.prof.total_draws_opaque += opaque_total;
            self.prof.total_lights_sum += self.deferred_lights.len() as u64;
        }
        // Pack contiguous ReBAR Multi-Draw Indirect (MDI) Draw3DArgs + VkDrawIndexedIndirectCommand arrays
        let write_slice_scratch = |cursor: &mut usize, mapped: *mut u8, bytes: &[u8], align: usize| -> usize {
            let off = align_up(*cursor, align);
            let off = if off + bytes.len() > s_end { s_base } else { off };
            if !bytes.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(off), bytes.len());
                }
            }
            *cursor = off + bytes.len();
            off
        };
        let pack_mdi = |cursor: &mut usize,
                        mapped: *mut u8,
                        dev_addr: u64,
                        args_s: &[Draw3DArgs],
                        cmds_s: &[vk::DrawIndexedIndirectCommand]|
         -> (u64, vk::DeviceSize) {
            if cmds_s.is_empty() {
                return (0, 0);
            }
            let a_bytes = unsafe {
                std::slice::from_raw_parts(args_s.as_ptr().cast::<u8>(), std::mem::size_of_val(args_s))
            };
            let c_bytes = unsafe {
                std::slice::from_raw_parts(cmds_s.as_ptr().cast::<u8>(), std::mem::size_of_val(cmds_s))
            };
            let a_off = write_slice_scratch(cursor, mapped, a_bytes, 16);
            let c_off = write_slice_scratch(cursor, mapped, c_bytes, 4);
            (dev_addr + a_off as u64, c_off as vk::DeviceSize)
        };
        let (mdi_u16_args_ptr, mdi_u16_cmds_off) = pack_mdi(
            &mut self.scratch_cursor,
            self.scratch.mapped,
            self.scratch.device_addr,
            &self.scratch_opaque_u16_args,
            &self.scratch_opaque_u16_cmds,
        );
        let (mdi_u32_args_ptr, mdi_u32_cmds_off) = pack_mdi(
            &mut self.scratch_cursor,
            self.scratch.mapped,
            self.scratch.device_addr,
            &self.scratch_opaque_u32_args,
            &self.scratch_opaque_u32_cmds,
        );
        let (mdi_nc_u16_args_ptr, mdi_nc_u16_cmds_off) = pack_mdi(
            &mut self.scratch_cursor,
            self.scratch.mapped,
            self.scratch.device_addr,
            &self.scratch_opaque_nc_u16_args,
            &self.scratch_opaque_nc_u16_cmds,
        );
        let (mdi_nc_u32_args_ptr, mdi_nc_u32_cmds_off) = pack_mdi(
            &mut self.scratch_cursor,
            self.scratch.mapped,
            self.scratch.device_addr,
            &self.scratch_opaque_nc_u32_args,
            &self.scratch_opaque_nc_u32_cmds,
        );

        let width = self.width;
        let height = self.height;
        let half_w = width.div_ceil(2).max(1);
        let half_h = height.div_ceil(2).max(1);

        let use_forward_plus =
            use_deferred && self.render_path == RenderPath::ForwardPlus && self.fplus_pipes.is_some();
        let tiles_x = width.div_ceil(16).max(1);
        let tiles_y = height.div_ceil(16).max(1);

        let (
            ssao_ptr,
            ssao_blur_h_ptr,
            ssao_blur_v_ptr,
            shade_ptr,
            bloom_pre_ptr,
            bloom_h_ptr,
            bloom_v_ptr,
            hdr_tm_ptr,
            fplus_cull_ptr,
            fplus_frame_ptrs,
            fplus_clear_bg,
        ) = if use_deferred {
            let lights_ptr = Self::write_scratch_slice_raw(&mut self.scratch_cursor, &self.scratch, &self.deferred_lights, s_base, s_end);
            let light_count = self.deferred_lights.len() as u32;
            let ctx = self.deferred_ctx.take().unwrap_or(DeferredFrameContext {
                inv_view_proj: crate::runtime::scene::mat4_identity(),
                eye_pos: [0.0; 3],
                fog_enabled: false,
                fog_near: 1.0,
                fog_far: 100.0,
                fog_color: [0.0; 3],
            });
            let ssao_mode = self.ssao_mode;
            let full_size_and_inv = [width as f32, height as f32, 1.0 / width as f32, 1.0 / height as f32];
            let half_size_and_inv = [half_w as f32, half_h as f32, 1.0 / half_w as f32, 1.0 / half_h as f32];
            let msaa_active = use_forward_plus && self.msaa_samples > 1;
            let dep_tex_idx = if msaa_active {
                self.msaa_depth.as_ref().map_or(self.depth_att.heap_idx, |d| d.heap_idx)
            } else {
                self.depth_att.heap_idx
            };
            let nrm_tex_idx = if ssao_mode == SsaoMode::Prepass {
                if msaa_active {
                    self.msaa_normal.as_ref().map_or(self.gbuf_normal.heap_idx, |n| n.heap_idx)
                } else {
                    self.gbuf_normal.heap_idx
                }
            } else {
                0
            };
            let (sp, bh, bv, ao_idx) = if ssao_mode != SsaoMode::Off {
                let msaa_bit = u32::from(msaa_active);
                let depth_rec_bit = if ssao_mode == SsaoMode::Depth { 2 } else { 0 };
                let ssao_args = SsaoArgs {
                    inv_view_proj: ctx.inv_view_proj,
                    eye_pos_and_radius: [ctx.eye_pos[0], ctx.eye_pos[1], ctx.eye_pos[2], 0.45],
                    screen_size_and_inv: half_size_and_inv,
                    full_size_and_inv,
                    depth_tex_idx: dep_tex_idx,
                    normal_tex_idx: nrm_tex_idx,
                    sampler_idx: self.sampler_nearest_clamp,
                    flags: msaa_bit | depth_rec_bit,
                };
                let ssao_blur_h = SsaoBlurArgs {
                    step_uv_and_full_size: [1.0 / half_w as f32, 0.0, width as f32, height as f32],
                    ao_tex_idx: self.ssao_a.heap_idx,
                    normal_tex_idx: nrm_tex_idx,
                    sampler_idx: self.sampler_nearest_clamp,
                    flags: msaa_bit,
                };
                let ssao_blur_v = SsaoBlurArgs {
                    step_uv_and_full_size: [0.0, 1.0 / half_h as f32, width as f32, height as f32],
                    ao_tex_idx: self.ssao_b.heap_idx,
                    normal_tex_idx: nrm_tex_idx,
                    sampler_idx: self.sampler_nearest_clamp,
                    flags: msaa_bit,
                };
                (
                    self.write_scratch_in_range(&ssao_args, s_base, s_end),
                    self.write_scratch_in_range(&ssao_blur_h, s_base, s_end),
                    self.write_scratch_in_range(&ssao_blur_v, s_base, s_end),
                    self.ssao_a.heap_idx,
                )
            } else {
                (0, 0, 0, 0)
            };
            let (sh, fc_ptr, ff_ptrs, fbg) = if use_forward_plus {
                let tile_list_ptr = self.fplus_tile_buf.as_ref().map_or(0, |b| b.device_addr);
                let cull_args = ForwardPlusCullArgs {
                    inv_view_proj: ctx.inv_view_proj,
                    lights_ptr,
                    tile_list_ptr,
                    light_count,
                    screen_w: width,
                    screen_h: height,
                    tiles_x,
                    tiles_y,
                    depth_tex_idx: dep_tex_idx,
                    msaa_samples: self.msaa_samples,
                    pad0: 0,
                };
                let fc = self.write_scratch_in_range(&cull_args, s_base, s_end);
                let linear_smp = self.sampler_linear_clamp;
                let nearest_smp = self.sampler_nearest_clamp;
                let msaa_cnt = self.msaa_samples;
                let mdi_ptrs = [mdi_u16_args_ptr, mdi_u32_args_ptr, mdi_nc_u16_args_ptr, mdi_nc_u32_args_ptr];
                let mut ff = [0u64; 4];
                for (dst, &draws_ptr) in ff.iter_mut().zip(mdi_ptrs.iter()) {
                    if draws_ptr != 0 {
                        let fa = ForwardPlusFrameArgs {
                            ao_size_and_inv: half_size_and_inv,
                            full_size_and_inv,
                            draws_ptr,
                            lights_ptr,
                            tile_list_ptr,
                            light_count,
                            tiles_x,
                            tiles_y,
                            linear_sampler_idx: linear_smp,
                            hdr_mode: u32::from(use_hdr),
                            ao_tex_idx: ao_idx,
                            ao_normal_tex_idx: nrm_tex_idx,
                            nearest_sampler_idx: nearest_smp,
                            msaa_samples: msaa_cnt,
                            pad0: 0,
                        };
                        *dst = self.write_scratch_in_range(&fa, s_base, s_end);
                    }
                }
                let raw_bg = if ctx.fog_enabled {
                    ctx.fog_color
                } else {
                    [self.clear_color[0], self.clear_color[1], self.clear_color[2]]
                };
                let bg = if use_hdr {
                    [raw_bg[0], raw_bg[1], raw_bg[2], 1.0]
                } else {
                    // Exact UER ColorCorrection.fx on background void color
                    let c = [
                        (raw_bg[0].clamp(0.0, 1.0) - 0.0090).clamp(0.0, 1.0),
                        (raw_bg[1].clamp(0.0, 1.0) - 0.0090).clamp(0.0, 1.0),
                        (raw_bg[2].clamp(0.0, 1.0) - 0.0090).clamp(0.0, 1.0),
                    ];
                    let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    [
                        (luma + (c[0] - luma) * 1.4).clamp(0.0, 1.0),
                        (luma + (c[1] - luma) * 1.4).clamp(0.0, 1.0),
                        (luma + (c[2] - luma) * 1.4).clamp(0.0, 1.0),
                        1.0,
                    ]
                };
                (0, fc, ff, bg)
            } else {
                let shade_args = DeferredShadeArgs {
                    inv_view_proj: ctx.inv_view_proj,
                    eye_pos_and_fog_near: [ctx.eye_pos[0], ctx.eye_pos[1], ctx.eye_pos[2], ctx.fog_near],
                    fog_color_and_far: [ctx.fog_color[0], ctx.fog_color[1], ctx.fog_color[2], ctx.fog_far],
                    clear_color: self.clear_color,
                    ao_size_and_inv: half_size_and_inv,
                    lights_ptr,
                    light_count,
                    albedo_tex_idx: self.gbuf_albedo.heap_idx,
                    normal_tex_idx: self.gbuf_normal.heap_idx,
                    emissive_tex_idx: self.gbuf_emissive.heap_idx,
                    depth_tex_idx: self.depth_att.heap_idx,
                    sampler_idx: self.sampler_nearest_clamp,
                    fog_enabled: u32::from(ctx.fog_enabled),
                    linear_sampler_idx: self.sampler_linear_clamp,
                    ao_tex_idx: ao_idx,
                    hdr_mode: u32::from(use_hdr),
                };
                (self.write_scratch_in_range(&shade_args, s_base, s_end), 0, [0; 4], [0.0, 0.0, 0.0, 1.0])
            };
            let (bp, blh, blv, tm) = if use_hdr {
                let bloom_pre = BloomArgs {
                    step_uv_and_params: [1.0 / width as f32, 1.0 / height as f32, 0.85, 0.45],
                    src_tex_idx: self.hdr_color_att.heap_idx,
                    sampler_idx: self.sampler_linear_clamp,
                    mode: 0,
                    pad0: 0,
                };
                let bloom_h = BloomArgs {
                    step_uv_and_params: [1.0 / half_w as f32, 0.0, 0.0, 0.0],
                    src_tex_idx: self.bloom_a.heap_idx,
                    sampler_idx: self.sampler_linear_clamp,
                    mode: 1,
                    pad0: 0,
                };
                let bloom_v = BloomArgs {
                    step_uv_and_params: [0.0, 1.0 / half_h as f32, 0.0, 0.0],
                    src_tex_idx: self.bloom_b.heap_idx,
                    sampler_idx: self.sampler_linear_clamp,
                    mode: 1,
                    pad0: 0,
                };
                let hdr_tm = HdrTonemapArgs {
                    params: [self.hdr_exposure.exp2(), 0.28, 1.10, 0.0],
                    hdr_tex_idx: self.hdr_color_att.heap_idx,
                    bloom_tex_idx: self.bloom_a.heap_idx,
                    sampler_idx: self.sampler_linear_clamp,
                    mode: self.tonemap_mode.shader_mode(),
                };
                (
                    self.write_scratch_in_range(&bloom_pre, s_base, s_end),
                    self.write_scratch_in_range(&bloom_h, s_base, s_end),
                    self.write_scratch_in_range(&bloom_v, s_base, s_end),
                    self.write_scratch_in_range(&hdr_tm, s_base, s_end),
                )
            } else {
                (0, 0, 0, 0)
            };
            (sp, bh, bv, sh, bp, blh, blv, tm, fc_ptr, ff_ptrs, fbg)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, [0; 4], [0.0, 0.0, 0.0, 1.0])
        };
        self.deferred_lights.clear();

        let clear_color = self.clear_color;
        let res_bind = BindHeapInfoEXT {
            s_type: STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
            p_next: std::ptr::null(),
            heap_range: DeviceAddressRangeEXT {
                address: self.resource_heap.device_addr,
                size: self.resource_heap.size,
            },
            reserved_range_offset: self.resource_heap_usable_size,
            reserved_range_size: self.resource_heap.size - self.resource_heap_usable_size,
        };
        let smp_bind = BindHeapInfoEXT {
            s_type: STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
            p_next: std::ptr::null(),
            heap_range: DeviceAddressRangeEXT {
                address: self.sampler_heap.device_addr,
                size: self.sampler_heap.size,
            },
            reserved_range_offset: self.sampler_heap_usable_size,
            reserved_range_size: self.sampler_heap.size - self.sampler_heap_usable_size,
        };

        let color_img = self.color_att.image;
        let color_view = self.color_att.view;
        let prev_color_img = self.prev_color_att.image;
        let capture_bb = self.has_backbuffer_capture;
        let alb_img = self.gbuf_albedo.image;
        let alb_view = self.gbuf_albedo.view;
        let nrm_img = self.gbuf_normal.image;
        let nrm_view = self.gbuf_normal.view;
        let emi_img = self.gbuf_emissive.image;
        let emi_view = self.gbuf_emissive.view;
        let dep_img = self.depth_att.image;
        let dep_view = self.depth_att.view;
        let ssao_a_img = self.ssao_a.image;
        let ssao_a_view = self.ssao_a.view;
        let ssao_b_img = self.ssao_b.image;
        let ssao_b_view = self.ssao_b.view;
        let hdr_img = self.hdr_color_att.image;
        let hdr_view = self.hdr_color_att.view;
        let bloom_a_img = self.bloom_a.image;
        let bloom_a_view = self.bloom_a.view;
        let bloom_b_img = self.bloom_b.image;
        let bloom_b_view = self.bloom_b.view;

        let pipe_2d = self.pipe_2d;
        let pipe_2d_add = self.pipe_2d_add;
        let pipe_2d_mul = self.pipe_2d_mul;
        let pipe_gbuffer = self.pipe_gbuffer;
        let pipe_gbuffer_nocull = self.pipe_gbuffer_nocull;
        let pipe_ssao = self.pipe_ssao;
        let pipe_ssao_blur = self.pipe_ssao_blur;
        let pipe_shade = if use_hdr { self.pipe_shade_hdr } else { self.pipe_shade };
        let pipe_3d_fwd = if use_hdr { self.pipe_3d_fwd_hdr } else { self.pipe_3d_fwd };
        let pipe_3d_add = if use_hdr { self.pipe_3d_add_hdr } else { self.pipe_3d_add };
        let pipe_3d_mul = if use_hdr { self.pipe_3d_mul_hdr } else { self.pipe_3d_mul };
        let pipe_3d_fwd_nodepth = if use_hdr {
            self.pipe_3d_fwd_nodepth_hdr
        } else {
            self.pipe_3d_fwd_nodepth
        };
        let pipe_3d_add_nodepth = if use_hdr {
            self.pipe_3d_add_nodepth_hdr
        } else {
            self.pipe_3d_add_nodepth
        };
        let pipe_3d_mul_nodepth = if use_hdr {
            self.pipe_3d_mul_nodepth_hdr
        } else {
            self.pipe_3d_mul_nodepth
        };
        let pipe_bloom = self.pipe_bloom;
        let pipe_hdr_tonemap = self.pipe_hdr_tonemap;
        let scene_img = if use_hdr { hdr_img } else { color_img };
        let scene_view = if use_hdr { hdr_view } else { color_view };
        let cmd_bind_res = self.heap_fn.cmd_bind_resource_heap;
        let cmd_bind_smp = self.heap_fn.cmd_bind_sampler_heap;
        let cmd_push = self.heap_fn.cmd_push_data;
        // Pre-write AA push-pointer structs into scratch buffer before borrowing &self.device
        let rcp_frame_aa = [1.0 / width as f32, 1.0 / height as f32, width as f32, height as f32];
        let aa_ptrs: [u64; 4] = if use_deferred {
            match self.aa_mode {
                uer_aa::AaMode::Off => [0; 4],
                uer_aa::AaMode::FxaaPs => {
                    let fx_args = uer_aa::FxaaPsArgs {
                        rcp_frame: rcp_frame_aa,
                        params: [0.75, 0.125, 0.0625, 0.0],
                        src_tex_idx: self.aa_scratch.heap_idx,
                        linear_sampler_idx: self.sampler_linear_clamp,
                        pad0: 0,
                        pad1: 0,
                    };
                    [self.write_scratch_in_range(&fx_args, s_base, s_end), 0, 0, 0]
                }
                uer_aa::AaMode::FxaaCs => {
                    let q_base = self.aa_fxaa_buf.device_addr;
                    let max_items = 1_048_576u32;
                    let last_q = max_items - 1;
                    let p1_args = uer_aa::FxaaCsPass1Args {
                        rcp_frame: rcp_frame_aa,
                        params: [0.175, 0.50, 0.0, 0.0],
                        work_count_ptr: q_base + 64,
                        work_queue_ptr: q_base + 128,
                        color_queue_ptr: q_base + 128 + (max_items as u64) * 4,
                        src_tex_idx: self.color_att.heap_idx,
                        luma_uav_idx: self.aa_luma_edges.uav_heap_idx,
                        width,
                        height,
                        last_queue_idx: last_q,
                        pad0: 0,
                    };
                    let res_args = uer_aa::FxaaCsResolveArgs {
                        indirect_ptr: q_base,
                        work_queue_ptr: q_base + 128,
                        work_count_ptr: q_base + 64,
                        last_queue_idx: last_q,
                        pad0: 0,
                    };
                    let p2h_args = uer_aa::FxaaCsPass2Args {
                        rcp_frame: rcp_frame_aa,
                        work_queue_ptr: q_base + 128,
                        color_queue_ptr: q_base + 128 + (max_items as u64) * 4,
                        luma_tex_idx: self.aa_luma_edges.heap_idx,
                        dst_uav_idx: self.color_att.uav_heap_idx,
                        linear_sampler_idx: self.sampler_linear_clamp,
                        last_queue_idx: last_q,
                        vertical: 0,
                        width,
                        height,
                        pad0: 0,
                    };
                    let p2v_args = uer_aa::FxaaCsPass2Args { vertical: 1, ..p2h_args };
                    [
                        self.write_scratch_in_range(&p1_args, s_base, s_end),
                        self.write_scratch_in_range(&res_args, s_base, s_end),
                        self.write_scratch_in_range(&p2h_args, s_base, s_end),
                        self.write_scratch_in_range(&p2v_args, s_base, s_end),
                    ]
                }
                uer_aa::AaMode::SmaaPs => {
                    let smaa_args = uer_aa::SmaaArgs {
                        rt_metrics: rcp_frame_aa,
                        color_tex_idx: self.aa_scratch.heap_idx,
                        edges_tex_idx: self.aa_luma_edges.heap_idx,
                        blend_tex_idx: self.aa_smaa_blend.heap_idx,
                        area_tex_idx: self.smaa_area_tex_idx,
                        search_tex_idx: self.smaa_search_tex_idx,
                        dst_uav_idx: 0,
                        linear_sampler_idx: self.sampler_linear_clamp,
                        point_sampler_idx: self.sampler_nearest_clamp,
                        width,
                        height,
                        pad0: 0,
                        pad1: 0,
                    };
                    [self.write_scratch_in_range(&smaa_args, s_base, s_end), 0, 0, 0]
                }
                uer_aa::AaMode::SmaaCs => {
                    let base_args = uer_aa::SmaaArgs {
                        rt_metrics: rcp_frame_aa,
                        color_tex_idx: self.aa_scratch.heap_idx,
                        edges_tex_idx: self.aa_luma_edges.heap_idx,
                        blend_tex_idx: self.aa_smaa_blend.heap_idx,
                        area_tex_idx: self.smaa_area_tex_idx,
                        search_tex_idx: self.smaa_search_tex_idx,
                        dst_uav_idx: self.aa_luma_edges.uav_heap_idx,
                        linear_sampler_idx: self.sampler_linear_clamp,
                        point_sampler_idx: self.sampler_nearest_clamp,
                        width,
                        height,
                        pad0: 0,
                        pad1: 0,
                    };
                    let a1 = base_args;
                    let a2 = uer_aa::SmaaArgs { dst_uav_idx: self.aa_smaa_blend.uav_heap_idx, ..base_args };
                    let a3 = uer_aa::SmaaArgs { dst_uav_idx: self.color_att.uav_heap_idx, ..base_args };
                    [
                        self.write_scratch_in_range(&a1, s_base, s_end),
                        self.write_scratch_in_range(&a2, s_base, s_end),
                        self.write_scratch_in_range(&a3, s_base, s_end),
                        0,
                    ]
                }
            }
        } else {
            [0; 4]
        };
        // Reset per-frame command pool (zero individual CB reset overhead) and record frame!
        let frame_pool = self.frames[slot_idx].cmd_pool;
        let cb = self.frames[slot_idx].cmd_buf;
        let dev = &self.device;
        let qbase = (slot_idx * 7) as u32;
        let ts_pool = self.ts_pool;
        let scratch_buf = self.scratch.buffer;
        let trans_3d = &self.scratch_trans;
        let overlays = &self.scratch_overlays;
        unsafe {
            dev.reset_command_pool(frame_pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("reset_command_pool: {e}"))?;
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_cb(frame): {e}"))?;
            let push_ptr = |p: &u64| {
                let info = PushDataInfoEXT {
                    s_type: STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
                    p_next: std::ptr::null(),
                    offset: 0,
                    data: HostAddressRangeConstEXT {
                        address: (p as *const u64).cast::<c_void>(),
                        size: 8,
                    },
                };
                (cmd_push)(cb, &info);
            };

            // Bind VK_EXT_descriptor_heap Resource & Sampler heaps once!
            (cmd_bind_res)(cb, &res_bind);
            (cmd_bind_smp)(cb, &smp_bind);

            let vp = [vk::Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 }];
            let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } }];
            dev.cmd_set_viewport(cb, 0, &vp);
            dev.cmd_set_scissor(cb, 0, &sc);
            dev.cmd_reset_query_pool(cb, ts_pool, qbase, 7);
            dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::TOP_OF_PIPE, ts_pool, qbase);

            if use_deferred {
                let vp_half = [vk::Viewport { x: 0.0, y: 0.0, width: half_w as f32, height: half_h as f32, min_depth: 0.0, max_depth: 1.0 }];
                let sc_half = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: half_w, height: half_h } }];
                let ib16_buf = self.mesh_ib16_arena.buffer;
                let ib32_buf = self.mesh_ib32_arena.buffer;
                let mdi_stride = std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32;
                let mdi_counts = [opaque_u16_count, opaque_u32_count, opaque_nc_u16_count, opaque_nc_u32_count];
                let mdi_offs = [mdi_u16_cmds_off, mdi_u32_cmds_off, mdi_nc_u16_cmds_off, mdi_nc_u32_cmds_off];
                let draw_mdi_4 = |pipe_cull: vk::Pipeline, pipe_nocull: vk::Pipeline, ptrs: [u64; 4]| {
                    for (grp, pipe) in [(0usize, pipe_cull), (2usize, pipe_nocull)] {
                        if mdi_counts[grp] == 0 && mdi_counts[grp + 1] == 0 {
                            continue;
                        }
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                        if mdi_counts[grp] > 0 {
                            dev.cmd_bind_index_buffer(cb, ib16_buf, 0, vk::IndexType::UINT16);
                            push_ptr(&ptrs[grp]);
                            dev.cmd_draw_indexed_indirect(cb, scratch_buf, mdi_offs[grp], mdi_counts[grp], mdi_stride);
                        }
                        if mdi_counts[grp + 1] > 0 {
                            dev.cmd_bind_index_buffer(cb, ib32_buf, 0, vk::IndexType::UINT32);
                            push_ptr(&ptrs[grp + 1]);
                            dev.cmd_draw_indexed_indirect(cb, scratch_buf, mdi_offs[grp + 1], mdi_counts[grp + 1], mdi_stride);
                        }
                    }
                };
                let draw_trans = |pipes: [vk::Pipeline; 6]| {
                    // pipes: [fwd, add, mul, fwd_nd, add_nd, mul_nd]
                    let mut bound_u16: Option<bool> = None;
                    let mut cur_pipe = vk::Pipeline::null();
                    for &(ptr, first_idx, idx_count, is_u16, bcode, order) in trans_3d {
                        let idx = match (bcode, order < 0) {
                            (3, true) => 4,
                            (2, true) => 5,
                            (_, true) => 3,
                            (3, false) => 1,
                            (2, false) => 2,
                            (_, false) => 0,
                        };
                        let want = pipes[idx];
                        if cur_pipe != want {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, want);
                            cur_pipe = want;
                        }
                        if bound_u16 != Some(is_u16) {
                            if is_u16 {
                                dev.cmd_bind_index_buffer(cb, ib16_buf, 0, vk::IndexType::UINT16);
                            } else {
                                dev.cmd_bind_index_buffer(cb, ib32_buf, 0, vk::IndexType::UINT32);
                            }
                            bound_u16 = Some(is_u16);
                        }
                        push_ptr(&ptr);
                        dev.cmd_draw_indexed(cb, idx_count, 1, first_idx, 0, 0);
                    }
                };
                let run_ssao = || {
                    dev.cmd_set_viewport(cb, 0, &vp_half);
                    dev.cmd_set_scissor(cb, 0, &sc_half);
                    draw_fullscreen_pass(dev, cb, sc_half[0], ssao_a_view, pipe_ssao, &push_ptr, &ssao_ptr);
                    cmd_img_barriers(dev, cb, &[bar_color_to_fs_read(ssao_a_img), bar_to_color_att(ssao_b_img)]);
                    draw_fullscreen_pass(dev, cb, sc_half[0], ssao_b_view, pipe_ssao_blur, &push_ptr, &ssao_blur_h_ptr);
                    cmd_img_barriers(
                        dev,
                        cb,
                        &[
                            bar_color_to_fs_read(ssao_b_img),
                            img_bar(
                                ssao_a_img, COLOR_SUB,
                                vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ,
                                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            ),
                        ],
                    );
                    draw_fullscreen_pass(dev, cb, sc_half[0], ssao_a_view, pipe_ssao_blur, &push_ptr, &ssao_blur_v_ptr);
                    cmd_img_barriers(dev, cb, &[bar_color_to_fs_read(ssao_a_img)]);
                    dev.cmd_set_viewport(cb, 0, &vp);
                    dev.cmd_set_scissor(cb, 0, &sc);
                };

                if use_forward_plus {
                    let fp = self.fplus_pipes.as_ref().unwrap();
                    let use_msaa = self.msaa_samples > 1;
                    let (fp_col_img, fp_col_view) = if use_msaa {
                        let m = if use_hdr { self.msaa_color_hdr.as_ref().unwrap() } else { self.msaa_color_sdr.as_ref().unwrap() };
                        (m.image, m.view)
                    } else {
                        (scene_img, scene_view)
                    };
                    let (fp_dep_img, fp_dep_view) = if use_msaa {
                        let d = self.msaa_depth.as_ref().unwrap();
                        (d.image, d.view)
                    } else {
                        (dep_img, dep_view)
                    };
                    let fp_ssao_mode = self.ssao_mode;
                    let fp_prepass_nrm = fp_ssao_mode == SsaoMode::Prepass;
                    let (fp_nrm_img, fp_nrm_view) = if use_msaa {
                        let n = self.msaa_normal.as_ref().unwrap();
                        (n.image, n.view)
                    } else {
                        (nrm_img, nrm_view)
                    };

                    // PASS 1 (Forward+): Depth Prepass (or Depth + Packed World Normals for `--ssao prepass`)
                    let mut pre_bars = [vk::ImageMemoryBarrier2::default(); 2];
                    pre_bars[0] = img_bar(
                        fp_dep_img, DEPTH_SUB,
                        vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    );
                    let pre_n = if fp_prepass_nrm {
                        pre_bars[1] = bar_to_color_att(fp_nrm_img);
                        2
                    } else {
                        1
                    };
                    cmd_img_barriers(dev, cb, &pre_bars[..pre_n]);
                    let d_pre = att_info(
                        fp_dep_view, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                        vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE,
                    ).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
                    let nrm_pre_att = [att_info(
                        fp_nrm_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE,
                    ).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.5, 1.0, 0.0, 1.0] } })];
                    let mut ri_zpre = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).depth_attachment(&d_pre);
                    if fp_prepass_nrm {
                        ri_zpre = ri_zpre.color_attachments(&nrm_pre_att);
                    }
                    let (pipe_pre, pipe_pre_nc) = if fp_prepass_nrm { (fp.depth_nrm, fp.depth_nrm_nocull) } else { (fp.depth, fp.depth_nocull) };
                    dev.cmd_begin_rendering(cb, &ri_zpre);
                    draw_mdi_4(pipe_pre, pipe_pre_nc, [mdi_u16_args_ptr, mdi_u32_args_ptr, mdi_nc_u16_args_ptr, mdi_nc_u32_args_ptr]);
                    dev.cmd_end_rendering(cb);

                    // PASS 2 (Forward+): 16x16 Tiled Light Culling CS (+ optional half-res SSAO + bilateral blur)
                    let mut to_cs_ssao = [vk::ImageMemoryBarrier2::default(); 3];
                    to_cs_ssao[0] = img_bar(
                        fp_dep_img, DEPTH_SUB,
                        vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                    let mut n_cs = 1usize;
                    if fp_prepass_nrm {
                        to_cs_ssao[n_cs] = bar_color_to_fs_read(fp_nrm_img);
                        n_cs += 1;
                    }
                    if fp_ssao_mode != SsaoMode::Off {
                        to_cs_ssao[n_cs] = bar_to_color_att(ssao_a_img);
                        n_cs += 1;
                    }
                    cmd_img_barriers(dev, cb, &to_cs_ssao[..n_cs]);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fp.cull);
                    push_ptr(&fplus_cull_ptr);
                    dev.cmd_dispatch(cb, tiles_x, tiles_y, 1);
                    if fp_ssao_mode != SsaoMode::Off {
                        run_ssao();
                    }
                    dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 1);

                    // Barrier: tile list CS write -> FS read, depth back to DEPTH_ATTACHMENT, color target to COLOR_ATTACHMENT
                    let tile_buf_bar = [vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                        .buffer(self.fplus_tile_buf.as_ref().unwrap().buffer)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)];
                    let mut pre_shade = [vk::ImageMemoryBarrier2::default(); 3];
                    pre_shade[0] = img_bar(
                        fp_dep_img, DEPTH_SUB,
                        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    );
                    pre_shade[1] = bar_to_color_att(fp_col_img);
                    let n_ps = if use_msaa {
                        pre_shade[2] = bar_to_color_att(scene_img);
                        3
                    } else {
                        2
                    };
                    dev.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default()
                            .buffer_memory_barriers(&tile_buf_bar)
                            .image_memory_barriers(&pre_shade[..n_ps]),
                    );

                    // PASS 3 (Forward+): Single-pass Opaque PBR Shading (Early-Z, MSAA 1x/4x/8x, MDI)
                    let resolve_on_opaque = use_msaa && trans_3d.is_empty();
                    let mut col_fp = att_info(
                        fp_col_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::AttachmentLoadOp::CLEAR,
                        if resolve_on_opaque { vk::AttachmentStoreOp::DONT_CARE } else { vk::AttachmentStoreOp::STORE },
                    ).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: fplus_clear_bg } });
                    if resolve_on_opaque {
                        col_fp = col_fp
                            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                            .resolve_image_view(scene_view)
                            .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                    }
                    let col_fp_arr = [col_fp];
                    let dep_fp = att_info(fp_dep_view, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE);
                    let ri_fp = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&col_fp_arr).depth_attachment(&dep_fp);
                    dev.cmd_begin_rendering(cb, &ri_fp);
                    let (pipe_fp, pipe_fp_nc) = if use_hdr { (fp.opaque_hdr, fp.opaque_hdr_nocull) } else { (fp.opaque_sdr, fp.opaque_sdr_nocull) };
                    draw_mdi_4(pipe_fp, pipe_fp_nc, fplus_frame_ptrs);
                    dev.cmd_end_rendering(cb);
                    dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 2);

                    // PASS 4 (Forward+): Transparent / Additive / Multiply 3D meshes (+ MSAA resolve -> scene_view)
                    if !trans_3d.is_empty() {
                        let mut col_tr = att_info(
                            fp_col_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::AttachmentLoadOp::LOAD,
                            if use_msaa { vk::AttachmentStoreOp::DONT_CARE } else { vk::AttachmentStoreOp::STORE },
                        );
                        if use_msaa {
                            col_tr = col_tr
                                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                                .resolve_image_view(scene_view)
                                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                        }
                        let col_tr_arr = [col_tr];
                        let dep_tr = att_info(fp_dep_view, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::DONT_CARE);
                        let ri_tr = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&col_tr_arr).depth_attachment(&dep_tr);
                        dev.cmd_begin_rendering(cb, &ri_tr);
                        let fp_trans_pipes = if use_hdr {
                            [fp.trans_fwd_hdr, fp.trans_add_hdr, fp.trans_mul_hdr, fp.trans_fwd_nodepth_hdr, fp.trans_add_nodepth_hdr, fp.trans_mul_nodepth_hdr]
                        } else {
                            [fp.trans_fwd_sdr, fp.trans_add_sdr, fp.trans_mul_sdr, fp.trans_fwd_nodepth_sdr, fp.trans_add_nodepth_sdr, fp.trans_mul_nodepth_sdr]
                        };
                        draw_trans(fp_trans_pipes);
                        dev.cmd_end_rendering(cb);
                    }
                } else {
                    // PASS 1 (Deferred): 3-MRT G-Buffer + Reversed-Z Depth
                    cmd_img_barriers(
                        dev,
                        cb,
                        &[
                            bar_to_color_att(alb_img),
                            bar_to_color_att(nrm_img),
                            bar_to_color_att(emi_img),
                            img_bar(
                                dep_img, DEPTH_SUB,
                                vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
                                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                                vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                            ),
                        ],
                    );
                    let mrt_atts = [
                        att_info(alb_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] } }),
                        att_info(nrm_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.5, 1.0, 0.5, 0.8] } }),
                        att_info(emi_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] } }),
                    ];
                    let d_att = att_info(dep_view, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
                    let ri_gb = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&mrt_atts).depth_attachment(&d_att);
                    dev.cmd_begin_rendering(cb, &ri_gb);
                    draw_mdi_4(pipe_gbuffer, pipe_gbuffer_nocull, [mdi_u16_args_ptr, mdi_u32_args_ptr, mdi_nc_u16_args_ptr, mdi_nc_u32_args_ptr]);
                    dev.cmd_end_rendering(cb);
                    dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 1);

                    let gbuf_to_read = [
                        bar_color_to_fs_read(alb_img),
                        bar_color_to_fs_read(nrm_img),
                        bar_color_to_fs_read(emi_img),
                        img_bar(
                            dep_img, DEPTH_SUB,
                            vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ,
                            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        ),
                        bar_to_color_att(scene_img),
                        bar_to_color_att(ssao_a_img),
                    ];
                    let n_g = if self.ssao_mode != SsaoMode::Off { 6 } else { 5 };
                    cmd_img_barriers(dev, cb, &gbuf_to_read[..n_g]);

                    // PASS 1b/1c/1d: Half-res SSAO -> Bilateral Blur H -> Bilateral Blur V
                    if self.ssao_mode != SsaoMode::Off {
                        run_ssao();
                    }
                    // PASS 2: Fullscreen Deferred PBR Lighting Resolve
                    draw_fullscreen_pass(dev, cb, sc[0], scene_view, pipe_shade, &push_ptr, &shade_ptr);
                    dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 2);

                    // PASS 3: Forward transparent / additive 3D meshes + EntityOrder < 0 overlays
                    if !trans_3d.is_empty() {
                        cmd_img_barriers(
                            dev,
                            cb,
                            &[img_bar(
                                dep_img, DEPTH_SUB,
                                vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ,
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                            )],
                        );
                        let col_load = [att_info(scene_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE)];
                        let dep_load = att_info(dep_view, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE);
                        let ri_tr = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&col_load).depth_attachment(&dep_load);
                        dev.cmd_begin_rendering(cb, &ri_tr);
                        draw_trans([pipe_3d_fwd, pipe_3d_add, pipe_3d_mul, pipe_3d_fwd_nodepth, pipe_3d_add_nodepth, pipe_3d_mul_nodepth]);
                        dev.cmd_end_rendering(cb);
                    }
                }

                // PASS 3b (HDR mode only): Half-res Karis HDR Bloom + Fullscreen AgX/ACES/PBR-Neutral/Reinhard resolve
                if use_hdr {
                    cmd_img_barriers(dev, cb, &[bar_color_to_fs_read(hdr_img), bar_to_color_att(bloom_a_img), bar_to_color_att(color_img)]);
                    dev.cmd_set_viewport(cb, 0, &vp_half);
                    dev.cmd_set_scissor(cb, 0, &sc_half);
                    draw_fullscreen_pass(dev, cb, sc_half[0], bloom_a_view, pipe_bloom, &push_ptr, &bloom_pre_ptr);
                    cmd_img_barriers(dev, cb, &[bar_color_to_fs_read(bloom_a_img), bar_to_color_att(bloom_b_img)]);
                    draw_fullscreen_pass(dev, cb, sc_half[0], bloom_b_view, pipe_bloom, &push_ptr, &bloom_h_ptr);
                    cmd_img_barriers(
                        dev,
                        cb,
                        &[
                            bar_color_to_fs_read(bloom_b_img),
                            img_bar(
                                bloom_a_img, COLOR_SUB,
                                vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ,
                                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            ),
                        ],
                    );
                    draw_fullscreen_pass(dev, cb, sc_half[0], bloom_a_view, pipe_bloom, &push_ptr, &bloom_v_ptr);
                    cmd_img_barriers(dev, cb, &[bar_color_to_fs_read(bloom_a_img)]);
                    dev.cmd_set_viewport(cb, 0, &vp);
                    dev.cmd_set_scissor(cb, 0, &sc);
                    draw_fullscreen_pass(dev, cb, sc[0], color_view, pipe_hdr_tonemap, &push_ptr, &hdr_tm_ptr);
                }

                // If SCP:CB called CopyRect(BackBuffer -> ArkBlurTexture), snapshot resolved color_att into prev_color_att!
                if capture_bb {
                    copy_color_2d(dev, cb, color_img, prev_color_img, width, height);
                    cmd_img_barriers(
                        dev,
                        cb,
                        &[
                            img_bar(
                                color_img, COLOR_SUB,
                                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
                                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            ),
                            img_bar(
                                prev_color_img, COLOR_SUB,
                                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                                vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            ),
                        ],
                    );
                }
                dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 3);

                // PASS 3c: Toggleable Anti-Aliasing (FXAA PS / MiniEngine FXAA CS / SMAA PS / SMAA CS)
                if self.aa_mode != uer_aa::AaMode::Off {
                    let aa_scr_img = self.aa_scratch.image;
                    let aa_luma_img = self.aa_luma_edges.image;
                    let aa_luma_view = self.aa_luma_edges.view;
                    let aa_blend_img = self.aa_smaa_blend.image;
                    let aa_blend_view = self.aa_smaa_blend.view;
                    let gx = width.div_ceil(8);
                    let gy = height.div_ceil(8);
                    let bar_to_uav = |img: vk::Image| {
                        img_bar(
                            img, COLOR_SUB,
                            vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
                            vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL,
                        )
                    };
                    let bar_uav_to_cs_read = |img: vk::Image| {
                        img_bar(
                            img, COLOR_SUB,
                            vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ,
                            vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                    };
                    let bar_uav_to_col = |img: vk::Image| {
                        img_bar(
                            img, COLOR_SUB,
                            vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                            vk::ImageLayout::GENERAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        )
                    };

                    match self.aa_mode {
                        uer_aa::AaMode::Off => {}
                        uer_aa::AaMode::FxaaPs => {
                            copy_color_2d(dev, cb, color_img, aa_scr_img, width, height);
                            cmd_img_barriers(
                                dev,
                                cb,
                                &[
                                    img_bar(aa_scr_img, COLOR_SUB, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                                    img_bar(color_img, COLOR_SUB, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                                ],
                            );
                            draw_fullscreen_pass(dev, cb, sc[0], color_view, self.pipe_fxaa_ps, &push_ptr, &aa_ptrs[0]);
                        }
                        uer_aa::AaMode::FxaaCs => {
                            let [p1_ptr, res_ptr, p2h_ptr, p2v_ptr] = aa_ptrs;
                            cmd_img_barriers(
                                dev,
                                cb,
                                &[
                                    img_bar(color_img, COLOR_SUB, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                                    bar_to_uav(aa_luma_img),
                                ],
                            );
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_fxaa_cs_pass1);
                            push_ptr(&p1_ptr);
                            dev.cmd_dispatch(cb, gx, gy, 1);
                            let mb_res = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb_res));
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_fxaa_cs_resolve);
                            push_ptr(&res_ptr);
                            dev.cmd_dispatch(cb, 1, 1, 1);
                            let mb_ind = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_STORAGE_READ)];
                            let b2 = [
                                bar_uav_to_cs_read(aa_luma_img),
                                img_bar(color_img, COLOR_SUB, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL),
                            ];
                            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb_ind).image_memory_barriers(&b2));
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_fxaa_cs_pass2);
                            push_ptr(&p2h_ptr);
                            dev.cmd_dispatch_indirect(cb, self.aa_fxaa_buf.buffer, 0);
                            push_ptr(&p2v_ptr);
                            dev.cmd_dispatch_indirect(cb, self.aa_fxaa_buf.buffer, 12);
                            cmd_img_barriers(dev, cb, &[bar_uav_to_col(color_img)]);
                        }
                        uer_aa::AaMode::SmaaPs => {
                            let sm_ptr = aa_ptrs[0];
                            copy_color_2d(dev, cb, color_img, aa_scr_img, width, height);
                            cmd_img_barriers(
                                dev,
                                cb,
                                &[
                                    img_bar(aa_scr_img, COLOR_SUB, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                                    bar_to_color_att(aa_luma_img),
                                ],
                            );
                            draw_fullscreen_pass(dev, cb, sc[0], aa_luma_view, self.pipe_smaa_ps_edge, &push_ptr, &sm_ptr);
                            cmd_img_barriers(dev, cb, &[bar_color_to_fs_read(aa_luma_img), bar_to_color_att(aa_blend_img)]);
                            draw_fullscreen_pass(dev, cb, sc[0], aa_blend_view, self.pipe_smaa_ps_weight, &push_ptr, &sm_ptr);
                            cmd_img_barriers(
                                dev,
                                cb,
                                &[
                                    bar_color_to_fs_read(aa_blend_img),
                                    img_bar(color_img, COLOR_SUB, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                                ],
                            );
                            draw_fullscreen_pass(dev, cb, sc[0], color_view, self.pipe_smaa_ps_blend, &push_ptr, &sm_ptr);
                        }
                        uer_aa::AaMode::SmaaCs => {
                            let [p1, p2, p3, _] = aa_ptrs;
                            copy_color_2d(dev, cb, color_img, aa_scr_img, width, height);
                            cmd_img_barriers(
                                dev,
                                cb,
                                &[
                                    img_bar(aa_scr_img, COLOR_SUB, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                                    bar_to_uav(aa_luma_img),
                                ],
                            );
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_smaa_cs_edge);
                            push_ptr(&p1);
                            dev.cmd_dispatch(cb, gx, gy, 1);
                            cmd_img_barriers(dev, cb, &[bar_uav_to_cs_read(aa_luma_img), bar_to_uav(aa_blend_img)]);
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_smaa_cs_weight);
                            push_ptr(&p2);
                            dev.cmd_dispatch(cb, gx, gy, 1);
                            cmd_img_barriers(
                                dev,
                                cb,
                                &[
                                    bar_uav_to_cs_read(aa_blend_img),
                                    img_bar(color_img, COLOR_SUB, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL),
                                ],
                            );
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_smaa_cs_blend);
                            push_ptr(&p3);
                            dev.cmd_dispatch(cb, gx, gy, 1);
                            cmd_img_barriers(dev, cb, &[bar_uav_to_col(color_img)]);
                        }
                    }
                }
                dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 4);
            } else {
                // Pure 2D / transparent-only frame: clear color_img directly
                cmd_img_barriers(dev, cb, &[bar_to_color_att(color_img)]);
                let col_clr = [att_info(color_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: clear_color } })];
                let ri_clr = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&col_clr);
                dev.cmd_begin_rendering(cb, &ri_clr);
                dev.cmd_end_rendering(cb);
            }

            // PASS 4: 2D UI overlays
            if !overlays.is_empty() {
                let col_2d = [att_info(color_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE)];
                let ri_2d = vk::RenderingInfo::default().render_area(sc[0]).layer_count(1).color_attachments(&col_2d);
                dev.cmd_begin_rendering(cb, &ri_2d);
                let mut cur_pipe = vk::Pipeline::null();
                for &(kind, ptr) in overlays {
                    let want = match kind {
                        2 => pipe_2d_add,
                        3 => pipe_2d_mul,
                        _ => pipe_2d,
                    };
                    if cur_pipe != want {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, want);
                        cur_pipe = want;
                    }
                    push_ptr(&ptr);
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                }
                dev.cmd_end_rendering(cb);
            }
            if use_deferred {
                dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 5);
            }
            cmd_img_barriers(
                dev,
                cb,
                &[img_bar(
                    color_img, COLOR_SUB,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )],
            );
            if use_deferred {
                dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, ts_pool, qbase + 6);
            }
            dev.end_command_buffer(cb).map_err(|e| format!("end_cb(frame): {e}"))?;
        }

        // Submit via Synchronization2 vkQueueSubmit2, signaling the Timeline Semaphore!
        // Wait on previous frame's timeline value on GPU (serializes shared G-Buffer/color writes
        // on the GPU while allowing CPU to prepare frame N+1 concurrently in-flight!).
        let prev_gpu_val = self.timeline_value;
        self.timeline_value += 1;
        let sig_val = self.timeline_value;
        unsafe {
            let wait_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_sem)
                .value(prev_gpu_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let cb_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let sig_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_sem)
                .value(sig_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let mut sub = vk::SubmitInfo2::default()
                .command_buffer_infos(&cb_infos)
                .signal_semaphore_infos(&sig_infos);
            if prev_gpu_val > 0 {
                sub = sub.wait_semaphore_infos(&wait_infos);
            }
            self.device
                .queue_submit2(self.queue, &[sub], vk::Fence::null())
                .map_err(|e| format!("queue_submit2(frame): {e}"))?;
        }
        self.frames[slot_idx].completed_val = sig_val;
        self.frames[slot_idx].ts_deferred = use_deferred;

        // If windowed, blit color_att -> acquired swapchain image and present via vkQueueSubmit2!
        if self.presenter.is_some() {
            self.present_to_swapchain(slot_idx)?;
        }

        self.frames_rendered += 1;
        if use_deferred {
            self.deferred_frames_rendered += 1;
        }
        Ok(())
    }

    fn present_to_swapchain(&mut self, slot_idx: usize) -> Result<(), String> {
        if self.presenter.is_none() {
            return Ok(());
        }
        let (img_idx, suboptimal, swap_img, dst_w, dst_h, sem_acq, sem_pres, swapchain) = {
            let p = self.presenter.as_mut().unwrap();
            if p.needs_recreate && !p.recreate(&self.device)? {
                return Ok(());
            }
            let mut acq_res = unsafe {
                p.swapchain_loader.acquire_next_image(
                    p.swapchain,
                    u64::MAX,
                    p.sem_acquire[slot_idx],
                    vk::Fence::null(),
                )
            };
            if matches!(acq_res, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)) {
                if !p.recreate(&self.device)? {
                    return Ok(());
                }
                acq_res = unsafe {
                    p.swapchain_loader.acquire_next_image(
                        p.swapchain,
                        u64::MAX,
                        p.sem_acquire[slot_idx],
                        vk::Fence::null(),
                    )
                };
            }
            let (idx, subopt) = match acq_res {
                Ok(pair) => pair,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    p.needs_recreate = true;
                    return Ok(());
                }
                Err(e) => return Err(format!("acquire_next_image: {e}")),
            };
            (
                idx,
                subopt,
                p.images[idx as usize],
                p.extent.width,
                p.extent.height,
                p.sem_acquire[slot_idx],
                p.sem_present[idx as usize],
                p.swapchain,
            )
        };

        let color_img = self.color_att.image;
        let src_w = self.width as i32;
        let src_h = self.height as i32;
        let (dx0, dy0, dx1, dy1) = crate::runtime::vk_window::compute_letterbox_rect(
            self.logical_w,
            self.logical_h,
            dst_w,
            dst_h,
        );
        let cb = self.frames[slot_idx].present_cb;
        let render_val = self.timeline_value;
        self.timeline_value += 1;
        let pres_val = self.timeline_value;

        unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_cb(present): {e}"))?;
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_cb(present): {e}"))?;
            cmd_img_barriers(
                &self.device,
                cb,
                &[img_bar(
                    swap_img, COLOR_SUB,
                    vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
                    vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                )],
            );
            // Clear letterbox/pillarbox bars to solid black before aspect-preserving blit
            if dx0 > 0 || dy0 > 0 || dx1 < dst_w as i32 || dy1 < dst_h as i32 {
                let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
                self.device.cmd_clear_color_image(
                    cb, swap_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[COLOR_SUB],
                );
                cmd_img_barriers(
                    &self.device,
                    cb,
                    &[img_bar(
                        swap_img, COLOR_SUB,
                        vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )],
                );
            }
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let region = vk::ImageBlit {
                src_subresource: layers,
                src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: src_w, y: src_h, z: 1 }],
                dst_subresource: layers,
                dst_offsets: [vk::Offset3D { x: dx0, y: dy0, z: 0 }, vk::Offset3D { x: dx1, y: dy1, z: 1 }],
            };
            self.device.cmd_blit_image(
                cb, color_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                swap_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR,
            );
            cmd_img_barriers(
                &self.device,
                cb,
                &[img_bar(
                    swap_img, COLOR_SUB,
                    vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::empty(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR,
                )],
            );
            self.device
                .end_command_buffer(cb)
                .map_err(|e| format!("end_cb(present): {e}"))?;

            let waits = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.timeline_sem)
                    .value(render_val)
                    .stage_mask(vk::PipelineStageFlags2::TRANSFER),
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem_acq)
                    .stage_mask(vk::PipelineStageFlags2::TRANSFER),
            ];
            let sigs = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.timeline_sem)
                    .value(pres_val)
                    .stage_mask(vk::PipelineStageFlags2::TRANSFER),
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem_pres)
                    .stage_mask(vk::PipelineStageFlags2::TRANSFER),
            ];
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let sub = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&sigs);
            self.device
                .queue_submit2(self.queue, &[sub], vk::Fence::null())
                .map_err(|e| format!("queue_submit2(present): {e}"))?;

            let swapchains = [swapchain];
            let indices = [img_idx];
            let pres_wait = [sem_pres];
            let pi = vk::PresentInfoKHR::default()
                .wait_semaphores(&pres_wait)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let p = self.presenter.as_mut().unwrap();
            match p.swapchain_loader.queue_present(self.queue, &pi) {
                Ok(true)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                | Err(vk::Result::SUBOPTIMAL_KHR) => {
                    p.needs_recreate = true;
                }
                Ok(false) => {
                    if suboptimal {
                        p.needs_recreate = true;
                    }
                }
                Err(e) => return Err(format!("queue_present: {e}")),
            }
        }
        self.frames[slot_idx].completed_val = pres_val;
        Ok(())
    }

    pub fn readback_rgba(&mut self) -> Result<Vec<u8>, String> {
        let byte_len = (self.width * self.height * 4) as vk::DeviceSize;
        if self.readback_buf.as_ref().is_none_or(|b| b.size < byte_len) {
            if let Some(old) = self.readback_buf.take() {
                unsafe { destroy_buffer(&self.device, &old); }
            }
            self.readback_buf = Some(Self::create_host_buffer(
                &self.device,
                &self.mem_props,
                byte_len,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )?);
        }
        let rb_buf = self.readback_buf.as_ref().unwrap().buffer;
        let rb_mapped = self.readback_buf.as_ref().unwrap().mapped;
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: self.width, height: self.height, depth: 1 },
        };
        let color_image = self.color_att.image;
        self.run_one_shot(|dev, cb| unsafe {
            dev.cmd_copy_image_to_buffer(
                cb, color_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_buf, &[region],
            );
        })?;
        let mut out = vec![0u8; byte_len as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(rb_mapped, out.as_mut_ptr(), out.len());
        }
        Ok(out)
    }
    pub fn save_frame_png(&mut self, path: &Path) -> Result<(), String> {
        let rgba = self.readback_rgba()?;
        let img = image::RgbaImage::from_raw(self.width, self.height, rgba)
            .ok_or("failed to build RgbaImage")?;
        img.save(path)
            .map_err(|e| format!("save PNG '{}': {e}", path.display()))
    }
}

impl Drop for VkRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(p) = &mut self.presenter {
                p.destroy(&self.device);
            }
            for p in [
                self.pipe_2d, self.pipe_2d_add, self.pipe_2d_mul,
                self.pipe_gbuffer, self.pipe_gbuffer_nocull,
                self.pipe_ssao, self.pipe_ssao_blur,
                self.pipe_shade, self.pipe_shade_hdr,
                self.pipe_3d_fwd, self.pipe_3d_add, self.pipe_3d_mul,
                self.pipe_3d_fwd_nodepth, self.pipe_3d_add_nodepth, self.pipe_3d_mul_nodepth,
                self.pipe_3d_fwd_hdr, self.pipe_3d_add_hdr, self.pipe_3d_mul_hdr,
                self.pipe_3d_fwd_nodepth_hdr, self.pipe_3d_add_nodepth_hdr, self.pipe_3d_mul_nodepth_hdr,
                self.pipe_bloom, self.pipe_hdr_tonemap,
                self.pipe_fxaa_ps, self.pipe_fxaa_cs_pass1, self.pipe_fxaa_cs_resolve, self.pipe_fxaa_cs_pass2,
                self.pipe_smaa_ps_edge, self.pipe_smaa_ps_weight, self.pipe_smaa_ps_blend,
                self.pipe_smaa_cs_edge, self.pipe_smaa_cs_weight, self.pipe_smaa_cs_blend,
            ] {
                self.device.destroy_pipeline(p, None);
            }
            self.destroy_forward_plus_pipelines();
            for att in [&self.msaa_color_sdr, &self.msaa_color_hdr, &self.msaa_normal, &self.msaa_depth]
                .into_iter()
                .flatten()
            {
                destroy_attachment(&self.device, att);
            }
            for att in [
                &self.color_att, &self.prev_color_att, &self.gbuf_albedo, &self.gbuf_normal,
                &self.gbuf_emissive, &self.depth_att, &self.ssao_a, &self.ssao_b,
                &self.hdr_color_att, &self.bloom_a, &self.bloom_b,
                &self.aa_scratch, &self.aa_luma_edges, &self.aa_smaa_blend,
            ] {
                destroy_attachment(&self.device, att);
            }
            for tex in self.textures.iter().flatten() {
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            for buf in [
                &self.mesh_vb_arena, &self.mesh_ib16_arena, &self.mesh_ib32_arena,
                &self.bone_scratch, &self.resource_heap, &self.sampler_heap,
                &self.scratch, &self.aa_fxaa_buf,
            ] {
                destroy_buffer(&self.device, buf);
            }
            for buf in [&self.fplus_tile_buf, &self.readback_buf].into_iter().flatten() {
                destroy_buffer(&self.device, buf);
            }
            self.device.destroy_query_pool(self.ts_pool, None);
            self.device.destroy_semaphore(self.timeline_sem, None);
            for f in &self.frames {
                self.device.destroy_command_pool(f.cmd_pool, None);
            }
            self.device.destroy_command_pool(self.upload_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_vk14_descriptor_heap_and_bcn_smoke() {
        let mut vk = VkRenderer::new(128, 128, true, true).expect("init Vulkan 1.4 headless");
        let mut rgba = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let o = (y * 16 + x) * 4;
                rgba[o] = (x * 16) as u8;
                rgba[o + 1] = (y * 16) as u8;
                rgba[o + 2] = 200;
                rgba[o + 3] = 255;
            }
        }
        let tex_id = vk
            .upload_rgba_compressed(16, 16, &rgba, BcFormat::Bc7, true)
            .expect("upload BC7 texture");
        let heap_idx = vk.textures[tex_id].as_ref().unwrap().heap_idx;
        vk.clear_color = [0.05, 0.1, 0.2, 1.0];
        vk.draw_queue.push(QueuedDraw::Sprite2D(Draw2DArgs {
            rect_ndc: [-0.5, -0.5, 0.5, 0.5],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
            tex_idx: heap_idx,
            sampler_idx: vk.sampler_linear_clamp,
            flags: 1,
            pad0: 0,
        }));
        vk.render_frame().expect("render_frame");
        let pixels = vk.readback_rgba().expect("readback_rgba");
        let corner = &pixels[0..4];
        let center_off = (64 * 128 + 64) * 4;
        let center = &pixels[center_off..center_off + 4];
        assert!(corner[2] > corner[0], "corner should be bluish clear: {corner:?}");
        assert!(
            center[2] > 150 && center[0] > 80,
            "center should be textured BC7 quad: {center:?}"
        );
    }

    #[test]
    fn headless_deferred_mrt_3d_pbr_smoke() {
        let mut vk = VkRenderer::new(128, 128, true, true).expect("init Vulkan 1.4 headless");
        // Upload BC1 diffuse + BC5 normal map
        let diff = vec![220u8; 8 * 8 * 4];
        let mut nrm = vec![0u8; 8 * 8 * 4];
        for px in nrm.chunks_exact_mut(4) {
            px.copy_from_slice(&[128, 128, 255, 255]);
        }
        let d_id = vk.upload_rgba_compressed(8, 8, &diff, BcFormat::Bc1, false).unwrap();
        let n_id = vk.upload_rgba_compressed(8, 8, &nrm, BcFormat::Bc5, false).unwrap();
        let d_idx = vk.textures[d_id].as_ref().unwrap().heap_idx;
        let n_idx = vk.textures[n_id].as_ref().unwrap().heap_idx;

        let verts = [
            Vertex3D { pos: [-0.6, -0.6, 0.5], normal: [0.0, 0.0, -1.0], uv0: [0.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [ 0.6, -0.6, 0.5], normal: [0.0, 0.0, -1.0], uv0: [1.0, 0.0], uv1: [1.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [ 0.6,  0.6, 0.5], normal: [0.0, 0.0, -1.0], uv0: [1.0, 1.0], uv1: [1.0, 1.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [-0.6,  0.6, 0.5], normal: [0.0, 0.0, -1.0], uv0: [0.0, 1.0], uv1: [0.0, 1.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        ];
        let idxs = [0u32, 1, 2, 0, 2, 3];
        let gm = vk.upload_mesh(&verts, &idxs, &[]).unwrap();
        let ident = crate::runtime::scene::mat4_identity();

        vk.clear_color = [0.02, 0.02, 0.05, 1.0];
        vk.deferred_ctx = Some(DeferredFrameContext {
            inv_view_proj: ident,
            eye_pos: [0.0, 0.0, -1.0],
            fog_enabled: false,
            fog_near: 1.0,
            fog_far: 100.0,
            fog_color: [0.0; 3],
        });
        vk.deferred_lights.push(DeferredLight {
            pos_and_inv_range: [0.0, 0.0, -1.0, 0.1],
            color_and_type: [1.0, 0.6, 0.2, 1.0], // warm point light
            dir_and_scatter: [0.0, 0.0, 1.0, 0.0],
            spot_view_proj: ident,
            spot_tex_idx: 0,
            ramp_tex_idx: 0,
            flags: 0,
            pad0: 0,
        });
        vk.draw_queue.push(QueuedDraw::Mesh3D {
            args: Draw3DArgs {
                world: ident,
                view_proj: ident,
                entity_color: [1.0, 1.0, 1.0, 1.0],
                ambient_and_fog_near: [0.2, 0.2, 0.2, 1.0],
                fog_color_and_far: [0.0, 0.0, 0.0, 100.0],
                material_params: [0.4, 0.1, 1.0, 1.0],
                eye_pos_and_flags: [0.0, 0.0, -1.0, 0.0],
                vertex_buf_ptr: vk.meshes[gm].vertex_addr,
                skin_buf_ptr: 0,
                bone_mats_ptr: 0,
                diffuse_tex_idx: d_idx,
                normal_tex_idx: n_idx,
                material_tex_idx: vk.white_tex_idx,
                emissive_tex_idx: vk.white_tex_idx,
                sampler_idx: vk.sampler_linear_repeat,
                flags: 1 | 2,
                env_cube_idx: vk.default_cube_idx,
                pad0: 0,
            },
            first_index: vk.meshes[gm].first_index,
            index_count: vk.meshes[gm].index_count,
            is_u16: vk.meshes[gm].is_u16,
            order: 0,
            blend: 1,
            transparent: false,
            double_sided: false,
        });
        vk.render_frame().expect("deferred MRT render_frame");
        assert_eq!(vk.deferred_frames_rendered, 1);
        let pixels = vk.readback_rgba().expect("readback_rgba");
        let center_off = (64 * 128 + 64) * 4;
        let center = &pixels[center_off..center_off + 4];
        assert!(
            center[0] > 80 && center[0] > center[2],
            "expected warm deferred PBR lit center pixel, got {center:?}"
        );
    }

    #[test]
    fn packed_vertex_quantization_and_meshopt_dedup() {
        assert_eq!(std::mem::size_of::<PackedVertex3D>(), 28);
        let v = Vertex3D {
            pos: [1.5, -2.25, 3.75],
            normal: [0.0, 0.6, -0.8],
            uv0: [0.25, -1.5],
            uv1: [0.0, 0.0],
            color: [1.0, 0.5, 0.0, 1.0],
            tangent: [0.8, 0.6, 0.0, -1.0],
        };
        let p = PackedVertex3D::pack(&v);
        // Tangent bitangent sign (-1.0) encoded in LSB of tang_oct
        assert_eq!(p.tang_oct & 1, 1);
        // Duplicate vertices across 2 triangles sharing an edge should deduplicate 6 -> 4 vertices
        let quad_unshared = [
            Vertex3D { pos: [0.0, 0.0, 0.0], ..v },
            Vertex3D { pos: [1.0, 0.0, 0.0], ..v },
            Vertex3D { pos: [1.0, 1.0, 0.0], ..v },
            Vertex3D { pos: [0.0, 0.0, 0.0], ..v },
            Vertex3D { pos: [1.0, 1.0, 0.0], ..v },
            Vertex3D { pos: [0.0, 1.0, 0.0], ..v },
        ];
        let packed: Vec<PackedVertex3D> = quad_unshared.iter().map(PackedVertex3D::pack).collect();
        let idx: Vec<u32> = (0..6).collect();
        let (unique_v, remap) = meshopt::generate_vertex_remap(&packed, Some(&idx));
        assert_eq!(unique_v, 4);
        let opt_idx = meshopt::remap_index_buffer(Some(&idx), idx.len(), &remap);
        assert_eq!(opt_idx.len(), 6);
    }

    #[test]
    fn fog_void_background_and_hdr_tonemap_modes_smoke() {
        // Verify TonemapMode parsing
        assert_eq!(TonemapMode::parse("uer").unwrap(), TonemapMode::Uer);
        assert_eq!(TonemapMode::parse("agx").unwrap(), TonemapMode::Agx);
        assert_eq!(TonemapMode::parse("aces").unwrap(), TonemapMode::Aces);
        assert_eq!(TonemapMode::parse("pbr-neutral").unwrap(), TonemapMode::PbrNeutral);
        assert_eq!(TonemapMode::parse("reinhard").unwrap(), TonemapMode::Reinhard);
        assert!(TonemapMode::parse("invalid").is_err());

        // Verify PNG bytes saved with a .jpg extension decode properly via open_image_guessed
        let tmp_path = std::env::temp_dir().join("uerdecomp_png_as_jpg_test.jpg");
        let img = image::RgbaImage::from_pixel(8, 8, image::Rgba([26, 27, 28, 255]));
        img.save_with_format(&tmp_path, image::ImageFormat::Png).unwrap();
        let decoded = crate::runtime::scene::open_image_guessed(&tmp_path)
            .expect("PNG-disguised-as-JPG must decode via magic bytes")
            .to_rgba8();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(decoded.dimensions(), (8, 8));
        assert_eq!(decoded.get_pixel(0, 0).0, [26, 27, 28, 255]);

        // Verify fogged empty void pixels render fogColor (not pure black clearColor) AND all HDR modes pass validation
        let mut vk = VkRenderer::new(64, 64, true, true).expect("init Vulkan 1.4 headless");
        let verts = [
            Vertex3D { pos: [-0.2, -0.2, 0.5], normal: [0.0, 0.0, -1.0], uv0: [0.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [ 0.2, -0.2, 0.5], normal: [0.0, 0.0, -1.0], uv0: [1.0, 0.0], uv1: [1.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [ 0.2,  0.2, 0.5], normal: [0.0, 0.0, -1.0], uv0: [1.0, 1.0], uv1: [1.0, 1.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [-0.2,  0.2, 0.5], normal: [0.0, 0.0, -1.0], uv0: [0.0, 1.0], uv1: [0.0, 1.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        ];
        let idxs = [0u32, 1, 2, 0, 2, 3];
        let gm = vk.upload_mesh(&verts, &idxs, &[]).unwrap();
        let ident = crate::runtime::scene::mat4_identity();
        vk.clear_color = [0.0, 0.0, 0.0, 1.0];

        for mode in [
            TonemapMode::Uer,
            TonemapMode::Agx,
            TonemapMode::Aces,
            TonemapMode::PbrNeutral,
            TonemapMode::Reinhard,
        ] {
            vk.tonemap_mode = mode;
            vk.deferred_ctx = Some(DeferredFrameContext {
                inv_view_proj: ident,
                eye_pos: [0.0, 0.0, -1.0],
                fog_enabled: true,
                fog_near: 1.0,
                fog_far: 10.0,
                fog_color: [0.25, 0.25, 0.25],
            });
            vk.draw_queue.push(QueuedDraw::Mesh3D {
                args: Draw3DArgs {
                    world: ident,
                    view_proj: ident,
                    entity_color: [1.0; 4],
                    ambient_and_fog_near: [0.3, 0.3, 0.3, 1.0],
                    fog_color_and_far: [0.25, 0.25, 0.25, 10.0],
                    material_params: [0.5, 0.1, 1.0, 1.0],
                    eye_pos_and_flags: [0.0, 0.0, -1.0, 0.0],
                    vertex_buf_ptr: vk.meshes[gm].vertex_addr,
                    skin_buf_ptr: 0,
                    bone_mats_ptr: 0,
                    diffuse_tex_idx: vk.white_tex_idx,
                    normal_tex_idx: vk.white_tex_idx,
                    material_tex_idx: vk.white_tex_idx,
                    emissive_tex_idx: vk.white_tex_idx,
                    sampler_idx: vk.sampler_linear_repeat,
                    flags: 1,
                    env_cube_idx: vk.default_cube_idx,
                    pad0: 0,
                },
                first_index: vk.meshes[gm].first_index,
                index_count: vk.meshes[gm].index_count,
                is_u16: vk.meshes[gm].is_u16,
                order: 0,
                blend: 1,
                transparent: false,
                double_sided: false,
            });
            vk.render_frame().expect("render_frame");
            let pixels = vk.readback_rgba().expect("readback_rgba");
            let corner = &pixels[0..4]; // empty void pixel outside quad
            assert!(
                corner[0] > 35 && corner[1] > 35 && corner[2] > 35,
                "mode {:?}: fogged void corner must use fogColor, not black clearColor: {corner:?}",
                mode
            );
        }
    }

    #[test]
    fn mesh_arena_reclaims_churn_and_resets_on_clear_world() {
        let mut a = ArenaAllocator::new(1024);
        // Allocate & free 100x the total arena capacity with zero OOM!
        for _ in 0..100 {
            let p1 = a.alloc(384, 16).expect("alloc p1");
            let p2 = a.alloc(512, 16).expect("alloc p2");
            assert!(p1 % 16 == 0 && p2 % 16 == 0);
            a.free(p1, 384);
            a.free(p2, 512);
        }
        assert_eq!(a.cursor, 0, "coalescing tail free must rewind cursor to 0");
        assert!(a.free_blocks.is_empty());

        // Also verify real VkRenderer refcounting + release_mesh + reset_mesh_arenas!
        let mut vk = VkRenderer::new(64, 64, true, false).expect("init vk");
        let verts = vec![
            Vertex3D { pos: [0.0, 0.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [0.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [1.0, 0.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [1.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [0.0, 1.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [0.0, 1.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        ];
        let id1 = vk.upload_mesh(&verts, &[0, 1, 2], &[]).expect("upload 1");
        vk.retain_mesh(id1);
        vk.release_mesh(id1);
        assert_eq!(vk.mesh_refcounts[id1], 1, "shared mesh must stay alive until last ref released");
        vk.release_mesh(id1);
        assert_eq!(vk.mesh_refcounts[id1], 0);
        let id2 = vk.upload_mesh(&verts, &[0, 1, 2], &[]).expect("upload 2");
        assert_eq!(id2, id1, "freed mesh slot should be recycled");
        vk.reset_mesh_arenas();
        assert!(vk.meshes.is_empty());
        assert_eq!(vk.mesh_vb_alloc.cursor, 0);
        assert_eq!(vk.mesh_ib16_alloc.cursor, 0);
    }

    #[test]
    fn forward_plus_msaa_4x_sdr_and_hdr_smoke() {
        let mut vk = VkRenderer::new(128, 128, true, false).expect("init vk");
        vk.set_render_config(RenderPath::ForwardPlus, 4)
            .expect("configure Forward+ MSAA 4x");
        assert_eq!(vk.render_path, RenderPath::ForwardPlus);
        assert!(vk.msaa_samples == 4 || vk.msaa_samples == 1);

        let verts = vec![
            Vertex3D { pos: [-0.8, -0.8, 0.5], normal: [0.0, 0.0, -1.0], uv0: [0.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [ 0.8, -0.8, 0.5], normal: [0.0, 0.0, -1.0], uv0: [1.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [ 0.8,  0.8, 0.5], normal: [0.0, 0.0, -1.0], uv0: [1.0, 1.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
            Vertex3D { pos: [-0.8,  0.8, 0.5], normal: [0.0, 0.0, -1.0], uv0: [0.0, 1.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        ];
        let gm = vk.upload_mesh(&verts, &[0, 1, 2, 0, 2, 3], &[]).expect("upload");
        let ident = crate::runtime::scene::mat4_identity();
        for ssao in [SsaoMode::Off, SsaoMode::Prepass, SsaoMode::Depth] {
            vk.ssao_mode = ssao;
            for mode in [TonemapMode::Uer, TonemapMode::Agx] {
                vk.tonemap_mode = mode;
                vk.deferred_ctx = Some(DeferredFrameContext {
                inv_view_proj: ident,
                eye_pos: [0.0, 0.0, -2.0],
                fog_enabled: false,
                fog_near: 1.0,
                fog_far: 100.0,
                fog_color: [0.0; 3],
            });
            vk.deferred_lights.push(DeferredLight {
                pos_and_inv_range: [0.0, 0.0, -1.0, 0.1],
                color_and_type: [1.0, 0.95, 0.85, 1.0],
                dir_and_scatter: [0.0, 0.0, 1.0, 0.0],
                spot_view_proj: ident,
                spot_tex_idx: 0,
                ramp_tex_idx: 0,
                flags: 0,
                pad0: 0,
            });
            vk.draw_queue.push(QueuedDraw::Mesh3D {
                args: Draw3DArgs {
                    world: ident,
                    view_proj: ident,
                    entity_color: [0.8, 0.8, 0.8, 1.0],
                    ambient_and_fog_near: [0.15, 0.15, 0.15, 1.0],
                    fog_color_and_far: [0.0, 0.0, 0.0, 100.0],
                    material_params: [0.35, 0.1, 1.0, 1.0],
                    eye_pos_and_flags: [0.0, 0.0, -2.0, 0.0],
                    vertex_buf_ptr: vk.meshes[gm].vertex_addr,
                    skin_buf_ptr: 0,
                    bone_mats_ptr: 0,
                    diffuse_tex_idx: vk.white_tex_idx,
                    normal_tex_idx: vk.white_tex_idx,
                    material_tex_idx: vk.white_tex_idx,
                    emissive_tex_idx: vk.white_tex_idx,
                    sampler_idx: vk.sampler_linear_repeat,
                    flags: if mode.is_hdr() { 1 | 1024 } else { 1 },
                    env_cube_idx: vk.default_cube_idx,
                    pad0: 0,
                },
                first_index: vk.meshes[gm].first_index,
                index_count: vk.meshes[gm].index_count,
                is_u16: vk.meshes[gm].is_u16,
                order: 0,
                blend: 1,
                transparent: false,
                double_sided: true,
            });
            vk.render_frame().expect("forward+ render_frame");
            let px = vk.readback_rgba().expect("readback");
            let mid = ((64 * 128 + 64) * 4) as usize;
            assert!(
                px[mid] > 40 && px[mid + 1] > 40 && px[mid + 2] > 35,
                "Forward+ MSAA 4x mode {mode:?} center lit quad pixel too dark: {:?}",
                &px[mid..mid + 4]
            );
            }
        }
    }
}

//! Standalone Anti-Aliasing shader & LUT crate (`uer-aa`):
//! - NVIDIA FXAA 3.11 PC Quality Preset 29 (Fragment Shader `fxaa-ps`)
//! - Microsoft MiniEngine Compute FXAA (3-pass Compute + Indirect Dispatch `fxaa-cs`)
//! - Jorge Jimenez SMAA 1x High (3-pass Fragment Shader `smaa-ps` with official AreaTex + SearchTex LUTs)
//! - Compute Shader SMAA 1x High (3-pass Compute with 12x12 LDS tile luma cache & tile early-out `smaa-cs`)

pub const AREA_TEX_WIDTH: u32 = 160;
pub const AREA_TEX_HEIGHT: u32 = 560;
pub const AREA_TEX_RG8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/area_tex.bin"));

pub const SEARCH_TEX_WIDTH: u32 = 64;
pub const SEARCH_TEX_HEIGHT: u32 = 16;
pub const SEARCH_TEX_R8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/search_tex.bin"));

pub const FXAA_PS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fxaa_ps.spv"));
pub const FXAA_CS_PASS1_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fxaa_cs_pass1.spv"));
pub const FXAA_CS_RESOLVE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/fxaa_cs_resolve.spv"));
pub const FXAA_CS_PASS2_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fxaa_cs_pass2.spv"));

pub const SMAA_PS_EDGE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smaa_ps_edge.spv"));
pub const SMAA_PS_WEIGHT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/smaa_ps_weight.spv"));
pub const SMAA_PS_BLEND_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smaa_ps_blend.spv"));

pub const SMAA_CS_EDGE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smaa_cs_edge.spv"));
pub const SMAA_CS_WEIGHT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/smaa_cs_weight.spv"));
pub const SMAA_CS_BLEND_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smaa_cs_blend.spv"));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AaMode {
    #[default]
    Off,
    /// Original NVIDIA FXAA 3.11 PC Quality Preset 29 (Fullscreen Fragment Shader)
    FxaaPs,
    /// Microsoft MiniEngine Compute FXAA (LDS Luma + Atomic WorkQueue + Indirect Dispatch)
    FxaaCs,
    /// Original Jorge Jimenez SMAA 1x High (3-Pass Fragment Shader + AreaTex/SearchTex LUTs)
    SmaaPs,
    /// Compute-Shader SMAA 1x High (12x12 LDS Luma Tile + Tile Early-Out Compute)
    SmaaCs,
}

impl AaMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Ok(Self::Off),
            "fxaa" | "fxaa-ps" | "fxaa_ps" | "fxaa3" => Ok(Self::FxaaPs),
            "fxaa-cs" | "fxaa_cs" | "fxaa-compute" => Ok(Self::FxaaCs),
            "smaa" | "smaa-ps" | "smaa_ps" => Ok(Self::SmaaPs),
            "smaa-cs" | "smaa_cs" | "smaa-compute" => Ok(Self::SmaaCs),
            other => Err(format!(
                "unknown AA mode '{other}' (expected: off, fxaa-ps, fxaa-cs, smaa-ps, smaa-cs)"
            )),
        }
    }

    pub fn from_env() -> Self {
        if let Ok(v) = std::env::var("UER_AA")
            && let Ok(parsed) = Self::parse(&v)
        {
            return parsed;
        }
        Self::Off
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::FxaaPs => "fxaa-ps",
            Self::FxaaCs => "fxaa-cs",
            Self::SmaaPs => "smaa-ps",
            Self::SmaaCs => "smaa-cs",
        }
    }
}

/// Push-data args for `fxaa_ps.slang`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FxaaPsArgs {
    pub rcp_frame: [f32; 4], // xy = 1/W, 1/H; zw = W, H
    pub params: [f32; 4],    // x = subpix (0.75), y = edgeThreshold (0.125), z = edgeThresholdMin (0.0625), w = 0
    pub src_tex_idx: u32,
    pub linear_sampler_idx: u32,
    pub pad0: u32,
    pub pad1: u32,
}

/// Push-data args for MiniEngine `fxaa_cs_pass1.slang`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FxaaCsPass1Args {
    pub rcp_frame: [f32; 4], // xy = 1/W, 1/H; zw = W, H
    pub params: [f32; 4],    // x = contrastThreshold (0.175), y = subpixelRemoval (0.50), z = 0, w = 0
    pub work_count_ptr: u64, // uint32_t[2] (H count, V count)
    pub work_queue_ptr: u64, // uint32_t[max_items]
    pub color_queue_ptr: u64,// uint32_t[max_items] (packed RGBA8)
    pub src_tex_idx: u32,    // Texture2D (sampled)
    pub luma_uav_idx: u32,   // RWTexture2D<float> (R8_UNORM)
    pub width: u32,
    pub height: u32,
    pub last_queue_idx: u32,
    pub pad0: u32,
}

/// Push-data args for MiniEngine `fxaa_cs_resolve.slang`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FxaaCsResolveArgs {
    pub indirect_ptr: u64,   // VkDispatchIndirectCommand[2] (6 x uint32_t)
    pub work_queue_ptr: u64,
    pub work_count_ptr: u64,
    pub last_queue_idx: u32,
    pub pad0: u32,
}

/// Push-data args for MiniEngine `fxaa_cs_pass2.slang` (vertical = 0 for H edges, 1 for V edges).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FxaaCsPass2Args {
    pub rcp_frame: [f32; 4],
    pub work_queue_ptr: u64,
    pub color_queue_ptr: u64,
    pub luma_tex_idx: u32,
    pub dst_uav_idx: u32,
    pub linear_sampler_idx: u32,
    pub last_queue_idx: u32,
    pub vertical: u32,
    pub width: u32,
    pub height: u32,
    pub pad0: u32,
}

/// Shared push-data args for all SMAA PS & CS passes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmaaArgs {
    pub rt_metrics: [f32; 4], // xy = 1/W, 1/H; zw = W, H
    pub color_tex_idx: u32,
    pub edges_tex_idx: u32,
    pub blend_tex_idx: u32,
    pub area_tex_idx: u32,
    pub search_tex_idx: u32,
    pub dst_uav_idx: u32,
    pub linear_sampler_idx: u32,
    pub point_sampler_idx: u32,
    pub width: u32,
    pub height: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smaa_luts_and_spirv_blobs_embedded() {
        assert_eq!(AREA_TEX_RG8.len(), (AREA_TEX_WIDTH * AREA_TEX_HEIGHT * 2) as usize);
        assert_eq!(SEARCH_TEX_R8.len(), (SEARCH_TEX_WIDTH * SEARCH_TEX_HEIGHT) as usize);
        for (name, spv) in [
            ("fxaa_ps", FXAA_PS_SPV),
            ("fxaa_cs_pass1", FXAA_CS_PASS1_SPV),
            ("fxaa_cs_resolve", FXAA_CS_RESOLVE_SPV),
            ("fxaa_cs_pass2", FXAA_CS_PASS2_SPV),
            ("smaa_ps_edge", SMAA_PS_EDGE_SPV),
            ("smaa_ps_weight", SMAA_PS_WEIGHT_SPV),
            ("smaa_ps_blend", SMAA_PS_BLEND_SPV),
            ("smaa_cs_edge", SMAA_CS_EDGE_SPV),
            ("smaa_cs_weight", SMAA_CS_WEIGHT_SPV),
            ("smaa_cs_blend", SMAA_CS_BLEND_SPV),
        ] {
            assert!(spv.len() >= 20 && spv.len() % 4 == 0, "{name} bad spirv len");
            let magic = u32::from_le_bytes(spv[0..4].try_into().unwrap());
            assert_eq!(magic, 0x0723_0203, "{name} bad SPIR-V magic");
        }
    }
}

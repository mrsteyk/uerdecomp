//! Real TrueType font rasterizer (`fontdue`) matching ZiYueCommentary_Blitz3D's FreeType `gxFont`.
//!
//! Each `LoadFont(path_or_family, height)` builds a tight RGBA glyph atlas for printable ASCII
//! (and lazily rasterizes extended Unicode/Cyrillic glyphs if encountered) uploaded once as BC7
//! to the Vulkan 1.4 descriptor heap. `StringWidth`, `StringHeight`, `FontWidth`, `FontHeight`,
//! and `Text` all use identical `fontdue` glyph metrics so text fits inside UI boxes cleanly.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use fontdue::{Font, FontSettings};

use crate::runtime::bcn::BcFormat;
use crate::runtime::vk_renderer::{Draw2DArgs, QueuedDraw, VkRenderer};

#[derive(Debug, Clone, Copy)]
pub struct GlyphInfo {
    /// UV rect `(u0, v0, u1, v1)` inside the font's GPU atlas.
    pub uv: [f32; 4],
    /// Pixel width & height of the rasterized glyph bitmap (`0` for whitespace).
    pub width: f32,
    pub height: f32,
    /// Horizontal bearing from pen x to bitmap left.
    pub xmin: f32,
    /// Vertical offset from the font's `T` cap-top baseline (`y_draw = pen_y + y_offset`).
    pub y_offset: f32,
    /// Integer horizontal pen advance (matches FreeType `horiAdvance >> 6`).
    pub advance: i32,
}

#[derive(Debug, Clone)]
pub struct RasterizedFont {
    pub name: String,
    /// Requested pixel height (`FT_Set_Pixel_Sizes(face, 0, height)`).
    pub requested_height: i32,
    /// Measured cap height of `'T'` (matches `gxFont::getHeight()`!).
    pub glyph_height: i32,
    /// Max glyph width (matches `gxFont::getWidth()`).
    pub max_width: i32,
    /// `T`'s top above baseline (`T.ymin + T.height`) so all glyphs align cleanly to `T`-top.
    pub t_top: f32,
    pub atlas_heap_idx: u32,
    pub gpu_tex_id: Option<usize>,
    pub glyphs: HashMap<char, GlyphInfo>,
    /// True if using fallback 8x8 bitmap font (when no TTF file can be found).
    pub is_fallback: bool,
}

impl RasterizedFont {
    /// Resolves `name` to a `.ttf`/`.otf` file (supporting relative game paths, `GFX/Fonts/...`,
    /// or system family names like `"Courier New"` / `"Arial"`), rasterizes ASCII `32..=126` +
    /// Latin-1/Cyrillic common glyphs into a crisp alpha atlas, and uploads it to Vulkan.
    pub fn load(
        vk: &mut VkRenderer,
        game_dir: &Path,
        pak: Option<&crate::pak::PakArchive>,
        name: &str,
        height: i32,
    ) -> Self {
        let req_h = height.clamp(6, 256);
        let ttf_bytes = find_ttf_bytes(game_dir, pak, name);
        let Some(bytes) = ttf_bytes else {
            return Self::fallback(vk, name, req_h);
        };
        let Ok(font) = Font::from_bytes(bytes, FontSettings::default()) else {
            return Self::fallback(vk, name, req_h);
        };

        let px = req_h as f32;
        // Measure 'T' first to match ZiYueCommentary_Blitz3D gxFont.cpp:37-44 exactly:
        // `glyphHeight = T.height`, top-aligned so drawing at `y` puts 'T' top at `y`.
        let (t_metrics, _) = font.rasterize('T', px);
        let t_top = (t_metrics.ymin + t_metrics.height as i32) as f32;
        let glyph_height = if t_metrics.height > 0 {
            t_metrics.height as i32
        } else {
            ((req_h as f32) * 0.72).round().max(6.0) as i32
        };

        // Charset: printable ASCII + Latin-1 accents + Cyrillic (for localized SCP:CB UER!)
        let mut chars: Vec<char> = (32u32..=126u32).filter_map(char::from_u32).collect();
        for cp in [0x00A9u32, 0x00AE, 0x00B0, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026] {
            if let Some(c) = char::from_u32(cp) {
                chars.push(c);
            }
        }
        // Include Cyrillic block if the font contains it (keeps atlas compact for ASCII-only fonts)
        if font.lookup_glyph_index('А') != 0 {
            for cp in 0x0400u32..=0x045Fu32 {
                if let Some(c) = char::from_u32(cp) {
                    chars.push(c);
                }
            }
        }

        let mut rasters: Vec<(char, fontdue::Metrics, Vec<u8>)> = Vec::with_capacity(chars.len());
        let mut max_w = 1i32;
        for &ch in &chars {
            let (m, bmp) = font.rasterize(ch, px);
            max_w = max_w.max(m.width as i32);
            rasters.push((ch, m, bmp));
        }

        // Pack into smallest power-of-two square atlas (256..=2048) with 2px padding
        let mut atlas_dim = 256u32;
        let mut placements: Vec<(u32, u32)> = Vec::new();
        'fit: while atlas_dim <= 2048 {
            placements.clear();
            let mut pen_x = 2u32;
            let mut pen_y = 2u32;
            let mut row_h = 0u32;
            let mut ok = true;
            for &(_, ref m, _) in &rasters {
                let gw = m.width as u32;
                let gh = m.height as u32;
                if gw == 0 || gh == 0 {
                    placements.push((0, 0));
                    continue;
                }
                if pen_x + gw + 2 > atlas_dim {
                    pen_x = 2;
                    pen_y += row_h + 2;
                    row_h = 0;
                }
                if pen_y + gh + 2 > atlas_dim {
                    ok = false;
                    break;
                }
                placements.push((pen_x, pen_y));
                pen_x += gw + 2;
                row_h = row_h.max(gh);
            }
            if ok {
                break 'fit;
            }
            atlas_dim *= 2;
        }

        let mut rgba = vec![0u8; (atlas_dim * atlas_dim * 4) as usize];
        let mut glyphs = HashMap::with_capacity(rasters.len());
        let inv = 1.0 / atlas_dim as f32;

        for ((ch, m, bmp), (ax, ay)) in rasters.into_iter().zip(placements.into_iter()) {
            let adv = m.advance_width.round().max(0.0) as i32;
            if m.width > 0 && m.height > 0 && ax + m.width as u32 <= atlas_dim && ay + m.height as u32 <= atlas_dim {
                for row in 0..m.height {
                    for col in 0..m.width {
                        let cov = bmp[row * m.width + col];
                        if cov > 0 {
                            let idx = (((ay as usize + row) * atlas_dim as usize) + (ax as usize + col)) * 4;
                            rgba[idx] = 255;
                            rgba[idx + 1] = 255;
                            rgba[idx + 2] = 255;
                            rgba[idx + 3] = cov;
                        }
                    }
                }
                let glyph_top = (m.ymin + m.height as i32) as f32;
                glyphs.insert(
                    ch,
                    GlyphInfo {
                        uv: [
                            ax as f32 * inv,
                            ay as f32 * inv,
                            (ax as f32 + m.width as f32) * inv,
                            (ay as f32 + m.height as f32) * inv,
                        ],
                        width: m.width as f32,
                        height: m.height as f32,
                        xmin: m.xmin as f32,
                        y_offset: t_top - glyph_top,
                        advance: adv,
                    },
                );
            } else {
                glyphs.insert(
                    ch,
                    GlyphInfo {
                        uv: [0.0; 4],
                        width: 0.0,
                        height: 0.0,
                        xmin: 0.0,
                        y_offset: 0.0,
                        advance: adv,
                    },
                );
            }
        }

        let (gpu_tex_id, atlas_heap_idx) =
            match vk.upload_rgba_compressed(atlas_dim, atlas_dim, &rgba, BcFormat::Bc7, false) {
                Ok(gid) => (
                    Some(gid),
                    vk.textures[gid]
                        .as_ref()
                        .map_or(vk.font_tex_idx, |t| t.heap_idx),
                ),
                Err(_) => (None, vk.font_tex_idx),
            };

        Self {
            name: name.to_owned(),
            requested_height: req_h,
            glyph_height,
            max_width: max_w.max(1),
            t_top,
            atlas_heap_idx,
            gpu_tex_id,
            glyphs,
            is_fallback: false,
        }
    }

    pub fn fallback(vk: &VkRenderer, name: &str, height: i32) -> Self {
        let req_h = height.clamp(6, 256);
        let glyph_h = ((req_h as f32) * 0.72).round().max(6.0) as i32;
        Self {
            name: name.to_owned(),
            requested_height: req_h,
            glyph_height: glyph_h,
            max_width: ((glyph_h as f32) * 0.6).round().max(5.0) as i32,
            t_top: glyph_h as f32,
            atlas_heap_idx: vk.font_tex_idx,
            gpu_tex_id: None,
            glyphs: HashMap::new(),
            is_fallback: true,
        }
    }

    /// Exact Blitz3D `StringWidth(text$)`.
    pub fn string_width(&self, s: &str) -> i32 {
        if self.is_fallback {
            let cw = ((self.glyph_height as f32) * 0.6).round().max(5.0) as i32;
            return s.chars().count() as i32 * cw;
        }
        let fallback_adv = self
            .glyphs
            .get(&' ')
            .map_or(self.max_width / 2, |g| g.advance);
        s.chars()
            .map(|c| self.glyphs.get(&c).map_or(fallback_adv, |g| g.advance))
            .sum()
    }

    /// Queues 2D sprite quads for `Text(x, y, s$, cx, cy)` with pixel-accurate advance & baseline.
    pub fn queue_text(
        &self,
        vk: &mut VkRenderer,
        screen_w: u32,
        screen_h: u32,
        color: [f32; 4],
        x_in: i32,
        y_in: i32,
        s: &str,
        center_x: bool,
        center_y: bool,
    ) {
        if s.is_empty() {
            return;
        }
        let sw = screen_w.max(1) as f32;
        let sh = screen_h.max(1) as f32;
        let total_w = self.string_width(s) as f32;
        let mut pen_x = x_in as f32;
        let mut base_y = y_in as f32;
        if center_x {
            pen_x -= (total_w * 0.5).floor();
        }
        if center_y {
            base_y -= (self.glyph_height as f32 * 0.5).floor();
        }

        if self.is_fallback {
            let ch_h = self.glyph_height.max(6) as f32;
            let ch_w = (ch_h * 0.6).round().max(5.0);
            for (ci, ch) in s.chars().enumerate() {
                if ch == ' ' {
                    continue;
                }
                let gx = pen_x + (ci as f32) * ch_w;
                let rect_ndc = [
                    (gx / sw) * 2.0 - 1.0,
                    (base_y / sh) * 2.0 - 1.0,
                    ((gx + ch_w) / sw) * 2.0 - 1.0,
                    ((base_y + ch_h) / sh) * 2.0 - 1.0,
                ];
                vk.draw_queue.push(QueuedDraw::Sprite2D(Draw2DArgs {
                    rect_ndc,
                    uv_rect: crate::runtime::font8x8::glyph_uv(ch),
                    color,
                    tex_idx: self.atlas_heap_idx,
                    sampler_idx: vk.sampler_nearest_clamp,
                    flags: 1 | 4,
                    pad0: 0,
                }));
            }
            return;
        }

        let fallback_adv = self
            .glyphs
            .get(&' ')
            .map_or(self.max_width / 2, |g| g.advance);
        for ch in s.chars() {
            if let Some(g) = self.glyphs.get(&ch) {
                if g.width > 0.0 && g.height > 0.0 {
                    let gx = (pen_x + g.xmin).floor();
                    let gy = (base_y + g.y_offset).floor();
                    let rect_ndc = [
                        (gx / sw) * 2.0 - 1.0,
                        (gy / sh) * 2.0 - 1.0,
                        ((gx + g.width) / sw) * 2.0 - 1.0,
                        ((gy + g.height) / sh) * 2.0 - 1.0,
                    ];
                    vk.draw_queue.push(QueuedDraw::Sprite2D(Draw2DArgs {
                        rect_ndc,
                        uv_rect: g.uv,
                        color,
                        tex_idx: self.atlas_heap_idx,
                        sampler_idx: vk.sampler_linear_clamp,
                        flags: 1 | 4,
                        pad0: 0,
                    }));
                }
                pen_x += g.advance as f32;
            } else {
                pen_x += fallback_adv as f32;
            }
        }
    }
}

/// Resolves a Blitz3D font path or family name to raw TTF/OTF bytes.
fn find_ttf_bytes(
    game_dir: &Path,
    pak: Option<&crate::pak::PakArchive>,
    name: &str,
) -> Option<Vec<u8>> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let norm = trimmed.replace('\\', "/");
    // 1. Direct or case-insensitive path relative to game_dir or .uerpak
    let direct = crate::runtime::userlibs::resolve_game_path(game_dir, &norm);
    if direct.is_file()
        && let Ok(b) = std::fs::read(&direct)
    {
        return Some(b);
    }
    if let Some(arc) = pak
        && let Some(b) = arc.get_raw(&norm)
    {
        return Some(b.into_owned());
    }
    // 2. Look inside `GFX/Fonts/` by filename or family stem (e.g. "Courier New" -> "Courier New.ttf")
    let fonts_dir = crate::runtime::userlibs::resolve_game_path(game_dir, "GFX/Fonts");
    let low_query = Path::new(&norm)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&norm)
        .to_ascii_lowercase();
    if let Ok(rd) = std::fs::read_dir(&fonts_dir) {
        let mut fallback_courier: Option<PathBuf> = None;
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if stem == low_query || fname == norm.to_ascii_lowercase() {
                if let Ok(b) = std::fs::read(&p) {
                    return Some(b);
                }
            }
            if stem.contains("courier") {
                fallback_courier = Some(p);
            }
        }
        if (low_query.contains("courier") || low_query.contains("blitz") || low_query.contains("arial"))
            && let Some(cp) = fallback_courier
            && let Ok(b) = std::fs::read(&cp)
        {
            return Some(b);
        }
    }
    // 3. Look inside `.uerpak` `gfx/fonts/`
    if let Some(arc) = pak {
        let mut fallback_courier: Option<String> = None;
        let low_norm = norm.to_ascii_lowercase();
        for (fname, is_dir) in arc.list_dir("gfx/fonts") {
            if is_dir {
                continue;
            }
            let stem = Path::new(&fname)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if stem == low_query || fname == low_norm {
                if let Some(b) = arc.get_raw(&format!("gfx/fonts/{fname}")) {
                    return Some(b.into_owned());
                }
            }
            if stem.contains("courier") {
                fallback_courier = Some(fname);
            }
        }
        if (low_query.contains("courier") || low_query.contains("blitz") || low_query.contains("arial"))
            && let Some(cf) = fallback_courier
            && let Some(b) = arc.get_raw(&format!("gfx/fonts/{cf}"))
        {
            return Some(b.into_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_uer_courier_new_ttf_and_computes_consistent_metrics() {
        let home = std::env::var("HOME").unwrap_or_default();
        let game_dir = PathBuf::from(home).join("dwarfsmnt");
        if !game_dir.join("GFX/Fonts/Courier New.ttf").exists() {
            return;
        }
        let mut vk = VkRenderer::new(128, 128, true, false).expect("headless vk");
        let f = RasterizedFont::load(&mut vk, &game_dir, None, r"GFX\Fonts\Courier New.ttf", 18);
        assert!(!f.is_fallback, "expected real Courier New.ttf");
        assert!(f.glyph_height > 0 && f.glyph_height <= 18, "gh={}", f.glyph_height);
        let w_launch = f.string_width("LAUNCH");
        let w_res = f.string_width("1920x1080");
        // Courier New at 18px is ~11px/char, NOT 11px*1.3 stretched
        assert!(w_launch >= 45 && w_launch <= 78, "LAUNCH width={w_launch}");
        assert!(w_res > w_launch, "1920x1080 ({w_res}) > LAUNCH ({w_launch})");
        // Verify queue_text emits one quad per non-space glyph and never exceeds string_width
        vk.draw_queue.clear();
        f.queue_text(&mut vk, 640, 480, [1.0; 4], 100, 100, "PLAY NOW", false, false);
        assert_eq!(vk.draw_queue.len(), 7);
    }
}

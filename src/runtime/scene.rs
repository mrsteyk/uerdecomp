//! Blitz3D 3D scenegraph, entity/mesh/surface/brush/texture/image/font/effect handles,
//! B3D/RMESH/procedural geometry loaders, and left-handed matrix/camera math.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use crate::runtime::bcn::{BcFormat, choose_bc_format};
use crate::runtime::bvh::SurfaceBvh;
use crate::runtime::userlibs::resolve_game_path;
use crate::runtime::vk_renderer::{
    DeferredFrameContext, DeferredLight, Draw2DArgs, Draw3DArgs, QueuedDraw, Vertex3D, VkRenderer,
};


/// Decodes an image file by sniffing magic bytes first (handles SCP:CB UER assets such as
/// `Door01.jpg`, `KeyPad.jpg`, `dirtymetal.jpg`, `air_duct.jpg` that are PNGs named `.jpg`!).
pub fn open_image_guessed(path: &Path) -> image::ImageResult<image::DynamicImage> {
    let reader = image::ImageReader::open(path)?.with_guessed_format()?;
    reader.decode()
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityKind {
    Pivot,
    Camera,
    Light,
    Mesh,
    Sprite,
}

#[derive(Debug, Clone)]
pub struct BoneNode {
    pub parent: Option<usize>,
    pub bind_pos: [f32; 3],
    pub bind_scale: [f32; 3],
    pub bind_rot: [f32; 4],
    pub inv_bind_world: [f32; 16],
    pub pos_keys: Vec<(f32, [f32; 3])>,
    pub scale_keys: Vec<(f32, [f32; 3])>,
    pub rot_keys: Vec<(f32, [f32; 4])>,
}

#[derive(Debug, Clone)]
pub struct Skeleton {
    pub frames: f32,
    pub fps: f32,
    pub bones: Vec<BoneNode>,
}

impl Skeleton {
    #[inline]
    fn sample_vec3(keys: &[(f32, [f32; 3])], t: f32, default: [f32; 3]) -> [f32; 3] {
        if keys.is_empty() {
            return default;
        }
        if t <= keys[0].0 || keys.len() == 1 {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if t >= keys[last].0 {
            return keys[last].1;
        }
        let idx = keys.partition_point(|&(f, _)| f <= t).saturating_sub(1);
        let (t0, v0) = keys[idx];
        let (t1, v1) = keys[idx + 1];
        let a = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
        [
            v0[0] + (v1[0] - v0[0]) * a,
            v0[1] + (v1[1] - v0[1]) * a,
            v0[2] + (v1[2] - v0[2]) * a,
        ]
    }

    #[inline]
    fn sample_quat(keys: &[(f32, [f32; 4])], t: f32, default: [f32; 4]) -> [f32; 4] {
        if keys.is_empty() {
            return default;
        }
        if t <= keys[0].0 || keys.len() == 1 {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if t >= keys[last].0 {
            return keys[last].1;
        }
        let idx = keys.partition_point(|&(f, _)| f <= t).saturating_sub(1);
        let (t0, q0) = keys[idx];
        let (t1, mut q1) = keys[idx + 1];
        let a = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
        let dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
        if dot < 0.0 {
            q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
        }
        quat_norm([
            q0[0] + (q1[0] - q0[0]) * a,
            q0[1] + (q1[1] - q0[1]) * a,
            q0[2] + (q1[2] - q0[2]) * a,
            q0[3] + (q1[3] - q0[3]) * a,
        ])
    }

    /// Evaluates `world_bone[i] * inv_bind_world[i]` into reusable scratch buffers (zero heap allocs!).
    pub fn eval_skin_matrices_into(
        &self,
        anim_time: f32,
        worlds: &mut Vec<[f32; 16]>,
        out: &mut Vec<[f32; 16]>,
    ) {
        let n = self.bones.len();
        worlds.resize(n, mat4_identity());
        out.resize(n, mat4_identity());
        for i in 0..n {
            let b = &self.bones[i];
            let p = Self::sample_vec3(&b.pos_keys, anim_time, b.bind_pos);
            let s = Self::sample_vec3(&b.scale_keys, anim_time, b.bind_scale);
            let r = Self::sample_quat(&b.rot_keys, anim_time, b.bind_rot);
            let local = mat4_from_trs_quat(p, r, s);
            worlds[i] = match b.parent {
                Some(pi) if pi < i => mat4_mul(worlds[pi], local),
                _ => local,
            };
            out[i] = mat4_mul(worlds[i], b.inv_bind_world);
        }
    }

    /// Evaluates `world_bone[i] * inv_bind_world[i]` for every bone at `anim_time`.
    pub fn eval_skin_matrices(&self, anim_time: f32) -> Vec<[f32; 16]> {
        let mut worlds = Vec::with_capacity(self.bones.len());
        let mut out = Vec::with_capacity(self.bones.len());
        self.eval_skin_matrices_into(anim_time, &mut worlds, &mut out);
        out
    }
}

#[derive(Debug, Clone)]
pub struct Surface {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    /// Optional per-vertex GPU skin weights: `[packed_4x_u8_bone_idx, packed_4x_u8_norm_weight]`.
    pub skin_weights: Vec<[u32; 2]>,
    pub brush: u32,
    pub brush_data: Option<BrushRes>,
    pub gpu_mesh_id: Option<usize>,
    pub dirty: bool,
    pub local_aabb: Option<([f32; 3], [f32; 3])>,
    pub bvh: Option<SurfaceBvh>,
}

impl Surface {
    #[inline]
    pub fn invalidate_geom(&mut self) {
        self.dirty = true;
        self.local_aabb = None;
        self.bvh = None;
    }

    pub fn ensure_aabb(&mut self) -> Option<([f32; 3], [f32; 3])> {
        if let Some(b) = self.local_aabb {
            return Some(b);
        }
        if self.vertices.is_empty() {
            return None;
        }
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for c in 0..3 {
                if v.pos[c] < bmin[c] {
                    bmin[c] = v.pos[c];
                }
                if v.pos[c] > bmax[c] {
                    bmax[c] = v.pos[c];
                }
            }
        }
        self.local_aabb = Some((bmin, bmax));
        Some((bmin, bmax))
    }

    pub fn ensure_bvh(&mut self) -> Option<&SurfaceBvh> {
        if self.bvh.is_none() {
            if self.indices.len() < 3 || self.vertices.is_empty() {
                return None;
            }
            let bvh = SurfaceBvh::build(&self.vertices, &self.indices);
            if let Some(aabb) = bvh.root_aabb() {
                self.local_aabb = Some(aabb);
            }
            self.bvh = Some(bvh);
        }
        self.bvh.as_ref()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CollisionHit {
    pub entity: u32,
    pub entity_type: i32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct Entity {
    pub kind: EntityKind,
    pub name: String,
    pub parent: u32,
    pub children: Vec<u32>,
    pub pos: [f32; 3],
    pub rot: [f32; 4], // Blitz3D geom.h quaternion [w, x, y, z]
    pub scale: [f32; 3],
    // Dirty-propagated world transform & world AABB caches (avoids O(N) mat4_mul + transform_aabb per frame!)
    pub world_dirty: bool,
    pub children_dirty: bool,
    pub inv_world_dirty: bool,
    pub cached_world: [f32; 16],
    pub cached_inv_world: [f32; 16],
    pub cached_world_aabb: Option<([f32; 3], [f32; 3])>,
    pub color: [f32; 4],
    pub shininess: f32,
    pub blend: u32,
    pub fx: u32,
    pub order: i32,
    pub hidden: bool,
    pub entity_type: i32,
    pub pick_mode: i32,
    pub pick_obscurer: bool,
    pub auto_fade: Option<(f32, f32)>,
    pub coll_box: ([f32; 3], [f32; 3]),
    pub radius: [f32; 2],
    pub cull_box: ([f32; 3], [f32; 3]),
    pub collisions: Vec<CollisionHit>,
    pub mask: i32,
    pub effect: u32,
    pub instance_of: u32,
    /// Number of entities referencing `self` via `EntityInstance` (exact UER `Model::instances`).
    /// When > 0, `self` is an instanced template and only renders via its instances (`sub_1008F560`).
    pub instance_count: u32,
    pub destructor_fn: u32,
    pub textures: [u32; 8],
    pub brush: u32,
    pub brush_data: Option<BrushRes>,
    // Mesh data
    pub surfaces: Vec<Surface>,
    pub skeleton: Option<std::sync::Arc<Skeleton>>,
    pub anim_time: f32,
    pub anim_len: f32,
    pub anim_seq: i32,
    pub anim_mode: i32,
    pub anim_speed: f32,
    /// Extracted animation sequences `(first_frame, length)` indexed by Blitz3D seq ID:
    /// seq 0 is the full B3D animation `(0.0, frames)`; `ExtractAnimSeq(first, last, src)` appends seq 1, 2, ...
    pub anim_seqs: Vec<(f32, f32)>,
    pub cam_zoom: f32,
    pub cam_near: f32,
    pub cam_far: f32,
    pub cam_proj_mode: i32,
    pub cam_cls_color: [f32; 3],
    pub cam_cls_mode: (bool, bool),
    pub cam_fog_mode: i32,
    pub cam_fog_color: [f32; 3],
    pub cam_fog_range: (f32, f32),
    pub cam_viewport: [i32; 4],
    pub cam_reverse_z: bool,
    pub cam_color_write: bool,
    // Sprite data
    pub sprite_scale: [f32; 2],
    pub sprite_view_mode: i32,
}

impl Entity {
    pub fn new(kind: EntityKind, parent: u32) -> Self {
        Self {
            kind,
            name: String::new(),
            parent,
            children: Vec::new(),
            pos: [0.0, 0.0, 0.0],
            rot: QUAT_IDENTITY,
            scale: [1.0, 1.0, 1.0],
            world_dirty: true,
            children_dirty: false,
            inv_world_dirty: true,
            cached_world: mat4_identity(),
            cached_inv_world: mat4_identity(),
            cached_world_aabb: None,
            color: [1.0, 1.0, 1.0, 1.0],
            shininess: 0.0,
            blend: 1,
            fx: 0,
            order: 0,
            hidden: false,
            entity_type: 0,
            pick_mode: 0,
            radius: [0.5, 0.5],
            cull_box: ([-1.0; 3], [1.0; 3]),
            mask: -1,
            effect: 0,
            instance_of: 0,
            instance_count: 0,
            collisions: Vec::new(),
            destructor_fn: 0,
            textures: [0; 8],
            brush: 0,
            brush_data: None,
            surfaces: Vec::new(),
            skeleton: None,
            anim_time: 0.0,
            anim_len: -1.0,
            anim_seq: 0,
            anim_mode: 0,
            anim_speed: 0.0,
            anim_seqs: Vec::new(),
            pick_obscurer: true,
            auto_fade: None,
            coll_box: ([-1.0; 3], [1.0; 3]),
            cam_zoom: 1.0,
            cam_near: 0.1,
            cam_far: 1000.0,
            cam_proj_mode: 1,
            cam_cls_color: [0.0, 0.0, 0.0],
            cam_cls_mode: (true, true),
            cam_fog_mode: 0,
            cam_fog_color: [0.0, 0.0, 0.0],
            cam_fog_range: (1.0, 100.0),
            cam_viewport: [0, 0, 1280, 720],
            cam_reverse_z: false,
            cam_color_write: true,
            sprite_scale: [1.0, 1.0],
            sprite_view_mode: 1,
        }
    }

    pub fn class_name(&self) -> &'static str {
        match self.kind {
            EntityKind::Pivot => "Pivot",
            EntityKind::Camera => "Camera",
            EntityKind::Light => "Light",
            EntityKind::Mesh => "Mesh",
            EntityKind::Sprite => "Sprite",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TextureRes {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub flags: i32,
    pub blend: i32,
    pub coords: i32,
    pub scale: [f32; 2],
    pub pos: [f32; 2],
    pub gpu_tex_id: Option<usize>,
    pub heap_idx: u32,
    pub bc_format: BcFormat,
    /// Optional `TextureCube` descriptor heap slot for Blitz3D cubemaps (`flags & 128` / `EnvMaps`).
    pub cube_heap_idx: u32,
    /// Optional CPU RGBA copy for LockBuffer/ReadPixelFast/WritePixelFast/SaveBuffer
    pub cpu_rgba: Vec<u8>,
    pub refcount: u32,
    pub is_image_tex: bool,
    /// True if this render-target (`rt_*`) texture has real content (CopyRect BackBuffer or Cls fill)
    /// and should be drawn by `DrawBuffer` (e.g. Blink BlackOverlay & ArkBlur!).
    pub drawable_rt: bool,
}
#[derive(Debug, Clone)]
pub struct ImageRes {
    pub width: u32,
    pub height: u32,
    pub handle: [f32; 2],
    pub mask_rgb: Option<[u8; 3]>,
    pub frames: Vec<u32>, // texture handles
    pub frame_w: u32,
    pub frame_h: u32,
    pub angle_deg: f32,
}

#[derive(Debug, Clone)]
pub struct BrushRes {
    pub color: [f32; 4],
    pub shininess: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub has_material: bool,
    pub blend: u32,
    pub fx: u32,
    pub effect: u32,
    pub textures: [u32; 8],
}

impl Default for BrushRes {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            shininess: 0.0,
            roughness: 0.0,
            metallic: 0.0,
            has_material: false,
            blend: 1,
            fx: 0,
            effect: 0,
            textures: [0; 8],
        }
    }
}

pub const EFF_FULLBRIGHT: u32 = 1 << 0;
pub const EFF_DISABLEFOG: u32 = 1 << 1;
pub const EFF_MUL: u32 = 1 << 2;
pub const EFF_TRANSPARENT: u32 = 1 << 3;
pub const EFF_NORMALMAP: u32 = 1 << 4;
pub const EFF_ROUGHMAP: u32 = 1 << 5;
pub const EFF_EMISSIVEMAP: u32 = 1 << 6;
pub const EFF_ENVMAP: u32 = 1 << 7;
pub const EFF_FAKECURVE: u32 = 1 << 8;

pub const META_HIDDEN_BIT: u32 = 1 << 31;
pub const META_ALIVE_BIT: u32 = 1 << 30;
pub const META_PARENT_MASK: u32 = 0x3FFF_FFFF;

#[derive(Debug, Clone)]
pub struct EffectRes {
    pub file: String,
    pub defs: String,
    pub technique: String,
    pub is_deferred_skip: bool,
    pub def_flags: u32,
    pub emi_mul: f32,
    pub floats: HashMap<String, f32>,
    pub ints: HashMap<String, i32>,
    pub vectors: HashMap<String, [f32; 4]>,
    pub textures: HashMap<String, u32>,
    pub matrices: HashMap<String, [f32; 16]>,
}

impl EffectRes {
    pub fn compute_def_flags(defs: &str) -> u32 {
        let mut f = 0u32;
        if defs.contains("FULLBRIGHT") { f |= EFF_FULLBRIGHT; }
        if defs.contains("DISABLEFOG") { f |= EFF_DISABLEFOG; }
        if defs.contains("MUL") { f |= EFF_MUL; }
        if defs.contains("TRANSPARENT") { f |= EFF_TRANSPARENT; }
        if defs.contains("NORMALMAP") { f |= EFF_NORMALMAP; }
        if defs.contains("ROUGHMAP") { f |= EFF_ROUGHMAP; }
        if defs.contains("EMISSIVEMAP") { f |= EFF_EMISSIVEMAP; }
        if defs.contains("ENVMAP") { f |= EFF_ENVMAP; }
        if defs.contains("FAKECURVE") { f |= EFF_FAKECURVE; }
        f
    }
}

pub type FontRes = crate::runtime::font::RasterizedFont;
#[derive(Debug, Clone)]
pub struct BufferRes {
    pub width: u32,
    pub height: u32,
    pub tex_handle: Option<u32>,
}


/// Zero-hash O(1) monotonic-ID dense table replacing `HashMap<u32, V>` (eliminates SipHash in hot paths).
pub struct FlatMap<V> {
    slots: Vec<Option<V>>,
    count: usize,
}

impl<V> FlatMap<V> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            count: 0,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline(always)]
    pub fn get(&self, id: &u32) -> Option<&V> {
        self.slots.get(*id as usize).and_then(Option::as_ref)
    }

    #[inline(always)]
    pub fn get_mut(&mut self, id: &u32) -> Option<&mut V> {
        self.slots.get_mut(*id as usize).and_then(Option::as_mut)
    }

    #[inline(always)]
    pub fn contains_key(&self, id: &u32) -> bool {
        self.slots.get(*id as usize).is_some_and(Option::is_some)
    }

    #[inline]
    pub fn insert(&mut self, id: u32, val: V) -> Option<V> {
        let idx = id as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        let prev = self.slots[idx].replace(val);
        if prev.is_none() {
            self.count += 1;
        }
        prev
    }

    #[inline]
    pub fn remove(&mut self, id: &u32) -> Option<V> {
        let prev = self.slots.get_mut(*id as usize).and_then(Option::take);
        if prev.is_some() {
            self.count -= 1;
        }
        prev
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.count = 0;
    }

    pub fn retain<F: FnMut(&u32, &mut V) -> bool>(&mut self, mut f: F) {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let Some(v) = slot {
                let id = idx as u32;
                if !f(&id, v) {
                    *slot = None;
                    self.count -= 1;
                }
            }
        }
    }
}

impl<V> std::ops::Index<&u32> for FlatMap<V> {
    type Output = V;
    #[inline(always)]
    fn index(&self, id: &u32) -> &Self::Output {
        self.slots[*id as usize].as_ref().expect("FlatMap missing key")
    }
}
pub struct SceneState {
    pub entities: FlatMap<Entity>,
    camera_ids: Vec<u32>,
    collider_ids: Vec<u32>,
    light_ids: Vec<u32>,
    pickable_ids: Vec<u32>,
    obscurer_ids: Vec<u32>,
    /// Cache-line-dense (32B/entry) world AABB array for `entity_visible` raycasts (eliminates pointer chasing!).
    obscurer_cache: Vec<(u32, u32, [f32; 3], [f32; 3])>,
    pub obscurer_cache_dirty: bool,
    mesh_ids: Vec<u32>,
    /// Compact 4B/entity L2-resident metadata (bit31=hidden, bit30=alive, bits0..29=parent).
    /// Eliminates 672B Entity cache misses while skipping 98%+ hidden meshes in render_world!
    entity_meta: Vec<u32>,
    /// Entities currently animating (anim_mode != 0) so update_world touches ~15 entities, not 40k!
    animated_mesh_ids: Vec<u32>,
    any_entity_freed: bool,
    next_entity: u32,
    pub textures: FlatMap<TextureRes>,
    next_texture: u32,
    /// Optional zero-copy `mmap`-backed `.uerpak` cooked asset container (`--pak`).
    pub pak: Option<Arc<crate::pak::PakArchive>>,
    pub(crate) tex_file_cache: HashMap<(String, i32), (Option<usize>, u32, u32, u32, u32, BcFormat)>,
    /// Active global zone cubemap (`GFX/EnvMaps/{LCZ,HCZ,EZ,PD,...}_env.png`) for UER `GetIBL`.
    pub env_cube_idx: u32,
    pub images: FlatMap<ImageRes>,
    next_image: u32,
    pub brushes: FlatMap<BrushRes>,
    next_brush: u32,
    pub effects: FlatMap<EffectRes>,
    next_effect: u32,
    pub fonts: FlatMap<FontRes>,
    next_font: u32,
    pub buffers: FlatMap<BufferRes>,
    pub tex_buffers: FlatMap<u32>,
    next_buffer: u32,
    pub backbuffer_handle: u32,
    pub cur_buffer: u32,
    pub cur_font: u32,
    pub cur_color: [u8; 4],
    pub cls_color: [u8; 4],
    pub ambient_light: [f32; 3],
    pub wireframe: bool,
    pub graphics_level: i32,
    pub texture_divisor: i32,
    pub texture_aniso: i32,
    pub screen_w: u32,
    pub screen_h: u32,

    pub tformed: [f32; 3],
    pub projected: [f32; 2],
    pub picked_entity: u32,
    pub picked_surface: u32,
    pub picked_pos: [f32; 3],
    pub picked_norm: [f32; 3],
    pub last_tris_rendered: u32,
    pub last_batches: u32,
    pub collision_rules: Vec<(i32, i32)>,
    pub last_effect_error: String,
    pub pending_destructors: Vec<(u32, u32)>,
    // Reusable per-frame scratch buffers (zero heap allocs in update_world & render_world!)
    scratch_cams: Vec<u32>,
    scratch_dyn_ids: Vec<u32>,
    scratch_static_targets: Vec<(u32, u32, i32, [f32; 16], [f32; 16], [f32; 3], [f32; 3])>,
    scratch_tri_cands: Vec<u32>,
    scratch_bone_worlds: Vec<[f32; 16]>,
    scratch_bone_mats: Vec<[f32; 16]>,
}

impl SceneState {
    pub fn new(w: u32, h: u32) -> Self {
        let mut buffers = FlatMap::new();
        buffers.insert(
            1,
            BufferRes {
                width: w,
                height: h,
                tex_handle: None,
            },
        );
        let fonts = FlatMap::new();
        Self {
            entities: FlatMap::new(),
            collider_ids: Vec::new(),
            camera_ids: Vec::new(),
            pickable_ids: Vec::new(),
            obscurer_ids: Vec::new(),
            obscurer_cache: Vec::new(),
            obscurer_cache_dirty: true,
            light_ids: Vec::new(),
            mesh_ids: Vec::new(),
            entity_meta: Vec::with_capacity(65536),
            animated_mesh_ids: Vec::with_capacity(128),
            any_entity_freed: false,
            pak: None,
            next_entity: 1,
            textures: FlatMap::new(),
            next_texture: 1,
            tex_file_cache: HashMap::new(),
            env_cube_idx: 0,
            images: FlatMap::new(),
            next_image: 1,
            brushes: FlatMap::new(),
            next_brush: 1,
            effects: FlatMap::new(),
            next_effect: 1,
            fonts,
            next_font: 2,
            buffers,
            tex_buffers: FlatMap::new(),
            next_buffer: 2,
            backbuffer_handle: 1,
            cur_buffer: 1,
            cur_font: 1,
            cur_color: [255, 255, 255, 255],
            cls_color: [0, 0, 0, 255],
            ambient_light: [0.35, 0.35, 0.35],
            wireframe: false,
            graphics_level: 1,
            texture_divisor: 1,
            texture_aniso: 4,
            screen_w: w,
            screen_h: h,
            tformed: [0.0; 3],
            projected: [0.0; 2],
            picked_entity: 0,
            picked_surface: 0,
            picked_pos: [0.0; 3],
            picked_norm: [0.0, 1.0, 0.0],
            last_tris_rendered: 0,
            collision_rules: Vec::new(),
            last_batches: 0,
            last_effect_error: String::new(),
            pending_destructors: Vec::new(),
            scratch_cams: Vec::with_capacity(8),
            scratch_dyn_ids: Vec::with_capacity(64),
            scratch_static_targets: Vec::with_capacity(128),
            scratch_tri_cands: Vec::with_capacity(64),
            scratch_bone_worlds: Vec::with_capacity(64),
            scratch_bone_mats: Vec::with_capacity(64),
        }
    }

    pub fn alloc_entity(&mut self, kind: EntityKind, parent: u32) -> u32 {
        let id = self.next_entity;
        self.next_entity += 1;
        let mut e = Entity::new(kind, parent);
        match kind {
            EntityKind::Camera => {
                e.cam_viewport = [0, 0, self.screen_w as i32, self.screen_h as i32];
                self.camera_ids.push(id);
            }
            EntityKind::Light => self.light_ids.push(id),
            EntityKind::Mesh => self.mesh_ids.push(id),
            EntityKind::Sprite => {
                e.surfaces.push(build_sprite_surface());
                self.mesh_ids.push(id);
            }
            EntityKind::Pivot => {}
        }
        self.entities.insert(id, e);
        self.set_entity_meta(id, parent, false, true);
        if parent != 0
            && let Some(p) = self.entities.get_mut(&parent)
        {
            p.children.push(id);
        }
        id
    }

    #[inline(always)]
    fn set_entity_meta(&mut self, id: u32, parent: u32, hidden: bool, alive: bool) {
        let idx = id as usize;
        if idx >= self.entity_meta.len() {
            self.entity_meta.resize(idx + 1, 0);
        }
        let mut v = parent & META_PARENT_MASK;
        if alive {
            v |= META_ALIVE_BIT;
        }
        if hidden {
            v |= META_HIDDEN_BIT;
        }
        self.entity_meta[idx] = v;
    }

    #[inline(always)]
    pub fn set_entity_hidden(&mut self, id: u32, hidden: bool) {
        if let Some(e) = self.entities.get_mut(&id) {
            if e.hidden != hidden {
                e.hidden = hidden;
                self.obscurer_cache_dirty = true;
                let idx = id as usize;
                if idx < self.entity_meta.len() {
                    if hidden {
                        self.entity_meta[idx] |= META_HIDDEN_BIT;
                    } else {
                        self.entity_meta[idx] &= !META_HIDDEN_BIT;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn register_animated_entity(&mut self, id: u32) {
        if !self.animated_mesh_ids.contains(&id) {
            self.animated_mesh_ids.push(id);
        }
    }

    pub fn free_entity(&mut self, vk: &mut VkRenderer, id: u32) {
        if id == 0 {
            return;
        }
        if let Some(ent) = self.entities.remove(&id) {
            self.any_entity_freed = true;
            if ent.instance_of != 0
                && let Some(t) = self.entities.get_mut(&ent.instance_of)
            {
                t.instance_count = t.instance_count.saturating_sub(1);
            }
            let idx = id as usize;
            if idx < self.entity_meta.len() {
                self.entity_meta[idx] = 0;
            }
            for s in &ent.surfaces {
                if let Some(gm_id) = s.gpu_mesh_id {
                    vk.release_mesh(gm_id);
                }
            }
            if ent.destructor_fn != 0 {
                self.pending_destructors.push((ent.destructor_fn, id));
            }
            if ent.parent != 0
                && let Some(p) = self.entities.get_mut(&ent.parent)
            {
                p.children.retain(|&c| c != id);
            }
            for child in ent.children {
                self.free_entity(vk, child);
            }
        }
    }

    /// Exact UER `bbEntityInstance(e, target)` (`sub_1005FD40` / `sub_1007E380` / `sub_1007E3E0`):
    /// detaches `id` from any prior template, attaches to `target`, and maintains template `instance_count`.
    pub fn set_entity_instance(&mut self, id: u32, target: u32) {
        let old_target = match self.entities.get(&id) {
            Some(e) => e.instance_of,
            None => return,
        };
        if old_target == target {
            return;
        }
        if old_target != 0
            && let Some(old_t) = self.entities.get_mut(&old_target)
        {
            old_t.instance_count = old_t.instance_count.saturating_sub(1);
        }
        let needs_mesh_id = if let Some(e) = self.entities.get_mut(&id) {
            e.instance_of = target;
            target != 0 && e.kind == EntityKind::Pivot
        } else {
            false
        };
        if needs_mesh_id && !self.mesh_ids.contains(&id) {
            self.mesh_ids.push(id);
        }
        if target != 0
            && let Some(new_t) = self.entities.get_mut(&target)
        {
            new_t.instance_count = new_t.instance_count.saturating_add(1);
        }
    }

    /// Exact Blitz3D `bbEntityParent(e, p, global)` from `entity.cpp`/`bbblitz3d.cpp`.
    pub fn set_parent(&mut self, id: u32, new_parent: u32, global: bool) {
        let cur_p = self.entities.get(&id).map(|e| e.parent).unwrap_or(0);
        if cur_p == new_parent {
            return;
        }
        let old_world = if global {
            Some(self.world_matrix(id))
        } else {
            None
        };
        if cur_p != 0
            && let Some(p) = self.entities.get_mut(&cur_p)
        {
            p.children.retain(|&c| c != id);
        }
        if let Some(e) = self.entities.get_mut(&id) {
            e.parent = new_parent;
            let hidden = e.hidden;
            self.set_entity_meta(id, new_parent, hidden, true);
        }
        if new_parent != 0
            && let Some(p) = self.entities.get_mut(&new_parent)
            && !p.children.contains(&id)
        {
            p.children.push(id);
        }
        if let Some(wt) = old_world {
            self.set_world_tform(id, wt);
        } else {
            self.mark_transform_dirty(id);
        }
    }

    /// Marks `id` and all descendants dirty so cached world matrices & world AABBs recompute lazily once.
    /// Short-circuits immediately when `world_dirty` is already `true` (O(1) amortized!).
    pub fn mark_transform_dirty(&mut self, id: u32) {
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[0] = id;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let cur = stack[sp];
            let children = if let Some(e) = self.entities.get_mut(&cur) {
                if e.pick_mode != 0 && e.pick_obscurer {
                    self.obscurer_cache_dirty = true;
                }
                if e.world_dirty && e.children_dirty && e.cached_world_aabb.is_none() {
                    continue;
                }
                e.world_dirty = true;
                e.children_dirty = true;
                e.inv_world_dirty = true;
                e.cached_world_aabb = None;
                if e.children.is_empty() {
                    continue;
                }
                e.children.clone()
            } else {
                continue;
            };
            for c in children {
                if sp < stack.len() {
                    stack[sp] = c;
                    sp += 1;
                } else {
                    self.mark_transform_dirty(c);
                }
            }
        }
    }

    /// Lazily updates and returns the cached world matrix for `id` (updating ancestors top-down!).
    pub fn ensure_world_matrix(&mut self, id: u32) -> [f32; 16] {
        if let Some(e) = self.entities.get(&id)
            && !e.world_dirty
        {
            return e.cached_world;
        }
        let mut chain = [0u32; 32];
        let mut len = 0usize;
        let mut cur = id;
        while cur != 0 && len < 32 {
            if let Some(e) = self.entities.get(&cur) {
                chain[len] = cur;
                len += 1;
                if !e.world_dirty {
                    break;
                }
                cur = e.parent;
            } else {
                break;
            }
        }
        let mut m = mat4_identity();
        for &eid in chain[..len].iter().rev() {
            let Some(e) = self.entities.get(&eid) else {
                continue;
            };
            if !e.world_dirty {
                m = e.cached_world;
                if let Some(em) = self.entities.get_mut(&eid) {
                    em.children_dirty = false;
                }
                continue;
            }
            let local = mat4_from_trs_quat(e.pos, e.rot, e.scale);
            m = mat4_mul(m, local);
            if let Some(em) = self.entities.get_mut(&eid) {
                em.cached_world = m;
                em.world_dirty = false;
                em.children_dirty = false;
                em.inv_world_dirty = true;
                em.cached_world_aabb = None;
            }
        }
        m
    }

    /// Lazily updates and returns the cached inverse world matrix for `id`.
    pub fn ensure_inv_world(&mut self, id: u32) -> [f32; 16] {
        let world = self.ensure_world_matrix(id);
        if let Some(e) = self.entities.get(&id)
            && !e.inv_world_dirty
        {
            return e.cached_inv_world;
        }
        let inv = mat4_inverse(world);
        if let Some(e) = self.entities.get_mut(&id) {
            e.cached_inv_world = inv;
            e.inv_world_dirty = false;
        }
        inv
    }

    /// Lazily computes & caches `(world_matrix, world_aabb)` for `id` (O(1) on all static meshes!).
    pub fn ensure_world_aabb(&mut self, id: u32) -> Option<([f32; 16], [f32; 3], [f32; 3])> {
        let world = self.ensure_world_matrix(id);
        if let Some(e) = self.entities.get(&id)
            && let Some((bmin, bmax)) = e.cached_world_aabb
        {
            return Some((world, bmin, bmax));
        }
        let src_id = self.entities.get(&id).map_or(id, |e| {
            if e.instance_of != 0 { e.instance_of } else { id }
        });
        let mut lmin = [f32::INFINITY; 3];
        let mut lmax = [f32::NEG_INFINITY; 3];
        let mut any_v = false;
        if let Some(geom) = self.entities.get_mut(&src_id) {
            for surf in &mut geom.surfaces {
                if let Some((smin, smax)) = surf.ensure_aabb() {
                    for c in 0..3 {
                        lmin[c] = lmin[c].min(smin[c]);
                        lmax[c] = lmax[c].max(smax[c]);
                    }
                    any_v = true;
                }
            }
        }
        if !any_v {
            return None;
        }
        let (bmin, bmax) = transform_aabb(&world, lmin, lmax);
        if let Some(e) = self.entities.get_mut(&id) {
            e.cached_world_aabb = Some((bmin, bmax));
        }
        Some((world, bmin, bmax))
    }

    pub fn set_local_tform(&mut self, id: u32, m: [f32; 16]) {
        let pos = [m[12], m[13], m[14]];
        let sx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-6);
        let sy = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt().max(1e-6);
        let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt().max(1e-6);
        let rot = mat3_to_quat(
            [m[0] / sx, m[1] / sx, m[2] / sx],
            [m[4] / sy, m[5] / sy, m[6] / sy],
            [m[8] / sz, m[9] / sz, m[10] / sz],
        );
        if let Some(e) = self.entities.get_mut(&id) {
            e.pos = pos;
            e.scale = [sx, sy, sz];
            e.rot = rot;
        }
        self.mark_transform_dirty(id);
    }
    /// Exact Blitz3D `bbAlignToVector(e, nx, ny, nz, axis, rate)` from `bbblitz3d.cpp:1964-1987`.
    pub fn align_to_vector(&mut self, id: u32, nx: f32, ny: f32, nz: f32, axis: i32, rate: f32) {
        let l_sq = nx * nx + ny * ny + nz * nz;
        if l_sq <= 1e-12 {
            return;
        }
        let inv_l = 1.0 / l_sq.sqrt();
        let ax = [nx * inv_l, ny * inv_l, nz * inv_l];
        let q = self.world_rot(id);
        let (qi, qj, qk) = quat_to_mat3(q);
        let tv = match axis {
            1 => qi,
            2 => qj,
            _ => qk,
        };
        let dp = (ax[0] * tv[0] + ax[1] * tv[1] + ax[2] * tv[2]).clamp(-1.0, 1.0);
        if dp >= 1.0 - 1e-6 {
            return;
        }
        let (an, cp) = if dp <= -1.0 + 1e-6 {
            let an = std::f32::consts::PI * rate * 0.5;
            let cp = match axis {
                1 => qj,
                2 => qk,
                _ => qi,
            };
            (an, cp)
        } else {
            let an = dp.acos() * rate * 0.5;
            // ax.cross(tv) normalized
            let cx = ax[1] * tv[2] - ax[2] * tv[1];
            let cy = ax[2] * tv[0] - ax[0] * tv[2];
            let cz = ax[0] * tv[1] - ax[1] * tv[0];
            let cl = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-6);
            (an, [cx / cl, cy / cl, cz / cl])
        };
        let (s, c) = an.sin_cos();
        let dq = [c, cp[0] * s, cp[1] * s, cp[2] * s];
        self.set_world_rot(id, quat_norm(quat_mul(dq, q)));
    }

    pub fn set_world_tform(&mut self, id: u32, wt: [f32; 16]) {
        let parent = self.entities.get(&id).map_or(0, |e| e.parent);
        let local = if parent != 0 {
            let inv_p = mat4_inverse(self.world_matrix(parent));
            mat4_mul(inv_p, wt)
        } else {
            wt
        };
        self.set_local_tform(id, local);
    }

    pub fn set_world_pos(&mut self, id: u32, v: [f32; 3]) {
        let parent = self.entities.get(&id).map_or(0, |e| e.parent);
        let local = if parent != 0 {
            let inv_p = mat4_inverse(self.world_matrix(parent));
            mat4_transform_point(&inv_p, v)
        } else {
            v
        };
        if let Some(e) = self.entities.get_mut(&id) {
            e.pos = local;
        }
        self.mark_transform_dirty(id);
    }

    pub fn set_world_rot(&mut self, id: u32, q: [f32; 4]) {
        let parent = self.entities.get(&id).map_or(0, |e| e.parent);
        let local = if parent != 0 {
            quat_norm(quat_mul(quat_conj(self.world_rot(parent)), q))
        } else {
            quat_norm(q)
        };
        if let Some(e) = self.entities.get_mut(&id) {
            e.rot = local;
        }
        self.mark_transform_dirty(id);
    }

    pub fn set_world_scale(&mut self, id: u32, s: [f32; 3]) {
        let parent = self.entities.get(&id).map_or(0, |e| e.parent);
        let local = if parent != 0 {
            let ps = self.world_scale(parent);
            [
                s[0] / if ps[0].abs() > 1e-8 { ps[0] } else { 1.0 },
                s[1] / if ps[1].abs() > 1e-8 { ps[1] } else { 1.0 },
                s[2] / if ps[2].abs() > 1e-8 { ps[2] } else { 1.0 },
            ]
        } else {
            s
        };
        if let Some(e) = self.entities.get_mut(&id) {
            e.scale = local;
        }
        self.mark_transform_dirty(id);
    }

    pub fn alloc_image(&mut self, img: ImageRes) -> u32 {
        let id = self.next_image;
        self.next_image += 1;
        self.images.insert(id, img);
        id
    }

    pub fn alloc_font(&mut self, font: FontRes) -> u32 {
        let id = self.next_font;
        self.next_font += 1;
        self.fonts.insert(id, font);
        id
    }

    pub fn alloc_buffer(&mut self, buf: BufferRes) -> u32 {
        let id = self.next_buffer;
        self.next_buffer += 1;
        self.buffers.insert(id, buf);
        id
    }

    /// Returns a stable cached BufferRes handle for `tid`, avoiding per-frame allocations
    /// when `TextureBuffer` / `GetEntityTextureBuffer` is called in render loops.
    pub fn texture_buffer_handle(&mut self, tid: u32) -> u32 {
        let Some((w, h)) = self.textures.get(&tid).map(|t| (t.width, t.height)) else {
            return 0;
        };
        if let Some(&bid) = self.tex_buffers.get(&tid)
            && let Some(b) = self.buffers.get_mut(&bid)
        {
            b.width = w;
            b.height = h;
            return bid;
        }
        let bid = self.alloc_buffer(BufferRes {
            width: w,
            height: h,
            tex_handle: Some(tid),
        });
        self.tex_buffers.insert(tid, bid);
        bid
    }

    pub fn alloc_effect(&mut self, mut eff: EffectRes) -> u32 {
        eff.def_flags = EffectRes::compute_def_flags(&eff.defs);
        let id = self.next_effect;
        self.next_effect += 1;
        self.effects.insert(id, eff);
        id
    }

    pub fn copy_entity(&mut self, vk: &mut VkRenderer, src_id: u32, parent: u32) -> u32 {
        let Some(mut cloned) = self.entities.get(&src_id).cloned() else {
            return self.alloc_entity(EntityKind::Pivot, parent);
        };
        for s in &cloned.surfaces {
            if let Some(gm_id) = s.gpu_mesh_id {
                vk.retain_mesh(gm_id);
            }
        }
        let new_id = self.next_entity;
        self.next_entity += 1;
        let children = std::mem::take(&mut cloned.children);
        cloned.parent = parent;
        cloned.hidden = false;
        cloned.instance_of = 0;
        cloned.instance_count = 0;
        cloned.destructor_fn = 0;
        cloned.world_dirty = true;
        cloned.children_dirty = false;
        cloned.inv_world_dirty = true;
        cloned.cached_world_aabb = None;
        let kind = cloned.kind;
        let has_coll = cloned.entity_type != 0;
        let has_pick = cloned.pick_mode != 0;
        let has_obscurer = cloned.pick_mode != 0 && cloned.pick_obscurer;
        let is_anim = cloned.anim_mode != 0 && cloned.anim_speed != 0.0;
        self.entities.insert(new_id, cloned);
        self.set_entity_meta(new_id, parent, false, true);
        if is_anim {
            self.register_animated_entity(new_id);
        }
        match kind {
            EntityKind::Camera => self.camera_ids.push(new_id),
            EntityKind::Light => self.light_ids.push(new_id),
            EntityKind::Mesh | EntityKind::Sprite => self.mesh_ids.push(new_id),
            EntityKind::Pivot => {}
        }
        if has_coll {
            self.collider_ids.push(new_id);
        }
        if has_pick {
            self.pickable_ids.push(new_id);
        }
        if has_obscurer {
            self.obscurer_ids.push(new_id);
            self.obscurer_cache_dirty = true;
        }
        if parent != 0
            && let Some(p) = self.entities.get_mut(&parent)
        {
            p.children.push(new_id);
        }
        for c in children {
            self.copy_entity(vk, c, new_id);
        }
        new_id
    }

    /// Exact Blitz3D `bbCopyMesh(m, p)`: copies only mesh surfaces into a fresh Mesh entity under `p`.
    pub fn copy_mesh(&mut self, src_id: u32, parent: u32) -> u32 {
        let surfs = self
            .entities
            .get(&src_id)
            .map(|e| {
                e.surfaces
                    .iter()
                    .cloned()
                    .map(|mut s| {
                        s.gpu_mesh_id = None;
                        s.dirty = true;
                        s
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let new_id = self.alloc_entity(EntityKind::Mesh, parent);
        if let Some(e) = self.entities.get_mut(&new_id) {
            e.surfaces = surfs;
        }
        new_id
    }

    pub fn set_entity_type(&mut self, id: u32, coll_type: i32, recursive: bool) {
        let children = if let Some(e) = self.entities.get_mut(&id) {
            e.entity_type = coll_type;
            if recursive {
                e.children.clone()
            } else {
                Vec::new()
            }
        } else {
            return;
        };
        if coll_type != 0 && !self.collider_ids.contains(&id) {
            self.collider_ids.push(id);
        }
        for c in children {
            self.set_entity_type(c, coll_type, true);
        }
    }

    pub fn set_entity_pick_mode(&mut self, id: u32, mode: i32, obscurer: bool) {
        if let Some(e) = self.entities.get_mut(&id) {
            e.pick_mode = mode;
            e.pick_obscurer = obscurer;
            if mode != 0 && !self.pickable_ids.contains(&id) {
                self.pickable_ids.push(id);
            }
            if mode != 0 && obscurer {
                if !self.obscurer_ids.contains(&id) {
                    self.obscurer_ids.push(id);
                }
            } else {
                self.obscurer_ids.retain(|&x| x != id);
            }
            self.obscurer_cache_dirty = true;
        }
    }

    fn rebuild_obscurer_cache(&mut self) {
        self.obscurer_cache.clear();
        let obs_len = self.obscurer_ids.len();
        for mi in 0..obs_len {
            let mid = self.obscurer_ids[mi];
            let src_m = match self.entities.get(&mid) {
                Some(e) if e.pick_mode != 0 && e.pick_obscurer && !self.is_entity_hidden(mid) => {
                    if e.instance_of != 0 { e.instance_of } else { mid }
                }
                _ => continue,
            };
            if let Some((_, bmin, bmax)) = self.ensure_world_aabb(mid) {
                self.obscurer_cache.push((mid, src_m, bmin, bmax));
            }
        }
        self.obscurer_cache_dirty = false;
    }

    /// Exact Blitz3D `EntityVisible(src, dst)` (`sub_10087560` in `scp_cb_uer.exe`):
    /// casts ray from `src` to `dst` against all `pick_mode != 0 && pick_obscurer` meshes.
    /// Scans a contiguous 32B/entry AABB array (2 entries/cacheline, zero entity pointer chasing!).
    pub fn entity_visible(&mut self, src: u32, dst: u32) -> bool {
        if src == 0 || dst == 0 {
            return false;
        }
        let p0 = self.world_pos(src);
        let p1 = self.world_pos(dst);
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if len_sq < 1e-8 {
            return true;
        }
        let len = len_sq.sqrt();
        let dir = [d[0] / len, d[1] / len, d[2] / len];
        let inv_dir = [
            if dir[0].abs() < 1e-8 { f32::INFINITY } else { 1.0 / dir[0] },
            if dir[1].abs() < 1e-8 { f32::INFINITY } else { 1.0 / dir[1] },
            if dir[2].abs() < 1e-8 { f32::INFINITY } else { 1.0 / dir[2] },
        ];
        let max_t = (len - 0.02).max(0.0);

        if self.obscurer_cache_dirty {
            self.rebuild_obscurer_cache();
        }

        // Collect only the 0..4 AABB-intersecting candidates in a tight L1 sequential scan!
        let mut hits = [(0u32, 0u32); 32];
        let mut nhits = 0usize;
        for &(mid, src_m, bmin, bmax) in &self.obscurer_cache {
            if mid == src || mid == dst {
                continue;
            }
            if ray_intersects_aabb_inv(p0, inv_dir, max_t, bmin, bmax) && nhits < hits.len() {
                hits[nhits] = (mid, src_m);
                nhits += 1;
            }
        }
        for &(mid, src_m) in &hits[..nhits] {
            if let Some(geom) = self.entities.get_mut(&src_m) {
                for surf in &mut geom.surfaces {
                    surf.ensure_bvh();
                }
            }
            let inv_world = self.ensure_inv_world(mid);
            let local_orig = mat4_transform_point(&inv_world, p0);
            let local_dir = mat4_transform_vec(&inv_world, dir);
            if let Some(geom) = self.entities.get(&src_m) {
                for surf in &geom.surfaces {
                    if let Some(bvh) = &surf.bvh
                        && let Some((t, _)) =
                            bvh.ray_cast(local_orig, local_dir, max_t, &surf.vertices, &surf.indices)
                        && t > 0.01
                        && t < max_t
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Exact Blitz3D `CameraPick(cam, vx, vy)` (`sub_1005D330` in `scp_cb_uer.exe`).
    pub fn camera_pick(&mut self, cam_id: u32, vx: f32, vy: f32) -> u32 {
        let Some(cam) = self.entities.get(&cam_id) else {
            return 0;
        };
        let vp_x = cam.cam_viewport[0] as f32;
        let vp_y = cam.cam_viewport[1] as f32;
        let vp_w = cam.cam_viewport[2].max(1) as f32;
        let vp_h = cam.cam_viewport[3].max(1) as f32;
        let far = cam.cam_far.max(10.0);
        let proj = self.camera_proj_matrix(cam);
        let view = self.camera_view_matrix(cam_id);
        let inv_vp = mat4_inverse(mat4_mul(proj, view));
        let ndc_x = ((vx - vp_x) / vp_w) * 2.0 - 1.0;
        let ndc_y = ((vy - vp_y) / vp_h) * 2.0 - 1.0;
        let unproj = |z: f32| -> [f32; 3] {
            let x = inv_vp[0] * ndc_x + inv_vp[4] * ndc_y + inv_vp[8] * z + inv_vp[12];
            let y = inv_vp[1] * ndc_x + inv_vp[5] * ndc_y + inv_vp[9] * z + inv_vp[13];
            let zz = inv_vp[2] * ndc_x + inv_vp[6] * ndc_y + inv_vp[10] * z + inv_vp[14];
            let w = (inv_vp[3] * ndc_x + inv_vp[7] * ndc_y + inv_vp[11] * z + inv_vp[15]).max(1e-6);
            [x / w, y / w, zz / w]
        };
        let p_near = unproj(1.0);
        let p_far = unproj(0.0001);
        let d = [p_far[0] - p_near[0], p_far[1] - p_near[1], p_far[2] - p_near[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
        let scale = far / l;
        self.line_pick(p_near[0], p_near[1], p_near[2], d[0] * scale, d[1] * scale, d[2] * scale)
    }

    /// Exact Blitz3D `DrawBuffer` / `DrawBufferRect` (`sub_100B6000` / `sub_100B60B0` in `scp_cb_uer.exe`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_draw_buffer(
        &self,
        vk: &mut VkRenderer,
        buf_id: u32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        blending: i32,
        src_rect: Option<[f32; 4]>,
    ) {
        if self.cur_buffer != self.backbuffer_handle {
            return;
        }
        let Some(buf) = self.buffers.get(&buf_id) else {
            return;
        };
        let Some(tid) = buf.tex_handle else {
            return;
        };
        let Some(tex) = self.textures.get(&tid) else {
            return;
        };
        // Skip untouched offscreen DX11 deferred G-buffer targets (`rt_*`), while allowing
        // populated overlays (BlackOverlay filled via Cls, ArkBlurTexture captured via CopyRect!).
        if tex.name.starts_with("rt_") && !tex.drawable_rt {
            return;
        }
        let dw = if w > 0.0 { w } else { buf.width as f32 };
        let dh = if h > 0.0 { h } else { buf.height as f32 };
        let uv = if tex.heap_idx == vk.prev_color_att.heap_idx {
            [0.0, 0.0, 1.0, 1.0]
        } else if let Some([sx, sy, sw, sh]) = src_rect {
            let tw = tex.width.max(1) as f32;
            let th = tex.height.max(1) as f32;
            [sx / tw, sy / th, (sx + sw) / tw, (sy + sh) / th]
        } else {
            [0.0, 0.0, 1.0, 1.0]
        };
        let sw = self.screen_w.max(1) as f32;
        let sh = self.screen_h.max(1) as f32;
        let rect_ndc = [
            (x / sw) * 2.0 - 1.0,
            (y / sh) * 2.0 - 1.0,
            ((x + dw) / sw) * 2.0 - 1.0,
            ((y + dh) / sh) * 2.0 - 1.0,
        ];
        let color = [
            self.cur_color[0] as f32 / 255.0,
            self.cur_color[1] as f32 / 255.0,
            self.cur_color[2] as f32 / 255.0,
            self.cur_color[3] as f32 / 255.0,
        ];
        let is_blur_cap = tex.heap_idx == vk.prev_color_att.heap_idx;
        let mut flags = 1u32;
        if blending == 2 {
            flags |= 8; // Multiply blend lerp-to-white by alpha
        }
        if is_blur_cap {
            flags |= 16; // ArkBlur soft 9-tap wake-up/stamina blur
        }
        let args = Draw2DArgs {
            rect_ndc,
            uv_rect: uv,
            color,
            tex_idx: tex.heap_idx,
            sampler_idx: vk.sampler_linear_clamp,
            flags,
            pad0: 0,
        };
        match blending {
            2 => vk.draw_queue.push(QueuedDraw::Sprite2DMul(args)),
            3 => vk.draw_queue.push(QueuedDraw::Sprite2DAdd(args)),
            _ => vk.draw_queue.push(QueuedDraw::Sprite2D(args)),
        }
    }

    pub fn read_pixel_fast(&self, x: i32, y: i32, buf_id: u32) -> u32 {
        let bid = if buf_id == 0 { self.cur_buffer } else { buf_id };
        let Some(tid) = self.buffers.get(&bid).and_then(|b| b.tex_handle) else {
            return 0xFF00_0000;
        };
        let Some(tex) = self.textures.get(&tid) else {
            return 0xFF00_0000;
        };
        if x < 0 || y < 0 || (x as u32) >= tex.width || (y as u32) >= tex.height {
            return 0xFF00_0000;
        }
        let off = ((y as u32 * tex.width + x as u32) * 4) as usize;
        if off + 4 <= tex.cpu_rgba.len() {
            let r = tex.cpu_rgba[off] as u32;
            let g = tex.cpu_rgba[off + 1] as u32;
            let b = tex.cpu_rgba[off + 2] as u32;
            let a = tex.cpu_rgba[off + 3] as u32;
            (a << 24) | (r << 16) | (g << 8) | b
        } else {
            0xFF00_0000
        }
    }

    pub fn write_pixel_fast(&mut self, x: i32, y: i32, argb: u32, buf_id: u32) {
        let bid = if buf_id == 0 { self.cur_buffer } else { buf_id };
        let Some(tid) = self.buffers.get(&bid).and_then(|b| b.tex_handle) else {
            return;
        };
        let Some(tex) = self.textures.get_mut(&tid) else {
            return;
        };
        if x < 0 || y < 0 || (x as u32) >= tex.width || (y as u32) >= tex.height {
            return;
        }
        let needed = (tex.width * tex.height * 4) as usize;
        if tex.cpu_rgba.len() < needed && needed <= 512 * 512 * 4 {
            tex.cpu_rgba.resize(needed, 0);
        }
        let off = ((y as u32 * tex.width + x as u32) * 4) as usize;
        if off + 4 <= tex.cpu_rgba.len() {
            tex.cpu_rgba[off] = ((argb >> 16) & 0xFF) as u8;
            tex.cpu_rgba[off + 1] = ((argb >> 8) & 0xFF) as u8;
            tex.cpu_rgba[off + 2] = (argb & 0xFF) as u8;
            tex.cpu_rgba[off + 3] = ((argb >> 24) & 0xFF) as u8;
        }
    }

    pub fn add_collision_rule(&mut self, src_type: i32, dst_type: i32) {
        if src_type != 0 && dst_type != 0 && !self.collision_rules.contains(&(src_type, dst_type)) {
            self.collision_rules.push((src_type, dst_type));
        }
    }

    pub fn clear_collisions(&mut self) {
        self.collision_rules.clear();
    }

    /// Real Blitz3D ellipsoid-vs-mesh collision pass (`UpdateWorld`), keeping the player
    /// standing on room floors and sliding cleanly along walls.
    pub fn update_world(&mut self, elapsed: f32) {
        // Exact Blitz3D `Animator::update(elapsed)` (`animator.cpp:179-217`)
        // Iterates ONLY active animated entities (~15) instead of scanning all 40k meshes!
        let mut write = 0usize;
        let anim_len = self.animated_mesh_ids.len();
        for read in 0..anim_len {
            let id = self.animated_mesh_ids[read];
            let mut keep = false;
            if let Some(e) = self.entities.get_mut(&id)
                && e.anim_mode != 0
                && e.anim_speed != 0.0
            {
                let seq_len = e
                    .anim_seqs
                    .get(e.anim_seq.max(0) as usize)
                    .map(|&(_, len)| len)
                    .unwrap_or_else(|| if e.anim_len > 0.0 { e.anim_len } else { 0.0 });
                e.anim_time += e.anim_speed * elapsed;
                if seq_len > 0.0 {
                    match e.anim_mode {
                        1 => {
                            e.anim_time %= seq_len;
                            if e.anim_time < 0.0 {
                                e.anim_time += seq_len;
                            }
                        }
                        2 => {
                            e.anim_time %= seq_len * 2.0;
                            if e.anim_time < 0.0 {
                                e.anim_time += seq_len * 2.0;
                            }
                            if e.anim_time >= seq_len {
                                e.anim_time = seq_len - (e.anim_time - seq_len);
                                e.anim_speed = -e.anim_speed;
                            }
                        }
                        3 => {
                            if e.anim_time < 0.0 {
                                e.anim_time = 0.0;
                                e.anim_mode = 0;
                            } else if e.anim_time >= seq_len {
                                e.anim_time = seq_len;
                                e.anim_mode = 0;
                            }
                        }
                        _ => {}
                    }
                } else if e.anim_mode == 3 {
                    e.anim_time = 0.0;
                    e.anim_mode = 0;
                }
                keep = e.anim_mode != 0 && e.anim_speed != 0.0;
            }
            if keep {
                self.animated_mesh_ids[write] = id;
                write += 1;
            }
        }
        self.animated_mesh_ids.truncate(write);
        if self.collision_rules.is_empty() {
            return;
        }
        let mut src_mask = 0u64;
        let mut dst_mask = 0u64;
        let mut any_hi_src = false;
        let mut any_hi_dst = false;
        for &(s, d) in &self.collision_rules {
            if (0..64).contains(&s) { src_mask |= 1u64 << s; } else { any_hi_src = true; }
            if (0..64).contains(&d) { dst_mask |= 1u64 << d; } else { any_hi_dst = true; }
        }
        if self.any_entity_freed {
            let entities_ref = &self.entities;
            self.collider_ids.retain(|id| entities_ref.contains_key(id));
        }
        let mut dynamic_ids = std::mem::take(&mut self.scratch_dyn_ids);
        dynamic_ids.clear();
        for &id in &self.collider_ids {
            if self.is_entity_hidden(id) {
                continue;
            }
            if let Some(e) = self.entities.get(&id) {
                let t = e.entity_type;
                if t != 0 && e.radius[0] > 0.0 {
                    let hit_src = if (0..64).contains(&t) {
                        (src_mask & (1u64 << t)) != 0
                    } else {
                        any_hi_src && self.collision_rules.iter().any(|&(s, _)| s == t)
                    };
                    if hit_src {
                        dynamic_ids.push(id);
                    }
                }
            }
        }
        if dynamic_ids.is_empty() {
            self.scratch_dyn_ids = dynamic_ids;
            return;
        }

        // Collect static target meshes: check 4B L2-resident hidden bit FIRST (skips 98%+ of 50k meshes!).
        let mut static_targets = std::mem::take(&mut self.scratch_static_targets);
        static_targets.clear();
        let mesh_len = self.mesh_ids.len();
        for mi in 0..mesh_len {
            let mid = self.mesh_ids[mi];
            if self.is_entity_hidden(mid) {
                continue;
            }
            let (dtype, src_m) = match self.entities.get(&mid) {
                Some(me) if me.entity_type != 0 => {
                    let t = me.entity_type;
                    let hit_dst = if (0..64).contains(&t) {
                        (dst_mask & (1u64 << t)) != 0
                    } else {
                        any_hi_dst && self.collision_rules.iter().any(|&(_, d)| d == t)
                    };
                    if !hit_dst {
                        continue;
                    }
                    (t, if me.instance_of != 0 { me.instance_of } else { mid })
                }
                _ => continue,
            };
            let Some((world, bmin, bmax)) = self.ensure_world_aabb(mid) else {
                continue;
            };
            if let Some(geom) = self.entities.get_mut(&src_m) {
                for surf in &mut geom.surfaces {
                    surf.ensure_bvh();
                }
            }
            let inv_world = mat4_inverse(world);
            static_targets.push((mid, src_m, dtype, world, inv_world, bmin, bmax));
        }

        let mut tri_cands = std::mem::take(&mut self.scratch_tri_cands);
        for &dyn_id in &dynamic_ids {
            let (stype, rx, ry) = {
                let e = self.entities.get_mut(&dyn_id).unwrap();
                e.collisions.clear();
                // Preserve tiny Blitz3D item radii (CreateItem uses 0.01!) so items sit flush on shelves.
                let rx = e.radius[0].max(0.002);
                let ry = if e.radius[1] > 0.0 { e.radius[1] } else { rx };
                (e.entity_type, rx, ry)
            };
            let mut pos = self.world_pos(dyn_id);
            let inv_r = [1.0 / rx, 1.0 / ry, 1.0 / rx];
            let mut hits: Vec<CollisionHit> = Vec::new();

            // Up to 3 iterative slide passes for clean floor + wall corner resolution
            for _iter in 0..3 {
                let mut moved = false;
                for &(tid, src_m, dtype, world, inv_world, bmin, bmax) in &static_targets {
                    if tid == dyn_id || !self.collision_rules.contains(&(stype, dtype)) {
                        continue;
                    }
                    if pos[0] + rx < bmin[0]
                        || pos[0] - rx > bmax[0]
                        || pos[1] + ry < bmin[1]
                        || pos[1] - ry > bmax[1]
                        || pos[2] + rx < bmin[2]
                        || pos[2] - rx > bmax[2]
                    {
                        continue;
                    }
                    let Some(geom) = self.entities.get(&src_m) else {
                        continue;
                    };
                    let (qmin, qmax) = transform_aabb(
                        &inv_world,
                        [pos[0] - rx, pos[1] - ry, pos[2] - rx],
                        [pos[0] + rx, pos[1] + ry, pos[2] + rx],
                    );
                    for surf in &geom.surfaces {
                        let Some(bvh) = &surf.bvh else {
                            continue;
                        };
                        tri_cands.clear();
                        bvh.query_aabb(qmin, qmax, &mut tri_cands);
                        for &off in &tri_cands {
                            let o = off as usize;
                            let p0 = mat4_transform_point(&world, surf.vertices[surf.indices[o] as usize].pos);
                            let p1 = mat4_transform_point(&world, surf.vertices[surf.indices[o + 1] as usize].pos);
                            let p2 = mat4_transform_point(&world, surf.vertices[surf.indices[o + 2] as usize].pos);
                            let ep = [pos[0] * inv_r[0], pos[1] * inv_r[1], pos[2] * inv_r[2]];
                            let a = [p0[0] * inv_r[0], p0[1] * inv_r[1], p0[2] * inv_r[2]];
                            let b = [p1[0] * inv_r[0], p1[1] * inv_r[1], p1[2] * inv_r[2]];
                            let c = [p2[0] * inv_r[0], p2[1] * inv_r[1], p2[2] * inv_r[2]];
                            let cp = closest_point_on_triangle(ep, a, b, c);
                            let d = [ep[0] - cp[0], ep[1] - cp[1], ep[2] - cp[2]];
                            let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if dist_sq < 1.0 && dist_sq > 1e-10 {
                                let dist = dist_sq.sqrt();
                                let push = 1.0 - dist;
                                let n = [d[0] / dist, d[1] / dist, d[2] / dist];
                                pos[0] += n[0] * push * rx;
                                pos[1] += n[1] * push * ry;
                                pos[2] += n[2] * push * rx;
                                moved = true;
                                if hits.len() < 16 {
                                    let wn_raw = [n[0] / rx, n[1] / ry, n[2] / rx];
                                    let wnl = (wn_raw[0] * wn_raw[0]
                                        + wn_raw[1] * wn_raw[1]
                                        + wn_raw[2] * wn_raw[2])
                                    .sqrt()
                                    .max(1e-6);
                                    hits.push(CollisionHit {
                                        entity: tid,
                                        entity_type: dtype,
                                        pos: [cp[0] * rx, cp[1] * ry, cp[2] * rx],
                                        normal: [wn_raw[0] / wnl, wn_raw[1] / wnl, wn_raw[2] / wnl],
                                    });
                                }
                            }
                        }
                    }
                }
                if !moved {
                    break;
                }
            }

            if !hits.is_empty() {
                self.set_world_pos(dyn_id, pos);
                if let Some(e) = self.entities.get_mut(&dyn_id) {
                    e.collisions = hits;
                }
            }
        }
        self.scratch_tri_cands = tri_cands;
        self.scratch_static_targets = static_targets;
        self.scratch_dyn_ids = dynamic_ids;
    }
    pub fn world_matrix(&self, id: u32) -> [f32; 16] {
        let Some(first) = self.entities.get(&id) else {
            return mat4_identity();
        };
        if first.parent == 0 {
            return mat4_from_trs_quat(first.pos, first.rot, first.scale);
        }
        let mut chain = [0u32; 32];
        let mut len = 0usize;
        let mut cur = id;
        while cur != 0 && len < 32 {
            if let Some(e) = self.entities.get(&cur) {
                chain[len] = cur;
                len += 1;
                cur = e.parent;
            } else {
                break;
            }
        }
        let mut m = mat4_identity();
        for &eid in chain[..len].iter().rev() {
            let e = &self.entities[&eid];
            let local = mat4_from_trs_quat(e.pos, e.rot, e.scale);
            m = mat4_mul(m, local);
        }
        m
    }

    #[inline]
    pub fn world_pos(&self, id: u32) -> [f32; 3] {
        let Some(e) = self.entities.get(&id) else {
            return [0.0; 3];
        };
        if e.parent == 0 {
            return e.pos;
        }
        let m = self.world_matrix(id);
        [m[12], m[13], m[14]]
    }

    pub fn world_rot(&self, id: u32) -> [f32; 4] {
        let Some(first) = self.entities.get(&id) else {
            return QUAT_IDENTITY;
        };
        if first.parent == 0 {
            return first.rot;
        }
        let mut chain = [[0.0f32; 4]; 32];
        let mut len = 0usize;
        let mut cur = id;
        while cur != 0 && len < 32 {
            if let Some(e) = self.entities.get(&cur) {
                chain[len] = e.rot;
                len += 1;
                cur = e.parent;
            } else {
                break;
            }
        }
        let mut q = QUAT_IDENTITY;
        for &rq in chain[..len].iter().rev() {
            q = quat_mul(q, rq);
        }
        quat_norm(q)
    }

    pub fn world_scale(&self, id: u32) -> [f32; 3] {
        let mut s = [1.0f32; 3];
        let mut cur = id;
        for _ in 0..32 {
            if let Some(e) = self.entities.get(&cur) {
                s[0] *= e.scale[0];
                s[1] *= e.scale[1];
                s[2] *= e.scale[2];
                cur = e.parent;
            } else {
                break;
            }
        }
        s
    }

    #[inline(always)]
    pub fn is_entity_hidden(&self, id: u32) -> bool {
        let meta = self.entity_meta.as_slice();
        let mut cur = id as usize;
        for _ in 0..32 {
            let Some(&m) = meta.get(cur) else {
                break;
            };
            if (m & META_ALIVE_BIT) == 0 {
                break;
            }
            if (m & META_HIDDEN_BIT) != 0 {
                return true;
            }
            let p = (m & META_PARENT_MASK) as usize;
            if p == 0 {
                return false;
            }
            cur = p;
        }
        false
    }

    pub fn create_texture_from_rgba(
        &mut self,
        vk: &mut VkRenderer,
        name: String,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        flags: i32,
        force_normal: bool,
    ) -> u32 {
        self.create_texture_from_rgba_ex(vk, name, width, height, rgba, flags, force_normal, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_texture_from_rgba_ex(
        &mut self,
        vk: &mut VkRenderer,
        name: String,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        flags: i32,
        force_normal: bool,
        is_image_tex: bool,
    ) -> u32 {
        // Normalize to Windows backslashes & lowercase so Blitz3D's StripPath(TextureName$(tex))
        // matches _fgetmaterial's case-sensitive lookup against lowercased materials.ini keys!
        let norm_name = name.replace('/', "\\").to_ascii_lowercase();
        let bc = choose_bc_format(&norm_name, &rgba, force_normal);
        // Generate full BCn mipchains for all 3D textures (DX11/UER always mipmaps 3D textures -> zero shimmer!)
        let is_rt = norm_name.starts_with("rt_");
        let low_name = norm_name.to_ascii_lowercase();
        let is_cube = !is_rt
            && !is_image_tex
            && ((flags & 128) != 0 || low_name.contains("envmaps\\"))
            && width >= 4
            && height >= 4;
        let mut cube_heap_idx = 0u32;
        if is_cube {
            if let Ok(cid) = vk.upload_cubemap_strip(width, height, &rgba)
                && let Some(c) = vk.textures[cid].as_ref()
            {
                cube_heap_idx = c.heap_idx;
                // Only promote 6x1 zone envmaps (LCZ/HCZ/EZ/PD/forest/outside) to the global IBL cube.
                if width == height * 6 {
                    self.env_cube_idx = cube_heap_idx;
                }
            }
        }
        let mips = !is_image_tex && !is_rt && !is_cube && width >= 8 && height >= 8;
        let (gpu_tex_id, heap_idx) = if is_cube && cube_heap_idx != 0 {
            (None, vk.white_tex_idx)
        } else {
            match vk.upload_rgba_compressed(width, height, &rgba, bc, mips) {
                Ok(id) => (Some(id), vk.textures[id].as_ref().unwrap().heap_idx),
                Err(e) => {
                    eprintln!("[Tex] BC upload failed for '{norm_name}': {e}");
                    (None, vk.white_tex_idx)
                }
            }
        };
        let id = self.next_texture;
        self.next_texture += 1;
        self.textures.insert(
            id,
            TextureRes {
                name: norm_name,
                width,
                height,
                flags,
                blend: 2,
                coords: 0,
                scale: [1.0, 1.0],
                pos: [0.0, 0.0],
                gpu_tex_id,
                heap_idx,
                bc_format: bc,
                cube_heap_idx,
                cpu_rgba: if !is_cube && width <= 512 && height <= 512 {
                    rgba
                } else {
                    Vec::new()
                },
                refcount: 1,
                drawable_rt: !is_rt,
                is_image_tex,
            },
        );
        id
    }

    pub fn retain_texture(&mut self, id: u32) {
        if let Some(t) = self.textures.get_mut(&id) {
            t.refcount = t.refcount.saturating_add(1);
        }
    }

    pub fn release_texture(&mut self, id: u32) {
        let should_remove = if let Some(t) = self.textures.get_mut(&id) {
            t.refcount = t.refcount.saturating_sub(1);
            t.refcount == 0
        } else {
            false
        };
        if should_remove {
            self.textures.remove(&id);
        }
    }

    pub fn alloc_brush(&mut self, brush: BrushRes) -> u32 {
        let id = self.next_brush;
        self.next_brush += 1;
        self.brushes.insert(id, brush);
        id
    }

    pub fn load_texture_file(
        &mut self,
        vk: &mut VkRenderer,
        game_dir: &Path,
        raw_path: &str,
        flags: i32,
    ) -> u32 {
        let norm_key = crate::pak::normalize_pak_path(raw_path);
        let cache_key = (norm_key, flags);
        if let Some(&(gpu_tex_id, heap_idx, cube_heap_idx, w, h, bc_format)) =
            self.tex_file_cache.get(&cache_key)
        {
            if cube_heap_idx != 0 && w == h * 6 {
                self.env_cube_idx = cube_heap_idx;
            }
            let id = self.next_texture;
            self.next_texture += 1;
            self.textures.insert(
                id,
                TextureRes {
                    name: raw_path.replace('/', "\\").to_ascii_lowercase(),
                    width: w,
                    height: h,
                    flags,
                    blend: 2,
                    coords: 0,
                    scale: [1.0, 1.0],
                    pos: [0.0, 0.0],
                    bc_format,
                    cube_heap_idx,
                    gpu_tex_id,
                    heap_idx,
                    cpu_rgba: Vec::new(),
                    refcount: 1,
                    is_image_tex: false,
                    drawable_rt: !raw_path.starts_with("rt_"),
                },
            );
            return id;
        }
        let id = if let Some(cooked_id) = self.try_load_cooked_texture(vk, raw_path, flags, false) {
            cooked_id
        } else {
            let path = resolve_game_path(game_dir, raw_path);
            match open_image_guessed(&path) {
            Ok(img) => {
                let mut rgba_img = img.to_rgba8();
                let (mut w, mut h) = rgba_img.dimensions();
                if self.texture_divisor > 1 && w >= 64 && h >= 64 {
                    let div = self.texture_divisor as u32;
                    let nw = (w / div).max(4);
                    let nh = (h / div).max(4);
                    rgba_img = image::imageops::resize(
                        &rgba_img,
                        nw,
                        nh,
                        image::imageops::FilterType::Triangle,
                    );
                    w = nw;
                    h = nh;
                }
                self.create_texture_from_rgba(
                    vk,
                    raw_path.to_owned(),
                    w,
                    h,
                    rgba_img.into_raw(),
                    flags,
                    false,
                )
            }
            Err(_) => {
                // Return a valid 4x4 fallback texture so game scripts don't crash on missing optional textures.
                self.create_texture_from_rgba(
                    vk,
                    raw_path.to_owned(),
                    4,
                    4,
                    vec![200u8; 4 * 4 * 4],
                    flags,
                    false,
                )
            }
            }
        };
        if let Some(t) = self.textures.get(&id) {
            self.tex_file_cache.insert(
                cache_key,
                (t.gpu_tex_id, t.heap_idx, t.cube_heap_idx, t.width, t.height, t.bc_format),
            );
        }
        id
    }


    /// Zero-decode / zero-BCn-compress texture load straight from an `mmap`-backed `.uerpak`.
    fn try_load_cooked_texture(
        &mut self,
        vk: &mut VkRenderer,
        raw_path: &str,
        flags: i32,
        is_image_tex: bool,
    ) -> Option<u32> {
        let pak = self.pak.as_ref()?.clone();
        let view = pak.get_cooked_texture(raw_path)?;
        let norm_name = raw_path.replace('/', "\\").to_ascii_lowercase();
        let w = view.header.width;
        let h = view.header.height;
        if view.header.is_cube != 0 {
            let cid = vk.upload_cubemap_strip(w, h, view.bc_data()).ok()?;
            let cube_heap_idx = vk.textures[cid].as_ref()?.heap_idx;
            if w == h * 6 {
                self.env_cube_idx = cube_heap_idx;
            }
            let id = self.next_texture;
            self.next_texture += 1;
            self.textures.insert(
                id,
                TextureRes {
                    name: norm_name,
                    width: w,
                    height: h,
                    flags,
                    blend: 2,
                    coords: 0,
                    scale: [1.0, 1.0],
                    pos: [0.0, 0.0],
                    gpu_tex_id: None,
                    heap_idx: vk.white_tex_idx,
                    bc_format: BcFormat::Bc1,
                    cube_heap_idx,
                    cpu_rgba: Vec::new(),
                    refcount: 1,
                    drawable_rt: true,
                    is_image_tex,
                },
            );
            return Some(id);
        }
        let bc = view.bc_format()?;
        let mips: Vec<(u32, u32, usize, usize)> = view
            .mips()
            .iter()
            .map(|m| (m.width, m.height, m.offset as usize, m.size as usize))
            .collect();
        let gpu_id = vk
            .upload_precompressed_bcn(w, h, bc, &mips, view.bc_data())
            .ok()?;
        let heap_idx = vk.textures[gpu_id].as_ref()?.heap_idx;
        let id = self.next_texture;
        self.next_texture += 1;
        self.textures.insert(
            id,
            TextureRes {
                name: norm_name,
                width: w,
                height: h,
                flags,
                blend: 2,
                coords: 0,
                scale: [1.0, 1.0],
                pos: [0.0, 0.0],
                gpu_tex_id: Some(gpu_id),
                heap_idx,
                bc_format: bc,
                cube_heap_idx: 0,
                cpu_rgba: view.cpu_rgba().to_vec(),
                refcount: 1,
                drawable_rt: true,
                is_image_tex,
            },
        );
        Some(id)
    }
    pub fn create_empty_texture(
        &mut self,
        vk: &mut VkRenderer,
        width: u32,
        height: u32,
        flags: i32,
    ) -> u32 {
        let w = width.clamp(1, 2048);
        let h = height.clamp(1, 2048);
        let rgba = vec![0u8; (w * h * 4) as usize];
        self.create_texture_from_rgba(vk, format!("rt_{w}x{h}"), w, h, rgba, flags, false)
    }

    pub fn load_image_file(
        &mut self,
        vk: &mut VkRenderer,
        game_dir: &Path,
        raw_path: &str,
    ) -> u32 {
        // Load 2D UI images without mipmaps (crisp 1:1 UI pixels & faster load)
        let tex_id = if let Some(cooked_id) = self.try_load_cooked_texture(vk, raw_path, 2, true) {
            cooked_id
        } else {
            let path = resolve_game_path(game_dir, raw_path);
            match open_image_guessed(&path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                self.create_texture_from_rgba_ex(
                    vk,
                    raw_path.to_owned(),
                    w,
                    h,
                    rgba.into_raw(),
                    2,
                    false,
                    true,
                )
            }
            Err(_) => self.create_texture_from_rgba_ex(
                vk,
                raw_path.to_owned(),
                4,
                4,
                vec![200u8; 64],
                2,
                false,
                true,
            ),
            }
        };
        let (w, h) = self
            .textures
            .get(&tex_id)
            .map(|t| (t.width, t.height))
            .unwrap_or((1, 1));
        let id = self.next_image;
        self.next_image += 1;
        self.images.insert(
            id,
            ImageRes {
                width: w,
                height: h,
                handle: [0.0, 0.0],
                mask_rgb: None,
                frames: vec![tex_id],
                frame_w: w,
                frame_h: h,
                angle_deg: 0.0,
            },
        );
        id
    }

    pub fn load_anim_image_file(
        &mut self,
        vk: &mut VkRenderer,
        game_dir: &Path,
        raw_path: &str,
        fw: u32,
        fh: u32,
        first: u32,
        count: u32,
    ) -> u32 {
        let mut frames = Vec::new();
        let fw = fw.max(1);
        let fh = fh.max(1);
        let rgba_opt: Option<image::RgbaImage> = self
            .pak
            .as_ref()
            .and_then(|pak| {
                if let Some(tex) = pak.get_cooked_texture(raw_path) {
                    let rgba = tex.decode_rgba();
                    if let Some(buf) = image::RgbaImage::from_raw(
                        tex.header.width,
                        tex.header.height,
                        rgba,
                    ) {
                        return Some(buf);
                    }
                }
                let raw = pak.get_raw(raw_path)?;
                image::load_from_memory(raw.as_ref()).ok().map(|i| i.to_rgba8())
            })
            .or_else(|| {
                let path = resolve_game_path(game_dir, raw_path);
                open_image_guessed(&path).ok().map(|i| i.to_rgba8())
            });
        if let Some(rgba) = rgba_opt {
            let (iw, ih) = rgba.dimensions();
            let cols = (iw / fw).max(1);
            for i in first..first + count.max(1) {
                let fx = (i % cols) * fw;
                let fy = (i / cols) * fh;
                let mut sub = vec![0u8; (fw * fh * 4) as usize];
                for y in 0..fh {
                    for x in 0..fw {
                        if fx + x < iw && fy + y < ih {
                            let p = rgba.get_pixel(fx + x, fy + y);
                            let o = ((y * fw + x) * 4) as usize;
                            sub[o..o + 4].copy_from_slice(&p.0);
                        }
                    }
                }
                let tid = self.create_texture_from_rgba(
                    vk,
                    format!("{raw_path}#{i}"),
                    fw,
                    fh,
                    sub,
                    2,
                    false,
                );
                frames.push(tid);
                if let Some(t) = self.textures.get_mut(&tid) {
                    t.is_image_tex = true;
                }
            }
        } else {
            let tid = self.create_empty_texture(vk, fw, fh, 2);
            frames.push(tid);
            if let Some(t) = self.textures.get_mut(&tid) {
                t.is_image_tex = true;
            }
        }
        let id = self.next_image;
        self.next_image += 1;
        self.images.insert(
            id,
            ImageRes {
                width: fw,
                height: fh,
                handle: [0.0, 0.0],
                mask_rgb: None,
                frames,
                frame_w: fw,
                frame_h: fh,
                angle_deg: 0.0,
            },
        );
        id
    }

    pub fn queue_draw_image(
        &self,
        vk: &mut VkRenderer,
        img_id: u32,
        x: f32,
        y: f32,
        frame: usize,
        colored: bool,
        src_rect: Option<[f32; 4]>,
    ) {
        let Some(img) = self.images.get(&img_id) else {
            return;
        };
        let tex_id = img
            .frames
            .get(frame)
            .or_else(|| img.frames.first())
            .copied()
            .unwrap_or(0);
        let heap_idx = self
            .textures
            .get(&tex_id)
            .map(|t| t.heap_idx)
            .unwrap_or(vk.white_tex_idx);
        let (x0, y0, w, h, uv) = if let Some([sx, sy, sw, sh]) = src_rect {
            let iw = img.frame_w.max(1) as f32;
            let ih = img.frame_h.max(1) as f32;
            (
                x - img.handle[0],
                y - img.handle[1],
                sw,
                sh,
                [sx / iw, sy / ih, (sx + sw) / iw, (sy + sh) / ih],
            )
        } else {
            (
                x - img.handle[0],
                y - img.handle[1],
                img.width as f32,
                img.height as f32,
                [0.0, 0.0, 1.0, 1.0],
            )
        };
        let sw = self.screen_w.max(1) as f32;
        let sh = self.screen_h.max(1) as f32;
        let rect_ndc = [
            (x0 / sw) * 2.0 - 1.0,
            (y0 / sh) * 2.0 - 1.0,
            ((x0 + w) / sw) * 2.0 - 1.0,
            ((y0 + h) / sh) * 2.0 - 1.0,
        ];
        let color = if colored {
            [
                self.cur_color[0] as f32 / 255.0,
                self.cur_color[1] as f32 / 255.0,
                self.cur_color[2] as f32 / 255.0,
                self.cur_color[3] as f32 / 255.0,
            ]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        let flags = 1u32 | if img.mask_rgb.is_some() { 2 } else { 0 };
        vk.draw_queue.push(QueuedDraw::Sprite2D(Draw2DArgs {
            rect_ndc,
            uv_rect: uv,
            color,
            tex_idx: heap_idx,
            sampler_idx: vk.sampler_linear_clamp,
            flags,
            pad0: 0,
        }));
    }

    pub fn queue_rect(&self, vk: &mut VkRenderer, x: f32, y: f32, w: f32, h: f32) {
        let sw = self.screen_w.max(1) as f32;
        let sh = self.screen_h.max(1) as f32;
        let rect_ndc = [
            (x / sw) * 2.0 - 1.0,
            (y / sh) * 2.0 - 1.0,
            ((x + w) / sw) * 2.0 - 1.0,
            ((y + h) / sh) * 2.0 - 1.0,
        ];
        let color = [
            self.cur_color[0] as f32 / 255.0,
            self.cur_color[1] as f32 / 255.0,
            self.cur_color[2] as f32 / 255.0,
            self.cur_color[3] as f32 / 255.0,
        ];
        vk.draw_queue.push(QueuedDraw::Sprite2D(Draw2DArgs {
            rect_ndc,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color,
            tex_idx: vk.white_tex_idx,
            sampler_idx: vk.sampler_nearest_clamp,
            flags: 0,
            pad0: 0,
        }));
    }

    /// Renders all visible 3D mesh/sprite entities for active cameras into the Vulkan draw queue.
    pub fn clear_world(
        &mut self,
        mut vk: Option<&mut VkRenderer>,
        entities: bool,
        brushes: bool,
        textures: bool,
        effects: bool,
    ) {
        if entities {
            self.entities.clear();
            self.camera_ids.clear();
            self.light_ids.clear();
            self.mesh_ids.clear();
            self.collider_ids.clear();
            self.pickable_ids.clear();
            self.obscurer_ids.clear();
            self.obscurer_cache.clear();
            self.obscurer_cache_dirty = true;
            if let Some(ref mut vkr) = vk {
                vkr.reset_mesh_arenas();
            }
        }
        if brushes {
            self.brushes.clear();
        }
        if textures {
            // Preserve 2D LoadImage/LoadAnimImage/CreateImage textures (Blitz3D ClearWorld never frees 2D Images!)
            self.textures.retain(|_, t| t.is_image_tex);
            self.tex_file_cache.clear();
            // Zone cubemap was a 3D world texture — reset so default_cube_idx is used until reloaded.
            self.env_cube_idx = 0;
            if let Some(ref mut vkr) = vk {
                let mut keep: std::collections::HashSet<usize> = self
                    .textures
                    .slots
                    .iter()
                    .flatten()
                    .filter_map(|t| t.gpu_tex_id)
                    .collect();
                // CRITICAL: Blitz3D ClearWorld never frees LoadFont() atlases!
                // Destroying font GPU textures while the main menu still draws Text() caused VK_ERROR_DEVICE_LOST.
                for font in self.fonts.slots.iter().flatten() {
                    if let Some(gid) = font.gpu_tex_id {
                        keep.insert(gid);
                    }
                }
                vkr.free_unused_textures(&keep);
            }
        }
        if effects {
            self.effects.clear();
        }
    }

    /// Real Blitz3D frustum/sphere visibility test (`EntityInView(entity, camera)`).
    /// Critical for UER's deferred lighting & shadow culling (prevents rendering 1,296 off-screen lights/frame!).
    pub fn entity_in_view(&mut self, eid: u32, cam_id: u32) -> bool {
        if eid == 0 || cam_id == 0 || self.is_entity_hidden(eid) {
            return false;
        }
        let Some(cam) = self.entities.get(&cam_id) else {
            return false;
        };
        let cam_far = cam.cam_far.max(1.0);
        let cam_near = cam.cam_near.max(0.001);
        let cam_zoom = cam.cam_zoom.max(0.01);
        let aspect = cam.cam_viewport[2].max(1) as f32 / cam.cam_viewport[3].max(1) as f32;
        let view = self.camera_view_matrix(cam_id);

        let (center, rad) = if let Some((_, bmin, bmax)) = self.ensure_world_aabb(eid) {
            let c = [
                (bmin[0] + bmax[0]) * 0.5,
                (bmin[1] + bmax[1]) * 0.5,
                (bmin[2] + bmax[2]) * 0.5,
            ];
            let r = [
                (bmax[0] - bmin[0]) * 0.5,
                (bmax[1] - bmin[1]) * 0.5,
                (bmax[2] - bmin[2]) * 0.5,
            ];
            (c, (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt())
        } else {
            let world = self.ensure_world_matrix(eid);
            let ws = self.world_scale(eid);
            let r = ws[0].abs().max(ws[1].abs()).max(ws[2].abs()).max(1.0);
            ([world[12], world[13], world[14]], r)
        };

        let vp = mat4_transform_point(&view, center);
        if vp[2] + rad < cam_near || vp[2] - rad > cam_far {
            return false;
        }
        let half_w = vp[2].max(cam_near) / cam_zoom + rad * 1.42;
        let half_h = vp[2].max(cam_near) / (cam_zoom * aspect) + rad * 1.42;
        vp[0].abs() <= half_w && vp[1].abs() <= half_h
    }

    /// Exact Blitz3D `CameraProject(cam, x, y, z)`.
    pub fn camera_project(&mut self, cam_id: u32, x: f32, y: f32, z: f32) -> bool {
        let Some(cam) = self.entities.get(&cam_id) else {
            return false;
        };
        let vp_x = cam.cam_viewport[0] as f32;
        let vp_y = cam.cam_viewport[1] as f32;
        let vp_w = cam.cam_viewport[2].max(1) as f32;
        let vp_h = cam.cam_viewport[3].max(1) as f32;
        let proj = self.camera_proj_matrix(cam);
        let view = self.camera_view_matrix(cam_id);
        let view_proj = mat4_mul(proj, view);
        let cx = view_proj[0] * x + view_proj[4] * y + view_proj[8] * z + view_proj[12];
        let cy = view_proj[1] * x + view_proj[5] * y + view_proj[9] * z + view_proj[13];
        let cz = view_proj[2] * x + view_proj[6] * y + view_proj[10] * z + view_proj[14];
        let cw = view_proj[3] * x + view_proj[7] * y + view_proj[11] * z + view_proj[15];
        if cw <= 1e-5 {
            self.projected = [-10000.0, -10000.0];
            return false;
        }
        let ndc_x = cx / cw;
        let ndc_y = cy / cw;
        let ndc_z = cz / cw;
        self.projected = [
            vp_x + (ndc_x * 0.5 + 0.5) * vp_w,
            vp_y + (ndc_y * 0.5 + 0.5) * vp_h,
        ];
        ndc_z >= 0.0 && ndc_z <= 1.0
    }

    /// Real Möller-Trumbore ray-vs-triangle `LinePick(x, y, z, dx, dy, dz)` over all pickable meshes.
    pub fn line_pick(&mut self, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32) -> u32 {
        self.picked_entity = 0;
        self.picked_surface = 0;
        let ray_len_sq = dx * dx + dy * dy + dz * dz;
        if ray_len_sq < 1e-10 {
            return 0;
        }
        let ray_len = ray_len_sq.sqrt();
        let dir = [dx / ray_len, dy / ray_len, dz / ray_len];
        let orig = [ox, oy, oz];
        let mut best_t = ray_len;
        let mut best_hit: Option<(u32, u32, [f32; 3], [f32; 3])> = None;

        let pick_len = self.pickable_ids.len();
        for mi in 0..pick_len {
            let mid = self.pickable_ids[mi];
            let src_m = match self.entities.get(&mid) {
                Some(e) if e.pick_mode != 0 && !self.is_entity_hidden(mid) => {
                    if e.instance_of != 0 { e.instance_of } else { mid }
                }
                _ => continue,
            };
            let Some((world, bmin, bmax)) = self.ensure_world_aabb(mid) else {
                continue;
            };
            if !ray_intersects_aabb(orig, dir, best_t, bmin, bmax) {
                continue;
            }
            if let Some(geom) = self.entities.get_mut(&src_m) {
                for surf in &mut geom.surfaces {
                    surf.ensure_bvh();
                }
            }
            let inv_world = self.ensure_inv_world(mid);
            let local_orig = mat4_transform_point(&inv_world, orig);
            let local_dir = mat4_transform_vec(&inv_world, dir);
            let Some(geom) = self.entities.get(&src_m) else {
                continue;
            };
            for (s_idx, surf) in geom.surfaces.iter().enumerate() {
                let Some(bvh) = &surf.bvh else {
                    continue;
                };
                if let Some((t, local_n)) =
                    bvh.ray_cast(local_orig, local_dir, best_t, &surf.vertices, &surf.indices)
                    && t >= 0.0
                    && t < best_t
                {
                    best_t = t;
                    let hp = [orig[0] + dir[0] * t, orig[1] + dir[1] * t, orig[2] + dir[2] * t];
                    let wn = mat4_transform_vec(&world, local_n);
                    let nl = (wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2])
                        .sqrt()
                        .max(1e-6);
                    best_hit = Some((
                        mid,
                        (mid << 12) | ((s_idx as u32 + 1) & 0xFFF),
                        hp,
                        [wn[0] / nl, wn[1] / nl, wn[2] / nl],
                    ));
                }
            }
        }
        if let Some((eid, sh, hp, hn)) = best_hit {
            self.picked_entity = eid;
            self.picked_surface = sh;
            self.picked_pos = hp;
            self.picked_norm = hn;
            eid
        } else {
            0
        }
    }

    /// Real Blitz3D `EntityPick(entity, range)` casting along entity's local +Z forward axis.
    pub fn entity_pick(&mut self, eid: u32, range: f32) -> u32 {
        let pos = self.world_pos(eid);
        let rot = self.world_rot(eid);
        let fwd = quat_rotate_vec(rot, [0.0, 0.0, range]);
        self.line_pick(pos[0], pos[1], pos[2], fwd[0], fwd[1], fwd[2])
    }

    /// Captures UER's deferred lighting shader volumes rendered via `RenderEntity(cam, vol)`.
    pub fn submit_deferred_light_entity(&self, vk: &mut VkRenderer, ent_id: u32) {
        let Some(ent) = self.entities.get(&ent_id) else {
            return;
        };
        if ent.effect == 0 {
            return;
        }
        let Some(fx) = self.effects.get(&ent.effect) else {
            return;
        };
        // UER Present.fx technique "Mul" (`_fpresentgbuffer`): drives Blink black fade & intro fade-in/out!
        if fx.file.to_ascii_lowercase().ends_with("present.fx")
            && fx.technique.eq_ignore_ascii_case("mul")
            && let Some(&mul) = fx.floats.get("PresentMultiply")
        {
            let m = mul.clamp(0.0, 1.0);
            if m < 0.999 {
                vk.draw_queue.push(QueuedDraw::Sprite2DMul(Draw2DArgs {
                    rect_ndc: [-1.0, -1.0, 1.0, 1.0],
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    color: [m, m, m, 1.0],
                    tex_idx: vk.white_tex_idx,
                    sampler_idx: vk.sampler_nearest_clamp,
                    flags: 0,
                    pad0: 0,
                }));
            }
            return;
        }
        let Some(&lc) = fx.vectors.get("LightColor") else {
            return;
        };
        if lc[0] <= 0.001 && lc[1] <= 0.001 && lc[2] <= 0.001 {
            return;
        }
        let defs_up = fx.defs.to_ascii_uppercase();
        let is_dir = defs_up.contains("DIRLIGHT");
        let is_spot = !is_dir && defs_up.contains("SPOTLIGHT");
        let lp = fx.vectors.get("LightPos").copied().unwrap_or([0.0, 0.0, 0.0, 1.0 / 12.0]);
        let inv_range = if lp[3] > 1e-6 { lp[3] } else { 1.0 / 12.0 };
        let ld = fx.vectors.get("LightDirection").copied().unwrap_or([0.0, -1.0, 0.0, 0.0]);
        let scatter = fx.floats.get("LightScattering").copied().unwrap_or(0.0);
        let ltype = if is_dir {
            0.0
        } else if is_spot {
            2.0
        } else {
            1.0
        };

        let mut flags = 0u32;
        let mut spot_view_proj = mat4_identity();
        let mut spot_tex_idx = 0u32;
        let mut ramp_tex_idx = 0u32;
        if is_spot {
            if let Some(&m) = fx.matrices.get("LightViewProj") {
                spot_view_proj = m;
                flags |= 4;
            }
            if let Some(&tid) = fx.textures.get("SpotMap")
                && let Some(t) = self.textures.get(&tid)
            {
                spot_tex_idx = t.heap_idx;
                flags |= 1;
            }
        }
        if let Some(&tid) = fx.textures.get("RampMap")
            && let Some(t) = self.textures.get(&tid)
        {
            ramp_tex_idx = t.heap_idx;
            flags |= 2;
        }

        if vk.deferred_lights.len() < 128 {
            vk.deferred_lights.push(DeferredLight {
                pos_and_inv_range: [lp[0], lp[1], lp[2], inv_range],
                color_and_type: [lc[0], lc[1], lc[2], ltype],
                dir_and_scatter: [ld[0], ld[1], ld[2], scatter],
                spot_view_proj,
                spot_tex_idx,
                ramp_tex_idx,
                flags,
                pad0: 0,
            });
        }
    }

    pub fn render_world(&mut self, vk: &mut VkRenderer, target_cam: u32, mask: i32, settings: i32) {
        let render_opaque = (settings & 1) != 0;
        let render_trans = (settings & 2) != 0;
        if !render_opaque && !render_trans {
            return;
        }
        // Skip offscreen shadow-map passes (mask == 0x10) so _frendershadowmap never renders 118 rooms into main screen!
        if self.cur_buffer != self.backbuffer_handle && mask == 0x10 {
            return;
        }
        // Only prune freed IDs when at least one entity was actually freed (avoids 30MB scan every frame!)
        if self.any_entity_freed {
            let entities_ref = &self.entities;
            self.camera_ids.retain(|id| entities_ref.contains_key(id));
            self.light_ids.retain(|id| entities_ref.contains_key(id));
            self.mesh_ids.retain(|id| entities_ref.contains_key(id));
            self.pickable_ids.retain(|id| entities_ref.contains_key(id));
            self.collider_ids.retain(|id| entities_ref.contains_key(id));
            let prev_obs = self.obscurer_ids.len();
            self.obscurer_ids.retain(|id| entities_ref.contains_key(id));
            if self.obscurer_ids.len() != prev_obs {
                self.obscurer_cache_dirty = true;
            }
            self.any_entity_freed = false;
        }
        let mut cams = std::mem::take(&mut self.scratch_cams);
        cams.clear();
        if target_cam != 0 {
            cams.push(target_cam);
        } else {
            for &id in &self.camera_ids {
                if !self.is_entity_hidden(id)
                    && self.entities.get(&id).is_some_and(|e| e.cam_proj_mode != 0)
                {
                    cams.push(id);
                }
            }
        }

        let mut total_tris = 0u32;
        let mut total_batches = 0u32;

        for &cam_id in &cams {
            let Some(cam_ref) = self.entities.get(&cam_id) else {
                continue;
            };
            let cam_viewport = cam_ref.cam_viewport;
            let cam_proj_mode = cam_ref.cam_proj_mode;
            let cam_color_write = cam_ref.cam_color_write;
            let cam_cls_mode = cam_ref.cam_cls_mode;
            let cam_cls_color = cam_ref.cam_cls_color;
            let cam_fog_mode = cam_ref.cam_fog_mode;
            let cam_fog_range = cam_ref.cam_fog_range;
            let cam_fog_color = cam_ref.cam_fog_color;
            let cam_far = cam_ref.cam_far.max(10.0);
            let proj = self.camera_proj_matrix(cam_ref);
            // Skip offscreen shadow/orthographic/security-camera/thumbnail passes so they never clobber the main player camera
            if self.cur_buffer != self.backbuffer_handle
                && (cam_proj_mode == 2
                    || !cam_color_write
                    || cam_viewport[2] < (self.screen_w as i32) / 2
                    || cam_viewport[3] < (self.screen_h as i32) / 2)
            {
                continue;
            }
            if cam_cls_mode.0 {
                vk.clear_color = [
                    cam_cls_color[0],
                    cam_cls_color[1],
                    cam_cls_color[2],
                    1.0,
                ];
            }
            let view = self.camera_view_matrix(cam_id);
            let view_proj = mat4_mul(proj, view);
            let inv_view_proj = mat4_inverse(view_proj);
            let eye = self.world_pos(cam_id);
            vk.deferred_ctx = Some(DeferredFrameContext {
                inv_view_proj,
                eye_pos: eye,
                fog_enabled: cam_fog_mode != 0,
                fog_near: cam_fog_range.0,
                fog_far: cam_fog_range.1,
                fog_color: cam_fog_color,
            });
            if render_opaque {
                for i in 0..self.light_ids.len() {
                    let lid = self.light_ids[i];
                    if !self.is_entity_hidden(lid)
                        && let Some(le) = self.entities.get(&lid)
                    {
                        let lrange = le.cam_far.max(8.0);
                        let lcol = le.color;
                        let lpos = self.world_pos(lid);
                        vk.deferred_lights.push(DeferredLight {
                            pos_and_inv_range: [lpos[0], lpos[1], lpos[2], 1.0 / lrange],
                            color_and_type: [lcol[0], lcol[1], lcol[2], 1.0],
                            dir_and_scatter: [0.0, -1.0, 0.0, 0.0],
                            spot_view_proj: mat4_identity(),
                            spot_tex_idx: 0,
                            ramp_tex_idx: 0,
                            flags: 0,
                            pad0: 0,
                        });
                    }
                }
            }

            for mi in 0..self.mesh_ids.len() {
                let eid = self.mesh_ids[mi];
                // L2-resident 4-byte fast reject: skips 98%+ hidden meshes without touching 672B Entity!
                if self.is_entity_hidden(eid) {
                    continue;
                }
                let Some(ent_ref) = self.entities.get(&eid) else {
                    continue;
                };
                // Exact UER `MeshModel::render` (`sub_1008F560`) & `Model::beginRender` (`sub_10099E10`):
                // - Templates with attached `EntityInstance`s (`instance_count > 0`) NEVER render at their own transform.
                // - Entities with `alpha <= 0.0` are skipped completely.
                if ent_ref.instance_count > 0
                    || ent_ref.color[3] <= 0.0
                    || ent_ref.order >= 1_000_000
                    || (mask != 0 && (ent_ref.mask & mask) == 0)
                {
                    continue;
                }
                // Skip UER deferred lighting volumes (Shade.fx) and PostEffects quads in G-Buffer pass (zero-alloc check)
                if ent_ref.effect != 0
                    && self
                        .effects
                        .get(&ent_ref.effect)
                        .is_some_and(|ef| ef.is_deferred_skip)
                {
                    continue;
                }
                // Follow multi-hop `EntityInstance` chains (e.g. door -> variant pivot -> mesh) to locate
                // both the geometry source (`src_id`) and any inherited template textures/brush/effect.
                let mut src_id = eid;
                let mut inst_textures = [0u32; 8];
                let mut inst_brush_id = 0u32;
                let mut inst_brush_owner = 0u32;
                let mut inst_effect = 0u32;
                let mut cur = ent_ref.instance_of;
                for _ in 0..8 {
                    if cur == 0 {
                        break;
                    }
                    let Some(ce) = self.entities.get(&cur) else {
                        break;
                    };
                    for k in 0..8 {
                        if inst_textures[k] == 0 && ce.textures[k] != 0 {
                            inst_textures[k] = ce.textures[k];
                        }
                    }
                    if inst_brush_id == 0 && (ce.brush != 0 || ce.brush_data.is_some()) {
                        inst_brush_id = ce.brush;
                        inst_brush_owner = cur;
                    }
                    if inst_effect == 0 && ce.effect != 0 {
                        inst_effect = ce.effect;
                    }
                    if !ce.surfaces.is_empty() {
                        src_id = cur;
                        break;
                    }
                    src_id = cur;
                    cur = ce.instance_of;
                }
                if src_id != eid {
                    // Exact UER `World::collect` (`sub_10086AC0`): instanced children only render when template is visible & in mask.
                    if self.is_entity_hidden(src_id) {
                        continue;
                    }
                    if let Some(src_ent) = self.entities.get(&src_id) {
                        if src_ent.order >= 1_000_000 || (mask != 0 && (src_ent.mask & mask) == 0) {
                            continue;
                        }
                    }
                    if inst_effect != 0
                        && self
                            .effects
                            .get(&inst_effect)
                            .is_some_and(|ef| ef.is_deferred_skip)
                    {
                        continue;
                    }
                }
                let mut ent_color = ent_ref.color;
                let ent_fx = ent_ref.fx;
                let ent_blend = ent_ref.blend;
                let ent_order = ent_ref.order;
                let ent_textures = ent_ref.textures;
                let ent_brush = ent_ref.brush;
                let ent_kind = ent_ref.kind;
                let ent_auto_fade = ent_ref.auto_fade;
                let sprite_scale = ent_ref.sprite_scale;
                let sprite_mode = ent_ref.sprite_view_mode;
                let surf_count = self
                    .entities
                    .get(&src_id)
                    .map_or(0, |s| s.surfaces.len());
                if surf_count == 0 {
                    continue;
                }
                let world = if ent_kind == EntityKind::Sprite {
                    let spos = self.world_pos(eid);
                    let sx = sprite_scale[0];
                    let sy = sprite_scale[1];
                    match sprite_mode {
                        2 => {
                            let mut m = self.world_matrix(eid);
                            for r in 0..3 {
                                m[r] *= sx;
                                m[4 + r] *= sy;
                            }
                            m
                        }
                        3 => {
                            let dx = eye[0] - spos[0];
                            let dz = eye[2] - spos[2];
                            let yaw = (-dx).atan2(dz).to_degrees();
                            mat4_from_trs_quat(spos, quat_from_euler_deg(0.0, yaw, 0.0), [sx, sy, 1.0])
                        }
                        _ => {
                            let cam_rot = self.world_rot(cam_id);
                            mat4_from_trs_quat(spos, cam_rot, [sx, sy, 1.0])
                        }
                    }
                } else {
                    self.ensure_world_matrix(eid)
                };
                // Apply EntityAutoFade(near, far) distance fade & early cull
                if let Some((fn_near, fn_far)) = ent_auto_fade {
                    let dx = world[12] - eye[0];
                    let dy = world[13] - eye[1];
                    let dz = world[14] - eye[2];
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if fn_far <= 0.0 || dist_sq >= fn_far * fn_far {
                        continue;
                    }
                    let near_sq = if fn_near > 0.0 { fn_near * fn_near } else { 0.0 };
                    if dist_sq > near_sq && fn_far > fn_near {
                        ent_color[3] *= 1.0 - (dist_sq.sqrt() - fn_near) / (fn_far - fn_near);
                    }
                }
                // Never frustum-cull EntityOrder < 0 camera overlays (BlackOverlay blink fade, ArkBlur!)
                if ent_order >= 0
                    && ent_kind != EntityKind::Sprite
                    && let Some((_, bmin, bmax)) = self.ensure_world_aabb(eid)
                {
                    let cx = (bmin[0] + bmax[0]) * 0.5;
                    let cy = (bmin[1] + bmax[1]) * 0.5;
                    let cz = (bmin[2] + bmax[2]) * 0.5;
                    let rx = (bmax[0] - bmin[0]) * 0.5;
                    let ry = (bmax[1] - bmin[1]) * 0.5;
                    let rz = (bmax[2] - bmin[2]) * 0.5;
                    let rad = (rx * rx + ry * ry + rz * rz).sqrt();
                    let dx = cx - eye[0];
                    let dy = cy - eye[1];
                    let dz = cz - eye[2];
                    let max_d = cam_far + rad;
                    if dx * dx + dy * dy + dz * dz > max_d * max_d {
                        continue;
                    }
                    // View-space Z reject (entire bounding sphere behind camera near plane)
                    let vz = view[2] * cx + view[6] * cy + view[10] * cz + view[14];
                    if vz + rad < 0.0 {
                        continue;
                    }
                }
                let det3x3 = world[0] * (world[5] * world[10] - world[6] * world[9])
                    - world[4] * (world[1] * world[10] - world[2] * world[9])
                    + world[8] * (world[1] * world[6] - world[2] * world[5]);
                let neg_det = det3x3 < 0.0;
                let ent_effect = self.entities[&eid].effect;
                // Evaluate & upload GPU skin bone palette lazily ONCE per entity (not once per surface!).
                let mut cached_bone_ptr: Option<u64> = None;
                for s_idx in 0..surf_count {
                    let needs_upload = {
                        let s = &self.entities[&src_id].surfaces[s_idx];
                        (s.dirty || s.gpu_mesh_id.is_none()) && !s.vertices.is_empty()
                    };
                    if needs_upload {
                        let (old_gm, upload_res) = {
                            let s = &self.entities[&src_id].surfaces[s_idx];
                            (s.gpu_mesh_id, vk.upload_mesh(&s.vertices, &s.indices, &s.skin_weights))
                        };
                        match upload_res {
                            Ok(gm_id) => {
                                if let Some(prev) = old_gm {
                                    vk.release_mesh(prev);
                                }
                                let s = &mut self.entities.get_mut(&src_id).unwrap().surfaces[s_idx];
                                s.gpu_mesh_id = Some(gm_id);
                                s.dirty = false;
                                s.ensure_aabb();
                            }
                            Err(e) => {
                                eprintln!("[VK] WARN: upload_mesh failed for entity {src_id} surf {s_idx}: {e}");
                            }
                        }
                    }

                    let s = &self.entities[&src_id].surfaces[s_idx];
                    let Some(gm_id) = s.gpu_mesh_id else {
                        continue;
                    };
                    let gm = vk.meshes[gm_id];
                    if gm.index_count == 0 {
                        continue;
                    }
                    let draw_verts = gm.index_count;
                    let bone_mats_ptr = if gm.skin_addr != 0 {
                        if let Some(p) = cached_bone_ptr {
                            p
                        } else {
                            let p = if let Some(skel) = self
                                .entities
                                .get(&eid)
                                .and_then(|e| e.skeleton.as_ref())
                                .or_else(|| self.entities.get(&src_id).and_then(|e| e.skeleton.as_ref()))
                            {
                                let ent_ref = &self.entities[&eid];
                                let seq_first = ent_ref
                                    .anim_seqs
                                    .get(ent_ref.anim_seq.max(0) as usize)
                                    .map_or(0.0, |&(first, _)| first);
                                let anim_t = seq_first + ent_ref.anim_time;
                                skel.eval_skin_matrices_into(
                                    anim_t,
                                    &mut self.scratch_bone_worlds,
                                    &mut self.scratch_bone_mats,
                                );
                                vk.write_bone_matrices(&self.scratch_bone_mats)
                            } else {
                                0
                            };
                            cached_bone_ptr = Some(p);
                            p
                        }
                    } else {
                        0
                    };
                    let s = &self.entities[&src_id].surfaces[s_idx];
                    let ent_brush_data = self.entities[&eid].brush_data.as_ref();
                    let entity_brush = self.brushes.get(&ent_brush).or(ent_brush_data);
                    let inst_brush = if inst_brush_owner != 0 {
                        self.brushes
                            .get(&inst_brush_id)
                            .or_else(|| self.entities[&inst_brush_owner].brush_data.as_ref())
                    } else {
                        None
                    };
                    let surf_brush = self.brushes.get(&s.brush).or(s.brush_data.as_ref());
                    let brush = entity_brush.or(inst_brush).or(surf_brush);
                    let resolve_slot = |k: usize| -> u32 {
                        if ent_textures[k] != 0 {
                            ent_textures[k]
                        } else if let Some(b) = entity_brush
                            && b.textures[k] != 0
                        {
                            b.textures[k]
                        } else if inst_textures[k] != 0 {
                            inst_textures[k]
                        } else if let Some(b) = inst_brush
                            && b.textures[k] != 0
                        {
                            b.textures[k]
                        } else {
                            surf_brush.map_or(0, |b| b.textures[k])
                        }
                    };
                    let diff_h = resolve_slot(0);
                    let norm_h = resolve_slot(1);
                    let mat_h = resolve_slot(2);
                    let emi_h = resolve_slot(3);
                    let env_h = resolve_slot(4);
                    let mut flags = 0u32;
                    let mut diff_alpha_blend = false;
                    let diff_idx = if let Some(t) = self.textures.get(&diff_h) {
                        flags |= 1;
                        // Blitz3D texture flag 2 = smooth alpha, flag 4 = 1-bit masked cutout
                        if (t.flags & 2) != 0 && (t.flags & 4) == 0 {
                            diff_alpha_blend = true;
                        }
                        t.heap_idx
                    } else {
                        vk.white_tex_idx
                    };
                    let eff_id = entity_brush.map_or(0, |b| b.effect).max(ent_effect);
                    let eff_id = if eff_id != 0 {
                        eff_id
                    } else if let Some(b) = inst_brush
                        && b.effect != 0
                    {
                        b.effect
                    } else if inst_effect != 0 {
                        inst_effect
                    } else {
                        surf_brush.map_or(0, |b| b.effect)
                    };
                    let eff = self.effects.get(&eff_id);
                    let def_flags = eff.map_or(0u32, |e| e.def_flags);
                    let eff_fullbright = (def_flags & EFF_FULLBRIGHT) != 0;
                    let eff_disable_fog = (def_flags & EFF_DISABLEFOG) != 0;
                    let eff_mul = (def_flags & EFF_MUL) != 0;
                    let eff_transparent = (def_flags & EFF_TRANSPARENT) != 0;
                    let emi_mul = if eff_mul {
                        eff.map_or(1.0, |e| e.emi_mul)
                    } else {
                        1.0
                    };
                    let has_eff = eff.is_some();
                    let allow_norm = !has_eff || (def_flags & EFF_NORMALMAP) != 0;
                    let allow_rm = !has_eff || (def_flags & EFF_ROUGHMAP) != 0;
                    let allow_emi = !has_eff || (def_flags & EFF_EMISSIVEMAP) != 0;
                    let norm_idx = if allow_norm
                        && let Some(t) = self.textures.get(&norm_h)
                    {
                        flags |= 2;
                        t.heap_idx
                    } else {
                        vk.white_tex_idx
                    };
                    let mat_idx = if allow_rm
                        && let Some(t) = self.textures.get(&mat_h)
                    {
                        flags |= 4;
                        t.heap_idx
                    } else {
                        vk.white_tex_idx
                    };
                    let emi_idx = if allow_emi
                        && let Some(t) = self.textures.get(&emi_h)
                    {
                        flags |= 8;
                        t.heap_idx
                    } else {
                        vk.white_tex_idx
                    };
                    let brush_fx = brush.map_or(0, |b| b.fx);
                    let brush_blend = brush.map_or(1, |b| if b.blend != 0 { b.blend } else { 1 });
                    let eff_blend = if ent_blend != 1 { ent_blend } else { brush_blend };
                    if cam_fog_mode != 0 && (ent_fx & 8) == 0 && (brush_fx & 8) == 0 && !eff_disable_fog {
                        flags |= 16;
                    }
                    if (ent_fx & 1) != 0 || (brush_fx & 1) != 0 || eff_fullbright {
                        flags |= 32; // Fullbright
                    }
                    if eff_mul && (flags & 8) == 0 {
                        flags |= 64; // EmissiveMultiply scales ambient color when no EmissiveMap
                    }
                    if (def_flags & EFF_ENVMAP) != 0 {
                        flags |= 128; // UER #ifdef ENVMAP (GetIBL)
                    }
                    if (def_flags & EFF_FAKECURVE) != 0 {
                        flags |= 256; // UER #ifdef FAKECURVE
                    }
                    if eff_blend == 3 {
                        flags |= 512; // Additive blend (fog fades toward black)
                    }
                    if vk.tonemap_mode.is_hdr() {
                        flags |= 1024; // Tokuyoshi/Kaplanyan analytic specular AA (non-temporal, HDR variants)
                    }
                    if eff_blend == 2 {
                        flags |= 2048; // Multiply blend (lerp toward white by alpha)
                    }
                    let env_cube_idx = self
                        .textures
                        .get(&env_h)
                        .and_then(|t| (t.cube_heap_idx != 0).then_some(t.cube_heap_idx))
                        .or_else(|| (self.env_cube_idx != 0).then_some(self.env_cube_idx))
                        .unwrap_or(vk.default_cube_idx);
                    // Exact UER Input.fx:234-244 & Brush::Rep::Rep (sub_1007CF70):
                    // default Material.b (roughness) = 0.0, Material.a (metallic) = 0.0.
                    let (rough, metal) = entity_brush
                        .filter(|b| b.has_material)
                        .or_else(|| inst_brush.filter(|b| b.has_material))
                        .or_else(|| surf_brush.filter(|b| b.has_material))
                        .or(brush)
                        .map_or((0.0, 0.0), |b| (b.roughness, b.metallic));
                    let surf_color = if let Some(b) = brush {
                        [
                            ent_color[0] * b.color[0],
                            ent_color[1] * b.color[1],
                            ent_color[2] * b.color[2],
                            ent_color[3] * b.color[3],
                        ]
                    } else {
                        ent_color
                    };
                    if surf_color[3] <= 0.0 {
                        continue;
                    }
                    // Exact UER `Brush::getBlend` (`sub_1007CAC0`): FX bit 32 = FX_ALPHA, blend 2=mul / 3=add!
                    let is_transparent = ent_order < 0
                        || surf_color[3] < 0.99
                        || eff_blend == 2
                        || eff_blend == 3
                        || (ent_fx & 32) != 0
                        || (brush_fx & 32) != 0
                        || diff_alpha_blend
                        || eff_transparent;
                    if is_transparent {
                        if !render_trans {
                            continue;
                        }
                    } else if !render_opaque {
                        continue;
                    }
                    let double_sided = (ent_fx & 16) != 0 || (brush_fx & 16) != 0 || neg_det;
                    vk.draw_queue.push(QueuedDraw::Mesh3D {
                        args: Draw3DArgs {
                            world,
                            view_proj,
                            entity_color: surf_color,
                            ambient_and_fog_near: [
                                self.ambient_light[0],
                                self.ambient_light[1],
                                self.ambient_light[2],
                                cam_fog_range.0,
                            ],
                            fog_color_and_far: [
                                cam_fog_color[0],
                                cam_fog_color[1],
                                cam_fog_color[2],
                                cam_fog_range.1,
                            ],
                            material_params: [rough, metal, emi_mul, surf_color[3]],
                            eye_pos_and_flags: [eye[0], eye[1], eye[2], 0.0],
                            vertex_buf_ptr: gm.vertex_addr,
                            skin_buf_ptr: gm.skin_addr,
                            bone_mats_ptr,
                            diffuse_tex_idx: diff_idx,
                            normal_tex_idx: norm_idx,
                            material_tex_idx: mat_idx,
                            emissive_tex_idx: emi_idx,
                            sampler_idx: vk.sampler_linear_repeat,
                            flags,
                            env_cube_idx,
                            pad0: 0,
                        },
                        first_index: gm.first_index,
                        index_count: gm.index_count,
                        is_u16: gm.is_u16,
                        order: ent_order,
                        blend: eff_blend,
                        transparent: is_transparent,
                        double_sided,
                    });
                    total_batches += 1;
                    total_tris += draw_verts / 3;
                }
            }
        }
        self.scratch_cams = cams;
        self.last_tris_rendered = total_tris;
        self.last_batches = total_batches;
    }

    pub fn camera_view_matrix(&self, cam_id: u32) -> [f32; 16] {
        mat4_inverse_rigid(self.world_matrix(cam_id))
    }

    pub fn camera_proj_matrix(&self, cam: &Entity) -> [f32; 16] {
        let w = cam.cam_viewport[2].max(1) as f32;
        let h = cam.cam_viewport[3].max(1) as f32;
        let aspect = w / h;
        let zoom = cam.cam_zoom.max(0.01);
        let n = cam.cam_near.max(0.001);
        let f = cam.cam_far.max(n + 1.0);
        // True Reversed-Z left-handed Vulkan clip space: near -> 1.0, far -> 0.0 (eliminates poster/decal z-fighting!)
        let mut m = [0.0f32; 16];
        m[0] = zoom;
        m[5] = -zoom * aspect;
        m[10] = -n / (f - n);
        m[11] = 1.0;
        m[14] = (n * f) / (f - n);
        m
    }

    pub fn create_cube(&mut self, parent: u32) -> u32 {
        let id = self.alloc_entity(EntityKind::Mesh, parent);
        let s = build_cube_surface();
        self.entities.get_mut(&id).unwrap().surfaces.push(s);
        id
    }

    pub fn create_sphere(&mut self, segs: i32, parent: u32) -> u32 {
        let id = self.alloc_entity(EntityKind::Mesh, parent);
        let s = build_sphere_surface(segs.clamp(4, 32) as u32);
        self.entities.get_mut(&id).unwrap().surfaces.push(s);
        id
    }

    pub fn load_mesh_file(
        &mut self,
        vk: &mut VkRenderer,
        game_dir: &Path,
        raw_path: &str,
        parent: u32,
    ) -> u32 {
        let id = self.alloc_entity(EntityKind::Mesh, parent);
        // Fast zero-parse, zero-meshopt, pre-quantized, pre-BVH path for cooked `.rmesh` & `.b3d` inside `.uerpak`!
        if let Some(pak) = self.pak.clone() {
            if let Some(cooked) = pak.get_cooked_rmesh(raw_path) {
                for si in 0..cooked.surface_count() {
                    let Some(cs) = cooked.surface(si) else {
                        continue;
                    };
                    let gpu_id = vk
                        .upload_prepacked_mesh(
                            cs.packed_verts,
                            &[],
                            cs.index_bytes,
                            cs.header.is_u16 != 0,
                            cs.header.index_count,
                        )
                        .ok();
                    let mut brush = BrushRes::default();
                    if !cs.tex0_rel.is_empty() {
                        let fl = if cs.header.is_alpha != 0 { 3 } else { 1 };
                        brush.textures[0] = self.load_texture_file(vk, game_dir, cs.tex0_rel, fl);
                    }
                    let bid = self.alloc_brush(brush);
                    let vertices: Vec<Vertex3D> = cs
                        .packed_verts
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
                    let indices: Vec<u32> = if cs.header.is_u16 != 0 {
                        cs.index_bytes
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                            .collect()
                    } else {
                        cs.index_bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let surf = Surface {
                        vertices,
                        indices,
                        skin_weights: Vec::new(),
                        brush: bid,
                        brush_data: None,
                        gpu_mesh_id: gpu_id,
                        dirty: gpu_id.is_none(),
                        local_aabb: Some((cs.header.aabb_min, cs.header.aabb_max)),
                        bvh: Some(SurfaceBvh {
                            nodes: cs.bvh_nodes.to_vec(),
                            tri_offsets: cs.bvh_tris.to_vec(),
                        }),
                    };
                    if let Some(e) = self.entities.get_mut(&id) {
                        e.surfaces.push(surf);
                    }
                }
                return id;
            }
            if let Some(cooked) = pak.get_cooked_b3d(raw_path) {
                let mut tex_handles = Vec::with_capacity(cooked.textures().len());
                for ct in cooked.textures() {
                    let rel = cooked.str_at(ct.path_off, ct.path_len);
                    let th = self.load_texture_file(vk, game_dir, rel, ct.flags);
                    tex_handles.push(th);
                }
                let mut brush_handles = Vec::with_capacity(cooked.brushes().len());
                for cb in cooked.brushes() {
                    let mut br = BrushRes {
                        color: cb.color,
                        shininess: cb.shininess,
                        fx: cb.fx,
                        ..Default::default()
                    };
                    for slot in 0..8 {
                        let tid = cb.textures[slot];
                        if tid >= 0 && (tid as usize) < tex_handles.len() {
                            let th = tex_handles[tid as usize];
                            br.textures[slot] = th;
                            if th != 0 {
                                self.retain_texture(th);
                            }
                        }
                    }
                    let bid = self.next_brush;
                    self.next_brush += 1;
                    self.brushes.insert(bid, br);
                    brush_handles.push(bid);
                }
                let cnodes = cooked.nodes();
                let mut node_entities: Vec<u32> = Vec::with_capacity(cnodes.len());
                for (ni, cn) in cnodes.iter().enumerate() {
                    let ent_id = if ni == 0 {
                        id
                    } else {
                        let p_ent = if cn.parent_node >= 0 && (cn.parent_node as usize) < node_entities.len() {
                            node_entities[cn.parent_node as usize]
                        } else {
                            id
                        };
                        self.alloc_entity(EntityKind::Mesh, p_ent)
                    };
                    node_entities.push(ent_id);
                    let nname = cooked.str_at(cn.name_off, cn.name_len);
                    if let Some(ent) = self.entities.get_mut(&ent_id) {
                        if !nname.is_empty() {
                            ent.name = nname.to_owned();
                        }
                        ent.pos = cn.pos;
                        ent.scale = cn.scale;
                        ent.rot = cn.rot;
                    }
                    for si in cn.first_surf..(cn.first_surf + cn.surf_count) {
                        let Some(cs) = cooked.surface(si as usize) else {
                            continue;
                        };
                        let brush = if cs.header.brush_idx >= 0
                            && (cs.header.brush_idx as usize) < brush_handles.len()
                        {
                            brush_handles[cs.header.brush_idx as usize]
                        } else {
                            0
                        };
                        let bdata = self.brushes.get(&brush).cloned();
                        if let Some(ref b) = bdata {
                            for &tid in &b.textures {
                                if tid != 0 {
                                    self.retain_texture(tid);
                                }
                            }
                        }
                        let gpu_id = vk
                            .upload_prepacked_mesh(
                                cs.packed_verts,
                                cs.skin_weights,
                                cs.index_bytes,
                                cs.header.is_u16 != 0,
                                cs.header.index_count,
                            )
                            .ok();
                        let vertices: Vec<Vertex3D> = cs
                            .packed_verts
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
                        let indices: Vec<u32> = if cs.header.is_u16 != 0 {
                            cs.index_bytes
                                .chunks_exact(2)
                                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                                .collect()
                        } else {
                            cs.index_bytes
                                .chunks_exact(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect()
                        };
                        let surf = Surface {
                            vertices,
                            indices,
                            skin_weights: cs.skin_weights.to_vec(),
                            brush,
                            brush_data: bdata,
                            gpu_mesh_id: gpu_id,
                            dirty: gpu_id.is_none(),
                            local_aabb: Some((cs.header.aabb_min, cs.header.aabb_max)),
                            bvh: Some(SurfaceBvh {
                                nodes: cs.bvh_nodes.to_vec(),
                                tri_offsets: cs.bvh_tris.to_vec(),
                            }),
                        };
                        if let Some(ent) = self.entities.get_mut(&ent_id) {
                            ent.surfaces.push(surf);
                        }
                    }
                }
                if !cooked.bones().is_empty() {
                    let bones: Vec<BoneNode> = cooked
                        .bones()
                        .iter()
                        .map(|cb| BoneNode {
                            parent: if cb.parent_bone >= 0 {
                                Some(cb.parent_bone as usize)
                            } else {
                                None
                            },
                            bind_pos: cb.bind_pos,
                            bind_scale: cb.bind_scale,
                            bind_rot: cb.bind_rot,
                            inv_bind_world: cb.inv_bind_world,
                            pos_keys: cooked
                                .bone_pos_keys(cb)
                                .iter()
                                .map(|k| (k[0], [k[1], k[2], k[3]]))
                                .collect(),
                            scale_keys: cooked
                                .bone_scale_keys(cb)
                                .iter()
                                .map(|k| (k[0], [k[1], k[2], k[3]]))
                                .collect(),
                            rot_keys: cooked
                                .bone_rot_keys(cb)
                                .iter()
                                .map(|k| (k[0], [k[1], k[2], k[3], k[4]]))
                                .collect(),
                        })
                        .collect();
                    let frames = cooked.header.anim_frames;
                    let skel = std::sync::Arc::new(Skeleton {
                        frames,
                        fps: cooked.header.anim_fps,
                        bones,
                    });
                    let root_mesh_ent = if cooked.header.root_mesh_node >= 0
                        && (cooked.header.root_mesh_node as usize) < node_entities.len()
                    {
                        node_entities[cooked.header.root_mesh_node as usize]
                    } else {
                        id
                    };
                    if let Some(ent) = self.entities.get_mut(&root_mesh_ent) {
                        ent.skeleton = Some(skel.clone());
                        if frames > 0.0 {
                            ent.anim_len = frames;
                            ent.anim_seqs = vec![(0.0, frames)];
                        }
                    }
                    if let Some(root) = self.entities.get_mut(&id) {
                        root.skeleton = Some(skel);
                        if frames > 0.0 {
                            root.anim_len = frames;
                            root.anim_seqs = vec![(0.0, frames)];
                        }
                    }
                }
                return id;
            }
        }
        let path = resolve_game_path(game_dir, raw_path);
        let bytes_opt = if let Some(pak) = &self.pak
            && let Some(raw) = pak.get_raw(raw_path)
        {
            Some(raw.to_vec())
        } else {
            fs::read(&path).ok()
        };
        if let Some(bytes) = bytes_opt {
            if bytes.starts_with(b"BB3D") {
                parse_b3d_into_entity(self, vk, game_dir, &path, id, &bytes);
                return id;
            }
            if bytes.len() >= 12
                && bytes[4..12].starts_with(b"RoomMesh")
                && crate::runtime::rmesh::load_rmesh_into_entity(
                    self, vk, game_dir, &path, id, &bytes,
                )
                .is_ok()
            {
                return id;
            }
        }
        let s = build_cube_surface();
        self.entities.get_mut(&id).unwrap().surfaces.push(s);
        id
    }
}

fn build_sprite_surface() -> Surface {
    let vertices = vec![
        Vertex3D { pos: [-1.0,  1.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [0.0, 0.0], uv1: [0.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        Vertex3D { pos: [ 1.0,  1.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [1.0, 0.0], uv1: [1.0, 0.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        Vertex3D { pos: [ 1.0, -1.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [1.0, 1.0], uv1: [1.0, 1.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
        Vertex3D { pos: [-1.0, -1.0, 0.0], normal: [0.0, 0.0, -1.0], uv0: [0.0, 1.0], uv1: [0.0, 1.0], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    Surface {
        vertices,
        indices,
        skin_weights: Vec::new(),
        brush: 0,
        brush_data: None,
        gpu_mesh_id: None,
        dirty: true,
        local_aabb: Some(([-1.0, -1.0, -0.01], [1.0, 1.0, 0.01])),
        bvh: None,
    }
}

fn build_cube_surface() -> Surface {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, -1.0], [[-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0]]),
        ([0.0, 0.0, 1.0], [[1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]]),
        ([-1.0, 0.0, 0.0], [[-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]]),
        ([1.0, 0.0, 0.0], [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]),
        ([0.0, 1.0, 0.0], [[-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]]),
        ([0.0, -1.0, 0.0], [[-1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0]]),
    ];
    let uvs = [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, quad) in faces {
        let base = vertices.len() as u32;
        for i in 0..4 {
            vertices.push(Vertex3D {
                pos: quad[i],
                normal: n,
                uv0: uvs[i],
                uv1: uvs[i],
                color: [1.0; 4],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Surface {
        vertices,
        indices,
        skin_weights: Vec::new(),
        brush: 0,
        brush_data: None,
        gpu_mesh_id: None,
        dirty: true,
        local_aabb: None,
        bvh: None,
    }
}

fn build_sphere_surface(segs: u32) -> Surface {
    let rings = segs;
    let sectors = segs * 2;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        for s in 0..=sectors {
            let u = s as f32 / sectors as f32;
            let theta = u * std::f32::consts::TAU;
            let x = phi.sin() * theta.cos();
            let y = phi.cos();
            let z = phi.sin() * theta.sin();
            vertices.push(Vertex3D {
                pos: [x, y, z],
                normal: [x, y, z],
                uv0: [u, v],
                uv1: [u, v],
                color: [1.0; 4],
                tangent: [-theta.sin(), 0.0, theta.cos(), 1.0],
            });
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let a = r * stride + s;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
        }
    }
    Surface {
        vertices,
        indices,
        skin_weights: Vec::new(),
        brush: 0,
        brush_data: None,
        gpu_mesh_id: None,
        dirty: true,
        local_aabb: None,
        bvh: None,
    }
}

/// Minimal Blitz3D `.b3d` chunk parser (TEXS, BRUS, NODE, MESH, VRTS, TRIS).
fn parse_b3d_into_entity(
    scene: &mut SceneState,
    vk: &mut VkRenderer,
    game_dir: &Path,
    file_path: &Path,
    entity_id: u32,
    bytes: &[u8],
) {
    if bytes.len() < 12 || &bytes[0..4] != b"BB3D" {
        return;
    }
    let dir = file_path.parent().unwrap_or(game_dir);
    let mut tex_handles: Vec<u32> = Vec::new();
    let mut brush_handles: Vec<u32> = Vec::new();

    fn rd_u32(b: &[u8], p: &mut usize) -> u32 {
        if *p + 4 > b.len() {
            *p = b.len();
            return 0;
        }
        let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    }
    fn rd_f32(b: &[u8], p: &mut usize) -> f32 {
        f32::from_bits(rd_u32(b, p))
    }
    fn rd_str(b: &[u8], p: &mut usize) -> String {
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

    let mut cur = 12usize; // skip "BB3D", size, version
    while cur + 8 <= bytes.len() {
        let tag = &bytes[cur..cur + 4];
        let sz = u32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap()) as usize;
        let end = (cur + 8 + sz).min(bytes.len());
        let mut p = cur + 8;

        match tag {
            b"TEXS" => {
                while p < end {
                    let name = rd_str(bytes, &mut p);
                    let flags = rd_u32(bytes, &mut p) as i32;
                    let _blend = rd_u32(bytes, &mut p);
                    for _ in 0..5 {
                        let _ = rd_f32(bytes, &mut p); // x,y,sx,sy,rot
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
                            } else if let Some(base) = Path::new(&clean_name).file_name().and_then(|f| f.to_str()) {
                                let mut found = format!("GFX/Map/Textures/{base}");
                                for candidate_dir in [
                                    "GFX/Map/Textures",
                                    "GFX/Items",
                                    "GFX/Items/HUD Textures",
                                    "GFX/Map/Props",
                                    "GFX/NPCs",
                                ] {
                                    let cand = format!("{candidate_dir}/{base}");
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
                    let th = scene.load_texture_file(vk, game_dir, &rel, flags);
                    tex_handles.push(th);
                }
            }
            b"BRUS" => {
                let n_texs = rd_u32(bytes, &mut p) as usize;
                while p < end {
                    let _name = rd_str(bytes, &mut p);
                    let r = rd_f32(bytes, &mut p);
                    let g = rd_f32(bytes, &mut p);
                    let b = rd_f32(bytes, &mut p);
                    let a = rd_f32(bytes, &mut p);
                    let shine = rd_f32(bytes, &mut p);
                    let blend = rd_u32(bytes, &mut p);
                    let fx = rd_u32(bytes, &mut p);
                    let mut br = BrushRes {
                        color: [r, g, b, a],
                        shininess: shine,
                        blend: if blend == 0 { 1 } else { blend },
                        fx,
                        ..Default::default()
                    };
                    for slot in 0..n_texs {
                        let tid = rd_u32(bytes, &mut p) as i32;
                        if slot < 8 && tid >= 0 && (tid as usize) < tex_handles.len() {
                            let th = tex_handles[tid as usize];
                            br.textures[slot] = th;
                            if th != 0 {
                                scene.retain_texture(th);
                            }
                        }
                    }
                    let bid = scene.next_brush;
                    scene.next_brush += 1;
                    scene.brushes.insert(bid, br);
                    brush_handles.push(bid);
                }
            }
            b"NODE" => {
                let mut skel_acc = B3dSkelBuilder {
                    frames: 0.0,
                    fps: 30.0,
                    bones: Vec::new(),
                    vert_influences: Vec::new(),
                    root_mesh_ent: entity_id,
                };
                parse_b3d_node(
                    scene,
                    entity_id,
                    &brush_handles,
                    &bytes[cur + 8..end],
                    None,
                    mat4_identity(),
                    &mut skel_acc,
                );
                if !skel_acc.bones.is_empty() && !skel_acc.vert_influences.is_empty() {
                    let packed_weights: Vec<[u32; 2]> = skel_acc
                        .vert_influences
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
                            [
                                u32::from_le_bytes(bidx),
                                u32::from_le_bytes(wb),
                            ]
                        })
                        .collect();
                    let frames = skel_acc.frames;
                    for bone in &mut skel_acc.bones {
                        bone.pos_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                        bone.scale_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                        bone.rot_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                    }
                    let skel = std::sync::Arc::new(Skeleton {
                        frames,
                        fps: skel_acc.fps,
                        bones: skel_acc.bones,
                    });
                    if let Some(ent) = scene.entities.get_mut(&skel_acc.root_mesh_ent) {
                        for surf in &mut ent.surfaces {
                            if surf.vertices.len() == packed_weights.len() {
                                surf.skin_weights = packed_weights.clone();
                                surf.dirty = true;
                            }
                        }
                        ent.skeleton = Some(skel.clone());
                        if frames > 0.0 {
                            ent.anim_len = frames;
                            ent.anim_seqs = vec![(0.0, frames)];
                        }
                    }
                    if let Some(root) = scene.entities.get_mut(&entity_id) {
                        root.skeleton = Some(skel);
                        if frames > 0.0 {
                            root.anim_len = frames;
                            root.anim_seqs = vec![(0.0, frames)];
                        }
                    }
                }
            }
            _ => {}
        }
        cur = end;
    }
}

struct B3dSkelBuilder {
    frames: f32,
    fps: f32,
    bones: Vec<BoneNode>,
    vert_influences: Vec<Vec<(u8, f32)>>,
    root_mesh_ent: u32,
}

fn parse_b3d_node(
    scene: &mut SceneState,
    entity_id: u32,
    brush_handles: &[u32],
    buf: &[u8],
    parent_bone: Option<usize>,
    parent_bind_world: [f32; 16],
    skel: &mut B3dSkelBuilder,
) {
    let mut p = 0usize;
    let rd_u32 = |b: &[u8], o: &mut usize| -> u32 {
        if *o + 4 > b.len() {
            *o = b.len();
            return 0;
        }
        let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
        *o += 4;
        v
    };
    let rd_f32 = |b: &[u8], o: &mut usize| -> f32 { f32::from_bits(rd_u32(b, o)) };
    let name_start = p;
    while p < buf.len() && buf[p] != 0 {
        p += 1;
    }
    let node_name = String::from_utf8_lossy(&buf[name_start..p]).into_owned();
    if p < buf.len() {
        p += 1;
    }
    let pos = [rd_f32(buf, &mut p), rd_f32(buf, &mut p), rd_f32(buf, &mut p)];
    let raw_scale = [rd_f32(buf, &mut p), rd_f32(buf, &mut p), rd_f32(buf, &mut p)];
    let scale = if raw_scale[0].abs() > 1e-6 || raw_scale[1].abs() > 1e-6 || raw_scale[2].abs() > 1e-6 {
        raw_scale
    } else {
        [1.0, 1.0, 1.0]
    };
    let qw = rd_f32(buf, &mut p);
    let qx = rd_f32(buf, &mut p);
    let qy = rd_f32(buf, &mut p);
    let qz = rd_f32(buf, &mut p);
    let qlen = qw * qw + qx * qx + qy * qy + qz * qz;
    let rot = if qlen > 1e-6 {
        quat_norm([qw, qx, qy, qz])
    } else {
        QUAT_IDENTITY
    };
    if let Some(ent) = scene.entities.get_mut(&entity_id) {
        if !node_name.is_empty() {
            ent.name = node_name;
        }
        ent.pos = pos;
        ent.scale = scale;
        ent.rot = rot;
    }
    let bind_local = mat4_from_trs_quat(pos, rot, scale);
    let bind_world = mat4_mul(parent_bind_world, bind_local);
    let bone_idx = if skel.bones.len() < 255 {
        let idx = skel.bones.len();
        skel.bones.push(BoneNode {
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
            let mesh_brush_idx = rd_u32(buf, &mut mp) as i32;
            let mut verts: Vec<Vertex3D> = Vec::new();
            while mp + 8 <= end {
                let mtag = &buf[mp..mp + 4];
                let msz = u32::from_le_bytes(buf[mp + 4..mp + 8].try_into().unwrap()) as usize;
                let mend = (mp + 8 + msz).min(end);
                let mut sp = mp + 8;
                if mtag == b"VRTS" {
                    let flags = rd_u32(buf, &mut sp);
                    let tc_sets = rd_u32(buf, &mut sp) as usize;
                    let tc_size = rd_u32(buf, &mut sp) as usize;
                    while sp + 12 <= mend {
                        let px = rd_f32(buf, &mut sp);
                        let py = rd_f32(buf, &mut sp);
                        let pz = rd_f32(buf, &mut sp);
                        let normal = if (flags & 1) != 0 {
                            [rd_f32(buf, &mut sp), rd_f32(buf, &mut sp), rd_f32(buf, &mut sp)]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let color = if (flags & 2) != 0 {
                            [
                                rd_f32(buf, &mut sp),
                                rd_f32(buf, &mut sp),
                                rd_f32(buf, &mut sp),
                                rd_f32(buf, &mut sp),
                            ]
                        } else {
                            [1.0; 4]
                        };
                        let mut uv0 = [0.0f32; 2];
                        let mut uv1 = [0.0f32; 2];
                        for s_i in 0..tc_sets {
                            let mut tc = [0.0f32; 4];
                            for c in 0..tc_size.min(4) {
                                tc[c] = rd_f32(buf, &mut sp);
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
                    if skel.vert_influences.is_empty() && !verts.is_empty() {
                        skel.vert_influences = vec![Vec::new(); verts.len()];
                        skel.root_mesh_ent = entity_id;
                    }
                } else if mtag == b"TRIS" {
                    let b_idx = rd_u32(buf, &mut sp) as i32;
                    let eff_idx = if b_idx >= 0 { b_idx } else { mesh_brush_idx };
                    let brush = if eff_idx >= 0 && (eff_idx as usize) < brush_handles.len() {
                        brush_handles[eff_idx as usize]
                    } else {
                        0
                    };
                    let mut indices = Vec::new();
                    while sp + 12 <= mend {
                        let i0 = rd_u32(buf, &mut sp);
                        let i1 = rd_u32(buf, &mut sp);
                        let i2 = rd_u32(buf, &mut sp);
                        if (i0 as usize) < verts.len()
                            && (i1 as usize) < verts.len()
                            && (i2 as usize) < verts.len()
                        {
                            indices.extend_from_slice(&[i0, i1, i2]);
                        }
                    }
                    if !indices.is_empty() {
                        let mut surf_verts = verts.clone();
                        crate::runtime::rmesh::compute_surface_tangents_only(
                            &mut surf_verts,
                            &indices,
                        );
                        let bdata = scene.brushes.get(&brush).cloned();
                        if let Some(ref b) = bdata {
                            for &tid in &b.textures {
                                if tid != 0 {
                                    scene.retain_texture(tid);
                                }
                            }
                        }
                        if let Some(ent) = scene.entities.get_mut(&entity_id) {
                            ent.surfaces.push(Surface {
                                vertices: surf_verts,
                                indices,
                                skin_weights: Vec::new(),
                                brush,
                                brush_data: bdata,
                                gpu_mesh_id: None,
                                dirty: true,
                                local_aabb: None,
                                bvh: None,
                            });
                        }
                    }
                }
                mp = mend;
            }
        } else if tag == b"ANIM" {
            let mut ap = p + 8;
            if ap + 12 <= end {
                let _flags = rd_u32(buf, &mut ap);
                let frames = rd_u32(buf, &mut ap);
                let fps = rd_f32(buf, &mut ap);
                skel.frames = frames as f32;
                if fps > 0.0 {
                    skel.fps = fps;
                }
            }
        } else if tag == b"BONE" {
            if let Some(bi) = bone_idx {
                let mut bp = p + 8;
                while bp + 8 <= end {
                    let vid = rd_u32(buf, &mut bp) as usize;
                    let wt = rd_f32(buf, &mut bp);
                    if vid < skel.vert_influences.len() && wt > 1e-5 {
                        skel.vert_influences[vid].push((bi as u8, wt));
                    }
                }
            }
        } else if tag == b"KEYS" {
            if let Some(bi) = bone_idx {
                let mut kp = p + 8;
                if kp + 4 <= end {
                    let flags = rd_u32(buf, &mut kp);
                    let stride = 4
                        + if (flags & 1) != 0 { 12 } else { 0 }
                        + if (flags & 2) != 0 { 12 } else { 0 }
                        + if (flags & 4) != 0 { 16 } else { 0 };
                    if stride > 4 {
                        let bone = &mut skel.bones[bi];
                        while kp + stride <= end {
                            let frame = rd_u32(buf, &mut kp) as f32;
                            if (flags & 1) != 0 {
                                bone.pos_keys.push((
                                    frame,
                                    [rd_f32(buf, &mut kp), rd_f32(buf, &mut kp), rd_f32(buf, &mut kp)],
                                ));
                            }
                            if (flags & 2) != 0 {
                                bone.scale_keys.push((
                                    frame,
                                    [rd_f32(buf, &mut kp), rd_f32(buf, &mut kp), rd_f32(buf, &mut kp)],
                                ));
                            }
                            if (flags & 4) != 0 {
                                let r = quat_norm([
                                    rd_f32(buf, &mut kp),
                                    rd_f32(buf, &mut kp),
                                    rd_f32(buf, &mut kp),
                                    rd_f32(buf, &mut kp),
                                ]);
                                bone.rot_keys.push((frame, r));
                            }
                        }
                    }
                }
            }
        } else if tag == b"NODE" {
            let child_id = scene.alloc_entity(EntityKind::Mesh, entity_id);
            parse_b3d_node(
                scene,
                child_id,
                brush_handles,
                &buf[p + 8..end],
                bone_idx,
                bind_world,
                skel,
            );
        }
        p = end;
    }
}

// ---------------------------------------------------------------------------
// 4x4 Column-Major Matrix Math (Blitz3D Left-Handed: Y-up, +Z forward)
// ---------------------------------------------------------------------------
pub fn mat4_identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

pub fn mat4_mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut r = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            r[col * 4 + row] = sum;
        }
    }
    r
}

pub const QUAT_IDENTITY: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// Exact Blitz3D `geom.h` quaternion multiplication (note left-handed `q.v.cross(v)`!).
#[inline]
pub fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let (aw, ax, ay, az) = (a[0], a[1], a[2], a[3]);
    let (bw, bx, by, bz) = (b[0], b[1], b[2], b[3]);
    [
        aw * bw - (ax * bx + ay * by + az * bz),
        (by * az - bz * ay) + bx * aw + ax * bw,
        (bz * ax - bx * az) + by * aw + ay * bw,
        (bx * ay - by * ax) + bz * aw + az * bw,
    ]
}

#[inline]
pub fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
pub fn quat_norm(q: [f32; 4]) -> [f32; 4] {
    let l_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if l_sq < 1e-14 {
        QUAT_IDENTITY
    } else {
        let inv = 1.0 / l_sq.sqrt();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    }
}

/// Exact Blitz3D `geom.h` `rotationQuat(p, y, r) = yawQuat(y) * pitchQuat(p) * rollQuat(r)`.
pub fn quat_from_euler_deg(pitch_deg: f32, yaw_deg: f32, roll_deg: f32) -> [f32; 4] {
    let (sp, cp) = (-pitch_deg.to_radians() * 0.5).sin_cos();
    let (sy, cy) = (yaw_deg.to_radians() * 0.5).sin_cos();
    let (sr, cr) = (-roll_deg.to_radians() * 0.5).sin_cos();
    let qp = [cp, sp, 0.0, 0.0];
    let qy = [cy, 0.0, sy, 0.0];
    let qr = [cr, 0.0, 0.0, sr];
    quat_norm(quat_mul(quat_mul(qy, qp), qr))
}

/// Exact Blitz3D `geom.h` `Matrix(Quat)` returning columns `(i, j, k)`.
#[inline]
pub fn quat_to_mat3(q: [f32; 4]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    (
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    )
}

#[inline]
pub fn quat_rotate_vec(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let (i, j, k) = quat_to_mat3(q);
    [
        i[0] * v[0] + j[0] * v[1] + k[0] * v[2],
        i[1] * v[0] + j[1] * v[1] + k[1] * v[2],
        i[2] * v[0] + j[2] * v[1] + k[2] * v[2],
    ]
}

/// Exact Blitz3D `geom.h` `matrixQuat(Matrix)` from 3 basis column vectors `(i, j, k)`.
pub fn mat3_to_quat(_i: [f32; 3], mut j: [f32; 3], mut k: [f32; 3]) -> [f32; 4] {
    let kl = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt().max(1e-6);
    k = [k[0] / kl, k[1] / kl, k[2] / kl];
    // i = normalize(j.cross(k))
    let mut i = [
        j[1] * k[2] - j[2] * k[1],
        j[2] * k[0] - j[0] * k[2],
        j[0] * k[1] - j[1] * k[0],
    ];
    let il = (i[0] * i[0] + i[1] * i[1] + i[2] * i[2]).sqrt().max(1e-6);
    i = [i[0] / il, i[1] / il, i[2] / il];
    j = [
        k[1] * i[2] - k[2] * i[1],
        k[2] * i[0] - k[0] * i[2],
        k[0] * i[1] - k[1] * i[0],
    ];
    let t = i[0] + j[1] + k[2];
    let (w, x, y, z) = if t > 1e-6 {
        let s = (t + 1.0).sqrt() * 2.0;
        (s * 0.25, (k[1] - j[2]) / s, (i[2] - k[0]) / s, (j[0] - i[1]) / s)
    } else if i[0] > j[1] && i[0] > k[2] {
        let s = (i[0] - j[1] - k[2] + 1.0).sqrt() * 2.0;
        ((k[1] - j[2]) / s, s * 0.25, (j[0] + i[1]) / s, (i[2] + k[0]) / s)
    } else if j[1] > k[2] {
        let s = (j[1] - k[2] - i[0] + 1.0).sqrt() * 2.0;
        ((i[2] - k[0]) / s, (j[0] + i[1]) / s, s * 0.25, (k[1] + j[2]) / s)
    } else {
        let s = (k[2] - j[1] - i[0] + 1.0).sqrt() * 2.0;
        ((j[0] - i[1]) / s, (i[2] + k[0]) / s, (k[1] + j[2]) / s, s * 0.25)
    };
    quat_norm([w, x, y, z])
}

pub fn quat_pitch_deg(q: [f32; 4]) -> f32 {
    let (_, _, k) = quat_to_mat3(q);
    (-k[1]).atan2((k[0] * k[0] + k[2] * k[2]).sqrt()).to_degrees()
}

pub fn quat_yaw_deg(q: [f32; 4]) -> f32 {
    let (_, _, k) = quat_to_mat3(q);
    (-k[0]).atan2(k[2]).to_degrees()
}

pub fn quat_roll_deg(q: [f32; 4]) -> f32 {
    let (i, j, _) = quat_to_mat3(q);
    i[1].atan2(j[1]).to_degrees()
}

pub fn mat4_from_trs_quat(pos: [f32; 3], rot: [f32; 4], scale: [f32; 3]) -> [f32; 16] {
    let (i, j, k) = quat_to_mat3(rot);
    [
        i[0] * scale[0], i[1] * scale[0], i[2] * scale[0], 0.0,
        j[0] * scale[1], j[1] * scale[1], j[2] * scale[1], 0.0,
        k[0] * scale[2], k[1] * scale[2], k[2] * scale[2], 0.0,
        pos[0],          pos[1],          pos[2],          1.0,
    ]
}

pub fn transform_aabb(m: &[f32; 16], lmin: [f32; 3], lmax: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for xi in 0..2 {
        let x = if xi == 0 { lmin[0] } else { lmax[0] };
        for yi in 0..2 {
            let y = if yi == 0 { lmin[1] } else { lmax[1] };
            for zi in 0..2 {
                let z = if zi == 0 { lmin[2] } else { lmax[2] };
                let p = mat4_transform_point(m, [x, y, z]);
                for c in 0..3 {
                    if p[c] < bmin[c] {
                        bmin[c] = p[c];
                    }
                    if p[c] > bmax[c] {
                        bmax[c] = p[c];
                    }
                }
            }
        }
    }
    (bmin, bmax)
}
pub fn mat4_inverse_rigid(m: [f32; 16]) -> [f32; 16] {
    let r00 = m[0]; let r01 = m[4]; let r02 = m[8];
    let r10 = m[1]; let r11 = m[5]; let r12 = m[9];
    let r20 = m[2]; let r21 = m[6]; let r22 = m[10];
    let tx = m[12]; let ty = m[13]; let tz = m[14];
    let itx = -(r00 * tx + r10 * ty + r20 * tz);
    let ity = -(r01 * tx + r11 * ty + r21 * tz);
    let itz = -(r02 * tx + r12 * ty + r22 * tz);
    [
        r00, r01, r02, 0.0,
        r10, r11, r12, 0.0,
        r20, r21, r22, 0.0,
        itx, ity, itz, 1.0,
    ]
}

pub fn mat4_transform_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

pub fn mat4_transform_vec(m: &[f32; 16], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ]
}

/// General 4x4 column-major matrix inverse (for `invViewProj` in deferred PBR shading).
pub fn mat4_inverse(m: [f32; 16]) -> [f32; 16] {
    let mut inv = [0.0f32; 16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
        + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
        - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
        + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
        - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
        - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
        + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
        - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
        + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
        + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
        - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
        + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
        - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
        - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
        + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
        - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
        + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if det.abs() < 1e-12 {
        return mat4_identity();
    }
    let inv_det = 1.0 / det;
    for v in &mut inv {
        *v *= inv_det;
    }
    inv
}

fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    let d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    let d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2];
    let d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2];
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [
            b[0] + w * (c[0] - b[0]),
            b[1] + w * (c[1] - b[1]),
            b[2] + w * (c[2] - b[2]),
        ];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

fn ray_intersects_aabb(
    orig: [f32; 3],
    dir: [f32; 3],
    max_t: f32,
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for c in 0..3 {
        if dir[c].abs() < 1e-8 {
            if orig[c] < bmin[c] || orig[c] > bmax[c] {
                return false;
            }
        } else {
            let inv = 1.0 / dir[c];
            let mut t0 = (bmin[c] - orig[c]) * inv;
            let mut t1 = (bmax[c] - orig[c]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
fn ray_intersects_aabb_inv(
    orig: [f32; 3],
    inv_dir: [f32; 3],
    max_t: f32,
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for c in 0..3 {
        let inv = inv_dir[c];
        if !inv.is_finite() {
            if orig[c] < bmin[c] || orig[c] > bmax[c] {
                return false;
            }
        } else {
            let t0 = (bmin[c] - orig[c]) * inv;
            let t1 = (bmax[c] - orig[c]) * inv;
            let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            tmin = tmin.max(lo);
            tmax = tmax.min(hi);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

fn ray_triangle_hit(
    orig: [f32; 3],
    dir: [f32; 3],
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<(f32, [f32; 3])> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let h = [
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0],
    ];
    let a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = [orig[0] - v0[0], orig[1] - v0[1], orig[2] - v0[2]];
    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = [
        s[1] * e1[2] - s[2] * e1[1],
        s[2] * e1[0] - s[0] * e1[2],
        s[0] * e1[1] - s[1] * e1[0],
    ];
    let v = f * (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
    if t < 1e-5 {
        return None;
    }
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    Some((t, [n[0] / nl, n[1] / nl, n[2] / nl]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blitz3d_quat_and_global_reparenting_preserve_world_transform() {
        let mut s = SceneState::new(1280, 720);
        let room = s.alloc_entity(EntityKind::Mesh, 0);
        let room_scale = 8.0 / 2048.0;
        s.entities.get_mut(&room).unwrap().pos = [16.0, 250.0, 208.0];
        s.entities.get_mut(&room).unwrap().rot = quat_from_euler_deg(0.0, 90.0, 0.0);
        s.entities.get_mut(&room).unwrap().scale = [room_scale; 3];

        let prop = s.alloc_entity(EntityKind::Mesh, 0);
        let want_pos = [12.5, 251.25, 204.75];
        let want_rot = quat_from_euler_deg(15.0, -45.0, 5.0);
        s.entities.get_mut(&prop).unwrap().pos = want_pos;
        s.entities.get_mut(&prop).unwrap().rot = want_rot;
        s.entities.get_mut(&prop).unwrap().scale = [1.5, 1.5, 1.5];

        // Global reparent under rotated & 1/256-scaled room must preserve world pos/rot/scale!
        s.set_parent(prop, room, true);
        let got_pos = s.world_pos(prop);
        let got_scl = s.world_scale(prop);
        let got_rot = s.world_rot(prop);
        for c in 0..3 {
            assert!((got_pos[c] - want_pos[c]).abs() < 1e-3, "pos[{c}] {got_pos:?} vs {want_pos:?}");
            assert!((got_scl[c] - 1.5).abs() < 1e-3, "scl[{c}] {got_scl:?}");
        }
        assert!((quat_yaw_deg(got_rot) - quat_yaw_deg(want_rot)).abs() < 0.2);
        assert!((quat_pitch_deg(got_rot) - quat_pitch_deg(want_rot)).abs() < 0.2);
    }

    #[test]
    fn clear_world_preserves_2d_image_textures_and_line_pick_hits_floor() {
        let mut s = SceneState::new(1280, 720);
        s.textures.insert(
            1,
            TextureRes {
                name: "MenuBlack".into(),
                width: 64,
                height: 64,
                flags: 2,
                blend: 2,
                coords: 0,
                scale: [1.0, 1.0],
                pos: [0.0, 0.0],
                gpu_tex_id: None,
                heap_idx: 7,
                bc_format: BcFormat::Bc7,
                cube_heap_idx: 0,
                cpu_rgba: Vec::new(),
                refcount: 1,
                is_image_tex: true,
                drawable_rt: true,
            },
        );
        s.textures.insert(
            2,
            TextureRes {
                name: "wall.jpg".into(),
                width: 64,
                height: 64,
                flags: 1,
                blend: 2,
                coords: 0,
                scale: [1.0, 1.0],
                pos: [0.0, 0.0],
                gpu_tex_id: None,
                heap_idx: 8,
                bc_format: BcFormat::Bc1,
                cube_heap_idx: 0,
                cpu_rgba: Vec::new(),
                refcount: 1,
                is_image_tex: false,
                drawable_rt: true,
            },
        );
        s.env_cube_idx = 42;
        s.clear_world(None, true, true, true, true);
        assert!(s.textures.contains_key(&1), "2D image texture must survive ClearWorld");
        assert!(!s.textures.contains_key(&2), "3D texture must be cleared by ClearWorld");
        assert_eq!(s.env_cube_idx, 0, "ClearWorld must reset zone env_cube_idx");
        let floor = s.alloc_entity(EntityKind::Mesh, 0);
        s.set_entity_pick_mode(floor, 2, true);
        {
            let e = s.entities.get_mut(&floor).unwrap();
            e.surfaces.push(Surface {
                vertices: vec![
                    Vertex3D { pos: [-5.0, 2.0, -5.0], normal: [0.0, 1.0, 0.0], uv0: [0.0; 2], uv1: [0.0; 2], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
                    Vertex3D { pos: [ 5.0, 2.0, -5.0], normal: [0.0, 1.0, 0.0], uv0: [0.0; 2], uv1: [0.0; 2], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
                    Vertex3D { pos: [ 5.0, 2.0,  5.0], normal: [0.0, 1.0, 0.0], uv0: [0.0; 2], uv1: [0.0; 2], color: [1.0; 4], tangent: [1.0, 0.0, 0.0, 1.0] },
                ],
                indices: vec![0, 1, 2],
                skin_weights: Vec::new(),
                brush: 0,
                brush_data: None,
                gpu_mesh_id: None,
                dirty: true,
                local_aabb: None,
                bvh: None,
            });
        }
        let piv = s.alloc_entity(EntityKind::Pivot, 0);
        s.entities.get_mut(&piv).unwrap().pos = [1.0, 5.0, 0.0];
        s.entities.get_mut(&piv).unwrap().rot = quat_from_euler_deg(90.0, 0.0, 0.0);
        assert_eq!(s.entity_pick(piv, 10.0), floor);
        assert!((s.picked_pos[1] - 2.0).abs() < 1e-3, "picked_y={}", s.picked_pos[1]);
    }

    #[test]
    fn align_to_vector_matches_blitz3d_paper_desk_alignment() {
        let mut s = SceneState::new(1280, 720);
        let paper = s.alloc_entity(EntityKind::Pivot, 0);
        // UER _fupdateitems aligns axis 3 (+Z) to negated floor normal (0,-1,0), then turns -90 on X to lay flat
        s.align_to_vector(paper, 0.0, -1.0, 0.0, 3, 1.0);
        let rq = quat_from_euler_deg(-90.0, 0.0, 0.0);
        let e = s.entities.get_mut(&paper).unwrap();
        e.rot = quat_norm(quat_mul(e.rot, rq));
        let (_, up, _) = quat_to_mat3(s.world_rot(paper));
        assert!((up[1] - 1.0).abs() < 1e-3, "paper up normal should be (0,1,0), got {up:?}");
    }

    #[test]
    fn entity_visible_detects_wall_obscurer() {
        let mut s = SceneState::new(1280, 720);
        let a = s.alloc_entity(EntityKind::Pivot, 0);
        let b = s.alloc_entity(EntityKind::Pivot, 0);
        s.entities.get_mut(&a).unwrap().pos = [0.0, 1.0, 0.0];
        s.entities.get_mut(&b).unwrap().pos = [0.0, 1.0, 10.0];
        assert!(s.entity_visible(a, b), "unobstructed line of sight should be visible");

        let wall = s.create_cube(0);
        s.entities.get_mut(&wall).unwrap().pos = [0.0, 1.0, 5.0];
        s.set_entity_pick_mode(wall, 2, true);
        assert!(!s.entity_visible(a, b), "pickable obscurer wall should block line of sight");

        // Non-obscurer pickable mesh must NOT block EntityVisible
        s.set_entity_pick_mode(wall, 2, false);
        assert!(s.entity_visible(a, b), "non-obscurer mesh must not block EntityVisible");
    }

    #[test]
    fn moving_parent_pivot_updates_child_mesh_world_matrix() {
        let mut s = SceneState::new(1280, 720);
        let piv = s.alloc_entity(EntityKind::Pivot, 0);
        let child = s.create_cube(piv);
        // Cache child world matrix on frame 1
        let m1 = s.ensure_world_matrix(child);
        assert!((m1[12] - 0.0).abs() < 1e-5);
        // Move parent pivot twice without ever calling ensure_world_matrix on pivot directly
        s.entities.get_mut(&piv).unwrap().pos = [5.0, 0.0, 0.0];
        s.mark_transform_dirty(piv);
        let m2 = s.ensure_world_matrix(child);
        assert!((m2[12] - 5.0).abs() < 1e-5, "child must move with parent, got {}", m2[12]);
        s.entities.get_mut(&piv).unwrap().pos = [12.0, 3.0, -4.0];
        s.mark_transform_dirty(piv);
        let m3 = s.ensure_world_matrix(child);
        assert!((m3[12] - 12.0).abs() < 1e-5 && (m3[13] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn b3d_skeleton_loads_and_evaluates_guard_animation() {
        let home = std::env::var("HOME").unwrap_or_default();
        let game_dir = std::path::PathBuf::from(&home).join("dwarfsmnt");
        let guard_path = game_dir.join("GFX/NPCs/guard.b3d");
        if !guard_path.exists() {
            return;
        }
        let mut vk = VkRenderer::new(128, 128, true, false).expect("init headless vk");
        let mut s = SceneState::new(128, 128);
        let eid = s.load_mesh_file(&mut vk, &game_dir, "GFX/NPCs/guard.b3d", 0);
        let ent = s.entities.get(&eid).expect("guard entity");
        assert!(ent.anim_len >= 600.0, "expected 642 frames, got {}", ent.anim_len);
        let skel = ent.skeleton.as_ref().expect("guard skeleton parsed");
        assert!(skel.bones.len() >= 50, "expected >=50 bones, got {}", skel.bones.len());
        let has_weights = ent.surfaces.iter().any(|sf| {
            sf.skin_weights.len() == sf.vertices.len()
                && sf.skin_weights.iter().any(|w| w[1] != 0)
        });
        assert!(has_weights, "expected non-zero bone weights on guard surfaces");
        let mats = skel.eval_skin_matrices(50.0);
        assert_eq!(mats.len(), skel.bones.len());
        let moved = mats.iter().any(|m| {
            (m[12].abs() + m[13].abs() + m[14].abs()) > 0.05
                || (m[0] - 1.0).abs() > 0.05
        });
        assert!(moved, "expected animated bone transforms to depart from identity at frame 50");
    }

    #[test]
    fn extract_anim_seq_and_update_world_clamp_to_sequence_bounds() {
        let mut s = SceneState::new(128, 128);
        let eid = s.alloc_entity(EntityKind::Mesh, 0);
        {
            let e = s.entities.get_mut(&eid).unwrap();
            e.anim_len = 612.0;
            e.anim_seqs = vec![(0.0, 612.0), (100.0, 40.0), (300.0, 20.0)];
            // Simulate Animate(eid, 1 (loop), 2.0, 1)
            e.anim_seq = 1;
            e.anim_mode = 1;
            e.anim_speed = 2.0;
            e.anim_time = 0.0;
        }
        s.register_animated_entity(eid);
        // Advance 25 frames with elapsed=1.0 -> 50 % 40 = 10.0 (absolute frame 110.0, never drifting past 140!)
        for _ in 0..25 {
            s.update_world(1.0);
        }
        let e = &s.entities[&eid];
        assert!((e.anim_time - 10.0).abs() < 1e-4, "looped anim_time={}", e.anim_time);
        let abs_frame = e.anim_seqs[e.anim_seq as usize].0 + e.anim_time;
        assert!((abs_frame - 110.0).abs() < 1e-4, "abs_frame={abs_frame}");

        // Simulate one-shot Animate(eid, 3, 5.0, 2) with elapsed=0.5
        {
            let e = s.entities.get_mut(&eid).unwrap();
            e.anim_seq = 2;
            e.anim_mode = 3;
            e.anim_speed = 5.0;
            e.anim_time = 0.0;
        }
        s.register_animated_entity(eid);
        for _ in 0..20 {
            s.update_world(0.5);
        }
        let e = &s.entities[&eid];
        assert_eq!(e.anim_mode, 0, "one-shot must stop at end of sequence");
        assert!((e.anim_time - 20.0).abs() < 1e-4, "clamped at seq_len=20, got {}", e.anim_time);
    }

    #[test]
    fn entity_instance_tracks_template_refcount_and_clears_on_detach() {
        let mut s = SceneState::new(128, 128);
        let tmpl = s.create_cube(0);
        // Simulate `_fTXZDB8BD842`: hidden dummy pivot attached to template suppresses template at (0,0,0)
        let dummy = s.alloc_entity(EntityKind::Pivot, 0);
        s.set_entity_instance(dummy, tmpl);
        s.set_entity_hidden(dummy, true);
        assert_eq!(s.entities[&tmpl].instance_count, 1);
        assert!(s.mesh_ids.contains(&dummy));

        let inst = s.create_cube(0);
        s.set_entity_instance(inst, tmpl);
        assert_eq!(s.entities[&tmpl].instance_count, 2);

        // Detaching inst decrements template count; detaching dummy restores template to standalone (0)
        s.set_entity_instance(inst, 0);
        assert_eq!(s.entities[&tmpl].instance_count, 1);
        s.set_entity_instance(dummy, 0);
        assert_eq!(s.entities[&tmpl].instance_count, 0);
    }
}

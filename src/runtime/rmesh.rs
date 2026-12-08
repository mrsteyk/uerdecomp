//! Native SCP:CB `.rmesh` (`RoomMesh`, `RoomMesh2`, `*.HasTriggerBox`) binary parser.
//! Parses visible opaque/alpha surfaces, collision geometry, trigger boxes, and room entities
//! (lights, sound emitters, waypoints, screens, props).

use std::path::Path;

use crate::runtime::scene::{BrushRes, SceneState, Surface};
use crate::runtime::vk_renderer::{Vertex3D, VkRenderer};

#[derive(Debug, Clone)]
pub struct RMeshSurface {
    pub tex0: Option<(u8, String)>,
    pub tex1: Option<(u8, String)>,
    pub is_alpha: bool,
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct RMeshLight {
    pub pos: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub is_spot: bool,
    pub angles: [f32; 3],
    pub inner_cone: f32,
    pub outer_cone: f32,
}

#[derive(Debug, Clone)]
pub struct RMeshData {
    pub header: String,
    pub is_rmesh2: bool,
    pub has_trigger_box: bool,
    pub surfaces: Vec<RMeshSurface>,
    pub collision_tris: usize,
    pub lights: Vec<RMeshLight>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn u8(&mut self) -> Option<u8> {
        let v = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }

    fn i32(&mut self) -> Option<i32> {
        let s = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(i32::from_le_bytes(s.try_into().unwrap()))
    }

    fn f32(&mut self) -> Option<f32> {
        let s = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(f32::from_le_bytes(s.try_into().unwrap()))
    }

    fn bb_string(&mut self) -> Option<String> {
        let len = self.i32()? as usize;
        if len > 65536 {
            return None;
        }
        let s = self.buf.get(self.pos..self.pos + len)?;
        self.pos += len;
        Some(String::from_utf8_lossy(s).into_owned())
    }
}

pub fn parse_rmesh(bytes: &[u8]) -> Result<RMeshData, String> {
    let mut r = Reader::new(bytes);
    let header = r.bb_string().ok_or("rmesh missing header")?;
    let is_rmesh2 = header.starts_with("RoomMesh2");
    if !header.starts_with("RoomMesh") {
        return Err(format!("not an RMESH header: '{header}'"));
    }
    let has_trigger_box = header.contains("HasTriggerBox");

    let surf_count = r.i32().ok_or("rmesh missing surface count")?.max(0) as usize;
    let mut surfaces = Vec::with_capacity(surf_count.min(4096));

    for _ in 0..surf_count {
        let mut tex = [None, None];
        let mut is_alpha = false;
        for slot in &mut tex {
            let flag = r.u8().ok_or("rmesh eof tex flag")?;
            if flag != 0 {
                let name = r.bb_string().ok_or("rmesh eof tex name")?;
                if flag == 3 {
                    is_alpha = true;
                }
                *slot = Some((flag, name));
            }
        }
        let vcount = r.i32().ok_or("rmesh eof vcount")?.max(0) as usize;
        let mut vertices = Vec::with_capacity(vcount.min(100_000));
        for _ in 0..vcount {
            let x = r.f32().ok_or("rmesh eof vx")?;
            let y = r.f32().ok_or("rmesh eof vy")?;
            let z = r.f32().ok_or("rmesh eof vz")?;
            let u0 = r.f32().ok_or("rmesh eof u0")?;
            let v0 = r.f32().ok_or("rmesh eof v0")?;
            let u1 = r.f32().ok_or("rmesh eof u1")?;
            let v1 = r.f32().ok_or("rmesh eof v1")?;
            let cr = r.u8().ok_or("rmesh eof cr")? as f32 / 255.0;
            let cg = r.u8().ok_or("rmesh eof cg")? as f32 / 255.0;
            let cb = r.u8().ok_or("rmesh eof cb")? as f32 / 255.0;
            let normal = if is_rmesh2 {
                // Exact UER _floadrmesh (@0009771B): RoomMesh2 stores Z-up (nx, nz, ny) -> Y-up (nx, ny, nz).
                let nx = r.f32().ok_or("rmesh eof nx")?;
                let nz = r.f32().ok_or("rmesh eof nz")?;
                let ny = r.f32().ok_or("rmesh eof ny")?;
                [nx, ny, nz]
            } else {
                [0.0, 1.0, 0.0]
            };
            vertices.push(Vertex3D {
                pos: [x, y, z],
                normal,
                uv0: [u0, v0],
                uv1: [u1, v1],
                color: [cr, cg, cb, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        let tcount = r.i32().ok_or("rmesh eof tcount")?.max(0) as usize;
        let mut indices = Vec::with_capacity((tcount * 3).min(300_000));
        for _ in 0..tcount {
            let i0 = r.i32().ok_or("rmesh eof i0")? as u32;
            let i1 = r.i32().ok_or("rmesh eof i1")? as u32;
            let i2 = r.i32().ok_or("rmesh eof i2")? as u32;
            if (i0 as usize) < vertices.len()
                && (i1 as usize) < vertices.len()
                && (i2 as usize) < vertices.len()
            {
                indices.extend_from_slice(&[i0, i1, i2]);
            }
        }
        if is_rmesh2 {
            compute_surface_tangents_only(&mut vertices, &indices);
        } else {
            compute_surface_normals_and_tangents(&mut vertices, &indices);
        }
        surfaces.push(RMeshSurface {
            tex0: tex[0].take(),
            tex1: tex[1].take(),
            is_alpha,
            vertices,
            indices,
        });
    }

    // Invisible collision meshes
    let mut collision_tris = 0usize;
    if let Some(coll_count) = r.i32() {
        for _ in 0..coll_count.max(0) {
            let Some(vc) = r.i32() else { break };
            for _ in 0..vc.max(0) {
                let _ = (r.f32(), r.f32(), r.f32());
            }
            let Some(tc) = r.i32() else { break };
            collision_tris += tc.max(0) as usize;
            for _ in 0..tc.max(0) {
                let _ = (r.i32(), r.i32(), r.i32());
            }
        }
    }

    // Optional trigger boxes
    if has_trigger_box && let Some(tb_count) = r.i32() {
        for _ in 0..tb_count.max(0) {
            let Some(sub) = r.i32() else { break };
            for _ in 0..sub.max(0) {
                let Some(vc) = r.i32() else { break };
                for _ in 0..vc.max(0) {
                    let _ = (r.f32(), r.f32(), r.f32());
                }
                let Some(tc) = r.i32() else { break };
                for _ in 0..tc.max(0) {
                    let _ = (r.i32(), r.i32(), r.i32());
                }
            }
            let _ = r.bb_string(); // trigger name
        }
    }

    // Room entities (screen, waypoint, light, spotlight, soundemitter, playerstart, model, etc.)
    let mut lights = Vec::new();
    if let Some(ent_count) = r.i32() {
        for _ in 0..ent_count.max(0) {
            let Some(kind) = r.bb_string() else { break };
            match kind.as_str() {
                "screen" => {
                    let _ = (r.f32(), r.f32(), r.f32(), r.bb_string());
                }
                "save_screen" => {
                    let _ = (
                        r.f32(), r.f32(), r.f32(), r.bb_string(),
                        r.f32(), r.f32(), r.f32(),
                        r.f32(), r.f32(), r.f32(),
                        r.bb_string(),
                    );
                }
                "waypoint" => {
                    let _ = (r.f32(), r.f32(), r.f32());
                }
                "light" => {
                    if let (Some(x), Some(y), Some(z), Some(range), Some(col_s), Some(intensity)) =
                        (r.f32(), r.f32(), r.f32(), r.f32(), r.bb_string(), r.f32())
                    {
                        if is_rmesh2 {
                            let _ = (r.u8(), r.f32(), r.u8(), r.f32());
                            for _ in 0..31 {
                                let _ = r.f32();
                            }
                        }
                        let rgb = parse_rgb_str(&col_s);
                        lights.push(RMeshLight {
                            pos: [x, y, z],
                            range,
                            color: rgb,
                            intensity,
                            is_spot: false,
                            angles: [0.0; 3],
                            inner_cone: 45.0,
                            outer_cone: 90.0,
                        });
                    }
                }
                "spotlight" => {
                    if let (Some(x), Some(y), Some(z), Some(range), Some(col_s), Some(intensity)) =
                        (r.f32(), r.f32(), r.f32(), r.f32(), r.bb_string(), r.f32())
                    {
                        let (angles, inner_cone, outer_cone) = if is_rmesh2 {
                            let _ = (r.u8(), r.f32(), r.u8());
                            let yaw = r.f32().unwrap_or(0.0);
                            let pitch = r.f32().unwrap_or(0.0);
                            let outer = r.f32().unwrap_or(90.0);
                            let inner = r.f32().unwrap_or(45.0);
                            for _ in 0..31 {
                                let _ = r.f32();
                            }
                            ([pitch, yaw, 0.0], inner, outer)
                        } else {
                            let ang_s = r.bb_string().unwrap_or_default();
                            let inner = r.f32().unwrap_or(45.0);
                            let outer = r.f32().unwrap_or(90.0);
                            (parse_vec3_str(&ang_s), inner, outer)
                        };
                        let rgb = parse_rgb_str(&col_s);
                        lights.push(RMeshLight {
                            pos: [x, y, z],
                            range,
                            color: rgb,
                            intensity,
                            is_spot: true,
                            angles,
                            inner_cone,
                            outer_cone,
                        });
                    }
                }
                "soundemitter" => {
                    let _ = (r.f32(), r.f32(), r.f32(), r.i32(), r.f32());
                }
                "mesh" => {
                    let _ = (
                        r.f32(), r.f32(), r.f32(), r.bb_string(),
                        r.f32(), r.f32(), r.f32(),
                        r.f32(), r.f32(), r.f32(),
                        r.u8(), r.i32(), r.bb_string(),
                    );
                }
                "playerstart" => {
                    let _ = (r.f32(), r.f32(), r.f32(), r.bb_string());
                }
                "model" => {
                    let _ = (
                        r.f32(), r.f32(), r.f32(), r.bb_string(),
                        r.f32(), r.f32(), r.f32(),
                        r.f32(), r.f32(), r.f32(),
                    );
                }
                _ => break,
            }
        }
    }

    Ok(RMeshData {
        header,
        is_rmesh2,
        has_trigger_box,
        surfaces,
        collision_tris,
        lights,
    })
}

fn parse_rgb_str(s: &str) -> [f32; 3] {
    let v = parse_vec3_str(s);
    [v[0] / 255.0, v[1] / 255.0, v[2] / 255.0]
}

fn parse_vec3_str(s: &str) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for (i, tok) in s.split_whitespace().take(3).enumerate() {
        out[i] = tok.parse().unwrap_or(0.0);
    }
    out
}

pub fn compute_surface_normals_and_tangents(verts: &mut [Vertex3D], indices: &[u32]) {
    let mut acc_n = vec![[0.0f32; 3]; verts.len()];
    let mut acc_t = vec![[0.0f32; 3]; verts.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (verts[i0].pos, verts[i1].pos, verts[i2].pos);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let du1 = verts[i1].uv0[0] - verts[i0].uv0[0];
        let dv1 = verts[i1].uv0[1] - verts[i0].uv0[1];
        let du2 = verts[i2].uv0[0] - verts[i0].uv0[0];
        let dv2 = verts[i2].uv0[1] - verts[i0].uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        let t = if det.abs() > 1e-6 {
            let inv = 1.0 / det;
            [
                inv * (dv2 * e1[0] - dv1 * e2[0]),
                inv * (dv2 * e1[1] - dv1 * e2[1]),
                inv * (dv2 * e1[2] - dv1 * e2[2]),
            ]
        } else {
            [1.0, 0.0, 0.0]
        };
        for &idx in &[i0, i1, i2] {
            for c in 0..3 {
                acc_n[idx][c] += n[c];
                acc_t[idx][c] += t[c];
            }
        }
    }
    for (i, v) in verts.iter_mut().enumerate() {
        let n = acc_n[i];
        let nl_sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if nl_sq > 1e-12 {
            let inv = 1.0 / nl_sq.sqrt();
            v.normal = [n[0] * inv, n[1] * inv, n[2] * inv];
        }
        let t = acc_t[i];
        let tl_sq = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        if tl_sq > 1e-12 {
            let inv = 1.0 / tl_sq.sqrt();
            v.tangent = [t[0] * inv, t[1] * inv, t[2] * inv, 1.0];
        }
    }
}

pub fn compute_surface_tangents_only(verts: &mut [Vertex3D], indices: &[u32]) {
    let mut acc_t = vec![[0.0f32; 3]; verts.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (verts[i0].pos, verts[i1].pos, verts[i2].pos);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let du1 = verts[i1].uv0[0] - verts[i0].uv0[0];
        let dv1 = verts[i1].uv0[1] - verts[i0].uv0[1];
        let du2 = verts[i2].uv0[0] - verts[i0].uv0[0];
        let dv2 = verts[i2].uv0[1] - verts[i0].uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        let t = if det.abs() > 1e-6 {
            let inv = 1.0 / det;
            [
                inv * (dv2 * e1[0] - dv1 * e2[0]),
                inv * (dv2 * e1[1] - dv1 * e2[1]),
                inv * (dv2 * e1[2] - dv1 * e2[2]),
            ]
        } else {
            [1.0, 0.0, 0.0]
        };
        for &idx in &[i0, i1, i2] {
            for c in 0..3 {
                acc_t[idx][c] += t[c];
            }
        }
    }
    for (i, v) in verts.iter_mut().enumerate() {
        let t = acc_t[i];
        let tl_sq = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        if tl_sq > 1e-12 {
            let inv = 1.0 / tl_sq.sqrt();
            v.tangent = [t[0] * inv, t[1] * inv, t[2] * inv, 1.0];
        }
    }
}

/// Loads a `.rmesh` file directly into an existing entity in `SceneState` (including BC1/BC5/BC7 textures).
pub fn load_rmesh_into_entity(
    scene: &mut SceneState,
    vk: &mut VkRenderer,
    game_dir: &Path,
    file_path: &Path,
    entity_id: u32,
    bytes: &[u8],
) -> Result<RMeshData, String> {
    let data = parse_rmesh(bytes)?;
    let dir = file_path.parent().unwrap_or(game_dir);

    for rs in &data.surfaces {
        let mut brush = BrushRes::default();
        // Prefer tex1 (diffuse) over tex0 (lightmap) in slot 0
        let diff_name = rs
            .tex1
            .as_ref()
            .map(|(_, s)| s.as_str())
            .or_else(|| rs.tex0.as_ref().map(|(_, s)| s.as_str()));
        if let Some(tname) = diff_name {
            let full = dir.join(tname);
            let rel = full
                .strip_prefix(game_dir)
                .map(|r| r.to_string_lossy().into_owned())
                .unwrap_or_else(|_| tname.to_owned());
            brush.textures[0] = scene.load_texture_file(vk, game_dir, &rel, if rs.is_alpha { 3 } else { 1 });
        }
        if let Some(ent) = scene.entities.get_mut(&entity_id) {
            ent.surfaces.push(Surface {
                vertices: rs.vertices.clone(),
                indices: rs.indices.clone(),
                skin_weights: Vec::new(),
                brush: 0,
                brush_data: Some(brush),
                gpu_mesh_id: None,
                dirty: true,
                local_aabb: None,
                bvh: None,
            });
        }
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_uer_rmesh2_file() {
        let home = std::env::var("HOME").unwrap_or_default();
        let sample = Path::new(&home)
            .join("dwarfsmnt/GFX/Map/Room Parts/cont1_173_intro_player_cell.rmesh");
        if !sample.exists() {
            return;
        }
        let bytes = std::fs::read(&sample).expect("read sample rmesh");
        let parsed = parse_rmesh(&bytes).expect("parse RoomMesh2");
        assert!(parsed.is_rmesh2);
        assert!(!parsed.surfaces.is_empty(), "expected non-empty surfaces");
        let total_verts: usize = parsed.surfaces.iter().map(|s| s.vertices.len()).sum();
        let total_tris: usize = parsed.surfaces.iter().map(|s| s.indices.len() / 3).sum();
        assert!(total_verts > 50 && total_tris > 20);
        // Also verify all RoomMesh2 files in Room Parts parse cleanly!
        let mut count = 0usize;
        let mut total_lights = 0usize;
        if let Ok(rd) = std::fs::read_dir(sample.parent().unwrap()) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("rmesh") {
                    let b = std::fs::read(&p).expect("read rmesh");
                    let d = parse_rmesh(&b).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                    assert!(!d.surfaces.is_empty());
                    total_lights += d.lights.len();
                    count += 1;
                }
            }
        }
        assert!(count >= 10 && total_lights > 0, "parsed {count} rmesh files, {total_lights} lights");
    }
}

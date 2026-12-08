//! Flat array Bounding Volume Hierarchy (BVH) per `Surface` for $O(\log T)$
//! local-space ray casting (`LinePick`/`EntityPick`) and ellipsoid AABB collision (`UpdateWorld`).

use crate::runtime::vk_renderer::Vertex3D;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BvhNode {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    /// Leaf (`tri_count > 0`): slice `tri_indices[first..first + tri_count]`.
    /// Internal (`tri_count == 0`): left child = `first`, right child = `first + 1`.
    pub first: u32,
    pub tri_count: u32,
}

#[derive(Debug, Clone)]
pub struct SurfaceBvh {
    pub nodes: Vec<BvhNode>,
    /// Triangle start offsets into `surface.indices` (each entry is `tri_idx * 3`).
    pub tri_offsets: Vec<u32>,
}

struct TriBounds {
    tri_off: u32,
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
}

impl SurfaceBvh {
    pub fn build(verts: &[Vertex3D], indices: &[u32]) -> Self {
        let num_tris = indices.len() / 3;
        let mut tris = Vec::with_capacity(num_tris);
        for t in 0..num_tris {
            let off = t * 3;
            let (i0, i1, i2) = (
                indices[off] as usize,
                indices[off + 1] as usize,
                indices[off + 2] as usize,
            );
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                continue;
            }
            let (p0, p1, p2) = (verts[i0].pos, verts[i1].pos, verts[i2].pos);
            let bmin = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            ];
            let bmax = [
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            let centroid = [
                (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
            ];
            tris.push(TriBounds {
                tri_off: off as u32,
                bmin,
                bmax,
                centroid,
            });
        }

        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tri_offsets: Vec::new(),
            };
        }

        let mut nodes = Vec::with_capacity(tris.len().min(65536) * 2);
        let mut tri_offsets = Vec::with_capacity(tris.len());
        nodes.push(BvhNode {
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            first: 0,
            tri_count: 0,
        });
        build_recursive(0, &mut tris, &mut nodes, &mut tri_offsets);
        Self { nodes, tri_offsets }
    }

    #[inline]
    pub fn root_aabb(&self) -> Option<([f32; 3], [f32; 3])> {
        self.nodes.first().map(|n| (n.bmin, n.bmax))
    }

    /// Iterative local-space Möller–Trumbore ray cast against this surface's BVH.
    /// `dir` need not be unit length, though `t` is measured in units of `dir`.
    pub fn ray_cast(
        &self,
        orig: [f32; 3],
        dir: [f32; 3],
        max_t: f32,
        verts: &[Vertex3D],
        indices: &[u32],
    ) -> Option<(f32, [f32; 3])> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = [
            if dir[0].abs() > 1e-12 { 1.0 / dir[0] } else { f32::INFINITY },
            if dir[1].abs() > 1e-12 { 1.0 / dir[1] } else { f32::INFINITY },
            if dir[2].abs() > 1e-12 { 1.0 / dir[2] } else { f32::INFINITY },
        ];
        if ray_aabb_t(orig, inv_dir, max_t, self.nodes[0].bmin, self.nodes[0].bmax).is_none() {
            return None;
        }

        let mut best_t = max_t;
        let mut best_norm = [0.0f32, 1.0, 0.0];
        let mut hit = false;

        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node.tri_count > 0 {
                let start = node.first as usize;
                let end = start + node.tri_count as usize;
                for &off in &self.tri_offsets[start..end] {
                    let o = off as usize;
                    let p0 = verts[indices[o] as usize].pos;
                    let p1 = verts[indices[o + 1] as usize].pos;
                    let p2 = verts[indices[o + 2] as usize].pos;
                    if let Some((t, n)) = ray_tri_local(orig, dir, p0, p1, p2)
                        && t >= 0.0
                        && t < best_t
                    {
                        best_t = t;
                        best_norm = n;
                        hit = true;
                    }
                }
            } else {
                let l_idx = node.first;
                let r_idx = node.first + 1;
                let lt = ray_aabb_t(
                    orig,
                    inv_dir,
                    best_t,
                    self.nodes[l_idx as usize].bmin,
                    self.nodes[l_idx as usize].bmax,
                );
                let rt = ray_aabb_t(
                    orig,
                    inv_dir,
                    best_t,
                    self.nodes[r_idx as usize].bmin,
                    self.nodes[r_idx as usize].bmax,
                );
                match (lt, rt) {
                    (Some(tl), Some(tr)) => {
                        if sp + 2 <= stack.len() {
                            // Push farther child first so nearer child is popped first
                            if tl < tr {
                                stack[sp] = r_idx;
                                stack[sp + 1] = l_idx;
                            } else {
                                stack[sp] = l_idx;
                                stack[sp + 1] = r_idx;
                            }
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = l_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = r_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        if hit { Some((best_t, best_norm)) } else { None }
    }

    /// Collects all triangle start offsets (`tri_idx * 3`) overlapping the local-space AABB `[qmin, qmax]`.
    pub fn query_aabb(&self, qmin: [f32; 3], qmax: [f32; 3], out: &mut Vec<u32>) {
        if self.nodes.is_empty() || !aabb_overlap(qmin, qmax, self.nodes[0].bmin, self.nodes[0].bmax)
        {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node.tri_count > 0 {
                let start = node.first as usize;
                let end = start + node.tri_count as usize;
                out.extend_from_slice(&self.tri_offsets[start..end]);
            } else {
                let l_idx = node.first;
                let r_idx = node.first + 1;
                if aabb_overlap(qmin, qmax, self.nodes[l_idx as usize].bmin, self.nodes[l_idx as usize].bmax)
                    && sp < stack.len()
                {
                    stack[sp] = l_idx;
                    sp += 1;
                }
                if aabb_overlap(qmin, qmax, self.nodes[r_idx as usize].bmin, self.nodes[r_idx as usize].bmax)
                    && sp < stack.len()
                {
                    stack[sp] = r_idx;
                    sp += 1;
                }
            }
        }
    }
}

fn build_recursive(
    node_idx: usize,
    tris: &mut [TriBounds],
    nodes: &mut Vec<BvhNode>,
    tri_offsets: &mut Vec<u32>,
) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for t in tris.iter() {
        for c in 0..3 {
            bmin[c] = bmin[c].min(t.bmin[c]);
            bmax[c] = bmax[c].max(t.bmax[c]);
            cmin[c] = cmin[c].min(t.centroid[c]);
            cmax[c] = cmax[c].max(t.centroid[c]);
        }
    }
    nodes[node_idx].bmin = bmin;
    nodes[node_idx].bmax = bmax;

    if tris.len() <= 4 {
        let first = tri_offsets.len() as u32;
        for t in tris.iter() {
            tri_offsets.push(t.tri_off);
        }
        nodes[node_idx].first = first;
        nodes[node_idx].tri_count = tris.len() as u32;
        return;
    }

    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    let mid_val = 0.5 * (cmin[axis] + cmax[axis]);
    let mut split = 0usize;
    if ext[axis] > 1e-6 {
        let mut i = 0usize;
        let mut j = tris.len();
        while i < j {
            if tris[i].centroid[axis] < mid_val {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
            }
        }
        split = i;
    }
    if split == 0 || split == tris.len() {
        split = tris.len() / 2;
    }

    let left_idx = nodes.len();
    nodes.push(BvhNode {
        bmin: [0.0; 3],
        bmax: [0.0; 3],
        first: 0,
        tri_count: 0,
    });
    nodes.push(BvhNode {
        bmin: [0.0; 3],
        bmax: [0.0; 3],
        first: 0,
        tri_count: 0,
    });
    nodes[node_idx].first = left_idx as u32;
    nodes[node_idx].tri_count = 0;

    let (left_tris, right_tris) = tris.split_at_mut(split);
    build_recursive(left_idx, left_tris, nodes, tri_offsets);
    build_recursive(left_idx + 1, right_tris, nodes, tri_offsets);
}

#[inline]
fn aabb_overlap(amin: [f32; 3], amax: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> bool {
    amin[0] <= bmax[0]
        && amax[0] >= bmin[0]
        && amin[1] <= bmax[1]
        && amax[1] >= bmin[1]
        && amin[2] <= bmax[2]
        && amax[2] >= bmin[2]
}

#[inline]
fn ray_aabb_t(
    orig: [f32; 3],
    inv_dir: [f32; 3],
    max_t: f32,
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for c in 0..3 {
        if inv_dir[c].is_infinite() {
            if orig[c] < bmin[c] || orig[c] > bmax[c] {
                return None;
            }
        } else {
            let t0 = (bmin[c] - orig[c]) * inv_dir[c];
            let t1 = (bmax[c] - orig[c]) * inv_dir[c];
            let (lo, hi) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
            tmin = tmin.max(lo);
            tmax = tmax.min(hi);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
}

#[inline]
fn ray_tri_local(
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
    let mut n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    if n[0] * dir[0] + n[1] * dir[1] + n[2] * dir[2] > 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    Some((t, [n[0] / nl, n[1] / nl, n[2] / nl]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_raycast_and_aabb_query_on_grid_mesh() {
        // 16x16 grid = 512 triangles on y = 0
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let n = 16usize;
        for z in 0..=n {
            for x in 0..=n {
                verts.push(Vertex3D {
                    pos: [x as f32, 0.0, z as f32],
                    normal: [0.0, 1.0, 0.0],
                    uv0: [0.0; 2],
                    uv1: [0.0; 2],
                    color: [1.0; 4],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                });
            }
        }
        let stride = (n + 1) as u32;
        for z in 0..n as u32 {
            for x in 0..n as u32 {
                let a = z * stride + x;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let bvh = SurfaceBvh::build(&verts, &indices);
        assert!(bvh.nodes.len() > 10);
        let hit = bvh
            .ray_cast([7.25, 4.0, 11.75], [0.0, -1.0, 0.0], 10.0, &verts, &indices)
            .expect("should hit grid");
        assert!((hit.0 - 4.0).abs() < 1e-4, "t={}", hit.0);

        // Local AABB query around (7.5, 0, 11.5) should return only a small handful of triangles, not all 512
        let mut cands = Vec::new();
        bvh.query_aabb([7.1, -0.5, 11.1], [7.9, 0.5, 11.9], &mut cands);
        assert!(!cands.is_empty() && cands.len() < 32, "cands={}", cands.len());
    }
}

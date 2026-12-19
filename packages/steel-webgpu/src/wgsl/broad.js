import { HEADER, MATH, BODY } from './common.js';

export function shapesWGSL(C) {
  return HEADER(C, ['statF', 'statU', 'poses']) + BODY + /* wgsl */ `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= NS) { return; }
  let o = SF_SHAPE + s * 7u;
  let body = i32(statF[o].x);
  let hull = u32(statF[o].y);
  var bp = vec3f(0.0); var bq = vec4f(0.0, 0.0, 0.0, 1.0);
  if (body >= 0) {
    let c = poses[P_BODY + u32(body) * 2u].xyz;
    bq = poses[P_BODY + u32(body) * 2u + 1u];
    bp = c - qrot(bq, body_com_local(body));
  }
  let sp = bp + qrot(bq, statF[o + 1u].xyz);
  let sq = normalize(qmul(bq, statF[o + 2u]));
  poses[P_SHAPE + s * 2u] = vec4f(sp, 0.0);
  poses[P_SHAPE + s * 2u + 1u] = sq;
  if (statF[o + 3u].x == 4.0) {  // planes are unbounded
    poses[P_AABB + s * 2u] = vec4f(vec3f(-1e6), 0.0);
    poses[P_AABB + s * 2u + 1u] = vec4f(vec3f(1e6), 0.0);
    return;
  }
  let hc = statF[SF_HAABB + hull * 2u].xyz;
  let hh = statF[SF_HAABB + hull * 2u + 1u].xyz;
  let m = qmat(sq);
  let c = sp + m * hc;
  let e = abs(m[0]) * hh.x + abs(m[1]) * hh.y + abs(m[2]) * hh.z + vec3f(statF[o].w);
  poses[P_AABB + s * 2u] = vec4f(c - e, 0.0);
  poses[P_AABB + s * 2u + 1u] = vec4f(c + e, 0.0);
}
`;
}

// ---------------------------------------------------------------------------
// All-pairs broadphase (small shape counts).
export function broadWGSL(C) {
  return HEADER(C, ['statF', 'statU', 'poses', 'counters', 'pairs']) + BODY + /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let j = gid.y;
  if (i >= NS || j >= NS || i >= j) { return; }
  let bi = i32(statF[SF_SHAPE + i * 7u].x);
  let bj = i32(statF[SF_SHAPE + j * 7u].x);
  if (bi == bj) { return; }
  if (bi < 0 && bj < 0) { return; }
  // Bodies that no contact can move: static, immovable links and kinematic bodies.
  let fi = bi < 0 || body_kind(bi) == 3u || (body_flags(bi) & 1u) != 0u;
  let fj = bj < 0 || body_kind(bj) == 3u || (body_flags(bj) & 1u) != 0u;
  if (fi && fj) { return; }
  let k = i * NS + j;
  if ((statU[SU_FILTER + (k >> 5u)] & (1u << (k & 31u))) != 0u) { return; }
  let lo_i = poses[P_AABB + i * 2u].xyz; let hi_i = poses[P_AABB + i * 2u + 1u].xyz;
  let lo_j = poses[P_AABB + j * 2u].xyz; let hi_j = poses[P_AABB + j * 2u + 1u].xyz;
  if (any(lo_i > hi_j) || any(lo_j > hi_i)) { return; }
  let slot = atomicAdd(&counters[0], 1u);
  if (slot < MAXP) { pairs[slot] = vec2u(i, j); }
}
`;
}

// ---------------------------------------------------------------------------
// Convex hull narrowphase: SAT over face normals (plus edge pairs for small hulls),
// reference-face clipping, reduction to four points.

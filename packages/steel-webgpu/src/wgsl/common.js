// WGSL sources for the Steel colored-propagation port.

// Bodies use COM twists (v, w) in world frame; impulses are (force, torque about COM).

export const BUFFERS = {
  statF: 'array<vec4f>',
  statU: 'array<u32>',
  poses: 'array<vec4f>',
  vel: 'array<vec4f>',
  counters: 'array<atomic<u32>>',
  pairs: 'array<vec2u>',
  contacts: 'array<vec4f>',
  sched: 'array<atomic<u32>>',
  rows: 'array<vec4f>',
  warm: 'array<atomic<u32>>',
  art: 'array<f32>',
  stats: 'array<atomic<u32>>',
  indirect: 'array<u32>',
  scratch: 'array<vec4u>',
  craw: 'array<vec4f>',
  pinchU: 'array<u32>',
  pinchF: 'array<f32>',
};
export const BUFFER_NAMES = Object.keys(BUFFERS);

function decls(uses) {
  let s = '';
  for (const name of uses) {
    const i = BUFFER_NAMES.indexOf(name);
    const ro = name === 'statF' || name === 'statU';
    s += `@group(0) @binding(${i}) var<storage, ${ro ? 'read' : 'read_write'}> ${name}: ${BUFFERS[name]};\n`;
  }
  return s;
}

export const PARAMS = /* wgsl */ `
struct Params {
  dt: f32, substep: u32, parity: u32, iterations: u32,
  phase: f32, frame_dt: f32, beta: f32, max_depen: f32,
  gravity: vec4f,
  pad0: f32, warm_scale: f32, path_frames: u32, driven: u32,
  integral_count: u32, pad1: u32, pad2: u32, pad3: u32,
  pick_local: vec4f,   // grab point in the body's COM frame, w = body index
  pick_target: vec4f,  // world target, w = 1 while dragging
  amort: vec4u,        // x = prep_flags (bit0 reschedule, bit1 refresh_mass, bit2 prep_first, bit4 prep_frozen, bit5 last substep before a detection), y = prep_block_len, z = col_interval, w = 0
};
@group(1) @binding(0) var<uniform> P: Params;
`;

export const MATH = /* wgsl */ `
fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let u = q.xyz; let s = q.w;
  return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}
fn qinvrot(q: vec4f, v: vec3f) -> vec3f { return qrot(vec4f(-q.xyz, q.w), v); }
fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
fn qconj(q: vec4f) -> vec4f { return vec4f(-q.xyz, q.w); }
fn qaxis(axis: vec3f, angle: f32) -> vec4f { return vec4f(axis * sin(0.5 * angle), cos(0.5 * angle)); }
fn qmat(q: vec4f) -> mat3x3f {
  return mat3x3f(qrot(q, vec3f(1.0, 0.0, 0.0)), qrot(q, vec3f(0.0, 1.0, 0.0)), qrot(q, vec3f(0.0, 0.0, 1.0)));
}
fn hash_u32(x0: u32) -> u32 {
  var x = x0;
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
  return x;
}
`;

// Body data helpers (statF body block: 8 vec4 per body).
export const BODY = /* wgsl */ `
fn body_inv_mass(b: i32) -> f32 { return statF[SF_BODY + u32(b) * 8u].x; }
fn body_kind(b: i32) -> u32 { return u32(statF[SF_BODY + u32(b) * 8u].y); }
fn body_art(b: i32) -> i32 { return i32(statF[SF_BODY + u32(b) * 8u].z); }
fn body_link(b: i32) -> i32 { return i32(statF[SF_BODY + u32(b) * 8u].w); }
fn body_com_local(b: i32) -> vec3f { return statF[SF_BODY + u32(b) * 8u + 1u].xyz; }
fn same_art(a: i32, b: i32) -> bool {
  return a >= 0 && b >= 0 && body_kind(a) == 2u && body_kind(b) == 2u && body_art(a) == body_art(b);
}
fn body_mass(b: i32) -> f32 { return statF[SF_BODY + u32(b) * 8u + 1u].w; }
// angular damping, max linear velocity, max angular velocity, max depenetration velocity (<0 unbounded)
fn body_limits(b: i32) -> vec4f {
  let o = SF_BODY + u32(b) * 8u;
  return vec4f(statF[o + 3u].w, statF[o + 4u].w, statF[o + 5u].w, statF[o + 6u].w);
}
fn depen_cap(a: i32, b: i32) -> f32 {
  var m = 1e20;
  if (a >= 0) { let l = body_limits(a).w; if (l > 0.0) { m = min(m, l); } }
  if (b >= 0) { let l = body_limits(b).w; if (l > 0.0) { m = min(m, l); } }
  return m;
}
fn body_flags(b: i32) -> u32 { if (b < 0) { return 0u; } return u32(statF[SF_BODY + u32(b) * 8u + 7u].w); }
fn body_inactive(b: i32) -> bool { return b >= 0 && (body_flags(b) & 8u) != 0u; }
fn body_radius(b: i32) -> f32 { if (b < 0) { return 1e30; } return statF[SF_BODY + u32(b) * 8u + 2u].w; }
// Friction-anchor table after the contact warm table: keys [2 * AH], then AVN values per slot
// (pair key, anchor index, anchor, displacement, tangent impulse and normal in body-a frame).
const AK: u32 = 10u * WH;
const AV: u32 = 10u * WH + 2u * AH;
const AVN: u32 = 14u;
fn anchor_hash(pair: u32, k: u32) -> u32 { return max(hash_u32(pair * 2u + k), 1u); }
fn body_inertia(b: i32) -> mat3x3f {
  let o = SF_BODY + u32(b) * 8u;
  return transpose(mat3x3f(statF[o + 2u].xyz, statF[o + 3u].xyz, statF[o + 4u].xyz));
}
fn body_inv_inertia(b: i32) -> mat3x3f {
  let o = SF_BODY + u32(b) * 8u;
  return transpose(mat3x3f(statF[o + 5u].xyz, statF[o + 6u].xyz, statF[o + 7u].xyz));
}
`;

export const HEADER = (C, uses) => {
  let s = '';
  // F_-prefixed constants are floats, the rest u32.
  for (const [k, v] of Object.entries(C)) s += k.startsWith('F_') ? `const ${k}: f32 = ${Number(v).toExponential()};\n` : `const ${k}: u32 = ${v}u;\n`;
  return s + PARAMS + decls(uses) + MATH;
};

// ---------------------------------------------------------------------------
// Shape world poses and AABBs.

import { HEADER } from './common.js';

export function csortWGSL(C) {
  return (
    HEADER(C, ['counters', 'contacts', 'scratch', 'craw']) +
    /* wgsl */ `
const SB: u32 = CSB;
const SMALL: u32 = 512u;
const MERGE_THREADS: u32 = 2048u;
var<workgroup> sk: array<vec4u, CSB>;
var<workgroup> wn: vec2u;
fn ckey(c: u32) -> vec4u {
  let p = craw[c * 5u]; let m = craw[c * 5u + 2u];
  let pair = u32(i32(m.x) + 1) | (u32(i32(m.y) + 1) << 16u);
  let feat = u32(m.z) | (u32(m.w) << 16u);
  let bits = hash_u32(hash_u32(hash_u32(bitcast<u32>(p.x)) ^ bitcast<u32>(p.y)) ^ bitcast<u32>(p.z)) ^ bitcast<u32>(p.w);
  return vec4u(pair, feat, bits, c);
}
fn kgt(a: vec4u, b: vec4u) -> bool {
  if (a.x != b.x) { return a.x > b.x; }
  if (a.y != b.y) { return a.y > b.y; }
  if (a.z != b.z) { return a.z > b.z; }
  return a.w > b.w;
}
// Contact record c of craw (five vec4 and the shape friction pair) to slot i of contacts.
fn place(i: u32, c: u32) {
  for (var q = 0u; q < 5u; q++) { contacts[i * 5u + q] = craw[c * 5u + q]; }
  contacts[MAXC * 5u + i] = craw[MAXC * 5u + c];
}
@compute @workgroup_size(CSB / 2u)
fn keys_block(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wn.x = min(atomicLoad(&counters[1]), MAXC); }
  let nc = workgroupUniformLoad(&wn).x;
  let base = wid.x * SB;
  if (base >= nc) { return; }
  let m = min(SB, nc - base);
  var n2 = 2u;
  for (var r = 0u; r < 12u && n2 < m; r++) { n2 <<= 1u; }
  for (var q = t; q < n2; q += SB / 2u) { sk[q] = select(vec4u(0xffffffffu), ckey(base + q), q < m); }
  workgroupBarrier();
  if (nc <= SMALL) {
    // Few contacts: each key's slot is the count of smaller keys (keys are distinct).
    for (var q = t; q < nc; q += SB / 2u) {
      let key = sk[q];
      var r = 0u;
      for (var j = 0u; j < nc; j++) { if (kgt(key, sk[j])) { r++; } }
      place(r, key.w);
    }
    return;
  }
  for (var k = 2u; k <= n2; k <<= 1u) {
    for (var j = k >> 1u; j > 0u; j >>= 1u) {
      for (var q = t; q < n2 / 2u; q += SB / 2u) {
        let i = 2u * j * (q / j) + q % j; let l = i + j;
        let a = sk[i]; let b = sk[l];
        if (kgt(a, b) == ((i & k) == 0u)) { sk[i] = b; sk[l] = a; }
      }
      workgroupBarrier();
    }
  }
  if (nc <= SB) { for (var q = t; q < m; q += SB / 2u) { place(q, sk[q].w); } return; }
  for (var q = t; q < m; q += SB / 2u) { scratch[base + q] = sk[q]; }
}
// Number of keys of the sorted block at base (n keys) below key.
fn below(base: u32, n: u32, key: vec4u) -> u32 {
  var lo = 0u; var hi = n;
  for (var r = 0u; r < 16u && lo < hi; r++) {
    let mid = (lo + hi) / 2u;
    if (kgt(key, scratch[base + mid])) { lo = mid + 1u; } else { hi = mid; }
  }
  return lo;
}
@compute @workgroup_size(256)
fn rank_merge(@builtin(global_invocation_id) gid: vec3u) {
  let nc = min(atomicLoad(&counters[1]), MAXC);
  if (nc <= SB) { return; }
  for (var i = gid.x; i < nc; i += MERGE_THREADS) {
    let key = scratch[i];
    let own = i / SB;
    var slot = i - own * SB;
    for (var b = 0u; b * SB < nc; b++) {
      if (b != own) { slot += below(b * SB, min(SB, nc - b * SB), key); }
    }
    place(slot, key.w);
  }
}
`
  );
}

// Indirect dispatch size for the narrowphase: the pair count of the world with the most pairs.
export function argsWGSL(C, worlds = 1) {
  if (worlds > 1) {
    return (
      HEADER(C, ['counters', 'indirect']) +
      /* wgsl */ `
@compute @workgroup_size(1)
fn main() {
  var most = 0u;
  for (var w = 0u; w < ${worlds}u; w++) { most = max(most, min(atomicLoad(&counters[w * 16u]), MAXP)); }
  indirect[0] = most;
  indirect[1] = 1u; indirect[2] = ${worlds}u;
}
`
    );
  }
  return (
    HEADER(C, ['counters', 'indirect']) +
    /* wgsl */ `
@compute @workgroup_size(1)
fn main() {
  indirect[0] = min(atomicLoad(&counters[0]), MAXP);
  indirect[1] = 1u; indirect[2] = 1u;
}
`
  );
}

// Store body-local contact witness points after collision detection so intervening substeps
// (when collisionInterval > 1) can refresh contact points & gaps without re-running detection.
export function contactStoreWGSL(C) {
  return (
    HEADER(C, ['poses', 'counters', 'contacts']) +
    /* wgsl */ `
fn to_local(body: i32, p: vec3f) -> vec3f {
  if (body < 0) { return p; }
  let c = poses[P_BODY + u32(body) * 2u].xyz;
  let q = poses[P_BODY + u32(body) * 2u + 1u];
  return qinvrot(q, p - c);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let nc = min(atomicLoad(&counters[1]), MAXC);
  if (c >= nc) { return; }
  let p = contacts[c * 5u].xyz;
  let phi = contacts[c * 5u].w;
  let n = contacts[c * 5u + 1u].xyz;
  let ids = contacts[c * 5u + 2u];
  let a = i32(ids.x);
  let b = i32(ids.y);
  let loc_a = to_local(a, p - n * (0.5 * phi));
  let loc_b = to_local(b, p + n * (0.5 * phi));
  contacts[MAXC * 6u + c * 2u] = vec4f(loc_a, 0.0);
  contacts[MAXC * 6u + c * 2u + 1u] = vec4f(loc_b, 0.0);
}
`
  );
}

// Refresh contact world points and signed gaps from stored body-local witnesses and current poses.
export function contactUpdateWGSL(C) {
  return (
    HEADER(C, ['poses', 'counters', 'contacts']) +
    /* wgsl */ `
fn to_world(body: i32, p: vec3f) -> vec3f {
  if (body < 0) { return p; }
  let c = poses[P_BODY + u32(body) * 2u].xyz;
  let q = poses[P_BODY + u32(body) * 2u + 1u];
  return c + qrot(q, p);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let nc = min(atomicLoad(&counters[1]), MAXC);
  if (c >= nc) { return; }
  let n = contacts[c * 5u + 1u].xyz;
  let ids = contacts[c * 5u + 2u];
  let a = i32(ids.x);
  let b = i32(ids.y);
  let wa = to_world(a, contacts[MAXC * 6u + c * 2u].xyz);
  let wb = to_world(b, contacts[MAXC * 6u + c * 2u + 1u].xyz);
  let p = 0.5 * (wa + wb);
  let phi = dot(wb - wa, n);
  contacts[c * 5u] = vec4f(p, phi);
}
`
  );
}

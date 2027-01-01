import { HEADER, BODY } from './common.js';
import { sdfWGSL, sdfCoreWGSL, sdfLayoutConstsWGSL, sdfReductionBinsWGSL } from './sdf.js';

const COMBINE_WGSL = /* wgsl */ `
// 0 average, 1 min, 2 multiply, 3 max.
fn combine(a: f32, b: f32, mode: u32) -> f32 {
  if (mode == 1u) { return min(a, b); }
  if (mode == 2u) { return a * b; }
  if (mode == 3u) { return max(a, b); }
  return 0.5 * (a + b);
}

// Sliding material priority is symmetric in shape order and independent
// of restitution and angular resistance. Both priorities default to zero.
fn sliding_mu(sa: u32, sb: u32) -> f32 {
  let a = SF_SHAPE + sa * 7u; let b = SF_SHAPE + sb * 7u;
  let pa = statF[a + 5u].w; let pb = statF[b + 5u].w;
  let ma = statF[a].z; let mb = statF[b].z;
  if (pa != pb) { return select(mb, ma, pa > pb); }
  return combine(ma, mb, FRICTION_COMBINE);
}
`;

export function narrowWGSL(C) {
  const hasHulls = (C.HAS_HULLS ?? 1) === 1;
  const hasPrim = (C.HAS_PRIM ?? 1) === 1;
  const hasLargeHull = hasHulls && (C.HAS_LARGE_HULL ?? 1) === 1;
  const needSdfFallback = (C.SDF_NEED_FALLBACK ?? 1) === 1;
  const uses = C.HAS_SDF ? ['statF', 'statU', 'poses', 'counters', 'pairs', 'contacts', 'sched'] : ['statF', 'statU', 'poses', 'counters', 'pairs', 'contacts'];
  return (
    (C.SG ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
    HEADER(C, uses) +
    BODY +
    /* wgsl */ `
const NLANE: u32 = ${C.HAS_SDF ? 64 : 32}u;
const GT_PLANE: u32 = 1u;
const GT_SPHERE: u32 = 3u;
const GT_CAPSULE: u32 = 4u;
const GT_CYL: u32 = 6u;
const GT_BOX: u32 = 7u;
const GT_MESH: u32 = 8u;
const GT_CONE: u32 = 9u;
const GT_CONVEX: u32 = 10u;

fn geo_type(s: u32) -> u32 { return u32(statF[SF_SHAPE + s * 7u + 6u].x); }
fn shape_prim(s: u32) -> vec4f { return statF[SF_SHAPE + s * 7u + 3u]; }  // kind (0 hull, 1 sphere, 2 capsule, 4 plane), radius, half height

${COMBINE_WGSL}
fn emit(sa: u32, sb: u32, p: vec3f, n: vec3f, phi: f32, key: u32) {
  let ba = i32(statF[SF_SHAPE + sa * 7u].x);
  let bb = i32(statF[SF_SHAPE + sb * 7u].x);
  // Pair materials by Steel's friction_combine (mu, torsional, rolling) and restitution_combine.
  let ma = statF[SF_SHAPE + sa * 7u + 4u]; let mb = statF[SF_SHAPE + sb * 7u + 4u];
  let mu = sliding_mu(sa, sb);
  // Angular coefficients: articulated contacts combine them under enable_torsional_rolling_friction;
  // free-body contacts take the larger of the shapes' steel:condim >= 4 (spin) / 6 (rolling) values.
  let art_c = (ba >= 0 && body_kind(ba) >= 2u) || (bb >= 0 && body_kind(bb) >= 2u);
  var mt = 0.0; var mr = 0.0;
  if (art_c) {
    if (ANG_ART == 1u) { mt = combine(ma.y, mb.y, FRICTION_COMBINE); mr = combine(ma.z, mb.z, FRICTION_COMBINE); }
  } else {
    mt = max(select(0.0, ma.y, ma.w >= 4.0), select(0.0, mb.y, mb.w >= 4.0));
    mr = max(select(0.0, ma.z, ma.w >= 6.0), select(0.0, mb.z, mb.w >= 6.0));
    if (F_FR_MUT >= 0.0) { mt = F_FR_MUT; }
    if (F_FR_MUR >= 0.0) { mr = F_FR_MUR; }
  }
  // Contact torsion radius (articulated contacts only): the larger of the two shapes'.
  let tr = select(0.0, max(statF[SF_SHAPE + sa * 7u + 3u].w, statF[SF_SHAPE + sb * 7u + 3u].w), art_c);
  let mat = vec3f(combine(clamp(ma.x, 0.0, 1.0), clamp(mb.x, 0.0, 1.0), RESTITUTION_COMBINE), mt, mr);
  var a = ba; var b = bb; var nn = n;
  var shape_mu = vec2f(statF[SF_SHAPE + sa * 7u].z, statF[SF_SHAPE + sb * 7u].z);
  if (a > b) { a = bb; b = ba; nn = -n; shape_mu = shape_mu.yx; }
  let k = atomicAdd(&counters[1], 1u);
  if (k >= MAXC) { return; }
  contacts[MAXC * 5u + k] = vec4f(shape_mu, mu, 0.0);
  contacts[k * 5u] = vec4f(p, phi);
  contacts[k * 5u + 1u] = vec4f(nn, mu);
  contacts[k * 5u + 2u] = vec4f(f32(a), f32(b), f32(key & 0xffffu), f32(key >> 16u));
  contacts[k * 5u + 3u] = vec4f(mat, tr);  // restitution, torsional, rolling, torsion radius
  // Contact compliance (contact_compliance): shapes' ke in series, kd summed.
  let ka = statF[SF_SHAPE + sa * 7u + 5u].x; let kb = statF[SF_SHAPE + sb * 7u + 5u].x;
  let kc = select(0.0, ka * kb / (ka + kb), ka > 0.0 && kb > 0.0);
  // Reduction groups of the A and B shapes (body-pair contact reduction).
  var ga = statF[SF_SHAPE + sa * 7u + 5u].z; var gb = statF[SF_SHAPE + sb * 7u + 5u].z;
  if (ba > bb) { let t = ga; ga = gb; gb = t; }
  contacts[k * 5u + 4u] = vec4f(kc, statF[SF_SHAPE + sa * 7u + 5u].y + statF[SF_SHAPE + sb * 7u + 5u].y, ga, gb);
}

var<workgroup> wflag: u32;

// Make a value every lane computes identically provably uniform for barriers.
fn uniform_bool(lane: u32, b: bool) -> bool {
  if (lane == 0u) { wflag = select(0u, 1u, b); }
  return workgroupUniformLoad(&wflag) != 0u;
}
${
  hasPrim
    ? `
// Newton's collide_sphere_sphere on core points p1, p2: distance, contact point, normal.
fn sphere_sphere(p1: vec3f, r1: f32, p2: vec3f, r2: f32) -> array<vec4f, 2> {
  let dv = p2 - p1;
  let l = length(dv);
  let n = select(dv / l, vec3f(1.0, 0.0, 0.0), l == 0.0);
  let d = l - (r1 + r2);
  return array<vec4f, 2>(vec4f(p1 + n * (r1 + 0.5 * d), d), vec4f(n, 0.0));
}

// Sphere/capsule pairs (sphere first): Newton's collide_sphere_sphere, collide_sphere_capsule and
// collide_capsule_capsule (two contacts only for exactly parallel capsules).
fn prim_prim(sa: u32, sb: u32, pa: vec3f, qa: vec4f, pb: vec3f, qb: vec4f, thresh: f32) {
  let A = statF[SF_SHAPE + sa * 7u + 6u]; let B = statF[SF_SHAPE + sb * 7u + 6u];
  let ua = qrot(qa, vec3f(0.0, 0.0, A.z)); let ub = qrot(qb, vec3f(0.0, 0.0, B.z));
  let base = hash_u32(sa * 7919u + sb * 104729u);
  var c: array<array<vec4f, 2>, 2>;
  var nc = 1u;
  if (u32(A.x) == GT_SPHERE) {
    let a = pb - ub; let ab = (pb + ub) - a;
    c[0] = sphere_sphere(pa, A.y, a + clamp(dot(pa - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0) * ab, B.y);
  } else {
    let dif = pa - pb;
    let ma = dot(ua, ua); let mb = -dot(ua, ub); let mc = dot(ub, ub);
    let u = -dot(ua, dif); let v = dot(ub, dif);
    let det = ma * mc - mb * mb;
    if (abs(det) >= 1e-15) {
      let inv_det = 1.0 / det;
      var x1 = (mc * u - mb * v) * inv_det; var x2 = (ma * v - mb * u) * inv_det;
      if (x1 > 1.0) { x1 = 1.0; x2 = (v - mb) / mc; } else if (x1 < -1.0) { x1 = -1.0; x2 = (v + mb) / mc; }
      if (x2 > 1.0) { x2 = 1.0; x1 = clamp((u - mb) / ma, -1.0, 1.0); } else if (x2 < -1.0) { x2 = -1.0; x1 = clamp((u + mb) / ma, -1.0, 1.0); }
      c[0] = sphere_sphere(pa + ua * x1, A.y, pb + ub * x2, B.y);
    } else {
      c[0] = sphere_sphere(pa + ua, A.y, pb + ub * clamp((v - mb) / mc, -1.0, 1.0), B.y);
      c[1] = sphere_sphere(pa - ua, A.y, pb + ub * clamp((v + mb) / mc, -1.0, 1.0), B.y);
      c[1][1] = c[0][1];
      nc = 2u;
    }
  }
  for (var i = 0u; i < nc; i++) {
    if (c[i][0].w <= thresh) { emit(sa, sb, c[i][0].xyz, c[0][1].xyz, c[i][0].w, hash_u32(base ^ (i * 977u + 13u))); }
  }
}
`
    : ''
}
// Plane (shape pl, normal = its local z) against sphere, capsule, box or cylinder os: Newton's
// analytic routines (collide_plane_sphere/capsule/box/cylinder). flip when the plane is shape B.
fn plane_contacts(pl: u32, os: u32, pp: vec3f, pq: vec4f, op: vec3f, oq: vec4f, thresh: f32, flip: bool) {
  let n = qrot(pq, vec3f(0.0, 0.0, 1.0));
  let sa = select(pl, os, flip); let sb = select(os, pl, flip);
  let nab = select(n, -n, flip);
  let base = hash_u32(sa * 7919u + sb * 104729u);
  let g = statF[SF_SHAPE + os * 7u + 6u];
  let gt = u32(g.x);
  var d = array<f32, 4>(1e30, 1e30, 1e30, 1e30);
  var x: array<vec3f, 4>;
  var nc = 0u;
  if (gt == GT_SPHERE || gt == GT_CAPSULE) {
    let u = qrot(oq, vec3f(0.0, 0.0, g.z));
    for (var i = 0u; i < select(2u, 1u, gt == GT_SPHERE); i++) {
      let e = op + select(u, -u, i == 1u);
      d[i] = dot(n, e - pp) - g.y; x[i] = e - n * (g.y + 0.5 * d[i]);
    }
    nc = select(2u, 1u, gt == GT_SPHERE);
  }${
    hasHulls
      ? ` else if (gt == GT_BOX) {
    // The four deepest corners within the margin.
    let cd0 = dot(op - pp, n);
    var worst = 0u;
    let rot = qmat(oq);
    for (var i = 0u; i < 8u; i++) {
      let c = rot * vec3f(select(-g.y, g.y, (i & 1u) != 0u), select(-g.z, g.z, (i & 2u) != 0u), select(-g.w, g.w, (i & 4u) != 0u));
      let cd = cd0 + dot(n, c);
      if (cd > thresh) { continue; }
      let cp = c + op - 0.5 * n * cd;
      if (nc < 4u) {
        d[nc] = cd; x[nc] = cp;
        if (nc == 0u || cd > d[worst]) { worst = nc; }
        nc++;
      } else if (cd < d[worst]) {
        d[worst] = cd; x[worst] = cp;
        worst = 0u;
        for (var k = 1u; k < 4u; k++) { if (d[k] > d[worst]) { worst = k; } }
      }
    }
  } else if (gt == GT_CYL) {
    // Deepest rim point, then three cap points (within 22.5 deg of upright) or the opposite rim
    // and the cap's side point (rolling).
    var ax = qrot(oq, vec3f(0.0, 0.0, 1.0));
    var dna = dot(n, ax);
    if (dna > 0.0) { ax = -ax; dna = -dna; }
    let cap = op + ax * g.z;
    var pa = -n + ax * dna;
    let l2 = dot(pa, pa);
    let has = l2 > 1e-10;
    if (has) { pa = pa * (1.0 / sqrt(l2)); }
    let flat = -dna >= 0.9238795325112867;
    var pf = vec3f(0.0);
    if (flat || !has) {
      var rf = vec3f(1.0, 0.0, 0.0);
      if (abs(dot(ax, rf)) > 0.9) { rf = vec3f(0.0, 1.0, 0.0); }
      pf = normalize(rf - ax * dot(ax, rf));
    }
    let dp = select(pf, pa, has);
    let dpt = cap + dp * g.y;
    d[0] = dot(dpt - pp, n); x[0] = dpt - n * (d[0] * 0.5);
    nc = 1u;
    let mt = 0.01 * max(g.y, g.z);
    var cand: array<vec3f, 3>;
    var ncand = 0u;
    if (flat) {
      let u = pf * g.y; let v = cross(ax, pf) * g.y;
      cand[0] = cap + u; cand[1] = cap - 0.5 * u + 0.8660254 * v; cand[2] = cap - 0.5 * u - 0.8660254 * v;
      ncand = 3u;
    } else {
      let u = dp * g.y; let v = cross(ax, dp) * g.y;
      cand[0] = op - ax * g.z + u;
      let dpv = dot(cap + v - pp, n); let dnv = dot(cap - v - pp, n);
      cand[1] = select(cap - v, cap + v, dpv <= dnv);
      ncand = 2u;
    }
    for (var k = 0u; k < ncand; k++) {
      let dk = dot(cand[k] - pp, n);
      let pk = cand[k] - n * (dk * 0.5);
      if (nc < 4u && dot(pk - x[0], pk - x[0]) > mt * mt) { d[nc] = dk; x[nc] = pk; nc++; }
    }
  }`
      : ''
  }
  for (var i = 0u; i < nc; i++) {
    if (d[i] <= thresh) { emit(sa, sb, x[i], nab, d[i], hash_u32(base ^ (i + 7u))); }
  }
}
${
  hasHulls
    ? `
fn hv(h: u32, i: u32) -> vec3f { return statF[SF_VERTS + statU[SU_HULL + h * 4u] + i].xyz; }
fn hnv(h: u32) -> u32 { return statU[SU_HULL + h * 4u + 1u]; }
fn hfo(h: u32) -> u32 { return statU[SU_HULL + h * 4u + 2u]; }
fn hnf(h: u32) -> u32 { return statU[SU_HULL + h * 4u + 3u]; }
fn fplane(f: u32) -> vec4f { return statF[SF_FPLANE + f]; }
fn fstart(f: u32) -> u32 { return statU[SU_FACE + f * 2u]; }
fn fcount(f: u32) -> u32 { return statU[SU_FACE + f * 2u + 1u]; }
fn fvert(k: u32) -> u32 { return statU[SU_FV + k]; }
fn hne(h: u32) -> u32 { return statU[SU_HEDGE + h * 2u + 1u]; }
// Hull edge k: vertices v0 < v1 and its two faces.
fn hedge(h: u32, k: u32) -> vec4u { let o = SU_EDGE + (statU[SU_HEDGE + h * 2u] + k) * 4u; return vec4u(statU[o], statU[o + 1u], statU[o + 2u], statU[o + 3u]); }
${
  C.HAS_HULL_ADJ
    ? `
fn hull_edge_seed(h: u32) -> u32 { return bitcast<u32>(statF[SF_HAABB + h * 2u].w); }
fn vadj_off(h: u32, v: u32) -> u32 { return statU[SU_VADJ_OFF + (statU[SU_HULL + h * 4u] + v) * 2u]; }
fn vadj_cnt(h: u32, v: u32) -> u32 { return statU[SU_VADJ_OFF + (statU[SU_HULL + h * 4u] + v) * 2u + 1u]; }
fn vadj_nb(k: u32) -> u32 { return statU[SU_VADJ_NB + k]; }

// Single-lane CSR vertex-graph hill-climbing support point along d (hull frame, PR #85).
fn support_hull_hillclimb(h: u32, d: vec3f, seed: ptr<function, u32>) -> vec3f {
  let nv = hnv(h);
  if (nv <= 32u) {
    var best = -1e30; var bp = vec3f(0.0);
    for (var v = 0u; v < nv; v++) {
      let x = hv(h, v); let s = dot(x, d);
      if (s > best) { best = s; bp = x; }
    }
    return bp;
  }
  let fallback = hull_edge_seed(h);
  let s0 = *seed;
  var curr = select(fallback, s0, s0 < nv && vadj_cnt(h, s0) > 0u);
  if (curr >= nv || vadj_cnt(h, curr) == 0u) {
    var best = -1e30; var bp = vec3f(0.0);
    for (var v = 0u; v < nv; v++) {
      let x = hv(h, v); let s = dot(x, d);
      if (s > best) { best = s; bp = x; }
    }
    return bp;
  }
  var pt = hv(h, curr);
  var best = dot(pt, d);
  for (var step = 0u; step < nv; step++) {
    let ro = vadj_off(h, curr);
    let rc = vadj_cnt(h, curr);
    var next = curr;
    for (var k = 0u; k < rc; k++) {
      let nb = vadj_nb(ro + k);
      let x = hv(h, nb);
      let s = dot(x, d);
      if (s > best) { best = s; next = nb; pt = x; }
    }
    if (next == curr) { break; }
    curr = next;
  }
  *seed = curr;
  return pt;
}
fn support_hull_hillclimb_once(h: u32, d: vec3f) -> vec3f {
  var seed = hull_edge_seed(h);
  return support_hull_hillclimb(h, d, &seed);
}
`
    : ''
}
// max over faces of A of min over B verts of (n.x - d), B given in A frame by (R, t).
// Includes branch-and-bound pruning (PR #85) and CSR hill-climbing when C.HAS_HULL_ADJ is set.
struct FaceQ { sep: f32, face: u32 };
fn face_query(ha: u32, hb: u32, rq: vec4f, t: vec3f, lane: u32, cutoff: f32) -> FaceQ {
  var best = FaceQ(-1e30, 0u);
  let fo = hfo(ha); let nf = hnf(ha); let nv = hnv(hb);
  ${C.HAS_HULL_ADJ ? `var curr = hull_edge_seed(hb);` : ''}
  for (var f = lane; f < nf; f += NLANE) {
    let pl = fplane(fo + f);
    let nb = qinvrot(rq, pl.xyz);  // normal in B frame
    let offset = dot(pl.xyz, t) - pl.w;
    let limit = best.sep - offset;
    var m = 1e30;
    ${
      C.HAS_HULL_ADJ
        ? `if (nv > 32u && curr < nv && vadj_cnt(hb, curr) > 0u) {
      m = dot(nb, hv(hb, curr));
      if (m > limit) {
        for (var step = 0u; step < nv; step++) {
          let ro = vadj_off(hb, curr);
          let rc = vadj_cnt(hb, curr);
          var next = curr;
          for (var k = 0u; k < rc; k++) {
            let nb_v = vadj_nb(ro + k);
            let d = dot(nb, hv(hb, nb_v));
            if (d < m) {
              m = d; next = nb_v;
              if (d <= limit) { next = curr; break; }
            }
          }
          if (next == curr) { break; }
          curr = next;
        }
      }
    } else`
        : ''
    }
    {
      for (var v = 0u; v < nv; v++) {
        let d = dot(nb, hv(hb, v));
        if (d <= limit) { m = d; break; }
        if (d < m) { m = d; }
      }
    }
    let s = m + offset;
    if (s > best.sep) {
      best = FaceQ(s, f);
      if (s > cutoff) { break; }
    }
  }
  return best;
}

fn support_min(h: u32, n: vec3f) -> f32 {
  ${C.HAS_HULL_ADJ ? `if (hnv(h) > 32u) { return dot(n, support_hull_hillclimb_once(h, -n)); }` : ''}
  var m = 1e30;
  for (var v = 0u; v < hnv(h); v++) { m = min(m, dot(n, hv(h, v))); }
  return m;
}
fn support_max(h: u32, n: vec3f) -> f32 {
  ${C.HAS_HULL_ADJ ? `if (hnv(h) > 32u) { return dot(n, support_hull_hillclimb_once(h, n)); }` : ''}
  var m = -1e30;
  for (var v = 0u; v < hnv(h); v++) { m = max(m, dot(n, hv(h, v))); }
  return m;
}

struct EdgeQ { sep: f32, axis: vec3f, a0: vec3f, a1: vec3f, b0: vec3f, b1: vec3f, id: u32 };
// Edge-edge axes in A frame; edges taken from face loops with v0 < v1.
fn edge_query(ha: u32, hb: u32, rq: vec4f, t: vec3f, lane: u32) -> EdgeQ {
  var best = EdgeQ(-1e30, vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), 0u);
  let foa = hfo(ha); let fob = hfo(hb);
  let cena = statF[SF_HAABB + ha * 2u].xyz;
  let cenb = qrot(rq, statF[SF_HAABB + hb * 2u].xyz) + t;
  let nea = hne(ha); let neb = hne(hb);
  for (var k = lane; k < nea * neb; k += NLANE) {
    let ea_ = hedge(ha, k / neb); let eb_ = hedge(hb, k % neb);
    // Gauss map: only edge pairs whose normal arcs cross build a face of the Minkowski difference
    // (Gregorius); the margin keeps the near-boundary pairs the exact support test below may accept.
    let a = fplane(foa + ea_.z).xyz; let b = fplane(foa + ea_.w).xyz;
    let c = -qrot(rq, fplane(fob + eb_.z).xyz); let d = -qrot(rq, fplane(fob + eb_.w).xyz);
    let bxa = cross(b, a); let dxc = cross(d, c);
    let cba = dot(c, bxa); let dba = dot(d, bxa); let adc = dot(a, dxc); let bdc = dot(b, dxc);
    if (cba * dba > 1e-3 || adc * bdc > 1e-3 || cba * bdc < -1e-3) { continue; }
    let va0 = ea_.x; let va1 = ea_.y; let vb0 = eb_.x; let vb1 = eb_.y;
    let a0 = hv(ha, va0); let a1 = hv(ha, va1);
    let ea = a1 - a0;
    let b0 = qrot(rq, hv(hb, vb0)) + t; let b1 = qrot(rq, hv(hb, vb1)) + t;
    var ax = cross(ea, b1 - b0);
    let l = length(ax);
    if (l < 1e-6 * length(ea) * length(b1 - b0)) { continue; }
    ax = ax / l;
    if (dot(ax, cenb - cena) < 0.0) { ax = -ax; }
    let amax = support_max(ha, ax); let bmin = dot(ax, t) + support_min(hb, qinvrot(rq, ax));
    let s = bmin - amax;
    // Only the edges that are the supports along the axis: parallel edges share the axis and
    // separation, and the closest points of a non-supporting pair land on the wrong edges.
    let tol = 1e-4 + 1e-3 * (length(ea) + length(b1 - b0));
    if (dot(ax, a0) < amax - tol || dot(ax, a1) < amax - tol || dot(ax, b0) > bmin + tol || dot(ax, b1) > bmin + tol) { continue; }
    if (s > best.sep) { best = EdgeQ(s, ax, a0, a1, b0, b1, (va0 << 24u) ^ (va1 << 16u) ^ (vb0 << 8u) ^ vb1); }
  }
  return best;
}

${
  hasLargeHull
    ? `// Hull support point along d (hull frame), computed across the workgroup/subgroup.
${
  C.SG && !C.HAS_SDF
    ? `fn sup_lane(h: u32, d: vec3f, lane: u32) -> vec3f {
  var best = -1e30; var bp = vec3f(0.0);
  for (var v = lane; v < hnv(h); v += NLANE) {
    let x = hv(h, v); let s = dot(d, x);
    if (s > best) { best = s; bp = x; }
  }
  let m = subgroupMax(best);
  let win = subgroupMin(select(0xffffffffu, lane, best == m));
  return subgroupShuffle(bp, win);
}`
    : C.HAS_SDF
      ? `// Barrier-free hull support when narrow runs 64-lane SDF workgroups (mpr has non-uniform control flow).
fn sup_lane(h: u32, d: vec3f, lane: u32) -> vec3f {
  let _lane = lane;
  var best = -1e30; var bp = vec3f(0.0);
  for (var v = 0u; v < hnv(h); v++) {
    let x = hv(h, v); let s = dot(d, x);
    if (s > best) { best = s; bp = x; }
  }
  return bp;
}`
      : `// Without subgroups each lane scans every vertex in the lanes' order (same tie-break).
fn sup_lane(h: u32, d: vec3f, lane: u32) -> vec3f {
  var best = -1e30; var bp = vec3f(0.0);
  for (var l = 0u; l < NLANE; l++) {
    for (var v = l; v < hnv(h); v += NLANE) {
      let x = hv(h, v); let s = dot(d, x);
      if (s > best) { best = s; bp = x; }
    }
  }
  return bp;
}`
}

// Support of (B + sphere r) - (A + sphere r) along d, in A's frame.
fn sup_md(ha: u32, hb: u32, rq: vec4f, t: vec3f, r: f32, d: vec3f, lane: u32) -> vec3f {
  let sb = qrot(rq, sup_lane(hb, qinvrot(rq, d), lane)) + t;
  let sa = sup_lane(ha, -d, lane);
  return sb - sa + (2.0 * r) * normalize(d);
}

// Minkowski portal refinement (XenoCollide) on the shapes inflated by r.
// Returns (outward Minkowski normal, inflated depth); w < 0 when the inflated shapes miss.
fn mpr(ha: u32, hb: u32, rq: vec4f, t: vec3f, r: f32, lane: u32) -> vec4f {
  let none = vec4f(0.0, 0.0, 1.0, -1.0);
  var v0 = qrot(rq, statF[SF_HAABB + hb * 2u].xyz) + t - statF[SF_HAABB + ha * 2u].xyz;
  if (dot(v0, v0) < 1e-14) { v0 = vec3f(1e-5, 0.0, 0.0); }
  var n = -v0;
  var v1 = sup_md(ha, hb, rq, t, r, n, lane);
  if (dot(v1, n) <= 0.0) { return none; }
  n = cross(v1, v0);
  if (dot(n, n) < 1e-14) {
    let nn = normalize(v1 - v0);
    return vec4f(nn, dot(v1, nn));
  }
  var v2 = sup_md(ha, hb, rq, t, r, n, lane);
  if (dot(v2, n) <= 0.0) { return none; }
  n = cross(v1 - v0, v2 - v0);
  if (dot(n, v0) > 0.0) { let tmp = v1; v1 = v2; v2 = tmp; n = -n; }
  var v3 = vec3f(0.0);
  var found = false;
  for (var i = 0u; i < 32u; i++) {
    v3 = sup_md(ha, hb, rq, t, r, n, lane);
    if (dot(v3, n) <= 0.0) { return none; }
    if (dot(cross(v1, v3), v0) < 0.0) { v2 = v3; n = cross(v1 - v0, v3 - v0); continue; }
    if (dot(cross(v3, v2), v0) < 0.0) { v1 = v3; n = cross(v3 - v0, v2 - v0); continue; }
    found = true;
    break;
  }
  if (!found) { return none; }
  for (var i = 0u; i < 32u; i++) {
    n = cross(v2 - v1, v3 - v1);
    let ln = length(n);
    if (ln < 1e-12) { break; }
    n = n / ln;
    if (dot(n, v1 - v0) < 0.0) { n = -n; }
    let v4 = sup_md(ha, hb, rq, t, r, n, lane);
    let d1 = dot(n, v1);
    if (dot(v4, n) - d1 < 1e-6 || i == 31u) {
      if (d1 < 0.0) { return none; }
      return vec4f(n, d1);
    }
    if (dot(v4, n) < 0.0) { return none; }
    let c = cross(v4, v0);
    if (dot(v1, c) > 0.0) { if (dot(v2, c) > 0.0) { v1 = v4; } else { v3 = v4; } }
    else { if (dot(v3, c) > 0.0) { v2 = v4; } else { v1 = v4; } }
  }
  let d1 = dot(n, v1);
  if (d1 < 0.0) { return none; }
  return vec4f(n, d1);
}
`
    : ''
}
fn closest_seg(a0: vec3f, a1: vec3f, b0: vec3f, b1: vec3f) -> array<vec3f, 2> {
  let d1 = a1 - a0; let d2 = b1 - b0; let r = a0 - b0;
  let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r);
  var s = 0.0; var t = 0.0;
  if (a <= 1e-12 && e <= 1e-12) { return array<vec3f, 2>(a0, b0); }
  if (a <= 1e-12) { t = clamp(f / e, 0.0, 1.0); }
  else {
    let c = dot(d1, r);
    if (e <= 1e-12) { s = clamp(-c / a, 0.0, 1.0); }
    else {
      let b = dot(d1, d2); let den = a * e - b * b;
      if (den > 1e-12) { s = clamp((b * f - c * e) / den, 0.0, 1.0); }
      t = (b * s + f) / e;
      if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
      else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
    }
  }
  return array<vec3f, 2>(a0 + d1 * s, b0 + d2 * t);
}
${
  hasPrim
    ? `
// Segment (sphere/capsule core, endpoints e0/e1 in hull frame, radius r) against the faces of hull h.
fn face_query_seg(h: u32, e0: vec3f, e1: vec3f, r: f32, lane: u32) -> FaceQ {
  var best = FaceQ(-1e30, 0u);
  let fo = hfo(h);
  for (var f = lane; f < hnf(h); f += NLANE) {
    let pl = fplane(fo + f);
    let s = min(dot(pl.xyz, e0), dot(pl.xyz, e1)) - pl.w - r;
    if (s > best.sep) { best = FaceQ(s, f); }
  }
  return best;
}

fn seg_hits_hull(h: u32, e0: vec3f, e1: vec3f) -> bool {
  var t0 = 0.0; var t1 = 1.0;
  for (var f = 0u; f < hnf(h); f++) {
    let pl = fplane(hfo(h) + f);
    let d0 = dot(pl.xyz, e0) - pl.w; let d1 = dot(pl.xyz, e1) - pl.w;
    if (d0 > 0.0 && d1 > 0.0) { return false; }
    if (d0 > 0.0) { t0 = max(t0, d0 / (d0 - d1)); } else if (d1 > 0.0) { t1 = min(t1, d0 / (d0 - d1)); }
  }
  return t0 <= t1;
}

// Closest points of a segment (outside hull h) and the hull: endpoints over face interiors, the
// segment against every face edge. kind 0 face interior, 1 edge.
struct SegQ { d2: f32, ps: vec3f, ph: vec3f, face: u32, kind: u32 };
fn seg_hull_query(h: u32, e0: vec3f, e1: vec3f, lane: u32) -> SegQ {
  var best = SegQ(1e30, vec3f(0.0), vec3f(0.0), 0u, 1u);
  let fo = hfo(h);
  for (var f = lane; f < hnf(h); f += NLANE) {
    let pl = fplane(fo + f);
    let sr = fstart(fo + f); let cr = fcount(fo + f);
    var in0 = dot(pl.xyz, e0) > pl.w; var in1 = dot(pl.xyz, e1) > pl.w;
    for (var k = 0u; k < cr; k++) {
      let r0 = hv(h, fvert(sr + k));
      let r1 = hv(h, fvert(sr + (k + 1u) % cr));
      let out = cross(r1 - r0, pl.xyz);
      if (dot(e0 - r0, out) > 0.0) { in0 = false; }
      if (dot(e1 - r0, out) > 0.0) { in1 = false; }
      let c = closest_seg(e0, e1, r0, r1);
      let d2 = dot(c[0] - c[1], c[0] - c[1]);
      if (d2 < best.d2) { best = SegQ(d2, c[0], c[1], f, 1u); }
    }
    // Ties go to the face so a capsule lying on it keeps its two-point manifold.
    if (in0) { let sd = dot(pl.xyz, e0) - pl.w; if (sd * sd <= best.d2 * 1.0001) { best = SegQ(sd * sd, e0, e0 - pl.xyz * sd, f, 0u); } }
    if (in1) { let sd = dot(pl.xyz, e1) - pl.w; if (sd * sd <= best.d2 * 1.0001) { best = SegQ(sd * sd, e1, e1 - pl.xyz * sd, f, 0u); } }
  }
  return best;
}

// Contacts of a segment on the reference face f of hull h; hs/ps are shape ids for the key,
// flip when the hull is shape B (normals are emitted from A to B).
fn seg_on_face(hs: u32, ps: u32, h: u32, f: u32, e0: vec3f, e1: vec3f, r: f32, wp: vec3f, wq: vec4f, thresh: f32, flip: bool) {
  let pl = fplane(hfo(h) + f);
  var t0 = 0.0; var t1 = 1.0;
  let sr = fstart(hfo(h) + f); let cr = fcount(hfo(h) + f);
  for (var k = 0u; k < cr; k++) {
    let r0 = hv(h, fvert(sr + k));
    let r1 = hv(h, fvert(sr + (k + 1u) % cr));
    let out = cross(r1 - r0, pl.xyz);
    let d0 = dot(e0 - r0, out); let d1 = dot(e1 - r0, out);
    if (d0 > 0.0 && d1 > 0.0) { t0 = 2.0; break; }
    if (d0 > 0.0) { t0 = max(t0, d0 / (d0 - d1)); }
    if (d1 > 0.0) { t1 = min(t1, d0 / (d0 - d1)); }
  }
  var ts = array<f32, 2>(t0, t1);
  var n = 2u;
  if (t0 > t1) {
    // Segment misses the face polygon: use its deeper endpoint.
    ts[0] = select(1.0, 0.0, dot(pl.xyz, e0) <= dot(pl.xyz, e1)); n = 1u;
  } else if (t1 - t0 < 1e-4 || length(e1 - e0) < 1e-7) { n = 1u; }
  let nw = qrot(wq, pl.xyz);
  let sa = select(hs, ps, flip); let sb = select(ps, hs, flip);
  let base = hash_u32(sa * 7919u + sb * 104729u);
  for (var i = 0u; i < n; i++) {
    let x = e0 + (e1 - e0) * ts[i];
    let sd = dot(pl.xyz, x) - pl.w;
    let phi = sd - r;
    if (phi > thresh) { continue; }
    let mid = x - pl.xyz * (0.5 * (sd + r));
    emit(sa, sb, wp + qrot(wq, mid), select(nw, -nw, flip), phi, hash_u32(base ^ (f * 131u + i * 7u + 3u)));
  }
}
`
    : ''
}
// Newton's generic convex manifold (geometry/multicontact.py build_manifold) with its support maps.
const MEPS: f32 = 1e-5;
const COS_TILT: f32 = 0.9993908270190958;
const SIN_TILT: f32 = 0.03489949670250097;
const COS_DEEP: f32 = 0.9999984769132877;
const WITNESS_TOL: f32 = 1e-3;
const SAT_TIE: f32 = 1e-5;
const PENT = array<vec2f, 5>(vec2f(1.0, 0.0), vec2f(0.30901699437494745, 0.9510565162951535),
  vec2f(-0.8090169943749473, 0.5877852522924732), vec2f(-0.8090169943749476, -0.587785252292473),
  vec2f(0.30901699437494723, -0.9510565162951536));

struct Geo { t: u32, s: vec3f, h: u32 };

fn geo(s: u32) -> Geo {
  let g = statF[SF_SHAPE + s * 7u + 6u];
  var r = Geo(u32(g.x), g.yzw, u32(statF[SF_SHAPE + s * 7u].y));
  if (r.t == GT_SPHERE || r.t == GT_CAPSULE) { r.s.x = 1e-4; }
  return r;
}

fn gsup(g: Geo, d: vec3f) -> vec3f {
  if (g.t == GT_BOX) {
    let th = 1e-10 * max(abs(d.x), max(abs(d.y), abs(d.z)));
    return vec3f(select(-g.s.x, g.s.x, d.x >= -th), select(-g.s.y, g.s.y, d.y >= -th), select(-g.s.z, g.s.z, d.z >= -th));
  }
  if (g.t == GT_SPHERE || g.t == GT_CAPSULE) {
    let l2 = dot(d, d);
    var p = select(vec3f(1.0, 0.0, 0.0), d * inverseSqrt(l2), l2 > 1e-12) * g.s.x;
    if (g.t == GT_CAPSULE) { p.z += select(-g.s.y, g.s.y, d.z >= 0.0); }
    return p;
  }
  if (g.t == GT_CYL) {
    let xy = vec3f(d.x, d.y, 0.0);
    let l2 = dot(xy, xy);
    var p = select(vec3f(g.s.x, 0.0, 0.0), xy * inverseSqrt(l2) * g.s.x, l2 > 1e-12);
    if (d.z > 0.0) { p.z = g.s.y; } else if (d.z < 0.0) { p.z = -g.s.y; }
    return p;
  }
  ${C.HAS_HULL_ADJ ? `if (hnv(g.h) > 32u) { return support_hull_hillclimb_once(g.h, d); }` : ''}
  var best = -1e10; var bp = vec3f(0.0);
  for (var v = 0u; v < hnv(g.h); v++) { let x = hv(g.h, v); let s = dot(x, d); if (s > best) { best = s; bp = x; } }
  return bp;
}

// Capsule and flat-cylinder sides perpendicular to the normal give a line feature.
fn fsup(g: Geo, d: vec3f, n: vec3f) -> vec3f {
  var p = gsup(g, d);
  if ((g.t == GT_CAPSULE || (g.t == GT_CYL && g.s.z == 0.0)) && abs(n.z) <= 1e-4) {
    let rad = normalize(vec3f(n.x, n.y, 0.0)) * g.s.x;
    p = vec3f(rad.x, rad.y, select(-g.s.y, g.s.y, d.z >= 0.0));
  }
  return p;
}

fn planar_geo(g: Geo) -> bool { return g.t == GT_BOX || g.t == GT_CONVEX; }

struct Trk { r: vec3f, p: vec3f, n: vec3f, a2: f32, np: bool };
fn trk_add(t: Trk, x: vec3f, id: u32, chk: bool) -> Trk {
  var o = t;
  if (id == 0u) { o.r = x; o.a2 = 0.0; o.n = vec3f(0.0); o.np = false; }
  else if (id == 1u) { o.p = x; }
  else {
    if (chk && o.a2 > 0.0) { let off = dot(o.n, x - o.r); if (off * off > MEPS * MEPS * o.a2) { o.np = true; } }
    let c = cross(o.p - o.r, x - o.r);
    let a2 = dot(c, c);
    if (a2 > o.a2) { o.a2 = a2; o.n = c; }
    o.p = x;
  }
  return o;
}
fn trk_anchor(t: Trk, x: vec3f) -> bool {
  let off = dot(t.n, x - t.r);
  return !t.np && off * off <= MEPS * MEPS * t.a2;
}

struct Proj { d: f32, n: vec3f };
fn line_proj_n(dir: vec3f, rn: vec3f) -> vec3f {
  let nn = cross(cross(dir, rn), dir);
  let l = length(nn);
  return select(rn, nn * (1.0 / l), l > 1e-12);
}
fn make_proj(ta: Trk, pa: vec3f, tb: Trk, pb: vec3f, n: vec3f) -> array<Proj, 2> {
  var A = Proj(0.0, vec3f(0.0)); var B = Proj(0.0, vec3f(0.0));
  if (ta.a2 == 0.0 && tb.a2 == 0.0) {
    A.n = line_proj_n(ta.p - ta.r, n); A.d = -dot(0.5 * (ta.r + ta.p), A.n);
    B.n = line_proj_n(tb.p - tb.r, n); B.d = -dot(0.5 * (tb.r + tb.p), B.n);
    return array<Proj, 2>(A, B);
  }
  if (ta.a2 > 0.0) { A.n = ta.n * (1.0 / sqrt(max(1e-12, ta.a2))); A.d = -dot(pa, A.n); }
  if (tb.a2 > 0.0) { B.n = tb.n * (1.0 / sqrt(max(1e-12, tb.a2))); B.d = -dot(pb, B.n); }
  if (ta.a2 == 0.0) { A.n = line_proj_n(ta.p - ta.r, B.n); A.d = -dot(0.5 * (ta.r + ta.p), A.n); }
  if (tb.a2 == 0.0) { B.n = line_proj_n(tb.p - tb.r, A.n); B.d = -dot(0.5 * (tb.r + tb.p), B.n); }
  return array<Proj, 2>(A, B);
}
fn proj_on(pr: Proj, x: vec3f, n: vec3f) -> vec3f {
  let den = dot(n, pr.n);
  if (abs(den) < 1e-12) { return x; }
  return x + n * (-(dot(x, pr.n) + pr.d) / den);
}

fn sarea(a: vec2f, b: vec2f, q: vec2f) -> f32 { return (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x); }

fn add_nodup(arr: ptr<function, array<vec2f, 10>>, cnt: i32, v: vec2f) -> bool {
  if (cnt > 0) { let d = (*arr)[0] - v; if (dot(d, d) < MEPS * MEPS) { return false; } }
  if (cnt > 1) { let d = (*arr)[cnt - 1] - v; if (dot(d, d) < MEPS * MEPS) { return false; } }
  (*arr)[cnt] = v;
  return true;
}

fn trim_in_place(s0: vec2f, s1: vec2f, lp: ptr<function, array<vec2f, 10>>, cnt0: i32) -> i32 {
  var cnt = cnt0;
  if (cnt < 3) { return cnt; }
  var ia = vec2f(0.0); var ca = -1; var ib = vec2f(0.0); var cb = -1; var keep = false;
  var prev_out = sarea(s0, s1, (*lp)[0]) <= 0.0;
  for (var i = 0; i < cnt; i++) {
    let nx = (i + 1) % cnt;
    let out = sarea(s0, s1, (*lp)[nx]) <= 0.0;
    if (out != prev_out) {
      let a = (*lp)[i]; let b = (*lp)[nx];
      let sa = sarea(s0, s1, a); let sb = sarea(s0, s1, b);
      let t = abs(sa) / abs(sa - sb);
      let x = (1.0 - t) * a + t * b;
      if (ca < 0) { ca = i; keep = !prev_out; ia = x; } else { cb = i; ib = x; }
    }
    prev_out = out;
  }
  if (ca >= 0 && cb >= 0) {
    var li = -1; var ncnt = cnt; var i = 0;
    for (var guard = 0; guard < 24 && i < cnt; guard++) {
      if (keep) { li++; (*lp)[li] = (*lp)[i]; }
      if (i == ca || i == cb) {
        let pt = select(ib, ia, i == ca);
        if (li == i && !keep) {
          li++;
          for (var k = min(ncnt, 9); k > li; k--) { (*lp)[k] = (*lp)[k - 1]; }
          (*lp)[li] = pt;
          ncnt++; i++; cb++; cnt++;
        } else { li++; (*lp)[li] = pt; }
        keep = !keep;
      }
      i++;
    }
    return li + 1;
  }
  return select(cnt, 0, prev_out);
}

fn trim_all(tp: ptr<function, array<vec2f, 10>>, tn: i32, lp: ptr<function, array<vec2f, 10>>, ln: i32) -> i32 {
  if (tn <= 1) { return min(1, ln); }
  if (tn == 2 || ln == 2) {
    // Clip the segment itself; two nonparallel segments meet in at most the witness point.
    var st = (*lp)[0]; var en = (*lp)[1];
    if (tn == 2) { st = (*tp)[0]; en = (*tp)[1]; }
    let dir = en - st;
    let l2 = dot(dir, dir);
    if (l2 <= MEPS * MEPS) { return 0; }
    var lo = 0.0; var hi = 1.0;
    if (tn == 2 && ln == 2) {
      let os = (*lp)[0]; let od = (*lp)[1] - os;
      let cr = dir.x * od.y - dir.y * od.x;
      if (abs(cr) > 1e-6 * sqrt(l2 * dot(od, od))) { return 0; }
      let t0 = dot(os - st, dir) / l2; let t1 = dot((*lp)[1] - st, dir) / l2;
      lo = max(lo, min(t0, t1)); hi = min(hi, max(t0, t1));
    } else {
      let useLoop = tn == 2;
      let pc = select(tn, ln, useLoop);
      for (var i = 0; i < pc; i++) {
        let e0 = select((*tp)[i], (*lp)[i], useLoop);
        let e1 = select((*tp)[(i + 1) % pc], (*lp)[(i + 1) % pc], useLoop);
        let a = sarea(e0, e1, st); let b = sarea(e0, e1, en);
        if (a < 0.0 && b < 0.0) { return 0; }
        if (a < 0.0) { lo = max(lo, a / (a - b)); } else if (b < 0.0) { hi = min(hi, a / (a - b)); }
      }
    }
    if (hi <= lo) { return 0; }
    (*lp)[0] = st + lo * dir; (*lp)[1] = st + hi * dir;
    return 2;
  }
  var c = ln;
  let t0 = (*tp)[0];
  for (var i = 0; i < tn; i++) {
    let s1 = select((*tp)[i + 1], t0, i == tn - 1);
    c = trim_in_place((*tp)[i], s1, lp, c);
  }
  return c;
}

fn remove_zero_edges(lp: ptr<function, array<vec2f, 10>>, cnt: i32) -> i32 {
  if (cnt < 2) { return 0; }
  var w = 0;
  for (var r = 1; r < cnt; r++) {
    let d = (*lp)[r] - (*lp)[w];
    if (dot(d, d) > MEPS * MEPS) { w++; (*lp)[w] = (*lp)[r]; }
  }
  var n = w + 1;
  if (w > 0) { let d = (*lp)[w] - (*lp)[0]; if (dot(d, d) < MEPS * MEPS) { n = w; } }
  return select(n, 0, n < 2);
}

fn calipers(h: ptr<function, array<vec2f, 10>>, n: i32) -> vec4i {
  var p1 = 0; var p3 = 1;
  var d0 = (*h)[0] - (*h)[1];
  var md = dot(d0, d0);
  let te = 1e-3;
  var j = 1;
  for (var i = 0; i < n; i++) {
    let hi = (*h)[i]; let hi1 = (*h)[(i + 1) % n];
    for (var g = 0; g < 16; g++) {
      if (sarea(hi, hi1, (*h)[(j + 1) % n]) > sarea(hi, hi1, (*h)[j])) { j = (j + 1) % n; } else { break; }
    }
    let hj = (*h)[j];
    let a = hi - hj;
    if (dot(a, a) > md * (1.0 + te)) { md = dot(a, a); p1 = i; p3 = j; }
    let b = hi1 - hj;
    if (dot(b, b) > md * (1.0 + te)) { md = dot(b, b); p1 = (i + 1) % n; p3 = j; }
  }
  var p2 = 0; var p4 = 0; var m1 = 0.0; var m2 = 0.0;
  let q1 = (*h)[p1]; let q3 = (*h)[p3];
  for (var i = 0; i < n; i++) {
    let ar = sarea(q1, q3, (*h)[i]);
    if (ar > m1 * (1.0 + te)) { m1 = ar; p2 = i; } else if (-ar > m2 * (1.0 + te)) { m2 = -ar; p4 = i; }
  }
  return vec4i(p1, p2, p3, p4);
}

fn onb(n: vec3f) -> array<vec3f, 2> {
  if (n.z < 0.0) {
    let a = 1.0 / (1.0 - n.z); let b = n.x * n.y * a;
    return array<vec3f, 2>(vec3f(1.0 - n.x * n.x * a, -b, n.x), vec3f(b, n.y * n.y * a - 1.0, -n.y));
  }
  let a = 1.0 / (1.0 + n.z); let b = -n.x * n.y * a;
  return array<vec3f, 2>(vec3f(1.0 - n.x * n.x * a, b, -n.x), vec3f(b, 1.0 - n.y * n.y * a, -n.y));
}

fn plane_supporting(g: Geo, dir: vec3f, d: f32) -> bool {
  let off = dot(dir, gsup(g, dir)) + d;
  return off * off <= MEPS * MEPS * dot(dir, dir);
}

// Manifold of A (frame of the computation) and B (pose rq, rt in A's frame) from the witnesses
// wa, wb and normal n (A to B). Up to four polygon points, then the deepest witness contact.
struct Man { p: array<vec3f, 5>, d: array<f32, 5>, n: u32 };
fn build_manifold(ga: Geo, gb: Geo, rq: vec4f, rt: vec3f, wa: vec3f, wb: vec3f, n: vec3f) -> Man {
  var out: Man;
  out.n = 0u;
  var fna = n;
  if (ga.t == GT_CYL && gb.t == GT_CYL && ga.s.z == 0.0 && gb.s.z == 0.0) {
    let axb = qrot(rq, vec3f(0.0, 0.0, 1.0));
    let ro = vec3f(rt.x, rt.y, 0.0);
    if (axb.x * axb.x + axb.y * axb.y <= 1e-12 && abs(rt.z) < ga.s.y + gb.s.y && dot(ro, ro) > 1e-20) {
      let rn = normalize(ro);
      if (dot(n, rn) >= COS_TILT) { fna = rn; }
    }
  }
  let tb = onb(n);
  let pa = planar_geo(ga); let pb = planar_geo(gb);
  let center = 0.5 * (wa + wb);
  var A: array<vec2f, 10>; var B: array<vec2f, 10>;
  var ac = 0; var bc = 0;
  var ta = Trk(vec3f(0.0), vec3f(0.0), vec3f(0.0), 0.0, false); var tbk = ta;
  let lnb = qinvrot(rq, -n); let lfb = qinvrot(rq, -fna);
  let lta = qinvrot(rq, -tb[0]); let ltb = qinvrot(rq, -tb[1]);
  ${
    C.HAS_HULL_ADJ
      ? `var seed_a = 0u; if (ga.t == GT_CONVEX) { seed_a = hull_edge_seed(ga.h); }
  var seed_b = 0u; if (gb.t == GT_CONVEX) { seed_b = hull_edge_seed(gb.h); }`
      : ''
  }
  for (var e = 0u; e < 5u; e++) {
    let cs = PENT[e] * SIN_TILT;
    let dir_a = n * COS_TILT + cs.x * tb[0] + cs.y * tb[1];
    ${
      C.HAS_HULL_ADJ
        ? `var x: vec3f;
    if (ga.t == GT_CONVEX) { x = support_hull_hillclimb(ga.h, dir_a, &seed_a); } else { x = fsup(ga, dir_a, fna); }`
        : `let x = fsup(ga, dir_a, fna);`
    }
    let xa = x - center;
    if (add_nodup(&A, ac, vec2f(dot(tb[0], xa), dot(tb[1], xa)))) { ac++; ta = trk_add(ta, x, u32(ac - 1), pa); }
    let dir_b = lnb * COS_TILT + cs.x * lta + cs.y * ltb;
    ${
      C.HAS_HULL_ADJ
        ? `var lb_s: vec3f;
    if (gb.t == GT_CONVEX) { lb_s = support_hull_hillclimb(gb.h, dir_b, &seed_b); } else { lb_s = fsup(gb, dir_b, lfb); }`
        : `let lb_s = fsup(gb, dir_b, lfb);`
    }
    let y = qrot(rq, lb_s) + rt;
    let yb = y - center;
    if (add_nodup(&B, bc, vec2f(dot(tb[0], yb), dot(tb[1], yb)))) { bc++; tbk = trk_add(tbk, y, u32(bc - 1), pb); }
  }
  var cnt = 0u; var ndot = 0.0;
  if (ac >= 2 && bc >= 2 && !(pa && !trk_anchor(ta, wa)) && !(pb && !trk_anchor(tbk, wb))) {
    let pr = make_proj(ta, wa, tbk, wb, n);
    var ok = abs(dot(n, pr[0].n)) >= COS_TILT && abs(dot(n, pr[1].n)) >= COS_TILT;
    if (ok && pa && (ta.a2 == 0.0 || dot(cross(n, pr[0].n), cross(n, pr[0].n)) > 0.0)) {
      let flip = dot(pr[0].n, n) < 0.0;
      ok = plane_supporting(ga, select(pr[0].n, -pr[0].n, flip), select(pr[0].d, -pr[0].d, flip));
    }
    if (ok && pb && (tbk.a2 == 0.0 || dot(cross(n, pr[1].n), cross(n, pr[1].n)) > 0.0)) {
      let flip = dot(pr[1].n, n) > 0.0;
      let db = select(pr[1].n, -pr[1].n, flip); let dd = select(pr[1].d, -pr[1].d, flip);
      ok = plane_supporting(gb, qinvrot(rq, db), dd + dot(db, rt));
    }
    if (ok) {
      ndot = abs(dot(pr[0].n, pr[1].n));
      var lc = remove_zero_edges(&B, trim_all(&A, ac, &B, bc));
      if (lc > 1) {
        var idx = vec4i(0, 1, 2, 3);
        if (lc > 4) { idx = calipers(&B, lc); lc = 4; }
        for (var i = 0; i < lc; i++) {
          let q = B[idx[i]];
          let pl = q.x * tb[0] + q.y * tb[1] + center;
          let a = proj_on(pr[0], pl, n); let b = proj_on(pr[1], pl, n);
          out.p[cnt] = 0.5 * (a + b); out.d[cnt] = dot(b - a, n); cnt++;
        }
      } else { ndot = 0.0; }
    }
  }
  if (ndot < COS_DEEP || cnt == 0u) {
    out.p[cnt] = 0.5 * (wa + wb); out.d[cnt] = dot(wb - wa, n); cnt++;
  }
  out.n = cnt;
  return out;
}

fn is_discrete(t: u32) -> bool { return t == GT_BOX || t == GT_CONVEX || t == GT_PLANE; }

// The collision paths only queue the manifold; main builds it once, so the compiler keeps one copy.
struct GenJob { on: bool, sa: u32, sb: u32, ga: Geo, gb: Geo, pa: vec3f, qa: vec4f, rq: vec4f, rt: vec3f, wa: vec3f, wb: vec3f, n: vec3f, thresh: f32 };
var<private> job: GenJob;
fn gen_emit(sa: u32, sb: u32, ga: Geo, gb: Geo, pa: vec3f, qa: vec4f, rq: vec4f, rt: vec3f,
            wa: vec3f, wb: vec3f, n: vec3f, thresh: f32) {
  job = GenJob(true, sa, sb, ga, gb, pa, qa, rq, rt, wa, wb, n, thresh);
}
// Build, post-process (Minkowski radius, axial rolling) and emit the generic manifold of shapes
// sa (A, pose pa/qa of the computation frame) and sb (pose rq/rt in that frame).
fn gen_run(sa: u32, sb: u32, ga: Geo, gb: Geo, pa: vec3f, qa: vec4f, rq: vec4f, rt: vec3f,
           wa: vec3f, wb: vec3f, n: vec3f, thresh: f32) {
  let m = build_manifold(ga, gb, rq, rt, wa, wb, n);
  let nw = qrot(qa, n);
  let ra = select(0.0, statF[SF_SHAPE + sa * 7u + 6u].y, ga.t == GT_SPHERE || ga.t == GT_CAPSULE);
  let rb = select(0.0, statF[SF_SHAPE + sb * 7u + 6u].y, gb.t == GT_SPHERE || gb.t == GT_CAPSULE);
  let axA = ga.t == GT_CYL || ga.t == GT_CONE; let axB = gb.t == GT_CYL || gb.t == GT_CONE;
  var roll = false; var rpos = vec3f(0.0); var rn = vec3f(0.0);
  if ((is_discrete(ga.t) && axB) || (is_discrete(gb.t) && axA)) {
    let onB = is_discrete(ga.t) && axB;
    let ax = select(qrot(qa, vec3f(0.0, 0.0, 1.0)), qrot(qmul(qa, rq), vec3f(0.0, 0.0, 1.0)), onB);
    let an = select(-nw, nw, onB);
    // Cones are not ported; cylinders roll when the axis is within 2 degrees of the tangent plane.
    if (abs(dot(ax, an)) <= SIN_TILT) {
      roll = true;
      rpos = select(pa, pa + qrot(qa, rt), onB);
      rn = normalize(cross(ax, an));
    }
  }
  let base = hash_u32(sa * 7919u + sb * 104729u);
  wstaged_n = 0u;
  for (var i = 0u; i < m.n; i++) {
    var p = pa + qrot(qa, m.p[i]) + nw * (0.5 * ra) - nw * (0.5 * rb);
    let d = m.d[i] - ra - rb;
    if (roll) { p = p - rn * dot(p - rpos, rn); }
    if (d > thresh) { continue; }
    stage_contact(p, nw, d, hash_u32(base ^ (i * 0x9e3779b1u + 0x51u)));
  }
  flush_staged(sa, sb);
}

// Witnesses on the supporting planes along n, inside both hulls as MPR's are: B's support point when
// it lies over A (preferred when A holds the reference face), else A's. A tie-broken support corner
// of the larger shape can sit outside the overlap.
fn hull_out(h: u32, x: vec3f) -> f32 {
  var m = -1e30;
  for (var f = 0u; f < hnf(h); f++) { let pl = fplane(hfo(h) + f); m = max(m, dot(pl.xyz, x) - pl.w); }
  return m;
}
// Point where o + t n meets the face of hull h most aligned with n (hull frame), or the plane through
// support point s normal to n when that tilted face would misstate the depth (deep overlap).
fn ray_face(h: u32, o: vec3f, n: vec3f, s: vec3f) -> vec3f {
  var best = -2.0; var pl = vec4f(0.0);
  for (var f = 0u; f < hnf(h); f++) { let q = fplane(hfo(h) + f); if (dot(q.xyz, n) > best) { best = dot(q.xyz, n); pl = q; } }
  let x = o + n * ((pl.w - dot(pl.xyz, o)) / dot(pl.xyz, n));
  if (abs(dot(x - s, n)) > WITNESS_TOL) { return o + n * dot(s - o, n); }
  return x;
}
fn sup_witness(ga: Geo, gb: Geo, rq: vec4f, rt: vec3f, n: vec3f, refA: bool) -> array<vec3f, 2> {
  let sA = gsup(ga, n);
  let lb = gsup(gb, qinvrot(rq, -n));
  let sB = qrot(rq, lb) + rt;
  let wb = array<vec3f, 2>(ray_face(ga.h, sB, n, sA), sB);
  let wa = array<vec3f, 2>(sA, qrot(rq, ray_face(gb.h, qinvrot(rq, sA - rt), qinvrot(rq, -n), lb)) + rt);
  let ob = max(hull_out(ga.h, wb[0]), hull_out(gb.h, qinvrot(rq, wb[1] - rt)));
  let oa = max(hull_out(ga.h, wa[0]), hull_out(gb.h, qinvrot(rq, wa[1] - rt)));
  if ((refA && !(oa < ob - 1e-6)) || (!refA && ob < oa - 1e-6)) { return wb; }
  return wa;
}

// Hull pair from SAT: edge axis or reference face, then Newton's manifold.
fn sat_generic(sa: u32, sb: u32, ha: u32, hb: u32, pa: vec3f, qa: vec4f, rBA: vec4f, tBA: vec3f,
               thresh: f32, fa: FaceQ, fb: FaceQ, eq: EdgeQ) {
  let ga = geo(sa); let gb = geo(sb);
  // Least-penetrating axis wins, as in Newton's MPR; the tolerance only breaks ties toward faces.
  if (eq.sep > max(fa.sep, fb.sep) + SAT_TIE) {
    let c = closest_seg(eq.a0, eq.a1, eq.b0, eq.b1);
    gen_emit(sa, sb, ga, gb, pa, qa, rBA, tBA, c[0], c[1], eq.axis, thresh);
    return;
  }
  let refA = !(fb.sep > fa.sep + SAT_TIE);
  let n = select(-qrot(rBA, fplane(hfo(hb) + fb.face).xyz), fplane(hfo(ha) + fa.face).xyz, refA);
  let w = sup_witness(ga, gb, rBA, tBA, n, refA);
  gen_emit(sa, sb, ga, gb, pa, qa, rBA, tBA, w[0], w[1], n, thresh);
}

// Planar support against a convex hull: keep the deepest vertex, then spread up to 3 more
// contacts over the near support patch. Includes df8a180 fix (tangent-plane extent floor on
// depth_scale so zero-gap shapes do not cluster contacts on one side of a slightly tilted face).
fn hull_on_plane(sa: u32, sb: u32, hull: u32, pa: vec3f, pb: vec3f, qb: vec4f, n: vec3f, thresh: f32, face: u32) {
  let local_n = qinvrot(qb, n);
  let offset = dot(pb - pa, n);
  let deepest = support_min(hull, local_n) + offset;
  if (deepest > thresh) { return; }
  let half_extent = statF[SF_HAABB + hull * 2u + 1u].xyz;
  let tangent_extent = sqrt(max(0.0, dot(half_extent * half_extent, vec3f(1.0) - local_n * local_n)));
  let depth_scale = max(MEPS, max(0.1 * (statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w), 0.02 * tangent_extent));
  let key = hash_u32(hash_u32(sa * 7919u + sb * 104729u) + face * 149u);
  var selected: array<u32, 4>;
  var projections: array<vec3f, 4>;
  let nv = hnv(hull);
  wstaged_n = 0u;
  for (var count = 0u; count < 4u; count++) {
    var best = -1e30;
    var winner = 0xffffffffu;
    var projection = vec3f(0.0);
    for (var i = 0u; i < nv; i++) {
      let v = hv(hull, i);
      let height = dot(local_n, v);
      let gap = height + offset;
      if (gap > thresh) { continue; }
      let tangent = v - height * local_n;
      var score = select(1e30, -gap, count == 0u);
      var dup = false;
      for (var j = 0u; j < count; j++) {
        if (i == selected[j]) { dup = true; break; }
        let delta = tangent - projections[j];
        score = min(score, dot(delta, delta));
      }
      if (dup) { continue; }
      if (count != 0u) {
        let depth_weight = 1.0 + max(0.0, gap - deepest) / depth_scale;
        score = score / (depth_weight * depth_weight);
      }
      if (score > best) { best = score; winner = i; projection = tangent; }
    }
    if (winner == 0xffffffffu || (count != 0u && best <= MEPS * MEPS)) { break; }
    selected[count] = winner;
    projections[count] = projection;
    let sv = hv(hull, winner);
    let gap = dot(local_n, sv) + offset;
    let pt = pb + qrot(qb, sv) - 0.5 * gap * n;
    stage_contact(pt, n, gap, hash_u32(key ^ (winner + 0x6f584175u)));
  }
  flush_staged(sa, sb);
}

fn hull_over_face(support: u32, face: u32, hull: u32, rq: vec4f, rt: vec3f, normal: vec3f) -> bool {
  let sr = fstart(face); let cr = fcount(face);
  for (var k = 0u; k < cr; k++) {
    let a = hv(support, fvert(sr + k));
    let b = hv(support, fvert(sr + (k + 1u) % cr));
    let outward = cross(b - a, normal);
    if (dot(rt - a, outward) + support_max(hull, qinvrot(rq, outward)) > 0.0) { return false; }
  }
  return true;
}

fn shape_fixed(s: u32) -> bool {
  let b = i32(statF[SF_SHAPE + s * 7u].x);
  return b < 0 || body_kind(b) == 3u || (body_flags(b) & 1u) != 0u;
}

// Workgroup contact staging (PR #85): batch contact writes for one manifold with a single atomicAdd.
struct StagedContact { p: vec3f, phi: f32, n: vec3f, key: u32 };
var<workgroup> wstaged: array<StagedContact, 8>;
var<workgroup> wstaged_n: u32;

fn stage_contact(p: vec3f, n: vec3f, phi: f32, key: u32) {
  let idx = wstaged_n;
  if (idx < 8u) {
    wstaged[idx] = StagedContact(p, phi, n, key);
    wstaged_n = idx + 1u;
  }
}

fn flush_staged(sa: u32, sb: u32) {
  let cnt = wstaged_n;
  if (cnt == 0u) { return; }
  let ba = i32(statF[SF_SHAPE + sa * 7u].x);
  let bb = i32(statF[SF_SHAPE + sb * 7u].x);
  let ma = statF[SF_SHAPE + sa * 7u + 4u]; let mb = statF[SF_SHAPE + sb * 7u + 4u];
  let mu = sliding_mu(sa, sb);
  let art_c = (ba >= 0 && body_kind(ba) >= 2u) || (bb >= 0 && body_kind(bb) >= 2u);
  var mt = 0.0; var mr = 0.0;
  if (art_c) {
    if (ANG_ART == 1u) { mt = combine(ma.y, mb.y, FRICTION_COMBINE); mr = combine(ma.z, mb.z, FRICTION_COMBINE); }
  } else {
    mt = max(select(0.0, ma.y, ma.w >= 4.0), select(0.0, mb.y, mb.w >= 4.0));
    mr = max(select(0.0, ma.z, ma.w >= 6.0), select(0.0, mb.z, mb.w >= 6.0));
    if (F_FR_MUT >= 0.0) { mt = F_FR_MUT; }
    if (F_FR_MUR >= 0.0) { mr = F_FR_MUR; }
  }
  let tr = select(0.0, max(statF[SF_SHAPE + sa * 7u + 3u].w, statF[SF_SHAPE + sb * 7u + 3u].w), art_c);
  let mat = vec3f(combine(clamp(ma.x, 0.0, 1.0), clamp(mb.x, 0.0, 1.0), RESTITUTION_COMBINE), mt, mr);
  var a = ba; var b = bb;
  var flip_n = false;
  var shape_mu = vec2f(statF[SF_SHAPE + sa * 7u].z, statF[SF_SHAPE + sb * 7u].z);
  if (a > b) { a = bb; b = ba; flip_n = true; shape_mu = shape_mu.yx; }
  let ka = statF[SF_SHAPE + sa * 7u + 5u].x; let kb = statF[SF_SHAPE + sb * 7u + 5u].x;
  let kc = select(0.0, ka * kb / (ka + kb), ka > 0.0 && kb > 0.0);
  var ga = statF[SF_SHAPE + sa * 7u + 5u].z; var gb = statF[SF_SHAPE + sb * 7u + 5u].z;
  if (ba > bb) { let t = ga; ga = gb; gb = t; }
  let kd_sum = statF[SF_SHAPE + sa * 7u + 5u].y + statF[SF_SHAPE + sb * 7u + 5u].y;
  let base_k = atomicAdd(&counters[1], cnt);
  for (var i = 0u; i < cnt; i++) {
    let k = base_k + i;
    if (k >= MAXC) { break; }
    let c = wstaged[i];
    let nn = select(c.n, -c.n, flip_n);
    contacts[MAXC * 5u + k] = vec4f(shape_mu, mu, 0.0);
    contacts[k * 5u] = vec4f(c.p, c.phi);
    contacts[k * 5u + 1u] = vec4f(nn, mu);
    contacts[k * 5u + 2u] = vec4f(f32(a), f32(b), f32(c.key & 0xffffu), f32(c.key >> 16u));
    contacts[k * 5u + 3u] = vec4f(mat, tr);
    contacts[k * 5u + 4u] = vec4f(kc, kd_sum, ga, gb);
  }
}

var<workgroup> rsep: array<f32, NLANE>;
var<workgroup> rface: array<u32, NLANE>;
var<workgroup> wbest: vec2f;
var<workgroup> wedge: EdgeQ;
${hasPrim ? 'var<workgroup> wseg: SegQ;\n' : ''}
fn reduce_face(lane: u32, q: FaceQ) -> FaceQ {
  rsep[lane] = q.sep; rface[lane] = q.face;
  workgroupBarrier();
  if (lane == 0u) {
    var b = 0u;
    for (var k = 1u; k < NLANE; k++) { if (rsep[k] > rsep[b]) { b = k; } }
    wbest = vec2f(rsep[b], f32(rface[b]));
  }
  let r = workgroupUniformLoad(&wbest);
  return FaceQ(r.x, u32(r.y));
}
${
  hasPrim
    ? `
// Capsule (shape c, world pose pc/qc) against hull shape h (pose wp/wq): witnesses and normal in the
// hull frame, the manifold in the capsule's frame.
fn capsule_generic(c: u32, h: u32, pc: vec3f, qc: vec4f, wp: vec3f, wq: vec4f, wc: vec3f, wh: vec3f, nh: vec3f, thresh: f32) {
  if (dot(wh - wc, nh) - statF[SF_SHAPE + c * 7u + 6u].y > thresh) { return; }
  let rq = qmul(qconj(qc), wq); let rt = qinvrot(qc, wp - pc);
  gen_emit(c, h, geo(c), geo(h), pc, qc, rq, rt, qrot(rq, wc) + rt, qrot(rq, wh) + rt, qrot(rq, nh), thresh);
}
`
    : ''
}${
        hasLargeHull
          ? `
// Large hulls: MPR's normal, reference side from face alignment.
fn mpr_generic(sa: u32, sb: u32, ha: u32, hb: u32, pa: vec3f, qa: vec4f, rBA: vec4f, tBA: vec3f, thresh: f32, n: vec3f) {
  var alA = -2.0;
  for (var f = 0u; f < hnf(ha); f++) { alA = max(alA, dot(fplane(hfo(ha) + f).xyz, n)); }
  var alB = -2.0;
  for (var f = 0u; f < hnf(hb); f++) { alB = max(alB, -dot(qrot(rBA, fplane(hfo(hb) + f).xyz), n)); }
  let ga = geo(sa); let gb = geo(sb);
  let w = sup_witness(ga, gb, rBA, tBA, n, alA >= alB);
  gen_emit(sa, sb, ga, gb, pa, qa, rBA, tBA, w[0], w[1], n, thresh);
}
`
          : ''
      }
`
    : ''
}
${sdfWGSL(C)}
${C.WORLDS > 1 ? 'var<workgroup> wlive: u32;\n' : ''}@compute @workgroup_size(${C.HAS_SDF ? 64 : 32})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
${
  C.WORLDS > 1
    ? `  // The dispatch covers the world with the most pairs.
  if (lane == 0u) { wlive = select(0u, 1u, wid.x < min(atomicLoad(&counters[0]), MAXP)); }
  if (workgroupUniformLoad(&wlive) == 0u) { return; }
`
    : ''
}  narrow_pair(wid.x, lane);
${
  hasHulls
    ? `  if (job.on) {
    let j = job;
    gen_run(j.sa, j.sb, j.ga, j.gb, j.pa, j.qa, j.rq, j.rt, j.wa, j.wb, j.n, j.thresh);
  }
`
    : ''
}}

fn narrow_pair(pi: u32, lane: u32) {
  let pr0 = pairs[pi];
  // Newton's pair order: shape A has the lower geometry type.
  let swp = geo_type(pr0.x) > geo_type(pr0.y);
  let sa = select(pr0.x, pr0.y, swp); let sb = select(pr0.y, pr0.x, swp);
  let pa = poses[P_SHAPE + sa * 2u].xyz; let qa = poses[P_SHAPE + sa * 2u + 1u];
  let pb = poses[P_SHAPE + sb * 2u].xyz; let qb = poses[P_SHAPE + sb * 2u + 1u];
  // Newton's detection margin: the shapes' gaps.
  let thresh = min(statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w, F_GAP_GATE);
  let ka = shape_prim(sa); let kb = shape_prim(sb);
  ${
    C.HAS_SDF
      ? `// Brick-sparse MeshSDF narrowphase dispatch (GT_MESH == 8).
  let is_ma = geo_type(sa) == GT_MESH;
  let is_mb = geo_type(sb) == GT_MESH;
  if (uniform_bool(lane, is_ma || is_mb)) {
    if (uniform_bool(lane, is_ma && is_mb)) {
      // Enqueue MeshSDF-vs-MeshSDF pairs into sched[SDF_PAIR_OFF..] for 64-workgroup parallel narrowSdf.
      if (lane == 0u) { wsdf_unif = atomicAdd(&counters[2], 1u); }
      let slot = workgroupUniformLoad(&wsdf_unif);
      if (slot < SDF_MAX_PAIRS) {
        if (lane == 0u) {
          atomicStore(&sched[SDF_PAIR_OFF + slot * 2u], sa);
          atomicStore(&sched[SDF_PAIR_OFF + slot * 2u + 1u], sb);
        }
        for (var i = lane; i < SDF_SLOTS; i += NLANE) {
          atomicStore(&sched[SDF_SCORE_OFF + slot * SDF_SLOTS + i], 0u);
        }
        return;
      }
${needSdfFallback ? '      sdf_vs_sdf(sa, sb, pa, qa, pb, qb, thresh, lane);\n' : ''}      return;
    }
    let flip = is_mb;
${
  hasPrim
    ? `    let other_gt = select(geo_type(sb), geo_type(sa), flip);
    if (uniform_bool(lane, other_gt == GT_SPHERE || other_gt == GT_CAPSULE)) {
      sdf_vs_sphere_capsule(sa, sb, pa, qa, pb, qb, thresh, flip, lane);
      return;
    }
`
    : ''
}    sdf_vs_convex(sa, sb, pa, qa, pb, qb, thresh, flip, lane);
    return;
  }`
      : ''
  }
  if (uniform_bool(lane, ka.x == 4.0 || kb.x == 4.0)) {
    if (lane == 0u) {
${hasHulls ? '      let hb = u32(statF[SF_SHAPE + sb * 7u].y);\n      if (geo_type(sb) == GT_CONVEX) { hull_on_plane(sa, sb, hb, pa, pb, qb, qrot(qa, vec3f(0.0, 0.0, 1.0)), thresh, 0u); }\n      else { plane_contacts(sa, sb, pa, qa, pb, qb, thresh, false); }\n' : '      plane_contacts(sa, sb, pa, qa, pb, qb, thresh, false);\n'}    }
    return;
  }
${
  hasPrim
    ? `  if (uniform_bool(lane, ka.x != 0.0 && kb.x != 0.0)) {
    if (lane == 0u) { prim_prim(sa, sb, pa, qa, pb, qb, thresh); }
    return;
  }
`
    : ''
}${
      hasHulls
        ? `  let ha = u32(statF[SF_SHAPE + sa * 7u].y);
  let hb = u32(statF[SF_SHAPE + sb * 7u].y);
  let rBA = qmul(qconj(qa), qb); let tBA = qinvrot(qa, pb - pa);
  let rAB = qconj(rBA); let tAB = qinvrot(qb, pa - pb);
${
  hasPrim
    ? `  if (uniform_bool(lane, ka.x != 0.0 || kb.x != 0.0)) {
    // One primitive against a hull: work in the hull's frame.
    let flip = ka.x != 0.0;
    let hs = select(sa, sb, flip); let ps = select(sb, sa, flip);
    let h = select(ha, hb, flip);
    let pr = select(kb, ka, flip);
    let rq = select(rBA, rAB, flip); let rt = select(tBA, tAB, flip);
    let u = qrot(rq, vec3f(0.0, 0.0, pr.z));
    let e0 = rt - u; let e1 = rt + u;
    let fq = reduce_face(lane, face_query_seg(h, e0, e1, pr.y, lane));
    if (uniform_bool(lane, fq.sep > thresh)) { return; }
    let wp = select(pa, pb, flip); let wq = select(qa, qb, flip);
    // A capsule core crossing a face plane can still miss the hull past an edge.
    if (uniform_bool(lane, fq.sep + pr.y > 1e-6 || (pr.x == 2.0 && !seg_hits_hull(h, e0, e1)))) {
      // Core outside the hull: face planes alone overstate overlap beside edges, so use the
      // exact closest features.
      let mine = seg_hull_query(h, e0, e1, lane);
      rsep[lane] = mine.d2;
      workgroupBarrier();
      if (lane == 0u) {
        var b = 0u;
        for (var k = 1u; k < NLANE; k++) { if (rsep[k] < rsep[b]) { b = k; } }
        rface[0] = b;
      }
      workgroupBarrier();
      if (lane == rface[0]) { wseg = mine; }
      workgroupBarrier();
      if (lane == 0u && pr.x == 2.0) {
        let q = wseg;
        let d = sqrt(q.d2);
        if (d >= 1e-9) {
          let nh = (q.ph - q.ps) / d;
          capsule_generic(ps, hs, select(pb, pa, flip), select(qb, qa, flip), wp, wq, q.ps + nh * 1e-4, q.ph, nh, thresh);
        }
      } else if (lane == 0u) {
        let q = wseg;
        let d = sqrt(q.d2);
        let phi = d - pr.y;
        let n = (q.ps - q.ph) / max(d, 1e-9);
        if (phi > thresh || d < 1e-9) {
        } else if (dot(n, fplane(hfo(h) + fq.face).xyz) > 0.999) {
          seg_on_face(hs, ps, h, fq.face, e0, e1, pr.y, wp, wq, thresh, flip);
        } else {
          let sa2 = select(hs, ps, flip); let sb2 = select(ps, hs, flip);
          let nw = qrot(wq, n);
          let key = hash_u32(hash_u32(sa2 * 7919u + sb2 * 104729u) ^ (q.face * 131u + q.kind * 17u + 0x9e37u));
          emit(sa2, sb2, wp + qrot(wq, q.ph + n * (0.5 * phi)), select(nw, -nw, flip), phi, key);
        }
      }
      return;
    }
    if (lane == 0u && pr.x == 2.0) {
      // Core inside the hull: deeper endpoint against the least-penetrated face.
      let pl = fplane(hfo(h) + fq.face);
      let x = select(e1, e0, dot(pl.xyz, e0) <= dot(pl.xyz, e1));
      capsule_generic(ps, hs, select(pb, pa, flip), select(qb, qa, flip), wp, wq, x - pl.xyz * 1e-4,
                      x - pl.xyz * (dot(pl.xyz, x) - pl.w), -pl.xyz, thresh);
    } else if (lane == 0u) {
      seg_on_face(hs, ps, h, fq.face, e0, e1, pr.y, wp, wq, thresh, flip);
    }
    return;
  }
`
    : ''
}${
            hasLargeHull
              ? `  let small = uniform_bool(lane, hnv(ha) <= 16u && hnv(hb) <= 16u);
  var m_large = vec4f(0.0, 0.0, 1.0, -1.0);
  if (!small) {
    // Fast bounding-sphere + 6-axis OBB pre-reject before MPR / vertex buffer reads (PR #85).
    let ha_c = statF[SF_HAABB + ha * 2u].xyz; let ha_h = statF[SF_HAABB + ha * 2u + 1u].xyz;
    let hb_c = statF[SF_HAABB + hb * 2u].xyz; let hb_h = statF[SF_HAABB + hb * 2u + 1u].xyz;
    let rot = qmat(rBA);
    let d = rot * hb_c + tBA - ha_c;
    let ra = length(ha_h); let rb = length(hb_h);
    let pad = max(thresh, 0.0) + 1e-5 * (1.0 + ra + rb);
    let r_sum = ra + rb + pad;
    var obb_sep = dot(d, d) > r_sum * r_sum;
    if (!obb_sep) {
      let ar0 = abs(rot[0]); let ar1 = abs(rot[1]); let ar2 = abs(rot[2]);
      let b_in_a = ar0 * hb_h.x + ar1 * hb_h.y + ar2 * hb_h.z;
      let d_in_b = vec3f(dot(rot[0], d), dot(rot[1], d), dot(rot[2], d));
      let a_in_b = vec3f(dot(ar0, ha_h), dot(ar1, ha_h), dot(ar2, ha_h));
      obb_sep = any(abs(d) > ha_h + b_in_a + vec3f(pad)) || any(abs(d_in_b) > hb_h + a_in_b + vec3f(pad));
    }
    if (uniform_bool(lane, obb_sep)) { return; }
    // Fast O(V_A + V_B) MPR early rejection before O(F_A * V_B + F_B * V_A) face queries.
    m_large = mpr(ha, hb, rBA, tBA, 0.5 * max(thresh, 0.0), lane);
    let has_fixed = uniform_bool(lane, shape_fixed(sa) || shape_fixed(sb));
    if (!has_fixed && uniform_bool(lane, m_large.w < 0.0)) { return; }
  }
`
              : ''
          }  var fa = FaceQ(-1e30, 0u);
  var fb = FaceQ(-1e30, 0u);
  for (var fs = 0u; fs < 2u; fs++) {
    let fq_i = reduce_face(lane, face_query(select(ha, hb, fs == 1u), select(hb, ha, fs == 1u), select(rBA, rAB, fs == 1u), select(tBA, tAB, fs == 1u), lane, thresh));
    if (uniform_bool(lane, fq_i.sep > thresh)) { return; }
    if (fs == 0u) { fa = fq_i; } else { fb = fq_i; }
  }
  // Fixed planar support face shortcut (uses hull_on_plane with df8a180 fix).
  let fix_a = shape_fixed(sa); let fix_b = shape_fixed(sb);
  if (uniform_bool(lane, (fix_a != fix_b) && (geo_type(select(sb, sa, fix_b)) == GT_CONVEX))) {
    let flip_sup = fix_b;
    let sup_h = select(ha, hb, flip_sup);
    let dyn_h = select(hb, ha, flip_sup);
    var fq = fa; var other_f = fb;
    if (flip_sup) { fq = fb; other_f = fa; }
    let fidx = hfo(sup_h) + fq.face;
    let fpl = fplane(fidx);
    let rq_s = select(rBA, rAB, flip_sup);
    let rt_s = select(tBA, tAB, flip_sup);
    let use_plane = fq.sep >= other_f.sep - SAT_TIE && hull_over_face(sup_h, fidx, dyn_h, rq_s, rt_s, fpl.xyz);
    if (uniform_bool(lane, use_plane)) {
      if (lane == 0u) {
        let sup_p = select(pa, pb, flip_sup); let sup_q = select(qa, qb, flip_sup);
        let dyn_p = select(pb, pa, flip_sup); let dyn_q = select(qb, qa, flip_sup);
        let wn = qrot(sup_q, fpl.xyz);
        hull_on_plane(select(sa, sb, flip_sup), select(sb, sa, flip_sup), dyn_h, sup_p + fpl.w * wn, dyn_p, dyn_q, wn, thresh, fq.face + 1u);
      }
      return;
    }
  }
  var eq = EdgeQ(-1e30, vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), 0u);
  var do_sat = true;
${
  hasLargeHull
    ? `  if (!small) {
    // Face-only SAT misjudges edge contacts on large hulls; reuse MPR's normal instead, unless a face
    // axis separates the hulls better (MPR can take the far side of a thin wall in deep overlap).
    do_sat = false;
    if (lane == 0u && m_large.w >= 0.0) {
      let n = -m_large.xyz;
      let sep = dot(n, tBA) + support_min(hb, qinvrot(rBA, n)) - support_max(ha, n);
      if (max(fa.sep, fb.sep) > sep + 1e-4) {
        do_sat = true;
      } else {
        mpr_generic(sa, sb, ha, hb, pa, qa, rBA, tBA, thresh, n);
      }
    }
  } else {`
    : '  {'
}
    let mine = edge_query(ha, hb, rBA, tBA, lane);
    rsep[lane] = mine.sep;
    workgroupBarrier();
    if (lane == 0u) {
      var b = 0u;
      for (var k = 1u; k < NLANE; k++) { if (rsep[k] > rsep[b]) { b = k; } }
      rface[0] = b;
    }
    workgroupBarrier();
    if (lane == rface[0]) { wedge = mine; }
    eq = workgroupUniformLoad(&wedge);
    if (uniform_bool(lane, eq.sep > thresh)) { return; }
  }
  if (lane == 0u && do_sat) { sat_generic(sa, sb, ha, hb, pa, qa, rBA, tBA, thresh, fa, fb, eq); }
`
        : ''
    }}
`
  );
}

// ---------------------------------------------------------------------------
// Multi-workgroup MeshSDF-vs-MeshSDF narrowphase (64 workgroups x 128 threads):
//   - Tile-strided with running phase offset so all 64 workgroups saturate the GPU across both
//     mesh sides and multiple SDF pairs simultaneously.
//   - Pre-cull tight mesh AABB bounding-sphere check (1 mat3 mul on midpoint) BEFORE any SDF read.
//   - Fast distance-only coalesced brick-sparse SDF midpoint cull.
//   - Deterministic 4-word bitmask cooperative workgroup compaction (128-wide lockstep Brent +
//     6-tap central-difference gradient drain at near-100% SIMD occupancy).
//   - Local 100-slot tiered icosahedron reduction followed by single-atomicMax lock-free merge
//     into sched[SDF_SCORE_OFF / SDF_KEY_OFF].
export function narrowSdfWGSL(C) {
  if (!C.HAS_SDF) {
    return '@compute @workgroup_size(1)\nfn main() {}\n';
  }
  return (
    (C.SG32 ? 'enable subgroups;\n' : '') +
    HEADER(C, ['statF', 'statU', 'poses', 'counters', 'sched', 'scratch']) +
    sdfCoreWGSL(C) +
    'const SDF_WG: u32 = 128u;\n' +
    sdfReductionBinsWGSL('SDF_WG') +
    /* wgsl */ `
var<workgroup> w_pair: vec2u;
var<workgroup> w_q_edge: array<u32, 256>;
var<workgroup> w_q_mid: array<f32, 256>;
${C.SG32 ? 'var<workgroup> w_mask4: array<u32, 4>;' : 'var<workgroup> w_mask4: array<atomic<u32>, 4>;'}
var<workgroup> w_has_tie: atomic<u32>;
var<workgroup> sdf_win_p: array<vec4f, 100>;
var<workgroup> sdf_win_n: array<vec4f, 100>;

// Register-only lockstep commit: each lane that offered to bin checks its 5 slots directly
// (at most one lane matches packed local_id per slot -> zero races, zero 512-slot SRAM!).
fn sdf_commit_wave_winner(
  offered: bool, bin: u32, my_local_id: u32, id: u32, cp: vec3f, gap: f32, nab: vec3f, lane: u32
) {
  workgroupBarrier();
  if (offered) {
    let base = bin * (SDF_SPATIAL_DIRS + 1u);
    for (var d = 0u; d <= SDF_SPATIAL_DIRS; d++) {
      let slot = base + d;
      let packed = atomicLoad(&sdf_bins[slot]);
      if (packed != 0u && ((SDF_BLOCK - 1u) - (packed & (SDF_BLOCK - 1u))) == my_local_id) {
        let rank = packed >> 10u;
        if (rank > sdf_win_rank[slot] || (rank == sdf_win_rank[slot] && id < sdf_win_key[slot])) {
          sdf_win_rank[slot] = rank;
          sdf_win_key[slot] = id;
          sdf_win_p[slot] = vec4f(cp, gap);
          sdf_win_n[slot] = vec4f(nab, 0.0);
        }
      }
    }
  }
  workgroupBarrier();
  if (lane < SDF_SLOTS) { atomicStore(&sdf_bins[lane], 0u); }
  workgroupBarrier();
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
  if (lane == 0u) { wsdf_unif = min(atomicLoad(&counters[2]), SDF_MAX_PAIRS); }
  let n_pairs = workgroupUniformLoad(&wsdf_unif);
  if (n_pairs == 0u) { return; }

  ${C.SG32 ? '' : 'if (lane < 4u) { atomicStore(&w_mask4[lane], 0u); }\n  workgroupBarrier();'}

  var tile_phase = 0u;

  for (var sp = 0u; sp < n_pairs; sp++) {
    if (lane == 0u) {
      w_pair = vec2u(
        atomicLoad(&sched[SDF_PAIR_OFF + sp * 2u]),
        atomicLoad(&sched[SDF_PAIR_OFF + sp * 2u + 1u]),
      );
    }
    let pr = workgroupUniformLoad(&w_pair);
    let sa = pr.x;
    let sb = pr.y;
    let sdf_a = u32(statF[SF_SHAPE + sa * 7u].y);
    let sdf_b = u32(statF[SF_SHAPE + sb * 7u].y);
    let prec = statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w;
    let thresh = min(prec, F_GAP_GATE);
    let thresh_pos = max(thresh, 0.0) + 1e-6;

    var wg_touched = false;

    for (var side = 0u; side < 2u; side++) {
      let src_sdf = select(sdf_a, sdf_b, side == 1u);
      let dst_sdf = select(sdf_b, sdf_a, side == 1u);
      let ec = sdf_unif_u32(lane, min(sdf_edge_count(src_sdf), 0x03ffffffu));
      let tiles = (ec + SDF_WG - 1u) / SDF_WG;
      let wg_slot = (wid.x + SDF_CHUNKS - tile_phase) % SDF_CHUNKS;
      tile_phase = (tile_phase + tiles) % SDF_CHUNKS;

      if (wg_slot >= tiles) { continue; }

      if (!wg_touched) {
        sdf_reset_bins(lane);
        wg_touched = true;
      }

      let src_shape = select(sa, sb, side == 1u);
      let dst_shape = select(sb, sa, side == 1u);
      let sp_p = poses[P_SHAPE + src_shape * 2u].xyz;
      let sq_q = poses[P_SHAPE + src_shape * 2u + 1u];
      let dp_p0 = poses[P_SHAPE + dst_shape * 2u].xyz;
      let dq_q0 = poses[P_SHAPE + dst_shape * 2u + 1u];
      let rmat = qmat(qmul(qconj(dq_q0), sq_q));
      let off = qinvrot(dq_q0, sp_p - dp_p0);
      let dst_m = sdf_load_meta(dst_sdf);
      let src_edge_off = sdf_edge_off(src_sdf);
      let inner_cut = prec + min(dst_m.half_diag, max(thresh - prec, 0.0));

      let dp_p = dp_p0;
      let dmat = qmat(dq_q0);
      let pa_ref = poses[P_SHAPE + sa * 2u].xyz;

      var tile_idx = wg_slot;
      var q_cnt = 0u;

      while (tile_idx < tiles) {
        // Cooperative culling: lockstep tight AABB sphere pre-cull -> midpoint distance cull ->
        // deterministic 4-word bitmask compaction into w_q_edge / w_q_mid.
        while (tile_idx < tiles && q_cnt < SDF_WG) {
          let ei = tile_idx * SDF_WG + lane;
          var keep = false;
          var mid_val = 1e30;
          if (ei < ec) {
            let eo = SF_SDF_EDGES + (src_edge_off + ei) * 2u;
            let r0 = statF[eo];
            let r1 = statF[eo + 1u];
            let src_mid = 0.5 * (r0.xyz + r1.xyz);
            let half_len = 0.5 * length(r1.xyz - r0.xyz);
            let mid_pt = off + rmat * src_mid;
            let cull_r = half_len + thresh_pos;
            let diff_box = mid_pt - clamp(mid_pt, -dst_m.half_ext, dst_m.half_ext);
            if (dot(diff_box, diff_box) <= cull_r * cull_r) {
              let md = sdf_sample_clamped_val_m(dst_m, mid_pt);
              if (md <= half_len + thresh) {
                keep = true;
                mid_val = md;
              }
            }
          }
${
  C.SG32
    ? `          let ball = subgroupBallot(keep).x;
          if ((lane & 31u) == 0u) { w_mask4[lane >> 5u] = ball; }
          workgroupBarrier();
          let m0 = w_mask4[0];
          let m1 = w_mask4[1];
          let m2 = w_mask4[2];
          let m3 = w_mask4[3];
          let c0 = countOneBits(m0);
          let c1 = countOneBits(m1);
          let c2 = countOneBits(m2);
          let c3 = countOneBits(m3);
          let added = c0 + c1 + c2 + c3;
          if (keep) {
            let w = lane >> 5u;
            let b = lane & 31u;
            let mw = select(select(select(m3, m2, w == 2u), m1, w == 1u), m0, w == 0u);
            let mask_lo = (1u << b) - 1u;
            let base_w = select(0u, c0, w > 0u) + select(0u, c1, w > 1u) + select(0u, c2, w > 2u);
            let prefix = base_w + countOneBits(mw & mask_lo);
            w_q_edge[q_cnt + prefix] = ei;
            w_q_mid[q_cnt + prefix] = mid_val;
          }
          if (lane == 0u) { wsdf_unif = added; }
          q_cnt += workgroupUniformLoad(&wsdf_unif);`
    : `          if (keep) {
            atomicOr(&w_mask4[lane >> 5u], 1u << (lane & 31u));
          }
          workgroupBarrier();
          let m0 = atomicLoad(&w_mask4[0]);
          let m1 = atomicLoad(&w_mask4[1]);
          let m2 = atomicLoad(&w_mask4[2]);
          let m3 = atomicLoad(&w_mask4[3]);
          let c0 = countOneBits(m0);
          let c1 = countOneBits(m1);
          let c2 = countOneBits(m2);
          let c3 = countOneBits(m3);
          let added = c0 + c1 + c2 + c3;
          if (keep) {
            let w = lane >> 5u;
            let b = lane & 31u;
            let mw = select(select(select(m3, m2, w == 2u), m1, w == 1u), m0, w == 0u);
            let mask_lo = (1u << b) - 1u;
            let base_w = select(0u, c0, w > 0u) + select(0u, c1, w > 1u) + select(0u, c2, w > 2u);
            let prefix = base_w + countOneBits(mw & mask_lo);
            w_q_edge[q_cnt + prefix] = ei;
            w_q_mid[q_cnt + prefix] = mid_val;
          }
          if (lane == 0u) { wsdf_unif = added; }
          let u_added = workgroupUniformLoad(&wsdf_unif);
          if (u_added > 0u) {
            if (lane < 4u) { atomicStore(&w_mask4[lane], 0u); }
            workgroupBarrier();
            q_cnt += u_added;
          }`
}
          tile_idx += SDF_CHUNKS;
        }

        // Drain compacted surviving edges in lockstep waves of up to 128 lanes.
        var drain_off = 0u;
        while (drain_off < q_cnt) {
          let take = min(q_cnt - drain_off, SDF_WG);
          if (lane == 0u) { atomicStore(&w_has_tie, 0u); }
          workgroupBarrier();

          var ei = 0u;
          var owned = 0u;
          var v0 = vec3f(0.0);
          var v1 = vec3f(0.0);
          var res = SdfEdgeRes(1e30, vec3f(0.0), 0u, vec2f(1e30));
          var tie = 0.0;
          var hit_ok = false;

          var offered0 = false;
          var bin0 = 0u;
          var lid0 = 0u;
          var id0 = 0u;
          var cp0 = vec3f(0.0);
          var nab0 = vec3f(0.0);

          if (lane < take) {
            ei = w_q_edge[drain_off + lane];
            let mid = w_q_mid[drain_off + lane];
            let eo = SF_SDF_EDGES + (src_edge_off + ei) * 2u;
            let r0 = statF[eo];
            let r1 = statF[eo + 1u];
            owned = u32(r0.w);
            v0 = off + rmat * r0.xyz;
            v1 = off + rmat * r1.xyz;
            let half_len = 0.5 * length(v1 - v0);
            res = sdf_edge_search_m(v0, v1, mid, dst_m, prec);
            if (res.gap <= thresh) {
              hit_ok = true;
              tie = max(0.5 * min(prec, dst_m.half_diag), 2e-5 * half_len);
              if (res.endpoint == 0u || (owned & res.endpoint) != 0u) {
                let dir = sdf_safe_unit_dir(sdf_grad_m(dst_m, res.point), res.point);
                let outward = dmat * dir;
                cp0 = dp_p + dmat * res.point - (0.5 * res.gap) * outward;
                nab0 = select(-outward, outward, side == 1u);
                lid0 = (lane << 2u) | res.endpoint;
                id0 = (side << 28u) | (ei << 2u) | res.endpoint;
                bin0 = sdf_offer_tiered_bin(cp0, nab0, res.gap, lid0, res.gap < inner_cut, pa_ref);
                offered0 = true;
              }
              let t1 = (res.endpoint != 1u) && ((owned & 1u) != 0u) && (res.ends.x <= res.gap + tie) && (res.ends.x <= thresh);
              let t2 = (res.endpoint != 2u) && ((owned & 2u) != 0u) && (res.ends.y <= res.gap + tie) && (res.ends.y <= thresh);
              if (t1 || t2) { atomicStore(&w_has_tie, 1u); }
            }
          }
          sdf_commit_wave_winner(offered0, bin0, lid0, id0, cp0, res.gap, nab0, lane);

          if (lane == 0u) { wsdf_unif = atomicLoad(&w_has_tie); }
          if (workgroupUniformLoad(&wsdf_unif) != 0u) {
            for (var part = 1u; part <= 2u; part++) {
              var offered_t = false;
              var bin_t = 0u;
              var lid_t = 0u;
              var id_t = 0u;
              var cp_t = vec3f(0.0);
              var nab_t = vec3f(0.0);
              var ep_d = 1e30;
              if (hit_ok && part != res.endpoint && (owned & part) != 0u) {
                ep_d = select(res.ends.y, res.ends.x, part == 1u);
                if (ep_d <= res.gap + tie && ep_d <= thresh) {
                  let corner = select(v1, v0, part == 1u);
                  let dir = sdf_safe_unit_dir(sdf_grad_m(dst_m, corner), corner);
                  let outward = dmat * dir;
                  cp_t = dp_p + dmat * corner - (0.5 * ep_d) * outward;
                  nab_t = select(-outward, outward, side == 1u);
                  lid_t = (lane << 2u) | part;
                  id_t = (side << 28u) | (ei << 2u) | part;
                  bin_t = sdf_offer_tiered_bin(cp_t, nab_t, ep_d, lid_t, ep_d < inner_cut, pa_ref);
                  offered_t = true;
                }
              }
              sdf_commit_wave_winner(offered_t, bin_t, lid_t, id_t, cp_t, ep_d, nab_t, lane);
            }
          }
          drain_off += take;
        }
        q_cnt = 0u;
      }
    }

    // Lock-free deterministic merge of this workgroup's <= 100 local winners (key + precomputed cp/nab/gap).
    if (wg_touched && lane < SDF_SLOTS) {
      let key = sdf_win_key[lane];
      if (key != 0xffffffffu) {
        let rank = sdf_win_rank[lane];
        let gpacked = ((rank + 1u) << 6u) | (SDF_CHUNKS - 1u - wid.x);
        let gslot = (sp * SDF_CHUNKS + wid.x) * SDF_SLOTS + lane;
        atomicStore(&sched[SDF_KEY_OFF + gslot], key);
        scratch[gslot * 2u] = bitcast<vec4u>(sdf_win_p[lane]);
        scratch[gslot * 2u + 1u] = bitcast<vec4u>(sdf_win_n[lane]);
        atomicMax(&sched[SDF_SCORE_OFF + sp * SDF_SLOTS + lane], gpacked);
      }
    }
    workgroupBarrier();
  }
}
`
  );
}

// ---------------------------------------------------------------------------
// Zero-recompute MeshSDF-vs-MeshSDF contact flush (1 workgroup x 128 threads):
//   - Reads winning (key, cp/gap, nab) directly from sched + scratch (zero Brent/SDF recompute!).
//   - Deduplicates in exact Pass 1 (deepest per normal bin) -> Pass 2 (spatial extremes) order
//     and emits up to SDF_MAX_EMIT (64) contacts directly into craw, then resets counters[2] = 0.
export function narrowSdfFlushWGSL(C) {
  if (!C.HAS_SDF) {
    return '@compute @workgroup_size(1)\nfn main() {}\n';
  }
  return (
    HEADER(C, ['statF', 'statU', 'counters', 'sched', 'scratch', 'craw']) +
    BODY +
    COMBINE_WGSL +
    sdfLayoutConstsWGSL(C) +
    /* wgsl */ `
var<workgroup> wf_unif: u32;
var<workgroup> wf_pair: vec2u;
var<workgroup> wf_slot_key: array<u32, 100>;
var<workgroup> wf_out_p: array<vec4f, 100>;
var<workgroup> wf_out_n: array<vec4f, 100>;
var<workgroup> wf_emit_src: array<u32, 64>;
var<workgroup> wf_emit_meta: vec2u;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32) {
  if (lane == 0u) { wf_unif = min(atomicLoad(&counters[2]), SDF_MAX_PAIRS); }
  let n_pairs = workgroupUniformLoad(&wf_unif);
  if (n_pairs == 0u) {
    if (lane == 0u) { atomicStore(&counters[2], 0u); }
    return;
  }

  for (var sp = 0u; sp < n_pairs; sp++) {
    if (lane == 0u) {
      wf_pair = vec2u(
        atomicLoad(&sched[SDF_PAIR_OFF + sp * 2u]),
        atomicLoad(&sched[SDF_PAIR_OFF + sp * 2u + 1u]),
      );
    }
    let pr = workgroupUniformLoad(&wf_pair);
    let sa = pr.x;
    let sb = pr.y;

    // 1. Gather winning candidate id and precomputed (cp, gap, nab) per reduction slot in parallel.
    if (lane < SDF_SLOTS) {
      let win = atomicLoad(&sched[SDF_SCORE_OFF + sp * SDF_SLOTS + lane]);
      if (win != 0u) {
        let win_wg = (SDF_CHUNKS - 1u) - (win & (SDF_CHUNKS - 1u));
        let gslot = (sp * SDF_CHUNKS + win_wg) * SDF_SLOTS + lane;
        wf_slot_key[lane] = atomicLoad(&sched[SDF_KEY_OFF + gslot]);
        wf_out_p[lane] = bitcast<vec4f>(scratch[gslot * 2u]);
        wf_out_n[lane] = bitcast<vec4f>(scratch[gslot * 2u + 1u]);
      } else {
        wf_slot_key[lane] = 0xffffffffu;
      }
    }
    workgroupBarrier();

    // 2. Deduplicate unique winning candidate ids in Pass 1 (deepest) -> Pass 2 (spatial) order
    //    and reserve up to SDF_MAX_EMIT slots in craw.
    if (lane == 0u) {
      var cnt = 0u;
      for (var emit_pass = 0u; emit_pass < 2u; emit_pass++) {
        let d_start = select(0u, 4u, emit_pass == 0u);
        let d_end = select(4u, 5u, emit_pass == 0u);
        for (var bin = 0u; bin < SDF_NORMAL_BINS; bin++) {
          for (var d = d_start; d < d_end; d++) {
            let slot = bin * 5u + d;
            let id = wf_slot_key[slot];
            if (id == 0xffffffffu || (id & 3u) == 3u) { continue; }
            var dup = false;
            for (var e = 0u; e < cnt; e++) {
              if (wf_slot_key[wf_emit_src[e]] == id) { dup = true; break; }
            }
            if (!dup) {
              wf_emit_src[cnt] = slot;
              cnt++;
              if (cnt >= SDF_MAX_EMIT) { break; }
            }
          }
          if (cnt >= SDF_MAX_EMIT) { break; }
        }
        if (cnt >= SDF_MAX_EMIT) { break; }
      }
      var bk = 0u;
      if (cnt > 0u) { bk = atomicAdd(&counters[1], cnt); }
      wf_emit_meta = vec2u(cnt, bk);
    }
    let em = workgroupUniformLoad(&wf_emit_meta);
    let emit_cnt = em.x;
    let base_k = em.y;
    if (emit_cnt == 0u) { continue; }

    // 3. Write all winning contacts directly into craw in parallel (0 SDF lookups!).
    if (lane < emit_cnt) {
      let k = base_k + lane;
      if (k < MAXC) {
        let ba = i32(statF[SF_SHAPE + sa * 7u].x);
        let bb = i32(statF[SF_SHAPE + sb * 7u].x);
        let ma = statF[SF_SHAPE + sa * 7u + 4u];
        let mb = statF[SF_SHAPE + sb * 7u + 4u];
        let mu = sliding_mu(sa, sb);
        let art_c = (ba >= 0 && body_kind(ba) >= 2u) || (bb >= 0 && body_kind(bb) >= 2u);
        var mt = 0.0; var mr = 0.0;
        if (art_c) {
          if (ANG_ART == 1u) { mt = combine(ma.y, mb.y, FRICTION_COMBINE); mr = combine(ma.z, mb.z, FRICTION_COMBINE); }
        } else {
          mt = max(select(0.0, ma.y, ma.w >= 4.0), select(0.0, mb.y, mb.w >= 4.0));
          mr = max(select(0.0, ma.z, ma.w >= 6.0), select(0.0, mb.z, mb.w >= 6.0));
          if (F_FR_MUT >= 0.0) { mt = F_FR_MUT; }
          if (F_FR_MUR >= 0.0) { mr = F_FR_MUR; }
        }
        let tr = select(0.0, max(statF[SF_SHAPE + sa * 7u + 3u].w, statF[SF_SHAPE + sb * 7u + 3u].w), art_c);
        let mat = vec3f(combine(clamp(ma.x, 0.0, 1.0), clamp(mb.x, 0.0, 1.0), RESTITUTION_COMBINE), mt, mr);
        var a = ba; var b = bb;
        var flip_n = false;
        var shape_mu = vec2f(statF[SF_SHAPE + sa * 7u].z, statF[SF_SHAPE + sb * 7u].z);
        if (a > b) { a = bb; b = ba; flip_n = true; shape_mu = shape_mu.yx; }
        let ka = statF[SF_SHAPE + sa * 7u + 5u].x; let kb = statF[SF_SHAPE + sb * 7u + 5u].x;
        let kc = select(0.0, ka * kb / (ka + kb), ka > 0.0 && kb > 0.0);
        var ga = statF[SF_SHAPE + sa * 7u + 5u].z; var gb = statF[SF_SHAPE + sb * 7u + 5u].z;
        if (ba > bb) { let t = ga; ga = gb; gb = t; }
        let kd_sum = statF[SF_SHAPE + sa * 7u + 5u].y + statF[SF_SHAPE + sb * 7u + 5u].y;

        let slot = wf_emit_src[lane];
        let cp = wf_out_p[slot];
        let cn = wf_out_n[slot];
        let id = wf_slot_key[slot];
        let base_key = hash_u32(sa * 7919u + sb * 104729u);
        let key = hash_u32(base_key ^ id);
        let nn = select(cn.xyz, -cn.xyz, flip_n);

        craw[MAXC * 5u + k] = vec4f(shape_mu, mu, 0.0);
        craw[k * 5u] = cp;
        craw[k * 5u + 1u] = vec4f(nn, mu);
        craw[k * 5u + 2u] = vec4f(f32(a), f32(b), f32(key & 0xffffu), f32(key >> 16u));
        craw[k * 5u + 3u] = vec4f(mat, tr);
        craw[k * 5u + 4u] = vec4f(kc, kd_sum, ga, gb);
      }
    }
    workgroupBarrier();
  }

  if (lane == 0u) { atomicStore(&counters[2], 0u); }
}
`
  );
}

// ---------------------------------------------------------------------------
// Prepare: articulation dynamics, contact grouping into body-pair units,
// greedy body-level coloring, row build with warm start.

// WGSL compute kernels for GPU-resident Pinch Blocks:
//   - pinchDetectWGSL(C): candidate scan, 8-step Frank-Wolfe opposition test,
//     Delassus coupling graph + Union-Find, static-contact attachment, contact
//     ownership marking, 4-subgroup (SG32) or workgroup-parallel Delassus G
//     assembly, and 20-step power-iteration Lipschitz constant L.
//   - pinchSolveWGSL(C): bank-conflict-free APG friction-cone block solver
//     (stride-33 transposed SRAM + register-resident subgroupShuffle fast path
//     for n <= 32 when SG32=1, scalar/workgroup fallback when SG32=0) and
//     impulse scatter to free bodies and articulated links.
//
// Ported from steel-metal commits b667f07 (PR #62) and f095b8a (PR #71).

import { ART } from '../artwgsl.js';
import { pinchBufferLayout } from '../pinch.js';
import { HEADER, BODY } from './common.js';

const DEFAULT_PINCH_CONSTS = pinchBufferLayout().constants;

function mergePinchConstants(C) {
  return {
    NDA: 1,
    JDIM: 3,
    MAXLP: 1,
    DRIVE_ROWS: 0,
    VEL_DRIVE_ACTIVE: 0,
    JFL: 0,
    S_PINCH_OWNED: 0,
    A_Q: 0,
    A_QD: 0,
    A_QDH: 0,
    A_BF: 0,
    A_JF: 0,
    A_JFL: 0,
    A_TGT: 0,
    A_TGTV: 0,
    A_DRV: 0,
    A_LIM: 0,
    A_FRIC: 0,
    ...DEFAULT_PINCH_CONSTS,
    ...C,
  };
}

const PINCH_BINDINGS = /* wgsl */ `
@group(0) @binding(15) var<storage, read_write> pinchU: array<u32>;
@group(0) @binding(16) var<storage, read_write> pinchF: array<f32>;
`;

const PINCH_ROW_HELPERS = /* wgsl */ `
fn pinch_row_bodies(r: u32) -> vec2i {
  let us = atomicLoad(&sched[S_RUNIT + r]);
  let key = atomicLoad(&sched[S_UKEY + us]);
  return vec2i(i32(key & 0xffffu) - 1, i32(key >> 16u) - 1);
}

fn pinch_body_movable(b: i32) -> bool {
  if (b < 0) { return false; }
  let k = body_kind(b);
  return k == 1u || k == 2u;
}

fn pinch_row_dir(o: u32, d: u32) -> vec3f {
  if (d == 0u) { return rows[o].xyz; }
  if (d == 1u) { return rows[o + 1u].xyz; }
  return rows[o + 2u].xyz;
}

fn pinch_row_ra(o: u32, d: u32) -> vec3f {
  if (d > 0u && EXTRA == 1u) { return rows[o + PO].xyz; }
  return rows[o + 3u].xyz;
}

fn pinch_row_rb(o: u32, d: u32) -> vec3f {
  if (d > 0u && EXTRA == 1u) { return rows[o + PO + 1u].xyz; }
  return rows[o + 4u].xyz;
}

// Compute G[rowP/dirP, rowQ/dirQ] = J_P * M^-1 * J_Q^T using the precomputed
// per-row body responses stored in rows[o + 7..18].
fn pinch_row_dot(rowP: u32, dirP: u32, aP: i32, bP: i32,
                 rowQ: u32, dirQ: u32, aQ: i32, bQ: i32) -> f32 {
  if (aP != aQ && aP != bQ && bP != aQ && bP != bQ) { return 0.0; }
  let oP = rowP * ROWS;
  let oQ = rowQ * ROWS;
  let dP = pinch_row_dir(oP, dirP);
  let raP = pinch_row_ra(oP, dirP);
  let rbP = pinch_row_rb(oP, dirP);
  let rsp = oQ + 7u + dirQ * 4u;
  let maLin = rows[rsp].xyz;
  let maAng = rows[rsp + 1u].xyz;
  let mbLin = rows[rsp + 2u].xyz;
  let mbAng = rows[rsp + 3u].xyz;
  var sum = 0.0;
  if (aP >= 0 && aP == aQ) { sum -= dot(dP, maLin + cross(maAng, raP)); }
  if (aP >= 0 && aP == bQ) { sum -= dot(dP, mbLin + cross(mbAng, raP)); }
  if (bP >= 0 && bP == aQ) { sum += dot(dP, maLin + cross(maAng, rbP)); }
  if (bP >= 0 && bP == bQ) { sum += dot(dP, mbLin + cross(mbAng, rbP)); }
  return sum;
}

fn pinch_mask_bit(bit: u32) -> vec2u {
  if (bit < 32u) { return vec2u(1u << bit, 0u); }
  return vec2u(0u, 1u << (bit - 32u));
}

fn pinch_mask_has(m: vec2u, bit: u32) -> bool {
  if (bit < 32u) { return (m.x & (1u << bit)) != 0u; }
  return (m.y & (1u << (bit - 32u))) != 0u;
}
`;

export function pinchDetectWGSL(C0) {
  const C = mergePinchConstants(C0);
  const sg32 = Boolean(C.SG32);
  const wgSize = sg32 ? 128 : 32;

  return (
    (sg32 ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
    HEADER(C, ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'art']) +
    PINCH_BINDINGS +
    BODY +
    ART +
    PINCH_ROW_HELPERS +
    /* wgsl */ `
const PINCH_DWG: u32 = ${wgSize}u;
const PINCH_NSG: u32 = ${sg32 ? 4 : 1}u;

var<workgroup> candRow: array<u32, PINCH_KMAX>;
var<workgroup> candFlag: array<u32, PINCH_KMAX>;
var<workgroup> candBodyA: array<i32, PINCH_KMAX>;
var<workgroup> candBodyB: array<i32, PINCH_KMAX>;
var<workgroup> candNorm: array<vec3f, PINCH_KMAX>;
var<workgroup> candCore: array<u32, PINCH_KMAX>;
var<workgroup> uf: array<u32, PINCH_KMAX>;
var<workgroup> testedBodies: array<i32, PINCH_KMAX>;
var<workgroup> testedPinched: array<u32, PINCH_KMAX>;
var<workgroup> gnnDiag: array<f32, PINCH_KMAX>;
var<workgroup> blkContactRows: array<u32, PINCH_KMAX>;
var<workgroup> sG: array<f32, PINCH_NB>;
var<workgroup> sY: array<f32, PINCH_NB>;
var<workgroup> tgK: u32;
var<workgroup> tgAnyCore: u32;
var<workgroup> tgNg: u32;
${
  sg32
    ? ''
    : `
var<workgroup> sRedU: array<u32, 32>;
var<workgroup> sRedF: array<f32, 32>;
`
}

fn pinch_uf_find(x0: u32) -> u32 {
  var x = x0;
  while (uf[x] != x) {
    uf[x] = uf[uf[x]];
    x = uf[x];
  }
  return x;
}

${
  sg32
    ? `
fn sg0_sum_f32(v: f32, lane: u32) -> f32 { return subgroupAdd(v); }
fn sg0_max_f32(v: f32, lane: u32) -> f32 { return subgroupMax(v); }
fn sg0_or_u32(v: u32, lane: u32) -> u32 { return subgroupOr(v); }
fn sg0_sum_u32(v: u32, lane: u32) -> u32 { return subgroupAdd(v); }
fn sg0_excl_u32(v: u32, lane: u32) -> u32 { return subgroupExclusiveAdd(v); }
`
    : `
fn sg0_sum_f32(v: f32, lane: u32) -> f32 {
  sRedF[lane] = v;
  workgroupBarrier();
  var s = 0.0;
  for (var i = 0u; i < 32u; i++) { s += sRedF[i]; }
  workgroupBarrier();
  return s;
}
fn sg0_max_f32(v: f32, lane: u32) -> f32 {
  sRedF[lane] = v;
  workgroupBarrier();
  var m = sRedF[0];
  for (var i = 1u; i < 32u; i++) { m = max(m, sRedF[i]); }
  workgroupBarrier();
  return m;
}
fn sg0_or_u32(v: u32, lane: u32) -> u32 {
  sRedU[lane] = v;
  workgroupBarrier();
  var r = 0u;
  for (var i = 0u; i < 32u; i++) { r |= sRedU[i]; }
  workgroupBarrier();
  return r;
}
fn sg0_sum_u32(v: u32, lane: u32) -> u32 {
  sRedU[lane] = v;
  workgroupBarrier();
  var s = 0u;
  for (var i = 0u; i < 32u; i++) { s += sRedU[i]; }
  workgroupBarrier();
  return s;
}
fn sg0_excl_u32(v: u32, lane: u32) -> u32 {
  sRedU[lane] = v;
  workgroupBarrier();
  var s = 0u;
  for (var i = 0u; i < lane; i++) { s += sRedU[i]; }
  workgroupBarrier();
  return s;
}
`
}

// 8-step Frank-Wolfe convex-hull opposition test on each flagged body (exact newton#58 _hull_distance).
fn pinch_fw_mark_core(k: u32) -> u32 {
  var anyCore = 0u;
  var nTested = 0u;
  for (var p = 0u; p < k; p++) {
    let f = candFlag[p];
    for (var side = 0u; side < 2u; side++) {
      if ((f & (1u << side)) == 0u) { continue; }
      let body = select(candBodyB[p], candBodyA[p], side == 0u);
      var tIdx = -1;
      for (var t = 0u; t < nTested; t++) {
        if (testedBodies[t] == body) { tIdx = i32(t); break; }
      }
      var isPinched = 0u;
      if (tIdx >= 0) {
        isPinched = testedPinched[u32(tIdx)];
      } else {
        var v = vec3f(0.0);
        var started = false;
        for (var step = 0u; step <= PINCH_FW_STEPS; step++) {
          var best = 1e30;
          var nbest = v;
          for (var q = 0u; q < k; q++) {
            let fq = candFlag[q];
            for (var ys = 0u; ys < 2u; ys++) {
              if ((fq & (1u << ys)) == 0u) { continue; }
              let by = select(candBodyB[q], candBodyA[q], ys == 0u);
              if (by != body) { continue; }
              let n = select(-candNorm[q], candNorm[q], ys == 0u);
              if (!started) { v = n; started = true; }
              let d = dot(v, n);
              if (d < best) { best = d; nbest = n; }
            }
          }
          if (!started) { break; }
          if (step == PINCH_FW_STEPS || dot(v, v) - best <= 1e-7) { break; }
          let dv = nbest - v;
          let dd = dot(dv, dv);
          if (dd <= 0.0) { break; }
          let t = clamp(-dot(v, dv) / dd, 0.0, 1.0);
          v += t * dv;
        }
        isPinched = select(0u, 1u, started && length(v) < F_PINCH_OPPOSE);
        if (nTested < PINCH_KMAX) {
          testedBodies[nTested] = body;
          testedPinched[nTested] = isPinched;
          nTested++;
        }
      }
      if (isPinched != 0u) {
        candCore[p] = 1u;
        anyCore = 1u;
      }
    }
  }
  return anyCore;
}

// 20-step power-iteration Lipschitz constant L capped by Gershgorin bound.
var<workgroup> tgLipStop: u32;
fn pinch_lipschitz(n: u32, gOff: u32, base: u32, lane: u32, sg: u32) -> f32 {
  if (sg == 0u) {
    for (var a = lane; a < n; a += 32u) {
      sG[a] = 1.0 + 0.37 * f32((a * 7u) % 5u);
    }
  }
  workgroupBarrier();

  var lg = 0.0;
  ${sg32 ? 'if (sg == 0u) {' : '{'}
    for (var a = lane; a < n; a += 32u) {
      var rowSum = pinchF[PINCH_F_CREG + base + a];
      for (var b = 0u; b < n; b++) {
        rowSum += abs(pinchF[PINCH_F_G + gOff + b * n + a]);
      }
      lg = max(lg, rowSum);
    }
    lg = sg0_max_f32(lg, lane);
  }

  var lmax = 0.0;
  for (var it = 0u; it < 20u; it++) {
    var nrm = 0.0;
    ${sg32 ? 'if (sg == 0u) {' : '{'}
      for (var a = lane; a < n; a += 32u) {
        var acc = pinchF[PINCH_F_CREG + base + a] * sG[a];
        for (var b = 0u; b < n; b++) {
          acc += pinchF[PINCH_F_G + gOff + b * n + a] * sG[b];
        }
        sY[a] = acc;
        nrm += acc * acc;
      }
      nrm = sqrt(sg0_sum_f32(nrm, lane));
      if (lane == 0u) { tgLipStop = select(0u, 1u, !(nrm > 1e-20)); }
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&tgLipStop) != 0u) {
      lmax = 0.0;
      break;
    }
    if (sg == 0u) {
      lmax = nrm;
      let invNrm = 1.0 / nrm;
      for (var a = lane; a < n; a += 32u) { sG[a] = sY[a] * invNrm; }
    }
    workgroupBarrier();
  }
  lmax = min(1.25 * lmax, lg);
  if (!(lmax > 0.0)) { lmax = lg; }
  return max(lmax, 1e-20);
}

var<workgroup> tgM: u32;
var<workgroup> tgN: u32;

@compute @workgroup_size(${wgSize})
fn pinch_detect(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let lane = tid & 31u;
  let sg = tid >> 5u;

  let nu = atomicLoad(&sched[S_META]);
  let m_raw = min(atomicLoad(&sched[S_USTART + nu]), MAXC);

  if (tid == 0u) {
    pinchU[PINCH_U_META] = 0u;
    pinchU[PINCH_U_META + 1u] = 0u;
    pinchU[PINCH_U_META + 2u] = 0u;
    pinchU[PINCH_U_META + 3u] = 0u;
    tgM = m_raw;
    tgK = 0u;
    tgAnyCore = 0u;
    tgNg = 0u;
  }
  workgroupBarrier();
  let m = workgroupUniformLoad(&tgM);
  for (var r = tid; r < m; r += PINCH_DWG) {
    pinchU[PINCH_U_OWNED + r] = 0u;
    atomicStore(&sched[S_PINCH_OWNED + r], 0u);
  }
  workgroupBarrier();

  if (m < 2u) { return; }

  // Phases 1-4 run on subgroup 0 (lanes 0..31).
  ${sg32 ? 'if (sg == 0u) {' : '{'}
    // 1. Scan active moving-moving contact rows for normal diagonal share > F_PINCH_TAU.
    for (var tile = 0u; tile < m; tile += 32u) {
      let r = tile + lane;
      var flag = 0u;
      var ba = -1;
      var bb = -1;
      var nrm = vec3f(0.0);
      var diag = 0.0;
      if (r < m) {
        let o = r * ROWS;
        if (rows[o].w > 0.0) {
          let bs = pinch_row_bodies(r);
          ba = bs.x;
          bb = bs.y;
          if (pinch_body_movable(ba) && pinch_body_movable(bb)) {
            let n = rows[o].xyz;
            let ra = rows[o + 3u].xyz;
            let rb = rows[o + 4u].xyz;
            let maLin = rows[o + 7u].xyz;
            let maAng = rows[o + 8u].xyz;
            let mbLin = rows[o + 9u].xyz;
            let mbAng = rows[o + 10u].xyz;
            let g0 = -dot(n, maLin + cross(maAng, ra));
            let g1 = dot(n, mbLin + cross(mbAng, rb));
            let tot = g0 + g1;
            if (tot > 0.0 && g0 > 0.0 && g1 > 0.0) {
              if (g0 > F_PINCH_TAU * tot) { flag |= 1u; }
              if (g1 > F_PINCH_TAU * tot) { flag |= 2u; }
              if (flag != 0u) {
                nrm = n;
                diag = tot;
              }
            }
          }
        }
      }
      let has = select(0u, 1u, flag != 0u);
      let off = sg0_excl_u32(has, lane);
      let tileTotal = sg0_sum_u32(has, lane);
      let baseK = tgK;
      if (has != 0u) {
        let slot = baseK + off;
        if (slot < PINCH_KMAX) {
          candRow[slot] = r;
          candFlag[slot] = flag;
          candBodyA[slot] = ba;
          candBodyB[slot] = bb;
          candNorm[slot] = nrm;
          candCore[slot] = 0u;
          gnnDiag[slot] = diag;
        } else if (slot == PINCH_KMAX) {
          pinchU[PINCH_U_META + 1u] |= 4u;
        }
      }
      if (lane == 0u) { tgK = min(baseK + tileTotal, PINCH_KMAX); }
      ${sg32 ? '' : 'workgroupBarrier();'}
    }

    let k = tgK;
    if (lane == 0u) { pinchU[PINCH_U_META + 3u] = k; }

    if (k >= 2u) {
      // 2. 8-step Frank-Wolfe convex-hull opposition test on each flagged body.
      if (lane == 0u) {
        tgAnyCore = pinch_fw_mark_core(k);
        for (var p = 0u; p < k; p++) { uf[p] = p; }
      }
    }
  }
  workgroupBarrier();

  let k = workgroupUniformLoad(&tgK);
  let anyCore = workgroupUniformLoad(&tgAnyCore);
  if (k < 2u || anyCore == 0u) { return; }

  // 3. Coupling graph Union-Find (on subgroup 0).
  ${sg32 ? 'if (sg == 0u) {' : '{'}
    for (var p = 0u; p < k; p++) {
      let rp = candRow[p];
      let dp = gnnDiag[p];
      let aP = candBodyA[p];
      let bP = candBodyB[p];
      for (var qTile = p + 1u; qTile < k; qTile += 32u) {
        let q = qTile + lane;
        var coupled = false;
        if (dp > 0.0 && q < k && gnnDiag[q] > 0.0) {
          let gpq = pinch_row_dot(rp, 0u, aP, bP, candRow[q], 0u, candBodyA[q], candBodyB[q]);
          let denom = sqrt(dp * gnnDiag[q]);
          if (denom > 1e-20 && abs(gpq) >= F_PINCH_COUPLING * denom) {
            coupled = true;
          }
        }
        var mask = sg0_or_u32(select(0u, 1u << lane, coupled), lane);
        if (lane == 0u) {
          while (mask != 0u) {
            let bit = countTrailingZeros(mask);
            mask &= (mask - 1u);
            let qHit = qTile + bit;
            let fp = pinch_uf_find(p);
            let fq = pinch_uf_find(qHit);
            if (fp != fq) {
              if (fp < fq) { uf[fq] = fp; } else { uf[fp] = fq; }
            }
          }
        }
        ${sg32 ? '' : 'workgroupBarrier();'}
      }
    }

    // 4. Collect connected components, attach static contacts of pinched free bodies,
    //    split <= PINCH_KG, mark PINCH_U_OWNED, and populate block metadata.
    if (lane == 0u) {
      pinchU[PINCH_U_GS] = 0u;
      pinchU[PINCH_U_GOFF] = 0u;
      var g = 0u;
      var nOut = 0u;
      var flags = pinchU[PINCH_U_META + 1u];

      for (var root = 0u; root < k; root++) {
        if (pinch_uf_find(root) != root) { continue; }
        var size = 0u;
        var hasCore = 0u;
        for (var p = 0u; p < k; p++) {
          if (pinch_uf_find(p) == root) {
            size++;
            if (candCore[p] != 0u) { hasCore = 1u; }
          }
        }
        if (size < 2u || hasCore == 0u) { continue; }
        if (size > PINCH_KG) { flags |= 1u; }

        let start = nOut;
        for (var p = 0u; p < k; p++) {
          if (pinch_uf_find(p) == root && nOut < PINCH_KMAX) {
            blkContactRows[nOut] = candRow[p];
            nOut++;
          }
        }

        // Attach static-geometry contacts of any pinched free body in this component.
        var hasFree = false;
        for (var i = start; i < nOut; i++) {
          let bs = pinch_row_bodies(blkContactRows[i]);
          if ((bs.x >= 0 && body_kind(bs.x) == 1u) || (bs.y >= 0 && body_kind(bs.y) == 1u)) {
            hasFree = true;
          }
        }
        if (hasFree) {
          for (var r = 0u; r < m && nOut < PINCH_KMAX; r++) {
            if (rows[r * ROWS].w <= 0.0) { continue; }
            let bs = pinch_row_bodies(r);
            let movA = pinch_body_movable(bs.x);
            let movB = pinch_body_movable(bs.y);
            if (movA == movB) { continue; }
            let fb = select(bs.y, bs.x, movA);
            if (body_kind(fb) != 1u) { continue; }
            var inComp = false;
            var already = false;
            for (var i = start; i < nOut; i++) {
              if (blkContactRows[i] == r) { already = true; break; }
              let b2 = pinch_row_bodies(blkContactRows[i]);
              if (b2.x == fb || b2.y == fb) { inComp = true; }
            }
            if (inComp && !already) {
              if (nOut - start < PINCH_KG) {
                blkContactRows[nOut] = r;
                nOut++;
              } else {
                flags |= 1u;
              }
            }
          }
        }

        var first = start;
        while (first < nOut && g < PINCH_MAX_BLOCKS) {
          let last = min(first + PINCH_KG, nOut);
          let rowStart = pinchU[PINCH_U_GS + g];
          var rowCursor = rowStart;
          for (var c = first; c < last && rowCursor < PINCH_MAX_ROWS; c++) {
            let r = blkContactRows[c];
            let o = r * ROWS;
            let mu = rows[o + 2u].w;
            var hasFric = mu > 0.0;
            if (EXTRA == 1u && rows[o + PO].w == 0.0) { hasFric = false; }
            let need = select(1u, 3u, hasFric);
            if (rowCursor - rowStart + need > PINCH_NB) { break; }

            let nLocal = rowCursor - rowStart;
            let pm = pinch_mask_bit(nLocal);
            pinchU[PINCH_U_OWNED + r] = 1u;
            atomicStore(&sched[S_PINCH_OWNED + r], 1u);
            pinchU[PINCH_U_ROWID + rowCursor] = r;
            pinchU[PINCH_U_DIR + rowCursor] = 0u;
            pinchU[PINCH_U_PATCH_LO + rowCursor] = pm.x;
            pinchU[PINCH_U_PATCH_HI + rowCursor] = pm.y;
            pinchF[PINCH_F_MU + rowCursor] = select(0.0, mu, hasFric);
            // Match colored sweep position-pass regularization: ((1 - w) / w) * gnn + compliance.
            let w = rows[o + 5u].w;
            let bs = pinch_row_bodies(r);
            let gnn = pinch_row_dot(r, 0u, bs.x, bs.y, r, 0u, bs.x, bs.y);
            let regW = select(0.0, ((1.0 - w) / w) * gnn, w > 1e-6 && w < 1.0);
            pinchF[PINCH_F_CREG + rowCursor] = regW + select(0.0, rows[o + CO].x, COMPL == 1u);
            rowCursor++;

            if (hasFric) {
              let negParent = -f32(nLocal + 1u);
              pinchU[PINCH_U_ROWID + rowCursor] = r;
              pinchU[PINCH_U_DIR + rowCursor] = 1u;
              pinchU[PINCH_U_PATCH_LO + rowCursor] = 0u;
              pinchU[PINCH_U_PATCH_HI + rowCursor] = 0u;
              pinchF[PINCH_F_MU + rowCursor] = negParent;
              pinchF[PINCH_F_CREG + rowCursor] = 0.0;
              rowCursor++;

              pinchU[PINCH_U_ROWID + rowCursor] = r;
              pinchU[PINCH_U_DIR + rowCursor] = 2u;
              pinchU[PINCH_U_PATCH_LO + rowCursor] = 0u;
              pinchU[PINCH_U_PATCH_HI + rowCursor] = 0u;
              pinchF[PINCH_F_MU + rowCursor] = negParent;
              pinchF[PINCH_F_CREG + rowCursor] = 0.0;
              rowCursor++;
            }
          }

          let n = rowCursor - rowStart;
          // Pool friction load across all block normal rows in the same patch unit (role == 2).
          if (PATCH == 1u && EXTRA == 1u) {
            for (var a = 0u; a < n; a++) {
              if (pinchF[PINCH_F_MU + rowStart + a] >= 0.0 && a + 2u < n && pinchF[PINCH_F_MU + rowStart + a + 1u] < 0.0) {
                let rA = pinchU[PINCH_U_ROWID + rowStart + a];
                if (rows[rA * ROWS + PO].w == 2.0) {
                  let uA = atomicLoad(&sched[S_RUNIT + rA]);
                  var pm = vec2u(0u, 0u);
                  for (var b = 0u; b < n; b++) {
                    if (pinchF[PINCH_F_MU + rowStart + b] >= 0.0) {
                      let rB = pinchU[PINCH_U_ROWID + rowStart + b];
                      if (atomicLoad(&sched[S_RUNIT + rB]) == uA) {
                        pm |= pinch_mask_bit(b);
                      }
                    }
                  }
                  if (pm.x != 0u || pm.y != 0u) {
                    pinchU[PINCH_U_PATCH_LO + rowStart + a] = pm.x;
                    pinchU[PINCH_U_PATCH_HI + rowStart + a] = pm.y;
                  }
                }
              }
            }
          }

          let gOff = pinchU[PINCH_U_GOFF + g];
          if (n == 0u || gOff + n * n > PINCH_GCAP) {
            flags |= 1u;
            break;
          }
          pinchU[PINCH_U_GOFF + g + 1u] = gOff + n * n;
          g++;
          pinchU[PINCH_U_GS + g] = rowCursor;
          first = last;
        }
      }

      tgNg = g;
      pinchU[PINCH_U_META] = g;
      pinchU[PINCH_U_META + 1u] = flags;
      pinchU[PINCH_U_META + 2u] = pinchU[PINCH_U_GS + g];
    }
  }
  storageBarrier();
  workgroupBarrier();

  let ng = workgroupUniformLoad(&tgNg);
  if (ng == 0u) { return; }

  // 5. Assemble symmetric Delassus matrix G across all subgroups (4 subgroups when SG32=1),
  //    then compute 20-step power-iteration Lipschitz constant L on subgroup 0.
  for (var g = 0u; g < ng; g++) {
    let base = pinchU[PINCH_U_GS + g];
    if (tid == 0u) { tgN = pinchU[PINCH_U_GS + g + 1u] - base; }
    workgroupBarrier();
    let n = workgroupUniformLoad(&tgN);
    let gOff = pinchU[PINCH_U_GOFF + g];

    for (var a = sg; a < n; a += PINCH_NSG) {
      let rA = pinchU[PINCH_U_ROWID + base + a];
      let dA = pinchU[PINCH_U_DIR + base + a];
      let bsA = pinch_row_bodies(rA);
      for (var b = a + lane; b < n; b += 32u) {
        let rB = pinchU[PINCH_U_ROWID + base + b];
        let dB = pinchU[PINCH_U_DIR + base + b];
        let bsB = pinch_row_bodies(rB);
        let val = pinch_row_dot(rA, dA, bsA.x, bsA.y, rB, dB, bsB.x, bsB.y);
        pinchF[PINCH_F_G + gOff + a * n + b] = val;
        if (b != a) {
          pinchF[PINCH_F_G + gOff + b * n + a] = val;
        }
      }
    }
    storageBarrier();
    workgroupBarrier();

    let L = pinch_lipschitz(n, gOff, base, lane, sg);
    if (tid == 0u) { pinchF[PINCH_F_L + g] = L; }
    workgroupBarrier();
  }
}
`
  );
}

export function pinchSolveWGSL(C0) {
  const C = mergePinchConstants(C0);
  const sg32 = Boolean(C.SG32);

  return (
    (sg32 ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
    HEADER(C, ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'art']) +
    PINCH_BINDINGS +
    BODY +
    ART +
    PINCH_ROW_HELPERS +
    /* wgsl */ `
var<workgroup> sU: array<f32, PINCH_NB>;
var<workgroup> sL0: array<f32, PINCH_NB>;
var<workgroup> sMu: array<f32, PINCH_NB>;
var<workgroup> sCreg: array<f32, PINCH_NB>;
var<workgroup> sPatch: array<vec2u, PINCH_NB>;
var<workgroup> sX: array<f32, PINCH_NB>;
var<workgroup> sY: array<f32, PINCH_NB>;
var<workgroup> sGrad: array<f32, PINCH_NB>;
// Bank-conflict-free Delassus SRAM:
//  - n <= 32: transposed with padded stride 33 (sMat[b * 33 + a] = G[a, b])
//  - n >  32: column-major stride n (sMat[b * n + a] = G[a, b])
var<workgroup> sMat: array<f32, PINCH_SHG>;
var<workgroup> sSolvedAny: u32;
${
  sg32
    ? ''
    : `
var<workgroup> sDy: array<f32, PINCH_NB>;
var<workgroup> sCand: array<f32, PINCH_NB>;
var<workgroup> sXn: array<f32, PINCH_NB>;
var<workgroup> sRedF: array<f32, 32>;
var<workgroup> sRedU: array<u32, 32>;
`
}

fn pinch_is_finite(x: f32) -> bool {
  return x == x && abs(x) < 3.4e38;
}

${
  sg32
    ? `
fn p_sum_f32(v: f32, lane: u32) -> f32 { return subgroupAdd(v); }
fn p_max_f32(v: f32, lane: u32) -> f32 { return subgroupMax(v); }
fn p_any(cond: bool, lane: u32) -> bool { return subgroupAny(cond); }
`
    : `
fn p_sum_f32(v: f32, lane: u32) -> f32 {
  sRedF[lane] = v;
  workgroupBarrier();
  var s = 0.0;
  for (var i = 0u; i < 32u; i++) { s += sRedF[i]; }
  workgroupBarrier();
  return s;
}
fn p_max_f32(v: f32, lane: u32) -> f32 {
  sRedF[lane] = v;
  workgroupBarrier();
  var m = sRedF[0];
  for (var i = 1u; i < 32u; i++) { m = max(m, sRedF[i]); }
  workgroupBarrier();
  return m;
}
fn p_any(cond: bool, lane: u32) -> bool {
  sRedU[lane] = select(0u, 1u, cond);
  workgroupBarrier();
  var r = 0u;
  for (var i = 0u; i < 32u; i++) { r |= sRedU[i]; }
  workgroupBarrier();
  return r != 0u;
}
`
}

fn pinch_load_twist(b: i32) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
  let k = body_kind(b);
  if (k == 1u) {
    return array<vec3f, 2>(vel[u32(b) * 2u].xyz, vel[u32(b) * 2u + 1u].xyz);
  }
  if (k == 2u) {
    let o = lo(u32(body_link(b))) + L_V;
    return array<vec3f, 2>(ld3(o + 3u), ld3(o));
  }
  return array<vec3f, 2>(vec3f(0.0), vec3f(0.0));
}

fn pinch_add_link_imp(b: i32, f: vec3f, t: vec3f) {
  if (b < 0 || body_kind(b) != 2u) { return; }
  let o = lo(u32(body_link(b))) + L_P;
  stsv(o, sadd(ldsv(o), SV(-t, -f)));
}

// Featherstone articulated impulse propagation: L_P -> A_QD and L_V (clears L_P, L_TAU).
fn pinch_art_apply(a: u32) {
  let ai = art_info(a);
  for (var kk = 0u; kk < ai.y; kk++) {
    let l = ai.x + ai.y - 1u - kk;
    let L = lo(l);
    let n = link_ndof(l);
    let p = ldsv(L + L_P);
    var u: array<f32, 6>;
    for (var r = 0u; r < n; r++) {
      u[r] = art[L + L_TAU + r] - sdot(ldS(l, r), p);
      art[L + L_UU + r] = u[r];
    }
    let par = link_parent(l);
    if (par >= 0) {
      var pp = p;
      for (var r = 0u; r < n; r++) {
        var du = 0.0;
        for (var c = 0u; c < n; c++) { du += ldDI(l, r, c) * u[c]; }
        pp = sadd(pp, sscale(ldU(l, r), du));
      }
      let P0 = lo(u32(par)) + L_P;
      stsv(P0, sadd(ldsv(P0), fshift(pp, link_r(l))));
    }
  }
  for (var k = 0u; k < ai.y; k++) {
    let l = ai.x + k;
    let L = lo(l);
    let par = link_parent(l);
    var dv = sv0();
    if (par >= 0) { dv = mshift(ldsv(lo(u32(par)) + L_DV), link_r(l)); }
    let n = link_ndof(l);
    var dq: array<f32, 6>;
    for (var r = 0u; r < n; r++) {
      dq[r] = 0.0;
      for (var c = 0u; c < n; c++) {
        dq[r] += ldDI(l, r, c) * (art[L + L_UU + c] - sdot(ldU(l, c), dv));
      }
    }
    for (var r = 0u; r < n; r++) {
      dv = sadd(dv, sscale(ldS(l, r), dq[r]));
      art[A_QDH + link_dof(l) + r] += dq[r];
      art[A_QD + link_dof(l) + r] += dq[r];
    }
    stsv(L + L_DV, dv);
    let v = sadd(ldsv(L + L_V), dv);
    stsv(L + L_V, v);
    stsv(L + L_P, sv0());
    for (var r = 0u; r < JM; r++) { art[L + L_TAU + r] = 0.0; }
  }
}

// Bank-conflict-free Nesterov APG with Coulomb friction cone projection & adaptive gradient restart.
var<workgroup> sApgStop: u32;
var<workgroup> sNgU: u32;
var<workgroup> sNU: u32;
var<workgroup> sLU: f32;

fn pinch_apg_solve(n: u32, pinchL: f32, lane: u32) {
  let step = 1.0 / pinchL;
  var theta = 1.0;

  if (n <= 32u) {
    let a = lane;
    let is_active = a < n;
    let u_a = select(0.0, sU[a], is_active);
    let l0_a = select(0.0, sL0[a], is_active);
    let mu_a = select(0.0, sMu[a], is_active);
    let creg_a = select(0.0, sCreg[a], is_active);
    let isNormal = is_active && mu_a >= 0.0;
    let nSlot = select(-1, i32(-mu_a + 0.5) - 1, is_active && mu_a < 0.0);
    let parentMu = select(0.0, sMu[u32(max(nSlot, 0))], nSlot >= 0);
    let parentMask = select(0u, sPatch[u32(max(nSlot, 0))].x, nSlot >= 0);
    let pooledPatch = p_any(nSlot >= 0 && parentMask != 0u && parentMask != (1u << u32(max(nSlot, 0))), lane);
    let isT1 = nSlot >= 0 && i32(a) == nSlot + 1;
    let isT2 = nSlot >= 0 && i32(a) == nSlot + 2;
    var x_a = l0_a;
    var y_a = l0_a;

    for (var it = 0u; it < PINCH_INNER_MAX; it++) {
      let dy_a = select(0.0, y_a - l0_a, is_active);
      var grad_a = u_a + creg_a * y_a;
${
  sg32
    ? `
      if (is_active) {
        for (var b = 0u; b < n; b++) {
          grad_a += sMat[b * 33u + a] * subgroupShuffle(dy_a, b);
        }
      } else {
        for (var b = 0u; b < n; b++) {
          _ = subgroupShuffle(dy_a, b);
        }
      }
      let cand_a = y_a - step * grad_a;
      var xn_a = select(0.0, max(cand_a, 0.0), isNormal);
      var parentLoad = subgroupShuffle(xn_a, u32(max(nSlot, 0)));
      if (pooledPatch) {
        var sumLoad = 0.0;
        for (var b = 0u; b < n; b++) {
          let xb = subgroupShuffle(xn_a, b);
          if ((parentMask & (1u << b)) != 0u) { sumLoad += xb; }
        }
        if (parentMask != 0u) { parentLoad = sumLoad; }
      }
      let partnerIdx = select(u32(max(i32(a) - 1, 0)), a + 1u, isT1);
      let partnerCand = subgroupShuffle(cand_a, partnerIdx);
`
    : `
      sDy[a] = dy_a;
      workgroupBarrier();
      if (is_active) {
        for (var b = 0u; b < n; b++) {
          grad_a += sMat[b * 33u + a] * sDy[b];
        }
      }
      let cand_a = y_a - step * grad_a;
      var xn_a = select(0.0, max(cand_a, 0.0), isNormal);
      sCand[a] = cand_a;
      sXn[a] = xn_a;
      workgroupBarrier();
      var parentLoad = select(0.0, sXn[u32(max(nSlot, 0))], nSlot >= 0);
      if (pooledPatch && parentMask != 0u) {
        var sumLoad = 0.0;
        for (var b = 0u; b < n; b++) {
          if ((parentMask & (1u << b)) != 0u) { sumLoad += sXn[b]; }
        }
        parentLoad = sumLoad;
      }
      let partnerIdx = select(u32(max(i32(a) - 1, 0)), a + 1u, isT1);
      let partnerCand = select(0.0, sCand[partnerIdx], isT1 || isT2);
`
}
      if (isT1 || isT2) {
        if (parentMu > 0.0) {
          let radius = max(parentMu * parentLoad, 0.0);
          let t1 = select(partnerCand, cand_a, isT1);
          let t2 = select(cand_a, partnerCand, isT1);
          let mag = sqrt(t1 * t1 + t2 * t2);
          if (mag > radius) {
            let sc = select(0.0, radius / mag, mag > 0.0);
            xn_a = cand_a * sc;
          } else {
            xn_a = cand_a;
          }
        } else {
          xn_a = 0.0;
        }
      }

      let rdot = p_sum_f32(select(0.0, grad_a * (xn_a - x_a), is_active), lane);
      var thetaNext = 0.5 * (-theta * theta + theta * sqrt(theta * theta + 4.0));
      var beta = theta * (1.0 - theta) / (theta * theta + thetaNext);
      if (rdot > 0.0) {
        beta = 0.0;
        thetaNext = 1.0;
      }
      let moved = p_max_f32(select(0.0, abs(xn_a - x_a), is_active), lane);
      if (is_active) {
        y_a = xn_a + beta * (xn_a - x_a);
        x_a = xn_a;
      }
      theta = thetaNext;
      if (lane == 0u) { sApgStop = select(0u, 1u, moved * pinchL < F_PINCH_TOL); }
      workgroupBarrier();
      if (workgroupUniformLoad(&sApgStop) != 0u) { break; }
    }
    if (is_active) { sX[a] = x_a; }
    workgroupBarrier();
  } else {
    // n in (32..PINCH_NB]: column-major sMat[b * n + a] = G[a, b] (zero bank conflicts).
    let active1 = (lane + 32u) < n;
    let u0 = sU[lane];
    let l00 = sL0[lane];
    let creg0 = sCreg[lane];
    var x0 = sX[lane];
    var y0 = sY[lane];
    let u1 = select(0.0, sU[lane + 32u], active1);
    let l01 = select(0.0, sL0[lane + 32u], active1);
    let creg1 = select(0.0, sCreg[lane + 32u], active1);
    var x1 = select(0.0, sX[lane + 32u], active1);
    var y1 = select(0.0, sY[lane + 32u], active1);

    for (var it = 0u; it < PINCH_INNER_MAX; it++) {
      let d0 = y0 - l00;
      let d1 = select(0.0, y1 - l01, active1);
      var acc0 = u0 + creg0 * y0;
      var acc1 = select(0.0, u1 + creg1 * y1, active1);
${
  sg32
    ? `
      for (var b = 0u; b < 32u; b++) {
        let dy = subgroupShuffle(d0, b);
        let colOff = b * n;
        acc0 += sMat[colOff + lane] * dy;
        if (active1) { acc1 += sMat[colOff + lane + 32u] * dy; }
      }
      for (var b = 32u; b < n; b++) {
        let dy = subgroupShuffle(d1, b - 32u);
        let colOff = b * n;
        acc0 += sMat[colOff + lane] * dy;
        if (active1) { acc1 += sMat[colOff + lane + 32u] * dy; }
      }
`
    : `
      sDy[lane] = d0;
      if (active1) { sDy[lane + 32u] = d1; }
      workgroupBarrier();
      for (var b = 0u; b < n; b++) {
        let dy = sDy[b];
        let colOff = b * n;
        acc0 += sMat[colOff + lane] * dy;
        if (active1) { acc1 += sMat[colOff + lane + 32u] * dy; }
      }
`
}
      sGrad[lane] = acc0;
      if (active1) { sGrad[lane + 32u] = acc1; }
      workgroupBarrier();

      var rdot = 0.0;
      var moved = 0.0;
      for (var a = lane; a < n; a += 32u) {
        if (sMu[a] >= 0.0) {
          let ya = select(y1, y0, a < 32u);
          let xa = select(x1, x0, a < 32u);
          let ga = sGrad[a];
          let xn = max(ya - step * ga, 0.0);
          rdot += ga * (xn - xa);
          moved = max(moved, abs(xn - xa));
          sGrad[a] = xn;
        }
      }
      workgroupBarrier();

      for (var a = lane; a < n; a += 32u) {
        let mu = sMu[a];
        if (mu >= 0.0 && a + 2u < n && sMu[a + 1u] < 0.0) {
          var t1 = 0.0;
          var t2 = 0.0;
          if (mu > 0.0) {
            let pm = sPatch[a];
            let selfBit = pinch_mask_bit(a);
            var load = sGrad[a];
            if ((pm.x != 0u || pm.y != 0u) && (pm.x != selfBit.x || pm.y != selfBit.y)) {
              load = 0.0;
              for (var b = 0u; b < n; b++) {
                if (pinch_mask_has(pm, b)) { load += sGrad[b]; }
              }
            }
            let radius = max(mu * load, 0.0);
            t1 = sY[a + 1u] - step * sGrad[a + 1u];
            t2 = sY[a + 2u] - step * sGrad[a + 2u];
            let mag = sqrt(t1 * t1 + t2 * t2);
            if (mag > radius) {
              let sc = select(0.0, radius / mag, mag > 0.0);
              t1 *= sc;
              t2 *= sc;
            }
          }
          rdot += sGrad[a + 1u] * (t1 - sX[a + 1u]) + sGrad[a + 2u] * (t2 - sX[a + 2u]);
          moved = max(moved, max(abs(t1 - sX[a + 1u]), abs(t2 - sX[a + 2u])));
          sGrad[a + 1u] = t1;
          sGrad[a + 2u] = t2;
        }
      }
      rdot = p_sum_f32(rdot, lane);
      moved = p_max_f32(moved, lane);
      var thetaNext = 0.5 * (-theta * theta + theta * sqrt(theta * theta + 4.0));
      var beta = theta * (1.0 - theta) / (theta * theta + thetaNext);
      if (rdot > 0.0) {
        beta = 0.0;
        thetaNext = 1.0;
      }
      workgroupBarrier();
      let xn0 = sGrad[lane];
      y0 = xn0 + beta * (xn0 - x0);
      x0 = xn0;
      sY[lane] = y0;
      sX[lane] = x0;
      if (active1) {
        let xn1 = sGrad[lane + 32u];
        y1 = xn1 + beta * (xn1 - x1);
        x1 = xn1;
        sY[lane + 32u] = y1;
        sX[lane + 32u] = x1;
      }
      theta = thetaNext;
      workgroupBarrier();
      if (lane == 0u) { sApgStop = select(0u, 1u, moved * pinchL < F_PINCH_TOL); }
      workgroupBarrier();
      if (workgroupUniformLoad(&sApgStop) != 0u) { break; }
    }
  }

  // Non-finite safeguard: restore starting impulses if anything went non-finite.
  var anyBad = false;
  for (var a = lane; a < n; a += 32u) {
    if (!pinch_is_finite(sX[a])) { anyBad = true; }
  }
  if (p_any(anyBad, lane)) {
    for (var a = lane; a < n; a += 32u) { sX[a] = sL0[a]; }
  }
  workgroupBarrier();
}

@compute @workgroup_size(32)
fn pinch_solve(@builtin(local_invocation_id) lid: vec3u) {
  let lane = lid.x;
  if (lane == 0u) {
    sNgU = pinchU[PINCH_U_META];
    sSolvedAny = 0u;
  }
  workgroupBarrier();
  let ng = workgroupUniformLoad(&sNgU);
  if (ng == 0u) { return; }

  for (var g = 0u; g < ng; g++) {
    let base = pinchU[PINCH_U_GS + g];
    if (lane == 0u) {
      sNU = pinchU[PINCH_U_GS + g + 1u] - base;
      sLU = pinchF[PINCH_F_L + g];
    }
    workgroupBarrier();
    let n = workgroupUniformLoad(&sNU);
    if (n == 0u || n > PINCH_NB) { continue; }
    let pinchL = workgroupUniformLoad(&sLU);
    let gOff = pinchU[PINCH_U_GOFF + g];

    // Load G into bank-conflict-free SRAM layout.
    if (n <= 32u) {
      for (var e = lane; e < n * n; e += 32u) {
        let r = e / n;
        let c = e - r * n;
        sMat[c * 33u + r] = pinchF[PINCH_F_G + gOff + e];
      }
    } else {
      for (var e = lane; e < n * n; e += 32u) {
        sMat[e] = pinchF[PINCH_F_G + gOff + e];
      }
    }

    // Evaluate live free velocity RHS sU[a] and load warm impulses sL0[a].
    for (var a = lane; a < n; a += 32u) {
      let r = pinchU[PINCH_U_ROWID + base + a];
      let d = pinchU[PINCH_U_DIR + base + a];
      let o = r * ROWS;
      let bs = pinch_row_bodies(r);
      let ta = pinch_load_twist(bs.x);
      let tb = pinch_load_twist(bs.y);
      let dir = pinch_row_dir(o, d);
      let ra = pinch_row_ra(o, d);
      let rb = pinch_row_rb(o, d);
      let vrel = (tb[0] + cross(tb[1], rb)) - (ta[0] + cross(ta[1], ra));
      var bias = select(0.0, rows[o + 1u].w, d == 0u);
      if (EXTRA == 1u && d > 0u && rows[o + PO].w == 2.0) {
        let e = rows[o + PO + 2u].xyz;
        bias = F_ANCHOR_BETA * dot(dir, e) / P.dt;
      }
      let u = dot(dir, vrel) + bias;
      let lam = rows[o + 6u];
      let l0 = select(select(lam.z, lam.y, d == 1u), lam.x, d == 0u);

      sU[a] = u;
      sL0[a] = l0;
      sX[a] = l0;
      sY[a] = l0;
      sMu[a] = pinchF[PINCH_F_MU + base + a];
      sCreg[a] = pinchF[PINCH_F_CREG + base + a];
      sPatch[a] = vec2u(pinchU[PINCH_U_PATCH_LO + base + a], pinchU[PINCH_U_PATCH_HI + base + a]);
      pinchF[PINCH_F_RHS + base + a] = u;
      pinchF[PINCH_F_LAM0 + base + a] = l0;
    }
    workgroupBarrier();

    pinch_apg_solve(n, pinchL, lane);

    for (var a = lane; a < n; a += 32u) {
      pinchF[PINCH_F_LAM + base + a] = sX[a];
    }

    // Scatter solved impulses to rows, free-body velocities, and articulated link impulses on lane 0 (race-free).
    if (lane == 0u) {
      sSolvedAny = 1u;
      for (var a = 0u; a < n; a++) {
        let dl = sX[a] - sL0[a];
        if (dl == 0.0) { continue; }
        let r = pinchU[PINCH_U_ROWID + base + a];
        let d = pinchU[PINCH_U_DIR + base + a];
        let o = r * ROWS;
        if (d == 0u) {
          rows[o + 6u].x = sX[a];
          if (PATCH == 1u && EXTRA == 1u && rows[o + PO].w != 1.0) {
            let us = atomicLoad(&sched[S_RUNIT + r]);
            art[A_ULOAD + us] += dl;
          }
        } else if (d == 1u) {
          rows[o + 6u].y = sX[a];
        } else {
          rows[o + 6u].z = sX[a];
        }

        let bs = pinch_row_bodies(r);
        let ba = bs.x;
        let bb = bs.y;
        let rsp = o + 7u + d * 4u;
        if (ba >= 0 && body_kind(ba) == 1u) {
          vel[u32(ba) * 2u] += vec4f(rows[rsp].xyz * dl, 0.0);
          vel[u32(ba) * 2u + 1u] += vec4f(rows[rsp + 1u].xyz * dl, 0.0);
        }
        if (bb >= 0 && body_kind(bb) == 1u) {
          vel[u32(bb) * 2u] += vec4f(rows[rsp + 2u].xyz * dl, 0.0);
          vel[u32(bb) * 2u + 1u] += vec4f(rows[rsp + 3u].xyz * dl, 0.0);
        }
        let dir = pinch_row_dir(o, d);
        let ra = pinch_row_ra(o, d);
        let rb = pinch_row_rb(o, d);
        let imp = dir * dl;
        pinch_add_link_imp(ba, -imp, -cross(ra, imp));
        pinch_add_link_imp(bb, imp, cross(rb, imp));
      }
    }
    workgroupBarrier();
  }

  // Propagate accumulated link impulses through articulations in parallel.
  if (workgroupUniformLoad(&sSolvedAny) != 0u && NA > 0u) {
    storageBarrier();
    for (var a = lane; a < NA; a += 32u) {
      pinch_art_apply(a);
    }
  }
}
`
  );
}

// In-sweep pinch block APG solver hook embedded inside solveCoreWGSL (WG = 256).
// Executes after free-body gravity and PGS position sweeps (before velocity pass and integration),
// matching steel-metal's Colored/Solve.metal `solve_pinch_blocks`.
export function pinchSolveHookWGSL(C0, { hasArt = true, artPar = false, hasPatch = false } = {}) {
  const C = mergePinchConstants(C0);
  const sg32 = Boolean(C.SG32);

  return /* wgsl */ `
var<workgroup> pU: array<f32, PINCH_NB>;
var<workgroup> pL0: array<f32, PINCH_NB>;
var<workgroup> pMu: array<f32, PINCH_NB>;
var<workgroup> pCreg: array<f32, PINCH_NB>;
var<workgroup> pPatch: array<vec2u, PINCH_NB>;
var<workgroup> pX: array<f32, PINCH_NB>;
var<workgroup> pY: array<f32, PINCH_NB>;
var<workgroup> pGrad: array<f32, PINCH_NB>;
// Bank-conflict-free Delassus SRAM:
//  - n <= 32: transposed with padded stride 33 (pMat[b * 33 + a] = G[a, b])
//  - n >  32: column-major stride n (pMat[b * n + a] = G[a, b])
var<workgroup> pMat: array<f32, PINCH_SHG>;
var<workgroup> pSolvedAny: u32;
var<workgroup> pNgU: u32;
var<workgroup> pNU: u32;
var<workgroup> pLU: f32;
var<workgroup> pApgStop: u32;
var<workgroup> pApgBeta: f32;
${
  sg32
    ? ''
    : `
var<workgroup> pDy: array<f32, PINCH_NB>;
var<workgroup> pCand: array<f32, PINCH_NB>;
var<workgroup> pXn: array<f32, PINCH_NB>;
var<workgroup> pRedF: array<f32, 32>;
var<workgroup> pRedU: array<u32, 32>;
`
}
fn pinch_row_bodies(r: u32) -> vec2i {
  let us = atomicLoad(&sched[S_RUNIT + r]);
  let key = atomicLoad(&sched[S_UKEY + us]);
  return vec2i(i32(key & 0xffffu) - 1, i32(key >> 16u) - 1);
}

fn pinch_row_dir(o: u32, d: u32) -> vec3f {
  if (d == 0u) { return rows[o].xyz; }
  if (d == 1u) { return rows[o + 1u].xyz; }
  return rows[o + 2u].xyz;
}

fn pinch_row_ra(o: u32, d: u32) -> vec3f {
  if (d > 0u && EXTRA == 1u) { return rows[o + PO].xyz; }
  return rows[o + 3u].xyz;
}

fn pinch_row_rb(o: u32, d: u32) -> vec3f {
  if (d > 0u && EXTRA == 1u) { return rows[o + PO + 1u].xyz; }
  return rows[o + 4u].xyz;
}

fn pinch_mask_bit(bit: u32) -> vec2u {
  if (bit < 32u) { return vec2u(1u << bit, 0u); }
  return vec2u(0u, 1u << (bit - 32u));
}

fn pinch_mask_has(m: vec2u, bit: u32) -> bool {
  if (bit < 32u) { return (m.x & (1u << bit)) != 0u; }
  return (m.y & (1u << (bit - 32u))) != 0u;
}

fn pinch_is_finite(x: f32) -> bool {
  return x == x && abs(x) < 3.4e38;
}
${
  sg32
    ? ''
    : `
fn p_sum_f32(v: f32, tid: u32) -> f32 {
  if (tid < 32u) { pRedF[tid] = v; }
  workgroupBarrier();
  var s = 0.0;
  if (tid < 32u) {
    for (var i = 0u; i < 32u; i++) { s += pRedF[i]; }
  }
  workgroupBarrier();
  return s;
}

fn p_max_f32(v: f32, tid: u32) -> f32 {
  if (tid < 32u) { pRedF[tid] = v; }
  workgroupBarrier();
  var m = pRedF[0];
  if (tid < 32u) {
    for (var i = 1u; i < 32u; i++) { m = max(m, pRedF[i]); }
  }
  workgroupBarrier();
  return m;
}

fn p_any(cond: bool, tid: u32) -> bool {
  if (tid < 32u) { pRedU[tid] = select(0u, 1u, cond); }
  workgroupBarrier();
  var r = 0u;
  for (var i = 0u; i < 32u; i++) { r |= pRedU[i]; }
  workgroupBarrier();
  return r != 0u;
}
`
}
fn pinch_apg_solve_wg(n: u32, pinchL: f32, tid: u32) {
  let step = 1.0 / pinchL;
  var theta = 1.0;

  if (n <= 32u) {
${
  sg32
    ? `    if (tid < 32u) {
      let a = tid;
      let is_active = a < n;
      let u_a = select(0.0, pU[a], is_active);
      let l0_a = select(0.0, pL0[a], is_active);
      let mu_a = select(0.0, pMu[a], is_active);
      let creg_a = select(0.0, pCreg[a], is_active);
      let isNormal = is_active && mu_a >= 0.0;
      let nSlot = select(-1, i32(-mu_a + 0.5) - 1, is_active && mu_a < 0.0);
      let parentMu = select(0.0, pMu[u32(max(nSlot, 0))], nSlot >= 0);
      let parentMask = select(0u, pPatch[u32(max(nSlot, 0))].x, nSlot >= 0);
      let pooledPatch = subgroupAny(nSlot >= 0 && parentMask != 0u && parentMask != (1u << u32(max(nSlot, 0))));
      let isT1 = nSlot >= 0 && i32(a) == nSlot + 1;
      let isT2 = nSlot >= 0 && i32(a) == nSlot + 2;
      var x_a = l0_a;
      var y_a = l0_a;

      for (var it = 0u; it < PINCH_INNER_MAX; it++) {
        let dy_a = select(0.0, y_a - l0_a, is_active);
        var grad_a = u_a + creg_a * y_a;
        if (is_active) {
          for (var b = 0u; b < n; b++) {
            grad_a += pMat[b * 33u + a] * subgroupShuffle(dy_a, b);
          }
        } else {
          for (var b = 0u; b < n; b++) {
            _ = subgroupShuffle(dy_a, b);
          }
        }
        let cand_a = y_a - step * grad_a;
        var xn_a = select(0.0, max(cand_a, 0.0), isNormal);
        var parentLoad = subgroupShuffle(xn_a, u32(max(nSlot, 0)));
        if (pooledPatch) {
          var sumLoad = 0.0;
          for (var b = 0u; b < n; b++) {
            let xb = subgroupShuffle(xn_a, b);
            if ((parentMask & (1u << b)) != 0u) { sumLoad += xb; }
          }
          if (parentMask != 0u) { parentLoad = sumLoad; }
        }
        let partnerIdx = select(u32(max(i32(a) - 1, 0)), a + 1u, isT1);
        let partnerCand = subgroupShuffle(cand_a, partnerIdx);
        if (isT1 || isT2) {
          if (parentMu > 0.0) {
            let radius = max(parentMu * parentLoad, 0.0);
            let t1 = select(partnerCand, cand_a, isT1);
            let t2 = select(cand_a, partnerCand, isT1);
            let mag = sqrt(t1 * t1 + t2 * t2);
            if (mag > radius) {
              let sc = select(0.0, radius / mag, mag > 0.0);
              xn_a = cand_a * sc;
            } else {
              xn_a = cand_a;
            }
          } else {
            xn_a = 0.0;
          }
        }
        let rdot = subgroupAdd(select(0.0, grad_a * (xn_a - x_a), is_active));
        var thetaNext = 0.5 * (-theta * theta + theta * sqrt(theta * theta + 4.0));
        var beta = theta * (1.0 - theta) / (theta * theta + thetaNext);
        if (rdot > 0.0) {
          beta = 0.0;
          thetaNext = 1.0;
        }
        let moved = subgroupMax(select(0.0, abs(xn_a - x_a), is_active));
        if (is_active) {
          y_a = xn_a + beta * (xn_a - x_a);
          x_a = xn_a;
        }
        theta = thetaNext;
        if (moved * pinchL < F_PINCH_TOL) { break; }
      }
      if (is_active) { pX[a] = x_a; }
    }
    workgroupBarrier();`
    : `    let in_sg0 = tid < 32u;
    let a = tid & 31u;
    let is_active = in_sg0 && a < n;
    let u_a = select(0.0, pU[a], is_active);
    let l0_a = select(0.0, pL0[a], is_active);
    let mu_a = select(0.0, pMu[a], is_active);
    let creg_a = select(0.0, pCreg[a], is_active);
    let isNormal = is_active && mu_a >= 0.0;
    let nSlot = select(-1, i32(-mu_a + 0.5) - 1, is_active && mu_a < 0.0);
    let parentMu = select(0.0, pMu[u32(max(nSlot, 0))], nSlot >= 0);
    let parentMask = select(0u, pPatch[u32(max(nSlot, 0))].x, nSlot >= 0);
    let pooledPatch = p_any(nSlot >= 0 && parentMask != 0u && parentMask != (1u << u32(max(nSlot, 0))), tid);
    let isT1 = nSlot >= 0 && i32(a) == nSlot + 1;
    let isT2 = nSlot >= 0 && i32(a) == nSlot + 2;
    var x_a = l0_a;
    var y_a = l0_a;

    for (var it = 0u; it < PINCH_INNER_MAX; it++) {
      if (in_sg0) { pDy[a] = select(0.0, y_a - l0_a, is_active); }
      workgroupBarrier();
      var grad_a = u_a + creg_a * y_a;
      if (is_active) {
        for (var b = 0u; b < n; b++) {
          grad_a += pMat[b * 33u + a] * pDy[b];
        }
      }
      let cand_a = y_a - step * grad_a;
      var xn_a = select(0.0, max(cand_a, 0.0), isNormal);
      if (in_sg0) {
        pCand[a] = cand_a;
        pXn[a] = xn_a;
      }
      workgroupBarrier();
      if (isT1 || isT2) {
        var parentLoad = pXn[u32(max(nSlot, 0))];
        if (pooledPatch && parentMask != 0u) {
          var sumLoad = 0.0;
          for (var b = 0u; b < n; b++) {
            if ((parentMask & (1u << b)) != 0u) { sumLoad += pXn[b]; }
          }
          parentLoad = sumLoad;
        }
        let partnerIdx = select(u32(max(i32(a) - 1, 0)), a + 1u, isT1);
        let partnerCand = pCand[partnerIdx];
        if (parentMu > 0.0) {
          let radius = max(parentMu * parentLoad, 0.0);
          let t1 = select(partnerCand, cand_a, isT1);
          let t2 = select(cand_a, partnerCand, isT1);
          let mag = sqrt(t1 * t1 + t2 * t2);
          if (mag > radius) {
            let sc = select(0.0, radius / mag, mag > 0.0);
            xn_a = cand_a * sc;
          } else {
            xn_a = cand_a;
          }
        } else {
          xn_a = 0.0;
        }
      }
      let rdot = p_sum_f32(select(0.0, grad_a * (xn_a - x_a), is_active), tid);
      var thetaNext = 0.5 * (-theta * theta + theta * sqrt(theta * theta + 4.0));
      var beta = theta * (1.0 - theta) / (theta * theta + thetaNext);
      if (rdot > 0.0) {
        beta = 0.0;
        thetaNext = 1.0;
      }
      let moved = p_max_f32(select(0.0, abs(xn_a - x_a), is_active), tid);
      if (is_active) {
        y_a = xn_a + beta * (xn_a - x_a);
        x_a = xn_a;
      }
      theta = thetaNext;
      if (tid == 0u) { pApgStop = select(0u, 1u, moved * pinchL < F_PINCH_TOL); }
      workgroupBarrier();
      if (workgroupUniformLoad(&pApgStop) != 0u) { break; }
    }
    if (is_active) { pX[a] = x_a; }
    workgroupBarrier();`
}
  } else {
    // n in (32..PINCH_NB]: column-major pMat[b * n + a] = G[a, b] (zero bank conflicts).
    let in_sg0 = tid < 32u;
    let lane = tid & 31u;
    let active1 = in_sg0 && (lane + 32u) < n;
    let u0 = select(0.0, pU[lane], in_sg0);
    let l00 = select(0.0, pL0[lane], in_sg0);
    let creg0 = select(0.0, pCreg[lane], in_sg0);
    var x0 = select(0.0, pX[lane], in_sg0);
    var y0 = select(0.0, pY[lane], in_sg0);
    let u1 = select(0.0, pU[lane + 32u], active1);
    let l01 = select(0.0, pL0[lane + 32u], active1);
    let creg1 = select(0.0, pCreg[lane + 32u], active1);
    var x1 = select(0.0, pX[lane + 32u], active1);
    var y1 = select(0.0, pY[lane + 32u], active1);

    for (var it = 0u; it < PINCH_INNER_MAX; it++) {
${
  sg32
    ? `      if (in_sg0) {
        let d0 = y0 - l00;
        let d1 = select(0.0, y1 - l01, active1);
        var acc0 = u0 + creg0 * y0;
        var acc1 = select(0.0, u1 + creg1 * y1, active1);
        for (var b = 0u; b < 32u; b++) {
          let dy = subgroupShuffle(d0, b);
          let colOff = b * n;
          acc0 += pMat[colOff + lane] * dy;
          if (active1) { acc1 += pMat[colOff + lane + 32u] * dy; }
        }
        for (var b = 32u; b < n; b++) {
          let dy = subgroupShuffle(d1, b - 32u);
          let colOff = b * n;
          acc0 += pMat[colOff + lane] * dy;
          if (active1) { acc1 += pMat[colOff + lane + 32u] * dy; }
        }
        pGrad[lane] = acc0;
        if (active1) { pGrad[lane + 32u] = acc1; }
      }`
    : `      if (in_sg0) {
        pDy[lane] = y0 - l00;
        if (active1) { pDy[lane + 32u] = y1 - l01; }
      }
      workgroupBarrier();
      if (in_sg0) {
        var acc0 = u0 + creg0 * y0;
        var acc1 = select(0.0, u1 + creg1 * y1, active1);
        for (var b = 0u; b < n; b++) {
          let dy = pDy[b];
          let colOff = b * n;
          acc0 += pMat[colOff + lane] * dy;
          if (active1) { acc1 += pMat[colOff + lane + 32u] * dy; }
        }
        pGrad[lane] = acc0;
        if (active1) { pGrad[lane + 32u] = acc1; }
      }`
}
      workgroupBarrier();

      var rdot = 0.0;
      var moved = 0.0;
      if (in_sg0) {
        for (var a = lane; a < n; a += 32u) {
          if (pMu[a] >= 0.0) {
            let ya = select(y1, y0, a < 32u);
            let xa = select(x1, x0, a < 32u);
            let ga = pGrad[a];
            let xn = max(ya - step * ga, 0.0);
            rdot += ga * (xn - xa);
            moved = max(moved, abs(xn - xa));
            pGrad[a] = xn;
          }
        }
      }
      workgroupBarrier();

      if (in_sg0) {
        for (var a = lane; a < n; a += 32u) {
          let mu = pMu[a];
          if (mu >= 0.0 && a + 2u < n && pMu[a + 1u] < 0.0) {
            var t1 = 0.0;
            var t2 = 0.0;
            if (mu > 0.0) {
              let pm = pPatch[a];
              let selfBit = pinch_mask_bit(a);
              var load = pGrad[a];
              if ((pm.x != 0u || pm.y != 0u) && (pm.x != selfBit.x || pm.y != selfBit.y)) {
                load = 0.0;
                for (var b = 0u; b < n; b++) {
                  if (pinch_mask_has(pm, b)) { load += pGrad[b]; }
                }
              }
              let radius = max(mu * load, 0.0);
              t1 = pY[a + 1u] - step * pGrad[a + 1u];
              t2 = pY[a + 2u] - step * pGrad[a + 2u];
              let mag = sqrt(t1 * t1 + t2 * t2);
              if (mag > radius) {
                let sc = select(0.0, radius / mag, mag > 0.0);
                t1 *= sc;
                t2 *= sc;
              }
            }
            rdot += pGrad[a + 1u] * (t1 - pX[a + 1u]) + pGrad[a + 2u] * (t2 - pX[a + 2u]);
            moved = max(moved, max(abs(t1 - pX[a + 1u]), abs(t2 - pX[a + 2u])));
            pGrad[a + 1u] = t1;
            pGrad[a + 2u] = t2;
          }
        }
${
  sg32
    ? `        rdot = subgroupAdd(rdot);
        moved = subgroupMax(moved);
        var thetaNext = 0.5 * (-theta * theta + theta * sqrt(theta * theta + 4.0));
        var beta = theta * (1.0 - theta) / (theta * theta + thetaNext);
        if (rdot > 0.0) {
          beta = 0.0;
          thetaNext = 1.0;
        }
        theta = thetaNext;
        if (lane == 0u) {
          pApgBeta = beta;
          pApgStop = select(0u, 1u, moved * pinchL < F_PINCH_TOL);
        }`
    : ''
}      }
${
  sg32
    ? ''
    : `      rdot = p_sum_f32(rdot, tid);
      moved = p_max_f32(moved, tid);
      if (tid == 0u) {
        var thetaNext = 0.5 * (-theta * theta + theta * sqrt(theta * theta + 4.0));
        var beta = theta * (1.0 - theta) / (theta * theta + thetaNext);
        if (rdot > 0.0) {
          beta = 0.0;
          thetaNext = 1.0;
        }
        theta = thetaNext;
        pApgBeta = beta;
        pApgStop = select(0u, 1u, moved * pinchL < F_PINCH_TOL);
      }`
}
      workgroupBarrier();
      let beta_u = pApgBeta;
      if (in_sg0) {
        let xn0 = pGrad[lane];
        y0 = xn0 + beta_u * (xn0 - x0);
        x0 = xn0;
        pY[lane] = y0;
        pX[lane] = x0;
        if (active1) {
          let xn1 = pGrad[lane + 32u];
          y1 = xn1 + beta_u * (xn1 - x1);
          x1 = xn1;
          pY[lane + 32u] = y1;
          pX[lane + 32u] = x1;
        }
      }
      workgroupBarrier();
      if (workgroupUniformLoad(&pApgStop) != 0u) { break; }
    }
  }

  // Non-finite safeguard: restore starting impulses if anything went non-finite.
  if (tid == 0u) {
    var bad = 0u;
    for (var a = 0u; a < n; a++) {
      if (!pinch_is_finite(pX[a])) { bad = 1u; break; }
    }
    if (bad != 0u) {
      for (var a = 0u; a < n; a++) { pX[a] = pL0[a]; }
    }
  }
  workgroupBarrier();
}

fn solve_pinch_blocks(tid: u32, it: u32) {
  if (it == 0u) { return; }
  if (tid == 0u) {
    pNgU = pinchU[PINCH_U_META];
    pSolvedAny = 0u;
  }
  let ng = workgroupUniformLoad(&pNgU);
  if (ng == 0u) { return; }

  for (var g = 0u; g < ng; g++) {
    let base = pinchU[PINCH_U_GS + g];
    if (tid == 0u) {
      pNU = pinchU[PINCH_U_GS + g + 1u] - base;
      pLU = pinchF[PINCH_F_L + g];
    }
    let n = workgroupUniformLoad(&pNU);
    if (n == 0u || n > PINCH_NB) { continue; }
    let pinchL = workgroupUniformLoad(&pLU);
    let gOff = pinchU[PINCH_U_GOFF + g];

    // Load G into bank-conflict-free SRAM layout across the workgroup.
    if (n <= 32u) {
      for (var e = tid; e < n * n; e += WG) {
        let r = e / n;
        let c = e - r * n;
        pMat[c * 33u + r] = pinchF[PINCH_F_G + gOff + e];
      }
    } else {
      for (var e = tid; e < n * n; e += WG) {
        pMat[e] = pinchF[PINCH_F_G + gOff + e];
      }
    }

    // Evaluate live free velocity RHS pU[a] from post-gravity/post-PGS twists tw[] and load warm impulses pL0[a].
    for (var a = tid; a < n; a += WG) {
      let r = pinchU[PINCH_U_ROWID + base + a];
      let d = pinchU[PINCH_U_DIR + base + a];
      let o = r * ROWS;
      let bs = pinch_row_bodies(r);
      let ta = load_tw(bs.x);
      let tb = load_tw(bs.y);
      let dir = pinch_row_dir(o, d);
      let ra = pinch_row_ra(o, d);
      let rb = pinch_row_rb(o, d);
      let vrel = (tb[0] + cross(tb[1], rb)) - (ta[0] + cross(ta[1], ra));
      var bias = select(0.0, rows[o + 1u].w, d == 0u);
      if (EXTRA == 1u && d > 0u && rows[o + PO].w == 2.0) {
        let e = rows[o + PO + 2u].xyz;
        bias = F_ANCHOR_BETA * dot(dir, e) / P.dt;
      }
      let u = dot(dir, vrel) + bias;
      let lam = rows[o + 6u];
      let l0 = select(select(lam.z, lam.y, d == 1u), lam.x, d == 0u);

      pU[a] = u;
      pL0[a] = l0;
      pX[a] = l0;
      pY[a] = l0;
      pMu[a] = pinchF[PINCH_F_MU + base + a];
      pCreg[a] = pinchF[PINCH_F_CREG + base + a];
      pPatch[a] = vec2u(pinchU[PINCH_U_PATCH_LO + base + a], pinchU[PINCH_U_PATCH_HI + base + a]);
      pinchF[PINCH_F_RHS + base + a] = u;
      pinchF[PINCH_F_LAM0 + base + a] = l0;
    }
    workgroupBarrier();

    pinch_apg_solve_wg(n, pinchL, tid);

    for (var a = tid; a < n; a += WG) {
      pinchF[PINCH_F_LAM + base + a] = pX[a];
    }

    // Scatter solved impulses to rows, free-body twists tw[], and articulated link impulses imp[] on tid 0 (race-free).
    if (tid == 0u) {
      pSolvedAny = 1u;
      for (var a = 0u; a < n; a++) {
        let dl = pX[a] - pL0[a];
        if (dl == 0.0) { continue; }
        let r = pinchU[PINCH_U_ROWID + base + a];
        let d = pinchU[PINCH_U_DIR + base + a];
        let o = r * ROWS;
        if (d == 0u) {
          rows[o + 6u].x = pX[a];
${hasPatch ? '          if (EXTRA == 1u && rows[o + PO].w != 1.0) { add_unit_load(atomicLoad(&sched[S_RUNIT + r]), dl); }\n' : ''}        } else if (d == 1u) {
          rows[o + 6u].y = pX[a];
        } else {
          rows[o + 6u].z = pX[a];
        }

        let bs = pinch_row_bodies(r);
        let ba = bs.x;
        let bb = bs.y;
        let rsp = o + 7u + d * 4u;
        if (ba >= 0 && body_kind(ba) == 1u) {
          tw[u32(ba) * 2u] += vec4f(rows[rsp].xyz * dl, 0.0);
          tw[u32(ba) * 2u + 1u] += vec4f(rows[rsp + 1u].xyz * dl, 0.0);
        }
        if (bb >= 0 && body_kind(bb) == 1u) {
          tw[u32(bb) * 2u] += vec4f(rows[rsp + 2u].xyz * dl, 0.0);
          tw[u32(bb) * 2u + 1u] += vec4f(rows[rsp + 3u].xyz * dl, 0.0);
        }
        let dir = pinch_row_dir(o, d);
        let ra = pinch_row_ra(o, d);
        let rb = pinch_row_rb(o, d);
        let f_imp = dir * dl;
        add_imp(ba, -f_imp, -cross(ra, f_imp));
        add_imp(bb, f_imp, cross(rb, f_imp));
      }
    }
    workgroupBarrier();
  }
${
  hasArt
    ? `  // Propagate accumulated link impulses through articulations into aqd[], art[L_V], and tw[].
  if (workgroupUniformLoad(&pSolvedAny) != 0u) {
    ${
      artPar
        ? 'if (workgroupUniformLoad(&wLpOk) != 0u) { art_contact_impulses_wg(tid); } else if (tid < NA) { art_contact_impulses(tid); }'
        : 'if (tid < NA) { art_contact_impulses(tid); }'
    }
    workgroupBarrier();
  }
`
    : ''
}}
`;
}

import { ART_MIN, ART_ACCESS, ART_SOLVE } from '../artwgsl.js';
import { pinchBufferLayout } from '../pinch.js';
import { HEADER, BODY } from './common.js';
import { pinchSolveHookWGSL } from './pinch.js';

const DEFAULT_PINCH_CONSTS = pinchBufferLayout().constants;

function defaultsWGSL(C, defs) {
  let s = '';
  for (const [k, v] of Object.entries(defs)) {
    if (C[k] === undefined) {
      s += k.startsWith('F_') ? `const ${k}: f32 = ${Number(v).toExponential()};\n` : `const ${k}: u32 = ${v}u;\n`;
    }
  }
  return s;
}

// Open-addressed tables in `warm` (0 = empty, 32 linear probes from key % size), filled concurrently, then read
// after a barrier. Claiming a slot would take atomicCompareExchangeWeak, but iOS rejects the Metal that WebKit emits
// for it without the fix in https://bugs.webkit.org/show_bug.cgi?id=323873. So the largest key keeps a slot instead,
// and the invocation that displaces a smaller key carries it on: every key ends up on its own probe path, once.
const WARM_TABLE = /* wgsl */ `
const NO_SLOT: u32 = 0xffffffffu;
// Adds a nonzero key; returns the empty slot this call filled, if any (keys can still move until the barrier).
fn warm_insert(base: u32, size: u32, key: u32) -> u32 {
  var k = key;
  var h = k % size;
  for (var step = 0u; step < size; step++) {
    let old = atomicMax(&warm[base + h], k);
    if (old == 0u) { return h; }
    if (old == k) { break; }
    k = min(k, old);
    h = (h + 1u) % size;
    if ((h + size - k % size) % size >= 32u) { break; }
  }
  return NO_SLOT;
}
fn warm_find(base: u32, size: u32, key: u32) -> u32 {
  var h = key % size;
  for (var probe = 0u; probe < 32u; probe++) {
    let k = atomicLoad(&warm[base + h]);
    if (k == key) { return h; }
    if (k == 0u) { break; }
    h = (h + 1u) % size;
  }
  return NO_SLOT;
}
`;

const SOLVE_DEFAULTS = {
  CONV_EPS_ON: 0,
  F_CONV_EPS: 0,
  SPARSE_TORS: 0,
  MAXTORS: 1,
  A_TORS: 0,
  S_UTORS: 0,
  S_TMEM: 0,
  HERTZ: 0,
  DIRECT_CLOSURE: 0,
  NCLOS_BLOCKS: 0,
  MAX_BLOCK_ROWS: 1,
  F_CLOS_CFM: 1e-6,
  SU_CBLK: 0,
  A_CLOS_J: 0,
  A_CLOS_Y: 0,
  A_CLOS_RHS: 0,
  A_CLOS_LAM: 0,
  A_CLOS_G: 0,
  PINCH_BLOCKS: 0,
  S_PINCH_OWNED: 0,
  HAS_CABLES: 0,
  ROD_NB: 0,
  ROD_PROP_INT: 1,
  RU_SB: 0,
  A_ROD_ACT: 0,
  PREP_AMORT: 0,
  A_VMEAN: 0,
  S_WH_EXT: 0,
  S_WH_LIST: 0,
  S_AH_EXT: 0,
  S_AH_LIST: 0,
  JT_FIXED: 3,
  JT_DISTANCE: 5,
};

function solveFlags(C) {
  const hasArt = (C.NA ?? 1) > 0;
  const directClosure = (C.DIRECT_CLOSURE ?? 0) === 1;
  const hasLoops = hasArt && !directClosure && (C.NLOOP ?? 0) > 0;
  const hasMimics = hasArt && (C.NMIMIC ?? 0) > 0;
  const hasDense = hasArt && ((C.MAXLP ?? 2) > 1 || hasLoops || hasMimics);
  const hasSleep = (C.SLEEP ?? 0) === 1;
  const hasPatch = (C.PATCH ?? 1) === 1;
  const hasExtra = (C.EXTRA ?? 1) === 1;
  const hasTors = (C.TORS ?? 0) === 1;
  const sparseTors = hasTors && (C.SPARSE_TORS ?? 0) === 1;
  const hasAng = (C.ANG ?? 0) === 1;
  const hasAngArt = hasAng && (C.ANG_ART ?? 0) === 1;
  const hasFmode = (C.FMODE ?? 0) > 0;
  const hasCompl = (C.COMPL ?? 0) === 1;
  const hasVpass = (C.VELITERS ?? 0) > 0;
  const hasVlimFree = (C.VLIM_FREE ?? 0) === 1;
  const hasCti = (C.CTI ?? 0) === 1;
  const hasNest = (C.NEST ?? 0) === 1;
  const convOn = (C.CONV_EPS_ON ?? 0) === 1;
  const pinchBlocks = (C.PINCH_BLOCKS ?? 0) === 1;
  const hasCables = (C.HAS_CABLES ?? 0) === 1;
  const hasFree = (C.HAS_FREE_BODIES ?? 1) === 1;
  const hasImp = hasArt || hasCables;
  return {
    hasArt,
    directClosure,
    hasLoops,
    hasMimics,
    hasDense,
    hasSleep,
    hasPatch,
    hasExtra,
    hasTors,
    sparseTors,
    hasAng,
    hasAngArt,
    hasFmode,
    hasCompl,
    hasVpass,
    hasVlimFree,
    hasCti,
    hasNest,
    convOn,
    pinchBlocks,
    hasCables,
    hasFree,
    hasImp,
    hasPrepAmort: (C.PREP_AMORT ?? 0) === 1,
  };
}

// With several solve workgroups, none of them writes a kinematic body: readers use its prescribed twist.
const KINEMATIC = /* wgsl */ `fn is_kinematic(b: i32) -> bool { return body_kind(b) == 1u && (body_flags(b) & 1u) != 0u; }
`;
const KINEMATIC_SNAP = /* wgsl */ `  if (is_kinematic(b)) {
    if (body_inactive(b)) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
    return array<vec3f, 2>(vel[b * 2].xyz, vel[b * 2 + 1].xyz);
  }
`;

function solveCoreWGSL(C, hooks = {}, splitPost = false) {
  const f = solveFlags(C);
  const {
    hasArt,
    directClosure,
    hasDense,
    hasSleep,
    hasPatch,
    hasExtra,
    hasTors,
    sparseTors,
    hasAng,
    hasAngArt,
    hasFmode,
    hasCompl,
    hasVpass,
    hasVlimFree,
    hasCti,
    hasNest,
    convOn,
    pinchBlocks,
    hasCables,
    hasFree,
    hasImp,
    hasPrepAmort,
  } = f;
  const defs = defaultsWGSL(C, pinchBlocks ? { ...SOLVE_DEFAULTS, ...DEFAULT_PINCH_CONSTS } : SOLVE_DEFAULTS);
  // One workgroup per bin of islands (prepare.js, buildBinsWGSL). Bins run at once and share the storage buffers, so
  // each writes only what its own nodes own; without bins these guards are empty and the shader is unchanged.
  const bins = splitPost && (C.BINS ?? 1) > 1;
  const only = (cond) => (bins ? `if (!${cond}) { continue; } ` : '');
  const when = (cond) => (bins ? `${cond} && ` : '');
  const row0 = bins ? 'wcs[0] + tid' : 'tid';
  const baseSramBytes = (C.NBP2 ?? 2) * 32 + (C.NDP ?? 1) * 4 + ((C.NCOL ?? 64) + 2) * 12 + 1024 + (C.MAX_BLOCK_ROWS ?? 1) * 8 + 384;
  const rodClampSramBytes = (C.ROD_NCLOS ?? 0) > 0 ? Math.max(C.ROD_NCLOS ?? 1, 1) * 84 : 0;
  const rodChunkSramBytes = ((C.ROD_CHUNK_ON ?? 0) === 1 ? (C.ROD_NCHUNK ?? 0) * 48 + Math.max(C.ROD_NA ?? 1, 1) * 28 + 192 : 0) + rodClampSramBytes;
  const pinchSramBytes = pinchBlocks
    ? (C.PINCH_SHG ?? DEFAULT_PINCH_CONSTS.PINCH_SHG) * 4 + (C.PINCH_NB ?? DEFAULT_PINCH_CONSTS.PINCH_NB) * (C.SG32 ? 36 : 48) + (C.SG32 ? 32 : 288)
    : 0;
  const dirSramCache = (C.NCLOS_BLOCKS ?? 0) > 0 && baseSramBytes + rodChunkSramBytes + pinchSramBytes + 9400 <= 32768;
  const dirNeedFallback = !dirSramCache || (C.MAX_BLOCK_ROWS ?? 65) > 64;
  const dirSpCache = dirSramCache && baseSramBytes + rodChunkSramBytes + pinchSramBytes + 9400 + 4400 <= 32768;
  const nlp = C.NLP ?? 1;
  const artParBytes = nlp * 176 + 64;
  const usedBeforeArtPar = baseSramBytes + rodChunkSramBytes + pinchSramBytes + (dirSramCache ? 9400 : 0) + (dirSpCache ? 4400 : 0);
  const artPar =
    (C.NA ?? 0) > 0 &&
    (C.NA ?? 0) <= 4 &&
    (C.NL ?? 0) >= 8 &&
    (C.MAXLP ?? 0) >= 8 &&
    (C.MAXPATH ?? 16) <= 8 &&
    nlp <= 128 &&
    usedBeforeArtPar + artParBytes <= 32000;
  const defaultDirectClosureWGSL =
    (C.NCLOS_BLOCKS ?? 0) > 0
      ? /* wgsl */ `
var<workgroup> wDirRhs: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wDirLam: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wDirSkip: u32;
var<workgroup> wDirAny: atomic<u32>;
${
  dirSramCache
    ? `const DIR_LIVE_MAX: u32 = 64u;
var<workgroup> wDirLive: array<u32, 64>;
var<workgroup> wDirInvD: array<f32, 64>;
var<workgroup> wDirY: array<f32, 64>;
var<workgroup> wDirL: array<f32, 2080>;
var<workgroup> wDirCachedBlk: u32;
var<workgroup> wDirLiveCnt: u32;
var<workgroup> wDirPiv: f32;
${
  dirSpCache
    ? `const DIR_SP_MAX: u32 = 8u;
var<workgroup> wDirSpCnt: array<u32, 64>;
var<workgroup> wDirSpDof: array<u32, 512>;
var<workgroup> wDirSpVal: array<f32, 512>;
`
    : ''
}`
    : ''
}
fn solve_direct_closures(tid: u32, it: u32) {
  // closureSolve already projected A_QDH before sweep 0; skip the redundant it==0 solve.
  if (it == 0u) { return; }
  let g_stride = MAX_BLOCK_ROWS * MAX_BLOCK_ROWS;
  var any_updated = false;
  for (var blk_id = 0u; blk_id < NCLOS_BLOCKS; blk_id++) {
    let bo = SU_CBLK + blk_id * 8u;
    let art_id = statU[bo + 0u];
    let row_start = statU[bo + 3u];
    let n = statU[bo + 4u];
    if (tid == 0u) {
      wDirSkip = select(0u, 1u, ${bins ? '!own_art(art_id) || ' : ''}n == 0u || (SLEEP == 1u && node_asleep(i32(NB + art_id))));
      atomicStore(&wDirAny, 0u);
    }
    if (workgroupUniformLoad(&wDirSkip) != 0u) { continue; }
    let ai = art_info(art_id);
    let g_base = A_CLOS_G + blk_id * g_stride;
${
  dirSramCache
    ? `    // Stage compact live-row Cholesky factor L (and sparse J rows when budgeted) into workgroup SRAM
    // once per substep (stays resident across all PGS iterations for NCLOS_BLOCKS == 1).
    if (workgroupUniformLoad(&wDirCachedBlk) != blk_id) {
      for (var a = tid; a < n; a += WG) {
        wDirRhs[a] = art[g_base + a * n + a];
      }
      workgroupBarrier();
      if (tid == 0u) {
        var m = 0u;
        for (var a = 0u; a < n; a++) {
          let diag = wDirRhs[a];
          if (diag > 0.0) {
            if (m < DIR_LIVE_MAX) {
              wDirLive[m] = a;
              wDirInvD[m] = 1.0 / diag;
            }
            m++;
          }
        }
        wDirLiveCnt = m;
        wDirCachedBlk = blk_id;
      }
      let m_stage = workgroupUniformLoad(&wDirLiveCnt);
      if (m_stage > 0u && m_stage <= DIR_LIVE_MAX) {
        let total_l = (m_stage * (m_stage + 1u)) >> 1u;
        for (var idx = tid; idx < total_l; idx += WG) {
          // Recover lower-triangle (p, q) with 0 <= q <= p < m_stage
          let pf = floor(0.5 * (sqrt(8.0 * f32(idx) + 1.0) - 1.0));
          var p = u32(pf);
          if (((p * (p + 1u)) >> 1u) > idx) { p--; }
          if ((((p + 1u) * (p + 2u)) >> 1u) <= idx) { p++; }
          let q = idx - ((p * (p + 1u)) >> 1u);
          let a = wDirLive[p];
          let b = wDirLive[q];
          wDirL[idx] = art[g_base + a * n + b];
        }
${
  dirSpCache
    ? `        for (var p = tid; p < m_stage; p += WG) {
          let ra = row_start + wDirLive[p];
          let ja_base = A_CLOS_J + ra * NDA;
          let sp_base = p * DIR_SP_MAX;
          var cnt = 0u;
          for (var k = 0u; k < ai.w; k++) {
            let jk = art[ja_base + k];
            if (jk != 0.0) {
              if (cnt < DIR_SP_MAX) {
                wDirSpDof[sp_base + cnt] = k;
                wDirSpVal[sp_base + cnt] = jk;
              }
              cnt += 1u;
            }
          }
          wDirSpCnt[p] = cnt;
        }
`
    : ''
}      }
      workgroupBarrier();
    }
    let m_live = workgroupUniformLoad(&wDirLiveCnt);
    if (m_live == 0u) { continue; }
    if (m_live <= DIR_LIVE_MAX) {
      for (var p = tid; p < m_live; p += WG) {
        let a = wDirLive[p];
        let ra = row_start + a;
        var jv = 0.0;
${
  dirSpCache
    ? `        let sp_cnt = wDirSpCnt[p];
        if (sp_cnt <= DIR_SP_MAX) {
          let sp_base = p * DIR_SP_MAX;
          for (var si = 0u; si < sp_cnt; si++) {
            jv += wDirSpVal[sp_base + si] * aqd[ai.z + wDirSpDof[sp_base + si]];
          }
        } else {
          for (var k = 0u; k < ai.w; k++) {
            jv += art[A_CLOS_J + ra * NDA + k] * aqd[ai.z + k];
          }
        }`
    : `        for (var k = 0u; k < ai.w; k++) {
          jv += art[A_CLOS_J + ra * NDA + k] * aqd[ai.z + k];
        }`
}
        let r = -(jv + art[A_CLOS_RHS + ra] + F_CLOS_CFM * art[A_CLOS_LAM + ra]);
        wDirY[p] = r;
        if (abs(r) > 1e-7) { atomicStore(&wDirAny, 1u); }
      }
      workgroupBarrier();
      if (tid == 0u) { wDirSkip = select(1u, 0u, atomicLoad(&wDirAny) != 0u); }
      if (workgroupUniformLoad(&wDirSkip) != 0u) { continue; }
      any_updated = true;

      // Parallel column-oriented L1 workgroup-SRAM triangular solve on ONLY the m_live independent pivots.
      // Preserves exact FMA order for both forward (q ascending) and backward (p descending) sweeps.
      for (var q = 0u; q < m_live; q++) {
        if (tid == 0u) {
          let yq = wDirY[q] * wDirInvD[q];
          wDirY[q] = yq;
          wDirPiv = yq;
        }
        let yq = workgroupUniformLoad(&wDirPiv);
        if (yq != 0.0) {
          for (var p = q + 1u + tid; p < m_live; p += WG) {
            let off = (p * (p + 1u)) >> 1u;
            wDirY[p] = fma(-wDirL[off + q], yq, wDirY[p]);
          }
          workgroupBarrier();
        }
      }
      for (var ii = 0u; ii < m_live; ii++) {
        let p = m_live - 1u - ii;
        if (tid == 0u) {
          let lp = wDirY[p] * wDirInvD[p];
          wDirY[p] = lp;
          wDirPiv = lp;
        }
        let lp = workgroupUniformLoad(&wDirPiv);
        if (lp != 0.0) {
          let off = (p * (p + 1u)) >> 1u;
          for (var q = tid; q < p; q += WG) {
            wDirY[q] = fma(-wDirL[off + q], lp, wDirY[q]);
          }
          workgroupBarrier();
        }
      }

      for (var k = tid; k < ai.w; k += WG) {
        var dqd = 0.0;
        for (var p = 0u; p < m_live; p++) {
          let l = wDirY[p];
          if (l != 0.0) {
            let ra = row_start + wDirLive[p];
            dqd = fma(art[A_CLOS_Y + ra * NDA + k], l, dqd);
          }
        }
        aqd[ai.z + k] += dqd;
      }
      for (var p = tid; p < m_live; p += WG) {
        let l = wDirY[p];
        if (l != 0.0) {
          let ra = row_start + wDirLive[p];
          art[A_CLOS_LAM + ra] += l;
        }
      }
      workgroupBarrier();
      continue;
    }
`
    : ''
}
${
  dirNeedFallback
    ? `    // General fallback for > 64 live closure rows or tight workgroup-memory budgets.
    for (var a = tid; a < n; a += WG) {
      let ra = row_start + a;
      let diag = art[g_base + a * n + a];
      if (diag <= 0.0) {
        wDirRhs[a] = 0.0;
        wDirLam[a] = 0.0;
        continue;
      }
      var jv = 0.0;
      for (var k = 0u; k < ai.w; k++) {
        jv += art[A_CLOS_J + ra * NDA + k] * aqd[ai.z + k];
      }
      let r = -(jv + art[A_CLOS_RHS + ra] + F_CLOS_CFM * art[A_CLOS_LAM + ra]);
      wDirRhs[a] = r;
      wDirLam[a] = 0.0;
      if (abs(r) > 1e-7) { atomicStore(&wDirAny, 1u); }
    }
    workgroupBarrier();
    if (tid == 0u) { wDirSkip = select(1u, 0u, atomicLoad(&wDirAny) != 0u); }
    if (workgroupUniformLoad(&wDirSkip) != 0u) { continue; }
    any_updated = true;

    if (tid == 0u) {
      for (var a = 0u; a < n; a++) {
        let diag = art[g_base + a * n + a];
        if (diag <= 0.0) { wDirLam[a] = 0.0; continue; }
        var sum = wDirRhs[a];
        let row_off = g_base + a * n;
        for (var k = 0u; k < a; k++) {
          let yk = wDirLam[k];
          if (yk != 0.0) { sum -= art[row_off + k] * yk; }
        }
        wDirLam[a] = sum / diag;
      }
      for (var ii = 0u; ii < n; ii++) {
        let k = n - 1u - ii;
        let diag = art[g_base + k * n + k];
        if (diag <= 0.0) { wDirLam[k] = 0.0; continue; }
        let lk = wDirLam[k] / diag;
        wDirLam[k] = lk;
        if (lk != 0.0) {
          let row_off = g_base + k * n;
          for (var a = 0u; a < k; a++) {
            wDirLam[a] -= art[row_off + a] * lk;
          }
        }
      }
    }
    workgroupBarrier();

    for (var k = tid; k < ai.w; k += WG) {
      var dqd = 0.0;
      for (var a = 0u; a < n; a++) {
        let l = wDirLam[a];
        if (l != 0.0) {
          let ra = row_start + a;
          dqd += art[A_CLOS_Y + ra * NDA + k] * l;
        }
      }
      aqd[ai.z + k] += dqd;
    }
    for (var a = tid; a < n; a += WG) {
      let l = wDirLam[a];
      if (l != 0.0) {
        let ra = row_start + a;
        art[A_CLOS_LAM + ra] += l;
      }
    }
    workgroupBarrier();
`
    : ''
}  }
${
  artPar
    ? `  if (any_updated) {
    if (workgroupUniformLoad(&wLpOk) != 0u) {
      art_twists_wg(tid);
    } else if (${when('own_art(tid)')}tid < NA) {
      art_twists(tid);
    }
  }
  workgroupBarrier();`
    : `  if (any_updated && ${when('own_art(tid)')}tid < NA) {
    art_twists(tid);
  }
  workgroupBarrier();`
}
}
`
      : 'fn solve_direct_closures(tid: u32, it: u32) {}\n';
  const hookDecls = [
    directClosure ? (hooks.directClosureWGSL ?? defaultDirectClosureWGSL) : '',
    pinchBlocks ? (hooks.pinchBlocksWGSL ?? pinchSolveHookWGSL(C, { hasArt, artPar, hasPatch })) : '',
    hasCables ? (hooks.cablesWGSL ?? 'fn solve_cables(tid: u32, it: u32) {}\n') : '',
  ].join('');
  const uses = splitPost
    ? ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'art']
    : ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'warm', 'art', 'stats'];
  if (pinchBlocks) uses.push('pinchU', 'pinchF');
  return (
    (C.SG || (pinchBlocks && C.SG32) ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
    HEADER(C, uses) +
    defs +
    BODY +
    (hasArt ? (splitPost ? ART_ACCESS : ART_SOLVE) : ART_MIN) +
    /* wgsl */ `
const WG: u32 = 256u;
${
  bins
    ? `${KINEMATIC}var<private> gbin: u32;  // this workgroup's bin
var<workgroup> wbusy: u32;
fn own_node(n: i32) -> bool { return select(0u, atomicLoad(&sched[S_BNODE + u32(max(n, 0))]), n >= 0) == gbin; }
fn own_body(b: u32) -> bool { return own_node(body_node(i32(b))); }
// Kinematic bodies join no island. Every bin reads their prescribed twist from vel and none writes it.
fn sees_body(b: u32) -> bool { return own_body(b) || is_kinematic(i32(b)); }
fn moves_body(b: u32) -> bool { return own_body(b) && !is_kinematic(i32(b)); }
fn own_unit(us: u32) -> bool { return atomicLoad(&sched[S_BUNIT + us]) == gbin; }
${
  hasArt
    ? `fn own_art(a: u32) -> bool { return a < NA && own_node(i32(NB + a)); }
fn own_dof(d: u32) -> bool { return own_body(u32(link_body(u32(dof_limit(d).w)))); }
`
    : ''
}`
    : ''
}const VEL_Q: f32 = 2.384185791015625e-7;
var<workgroup> tw: array<vec4f, NBP2>;   // (v, w) per body
${hasImp ? 'var<workgroup> imp: array<vec4f, NBP2>;  // accumulated (f, t) per link body\n' : ''}${hasArt ? 'var<workgroup> aqd: array<f32, NDP>;\n' : ''}var<workgroup> wn: vec2u;
var<workgroup> wexact: u32;
var<workgroup> wsh: u32;
${hasDense ? 'var<workgroup> wnd: u32;\n' : ''}var<workgroup> wcs: array<u32, NCOL + 2u>;
var<workgroup> wgu0: array<u32, NCOL + 2u>;
var<workgroup> wgu1: array<u32, NCOL + 2u>;
var<workgroup> wng_ex: u32;
var<workgroup> wng: u32;
${
  artPar
    ? `// Level-parallel SRAM cache for small-NA shallow articulations (<= 4 arts, MAXPATH <= 8, NLP <= 128).
var<workgroup> wLpPar: array<i32, NLP>;
var<workgroup> wLpNdof: array<u32, NLP>;
var<workgroup> wLpDof: array<u32, NLP>;
var<workgroup> wLpBody: array<u32, NLP>;
var<workgroup> wLpDepth: array<u32, NLP>;
var<workgroup> wLpDi: array<f32, NLP>;
var<workgroup> wLpAct: array<u32, NLP>;
var<workgroup> wLpUu: array<f32, NLP>;
var<workgroup> wLpR: array<vec3f, NLP>;
var<workgroup> wLpSa: array<vec3f, NLP>;
var<workgroup> wLpSl: array<vec3f, NLP>;
var<workgroup> wLpUa: array<vec3f, NLP>;
var<workgroup> wLpUl: array<vec3f, NLP>;
var<workgroup> wLpPa: array<vec3f, NLP>;
var<workgroup> wLpPl: array<vec3f, NLP>;
var<workgroup> wLpFsha: array<vec3f, NLP>;
var<workgroup> wLpFshl: array<vec3f, NLP>;
var<workgroup> wLpHit: atomic<u32>;
var<workgroup> wLpHitU: u32;
var<workgroup> wLpMaxD: u32;
var<workgroup> wLpOk: u32;
`
    : ''
}
${
  convOn
    ? `var<private> sweep_max_dv: f32;
var<workgroup> wconv: f32;
fn record_dv_scalar(dv: f32) { sweep_max_dv = max(sweep_max_dv, abs(dv)); }
fn record_dv(dv: vec3f) { let a = abs(dv); sweep_max_dv = max(sweep_max_dv, max(a.x, max(a.y, a.z))); }
`
    : ''
}
${
  hasTors
    ? `// Torsion storage abstraction: dense per-row TO block (SPARSE_TORS == 0) or compact sparse table
// A_TORS indexed by sched[S_UTORS + us] with membership in sched[S_TMEM + m] (PR #97).
fn tors_active(us: u32, s0: u32) -> bool {
${sparseTors ? '  return atomicLoad(&sched[S_UTORS + us]) < MAXTORS;' : '  return rows[s0 * ROWS + TO].w > 0.0;'}
}
fn tors_member(om: u32, m: u32) -> bool {
${sparseTors ? '  return atomicLoad(&sched[S_TMEM + m]) != 0u;' : '  return rows[om + TO + 4u].w >= 0.5;'}
}
fn tors_hdr(us: u32, s0: u32, k: u32) -> vec4f {
${sparseTors ? '  let tb = A_TORS + atomicLoad(&sched[S_UTORS + us]) * 20u + k * 4u; return vec4f(art[tb], art[tb + 1u], art[tb + 2u], art[tb + 3u]);' : '  return rows[s0 * ROWS + TO + k];'}
}
fn tors_set_spin(us: u32, s0: u32, nls: f32) {
${sparseTors ? '  art[A_TORS + atomicLoad(&sched[S_UTORS + us]) * 20u + 11u] = nls;' : '  rows[s0 * ROWS + TO + 2u].w = nls;'}
}
`
    : ''
}

${
  hasFree || hasCables
    ? `fn skew(r: vec3f) -> mat3x3f {
  return mat3x3f(vec3f(0.0, r.z, -r.y), vec3f(-r.z, 0.0, r.x), vec3f(r.y, -r.x, 0.0));
}

// Mouse spring: a damped point spring, applied as the impulse that gives the grab
// point exactly the spring's velocity change (point effective mass, so light
// bodies grabbed far from their COM stay stable).
fn pick_impulse(b: u32, v: vec3f, w: vec3f) -> array<vec3f, 2> {
  let c = poses[P_BODY + b * 2u].xyz; let q = poses[P_BODY + b * 2u + 1u];
  let R = qmat(q);
  let Iinv = R * body_inv_inertia(i32(b)) * transpose(R);
  let im = body_inv_mass(i32(b));
  let r = qrot(q, P.pick_local.xyz);
  let vp = v + cross(w, r);
  // The spring is explicit, so its rate is capped where a substep would overshoot.
  let wn = min(2.0 * 3.14159265 * 5.0 * sqrt(P.pick_target.w), 0.7 / P.dt);
  var dv = (wn * wn * (P.pick_target.xyz - (c + r)) - 2.0 * wn * vp) * P.dt;
  let lim = 60.0 * P.pick_target.w * P.dt;  // ~6 g at default strength
  if (length(dv) > lim) { dv *= lim / length(dv); }
  let S = skew(r);
  let K = mat3x3f(vec3f(im, 0.0, 0.0), vec3f(0.0, im, 0.0), vec3f(0.0, 0.0, im)) - S * Iinv * S;
  let j = inverse3(K) * dv;
  return array<vec3f, 2>(v + j * im, w + Iinv * cross(r, j));
}

fn inverse3(m: mat3x3f) -> mat3x3f {
  let a = m[0]; let b = m[1]; let c = m[2];
  let r0 = cross(b, c); let r1 = cross(c, a); let r2 = cross(a, b);
  let det = dot(a, r0);
  return transpose(mat3x3f(r0, r1, r2)) * (1.0 / det);
}
`
    : ''
}${
      hasFree
        ? `
// Steel's free rigid body gyroscopic update: energy-preserving Cayley microsteps
// (A - S) w = (A + S) u in the body frame; u carries the external torque.
fn gyroscopic_velocity(inertia: mat3x3f, u0: vec3f, dt: f32) -> vec3f {
  let a = inertia * (1.0 / max(inertia[0][0], max(inertia[1][1], inertia[2][2])));
  let inv = inverse3(a);
  let speed = sqrt(max(dot(u0, a * u0) * (inv[0][0] + inv[1][1] + inv[2][2]), 0.0));
  let n = u32(clamp(ceil(2.0 * abs(dt) * speed), 1.0, 32.0));
  let h = dt / f32(n);
  var w = u0;
  for (var m = 0u; m < n; m++) {
    let u = w;
    let energy = dot(u, a * u);
    for (var it = 0u; it < 8u; it++) {
      let S = (0.5 * h) * skew(a * (0.5 * (u + w)));
      let c = inverse3(a - S) * ((a + S) * u);
      let d = c - w;
      w = c;
      if (dot(d, a * d) <= 1e-12 * energy) { break; }
    }
  }
  return w;
}
`
        : ''
    }


${
  C.FMODE > 0
    ? `// Steel's coupled contact solves (friction_mode bisection, bisection_desaxce, coulomb_newton):
// u = live (normal, t1, t2) velocities, G the 3x3 Delassus block (nn, nt1, nt2 | t1t1, t1t2, t2t2).
fn tangent_step(ut: vec2f, g1: vec4f) -> vec2f {
  let det = g1.x * g1.z - g1.y * g1.y;
  if (abs(det) <= 1e-20) { return vec2f(0.0); }
  return vec2f(-ut.x * g1.z + ut.y * g1.y, ut.x * g1.y - ut.y * g1.x) / det;
}
fn clip_cone(t: vec2f, lim: f32) -> vec2f {
  let m = length(t);
  if (m > lim && m > 1e-20) { return t * (lim / m); }
  return t;
}
// A singular block (a link with fewer than two tangential mobilities) keeps the normal impulse and
// takes the fixed_normal pair on its disk. Rounding leaves a locked tangent a tiny response, so the
// singularity test is relative to the tangent trace.
fn fixed_normal_pair(ut0: vec2f, g1: vec4f, mu: f32, lam: vec3f) -> vec3f {
  return vec3f(lam.x, friction_pair_solve(g1.x, g1.y, g1.z, ut0.x, ut0.y, lam.y, lam.z, max(mu * lam.x, 0.0), 1.0));
}
fn contact_block(mode: u32, un: f32, ut0: vec2f, g0: vec4f, g1: vec4f, vtarget0: f32, mu: f32, lam: vec3f) -> vec3f {
  let gnn = g0.x; let gnt = g0.yz;
  let trace = g1.x + g1.z;
  if (g1.x * g1.z - g1.y * g1.y <= 1e-6 * trace * trace) { return fixed_normal_pair(ut0, g1, mu, lam); }
  if (gnn < 1e-20) { return lam; }
  let lt = lam.yz;
  var vt_n = vtarget0;
  if (mode == 2u) { vt_n += mu * length(ut0); }
  if (mode == 3u) {
    let un_f = un - (gnn * lam.x + dot(gnt, lt));
    let ut_f = ut0 - vec2f(gnt.x * lam.x + g1.x * lt.x + g1.y * lt.y, gnt.y * lam.x + g1.y * lt.x + g1.z * lt.y);
    if (un_f >= vt_n) { return vec3f(0.0); }
    let bN = un_f - vt_n;
    let A00 = g1.x - gnt.x * gnt.x / gnn; let A01 = g1.y - gnt.x * gnt.y / gnn; let A11 = g1.z - gnt.y * gnt.y / gnn;
    if (A00 * A11 - A01 * A01 <= 1e-6 * trace * trace) { return fixed_normal_pair(ut0, g1, mu, lam); }
    let c = ut_f - (bN / gnn) * gnt;
    let id0 = 1.0 / (A00 * A11 - A01 * A01);
    var s = vec2f(A11 * c.x - A01 * c.y, A00 * c.y - A01 * c.x) * id0;
    let phi0 = length(s) - mu * (dot(gnt, s) - bN) / gnn;
    if (phi0 > 0.0) {
      var hi = 1.0;
      for (var e = 0u; e < 30u; e++) {
        let a = A00 + hi; let d = A11 + hi; let idt = 1.0 / (a * d - A01 * A01);
        let sh = vec2f(d * c.x - A01 * c.y, a * c.y - A01 * c.x) * idt;
        if (length(sh) - mu * (dot(gnt, sh) - bN) / gnn < 0.0) { break; }
        hi *= 2.0;
      }
      var lo = 0.0; var x = 0.5 * hi;
      let tol = 1e-6 + 1e-6 * phi0;
      for (var k = 0u; k < 50u; k++) {
        let a = A00 + x; let d = A11 + x; let idt = 1.0 / (a * d - A01 * A01);
        let sx = vec2f(d * c.x - A01 * c.y, a * c.y - A01 * c.x) * idt;
        let tx = vec2f(d * sx.x - A01 * sx.y, a * sx.y - A01 * sx.x) * idt;
        let ns = length(sx);
        let fx = ns - mu * (dot(gnt, sx) - bN) / gnn;
        let dfx = -dot(sx, tx) / ns + mu * dot(gnt, tx) / gnn;
        s = sx;
        if (abs(fx) < tol || abs(hi - lo) < 1e-6 * (1.0 + hi)) { break; }
        if (fx > 0.0) { lo = x; } else { hi = x; }
        var xn = 0.5 * (lo + hi);
        if (dfx != 0.0) { let xt = x - fx / dfx; if (xt > lo && xt < hi) { xn = xt; } }
        x = xn;
      }
    }
    let rt = -s;
    // The finite search can end just below zero load; the exact root is non-negative.
    let ln = max(-(dot(gnt, rt) + bN) / gnn, 0.0);
    // The root search stops within a tolerance and leaves a residual tangent at mu = 0.
    let lim = max(mu * ln, 0.0);
    let m = length(rt);
    return vec3f(ln, select(rt, rt * (lim / m), m > lim));
  }
  // Bisection on the normal impulse with the tangent pair re-solved and clipped at each trial.
  let u0 = un - gnn * lam.x - dot(gnt, lt);
  if (u0 >= vt_n) { return vec3f(0.0); }
  var lo = 0.0;
  var hi = max(max(2.0 * lam.x, (vt_n - un) / gnn + lam.x), 1.0);
  var flo = u0 - vt_n; var fhi = -1.0;
  for (var k = 0u; k < 20u; k++) {
    let mid = 0.5 * (lo + hi);
    let dn = mid - lam.x;
    let tr = clip_cone(lt + tangent_step(ut0 + gnt * dn, g1), mu * mid);
    let u = un + gnn * dn + dot(gnt, tr - lt);
    if (u < vt_n) { lo = mid; flo = u - vt_n; } else { hi = mid; fhi = u - vt_n; }
  }
  var ln = 0.5 * (lo + hi);
  if (fhi >= 0.0) { ln = lo - flo * (hi - lo) / (fhi - flo); }
  let tf = clip_cone(lt + tangent_step(ut0 + gnt * (ln - lam.x), g1), mu * ln);
  return vec3f(ln, tf);
}
`
    : ''
}

${
  C.ANG_ART
    ? `// Steel's joint torsional/rolling cone for articulated contacts (PropagationAngularFrictionBlock):
// rows (t1, t2, spin, roll1, roll2) minimize their quadratic over the cone in coefficient-normalized
// impulses y = lambda / mu: the elliptic ball by a More-Sorensen trust region (proximal fallback),
// the pyramidal set by an accelerated projected gradient for the face, then weighted trust regions.
// The answer is relaxed by omega and line-searched from the current impulses moved into the cone.
fn cone_norm(y: ptr<function, array<f32, 5>>) -> f32 {
  if (PYRAMID == 1u) { return length(vec2f((*y)[0], (*y)[1])) + abs((*y)[2]) + length(vec2f((*y)[3], (*y)[4])); }
  return sqrt((*y)[0] * (*y)[0] + (*y)[1] * (*y)[1] + (*y)[2] * (*y)[2] + (*y)[3] * (*y)[3] + (*y)[4] * (*y)[4]);
}

// Projection onto the cone; for the pyramid sum_g w_g |y_g| <= load over (t1, t2), (spin), (roll1, roll2).
fn cone_project(y: ptr<function, array<f32, 5>>, w: vec3f, load: f32) {
  if (PYRAMID == 0u) {
    let n = cone_norm(y);
    if (n > load) { let s = load / n; for (var k = 0u; k < 5u; k++) { (*y)[k] *= s; } }
    return;
  }
  let nm = vec3f(length(vec2f((*y)[0], (*y)[1])), abs((*y)[2]), length(vec2f((*y)[3], (*y)[4])));
  if (dot(w, nm) <= load) { return; }
  var ord = vec3u(0u, 1u, 2u);
  for (var a = 0u; a < 2u; a++) {
    for (var b = a + 1u; b < 3u; b++) {
      if (nm[ord[b]] * w[ord[a]] > nm[ord[a]] * w[ord[b]]) { let t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    }
  }
  var theta = 0.0; var lin = 0.0; var quad = 0.0;
  for (var a = 0u; a < 3u; a++) {
    let g = ord[a];
    lin += w[g] * nm[g]; quad += w[g] * w[g];
    theta = max(theta, (lin - load) / quad);
  }
  var total = 0.0;
  for (var g = 0u; g < 3u; g++) {
    let sc = select(0.0, max(nm[g] - theta * w[g], 0.0) / nm[g], nm[g] > 0.0);
    if (g == 0u) { (*y)[0] *= sc; (*y)[1] *= sc; } else if (g == 1u) { (*y)[2] *= sc; } else { (*y)[3] *= sc; (*y)[4] *= sc; }
    total += w[g] * nm[g] * sc;
  }
  if (total > load) { let s = load / total; for (var k = 0u; k < 5u; k++) { (*y)[k] *= s; } }
}

// Cholesky of H + rho*diag(H) + alpha I over the live rows (bitmask); unrolled 5x5 lower-triangle (15 floats).
fn factor5(H: ptr<function, array<f32, 25>>, live: u32, rho: f32, alpha: f32, L: ptr<function, array<f32, 15>>) -> bool {
  let r1 = 1.0 + rho;
  let l0 = (live & 1u) != 0u;
  let d0 = select(1.0, (*H)[0] * r1 + alpha, l0);
  if (!(d0 > 0.0)) { return false; }
  let s0 = sqrt(d0); let i0 = 1.0 / s0;
  let l1 = (live & 2u) != 0u;
  let L10 = select(0.0, (*H)[5], l1 && l0) * i0;
  let d1 = select(1.0, (*H)[6] * r1 + alpha, l1);
  let v1 = d1 - L10 * L10;
  if (!(v1 > 1e-6 * d1)) { return false; }
  let s1 = sqrt(v1); let i1 = 1.0 / s1;
  let l2 = (live & 4u) != 0u;
  let L20 = select(0.0, (*H)[10], l2 && l0) * i0;
  let L21 = (select(0.0, (*H)[11], l2 && l1) - L20 * L10) * i1;
  let d2 = select(1.0, (*H)[12] * r1 + alpha, l2);
  let v2 = d2 - L20 * L20 - L21 * L21;
  if (!(v2 > 1e-6 * d2)) { return false; }
  let s2 = sqrt(v2); let i2 = 1.0 / s2;
  let l3 = (live & 8u) != 0u;
  let L30 = select(0.0, (*H)[15], l3 && l0) * i0;
  let L31 = (select(0.0, (*H)[16], l3 && l1) - L30 * L10) * i1;
  let L32 = (select(0.0, (*H)[17], l3 && l2) - L30 * L20 - L31 * L21) * i2;
  let d3 = select(1.0, (*H)[18] * r1 + alpha, l3);
  let v3 = d3 - L30 * L30 - L31 * L31 - L32 * L32;
  if (!(v3 > 1e-6 * d3)) { return false; }
  let s3 = sqrt(v3); let i3 = 1.0 / s3;
  let l4 = (live & 16u) != 0u;
  let L40 = select(0.0, (*H)[20], l4 && l0) * i0;
  let L41 = (select(0.0, (*H)[21], l4 && l1) - L40 * L10) * i1;
  let L42 = (select(0.0, (*H)[22], l4 && l2) - L40 * L20 - L41 * L21) * i2;
  let L43 = (select(0.0, (*H)[23], l4 && l3) - L40 * L30 - L41 * L31 - L42 * L32) * i3;
  let d4 = select(1.0, (*H)[24] * r1 + alpha, l4);
  let v4 = d4 - L40 * L40 - L41 * L41 - L42 * L42 - L43 * L43;
  if (!(v4 > 1e-6 * d4)) { return false; }
  (*L)[0] = s0; (*L)[1] = L10; (*L)[2] = s1;
  (*L)[3] = L20; (*L)[4] = L21; (*L)[5] = s2;
  (*L)[6] = L30; (*L)[7] = L31; (*L)[8] = L32; (*L)[9] = s3;
  (*L)[10] = L40; (*L)[11] = L41; (*L)[12] = L42; (*L)[13] = L43; (*L)[14] = sqrt(v4);
  return true;
}
fn lower5(L: ptr<function, array<f32, 15>>, x: ptr<function, array<f32, 5>>) {
  let x0 = (*x)[0] / (*L)[0];
  let x1 = ((*x)[1] - (*L)[1] * x0) / (*L)[2];
  let x2 = ((*x)[2] - (*L)[3] * x0 - (*L)[4] * x1) / (*L)[5];
  let x3 = ((*x)[3] - (*L)[6] * x0 - (*L)[7] * x1 - (*L)[8] * x2) / (*L)[9];
  let x4 = ((*x)[4] - (*L)[10] * x0 - (*L)[11] * x1 - (*L)[12] * x2 - (*L)[13] * x3) / (*L)[14];
  (*x)[0] = x0; (*x)[1] = x1; (*x)[2] = x2; (*x)[3] = x3; (*x)[4] = x4;
}
fn upper5(L: ptr<function, array<f32, 15>>, x: ptr<function, array<f32, 5>>) {
  let x4 = (*x)[4] / (*L)[14];
  let x3 = ((*x)[3] - (*L)[13] * x4) / (*L)[9];
  let x2 = ((*x)[2] - (*L)[8] * x3 - (*L)[12] * x4) / (*L)[5];
  let x1 = ((*x)[1] - (*L)[4] * x2 - (*L)[7] * x3 - (*L)[11] * x4) / (*L)[2];
  let x0 = ((*x)[0] - (*L)[1] * x1 - (*L)[3] * x2 - (*L)[6] * x3 - (*L)[10] * x4) / (*L)[0];
  (*x)[0] = x0; (*x)[1] = x1; (*x)[2] = x2; (*x)[3] = x3; (*x)[4] = x4;
}
fn cone_norm2(y: ptr<function, array<f32, 5>>) -> f32 {
  return sqrt((*y)[0] * (*y)[0] + (*y)[1] * (*y)[1] + (*y)[2] * (*y)[2] + (*y)[3] * (*y)[3] + (*y)[4] * (*y)[4]);
}

// y = -(H + alpha I)^-1 c with alpha by Newton on 1/|y(alpha)| inside a bracket. ok when it met the
// 1e-5 boundary residual or found an interior minimizer.
struct Ball { y: array<f32, 5>, ok: bool, interior: bool };
fn cholesky_ball(H: ptr<function, array<f32, 25>>, c: ptr<function, array<f32, 5>>, act: u32, rho: f32, load: f32) -> Ball {
  var r: Ball;
  var b: array<f32, 5>;
  var live = 0u;
  var cn = 0.0;
  for (var k = 0u; k < 5u; k++) {
    let lv = ((act >> k) & 1u) != 0u && (*H)[k * 5u + k] > 0.0;
    if (lv) { live |= 1u << k; }
    b[k] = select(0.0, (*c)[k], lv);
    cn += b[k] * b[k];
    r.y[k] = 0.0;
  }
  cn = sqrt(cn);
  r.interior = !(cn > 0.0);
  r.ok = true;
  if (!(load > 0.0 && cn > 0.0)) { return r; }
  r.ok = false;
  var L: array<f32, 15>;
  var lo = 0.0; var hi = cn / load; var alpha = 0.0;
  for (var it = 0u; it < 40u; it++) {
    var nx = -1.0;
    if (factor5(H, live, rho, alpha, &L)) {
      for (var k = 0u; k < 5u; k++) { r.y[k] = -b[k]; }
      lower5(&L, &r.y);
      upper5(&L, &r.y);
      let n = cone_norm2(&r.y);
      if (alpha == 0.0 && n <= load) { r.interior = true; r.ok = true; return r; }
      if (abs(n - load) <= 1e-5 * load) { r.ok = true; break; }
      if (n < load) { hi = alpha; } else { lo = alpha; }
      var w = r.y;
      lower5(&L, &w);
      let wn = w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + w[3] * w[3] + w[4] * w[4];
      nx = alpha + n * n / wn * (n - load) / load;
    } else {
      lo = alpha;
    }
    if (hi - lo <= 1e-4 * hi) { break; }
    alpha = select(select(1e-3 * hi, sqrt(lo * hi), lo > 0.0), nx, nx > lo && nx < hi);
  }
  let n = cone_norm2(&r.y);
  if (n > load) { let s = load / n; for (var k = 0u; k < 5u; k++) { r.y[k] *= s; } }
  return r;
}

// Minimize 0.5 y'Hy + c'y over |y| <= load (interior set when the minimizer is inside). When dependent
// rows defeat Cholesky, a proximal term 0.5 rho (y - center/scale)' diag(H) (y - center/scale) with rho
// raised tenfold until the ball solve converges.
fn trust_region(H: ptr<function, array<f32, 25>>, c: ptr<function, array<f32, 5>>, act: u32, load: f32,
                center: ptr<function, array<f32, 5>>, scale: ptr<function, array<f32, 5>>) -> Ball {
  let first = cholesky_ball(H, c, act, 0.0, load);
  if (first.ok) { return first; }
  var ce: array<f32, 5>;
  for (var k = 0u; k < 5u; k++) { ce[k] = select(0.0, (*center)[k] / (*scale)[k], ((act >> k) & 1u) != 0u && (*scale)[k] > 0.0); }
  var rho = 1e-5;
  var g: array<f32, 5>;
  for (var it = 0u; it < 7u; it++) {
    for (var k = 0u; k < 5u; k++) {
      let lv = ((act >> k) & 1u) != 0u && (*H)[k * 5u + k] > 0.0;
      let wt = select(0.0, rho * (*H)[k * 5u + k], lv);
      g[k] = (*c)[k] - wt * ce[k];
    }
    let t = cholesky_ball(H, &g, act, rho, load);
    rho *= 10.0;
    if (!t.ok) { continue; }
    var fin = true;
    for (var k = 0u; k < 5u; k++) { fin = fin && abs(t.y[k]) < 3.0e38; }
    if (fin) { return t; }
  }
  return first;
}

${
  C.PYRAMID
    ? `// Face of the pyramidal minimizer: accelerated projected gradient from y0 in group-scaled coordinates.
fn pyr_descend(H: ptr<function, array<f32, 25>>, c: ptr<function, array<f32, 5>>, act: u32, load: f32, y0: ptr<function, array<f32, 5>>) -> array<f32, 5> {
  var s: array<f32, 5>; var w = vec3f(1.0);
  for (var g = 0u; g < 3u; g++) {
    let f = select(select(3u, 2u, g == 1u), 0u, g == 0u); let n = select(2u, 1u, g == 1u);
    var cv = 0.0;
    for (var k = f; k < f + n; k++) { cv = max(cv, select(0.0, (*H)[k * 5u + k], ((act >> k) & 1u) != 0u)); }
    let sc = select(1.0, sqrt(cv), cv > 0.0);
    w[g] = 1.0 / sc;
    for (var k = f; k < f + n; k++) { s[k] = sc; }
  }
  var Hu: array<f32, 25>; var cu: array<f32, 5>; var u: array<f32, 5>; var z: array<f32, 5>;
  var lip = 0.0;
  for (var k = 0u; k < 5u; k++) {
    var rs = 0.0;
    for (var l = 0u; l < 5u; l++) { Hu[k * 5u + l] = (*H)[k * 5u + l] / (s[k] * s[l]); rs += abs(Hu[k * 5u + l]); }
    lip = max(lip, select(0.0, rs, ((act >> k) & 1u) != 0u));
    cu[k] = (*c)[k] / s[k]; u[k] = (*y0)[k] * s[k];
  }
  cone_project(&u, w, load);
  z = u;
  var mom = 1.0;
  for (var it = 0u; it < 64u && lip > 0.0; it++) {
    var nx: array<f32, 5>;
    for (var k = 0u; k < 5u; k++) {
      var gr = cu[k];
      for (var l = 0u; l < 5u; l++) { gr += Hu[k * 5u + l] * z[l]; }
      nx[k] = select(0.0, z[k] - gr / lip, ((act >> k) & 1u) != 0u);
    }
    cone_project(&nx, w, load);
    let r0 = length(vec2f(nx[0] - z[0], nx[1] - z[1])) * w[0];
    let r1 = abs(nx[2] - z[2]) * w[1];
    let r2 = length(vec2f(nx[3] - z[3], nx[4] - z[4])) * w[2];
    let res = max(r0, max(r1, r2));
    var asc = 0.0;
    for (var k = 0u; k < 5u; k++) { asc += (z[k] - nx[k]) * (nx[k] - u[k]); }
    if (asc > 0.0) { mom = 1.0; }
    let nm = 0.5 * (1.0 + sqrt(1.0 + 4.0 * mom * mom));
    let bl = (mom - 1.0) / nm;
    for (var k = 0u; k < 5u; k++) { z[k] = nx[k] + bl * (nx[k] - u[k]); u[k] = nx[k]; }
    mom = nm;
    if (res <= 1e-5 * load) { break; }
  }
  var y: array<f32, 5>;
  for (var k = 0u; k < 5u; k++) { y[k] = u[k] / s[k]; }
  return y;
}
`
    : ''
}
// One block visit: H0, g0 the rows' response and current velocity residual, mu the row coefficients,
// lam the current impulses, load the normal impulse. Returns the new impulses.
fn ell_block(H0: ptr<function, array<f32, 25>>, g0: array<f32, 5>, mu_in0: array<f32, 5>, lam0: array<f32, 5>, load_in: f32) -> array<f32, 5> {
  let load = max(load_in, 0.0);
  var mu_in = mu_in0;
  var lam = lam0;
  var mu: array<f32, 5>;
  var H = *H0; var gr = g0;
  var big = 0.0;
  for (var k = 0u; k < 5u; k++) { mu[k] = max(mu_in[k], 0.0); big = max(big, H[k * 5u + k]); }
  var act = 0u; var comp: array<f32, 5>;
  for (var k = 0u; k < 5u; k++) {
    let ak = mu[k] > 0.0 && H[k * 5u + k] > 1e-12 * big;
    if (ak) { act |= 1u << k; }
    comp[k] = select(0.0, F_CREEP / (mu[k] * mu[k] * load), k >= 2u && ak && load > 0.0);
    H[k * 5u + k] += comp[k]; gr[k] += comp[k] * lam[k];
  }
  var y0: array<f32, 5>; var c: array<f32, 5>; var y: array<f32, 5>;
  for (var k = 0u; k < 5u; k++) {
    let ak = ((act >> k) & 1u) != 0u;
    y0[k] = select(0.0, lam[k] / mu[k], ak);
    gr[k] = select(0.0, gr[k] * mu[k], ak);
    for (var l = 0u; l < 5u; l++) { H[k * 5u + l] *= mu[k] * mu[l]; }
  }
  for (var k = 0u; k < 5u; k++) {
    var v = gr[k];
    for (var l = 0u; l < 5u; l++) { v -= H[k * 5u + l] * y0[l]; }
    c[k] = select(0.0, v, ((act >> k) & 1u) != 0u);
  }
  let tr = trust_region(&H, &c, act, load, &lam, &mu_in);
  y = tr.y;
  let stick = tr.interior && cone_norm(&y) <= load;
  if (!stick) {
${
  C.PYRAMID
    ? `    // On the face, sum_g |y_g| <= load is sum_g |y_g|^2 / t_g <= load^2 at t_g = |y_g| / sum |y|;
    // alternating the weighted trust region with that t converges to the optimum.
    y = pyr_descend(&H, &c, act, load, &y0);
    for (var it = 0u; it < 8u; it++) {
      let nm = vec3f(length(vec2f(y[0], y[1])), abs(y[2]), length(vec2f(y[3], y[4])));
      let tot = nm.x + nm.y + nm.z;
      if (!(tot > 0.0)) { break; }
      let rg = sqrt(nm / tot);
      var r = array<f32, 5>(rg.x, rg.x, rg.y, rg.z, rg.z);
      var cr: array<f32, 5>; var Hu: array<f32, 25>;
      for (var k = 0u; k < 5u; k++) { cr[k] = r[k] * c[k]; for (var l = 0u; l < 5u; l++) { Hu[k * 5u + l] = r[k] * r[l] * H[k * 5u + l]; } }
      y = trust_region(&Hu, &cr, act, load, &y, &r).y;
      for (var k = 0u; k < 5u; k++) { y[k] *= r[k]; }
    }
`
    : ''
}    cone_project(&y, vec3f(1.0), load);
  }
  // Relax by omega, then line-search from the current impulses moved into the cone.
  var stp: array<f32, 5>; var shift: array<f32, 5>;
  for (var k = 0u; k < 5u; k++) { stp[k] = lam[k] + F_OMEGA * (mu[k] * y[k] - lam[k]); }
  if (F_OMEGA != 1.0) {
    for (var k = 0u; k < 5u; k++) { y[k] = select(0.0, stp[k] / mu_in[k], ((act >> k) & 1u) != 0u); }
    cone_project(&y, vec3f(1.0), load);
    for (var k = 0u; k < 5u; k++) { stp[k] = mu[k] * y[k]; }
  }
  for (var k = 0u; k < 5u; k++) { y[k] = select(0.0, lam[k] / mu_in[k], ((act >> k) & 1u) != 0u); }
  cone_project(&y, vec3f(1.0), load);
  for (var k = 0u; k < 5u; k++) { let b = mu[k] * y[k]; shift[k] = b - lam[k]; stp[k] -= b; }
  var slope = 0.0; var curv = 0.0;
  for (var k = 0u; k < 5u; k++) {
    var hs = 0.0; var hp = 0.0;
    for (var l = 0u; l < 5u; l++) { hs += (*H0)[k * 5u + l] * shift[l]; hp += (*H0)[k * 5u + l] * stp[l]; }
    slope += stp[k] * (g0[k] + hs + comp[k] * (lam[k] + shift[k]));
    curv += stp[k] * (hp + comp[k] * stp[k]);
  }
  let t = select(0.0, select(1.0, -slope / curv, curv > -slope), slope < 0.0);
  var out: array<f32, 5>;
  for (var k = 0u; k < 5u; k++) { out[k] = lam[k] + shift[k] + select(0.0, t * stp[k], t > 0.0); }
  return out;
}
`
    : ''
}

${
  hasVpass
    ? `var<private> vpass: bool;  // velocity pass: rows without position bias or regularization

fn snap_tw(b: i32) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
${bins ? KINEMATIC_SNAP : ''}  let o = A_SNAP + u32(b) * 8u;
  return array<vec3f, 2>(ld3(o), ld3(o + 4u));
}
`
    : 'const vpass: bool = false;\n'
}
${
  hasPrepAmort
    ? `fn restitution_fires(e: f32, phi: f32, vn: f32) -> bool {
  if (e <= 0.0 || vn >= -F_REST_SPEED) { return false; }
  return phi <= 1e-6 || phi + P.dt * vn <= 1e-6;
}
`
    : ''
}fn load_tw(b: i32) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
  return array<vec3f, 2>(tw[u32(b) * 2u].xyz, tw[u32(b) * 2u + 1u].xyz);
}

fn add_imp(b: i32, f: vec3f, t: vec3f) {
${
  hasImp
    ? `  if (b < 0) { return; }
  let k = body_kind(b);
  if (${hasArt && hasCables ? 'k != 2u && k != 4u' : hasArt ? 'k != 2u' : 'k != 4u'}) { return; }
  imp[u32(b) * 2u] += vec4f(f, 0.0);
  imp[u32(b) * 2u + 1u] += vec4f(t, 0.0);`
    : ''
}
}

fn acc_shared(b: u32, field: u32, v: vec3f, q: f32) {
  let base = S_SHACC + b * 12u + field;
  let s = clamp(round(v / q), vec3f(-2.0e9), vec3f(2.0e9));
  atomicAdd(&sched[base], bitcast<u32>(i32(s.x)));
  atomicAdd(&sched[base + 1u], bitcast<u32>(i32(s.y)));
  atomicAdd(&sched[base + 2u], bitcast<u32>(i32(s.z)));
}

fn add_imp_s(b: i32, m: u32, f: vec3f, t: vec3f) {
${
  hasImp
    ? `  if (b < 0) { return; }
  let k = body_kind(b);
  if (${hasArt && hasCables ? 'k != 2u && k != 4u' : hasArt ? 'k != 2u' : 'k != 4u'}) { return; }
  if (m <= 1u) { add_imp(b, f, t); return; }
  let mass = max(1.0 / max(body_inv_mass(b), 1e-12), 1e-6);
  acc_shared(u32(b), 6u, f, mass * VEL_Q);
  acc_shared(u32(b), 9u, t, mass * max(body_radius(b), 1e-3) * VEL_Q);`
    : ''
}
}

fn batch_mult(b: i32, col: u32) -> u32 {
  if (b < 0 || col < wexact || col >= NCOL) { return 1u; }
  return max(atomicLoad(&sched[S_SHCNT + u32(b) * NBATCH + (col - wexact)]), 1u);
}

fn fold_shared(tid: u32, nsh: u32) {
  for (var i = tid; i < nsh; i += WG) {
    let b = atomicLoad(&sched[S_SHLIST + i]);
${bins ? '    if (!own_body(b)) { continue; }\n' : ''}    let base = S_SHACC + b * 12u;
    let dv = vec3f(f32(bitcast<i32>(atomicExchange(&sched[base], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 1u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 2u], 0u)))) * VEL_Q;
    let dw = vec3f(f32(bitcast<i32>(atomicExchange(&sched[base + 3u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 4u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 5u], 0u)))) * VEL_Q;
${convOn ? '    record_dv(dv); record_dv(dw);\n' : ''}    tw[b * 2u] += vec4f(dv, 0.0);
    tw[b * 2u + 1u] += vec4f(dw, 0.0);
${
  hasImp
    ? `    if (${hasArt && hasCables ? 'body_kind(i32(b)) == 2u || body_kind(i32(b)) == 4u' : hasArt ? 'body_kind(i32(b)) == 2u' : 'body_kind(i32(b)) == 4u'}) {
      let mass = max(1.0 / max(body_inv_mass(i32(b)), 1e-12), 1e-6);
      let qf = mass * VEL_Q;
      let qt = mass * max(body_radius(i32(b)), 1e-3) * VEL_Q;
      let df = vec3f(f32(bitcast<i32>(atomicExchange(&sched[base + 6u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 7u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 8u], 0u)))) * qf;
      let dt = vec3f(f32(bitcast<i32>(atomicExchange(&sched[base + 9u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 10u], 0u))), f32(bitcast<i32>(atomicExchange(&sched[base + 11u], 0u)))) * qt;
      imp[b * 2u] += vec4f(df, 0.0);
      imp[b * 2u + 1u] += vec4f(dt, 0.0);
    }
`
    : ''
}  }
  storageBarrier(); workgroupBarrier();
}

// Steel's friction pair update on its 2x2 block [a c; c d] with residuals r and disk radius: the
// sticking step, else the disk-constrained minimizer (trust region in the scaled eigenbasis, not a
// radial clip, so an anisotropic pair keeps maximum dissipation), relaxed by omega and projected
// back onto the disk.
fn friction_pair_solve(a0: f32, c0: f32, d0: f32, r0: f32, r1: f32, old0: f32, old1: f32, radius: f32, omega: f32) -> vec2f {
  if (radius <= 0.0) { return vec2f(0.0); }
  let scale = max(max(a0, d0), 1e-20);
  let a = a0 / scale; let c = c0 / scale; let d = d0 / scale;
  let largest = 0.5 * (a + d + sqrt((a - d) * (a - d) + 4.0 * c * c));
  let smallest = select(0.0, max((a * d - c * c) / largest, 0.0), largest > 0.0);
  var vx = c; var vy = largest - a;
  if (a >= d) { vx = largest - d; vy = c; }
  let vn = sqrt(vx * vx + vy * vy);
  if (vn > 0.0) { vx /= vn; vy /= vn; } else { vx = 1.0; vy = 0.0; }
  let r0r = (vx * r0 + vy * r1) / scale;
  let r1r = (-vy * r0 + vx * r1) / scale;
  var res = vec2f(old0, old1);
  var sticking = false;
  if (largest > 0.0 && (smallest > 0.0 || r1r == 0.0)) {
    let dx = r0r / largest;
    let dy = select(0.0, r1r / smallest, smallest > 0.0);
    res = vec2f(old0 - (vx * dx - vy * dy), old1 - (vy * dx + vx * dy));
    sticking = length(res) <= radius;
  }
  if (!sticking) {
    let on = length(vec2f(old0, old1)); let rn = length(vec2f(r0, r1));
    if (on > 0.0 && on <= radius && radius - on <= 2e-7 * radius && r0 * old0 + r1 * old1 <= 0.0
        && abs(r0 * old1 - r1 * old0) <= 2e-7 * on * rn) {
      return vec2f(old0, old1);
    }
    let ox = vx * old0 + vy * old1; let oy = -vy * old0 + vx * old1;
    let b0 = largest * ox - r0r; let b1 = smallest * oy - r1r;
    var x = 0.0; var y = 0.0;
    var hi = sqrt(b0 * b0 + b1 * b1) / radius;
    if (hi > 0.0) {
      var lo = max(max(hi - largest, abs(b1) / radius - smallest), 0.0);
      var alpha = lo;
      var done = false;
      for (var it = 0u; it < 8u; it++) {
        let i0 = 1.0 / (largest + alpha);
        let i1 = select(0.0, 1.0 / (smallest + alpha), smallest + alpha > 0.0);
        let tx = ox - (r0r + alpha * ox) * i0; let ty = oy - (r1r + alpha * oy) * i1;
        let nrm = sqrt(tx * tx + ty * ty);
        if (abs(nrm - radius) <= 2e-7 * radius || (alpha == 0.0 && nrm <= radius)) { x = tx; y = ty; done = true; break; }
        if (nrm > radius) { lo = alpha; } else { hi = alpha; }
        let slope = tx * tx * i0 + ty * ty * i1;
        var cand = alpha;
        if (slope > 0.0) { cand = alpha + (nrm / radius - 1.0) * nrm * nrm / slope; }
        alpha = select(0.5 * (lo + hi), cand, cand > lo && cand < hi);
      }
      if (!done) {
        for (var it = 0u; it < 24u; it++) {
          alpha = 0.5 * (lo + hi);
          if (length(vec2f(b0 / (largest + alpha), b1 / (smallest + alpha))) > radius) { lo = alpha; } else { hi = alpha; }
        }
        x = b0 / (largest + hi); y = b1 / (smallest + hi);
      }
    }
    res = vec2f(old0 + vx * (x - ox) - vy * (y - oy), old1 + vy * (x - ox) + vx * (y - oy));
  }
  let relaxed = vec2f(old0, old1) + omega * (res - vec2f(old0, old1));
  let m = length(relaxed);
  return select(relaxed, relaxed * (radius / m), m > radius);
}

${
  hasPatch
    ? `// mode 0: apply warm impulses only; mode 1: solve.
// One contact point (row) of body-pair unit us.
// Per-unit sum of the patch rows' normal impulses (the friction anchors' pooled load). A unit's rows
// share both bodies, so they never run concurrently and plain updates suffice.
fn unit_load(us: u32) -> f32 { return art[A_ULOAD + us]; }
fn add_unit_load(us: u32, d: f32) { art[A_ULOAD + us] += d; }
fn sum_unit_loads(tid: u32, nu: u32) {
  for (var us = tid; us < nu; us += WG) {
${bins ? '    if (!own_unit(us)) { continue; }\n' : ''}    let s0 = atomicLoad(&sched[S_USTART + us]);
    var load = 0.0;
    for (var m = s0; m < s0 + atomicLoad(&sched[S_USIZE + us]); m++) { if (rows[m * ROWS + PO].w != 1.0) { load += rows[m * ROWS + 6u].x; } }
    art[A_ULOAD + us] = load;
  }
}
`
    : ''
}
${
  hasTors
    ? `fn solve_torsion_apply(us: u32, row: u32, a: i32, b: i32, s0: u32, s1: u32, it: u32,
                         ta: ptr<function, array<vec3f, 2>>, tb: ptr<function, array<vec3f, 2>>) {
  if (row != atomicLoad(&sched[S_UTP + us]) || !tors_active(us, s0)) { return; }
  // Contact torsion: sliding and spin share the group's Coulomb budget mu * N.
  let th0 = tors_hdr(us, s0, 0u);
  let th1 = tors_hdr(us, s0, 1u);
  let th2 = tors_hdr(us, s0, 2u);
  let th3 = tors_hdr(us, s0, 3u);
  let th4 = tors_hdr(us, s0, 4u);
  let mu = th0.w;
  var load = 0.0; var slide = 0.0;
  for (var m = s0; m < s1; m++) {
    let om = m * ROWS;
    if (!tors_member(om, m)) { continue; }
    let lm = rows[om + 6u];
    load += max(lm.x, 0.0);
    if (EXTRA == 0u || rows[om + PO].w != 0.0) { slide += length(lm.yz); }
  }
  let budget = mu * load;
  if (slide > budget && slide > 0.0) {
    // Later normals lowered the load: project the members' tangent pairs onto it.
    let scale = budget / slide;
    for (var m = s0; m < s1; m++) {
      let om = m * ROWS;
      if (!tors_member(om, m) || (EXTRA == 1u && rows[om + PO].w == 0.0)) { continue; }
      let lm = rows[om + 6u];
      let d1 = lm.y * (scale - 1.0); let d2 = lm.z * (scale - 1.0);
      (*ta)[0] += rows[om + 11u].xyz * d1 + rows[om + 15u].xyz * d2; (*ta)[1] += rows[om + 12u].xyz * d1 + rows[om + 16u].xyz * d2;
      (*tb)[0] += rows[om + 13u].xyz * d1 + rows[om + 17u].xyz * d2; (*tb)[1] += rows[om + 14u].xyz * d1 + rows[om + 18u].xyz * d2;
      var fa = rows[om + 3u].xyz; var fb = rows[om + 4u].xyz;
      if (EXTRA == 1u) { fa = rows[om + PO].xyz; fb = rows[om + PO + 1u].xyz; }
      let f = rows[om + 1u].xyz * d1 + rows[om + 2u].xyz * d2;
      add_imp(a, -f, -cross(fa, f)); add_imp(b, f, cross(fb, f));
      rows[om + 6u] = vec4f(lm.x, lm.y * scale, lm.z * scale, lm.w);
    }
    slide = budget;
  }
  var bound = th3.w * max(budget - slide, 0.0);
  if (it < FSTART) { bound = 0.0; }
  let ng = th4.xyz;
  let ls = th2.w;
  let nls = clamp(ls - F_OMEGA * dot(ng, (*tb)[1] - (*ta)[1]) * th1.w, -bound, bound);
  let ds = nls - ls;
  if (ds != 0.0) {
    (*ta)[0] += th0.xyz * ds; (*ta)[1] += th1.xyz * ds;
    (*tb)[0] += th2.xyz * ds; (*tb)[1] += th3.xyz * ds;
    tors_set_spin(us, s0, nls);
    add_imp(a, vec3f(0.0), -ng * ds); add_imp(b, vec3f(0.0), ng * ds);
  }
}
`
    : ''
}
// Unified exact + batched slot solver (single copy of solve_unit & friction_pair_solve in shader).
fn solve_slot(u: u32, mode: u32, it: u32, col: u32, batched: bool) {
  let sl = rows[MAXC * ROWS + 2u * u]; let sr = rows[MAXC * ROWS + 2u * u + 1u];
  solve_unit(u32(sl.y), u32(sl.x), i32(sl.z), i32(sl.w), u32(sr.x), u32(sr.y), mode, it, col, batched);
}

fn solve_unit(us: u32, row: u32, a: i32, b: i32, s0: u32, s1: u32, mode: u32, it: u32, col: u32, batched: bool) {
  let ma = select(1u, batch_mult(a, col), batched);
  let mb = select(1u, batch_mult(b, col), batched);
  var ta = load_tw(a); var tb = load_tw(b);
  let start_a = ta; let start_b = tb;
${hasAngArt ? '  let art_u = (a >= 0 && body_kind(a) >= 2u) || (b >= 0 && body_kind(b) >= 2u);\n' : ''}  for (var i = row; i < row + 1u; i++) {
${pinchBlocks ? '    if (mode != 0u && atomicLoad(&sched[S_PINCH_OWNED + i]) != 0u) { continue; }\n' : ''}    let o = i * ROWS;
    let r0 = rows[o]; let r1 = rows[o + 1u]; let r2 = rows[o + 2u];
    let ra = rows[o + 3u].xyz; let rb = rows[o + 4u].xyz;
    let n = r0.xyz; let t1 = r1.xyz; let t2 = r2.xyz;
    var lam = rows[o + 6u];
    var dn = 0.0; var dt1 = 0.0; var dt2 = 0.0;
    if (mode == 0u) {
      dn = lam.x; dt1 = lam.y; dt2 = lam.z;
    } else {
      let vrel = (tb[0] + cross(tb[1], rb)) - (ta[0] + cross(ta[1], ra));
      let jv = dot(n, vrel);
      let w = select(rows[o + 5u].w, 1.0, vpass);
      var res = jv + r1.w;
${hasCompl ? '      if (COMPL == 1u && !vpass) { res += rows[o + CO].x * lam.x; }\n' : ''}      let nl = max(lam.x + F_OMEGA * (-res * r0.w * w - (1.0 - w) * lam.x), 0.0);
      dn = nl - lam.x;
      lam.x = nl;
      // Apply the normal change before friction.
      ta[0] += rows[o + 7u].xyz * dn; ta[1] += rows[o + 8u].xyz * dn;
      tb[0] += rows[o + 9u].xyz * dn; tb[1] += rows[o + 10u].xyz * dn;
      add_imp_s(a, ma, -n * dn, -cross(ra, n * dn));
      add_imp_s(b, mb, n * dn, cross(rb, n * dn));
      // Friction: at the contact, or at a patch anchor with the region's pooled load and its
      // displacement bias; region members without an anchor carry none.
      var fra = ra; var frb = rb; var lim = r2.w * nl; var bias = vec2f(0.0);
      var role = 1.0;
${hasAng || hasAngArt ? '      var pooled = nl;\n' : ''}${
      hasExtra
        ? `      role = rows[o + PO].w;
${hasPatch ? '      if (role != 1.0) { add_unit_load(us, dn); }\n' : ''}      fra = rows[o + PO].xyz; frb = rows[o + PO + 1u].xyz;
${
  hasPatch
    ? `      if (role == 2.0) {
        let load = unit_load(us);
        lim = r2.w * load;
${hasAng || hasAngArt ? '        pooled = load;\n' : ''}        let e = rows[o + PO + 2u].xyz;
        bias = select(F_ANCHOR_BETA * vec2f(dot(t1, e)${hasPrepAmort ? ' + rows[o + 11u].w' : ''}, dot(t2, e)${hasPrepAmort ? ' + rows[o + 12u].w' : ''}) / P.dt, vec2f(0.0), vpass);
        rows[o + PO + 2u].w = lim;
      }
`
    : ''
}`
        : ''
    }      // contact_friction_position_iterations: friction starts at iteration FSTART.
      if (it < FSTART) { lam.y = 0.0; lam.z = 0.0; }
${hasAng || hasAngArt ? `      let ell = ${hasAngArt ? 'ANG == 1u && art_u && (rows[o + 19u].x > 0.0 || rows[o + 19u].y > 0.0)' : 'false'};\n` : ''}${
      hasFmode
        ? `      if (it >= FSTART) {
        // Coupled (normal, t1, t2) re-solve; overwrites all three impulses.
        let vn = (tb[0] + cross(tb[1], rb)) - (ta[0] + cross(ta[1], ra));
        let vt = (tb[0] + cross(tb[1], frb)) - (ta[0] + cross(ta[1], fra));
        let nlam = contact_block(FMODE, dot(n, vn), vec2f(dot(t1, vt), dot(t2, vt)), rows[o + FMO], rows[o + FMO + 1u], -r1.w, r2.w, lam.xyz);
        let d = nlam - lam.xyz;
${hasPatch ? '        if (role != 1.0) { add_unit_load(us, d.x); }\n' : ''}        ta[0] += rows[o + 7u].xyz * d.x + rows[o + 11u].xyz * d.y + rows[o + 15u].xyz * d.z;
        ta[1] += rows[o + 8u].xyz * d.x + rows[o + 12u].xyz * d.y + rows[o + 16u].xyz * d.z;
        tb[0] += rows[o + 9u].xyz * d.x + rows[o + 13u].xyz * d.y + rows[o + 17u].xyz * d.z;
        tb[1] += rows[o + 10u].xyz * d.x + rows[o + 14u].xyz * d.y + rows[o + 18u].xyz * d.z;
        let fn_ = n * d.x; let ft = t1 * d.y + t2 * d.z;
        add_imp_s(a, ma, -fn_ - ft, -cross(ra, fn_) - cross(fra, ft));
        add_imp_s(b, mb, fn_ + ft, cross(rb, fn_) + cross(frb, ft));
        lam = vec4f(nlam, lam.w);
      }`
        : `      if (role != 0.0 && it >= FSTART) {
        let vr2 = (tb[0] + cross(tb[1], frb)) - (ta[0] + cross(ta[1], fra));
        let ki = rows[o + 5u];
        let v1 = dot(t1, vr2) + bias.x; let v2 = dot(t2, vr2) + bias.y;
        let kd = ki.x * ki.z - ki.y * ki.y;
        let lt = friction_pair_solve(ki.z / kd, -ki.y / kd, ki.x / kd, v1, v2, lam.y, lam.z, lim, F_OMEGA);
        dt1 = lt.x - lam.y; dt2 = lt.y - lam.z;
        lam.y = lt.x; lam.z = lt.y;
        ta[0] += rows[o + 11u].xyz * dt1 + rows[o + 15u].xyz * dt2;
        ta[1] += rows[o + 12u].xyz * dt1 + rows[o + 16u].xyz * dt2;
        tb[0] += rows[o + 13u].xyz * dt1 + rows[o + 17u].xyz * dt2;
        tb[1] += rows[o + 14u].xyz * dt1 + rows[o + 18u].xyz * dt2;
        let f = t1 * dt1 + t2 * dt2;
        add_imp_s(a, ma, -f, -cross(fra, f));
        add_imp_s(b, mb, f, cross(frb, f));
      }`
    }
${
  hasAngArt
    ? `      if (ell && it >= FSTART) {
        // Articulated torsional/rolling: after the sliding pair, Steel's block over sliding, spin and rolling.
        let la0 = rows[o + 21u];
        let l5 = array<f32, 5>(lam.y, lam.z, la0.x, la0.y, la0.z);
        if (pooled > 0.0 || lam.y != 0.0 || lam.z != 0.0 || la0.x != 0.0 || la0.y != 0.0 || la0.z != 0.0) {
          var nl5 = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
          if (pooled > 0.0) {
            var H: array<f32, 25>;
            var idx = 0u;
            for (var x = 0u; x < 5u; x++) {
              for (var y2 = x; y2 < 5u; y2++) {
                let hv_ = rows[o + EO + idx / 4u][idx % 4u];
                H[x * 5u + y2] = hv_; H[y2 * 5u + x] = hv_;
                idx++;
              }
            }
            let vt = (tb[0] + cross(tb[1], frb)) - (ta[0] + cross(ta[1], fra));
            let wr = tb[1] - ta[1];
            let g = array<f32, 5>(dot(t1, vt), dot(t2, vt), dot(n, wr), dot(t1, wr), dot(t2, wr));
            let mu5 = array<f32, 5>(r2.w, r2.w, rows[o + 19u].x, rows[o + 19u].y, rows[o + 19u].y);
            nl5 = ell_block(&H, g, mu5, l5, pooled);
          }
          var d: array<f32, 5>;
          for (var k = 0u; k < 5u; k++) { d[k] = nl5[k] - l5[k]; }
          ta[0] += rows[o + 11u].xyz * d[0] + rows[o + 15u].xyz * d[1] + rows[o + 22u].xyz * d[2] + rows[o + 26u].xyz * d[3] + rows[o + 30u].xyz * d[4];
          ta[1] += rows[o + 12u].xyz * d[0] + rows[o + 16u].xyz * d[1] + rows[o + 23u].xyz * d[2] + rows[o + 27u].xyz * d[3] + rows[o + 31u].xyz * d[4];
          tb[0] += rows[o + 13u].xyz * d[0] + rows[o + 17u].xyz * d[1] + rows[o + 24u].xyz * d[2] + rows[o + 28u].xyz * d[3] + rows[o + 32u].xyz * d[4];
          tb[1] += rows[o + 14u].xyz * d[0] + rows[o + 18u].xyz * d[1] + rows[o + 25u].xyz * d[2] + rows[o + 29u].xyz * d[3] + rows[o + 33u].xyz * d[4];
          let f = t1 * d[0] + t2 * d[1];
          let tq = n * d[2] + t1 * d[3] + t2 * d[4];
          add_imp_s(a, ma, -f, -cross(fra, f) - tq);
          add_imp_s(b, mb, f, cross(frb, f) + tq);
          lam.y = nl5[0]; lam.z = nl5[1];
          rows[o + 21u] = vec4f(nl5[2], nl5[3], nl5[4], 0.0);
        }
      }`
    : ''
}
      rows[o + 6u] = lam;
${
  hasAng
    ? `      {
        // Spin within mu_t * N, rolling within a disk of mu_r * N; under friction patches only the
        // region's first anchor carries them, with the pooled load.
        let g = rows[o + 19u];
        let aon = !ell && (PATCH == 0u || role == 1.0 || (role == 2.0 && rows[o + PO + 1u].w == 0.0));
        let nl = pooled;
        if (aon && (g.x > 0.0 || g.y > 0.0)) {
          var la = rows[o + 21u];
          let wrel = tb[1] - ta[1];
          let ns = clamp(la.x - dot(n, wrel) * g.z, -g.x * nl, g.x * nl);
          let ds = ns - la.x;
          ta[0] += rows[o + 22u].xyz * ds; ta[1] += rows[o + 23u].xyz * ds;
          tb[0] += rows[o + 24u].xyz * ds; tb[1] += rows[o + 25u].xyz * ds;
          let w2 = tb[1] - ta[1];
          let ri = rows[o + 20u];
          let u1 = dot(t1, w2); let u2 = dot(t2, w2);
          var lr = vec2f(la.y, la.z) - vec2f(ri.x * u1 + ri.y * u2, ri.y * u1 + ri.z * u2);
          let rl = g.y * nl;
          if (length(lr) > rl) { lr *= rl / max(length(lr), 1e-12); }
          let d1 = lr.x - la.y; let d2 = lr.y - la.z;
          ta[0] += rows[o + 26u].xyz * d1 + rows[o + 30u].xyz * d2; ta[1] += rows[o + 27u].xyz * d1 + rows[o + 31u].xyz * d2;
          tb[0] += rows[o + 28u].xyz * d1 + rows[o + 32u].xyz * d2; tb[1] += rows[o + 29u].xyz * d1 + rows[o + 33u].xyz * d2;
          rows[o + 21u] = vec4f(ns, lr, 0.0);
          let tq = n * ds + t1 * d1 + t2 * d2;
          add_imp_s(a, ma, vec3f(0.0), -tq);
          add_imp_s(b, mb, vec3f(0.0), tq);
        }
      }
`
    : ''
}      continue;
    }
    for (var r = 0u; r < 3u; r++) {
      let d = select(select(dt2, dt1, r == 1u), dn, r == 0u);
      ta[0] += rows[o + 7u + r * 4u].xyz * d; ta[1] += rows[o + 8u + r * 4u].xyz * d;
      tb[0] += rows[o + 9u + r * 4u].xyz * d; tb[1] += rows[o + 10u + r * 4u].xyz * d;
    }
    var fra = ra; var frb = rb;
${hasExtra ? '    fra = rows[o + PO].xyz; frb = rows[o + PO + 1u].xyz;\n' : ''}    let fn_ = n * dn; let ft = t1 * dt1 + t2 * dt2;
    add_imp_s(a, ma, -fn_ - ft, -cross(ra, fn_) - cross(fra, ft));
    add_imp_s(b, mb, fn_ + ft, cross(rb, fn_) + cross(frb, ft));
  }
${hasTors ? '  if (!batched && mode == 1u) { solve_torsion_apply(us, row, a, b, s0, s1, it, &ta, &tb); }\n' : ''}  if (a >= 0) {
    if (batched && ma > 1u) {
      let inv = 1.0 / f32(ma);
      acc_shared(u32(a), 0u, (ta[0] - start_a[0]) * inv, VEL_Q);
      acc_shared(u32(a), 3u, (ta[1] - start_a[1]) * inv, VEL_Q);
    } else {
${convOn ? '      record_dv(ta[0] - start_a[0]); record_dv(ta[1] - start_a[1]);\n' : ''}      tw[u32(a) * 2u] = vec4f(ta[0], 0.0); tw[u32(a) * 2u + 1u] = vec4f(ta[1], 0.0);
    }
  }
  if (b >= 0) {
    if (batched && mb > 1u) {
      let inv = 1.0 / f32(mb);
      acc_shared(u32(b), 0u, (tb[0] - start_b[0]) * inv, VEL_Q);
      acc_shared(u32(b), 3u, (tb[1] - start_b[1]) * inv, VEL_Q);
    } else {
${convOn ? '      record_dv(tb[0] - start_b[0]); record_dv(tb[1] - start_b[1]);\n' : ''}      tw[u32(b) * 2u] = vec4f(tb[0], 0.0); tw[u32(b) * 2u + 1u] = vec4f(tb[1], 0.0);
    }
  }
}
` +
    /* wgsl */ `
${
  hasArt
    ? `
fn set_link_twist(l: u32, v: SV) {
  let b = u32(link_body(l));
  tw[b * 2u] = vec4f(v.l, 0.0);
  tw[b * 2u + 1u] = vec4f(v.a, 0.0);
}

// Link spatial velocities and COM twists from aqd.
fn art_twists(a: u32) {
  let ai = art_info(a);
  if (ai.y > 0u && body_inactive(link_body(ai.x))) { return; }
  for (var k = 0u; k < ai.y; k++) {
    let l = ai.x + k;
    let par = link_parent(l);
    var v = sv0();
    if (par >= 0) { v = mshift(ldsv(lo(u32(par)) + L_V), link_r(l)); }
    for (var r = 0u; r < link_ndof(l); r++) { v = sadd(v, sscale(ldS(l, r), aqd[link_dof(l) + r])); }
    stsv(lo(l) + L_V, v);
    set_link_twist(l, v);
  }
}

// Spatial impulses in L_P and generalized impulses in L_TAU -> aqd and link twists (both cleared).
fn art_apply(a: u32) {
  let ai = art_info(a);
  if (ai.y > 0u && body_inactive(link_body(ai.x))) { return; }
  for (var kk = 0u; kk < ai.y; kk++) {
    let l = ai.x + ai.y - 1u - kk; let L = lo(l);
    let n = link_ndof(l);
    let p = ldsv(L + L_P);
    var u: array<f32, 6>;
    if (n == 1u) {
      let u0 = art[L + L_TAU] - sdot(ldS(l, 0u), p);
      u[0] = u0;
      art[L + L_UU] = u0;
    } else {
      for (var r = 0u; r < n; r++) {
        u[r] = art[L + L_TAU + r] - sdot(ldS(l, r), p);
        art[L + L_UU + r] = u[r];
      }
    }
    let par = link_parent(l);
    if (par >= 0) {
      var pp = p;
      if (n == 1u) {
        pp = sadd(pp, sscale(ldU(l, 0u), art[L + L_DI] * u[0]));
      } else {
        for (var r = 0u; r < n; r++) {
          var du = 0.0;
          for (var c = 0u; c < n; c++) { du += ldDI(l, r, c) * u[c]; }
          pp = sadd(pp, sscale(ldU(l, r), du));
        }
      }
      let P0 = lo(u32(par)) + L_P;
      stsv(P0, sadd(ldsv(P0), fshift(pp, link_r(l))));
    }
  }
  for (var k = 0u; k < ai.y; k++) {
    let l = ai.x + k; let L = lo(l);
    let par = link_parent(l);
    var dv = sv0();
    if (par >= 0) { dv = mshift(ldsv(lo(u32(par)) + L_DV), link_r(l)); }
    let n = link_ndof(l);
    if (n == 1u) {
      let dq0 = art[L + L_DI] * (art[L + L_UU] - sdot(ldU(l, 0u), dv));
      dv = sadd(dv, sscale(ldS(l, 0u), dq0));
      aqd[link_dof(l)] += dq0;
${convOn ? '      record_dv_scalar(dq0);\n' : ''}    } else if (n > 1u) {
      var dq: array<f32, 6>;
      for (var r = 0u; r < n; r++) {
        dq[r] = 0.0;
        for (var c = 0u; c < n; c++) { dq[r] += ldDI(l, r, c) * (art[L + L_UU + c] - sdot(ldU(l, c), dv)); }
      }
      for (var r = 0u; r < n; r++) {
        dv = sadd(dv, sscale(ldS(l, r), dq[r]));
        aqd[link_dof(l) + r] += dq[r];
${convOn ? '        record_dv_scalar(dq[r]);\n' : ''}      }
    }
    stsv(L + L_DV, dv);
    let v = sadd(ldsv(L + L_V), dv);
    stsv(L + L_V, v);
    set_link_twist(l, v);
    stsv(L + L_P, sv0());
    for (var r = 0u; r < JM; r++) { art[L + L_TAU + r] = 0.0; }
  }
}
`
    : ''
}
${
  artPar
    ? `
// Populate per-link SRAM cache and link depths once per substep.
fn art_par_init(tid: u32) {
  for (var l = tid; l < NL; l += WG) {
    let par = link_parent(l);
    let nd = link_ndof(l);
    wLpPar[l] = par;
    wLpNdof[l] = nd;
    wLpDof[l] = link_dof(l);
    wLpBody[l] = u32(link_body(l));
    if (par >= 0) {
      wLpR[l] = ld3(lo(l) + L_COM) - ld3(lo(u32(par)) + L_COM);
    } else {
      wLpR[l] = vec3f(0.0);
    }
    if (nd == 1u) {
      let S0 = ldS(l, 0u);
      let U0 = ldU(l, 0u);
      wLpSa[l] = S0.a; wLpSl[l] = S0.l;
      wLpUa[l] = U0.a; wLpUl[l] = U0.l;
      wLpDi[l] = art[lo(l) + L_DI];
    }
  }
  workgroupBarrier();
  if (tid == 0u) {
    var md = 0u;
    var ok = 1u;
    for (var l = 0u; l < NL; l++) {
      let par = wLpPar[l];
      var d = 0u;
      if (par >= 0) {
        if (u32(par) >= l) {
          ok = 0u;
        } else {
          d = wLpDepth[u32(par)] + 1u;
        }
      }
      wLpDepth[l] = d;
      md = max(md, d);
    }
    wLpMaxD = md;
    wLpOk = select(0u, 1u, ${bins ? 'gbin == 0u && ' : ''}ok != 0u && md < MAXPATH);
  }
  workgroupBarrier();
}

// Level-parallel link spatial velocities and COM twists from aqd (MAXPATH waves, 0-ULP exact).
fn art_twists_wg(tid: u32) {
  let max_d = workgroupUniformLoad(&wLpMaxD);
  for (var d = 0u; d <= max_d; d++) {
    for (var l = tid; l < NL; l += WG) {
      if (wLpDepth[l] != d) { continue; }
      let par = wLpPar[l];
      var v = sv0();
      if (par >= 0) {
        let pb = wLpBody[u32(par)];
        v = mshift(SV(tw[pb * 2u + 1u].xyz, tw[pb * 2u].xyz), wLpR[l]);
      }
      let nd = wLpNdof[l];
      let d0 = wLpDof[l];
      if (nd == 1u) {
        v = sadd(v, sscale(SV(wLpSa[l], wLpSl[l]), aqd[d0]));
      } else {
        for (var r = 0u; r < nd; r++) {
          v = sadd(v, sscale(ldS(l, r), aqd[d0 + r]));
        }
      }
      stsv(lo(l) + L_V, v);
      let b = wLpBody[l];
      tw[b * 2u] = vec4f(v.l, 0.0);
      tw[b * 2u + 1u] = vec4f(v.a, 0.0);
    }
    workgroupBarrier();
  }
  storageBarrier();
}

// Level-parallel contact impulse propagation in workgroup SRAM (MAXPATH waves bwd + fwd, 0-ULP exact).
fn art_contact_impulses_wg(tid: u32) {
  if (tid == 0u) { atomicStore(&wLpHit, 0u); }
  workgroupBarrier();
  for (var l = tid; l < NL; l += WG) {
    let b = wLpBody[l];
    let f = imp[b * 2u].xyz;
    let t = imp[b * 2u + 1u].xyz;
    if (any(f != vec3f(0.0)) || any(t != vec3f(0.0))) {
      wLpAct[l] = 1u;
      wLpPa[l] = -t;
      wLpPl[l] = -f;
      imp[b * 2u] = vec4f(0.0);
      imp[b * 2u + 1u] = vec4f(0.0);
      atomicStore(&wLpHit, 1u);
    } else {
      wLpAct[l] = 0u;
      wLpPa[l] = vec3f(0.0);
      wLpPl[l] = vec3f(0.0);
    }
  }
  workgroupBarrier();
  if (tid == 0u) { wLpHitU = atomicLoad(&wLpHit); }
  if (workgroupUniformLoad(&wLpHitU) == 0u) { return; }

  let max_d = workgroupUniformLoad(&wLpMaxD);
  // Backward pass: leaf-to-root in MAXPATH parallel waves, deterministic descending parent sum.
  for (var dd = 0u; dd <= max_d; dd++) {
    let d = max_d - dd;
    for (var l = tid; l < NL; l += WG) {
      if (wLpDepth[l] != d || wLpAct[l] == 0u) { continue; }
      let nd = wLpNdof[l];
      let p = SV(wLpPa[l], wLpPl[l]);
      var pp = p;
      if (nd == 1u) {
        let u0 = -sdot(SV(wLpSa[l], wLpSl[l]), p);
        wLpUu[l] = u0;
        if (d > 0u) {
          pp = sadd(pp, sscale(SV(wLpUa[l], wLpUl[l]), wLpDi[l] * u0));
        }
      } else if (nd > 1u) {
        let L = lo(l);
        var u: array<f32, 6>;
        for (var r = 0u; r < nd; r++) {
          u[r] = -sdot(ldS(l, r), p);
          art[L + L_UU + r] = u[r];
        }
        if (d > 0u) {
          for (var r = 0u; r < nd; r++) {
            var du = 0.0;
            for (var c = 0u; c < nd; c++) { du += ldDI(l, r, c) * u[c]; }
            pp = sadd(pp, sscale(ldU(l, r), du));
          }
        }
      }
      if (d > 0u) {
        wLpFsha[l] = pp.a;
        wLpFshl[l] = pp.l;
      }
    }
    workgroupBarrier();
    if (d > 0u) {
      if (tid == 0u) {
        for (var ii = 0u; ii < NL; ii++) {
          let l = NL - 1u - ii;
          if (wLpDepth[l] == d && wLpAct[l] != 0u) {
            let par = u32(wLpPar[l]);
            let p_next = sadd(SV(wLpPa[par], wLpPl[par]), fshift(SV(wLpFsha[l], wLpFshl[l]), wLpR[l]));
            wLpPa[par] = p_next.a;
            wLpPl[par] = p_next.l;
            wLpAct[par] = 1u;
          }
        }
      }
      workgroupBarrier();
    }
  }

  // Forward pass: root-to-leaf in MAXPATH parallel waves, reusing wLpFsha/wLpFshl for link dv.
  for (var d = 0u; d <= max_d; d++) {
    for (var l = tid; l < NL; l += WG) {
      if (wLpDepth[l] != d) { continue; }
      let par = wLpPar[l];
      let p_moved = par >= 0 && wLpAct[u32(par)] == 2u;
      let is_act = wLpAct[l] != 0u;
      if (!is_act && !p_moved) { continue; }
      var dv = sv0();
      if (p_moved) {
        let pk = u32(par);
        dv = mshift(SV(wLpFsha[pk], wLpFshl[pk]), wLpR[l]);
      }
      let nd = wLpNdof[l];
      let d0 = wLpDof[l];
      let L = lo(l);
      if (nd == 1u) {
        let u0 = select(0.0, wLpUu[l], is_act);
        let dq0 = wLpDi[l] * (u0 - sdot(SV(wLpUa[l], wLpUl[l]), dv));
        dv = sadd(dv, sscale(SV(wLpSa[l], wLpSl[l]), dq0));
        aqd[d0] += dq0;
${convOn ? '        record_dv_scalar(dq0);\n' : ''}      } else if (nd > 1u) {
        var dq: array<f32, 6>;
        for (var r = 0u; r < nd; r++) {
          dq[r] = 0.0;
          for (var c = 0u; c < nd; c++) {
            let uc = select(0.0, art[L + L_UU + c], is_act);
            dq[r] += ldDI(l, r, c) * (uc - sdot(ldU(l, c), dv));
          }
        }
        for (var r = 0u; r < nd; r++) {
          dv = sadd(dv, sscale(ldS(l, r), dq[r]));
          aqd[d0 + r] += dq[r];
${convOn ? '          record_dv_scalar(dq[r]);\n' : ''}        }
      }
      wLpFsha[l] = dv.a;
      wLpFshl[l] = dv.l;
      let v = sadd(ldsv(L + L_V), dv);
      stsv(L + L_V, v);
      let b = wLpBody[l];
      tw[b * 2u] = vec4f(v.l, 0.0);
      tw[b * 2u + 1u] = vec4f(v.a, 0.0);
      wLpAct[l] = 2u;
    }
    workgroupBarrier();
  }
  storageBarrier();
}
${
  !splitPost
    ? `
// Level-parallel joint integration, forward kinematics, and body pose writeback.
fn art_integrate_fk_wg(tid: u32) {
  for (var l = tid; l < NL; l += WG) {
    if (art_inactive(u32(body_art(link_body(l))))) {
      let d = wLpDof[l];
      let nd = wLpNdof[l];
      for (var r = 0u; r < nd; r++) { art[A_QD + d + r] = 0.0; }
      continue;
    }
    let qs = link_qs(l); let d = wLpDof[l];
    let t = link_type(l);
    if (t == JT_REVOLUTE || t == JT_PRISMATIC || t == JT_D6) {
      let nd = wLpNdof[l];
      for (var r = 0u; r < nd; r++) { art[A_Q + qs + r] += aqd[d + r] * P.dt; }
    } else if (t == JT_BALL) {
      let w = vec3f(aqd[d], aqd[d + 1u], aqd[d + 2u]);
      var q = vec4f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u], art[A_Q + qs + 3u]);
      q = normalize(q + 0.5 * P.dt * qmul(vec4f(w, 0.0), q));
      art[A_Q + qs] = q.x; art[A_Q + qs + 1u] = q.y; art[A_Q + qs + 2u] = q.z; art[A_Q + qs + 3u] = q.w;
    } else if (t == JT_FREE || t == JT_DISTANCE) {
      for (var c = 0u; c < 3u; c++) { art[A_Q + qs + c] += aqd[d + c] * P.dt; }
      let w = vec3f(aqd[d + 3u], aqd[d + 4u], aqd[d + 5u]);
      var q = vec4f(art[A_Q + qs + 3u], art[A_Q + qs + 4u], art[A_Q + qs + 5u], art[A_Q + qs + 6u]);
      q = normalize(q + 0.5 * P.dt * qmul(vec4f(w, 0.0), q));
      art[A_Q + qs + 3u] = q.x; art[A_Q + qs + 4u] = q.y; art[A_Q + qs + 5u] = q.z; art[A_Q + qs + 6u] = q.w;
    }
  }
  storageBarrier();
  workgroupBarrier();

  let max_d = workgroupUniformLoad(&wLpMaxD);
  for (var dep = 0u; dep <= max_d; dep++) {
    for (var l = tid; l < NL; l += WG) {
      if (wLpDepth[l] != dep || art_inactive(u32(body_art(link_body(l))))) { continue; }
      let o = SF_LINK + l * 6u;
      var pp = vec3f(0.0); var pq = vec4f(0.0, 0.0, 0.0, 1.0);
      let par = wLpPar[l];
      if (par >= 0) {
        let pL = lo(u32(par));
        pp = ld3(pL + L_POS);
        pq = vec4f(ld3(pL + L_ROT), art[pL + L_ROT + 3u]);
      }
      let jp = pp + qrot(pq, statF[o + 1u].xyz);
      let jq = qmul(pq, statF[o + 2u]);
      let axis = statF[o + 5u].xyz;
      var mq = vec4f(0.0, 0.0, 0.0, 1.0); var mp = vec3f(0.0);
      let t = link_type(l);
      let qs = link_qs(l);
      if (t == JT_REVOLUTE) { mq = qaxis(axis, art[A_Q + qs]); }
      if (t == JT_PRISMATIC) { mp = axis * art[A_Q + qs]; }
      if (t == JT_BALL) { mq = normalize(vec4f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u], art[A_Q + qs + 3u])); }
      let d0 = wLpDof[l];
      let nlin = u32(statF[o + 5u].w);
      let nang = wLpNdof[l] - nlin;
      var ang: array<vec3f, 3>;
      if (t == JT_D6) {
        for (var c = 0u; c < nlin; c++) { mp += dof_axis(d0 + c) * art[A_Q + qs + c]; }
        let iq = qs + nlin;
        if (nang == 1u) {
          ang[0] = dof_axis(d0 + nlin);
          mq = qaxis(ang[0], art[A_Q + iq]);
        }
        if (nang == 2u) {
          let x0 = normalize(dof_axis(d0 + nlin));
          let x2 = normalize(cross(x0, dof_axis(d0 + nlin + 1u)));
          ang[0] = x0;
          let q0 = qaxis(x0, art[A_Q + iq]);
          ang[1] = qrot(q0, cross(x2, x0));
          mq = qmul(qaxis(ang[1], art[A_Q + iq + 1u]), q0);
        }
        if (nang == 3u) {
          ang[0] = dof_axis(d0 + nlin);
          let q0 = qaxis(ang[0], art[A_Q + iq]);
          ang[1] = qrot(q0, dof_axis(d0 + nlin + 1u));
          let q1 = qaxis(ang[1], art[A_Q + iq + 1u]);
          ang[2] = qrot(qmul(q1, q0), dof_axis(d0 + nlin + 2u));
          mq = qmul(qaxis(ang[2], art[A_Q + iq + 2u]), qmul(q1, q0));
        }
      }
      if (t == JT_FREE || t == JT_DISTANCE) {
        mp = vec3f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u]);
        mq = normalize(vec4f(art[A_Q + qs + 3u], art[A_Q + qs + 4u], art[A_Q + qs + 5u], art[A_Q + qs + 6u]));
      }
      let cq = qmul(jq, mq);
      let cp = jp + qrot(jq, mp);
      let iq = qconj(statF[o + 4u]);
      let lq = normalize(qmul(cq, iq));
      let lp = cp + qrot(cq, -qrot(iq, statF[o + 3u].xyz));
      let L = lo(l);
      st3(L + L_POS, lp); st3(L + L_ROT, lq.xyz); art[L + L_ROT + 3u] = lq.w;
      let b = wLpBody[l];
      let com = lp + qrot(lq, body_com_local(i32(b)));
      st3(L + L_COM, com);
      let aw = qrot(jq, axis);
      let rj = com - jp;
      for (var c = 0u; c < JM; c++) { stsv(L + L_S + c * 6u, sv0()); }
      if (t == JT_REVOLUTE) { stsv(L + L_S, SV(aw, cross(aw, rj))); }
      if (t == JT_PRISMATIC) { stsv(L + L_S, SV(vec3f(0.0), aw)); }
      if (t == JT_BALL) {
        for (var c = 0u; c < 3u; c++) {
          var e = vec3f(0.0); e[c] = 1.0;
          let ew = qrot(jq, e);
          stsv(L + L_S + c * 6u, SV(ew, cross(ew, rj)));
        }
      }
      let rf = com - cp;
      st3(L + L_JR, rf);
      if (t == JT_D6) {
        for (var c = 0u; c < nlin; c++) { stsv(L + L_S + c * 6u, SV(vec3f(0.0), qrot(jq, dof_axis(d0 + c)))); }
        for (var c = 0u; c < nang; c++) {
          let ew = qrot(jq, ang[c]);
          stsv(L + L_S + (nlin + c) * 6u, SV(ew, cross(ew, rf)));
        }
      }
      if (t == JT_FREE || t == JT_DISTANCE) {
        for (var c = 0u; c < 3u; c++) {
          var e = vec3f(0.0); e[c] = 1.0;
          let ew = qrot(jq, e);
          stsv(L + L_S + c * 6u, SV(vec3f(0.0), ew));
          stsv(L + L_S + (c + 3u) * 6u, SV(ew, cross(ew, rf)));
        }
      }
      poses[P_BODY + b * 2u] = vec4f(com, 0.0);
      poses[P_BODY + b * 2u + 1u] = lq;
    }
    storageBarrier();
    workgroupBarrier();
  }
}
`
    : ''
}
`
    : ''
}

${
  hasDense
    ? `// Dense same-articulation rows: exact Gauss-Seidel on qd (mode 0 applies warm impulses),
// one 32-lane subgroup per articulation; lane k owns dofs k, k+32, ... so lanes never
// touch each other's aqd entries.
// Without subgroups lane 0 runs the articulation's rows alone (k0 0, stride 1); other lanes return.
fn lane_sum(x: f32) -> f32 { return ${C.SG ? 'subgroupAdd(x)' : 'x'}; }
fn art_dense(a: u32, mode: u32, lane: u32, it: u32, ph: u32) -> bool {
  if (${bins ? '!own_art(a) || ' : ''}art_inactive(a)) { return false; }
  if (SG == 0u && lane != 0u) { return false; }
  let k0 = select(0u, lane, SG == 1u); let ks = select(1u, 32u, SG == 1u);
  let nd = min(atomicLoad(&sched[S_META + 3u]), MAXDENSE);
  let ai = art_info(a);
  var touched = false;
  for (var i = 0u; i < nd; i++) {
    let o = A_DENSE + i * DPS;
    if (u32(art[o]) != a) { continue; }
    touched = true;
    let jo = o + DHDR; let yo = o + DHDR + 3u * NDA;
    let lam = vec3f(art[o + 9u], art[o + 10u], art[o + 11u]);
    if ((art[o + 21u] > 0.5) == (ph == 1u) && ph != 0u) { continue; }
    if (art[o + 21u] > 0.5) {
      // Bilateral rows (loop closures, mimics): unclamped, one at a time.
      if (mode == 0u) { continue; }
      var nlam = lam;
      for (var r = 0u; r < u32(art[o + 21u]); r++) {
        var part = 0.0;
        for (var k = k0; k < ai.w; k += ks) { part += art[jo + r * NDA + k] * aqd[ai.z + k]; }
        let jv = lane_sum(part);
        let rhs = select(select(select(art[o + 23u], art[o + 22u], r == 1u), art[o + 4u], r == 0u), 0.0, vpass);
        // art[o + 1u]: compliance of a damped ball loop's angular rows, zero for rigid rows.
        let dl = -F_OMEGA * (jv + rhs + art[o + 1u] * nlam[r]) * art[o + 5u + r];
        nlam[r] += dl;
        for (var k = k0; k < ai.w; k += ks) {
          let dq = art[yo + r * NDA + k] * dl;
          aqd[ai.z + k] += dq;
${convOn ? '          record_dv_scalar(dq);\n' : ''}        }
      }
      if (lane == 0u) { art[o + 9u] = nlam.x; art[o + 10u] = nlam.y; art[o + 11u] = nlam.z; }
      continue;
    }
    if (mode == 0u) {
      for (var k = k0; k < ai.w; k += ks) {
        aqd[ai.z + k] += art[yo + k] * lam.x + art[yo + NDA + k] * lam.y + art[yo + 2u * NDA + k] * lam.z;
      }
      continue;
    }
    var part = 0.0;
    for (var k = k0; k < ai.w; k += ks) { part += art[jo + k] * aqd[ai.z + k]; }
    let jv = lane_sum(part);
    let w = select(art[o + 24u], 1.0, vpass);
    var dres = jv + art[o + 4u];
${hasCompl ? '    if (COMPL == 1u && !vpass) { dres += art[o + 23u] * lam.x; }\n' : ''}    let nl = max(lam.x + F_OMEGA * (-dres * art[o + 5u] * w - (1.0 - w) * lam.x), 0.0);
    let dn = nl - lam.x;
    var p1 = 0.0; var p2 = 0.0;
    for (var k = k0; k < ai.w; k += ks) {
      let dqn = art[yo + k] * dn;
      aqd[ai.z + k] += dqn;
${convOn ? '      record_dv_scalar(dqn);\n' : ''}      p1 += art[jo + NDA + k] * aqd[ai.z + k];
      p2 += art[jo + 2u * NDA + k] * aqd[ai.z + k];
    }
    let v1 = lane_sum(p1); let v2 = lane_sum(p2);
    let lim = select(art[o + 3u] * nl, 0.0, it < FSTART);
    let kd = art[o + 6u] * art[o + 8u] - art[o + 7u] * art[o + 7u];
    let lt = friction_pair_solve(art[o + 8u] / kd, -art[o + 7u] / kd, art[o + 6u] / kd, v1, v2, lam.y, lam.z, lim, F_OMEGA);
    let d1 = lt.x - lam.y; let d2 = lt.y - lam.z;
    for (var k = k0; k < ai.w; k += ks) {
      let dqt = art[yo + NDA + k] * d1 + art[yo + 2u * NDA + k] * d2;
      aqd[ai.z + k] += dqt;
${convOn ? '      record_dv_scalar(dqt);\n' : ''}    }
    if (lane == 0u) { art[o + 9u] = nl; art[o + 10u] = lt.x; art[o + 11u] = lt.y; }
  }
  return touched;
}

// Dense rows for every articulation (one subgroup each), then twists of the articulations they moved.
// Eight 32-lane subgroups take the articulations in rounds.
fn dense_phase(tid: u32, mode: u32, it: u32, ph: u32) {
  if (workgroupUniformLoad(&wnd) == 0u) { return; }
  for (var base = 0u; base < NA; base += WG / 32u) {
    let a = base + tid / 32u;
    var touched = false;
    if (a < NA) { touched = art_dense(a, mode, tid % 32u, it, ph); }
    workgroupBarrier();
    if (tid % 32u == 0u && a < NA && touched) { art_twists(a); }
    workgroupBarrier();
  }
}
`
    : ''
}${
      hasArt
        ? `
// Exact articulation update from the contact impulses accumulated on its links.
fn art_contact_impulses(a: u32) {
  let ai = art_info(a);
  var hit = false;
  for (var k = 0u; k < ai.y; k++) {
    let l = ai.x + k;
    let b = u32(link_body(l));
    let f = imp[b * 2u].xyz; let t = imp[b * 2u + 1u].xyz;
    if (any(f != vec3f(0.0)) || any(t != vec3f(0.0))) {
      hit = true;
      stsv(lo(l) + L_P, SV(-t, -f));  // bias convention: -f_ext
      imp[b * 2u] = vec4f(0.0); imp[b * 2u + 1u] = vec4f(0.0);
    }
  }
  if (hit) { art_apply(a); }
}

// Joint friction, limit and velocity-limit rows after a sweep (contacts were propagated per color).
fn art_dof_impulse(a: u32, l: u32, r: u32, dl: f32) {
  art[lo(l) + L_TAU + r] = dl;
  art_apply(a);
}

// rows: drive, joint friction and limit rows, over the dofs listed in prepare; vlim: velocity limits
// (Steel solves them last).
fn art_propagate(a: u32, vlim: bool, rows: bool) {
  if (art_inactive(a)) { return; }
${C.A_SLP_TGT !== undefined ? '  if (node_asleep(i32(NB + a))) { return; }\n' : ''}  let ai = art_info(a);
  if (rows) {
    let n = u32(art[A_RLN + a]);
    for (var i = 0u; i < n; i++) {
      let d = u32(art[A_RL + ai.z + i]); let l = u32(dof_limit(d).w);
      art_dof_rows(a, l, d - link_dof(l), d, false, true);
    }
  }
  if (!(vlim && VLIM_ON == 1u && art[A_AVL + a] > 0.5)) { return; }
  for (var k = 0u; k < ai.y; k++) {
    let l = ai.x + k;
    let t = link_type(l);
    if (t != JT_REVOLUTE && t != JT_PRISMATIC && t != JT_D6) { continue; }
    for (var r = 0u; r < link_ndof(l); r++) { art_dof_rows(a, l, r, link_dof(l) + r, true, false); }
  }
}
${
  hasPrepAmort
    ? `// How far dof d has moved since prepare: A_Q only advances at the end of the block.
fn dof_moved(d: u32) -> f32 {
  if ((P.amort.x & 16u) == 0u) { return 0.0; }
  return art[A_VMEAN + NB * 8u + d] * P.dt * f32(P.amort.y);
}
`
    : ''
}fn art_dof_rows(a: u32, l: u32, r: u32, d: u32, vlim: bool, rows: bool) {
  let hinv = max(art[A_HINV + d], 1e-12);
  let pv = dof_passive(d);
  let dr = dof_drive(d);
  let lim = dof_limit(d);
  let driveK = P.dt * P.dt * dr.y + P.dt * dr.z;
  let driven = rows && DRIVE_ROWS == 1u && (dr.y > 0.0 || dr.z > 0.0) && driveK > 0.0 && !(vpass && VEL_DRIVE_ACTIVE == 0u);
  var fr = pv.y${C.A_BRAKE === undefined ? '' : ' + art[A_BRAKE + d]'};
  if (JFL == 1u) { fr += art[A_JFL + d]; }
  let do_fric = rows && fr > 0.0;
  let do_lim = rows && art[A_LG + d] > 0.5;
  let do_vlim = vlim && pv.z >= 0.0 && art[A_VLG + d] > 0.5;
  for (var st = 0u; st < 5u; st++) {
    var dl = 0.0;
    if (st == 0u) {
      if (driven) {
        let q = art[A_Q + link_qs(l) + r]${hasPrepAmort ? ' + dof_moved(d)' : ''};
        var pd = 0.0;
${hasVpass ? '        if (vpass) { pd = P.dt * art[A_SNAP + NB * 8u + d]; }\n' : ''}        let ca = P.dt * (P.dt * dr.y + dr.z);
        let x = 1.0 / (1.0 + ca * hinv);
        let bias = x * P.dt * dr.z * art[A_TGTV + d] + dr.y * x * P.dt * (art[A_TGT + d] - q - pd);
        let mx = select(1e20, dr.w * P.dt, dr.w > 0.0);
        let lam = art[A_DRV + d];
        let nl = clamp(lam * (1.0 - x) - x * ca * aqd[d] + bias, -mx, mx);
        if (nl != lam) { art[A_DRV + d] = nl; dl = nl - lam; }
      }
    } else if (st == 1u) {
      if (do_fric) {
        let lam = art[A_FRIC + d];
        let nl = clamp(lam - F_OMEGA * aqd[d] / hinv, -fr * P.dt, fr * P.dt);
        if (nl != lam) { art[A_FRIC + d] = nl; dl = nl - lam; }
      }
    } else if (st == 2u || st == 3u) {
      if (do_lim) {
        let side = st - 2u;
        if (link_type(l) == JT_DISTANCE) {
          let qs = link_qs(l);
          let p0 = vec3f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u]);
          ${hasPrepAmort ? 'let p = p0 + vec3f(dof_moved(d), dof_moved(d + 1u), dof_moved(d + 2u));' : 'let p = p0;'}
          let dist = length(p);
          let dir = select(vec3f(1.0, 0.0, 0.0), p / dist, dist > 1e-7);
          let has_bound = select((lim.y < 1e5), (lim.x > -1e5), side == 0u);
          if (has_bound) {
            let sg = select(-1.0, 1.0, side == 0u);
            let gap = select(lim.y - dist, dist - lim.x, side == 0u);
            let lam = art[A_LIM + 2u * d + side];
            var rhs = gap / P.dt;
            if (gap < 0.0) { rhs = select(max(P.beta * gap / P.dt, -P.max_depen), 0.0, vpass); }
            let vn = dir.x * aqd[d] + dir.y * aqd[d + 1u] + dir.z * aqd[d + 2u];
            let nl = max(lam - F_OMEGA * (sg * vn + rhs) / hinv, 0.0);
            if (nl != lam) {
              art[A_LIM + 2u * d + side] = nl;
              let dlam = sg * (nl - lam);
              art[lo(l) + L_TAU + 0u] = dir.x * dlam;
              art[lo(l) + L_TAU + 1u] = dir.y * dlam;
              art[lo(l) + L_TAU + 2u] = dir.z * dlam;
              art_apply(a);
            }
          }
        } else {
          let q = art[A_Q + link_qs(l) + r]${hasPrepAmort ? ' + dof_moved(d)' : ''};
          let sg = select(-1.0, 1.0, side == 0u);
          let gap = select(lim.y - q, q - lim.x, side == 0u);
          let lam = art[A_LIM + 2u * d + side];
          var rhs = gap / P.dt;
          if (gap < 0.0) { rhs = select(max(P.beta * gap / P.dt, -P.max_depen), 0.0, vpass); }
          let nl = max(lam - F_OMEGA * (sg * aqd[d] + rhs) / hinv, 0.0);
          if (nl != lam) { art[A_LIM + 2u * d + side] = nl; dl = sg * (nl - lam); }
        }
      }
    } else if (do_vlim) {
      let over = aqd[d] - clamp(aqd[d], -pv.z, pv.z);
      if (over != 0.0) { dl = -over / hinv; }
      if (over != 0.0 || pv.z == 0.0) { art[A_VLG + d] = 2.0; }
    }
    if (dl != 0.0) { art_dof_impulse(a, l, r, dl); }
  }
}
`
        : ''
    }${
      !splitPost && hasPatch
        ? `
// Displacement of world point x under body b's pose increment this substep: the SE(3) logarithm
// evaluated at x (Steel's _pose_motion; zero at a fixed pivot, no chord error when rolling).
fn body_motion(b: i32, x: vec3f) -> vec3f {
  if (b < 0) { return vec3f(0.0); }
  let p0 = poses[P_PREV + u32(b) * 2u].xyz; let q0 = poses[P_PREV + u32(b) * 2u + 1u];
  let p1 = poses[P_BODY + u32(b) * 2u].xyz; let q1 = poses[P_BODY + u32(b) * 2u + 1u];
  var r = qmul(q1, qconj(q0));
  if (r.w < 0.0) { r = -r; }
  let sn = length(r.xyz);
  var ang = 2.0 * r.xyz;
  let tr = p1 - p0;
  var lin = tr;
  if (sn > 1e-6) {
    let half = atan2(sn, r.w); let axis = r.xyz / sn;
    ang = 2.0 * half * axis;
    let sc = half * r.w / sn;
    lin = sc * tr + (1.0 - sc) * dot(axis, tr) * axis;
  }
  return lin + cross(ang, x - 0.5 * (p0 + p1));
}
`
        : ''
    }
// ph (row_schedule): 0 every row, 1 contact rows only, 2 joint-internal rows only.
// Steel's nesterov_momentum (MuJoCo's PGS acceleration), on the contact rows of the colored
// sweep: impulses are extrapolated by beta along the previous sweep's change and each row's
// represented change e = y - lam goes to the velocities through its own response, as a sweep
// update would. rows[o + MO] holds lam at the last extrapolation, rows[o + MO + 1] holds e.
${convOn || hasNest ? 'var<workgroup> wred: array<f32, WG>;\n' : ''}${!C.SG32 && hasNest && hasCables ? 'var<workgroup> wred2: array<f32, WG>;\n' : ''}${hasNest ? 'var<workgroup> wmom: vec2f;  // (k, beta)\n' : ''}${
      convOn
        ? `
// Convergence-epsilon early exit (PR #76): max velocity change across the workgroup.
fn sweep_converged(tid: u32) -> bool {
  if (F_CONV_EPS <= 0.0) { return false; }
  wred[tid] = sweep_max_dv;
  workgroupBarrier();
  for (var off = WG / 2u; off > 0u; off >>= 1u) {
    if (tid < off) { wred[tid] = max(wred[tid], wred[tid + off]); }
    workgroupBarrier();
  }
  if (tid == 0u) { wconv = wred[0]; }
  return workgroupUniformLoad(&wconv) <= F_CONV_EPS;
}
`
        : ''
    }${hookDecls}
${
  hasNest
    ? `
fn momentum_unit(us: u32, row: u32, beta: f32, init: bool, col: u32) {
  let o = row * ROWS;
  let lam = rows[o + 6u];
  if (init) { rows[o + MO] = vec4f(lam.xyz, 0.0); rows[o + MO + 1u] = vec4f(lam.xyz, 0.0); return; }
  var y = lam.xyz + beta * (lam.xyz - rows[o + MO].xyz);
  // Clamp extrapolated normal impulse to >= 0 (Newton _project_contact_impulse): never pull bodies together.
  if (y.x <= 0.0) { y = vec3f(0.0); }
  let e = y - lam.xyz;
  rows[o + MO] = vec4f(lam.xyz, 0.0); rows[o + MO + 1u] = vec4f(y, 0.0);
  if (all(e == vec3f(0.0))) { return; }
  rows[o + 6u] = vec4f(y, lam.w);
  let key = atomicLoad(&sched[S_UKEY + us]);
  let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
  let ma = batch_mult(a, col); let mb = batch_mult(b, col);
  var ta = load_tw(a); var tb = load_tw(b);
  let start_a = ta; let start_b = tb;
  ta[0] += rows[o + 7u].xyz * e.x + rows[o + 11u].xyz * e.y + rows[o + 15u].xyz * e.z;
  ta[1] += rows[o + 8u].xyz * e.x + rows[o + 12u].xyz * e.y + rows[o + 16u].xyz * e.z;
  tb[0] += rows[o + 9u].xyz * e.x + rows[o + 13u].xyz * e.y + rows[o + 17u].xyz * e.z;
  tb[1] += rows[o + 10u].xyz * e.x + rows[o + 14u].xyz * e.y + rows[o + 18u].xyz * e.z;
  let ra = rows[o + 3u].xyz; let rb = rows[o + 4u].xyz;
  var fa = ra; var fb = rb;
${hasExtra ? '  fa = rows[o + PO].xyz; fb = rows[o + PO + 1u].xyz;\n' : ''}  let fn_ = rows[o].xyz * e.x; let ft = rows[o + 1u].xyz * e.y + rows[o + 2u].xyz * e.z;
  add_imp_s(a, ma, -fn_ - ft, -cross(ra, fn_) - cross(fa, ft));
  add_imp_s(b, mb, fn_ + ft, cross(rb, fn_) + cross(fb, ft));
  if (a >= 0) {
    if (ma > 1u) {
      let inv = 1.0 / f32(ma);
      acc_shared(u32(a), 0u, (ta[0] - start_a[0]) * inv, VEL_Q);
      acc_shared(u32(a), 3u, (ta[1] - start_a[1]) * inv, VEL_Q);
    } else {
      tw[u32(a) * 2u] = vec4f(ta[0], 0.0); tw[u32(a) * 2u + 1u] = vec4f(ta[1], 0.0);
    }
  }
  if (b >= 0) {
    if (mb > 1u) {
      let inv = 1.0 / f32(mb);
      acc_shared(u32(b), 0u, (tb[0] - start_b[0]) * inv, VEL_Q);
      acc_shared(u32(b), 3u, (tb[1] - start_b[1]) * inv, VEL_Q);
    } else {
      tw[u32(b) * 2u] = vec4f(tb[0], 0.0); tw[u32(b) * 2u + 1u] = vec4f(tb[1], 0.0);
    }
  }
}
`
    : ''
}

${
  C.NEST && !hasCables
    ? `// One momentum step at the start of a position sweep (Newton propagation_momentum_world):
// dual restart test (gradient + turn) with FISTA t_next = 0.5 * (1 + sqrt(1 + 4 t^2)).
fn momentum_step(tid: u32, ncol: u32, it: u32) {
  let nrows = wcs[NCOL + 1u];
  if (it > 0u) {
    var grad_d = 0.0;
    var turn_d = 0.0;
    for (var u = ${row0}; u < nrows; u += WG) {
      let o = atomicLoad(&sched[S_PORD + u]) * ROWS;
      let x = rows[o + 6u].xyz;
      let xp = rows[o + MO].xyz;
      let yp = rows[o + MO + 1u].xyz;
      let dx = x - xp;
      grad_d += dot(x - yp, dx);
      turn_d += dot(dx, yp - xp);
    }
    wred[tid] = grad_d;
    workgroupBarrier();
    var total_grad = 0.0;
    if (tid == 0u) { for (var i = 0u; i < WG; i++) { total_grad += wred[i]; } }
    workgroupBarrier();
    wred[tid] = turn_d;
    workgroupBarrier();
    if (tid == 0u) {
      var total_turn = 0.0;
      for (var i = 0u; i < WG; i++) { total_turn += wred[i]; }
      if (total_grad < 0.0 || total_turn < 0.0 || it == FSTART) {
        wmom = vec2f(1.0, 0.0);
      } else {
        let tk = wmom.x;
        let tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
        wmom = vec2f(tn, (tk - 1.0) / tn);
      }
    }
  } else if (tid == 0u) { wmom = vec2f(1.0, 0.0); }
  let beta = workgroupUniformLoad(&wmom).y;
  let exact_c = workgroupUniformLoad(&wexact);
  let nsh_c = workgroupUniformLoad(&wsh);
  for (var c = 0u; c < NCOL; c++) {
    if (c >= ncol) { break; }
    for (var u = wcs[c] + tid; u < wcs[c + 1u]; u += WG) { let row = atomicLoad(&sched[S_PORD + u]); momentum_unit(atomicLoad(&sched[S_RUNIT + row]), row, beta, it == 0u, c); }
    workgroupBarrier();
    if (c >= exact_c && nsh_c > 0u) { storageBarrier(); fold_shared(tid, nsh_c); }
  }
  if (tid == 0u) {
    for (var u = wcs[NCOL]; u < wcs[NCOL + 1u]; u++) { let row = atomicLoad(&sched[S_PORD + u]); momentum_unit(atomicLoad(&sched[S_RUNIT + row]), row, beta, it == 0u, NCOL); }
  }
  workgroupBarrier();
${
  hasArt
    ? artPar
      ? `  if (workgroupUniformLoad(&wLpOk) != 0u) { art_contact_impulses_wg(tid); if (${when('own_art(tid)')}tid < NA) { art_propagate(tid, true, false); } } else if (${when('own_art(tid)')}tid < NA) { art_contact_impulses(tid); art_propagate(tid, true, false); }`
      : `  if (${when('own_art(tid)')}tid < NA) { art_contact_impulses(tid); art_propagate(tid, true, false); }`
    : ''
}
  workgroupBarrier();
}
`
    : ''
}${
      C.NEST && hasCables
        ? `// Post-sweep cable momentum (Newton solver_steel.py:18227): joins sweep's pending imp so ONE solve_cables installs both.
fn momentum_init_cables(tid: u32) {
  let nrows = wcs[NCOL + 1u];
  if (tid == 0u) { wmom = vec2f(1.0, 0.0); }
  for (var u = ${row0}; u < nrows; u += WG) {
    let o = u32(rows[MAXC * ROWS + 2u * u].x) * ROWS;
    let lam = rows[o + 6u].xyz;
    rows[o + MO] = vec4f(lam, 0.0);
    rows[o + MO + 1u] = vec4f(lam, 0.0);
  }
  for (var k = tid; k < NB * 12u; k += WG) { ${only('own_body(k / 12u)')}atomicStore(&sched[S_SHACC + k], 0u); }
  storageBarrier(); workgroupBarrier();
}

fn momentum_post_cables(tid: u32, ncol: u32, it: u32) {
  let nrows = wcs[NCOL + 1u];
  var grad_d = 0.0;
  var turn_d = 0.0;
  for (var u = ${row0}; u < nrows; u += WG) {
    let o = u32(rows[MAXC * ROWS + 2u * u].x) * ROWS;
    let x = rows[o + 6u].xyz;
    let xp = rows[o + MO].xyz;
    let yp = rows[o + MO + 1u].xyz;
    let dx = x - xp;
    grad_d += dot(x - yp, dx);
    turn_d += dot(dx, yp - xp);
  }
${
  C.SG32
    ? `  let sg_g = subgroupAdd(grad_d);
  let sg_t = subgroupAdd(turn_d);
  if ((tid & 31u) == 0u) {
    wred[tid >> 5u] = sg_g;
    wred[8u + (tid >> 5u)] = sg_t;
  }
  workgroupBarrier();
  if (tid == 0u) {
    var total_grad = 0.0;
    var total_turn = 0.0;
    for (var i = 0u; i < 8u; i++) { total_grad += wred[i]; total_turn += wred[8u + i]; }
    if (total_grad < 0.0 || total_turn < 0.0 || it + 1u == FSTART) {
      wmom = vec2f(1.0, 0.0);
    } else {
      let tk = wmom.x;
      let tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
      wmom = vec2f(tn, (tk - 1.0) / tn);
    }
  }`
    : `  wred[tid] = grad_d;
  wred2[tid] = turn_d;
  workgroupBarrier();
  for (var stride = WG >> 1u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      wred[tid] += wred[tid + stride];
      wred2[tid] += wred2[tid + stride];
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let total_grad = wred[0];
    let total_turn = wred2[0];
    if (total_grad < 0.0 || total_turn < 0.0 || it + 1u == FSTART) {
      wmom = vec2f(1.0, 0.0);
    } else {
      let tk = wmom.x;
      let tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
      wmom = vec2f(tn, (tk - 1.0) / tn);
    }
  }`
}
  let beta = workgroupUniformLoad(&wmom).y;
  if (beta == 0.0) {
    for (var u = ${row0}; u < nrows; u += WG) {
      let o = u32(rows[MAXC * ROWS + 2u * u].x) * ROWS;
      let lam = rows[o + 6u].xyz;
      rows[o + MO] = vec4f(lam, 0.0);
      rows[o + MO + 1u] = vec4f(lam, 0.0);
    }
    workgroupBarrier();
    return;
  }
  let exact_c = workgroupUniformLoad(&wexact);
  let nsh_c = workgroupUniformLoad(&wsh);
  if (nsh_c == 0u) {
    // Pure Jacobi momentum extrapolation across all exact-colored rows in ONE flat pass (0 color barriers!).
    for (var u = ${row0}; u < nrows; u += WG) {
      let sl = rows[MAXC * ROWS + 2u * u];
      let o = u32(sl.x) * ROWS;
      let lam = rows[o + 6u];
      var y = lam.xyz + beta * (lam.xyz - rows[o + MO].xyz);
      if (y.x <= 0.0) { y = vec3f(0.0); }
      let e = y - lam.xyz;
      rows[o + MO] = vec4f(lam.xyz, 0.0);
      rows[o + MO + 1u] = vec4f(y, 0.0);
      if (all(e == vec3f(0.0))) { continue; }
      rows[o + 6u] = vec4f(y, lam.w);
      let a = i32(sl.z);
      let b = i32(sl.w);
      let ra = rows[o + 3u].xyz;
      let rb = rows[o + 4u].xyz;
      var fa = ra;
      var fb = rb;
      if (EXTRA == 1u) { fa = rows[o + PO].xyz; fb = rows[o + PO + 1u].xyz; }
      let fn_ = rows[o].xyz * e.x;
      let ft = rows[o + 1u].xyz * e.y + rows[o + 2u].xyz * e.z;
      if (a >= 0) {
        let dva = rows[o + 7u].xyz * e.x + rows[o + 11u].xyz * e.y + rows[o + 15u].xyz * e.z;
        let dwa = rows[o + 8u].xyz * e.x + rows[o + 12u].xyz * e.y + rows[o + 16u].xyz * e.z;
        acc_shared(u32(a), 0u, dva, 1.0e-6);
        acc_shared(u32(a), 3u, dwa, 1.0e-6);
        let ka = body_kind(a);
        if (ka == 2u || ka == 4u) {
          let ma_q = max(1.0 / max(body_inv_mass(a), 1e-12), 0.1) * 1.0e-7;
          acc_shared(u32(a), 6u, -fn_ - ft, ma_q);
          acc_shared(u32(a), 9u, -cross(ra, fn_) - cross(fa, ft), ma_q * max(body_radius(a), 0.05));
        }
      }
      if (b >= 0) {
        let dvb = rows[o + 9u].xyz * e.x + rows[o + 13u].xyz * e.y + rows[o + 17u].xyz * e.z;
        let dwb = rows[o + 10u].xyz * e.x + rows[o + 14u].xyz * e.y + rows[o + 18u].xyz * e.z;
        acc_shared(u32(b), 0u, dvb, 1.0e-6);
        acc_shared(u32(b), 3u, dwb, 1.0e-6);
        let kb = body_kind(b);
        if (kb == 2u || kb == 4u) {
          let mb_q = max(1.0 / max(body_inv_mass(b), 1e-12), 0.1) * 1.0e-7;
          acc_shared(u32(b), 6u, fn_ + ft, mb_q);
          acc_shared(u32(b), 9u, cross(rb, fn_) + cross(fb, ft), mb_q * max(body_radius(b), 0.05));
        }
      }
    }
    storageBarrier(); workgroupBarrier();
    for (var b = tid; b < NB; b += WG) {
${bins ? '      if (!own_body(b)) { continue; }\n' : ''}      let base = S_SHACC + b * 12u;
      let vx = atomicExchange(&sched[base], 0u);
      let vy = atomicExchange(&sched[base + 1u], 0u);
      let vz = atomicExchange(&sched[base + 2u], 0u);
      let wx = atomicExchange(&sched[base + 3u], 0u);
      let wy = atomicExchange(&sched[base + 4u], 0u);
      let wz = atomicExchange(&sched[base + 5u], 0u);
      if ((vx | vy | vz | wx | wy | wz) != 0u) {
        let dv = vec3f(f32(bitcast<i32>(vx)), f32(bitcast<i32>(vy)), f32(bitcast<i32>(vz))) * 1.0e-6;
        let dw = vec3f(f32(bitcast<i32>(wx)), f32(bitcast<i32>(wy)), f32(bitcast<i32>(wz))) * 1.0e-6;
        tw[b * 2u] += vec4f(dv, 0.0);
        tw[b * 2u + 1u] += vec4f(dw, 0.0);
      }
      let k = body_kind(i32(b));
      if (k == 2u || k == 4u) {
        let fx = atomicExchange(&sched[base + 6u], 0u);
        let fy = atomicExchange(&sched[base + 7u], 0u);
        let fz = atomicExchange(&sched[base + 8u], 0u);
        let tx = atomicExchange(&sched[base + 9u], 0u);
        let ty = atomicExchange(&sched[base + 10u], 0u);
        let tz = atomicExchange(&sched[base + 11u], 0u);
        if ((fx | fy | fz | tx | ty | tz) != 0u) {
          let qf = max(1.0 / max(body_inv_mass(i32(b)), 1e-12), 0.1) * 1.0e-7;
          let qt = qf * max(body_radius(i32(b)), 0.05);
          imp[b * 2u] += vec4f(vec3f(f32(bitcast<i32>(fx)), f32(bitcast<i32>(fy)), f32(bitcast<i32>(fz))) * qf, 0.0);
          imp[b * 2u + 1u] += vec4f(vec3f(f32(bitcast<i32>(tx)), f32(bitcast<i32>(ty)), f32(bitcast<i32>(tz))) * qt, 0.0);
        }
      }
    }
    storageBarrier(); workgroupBarrier();
    return;
  }
  for (var c = 0u; c < NCOL; c++) {
    if (c >= ncol) { break; }
    for (var u = wcs[c] + tid; u < wcs[c + 1u]; u += WG) { let row = atomicLoad(&sched[S_PORD + u]); momentum_unit(atomicLoad(&sched[S_RUNIT + row]), row, beta, false, c); }
    workgroupBarrier();
    if (c >= exact_c && nsh_c > 0u) { storageBarrier(); fold_shared(tid, nsh_c); }
  }
  if (tid == 0u) {
    for (var u = wcs[NCOL]; u < wcs[NCOL + 1u]; u++) { let row = atomicLoad(&sched[S_PORD + u]); momentum_unit(atomicLoad(&sched[S_RUNIT + row]), row, beta, false, NCOL); }
  }
  workgroupBarrier();
}
`
        : ''
    }

fn sweep(tid: u32, mode: u32, ncol0: u32, it: u32, ph: u32) {
  let ncol = select(ncol0, 0u, ph == 2u);
  // Steel's interleaved schedule: internal rows, dense rows, contacts, then velocity limits.
${hasArt ? `  if (${when('own_art(tid)')}tid < NA && ph != 1u) { art_propagate(tid, false, true); }\n` : ''}${hasPatch ? '  if (mode == 1u) { sum_unit_loads(tid, workgroupUniformLoad(&wn).x); storageBarrier(); }\n' : ''}${artPar ? '  storageBarrier();\n' : ''}${hasArt || hasPatch ? '  workgroupBarrier();\n' : ''}${hasDense ? '  dense_phase(tid, 1u, it, ph);\n' : ''}${directClosure ? '  if (ph != 1u) { solve_direct_closures(tid, it); workgroupBarrier(); }\n' : ''}  let exact_c = workgroupUniformLoad(&wexact);
  let nsh_c = workgroupUniformLoad(&wsh);
  let ng_ex = select(workgroupUniformLoad(&wng_ex), 0u, ph == 2u);
  let ng = select(workgroupUniformLoad(&wng), 0u, ph == 2u);
  for (var g = 0u; g < ng; g++) {
    let batched = g >= ng_ex;
    let u0 = wgu0[g];
    let raw1 = wgu1[g];
    let serial = !batched && ((raw1 & 0x80000000u) != 0u);
    let u1 = raw1 & 0x7fffffffu;
    let col = select(0u, exact_c + (g - ng_ex), batched);
    let u_start = select(u0 + tid, u0, serial);
    let u_step = select(WG, 1u, serial);
    if (!serial || tid == 0u) {
      for (var u = u_start; u < u1; u += u_step) { solve_slot(u, mode, it, col, batched); }
    }
    workgroupBarrier();
    if (batched) {
      if (nsh_c > 0u) { storageBarrier(); fold_shared(tid, nsh_c); }
${
  hasTors
    ? `      if (mode == 1u) {
        if (tid == 0u) {
          for (var u = u0; u < u1; u++) {
            let sl = rows[MAXC * ROWS + 2u * u]; let sr = rows[MAXC * ROWS + 2u * u + 1u];
            let a = i32(sl.z); let b = i32(sl.w);
            var ta = load_tw(a); var tb = load_tw(b);
${convOn ? '            let start_a = ta; let start_b = tb;\n' : ''}            solve_torsion_apply(u32(sl.y), u32(sl.x), a, b, u32(sr.x), u32(sr.y), it, &ta, &tb);
            if (a >= 0) {
${convOn ? '              record_dv(ta[0] - start_a[0]); record_dv(ta[1] - start_a[1]);\n' : ''}              tw[u32(a) * 2u] = vec4f(ta[0], 0.0); tw[u32(a) * 2u + 1u] = vec4f(ta[1], 0.0);
            }
            if (b >= 0) {
${convOn ? '              record_dv(tb[0] - start_b[0]); record_dv(tb[1] - start_b[1]);\n' : ''}              tw[u32(b) * 2u] = vec4f(tb[0], 0.0); tw[u32(b) * 2u + 1u] = vec4f(tb[1], 0.0);
            }
          }
        }
        storageBarrier(); workgroupBarrier();
      }
`
    : ''
}    }
  }
${hasCables ? `  if (ph != 2u) {\n    let prop_cab = (mode == 0u) || (ROD_PROP_INT <= 1u) || (((it + 1u) % ROD_PROP_INT) == 0u) || (it + 1u >= P.iterations);\n${hasNest ? '    if (mode == 1u && prop_cab && (it + 1u < P.iterations)) { momentum_post_cables(tid, ncol, it); }\n' : ''}    if (${bins ? 'workgroupUniformLoad(&wbusy) == 2u && ' : ''}prop_cab) { solve_cables(tid, it); workgroupBarrier(); ${C.ROD_REACTION ? 'storageBarrier(); if (tid == 0u) { rod_s_react(); } workgroupBarrier(); storageBarrier();' : ''} }\n  }\n` : ''}${
      hasArt
        ? artPar
          ? `  if (workgroupUniformLoad(&wLpOk) != 0u) { art_contact_impulses_wg(tid); if (${when('own_art(tid)')}tid < NA && ph != 1u) { art_propagate(tid, true, false); } } else if (${when('own_art(tid)')}tid < NA) { art_contact_impulses(tid); if (ph != 1u) { art_propagate(tid, true, false); } }\n  workgroupBarrier();\n`
          : `  if (${when('own_art(tid)')}tid < NA) { art_contact_impulses(tid); if (ph != 1u) { art_propagate(tid, true, false); } }\n  workgroupBarrier();\n`
        : ''
    }${
      hasVlimFree
        ? `  // Free-body velocity limits (Steel's rigid velocity-limit rows): a per-axis box on v and w,
  // pushed back through the body response, stateless.
  for (var b = tid; b < NB; b += WG) {
    if (${bins ? '!own_body(b) || ' : ''}body_kind(i32(b)) != 1u || (body_flags(i32(b)) & 1u) != 0u) { continue; }
    let lim = body_limits(i32(b));
    let g = A_VLG + ND + b * 6u;
    if (lim.y > 0.0) {
      let v0 = tw[b * 2u].xyz;
      var v = v0;
      for (var k = 0u; k < 3u; k++) {
        if (art[g + k] > 0.5) {
          let vc = clamp(v[k], -lim.y, lim.y);
          if (vc != v[k]) { v[k] = vc; art[g + k] = 2.0; }
        }
      }
${convOn ? '      record_dv(v - v0);\n' : ''}      tw[b * 2u] = vec4f(v, 0.0);
    }
    if (lim.z > 0.0) {
      let w0 = tw[b * 2u + 1u].xyz;
      var w = w0;
      for (var k = 0u; k < 3u; k++) {
        let over = w[k] - clamp(w[k], -lim.z, lim.z);
        if (over == 0.0 || art[g + 3u + k] < 0.5) { continue; }
        art[g + 3u + k] = 2.0;
        var e = vec3f(0.0); e[k] = 1.0;
        let R = qmat(poses[P_BODY + b * 2u + 1u]);
        let iw = R * (body_inv_inertia(i32(b)) * (transpose(R) * e));
        w -= iw * (over / iw[k]);
      }
${convOn ? '      record_dv(w - w0);\n' : ''}      tw[b * 2u + 1u] = vec4f(w, 0.0);
    }
  }
  workgroupBarrier();
`
        : ''
    }}

${
  !splitPost
    ? `// Warm-start value of row i: normal impulse, then the tangent impulse as a world vector.
fn warm_row_value(i: u32, nc: u32) -> vec4f {
${
  hasDense
    ? `  if (i < nc) {
    let o = i * ROWS;
    let lam = rows[o + 6u];
    return vec4f(lam.x, rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z);
  }
  let o = A_DENSE + (i - nc) * DPS;
  return vec4f(art[o + 9u], ld3(o + 12u) * art[o + 10u] + ld3(o + 15u) * art[o + 11u]);`
    : `  let o = i * ROWS;
  let lam = rows[o + 6u];
  return vec4f(lam.x, rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z);`
}
}
${WARM_TABLE}// Order of the rows sharing a key: by the normal impulse's bits (non-negative floats order as u32), + 1.
fn warm_row_rank(i: u32, nc: u32) -> u32 { return min(bitcast<u32>(max(warm_row_value(i, nc).x, 0.0)), 0xfffffffeu) + 1u; }
// Warm-start key of row i: contact rows first, then dense rows (0xffffffff for a row that stores none).
fn warm_row_key(i: u32, nc: u32) -> u32 {
${
  hasDense
    ? `  if (i < nc) { let o = i * ROWS; return u32(rows[o + 3u].w) | (u32(rows[o + 4u].w) << 16u); }
  let o = A_DENSE + (i - nc) * DPS;
  if (art[o + 21u] > 0.5) { return 0xffffffffu; }
  return u32(art[o + 1u]) | (u32(art[o + 2u]) << 16u);`
    : `  let o = i * ROWS; return u32(rows[o + 3u].w) | (u32(rows[o + 4u].w) << 16u);`
}
}
`
    : ''
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32${bins ? ', @builtin(workgroup_id) wid: vec3u' : ''}) {
${bins ? '  gbin = wid.x;\n  if (tid == 0u) { wbusy = atomicLoad(&sched[S_BMETA + gbin * 2u + 1u]); }\n  if (workgroupUniformLoad(&wbusy) == 0u) { return; }\n' : ''}  if (tid == 0u) {
    wn = vec2u(atomicLoad(&sched[S_META]), min(atomicLoad(&sched[${bins ? 'S_BMETA + gbin * 2u' : 'S_META + 1u'}]), NCOL));
    wexact = atomicLoad(&sched[S_META + 4u]);
    wsh = atomicLoad(&sched[S_META + 7u]);
${hasDense ? '    wnd = min(atomicLoad(&sched[S_META + 3u]), MAXDENSE);\n' : ''}${dirSramCache && directClosure && !hooks.directClosureWGSL ? '    wDirCachedBlk = 0xffffffffu;\n' : ''}  }
  for (var i = tid; i < NCOL + 2u; i += WG) { wcs[i] = atomicLoad(&sched[${bins ? 'S_BCSTART + gbin * (NCOL + 2u)' : 'S_CSTART'} + i]); }
${
  hasArt
    ? `${hasPrepAmort ? `  let prep_frozen_a = (P.amort.x & 16u) != 0u;\n  for (var i = tid; i < ND; i += WG) { ${only('own_dof(i)')}aqd[i] = select(art[A_QDH + i], art[A_QD + i], prep_frozen_a); }\n` : '  for (var i = tid; i < ND; i += WG) { aqd[i] = art[A_QDH + i]; }\n'}${
        hasSleep
          ? `  // The load is striped by DOF, the sleep mask by articulation.
  // Finish every lane's predicted velocity write before zeroing any
  // sleeping DOFs, including those loaded by a different subgroup.
  workgroupBarrier();
  for (var a = tid; a < NA; a += WG) {
    if (!node_asleep(i32(NB + a))) { continue; }
    let ai = art_info(a);
    for (var d = ai.z; d < ai.z + ai.w; d++) { aqd[d] = 0.0; }
  }
`
          : ''
      }`
    : ''
}${
      hasPrepAmort
        ? `  let prep_frozen = (P.amort.x & 16u) != 0u;
  if (prep_frozen) {
    workgroupBarrier();  // aqd is filled by every thread and read below
    for (var b = tid; b < NB; b += WG) {
      if (${when('sees_body(b)')}body_kind(i32(b)) == 1u) {
        tw[b * 2u] = vel[b * 2u];
        tw[b * 2u + 1u] = vel[b * 2u + 1u];
      }
    }
${
  hasArt
    ? artPar
      ? `    art_par_init(tid);
    if (workgroupUniformLoad(&wLpOk) != 0u) { art_twists_wg(tid); } else if (${when('own_art(tid)')}tid < NA) { art_twists(tid); }
`
      : `    if (${when('own_art(tid)')}tid < NA) { art_twists(tid); }
`
    : ''
}    storageBarrier(); workgroupBarrier();
    // Advance every gap by the motion the positions will integrate (the position-pass velocity), before the next load.
    let nc_adv = min(atomicLoad(&sched[S_USTART + wn.x]), MAXC);
    for (var idx = tid; idx < nc_adv; idx += WG) {
${bins ? '      if (!own_unit(atomicLoad(&sched[S_RUNIT + idx]))) { continue; }\n' : ''}      let o = idx * ROWS;
      if (rows[o].w <= 0.0) { continue; }
      let n = rows[o].xyz;
      let ra = rows[o + 3u].xyz; let rb = rows[o + 4u].xyz;
      let ukey = atomicLoad(&sched[S_UKEY + atomicLoad(&sched[S_RUNIT + idx])]);
      let a = i32(ukey & 0xffffu) - 1; let b = i32(ukey >> 16u) - 1;
      let ma = ${hasVpass ? 'snap_tw(a)' : 'load_tw(a)'}; let mb = ${hasVpass ? 'snap_tw(b)' : 'load_tw(b)'};
      // A row that bounced (1e30) leaves the surface from a closed gap.
      let from_phi = select(rows[o + 6u].w, 0.0, rows[o + 6u].w >= 1e29);
      var phi = from_phi + P.dt * dot(n, (mb[0] + cross(mb[1], rb)) - (ma[0] + cross(ma[1], ra)));
      var bias = select(max(rows[o + 9u].w * phi / P.dt, -depen_cap(a, b)), F_SPEC * phi / P.dt, phi > 0.0);
      var w = select(rows[o + 8u].w, 1.0, phi > 0.0);
      let e = rows[o + 7u].w;
      if (e > 0.0) {
        let ta = load_tw(a); let tb = load_tw(b);
        let vn = dot(n, (tb[0] + cross(tb[1], rb)) - (ta[0] + cross(ta[1], ra)));
        if (restitution_fires(e, phi, vn)) { bias = e * vn; w = 1.0; phi = 1e30; }
      }
      rows[o + 6u].w = phi; rows[o + 1u].w = bias; rows[o + 5u].w = w;
${
  hasPatch
    ? `      if (rows[o + PO].w == 2.0) {
        let fra = rows[o + PO].xyz; let frb = rows[o + PO + 1u].xyz;
        let moved = P.dt * ((mb[0] + cross(mb[1], frb)) - (ma[0] + cross(ma[1], fra)));
        rows[o + 11u].w += dot(rows[o + 1u].xyz, moved); rows[o + 12u].w += dot(rows[o + 2u].xyz, moved);
      }
`
    : ''
}    }
${
  hasDense
    ? `    let nd_adv = min(atomicLoad(&sched[S_META + 3u]), MAXDENSE);
    for (var i = tid; i < nd_adv; i += WG) {
      let o = A_DENSE + i * DPS;
${bins ? '      if (!own_art(u32(art[o]))) { continue; }\n' : ''}      let ai = art_info(u32(art[o]));
      let nb = u32(art[o + 21u]);
      if (nb > 0u) {
        // Bilateral rows: the error moves by dt * J v, so its bias moves by beta * J v.
        // Compliant (damped) rows hold no position error.
        if (art[o + 1u] > 0.0) { continue; }
        for (var r = 0u; r < nb; r++) {
          var jv = 0.0;
          for (var k = 0u; k < ai.w; k++) { jv += art[o + DHDR + r * NDA + k] * ${hasVpass ? 'art[A_SNAP + NB * 8u + ai.z + k]' : 'aqd[ai.z + k]'}; }
          art[select(o + 21u + r, o + 4u, r == 0u)] += P.beta * jv;
        }
        continue;
      }
      var jm = 0.0; var vn = 0.0;
      for (var k = 0u; k < ai.w; k++) {
        jm += art[o + DHDR + k] * ${hasVpass ? 'art[A_SNAP + NB * 8u + ai.z + k]' : 'aqd[ai.z + k]'};
        vn += art[o + DHDR + k] * aqd[ai.z + k];
      }
      var phi = select(art[o + 22u], 0.0, art[o + 22u] >= 1e29) + P.dt * jm;
      var bias = select(max(art[o + 27u] * phi / P.dt, -art[o + 28u]), F_SPEC * phi / P.dt, phi > 0.0);
      var w = select(art[o + 26u], 1.0, phi > 0.0);
      if (restitution_fires(art[o + 25u], phi, vn)) { bias = art[o + 25u] * vn; w = 1.0; phi = 1e30; }
      art[o + 22u] = phi; art[o + 4u] = bias; art[o + 24u] = w;
    }
`
    : ''
}    storageBarrier(); workgroupBarrier();
  }
`
        : ''
    }  for (var b = tid; b < NB; b += WG) {
${bins ? '    if (!sees_body(b)) { continue; }\n' : ''}    let kind = body_kind(i32(b));
${hasImp ? '    imp[b * 2u] = vec4f(0.0); imp[b * 2u + 1u] = vec4f(0.0);\n' : ''}${
      hasFree
        ? `    if (kind == 1u) {
      // Kinematic bodies keep their prescribed twist; gravity skips them and disable_gravity bodies.
      let fl = body_flags(i32(b));
      if ((fl & 8u) != 0u) {
        tw[b * 2u] = vec4f(0.0);
        tw[b * 2u + 1u] = vec4f(0.0);
        continue;
      }
      var v = vel[b * 2u].xyz + select(P.gravity.xyz * P.dt, vec3f(0.0), node_asleep(i32(b)) || fl != 0u);
      var w = vel[b * 2u + 1u].xyz;
      // Applied wrench (State.body_f): force and torque at the COM, world frame.
      let bfo = A_BF + b * 8u;
      if ((fl & 1u) == 0u && (any(ld3(bfo) != vec3f(0.0)) || any(ld3(bfo + 4u) != vec3f(0.0)))) {
        let R = qmat(poses[P_BODY + b * 2u + 1u]);
        v += ld3(bfo) * body_inv_mass(i32(b)) * P.dt;
        w += R * (body_inv_inertia(i32(b)) * (transpose(R) * ld3(bfo + 4u))) * P.dt;
      }
      let I = body_inertia(i32(b));
      let iso = I[0][0] == I[1][1] && I[1][1] == I[2][2] && I[0][1] == 0.0 && I[0][2] == 0.0 && I[1][2] == 0.0;
      if ((fl & 1u) == 0u && !iso && any(w != vec3f(0.0))) {
        let R = qmat(poses[P_BODY + b * 2u + 1u]);
        w = R * gyroscopic_velocity(I, transpose(R) * w, P.dt);
      }
      if (P.pick_target.w > 0.5 && u32(P.pick_local.w) == b) {
        let pw = pick_impulse(b, v, w);
        v = pw[0]; w = pw[1];
      }
      tw[b * 2u] = vec4f(v, 0.0);
      tw[b * 2u + 1u] = vec4f(w, 0.0);
    }${hasCables ? ' else ' : '\n'}`
        : hasCables
          ? '    '
          : ''
    }${
      hasCables
        ? `if (kind == 4u) {
      let slp = node_asleep(body_node(i32(b)));
      let v = select(vel[b * 2u].xyz, vec3f(0.0), slp);
      let w = select(vel[b * 2u + 1u].xyz, vec3f(0.0), slp);
      tw[b * 2u] = vec4f(v, 0.0);
      tw[b * 2u + 1u] = vec4f(w, 0.0);
      if (P.pick_target.w > 0.5 && u32(P.pick_local.w) == b) {
        let pw = pick_impulse(b, v, w);
        let m = body_mass(i32(b));
        imp[b * 2u] += vec4f((pw[0] - v) * m, 0.0);
      }
    }
`
        : ''
    }  }
${
  hasArt
    ? `  for (var i = tid; i < 2u * ND; i += WG) { ${only('own_dof(i / 2u)')}art[A_LIM + i] = 0.0; }
  for (var i = tid; i < ND; i += WG) { ${only('own_dof(i)')}art[A_FRIC + i] = 0.0; if (DRIVE_ROWS == 1u) { art[A_DRV + i] = 0.0; } }
`
    : ''
}  // Slot table: each scheduled row with its unit and bodies, one load per row in the sweeps.
  let nslot = min(atomicLoad(&sched[${bins ? 'S_BCSTART + gbin * (NCOL + 2u)' : 'S_CSTART'} + NCOL + 1u]), MAXC);
  for (var u = ${bins ? 'atomicLoad(&sched[S_BCSTART + gbin * (NCOL + 2u)]) + ' : ''}tid; u < nslot; u += WG) {
    let row = atomicLoad(&sched[S_PORD + u]); let us = atomicLoad(&sched[S_RUNIT + row]);
    let key = atomicLoad(&sched[S_UKEY + us]);
    let s0 = atomicLoad(&sched[S_USTART + us]);
    rows[MAXC * ROWS + 2u * u] = vec4f(f32(row), f32(us), f32(i32(key & 0xffffu) - 1), f32(i32(key >> 16u) - 1));
    rows[MAXC * ROWS + 2u * u + 1u] = vec4f(f32(s0), f32(s0 + atomicLoad(&sched[S_USIZE + us])), 0.0, 0.0);
  }
  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    // Pre-compact exact colors (coalescing consecutive singleton runs) + overflow into wgu0/wgu1/wng
    // once per substep so sweep() uses a 100% workgroup-uniform loop with a single solve_slot call site.
    var ng = 0u;
    var c = 0u;
    let ex_m = min(wexact, wn.y);
    while (c < ex_m) {
      let u0 = wcs[c];
      if (wcs[c + 1u] - u0 <= 1u) {
        var c_end = c + 1u;
        while (c_end < ex_m && wcs[c_end + 1u] - wcs[c_end] <= 1u) { c_end++; }
        let u1 = wcs[c_end];
        if (u1 > u0) {
          wgu0[ng] = u0;
          wgu1[ng] = u1 | 0x80000000u;
          ng++;
        }
        c = c_end;
      } else {
        wgu0[ng] = u0;
        wgu1[ng] = wcs[c + 1u];
        ng++;
        c++;
      }
    }
    if (wcs[NCOL] < wcs[NCOL + 1u]) {
      wgu0[ng] = wcs[NCOL];
      wgu1[ng] = wcs[NCOL + 1u] | 0x80000000u;
      ng++;
    }
    wng_ex = ng;
    for (var bc = wexact; bc < wn.y; bc++) {
      wgu0[ng] = wcs[bc];
      wgu1[ng] = wcs[bc + 1u];
      ng++;
    }
    wng = ng;
  }
  workgroupBarrier();
${
  hasArt
    ? artPar
      ? `  art_par_init(tid);
  if (workgroupUniformLoad(&wLpOk) != 0u) { art_twists_wg(tid); } else if (${when('own_art(tid)')}tid < NA) { art_twists(tid); }\n  workgroupBarrier();\n`
      : `  if (${when('own_art(tid)')}tid < NA) { art_twists(tid); }\n  workgroupBarrier();\n`
    : ''
}${hasDense ? '  dense_phase(tid, 0u, 0u, 0u);\n' : ''}  let ws = workgroupUniformLoad(&wn);
${convOn ? '  var pos_sweeps = 0u;\n' : ''}${
      !hasCti && !hasVpass
        ? `  // Single sweep() call site (warm start sw == 0, then P.iterations position sweeps) to prevent compiler inlining blowup.
  let total_sw = 1u + P.iterations;
  for (var sw = 0u; sw < total_sw; sw++) {
    let mode = select(1u, 0u, sw == 0u);
    let it = select(sw - 1u, 0u, sw == 0u);
${convOn ? '    if (mode == 1u) { sweep_max_dv = 0.0; pos_sweeps = it + 1u; }\n' : ''}${!hasCables && hasNest ? '    if (mode == 1u) { momentum_step(tid, ws.y, it); }\n' : ''}    sweep(tid, mode, ws.y, it, 0u);
${hasCables && hasNest ? '    if (sw == 0u) { momentum_init_cables(tid); }\n' : ''}${convOn ? '    if (mode == 1u && it >= FSTART && sweep_converged(tid)) { break; }\n' : ''}  }
${pinchBlocks ? '  solve_pinch_blocks(tid, P.iterations);\n  workgroupBarrier();\n' : ''}`
        : `  // Unified multi-phase loop with a single sweep() call site (warm start + position [+ internal] [+ velocity]).
  let nphases = ${1 + (hasCti ? 1 : 0) + (hasVpass ? 1 : 0)}u;
  for (var ph_i = 0u; ph_i < nphases; ph_i++) {
${
  hasVpass
    ? `    if (ph_i == ${1 + (hasCti ? 1 : 0)}u) {
${pinchBlocks ? '      solve_pinch_blocks(tid, P.iterations);\n      workgroupBarrier();\n' : ''}      for (var b = tid; b < NB; b += WG) {
${bins ? '        if (!moves_body(b)) { continue; }\n' : ''}        st3(A_SNAP + b * 8u, tw[b * 2u].xyz); st3(A_SNAP + b * 8u + 4u, tw[b * 2u + 1u].xyz);
      }
${hasArt ? `      for (var i = tid; i < ND; i += WG) { ${only('own_dof(i)')}art[A_SNAP + NB * 8u + i] = aqd[i]; }\n` : ''}      for (var us = tid; us < ws.x; us += WG) {
${bins ? '        if (!own_unit(us)) { continue; }\n' : ''}        let key = atomicLoad(&sched[S_UKEY + us]);
        let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
        let ta = load_tw(a); let tb = load_tw(b);
        let s0 = atomicLoad(&sched[S_USTART + us]);
        for (var i = s0; i < s0 + atomicLoad(&sched[S_USIZE + us]); i++) {
          let o = i * ROWS;
          let phi = rows[o + 6u].w;
          if (phi >= 1e29) { continue; }
          let n = rows[o].xyz;
          let jv = dot(n, (tb[0] + cross(tb[1], rows[o + 4u].xyz)) - (ta[0] + cross(ta[1], rows[o + 3u].xyz)));
          rows[o + 1u].w = select(0.0, phi / P.dt, phi > 0.0 && phi + P.dt * jv > 1e-6);
        }
      }
${
  hasDense
    ? `      let nd = min(atomicLoad(&sched[S_META + 3u]), MAXDENSE);
      for (var i = tid; i < nd; i += WG) {
        let o = A_DENSE + i * DPS;
        if (${bins ? '!own_art(u32(art[o])) || ' : ''}art[o + 21u] > 0.5 || art[o + 22u] >= 1e29) { continue; }
        let ai = art_info(u32(art[o]));
        var jv = 0.0;
        for (var k = 0u; k < ai.w; k++) { jv += art[o + DHDR + k] * aqd[ai.z + k]; }
        let phi = art[o + 22u];
        art[o + 4u] = select(0.0, phi / P.dt, phi > 0.0 && phi + P.dt * jv > 1e-6);
      }
`
    : ''
}      storageBarrier(); workgroupBarrier();
      vpass = true;
    }
`
    : ''
}    let is_pos = ph_i == 0u;
    let nsw = select(${hasVpass ? (hasCti ? 'select(P.iterations, VELITERS, ph_i == 2u)' : 'VELITERS') : 'P.iterations'}, 1u + P.iterations, is_pos);
    for (var sw = 0u; sw < nsw; sw++) {
      let mode = select(1u, 0u, is_pos && sw == 0u);
      let it = select(${hasVpass ? (hasCti ? 'select(sw, P.iterations + sw, ph_i == 2u)' : 'P.iterations + sw') : 'sw'}, select(sw - 1u, 0u, sw == 0u), is_pos);
      let ph = select(${hasCti ? 'select(0u, 2u, ph_i == 1u)' : '0u'}, select(${hasCti ? '1u' : '0u'}, 0u, sw == 0u), is_pos);
${convOn ? '      if (mode == 1u) { sweep_max_dv = 0.0; if (is_pos) { pos_sweeps = it + 1u; } }\n' : ''}${!hasCables && hasNest ? '      if (is_pos && mode == 1u) { momentum_step(tid, ws.y, it); }\n' : ''}      sweep(tid, mode, ws.y, it, ph);
${hasCables && hasNest ? '      if (is_pos && sw == 0u) { momentum_init_cables(tid); }\n' : ''}${convOn ? '      if (mode == 1u && (!is_pos || it >= FSTART) && sweep_converged(tid)) { break; }\n' : ''}    }
  }
${hasVpass ? '  vpass = false;\n' : pinchBlocks ? '  solve_pinch_blocks(tid, P.iterations);\n  workgroupBarrier();\n' : ''}`
    }${
      splitPost
        ? `  // Hand off solved velocities & generalized qd to parallel-compiled solvePost stage
  // (also publish articulated link twists to vel[] for rod anchors, velocity-swept AABBs, and tape).
  for (var b = tid; b < NB; b += WG) {
${bins ? '    if (!moves_body(b)) { continue; }\n' : ''}    let kind = body_kind(i32(b));
    if (kind == 1u || kind == 2u) {
      vel[b * 2u] = tw[b * 2u];
      vel[b * 2u + 1u] = tw[b * 2u + 1u];
    }
${hasPatch && !hasVpass ? '    st3(A_SNAP + b * 8u, tw[b * 2u].xyz); st3(A_SNAP + b * 8u + 4u, tw[b * 2u + 1u].xyz);\n' : ''}  }
${hasArt ? `  for (var i = tid; i < ND; i += WG) { ${only('own_dof(i)')}art[A_QD + i] = aqd[i]; }\n` : ''}${
            hasPrepAmort
              ? `  let prep_first_acc = (P.amort.x == 0u) || ((P.amort.x & 4u) != 0u);
  let block_len_acc = max(P.amort.y, 1u);
  if (block_len_acc > 1u) {
    let inv_k = 1.0 / f32(block_len_acc);
    for (var b = tid; b < NB; b += WG) {
${bins ? '      if (!moves_body(b)) { continue; }\n' : ''}      let vo = A_VMEAN + b * 8u;
      ${hasVpass ? 'let sb = snap_tw(i32(b)); let v = sb[0] * inv_k; let w = sb[1] * inv_k;' : 'let v = tw[b * 2u].xyz * inv_k; let w = tw[b * 2u + 1u].xyz * inv_k;'}
      if (prep_first_acc) {
        st3(vo, v); st3(vo + 4u, w);
      } else {
        st3(vo, ld3(vo) + v); st3(vo + 4u, ld3(vo + 4u) + w);
      }
    }
${
  hasArt
    ? `    for (var i = tid; i < ND; i += WG) {
${bins ? '      if (!own_dof(i)) { continue; }\n' : ''}      let qdo = A_VMEAN + NB * 8u + i;
      let term = ${hasVpass ? 'art[A_SNAP + NB * 8u + i]' : 'aqd[i]'} * inv_k;
      art[qdo] = select(art[qdo] + term, term, prep_first_acc);
    }
`
    : ''
}  }
`
              : ''
          }${convOn ? '  if (tid == 0u) { atomicStore(&sched[S_META + 10u], pos_sweeps); }  // solvePost reports it\n' : ''}}
`
        : `  // Store impulses for the next substep's warm start. Rows sharing a key keep the largest normal impulse
  // (a value, not a row position), so the table repeats run to run.
  let nc = atomicLoad(&sched[S_USTART + ws.x]);
  let ndense = ${hasDense ? 'min(atomicLoad(&sched[S_META + 3u]), MAXDENSE)' : '0u'};
  let write_gen = 1u - P.parity;
  let wbase = write_gen * WH;
  let wh_cap = MAXC + MAXDENSE;
  // S_WWIN was cleared with this table in prepare.
  for (var i = tid; i < nc + ndense; i += WG) {
    let key = warm_row_key(i, nc);
    atomicStore(&sched[S_WSLOT + i], NO_SLOT);
    if (key == 0u || key == 0xffffffffu) { continue; }
    let h = warm_insert(wbase, WH, key);
    if (h != NO_SLOT) {
      let widx = atomicAdd(&sched[S_WH_EXT + write_gen], 1u);
      if (widx < wh_cap) { atomicStore(&sched[S_WH_LIST + write_gen * wh_cap + widx], h); }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < nc + ndense; i += WG) {
    let key = warm_row_key(i, nc);
    if (key == 0u || key == 0xffffffffu) { continue; }
    let h = warm_find(wbase, WH, key);
    if (h != NO_SLOT) { atomicMax(&sched[S_WWIN + h], warm_row_rank(i, nc)); atomicStore(&sched[S_WSLOT + i], h); }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < nc + ndense; i += WG) {
    let key = warm_row_key(i, nc);
    if (key == 0xffffffffu) { continue; }
    let h = atomicLoad(&sched[S_WSLOT + i]);
    if (h >= WH || atomicLoad(&warm[wbase + h]) != key || atomicLoad(&sched[S_WWIN + h]) != warm_row_rank(i, nc)) { continue; }
    let v = warm_row_value(i, nc);
    let vo = 2u * WH + (wbase + h) * 4u;
    atomicStore(&warm[vo], bitcast<u32>(v.x));
    atomicStore(&warm[vo + 1u], bitcast<u32>(v.y));
    atomicStore(&warm[vo + 2u], bitcast<u32>(v.z));
    atomicStore(&warm[vo + 3u], bitcast<u32>(v.w));
  }
${
  hasCables
    ? `  // Record per-rod-body normal impulse activity for next substep's weighted mass splitting.
  if (ROD_NB > 0u) {
    for (var b = tid; b < NB; b += WG) { atomicStore(&sched[S_SHLIST + b], 0u); }
    storageBarrier(); workgroupBarrier();
    for (var i = tid; i < nc; i += WG) {
      let ln = max(rows[i * ROWS + 6u].x, 0.0);
      if (ln <= 0.0) { continue; }
      let us = atomicLoad(&sched[S_RUNIT + i]);
      let pk = atomicLoad(&sched[S_UKEY + us]);
      let a = i32(pk & 0xffffu) - 1;
      let b = i32(pk >> 16u) - 1;
      let q = u32(min(ln, 50.0) * 1.0e7);
      if (q > 0u) {
        if (a >= 0 && body_kind(a) == 4u) { atomicAdd(&sched[S_SHLIST + u32(a)], q); }
        if (b >= 0 && body_kind(b) == 4u) { atomicAdd(&sched[S_SHLIST + u32(b)], q); }
      }
    }
    storageBarrier(); workgroupBarrier();
    for (var rb = tid; rb < ROD_NB; rb += WG) {
      let sb = statU[RU_SB + rb];
      art[A_ROD_ACT + rb] = f32(atomicLoad(&sched[S_SHLIST + sb])) * 1.0e-7;
    }
  }
`
    : ''
}${
            hasPatch
              ? `  // Integrate (anchors need the start poses afterwards).
  for (var b = tid; b < NB * 2u; b += WG) { poses[P_PREV + b] = poses[P_BODY + b]; }
  storageBarrier(); workgroupBarrier();
`
              : ''
          }  for (var b = tid; b < NB; b += WG) {
    let kind = body_kind(i32(b));
    if (kind == 2u) {
      vel[b * 2u] = tw[b * 2u];
      vel[b * 2u + 1u] = tw[b * 2u + 1u];
      continue;
    }
    if (kind != 1u) { continue; }
    if (body_inactive(i32(b))) { vel[b * 2u] = vec4f(0.0); vel[b * 2u + 1u] = vec4f(0.0); continue; }
    var v = tw[b * 2u].xyz; var w = tw[b * 2u + 1u].xyz;
    let damp = select(1.0 - body_limits(i32(b)).x * P.dt, 1.0, (body_flags(i32(b)) & 1u) != 0u);
    vel[b * 2u] = vec4f(v, 0.0); vel[b * 2u + 1u] = vec4f(w * damp, 0.0);
${hasVpass ? '    let s = snap_tw(i32(b)); v = s[0]; w = s[1];\n' : ''}    if (node_asleep(i32(b))) { vel[b * 2u] = vec4f(0.0); vel[b * 2u + 1u] = vec4f(0.0); continue; }
    let c = poses[P_BODY + b * 2u].xyz + v * P.dt;
    var q = poses[P_BODY + b * 2u + 1u];
    q = normalize(q + 0.5 * P.dt * qmul(vec4f(w, 0.0), q));
    poses[P_BODY + b * 2u] = vec4f(c, 0.0);
    poses[P_BODY + b * 2u + 1u] = q;
  }
${
  hasArt
    ? `  for (var i = tid; i < ND; i += WG) {
    art[A_QD + i] = aqd[i];
${hasVpass ? '    aqd[i] = art[A_SNAP + NB * 8u + i];\n' : ''}  }
  // Floating-base roots: Steel's angular damping on the stored angular velocity.
  for (var l = tid; l < NL; l += WG) {
    if (link_type(l) != JT_FREE || link_parent(l) >= 0) { continue; }
    let k = 1.0 - body_limits(link_body(l)).x * P.dt;
    let d = link_dof(l);
    art[A_QD + d + 3u] *= k; art[A_QD + d + 4u] *= k; art[A_QD + d + 5u] *= k;
  }
  workgroupBarrier();
${
  artPar
    ? `  if (workgroupUniformLoad(&wLpOk) != 0u) {
    art_integrate_fk_wg(tid);
  } else if (${when('own_art(tid)')}tid < NA) {`
    : `  if (${when('own_art(tid)')}tid < NA) {`
}
    let ai = art_info(tid);
    if (ai.y > 0u && body_inactive(link_body(ai.x))) {
      for (var k = 0u; k < ai.w; k++) { art[A_QD + ai.z + k] = 0.0; }
    } else {
      for (var k = 0u; k < ai.y; k++) {
        let l = ai.x + k;
        let qs = link_qs(l); let d = link_dof(l);
        let t = link_type(l);
        if (t == JT_REVOLUTE || t == JT_PRISMATIC || t == JT_D6) {
          for (var r = 0u; r < link_ndof(l); r++) { art[A_Q + qs + r] += aqd[d + r] * P.dt; }
        }
        if (t == JT_BALL) {
          let w = vec3f(aqd[d], aqd[d + 1u], aqd[d + 2u]);
          var q = vec4f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u], art[A_Q + qs + 3u]);
          q = normalize(q + 0.5 * P.dt * qmul(vec4f(w, 0.0), q));
          art[A_Q + qs] = q.x; art[A_Q + qs + 1u] = q.y; art[A_Q + qs + 2u] = q.z; art[A_Q + qs + 3u] = q.w;
        }
        if (t == JT_FREE || t == JT_DISTANCE) {
          for (var c = 0u; c < 3u; c++) { art[A_Q + qs + c] += aqd[d + c] * P.dt; }
          let w = vec3f(aqd[d + 3u], aqd[d + 4u], aqd[d + 5u]);
          var q = vec4f(art[A_Q + qs + 3u], art[A_Q + qs + 4u], art[A_Q + qs + 5u], art[A_Q + qs + 6u]);
          q = normalize(q + 0.5 * P.dt * qmul(vec4f(w, 0.0), q));
          art[A_Q + qs + 3u] = q.x; art[A_Q + qs + 4u] = q.y; art[A_Q + qs + 5u] = q.z; art[A_Q + qs + 6u] = q.w;
        }
      }
      art_fk(tid);
      for (var k = 0u; k < ai.y; k++) {
        let l = ai.x + k;
        let b = u32(link_body(l));
        poses[P_BODY + b * 2u] = vec4f(ld3(lo(l) + L_COM), 0.0);
        poses[P_BODY + b * 2u + 1u] = link_rot(l);
      }
    }
  }
`
    : ''
}${
            hasPatch
              ? `  // Friction anchors: advance each displacement by the pair's relative pose motion at the anchor
  // (Steel's SE(3) screw form, which also sees integration drift) and keep it for the next step,
  // unless the region lost its load or the anchor is sliding at the friction limit.
  storageBarrier(); workgroupBarrier();
  let ab = AK + (1u - P.parity) * AH;
  for (var i = tid; i < nc; i += WG) {
    atomicStore(&sched[S_WSLOT + i], 0u);
    let o = i * ROWS;
    if (rows[o + PO].w != 2.0) { continue; }
    let pair = bitcast<u32>(rows[o + PO + 3u].w);
    let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
    let fra = rows[o + PO].xyz; let frb = rows[o + PO + 1u].xyz;
    let lim = rows[o + PO + 2u].w;
    if (lim <= 0.0) { continue; }
    var ta = load_tw(a); var tb = load_tw(b);
${hasVpass ? '    ta = snap_tw(a); tb = snap_tw(b);\n' : ''}    let vrel = (tb[0] + cross(tb[1], frb)) - (ta[0] + cross(ta[1], fra));
    let lam = rows[o + 6u];
    let lt = rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z;
    let r = max(min(body_radius(a), body_radius(b)), 1e-4);
    if (length(lt) >= (1.0 - 1e-5) * lim && dot(vrel, lt) < -lim * 1e-5 * r / P.dt) { continue; }
    let hk = anchor_hash(pair, u32(rows[o + PO + 1u].w));
    atomicStore(&sched[S_WSLOT + i], hk);
    let h = warm_insert(ab, AH, hk);
    if (h != NO_SLOT) {
      let aidx = atomicAdd(&sched[S_AH_EXT + (1u - P.parity)], 1u);
      if (aidx < MAXU * 2u) { atomicStore(&sched[S_AH_LIST + (1u - P.parity) * (MAXU * 2u) + aidx], h); }
      atomicStore(&warm[AV + ((1u - P.parity) * AH + h) * AVN + 1u], NO_SLOT);  // no values yet
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < nc; i += WG) {
    let hk = atomicLoad(&sched[S_WSLOT + i]);
    if (hk == 0u) { continue; }
    let h = warm_find(ab, AH, hk);
    if (h == NO_SLOT) { continue; }
    let o = i * ROWS;
    let vo = AV + ((1u - P.parity) * AH + h) * AVN;
    let k = u32(rows[o + PO + 1u].w);
    if (atomicMin(&warm[vo + 1u], k) != NO_SLOT) { continue; }  // another row with this key stores its values
    let pair = bitcast<u32>(rows[o + PO + 3u].w);
    let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
    let ex = rows[o + PO + 2u];
    let n = rows[o].xyz;
    let lam = rows[o + 6u];
    let lt = rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z;
    var qa = vec4f(0.0, 0.0, 0.0, 1.0); var ca = vec3f(0.0);
    if (a >= 0) { qa = poses[P_BODY + u32(a) * 2u + 1u]; ca = poses[P_BODY + u32(a) * 2u].xyz; }
    let ll = rows[o + PO + 3u].xyz;
    let x = ca + qrot(qa, ll);
    var e = ex.xyz + body_motion(b, x) - body_motion(a, x);
    e -= n * dot(n, e);
    let el = qinvrot(qa, e);
    let il = qinvrot(qa, lt); let nl_ = qinvrot(qa, n);
    atomicStore(&warm[vo + 11u], bitcast<u32>(nl_.x)); atomicStore(&warm[vo + 12u], bitcast<u32>(nl_.y)); atomicStore(&warm[vo + 13u], bitcast<u32>(nl_.z));
    atomicStore(&warm[vo + 8u], bitcast<u32>(il.x)); atomicStore(&warm[vo + 9u], bitcast<u32>(il.y)); atomicStore(&warm[vo + 10u], bitcast<u32>(il.z));
    atomicStore(&warm[vo], pair);
    atomicStore(&warm[vo + 2u], bitcast<u32>(ll.x)); atomicStore(&warm[vo + 3u], bitcast<u32>(ll.y)); atomicStore(&warm[vo + 4u], bitcast<u32>(ll.z));
    atomicStore(&warm[vo + 5u], bitcast<u32>(el.x)); atomicStore(&warm[vo + 6u], bitcast<u32>(el.y)); atomicStore(&warm[vo + 7u], bitcast<u32>(el.z));
  }
`
              : ''
          }  if (tid == 0u) {
    atomicMax(&stats[1], atomicLoad(&counters[1]));
    atomicMax(&stats[2], wn.y);
    atomicMax(&stats[3], wn.x);
    atomicMax(&stats[4], atomicLoad(&counters[0]));
    atomicStore(&stats[5], atomicLoad(&counters[1]));
    atomicStore(&stats[6], wn.y);
    atomicStore(&stats[8], atomicLoad(&sched[S_META + 5u]));
    atomicMax(&stats[7], atomicLoad(&sched[S_META + 3u]));
${convOn ? '    atomicStore(&stats[9], pos_sweeps);\n' : ''}    // Later prepare blocks of the same collision interval reuse these pairs and contacts.
    if (P.amort.x == 0u || (P.amort.x & 32u) != 0u) {
      atomicStore(&counters[0], 0u);
      atomicStore(&counters[1], 0u);
    }
  }
}
`
    }`
  );
}

function solvePostWGSL(C) {
  const { hasArt, hasDense, hasPatch, hasVpass, hasCables, hasPrepAmort, convOn } = solveFlags(C);
  const bins = (C.BINS ?? 1) > 1;
  const defs = defaultsWGSL(C, SOLVE_DEFAULTS);
  const uses = ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'warm', 'art', 'stats'];
  return (
    HEADER(C, uses) +
    defs +
    BODY +
    (hasArt ? ART_SOLVE : ART_MIN) +
    /* wgsl */ `
const WG: u32 = 256u;
${bins ? KINEMATIC : ''}
fn snap_tw(b: i32) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
${bins ? KINEMATIC_SNAP : ''}  let o = A_SNAP + u32(b) * 8u;
  return array<vec3f, 2>(ld3(o), ld3(o + 4u));
}

fn warm_row_value(i: u32, nc: u32) -> vec4f {
${
  hasDense
    ? `  if (i < nc) {
    let o = i * ROWS;
    let lam = rows[o + 6u];
    return vec4f(lam.x, rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z);
  }
  let o = A_DENSE + (i - nc) * DPS;
  return vec4f(art[o + 9u], ld3(o + 12u) * art[o + 10u] + ld3(o + 15u) * art[o + 11u]);`
    : `  let o = i * ROWS;
  let lam = rows[o + 6u];
  return vec4f(lam.x, rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z);`
}
}
${WARM_TABLE}fn warm_row_rank(i: u32, nc: u32) -> u32 { return min(bitcast<u32>(max(warm_row_value(i, nc).x, 0.0)), 0xfffffffeu) + 1u; }
fn warm_row_key(i: u32, nc: u32) -> u32 {
${
  hasDense
    ? `  if (i < nc) { let o = i * ROWS; return u32(rows[o + 3u].w) | (u32(rows[o + 4u].w) << 16u); }
  let o = A_DENSE + (i - nc) * DPS;
  if (art[o + 21u] > 0.5) { return 0xffffffffu; }
  return u32(art[o + 1u]) | (u32(art[o + 2u]) << 16u);`
    : `  let o = i * ROWS; return u32(rows[o + 3u].w) | (u32(rows[o + 4u].w) << 16u);`
}
}
${
  hasPatch
    ? `
fn body_motion(b: i32, x: vec3f) -> vec3f {
  if (b < 0) { return vec3f(0.0); }
  let p0 = poses[P_PREV + u32(b) * 2u].xyz; let q0 = poses[P_PREV + u32(b) * 2u + 1u];
  let p1 = poses[P_BODY + u32(b) * 2u].xyz; let q1 = poses[P_BODY + u32(b) * 2u + 1u];
  var r = qmul(q1, qconj(q0));
  if (r.w < 0.0) { r = -r; }
  let sn = length(r.xyz);
  var ang = 2.0 * r.xyz;
  let tr = p1 - p0;
  var lin = tr;
  if (sn > 1e-6) {
    let half = atan2(sn, r.w); let axis = r.xyz / sn;
    ang = 2.0 * half * axis;
    let sc = half * r.w / sn;
    lin = sc * tr + (1.0 - sc) * dot(axis, tr) * axis;
  }
  return lin + cross(ang, x - 0.5 * (p0 + p1));
}
`
    : ''
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32) {
  let nu = atomicLoad(&sched[S_META]);
  let ncol = min(atomicLoad(&sched[S_META + 1u]), NCOL);
  let nc = atomicLoad(&sched[S_USTART + nu]);
  let ndense = ${hasDense ? 'min(atomicLoad(&sched[S_META + 3u]), MAXDENSE)' : '0u'};
  let write_gen = 1u - P.parity;
  let wbase = write_gen * WH;
  let wh_cap = MAXC + MAXDENSE;
  for (var i = tid; i < nc + ndense; i += WG) {
    let key = warm_row_key(i, nc);
    atomicStore(&sched[S_WSLOT + i], NO_SLOT);
    if (key == 0u || key == 0xffffffffu) { continue; }
    let h = warm_insert(wbase, WH, key);
    if (h != NO_SLOT) {
      let widx = atomicAdd(&sched[S_WH_EXT + write_gen], 1u);
      if (widx < wh_cap) { atomicStore(&sched[S_WH_LIST + write_gen * wh_cap + widx], h); }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < nc + ndense; i += WG) {
    let key = warm_row_key(i, nc);
    if (key == 0u || key == 0xffffffffu) { continue; }
    let h = warm_find(wbase, WH, key);
    if (h != NO_SLOT) { atomicMax(&sched[S_WWIN + h], warm_row_rank(i, nc)); atomicStore(&sched[S_WSLOT + i], h); }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < nc + ndense; i += WG) {
    let key = warm_row_key(i, nc);
    if (key == 0xffffffffu) { continue; }
    let h = atomicLoad(&sched[S_WSLOT + i]);
    if (h >= WH || atomicLoad(&warm[wbase + h]) != key || atomicLoad(&sched[S_WWIN + h]) != warm_row_rank(i, nc)) { continue; }
    let v = warm_row_value(i, nc);
    let vo = 2u * WH + (wbase + h) * 4u;
    atomicStore(&warm[vo], bitcast<u32>(v.x));
    atomicStore(&warm[vo + 1u], bitcast<u32>(v.y));
    atomicStore(&warm[vo + 2u], bitcast<u32>(v.z));
    atomicStore(&warm[vo + 3u], bitcast<u32>(v.w));
  }
${
  hasCables
    ? `  if (ROD_NB > 0u) {
    for (var b = tid; b < NB; b += WG) { atomicStore(&sched[S_SHLIST + b], 0u); }
    storageBarrier(); workgroupBarrier();
    for (var i = tid; i < nc; i += WG) {
      let ln = max(rows[i * ROWS + 6u].x, 0.0);
      if (ln <= 0.0) { continue; }
      let us = atomicLoad(&sched[S_RUNIT + i]);
      let pk = atomicLoad(&sched[S_UKEY + us]);
      let a = i32(pk & 0xffffu) - 1;
      let b = i32(pk >> 16u) - 1;
      let q = u32(min(ln, 50.0) * 1.0e7);
      if (q > 0u) {
        if (a >= 0 && body_kind(a) == 4u) { atomicAdd(&sched[S_SHLIST + u32(a)], q); }
        if (b >= 0 && body_kind(b) == 4u) { atomicAdd(&sched[S_SHLIST + u32(b)], q); }
      }
    }
    storageBarrier(); workgroupBarrier();
    for (var rb = tid; rb < ROD_NB; rb += WG) {
      let sb = statU[RU_SB + rb];
      art[A_ROD_ACT + rb] = f32(atomicLoad(&sched[S_SHLIST + sb])) * 1.0e-7;
    }
  }
`
    : ''
}${
      hasPatch
        ? `  for (var b = tid; b < NB * 2u; b += WG) { poses[P_PREV + b] = poses[P_BODY + b]; }
  storageBarrier(); workgroupBarrier();
`
        : ''
    }  let dt_int = ${hasPrepAmort ? 'P.dt * f32(max(P.amort.y, 1u))' : 'P.dt'};
  let use_vmean = ${hasPrepAmort ? 'max(P.amort.y, 1u) > 1u' : 'false'};
  for (var b = tid; b < NB; b += WG) {
    if (body_kind(i32(b)) != 1u) { continue; }
    if (body_inactive(i32(b))) { vel[b * 2u] = vec4f(0.0); vel[b * 2u + 1u] = vec4f(0.0); continue; }
    var v = vel[b * 2u].xyz; var w = vel[b * 2u + 1u].xyz;
    let damp = select(1.0 - body_limits(i32(b)).x * dt_int, 1.0, (body_flags(i32(b)) & 1u) != 0u);
    vel[b * 2u] = vec4f(v, 0.0); vel[b * 2u + 1u] = vec4f(w * damp, 0.0);
${hasVpass ? '    let s = snap_tw(i32(b)); v = s[0]; w = s[1];\n' : ''}${hasPrepAmort ? `    if (use_vmean${bins ? ' && !is_kinematic(i32(b))' : ''}) { v = ld3(A_VMEAN + b * 8u); w = ld3(A_VMEAN + b * 8u + 4u); }\n` : ''}    if (node_asleep(i32(b))) { vel[b * 2u] = vec4f(0.0); vel[b * 2u + 1u] = vec4f(0.0); continue; }
    let c = poses[P_BODY + b * 2u].xyz + v * dt_int;
    var q = poses[P_BODY + b * 2u + 1u];
    q = normalize(q + 0.5 * dt_int * qmul(vec4f(w, 0.0), q));
    poses[P_BODY + b * 2u] = vec4f(c, 0.0);
    poses[P_BODY + b * 2u + 1u] = q;
  }
${
  hasArt
    ? `  if (tid < NA) {
    let ai = art_info(tid);
    let qd_base = ${hasPrepAmort ? `select(${hasVpass ? 'A_SNAP + NB * 8u' : 'A_QD'}, A_VMEAN + NB * 8u, use_vmean)` : hasVpass ? 'A_SNAP + NB * 8u' : 'A_QD'};
    if (ai.y > 0u && body_inactive(link_body(ai.x))) {
      for (var k = 0u; k < ai.w; k++) { art[A_QD + ai.z + k] = 0.0; }
    } else {
      for (var k = 0u; k < ai.y; k++) {
        let l = ai.x + k;
        let qs = link_qs(l); let d = link_dof(l);
        let t = link_type(l);
        if (t == JT_REVOLUTE || t == JT_PRISMATIC || t == JT_D6) {
          for (var r = 0u; r < link_ndof(l); r++) { art[A_Q + qs + r] += art[qd_base + d + r] * dt_int; }
        }
        if (t == JT_BALL) {
          let w = vec3f(art[qd_base + d], art[qd_base + d + 1u], art[qd_base + d + 2u]);
          var q = vec4f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u], art[A_Q + qs + 3u]);
          q = normalize(q + 0.5 * dt_int * qmul(vec4f(w, 0.0), q));
          art[A_Q + qs] = q.x; art[A_Q + qs + 1u] = q.y; art[A_Q + qs + 2u] = q.z; art[A_Q + qs + 3u] = q.w;
        }
        if (t == JT_FREE || t == JT_DISTANCE) {
          for (var c = 0u; c < 3u; c++) { art[A_Q + qs + c] += art[qd_base + d + c] * dt_int; }
          let w = vec3f(art[qd_base + d + 3u], art[qd_base + d + 4u], art[qd_base + d + 5u]);
          var q = vec4f(art[A_Q + qs + 3u], art[A_Q + qs + 4u], art[A_Q + qs + 5u], art[A_Q + qs + 6u]);
          q = normalize(q + 0.5 * dt_int * qmul(vec4f(w, 0.0), q));
          art[A_Q + qs + 3u] = q.x; art[A_Q + qs + 4u] = q.y; art[A_Q + qs + 5u] = q.z; art[A_Q + qs + 6u] = q.w;
        }
      }
      art_fk(tid);
      for (var k = 0u; k < ai.y; k++) {
        let l = ai.x + k;
        let b = u32(link_body(l));
        poses[P_BODY + b * 2u] = vec4f(ld3(lo(l) + L_COM), 0.0);
        poses[P_BODY + b * 2u + 1u] = link_rot(l);
      }
    }
  }
  storageBarrier(); workgroupBarrier();
  // Floating-base roots: Steel's angular damping on the stored angular velocity.
  for (var l = tid; l < NL; l += WG) {
    if (link_type(l) != JT_FREE || link_parent(l) >= 0) { continue; }
    let k = 1.0 - body_limits(link_body(l)).x * dt_int;
    let d = link_dof(l);
    art[A_QD + d + 3u] *= k; art[A_QD + d + 4u] *= k; art[A_QD + d + 5u] *= k;
  }
`
    : ''
}${
      hasPatch
        ? `  storageBarrier(); workgroupBarrier();
  let ab = AK + (1u - P.parity) * AH;
  for (var i = tid; i < nc; i += WG) {
    atomicStore(&sched[S_WSLOT + i], 0u);
    let o = i * ROWS;
    if (rows[o + PO].w != 2.0) { continue; }
    let pair = bitcast<u32>(rows[o + PO + 3u].w);
    let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
    let fra = rows[o + PO].xyz; let frb = rows[o + PO + 1u].xyz;
    let lim = rows[o + PO + 2u].w;
    if (lim <= 0.0) { continue; }
    let ta = snap_tw(a); let tb = snap_tw(b);
    let vrel = (tb[0] + cross(tb[1], frb)) - (ta[0] + cross(ta[1], fra));
    let lam = rows[o + 6u];
    let lt = rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z;
    let r = max(min(body_radius(a), body_radius(b)), 1e-4);
    if (length(lt) >= (1.0 - 1e-5) * lim && dot(vrel, lt) < -lim * 1e-5 * r / P.dt) { continue; }
    let hk = anchor_hash(pair, u32(rows[o + PO + 1u].w));
    atomicStore(&sched[S_WSLOT + i], hk);
    let h = warm_insert(ab, AH, hk);
    if (h != NO_SLOT) {
      let aidx = atomicAdd(&sched[S_AH_EXT + (1u - P.parity)], 1u);
      if (aidx < MAXU * 2u) { atomicStore(&sched[S_AH_LIST + (1u - P.parity) * (MAXU * 2u) + aidx], h); }
      atomicStore(&warm[AV + ((1u - P.parity) * AH + h) * AVN + 1u], NO_SLOT);  // no values yet
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < nc; i += WG) {
    let hk = atomicLoad(&sched[S_WSLOT + i]);
    if (hk == 0u) { continue; }
    let h = warm_find(ab, AH, hk);
    if (h == NO_SLOT) { continue; }
    let o = i * ROWS;
    let vo = AV + ((1u - P.parity) * AH + h) * AVN;
    let k = u32(rows[o + PO + 1u].w);
    if (atomicMin(&warm[vo + 1u], k) != NO_SLOT) { continue; }  // another row with this key stores its values
    let pair = bitcast<u32>(rows[o + PO + 3u].w);
    let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
    let ex = rows[o + PO + 2u];
    let n = rows[o].xyz;
    let lam = rows[o + 6u];
    let lt = rows[o + 1u].xyz * lam.y + rows[o + 2u].xyz * lam.z;
    var qa = vec4f(0.0, 0.0, 0.0, 1.0); var ca = vec3f(0.0);
    if (a >= 0) { qa = poses[P_BODY + u32(a) * 2u + 1u]; ca = poses[P_BODY + u32(a) * 2u].xyz; }
    let ll = rows[o + PO + 3u].xyz;
    let x = ca + qrot(qa, ll);
    var e = ex.xyz + body_motion(b, x) - body_motion(a, x);
    e -= n * dot(n, e);
    let el = qinvrot(qa, e);
    let il = qinvrot(qa, lt); let nl_ = qinvrot(qa, n);
    atomicStore(&warm[vo + 11u], bitcast<u32>(nl_.x)); atomicStore(&warm[vo + 12u], bitcast<u32>(nl_.y)); atomicStore(&warm[vo + 13u], bitcast<u32>(nl_.z));
    atomicStore(&warm[vo + 8u], bitcast<u32>(il.x)); atomicStore(&warm[vo + 9u], bitcast<u32>(il.y)); atomicStore(&warm[vo + 10u], bitcast<u32>(il.z));
    atomicStore(&warm[vo], pair);
    atomicStore(&warm[vo + 2u], bitcast<u32>(ll.x)); atomicStore(&warm[vo + 3u], bitcast<u32>(ll.y)); atomicStore(&warm[vo + 4u], bitcast<u32>(ll.z));
    atomicStore(&warm[vo + 5u], bitcast<u32>(el.x)); atomicStore(&warm[vo + 6u], bitcast<u32>(el.y)); atomicStore(&warm[vo + 7u], bitcast<u32>(el.z));
  }
`
        : ''
    }  if (tid == 0u) {
    atomicMax(&stats[1], atomicLoad(&counters[1]));
    atomicMax(&stats[2], ncol);
    atomicMax(&stats[3], nu);
    atomicMax(&stats[4], atomicLoad(&counters[0]));
    atomicStore(&stats[5], atomicLoad(&counters[1]));
    atomicStore(&stats[6], ncol);
    atomicStore(&stats[8], atomicLoad(&sched[S_META + 5u]));
    atomicMax(&stats[7], atomicLoad(&sched[S_META + 3u]));
${convOn ? '    atomicStore(&stats[9], atomicLoad(&sched[S_META + 10u]));\n' : ''}    // Later prepare blocks of the same collision interval reuse these pairs and contacts.
    if (P.amort.x == 0u || (P.amort.x & 32u) != 0u) {
      atomicStore(&counters[0], 0u);
      atomicStore(&counters[1], 0u);
    }
  }
}
`
  );
}

export function solveWGSL(C, hooks = {}) {
  return solveCoreWGSL(C, hooks, false);
}

export function solveSplitStages(C, hooks = {}) {
  const { pinchBlocks } = solveFlags(C);
  // With the two pinch buffers this is exactly the ten storage buffers a device offers.
  const mainUses = ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'art'];
  if (pinchBlocks) mainUses.push('pinchU', 'pinchF');
  const postUses = ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'warm', 'art', 'stats'];
  return [
    { name: 'solveMain', code: solveCoreWGSL(C, hooks, true), uses: mainUses, groups: C.BINS ?? 1 },
    { name: 'solvePost', code: solvePostWGSL(C), uses: postUses, groups: 1 },
  ];
}

// Canonical contact order, independent of which narrowphase workgroup emitted first: the narrowphase
// writes craw, and the contacts land in contacts sorted by (body pair, feature key, point bits), so units,
// colors and sweeps repeat run to run. Two dispatches: SB-key blocks sort in workgroup memory, then each
// key's final slot is its block rank plus its rank in every other block (binary search).

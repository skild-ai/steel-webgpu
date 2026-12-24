// Direct Supernodal Loop-Closure Solver & Closed-Loop Sleeping (CPU planner + reference solver).
// Ported from steel-metal commits b72610b, 4de17c4, c5c4e21, 0d77c88, and 19991a6.

export const CLOSURE_KIND = {
  SPHERICAL: 0,
  BALL: 0,
  REVOLUTE: 1,
  HINGE: 1,
  FIXED: 2,
  WELD: 2,
  DISTANCE: 3,
  MIMIC: 4,
  PRISMATIC: 5,
};

// Constraint rows per closure kind: spherical=3 (or 6 if damped), revolute=5, fixed=6, distance=1, mimic=1, prismatic=5.
export const CLOSURE_ROW_COUNTS = [3, 5, 6, 1, 1, 5];

// Numerical constants matching steel-metal:
// - CLOSURE_RANK_FLOOR (c5c4e21): 1e-4 relative pivot floor above float32 eps (1.19e-7) so
//   O(1e-6..1e-5)*G_aa roundoff in redundant closure directions is dropped cleanly.
// - CONNECT_PHI_MAX (b72610b): finite normalized error clamp.
// - CONNECT_ROW_REL_TOL (b72610b): two-part redundant-row norm floor within row groups.
// - CLOSURE_PIVOT_SHIFT (4de17c4): diagonal pivot shift on near-singular refactor.
// - CLOSURE_SMALL_BLOCK_MAX (b72610b): threshold for register-resident single-thread vs workgroup-SRAM path.
export const CLOSURE_RANK_FLOOR = 1e-4;
export const CONNECT_PHI_MAX = 0.5;
export const CONNECT_ROW_REL_TOL = 1e-4;
export const CLOSURE_PIVOT_SHIFT = 1e-3;
export const CLOSURE_SMALL_BLOCK_MAX = 8;

const DEFAULT_SLEEP_LIN = 0.05;
const DEFAULT_SLEEP_ANG = 0.15;
const DEFAULT_DT = 1 / 60;

// ---------------------------------------------------------------------------
// Quaternion & vector helpers (xyzw quaternion convention, matching steel-webgpu).

function qrot(q, v) {
  const [qx, qy, qz, qw] = q;
  const [vx, vy, vz] = v;
  const uDotV = qx * vx + qy * vy + qz * vz;
  const s2 = qw * qw - (qx * qx + qy * qy + qz * qz);
  const cx = qy * vz - qz * vy;
  const cy = qz * vx - qx * vz;
  const cz = qx * vy - qy * vx;
  return [
    2 * uDotV * qx + s2 * vx + 2 * qw * cx,
    2 * uDotV * qy + s2 * vy + 2 * qw * cy,
    2 * uDotV * qz + s2 * vz + 2 * qw * cz,
  ];
}

function qconj(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

function qmul(a, b) {
  return [
    a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]),
    a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]),
    a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]),
    a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
  ];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function norm3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function normalize3(v, fallback = [0, 0, 1]) {
  const n = norm3(v);
  return n > 1e-12 ? [v[0] / n, v[1] / n, v[2] / n] : fallback;
}

// ---------------------------------------------------------------------------
// Closure kind normalization.

export function normalizeClosureKind(loop) {
  const raw = loop.kind !== undefined ? loop.kind : loop.type;
  if (typeof raw === 'number') {
    if (raw >= 0 && raw < CLOSURE_ROW_COUNTS.length) return raw;
    return -1;
  }
  if (typeof raw === 'string') {
    switch (raw.toLowerCase()) {
      case 'spherical':
      case 'ball':
      case 'pin':
        return CLOSURE_KIND.SPHERICAL;
      case 'revolute':
      case 'hinge':
        return CLOSURE_KIND.REVOLUTE;
      case 'fixed':
      case 'weld':
        return CLOSURE_KIND.FIXED;
      case 'distance':
        return CLOSURE_KIND.DISTANCE;
      case 'mimic':
        return CLOSURE_KIND.MIMIC;
      case 'prismatic':
      case 'slider':
        return CLOSURE_KIND.PRISMATIC;
      case 'cable':
        return -2;
      default:
        return -1;
    }
  }
  return CLOSURE_KIND.SPHERICAL;
}

export function closureRowCount(kind) {
  return kind >= 0 && kind < CLOSURE_ROW_COUNTS.length ? CLOSURE_ROW_COUNTS[kind] : 0;
}

// ---------------------------------------------------------------------------
// Supernodal closure planner.

/**
 * Analyzes loop closures, filters ineligible entries (cables, disabled/broken, world-only),
 * groups coupled closures on shared articulations into supernode blocks, and packs static
 * GPU descriptor arrays + buffer sizing metadata.
 *
 * @param {Array<object>} loops
 * @param {Array<object>} arts
 * @param {object} [opts]
 */
export function buildClosurePlan(loops = [], arts = [], opts = {}) {
  const rankFloor = opts.rankFloor ?? CLOSURE_RANK_FLOOR;
  const cfm = opts.cfm ?? 1e-6;
  const pivotShift = opts.pivotShift ?? CLOSURE_PIVOT_SHIFT;
  const defaultCompliance = opts.compliance ?? 0.0;
  const smallBlockMax = opts.smallBlockMax ?? CLOSURE_SMALL_BLOCK_MAX;
  const maxBlockRowsCap = opts.maxBlockRows ?? 64;
  const warmStart = opts.warmStart ? 1 : 0;

  if (!Number.isFinite(rankFloor) || rankFloor < 0) {
    throw new RangeError(`invalid closure rankFloor: ${rankFloor}`);
  }
  if (!Number.isFinite(cfm) || cfm < 0) {
    throw new RangeError(`invalid closure cfm: ${cfm}`);
  }
  if (!Number.isFinite(pivotShift) || pivotShift < 0) {
    throw new RangeError(`invalid closure pivotShift: ${pivotShift}`);
  }

  const artList = Array.isArray(arts) ? arts : [];
  const loopList = Array.isArray(loops) ? loops : [];

  const eligible = [];
  const excluded = [];

  for (let i = 0; i < loopList.length; i++) {
    const loop = loopList[i];
    if (!loop) {
      excluded.push({ index: i, reason: 'empty' });
      continue;
    }
    if (loop.isCable || loop.kind === 'cable' || loop.type === 'cable') {
      excluded.push({ index: i, reason: 'cable' });
      continue;
    }
    if (loop.disabled) {
      excluded.push({ index: i, reason: 'disabled' });
      continue;
    }
    if (loop.broken) {
      excluded.push({ index: i, reason: 'broken' });
      continue;
    }

    const kind = normalizeClosureKind(loop);
    const relativeInertia = Number(loop.relativeInertia ?? loop.relative_inertia ?? 0);
    const relativeDamping = Number(loop.relativeDamping ?? loop.relative_damping ?? 0);
    const resistsRotation = kind === CLOSURE_KIND.SPHERICAL && (relativeInertia > 0 || relativeDamping > 0);
    const rows = resistsRotation ? 6 : closureRowCount(kind);
    if (rows <= 0) {
      excluded.push({ index: i, reason: 'unsupported_kind' });
      continue;
    }

    const artB = loop.artB ?? loop.art ?? -1;
    const artA = loop.artA ?? (loop.parentLink !== undefined && loop.parentLink >= 0 ? artB : -1);
    if (artA < 0 && artB < 0) {
      excluded.push({ index: i, reason: 'world_only' });
      continue;
    }
    if (
      (artA >= 0 && artList.length > 0 && artA >= artList.length) ||
      (artB >= 0 && artList.length > 0 && artB >= artList.length)
    ) {
      excluded.push({ index: i, reason: 'invalid_articulation' });
      continue;
    }

    const primaryArt = artB >= 0 ? artB : artA;
    const parentLink = loop.parentLink ?? (artA < 0 ? -1 : (loop.linkA ?? -1));
    const childLink = loop.childLink ?? loop.linkB ?? -1;

    eligible.push({
      sourceIndex: i,
      kind,
      rows,
      artA,
      artB,
      primaryArt,
      parentLink,
      childLink,
      bodyA: loop.bodyA ?? loop.parentBody ?? -1,
      bodyB: loop.bodyB ?? loop.childBody ?? -1,
      rA: loop.rA ?? loop.parentAnchor ?? [0, 0, 0],
      rB: loop.rB ?? loop.childAnchor ?? [0, 0, 0],
      axisA: normalize3(loop.axisA ?? loop.parentAxis ?? loop.hingeAxisA ?? [0, 0, 1]),
      axisB: normalize3(loop.axisB ?? loop.childAxis ?? loop.hingeAxisB ?? [0, 0, 1]),
      restRotation: loop.restRotation ?? (
        loop.parentQuat && loop.childQuat
          ? qmul(loop.parentQuat, qconj(loop.childQuat))
          : [0, 0, 0, 1]
      ),
      restLength: loop.restLength ?? 0,
      followerDof: loop.followerDof ?? loop.f ?? 0,
      leaderDof: loop.leaderDof ?? loop.l ?? 0,
      c0: loop.c0 ?? 0,
      c1: loop.c1 ?? 1,
      compliance: loop.compliance ?? defaultCompliance,
      relativeInertia,
      relativeDamping,
      resistsRotation,
      targetLinear: loop.targetLinear ?? [0, 0, 0],
      targetAngular: loop.targetAngular ?? [0, 0, 0],
      fixedBoundaryA: Boolean(loop.fixedBoundaryA),
      fixedBoundaryB: Boolean(loop.fixedBoundaryB),
    });
  }

  // Group coupled closures into supernode blocks via union-find over articulation IDs.
  const nClos = eligible.length;
  const ufParent = Array.from({ length: nClos }, (_, i) => i);
  const find = (x) => {
    let r = x;
    while (ufParent[r] !== r) r = ufParent[r];
    while (ufParent[x] !== r) {
      const nxt = ufParent[x];
      ufParent[x] = r;
      x = nxt;
    }
    return r;
  };
  const unite = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) ufParent[Math.max(ra, rb)] = Math.min(ra, rb);
  };

  const firstByArt = new Map();
  for (let i = 0; i < nClos; i++) {
    const c = eligible[i];
    for (const a of [c.artA, c.artB]) {
      if (a < 0) continue;
      if (firstByArt.has(a)) unite(firstByArt.get(a), i);
      else firstByArt.set(a, i);
    }
  }

  const groupMap = new Map();
  for (let i = 0; i < nClos; i++) {
    const root = find(i);
    if (!groupMap.has(root)) groupMap.set(root, []);
    groupMap.get(root).push(i);
  }

  // Build ordered supernode blocks.
  const blocks = [];
  const closureToBlock = new Array(nClos).fill(-1);
  const closureRowInBlock = new Array(nClos).fill(0);
  const closureGlobalRow = new Array(nClos).fill(0);
  const blockClosureOrder = [];

  let totalRows = 0;
  let maxBlockRows = 0;
  let maxBlockDofs = 0;
  const overflowBlocks = [];

  for (const memberIndices of groupMap.values()) {
    const blockId = blocks.length;
    const artSet = new Set();
    let rowCount = 0;
    const closureStart = blockClosureOrder.length;
    const rowStart = totalRows;

    for (const ci of memberIndices) {
      const c = eligible[ci];
      if (c.artA >= 0) artSet.add(c.artA);
      if (c.artB >= 0) artSet.add(c.artB);
      closureToBlock[ci] = blockId;
      closureRowInBlock[ci] = rowCount;
      closureGlobalRow[ci] = totalRows;
      rowCount += c.rows;
      totalRows += c.rows;
      blockClosureOrder.push(ci);
    }

    const artIds = [...artSet].sort((a, b) => a - b);
    const primaryArt = artIds[0];
    let dofStart = 0;
    let dofCount = 0;
    if (artList.length > 0) {
      dofStart = artList[primaryArt]?.dofStart ?? 0;
      for (const a of artIds) dofCount += artList[a]?.dofCount ?? 0;
    }

    const useWorkgroupSRAM = rowCount > smallBlockMax;
    if (rowCount > maxBlockRowsCap) overflowBlocks.push(blockId);
    if (rowCount > maxBlockRows) maxBlockRows = rowCount;
    if (dofCount > maxBlockDofs) maxBlockDofs = dofCount;

    blocks.push({
      id: blockId,
      artId: primaryArt,
      artIds,
      closureStart,
      closureCount: memberIndices.length,
      closureIndices: memberIndices.slice(),
      rowStart,
      rowCount,
      dofStart,
      dofCount,
      useWorkgroupSRAM,
    });
  }

  // Pack static GPU descriptor buffers.
  // closureDescF: 6 vec4f (24 floats) per closure.
  const nClosPadded = Math.max(nClos, 1);
  const nBlocksPadded = Math.max(blocks.length, 1);
  const closureDescF = new Float32Array(nClosPadded * 24);
  const closureDescU = new Uint32Array(nClosPadded * 4);
  const blockDescU = new Uint32Array(nBlocksPadded * 8);
  const blockOrderU = new Uint32Array(nClosPadded);
  const directFactoredArtMask = new Uint32Array(Math.max(artList.length, 1));

  for (let i = 0; i < nClos; i++) {
    const c = eligible[i];
    const f = i * 24;
    const flags =
      (c.fixedBoundaryA ? 4 : 0) |
      (c.fixedBoundaryB ? 8 : 0) |
      (c.resistsRotation ? 16 : 0);

    // vec4 0: parentLink, childLink, artA, artB (for mimic: followerDof, leaderDof, artA, artB)
    if (c.kind === CLOSURE_KIND.MIMIC) {
      closureDescF[f + 0] = c.followerDof;
      closureDescF[f + 1] = c.leaderDof;
    } else {
      closureDescF[f + 0] = c.parentLink;
      closureDescF[f + 1] = c.childLink;
    }
    closureDescF[f + 2] = c.artA;
    closureDescF[f + 3] = c.artB;

    // vec4 1: rA.xyz, kind
    closureDescF[f + 4] = c.rA[0];
    closureDescF[f + 5] = c.rA[1];
    closureDescF[f + 6] = c.rA[2];
    closureDescF[f + 7] = c.kind;

    // vec4 2: rB.xyz, restLength (or c0 for mimic)
    closureDescF[f + 8] = c.rB[0];
    closureDescF[f + 9] = c.rB[1];
    closureDescF[f + 10] = c.rB[2];
    closureDescF[f + 11] = c.kind === CLOSURE_KIND.MIMIC ? c.c0 : c.restLength;

    // vec4 3: axisA.xyz, compliance
    closureDescF[f + 12] = c.axisA[0];
    closureDescF[f + 13] = c.axisA[1];
    closureDescF[f + 14] = c.axisA[2];
    closureDescF[f + 15] = c.compliance;

    // vec4 4: axisB (hinge) or restRotation (weld/prismatic) or [relInertia, relDamping, 0, 0] (damped ball) or (_, _, _, c1 for mimic)
    if (c.kind === CLOSURE_KIND.FIXED || c.kind === CLOSURE_KIND.PRISMATIC) {
      closureDescF[f + 16] = c.restRotation[0];
      closureDescF[f + 17] = c.restRotation[1];
      closureDescF[f + 18] = c.restRotation[2];
      closureDescF[f + 19] = c.restRotation[3];
    } else if (c.resistsRotation) {
      closureDescF[f + 16] = c.relativeInertia;
      closureDescF[f + 17] = c.relativeDamping;
      closureDescF[f + 18] = 0;
      closureDescF[f + 19] = 0;
    } else if (c.kind === CLOSURE_KIND.MIMIC) {
      closureDescF[f + 16] = 0;
      closureDescF[f + 17] = 0;
      closureDescF[f + 18] = 0;
      closureDescF[f + 19] = c.c1;
    } else {
      closureDescF[f + 16] = c.axisB[0];
      closureDescF[f + 17] = c.axisB[1];
      closureDescF[f + 18] = c.axisB[2];
      closureDescF[f + 19] = 0;
    }

    // vec4 5: targetLinear.xyz, flags
    closureDescF[f + 20] = c.targetLinear[0];
    closureDescF[f + 21] = c.targetLinear[1];
    closureDescF[f + 22] = c.targetLinear[2];
    closureDescF[f + 23] = flags;

    // closureDescU: [blockId, rowOffsetInBlock, rowCount, globalRowStart]
    const u = i * 4;
    closureDescU[u + 0] = closureToBlock[i];
    closureDescU[u + 1] = closureRowInBlock[i];
    closureDescU[u + 2] = c.rows;
    closureDescU[u + 3] = closureGlobalRow[i];

    if (c.artA >= 0 && c.artA < directFactoredArtMask.length) directFactoredArtMask[c.artA] = 1;
    if (c.artB >= 0 && c.artB < directFactoredArtMask.length) directFactoredArtMask[c.artB] = 1;
  }

  for (let b = 0; b < blocks.length; b++) {
    const blk = blocks[b];
    const u = b * 8;
    blockDescU[u + 0] = blk.artId;
    blockDescU[u + 1] = blk.closureStart;
    blockDescU[u + 2] = blk.closureCount;
    blockDescU[u + 3] = blk.rowStart;
    blockDescU[u + 4] = blk.rowCount;
    blockDescU[u + 5] = blk.dofStart;
    blockDescU[u + 6] = blk.dofCount;
    blockDescU[u + 7] = blk.useWorkgroupSRAM ? 1 : 0;
  }

  for (let i = 0; i < blockClosureOrder.length; i++) {
    blockOrderU[i] = blockClosureOrder[i];
  }

  const maxBlockRowsPadded = Math.max(maxBlockRows, 1);
  const totalRowsPadded = Math.max(totalRows, 1);
  const nda = Math.max(1, maxBlockDofs, ...artList.map((a) => a.dofCount ?? 0));

  // Runtime workspace sizing inside art[] (in f32 elements).
  const workLayout = {
    jFloats: totalRowsPadded * nda,
    yFloats: totalRowsPadded * nda,
    rhsFloats: totalRowsPadded,
    lamFloats: totalRowsPadded,
    vlamFloats: totalRowsPadded,
    gFloats: nBlocksPadded * maxBlockRowsPadded * maxBlockRowsPadded,
    basisFloats: nClosPadded * 24,
    warmFloats: nClosPadded * 6,
    skipFloats: nClosPadded,
    factoredFloats: nClosPadded,
  };
  const workFloats = Object.values(workLayout).reduce((acc, v) => acc + v, 0);

  const constants = {
    NCLOS: nClos,
    NCLOS_ROWS: totalRows,
    NCLOS_BLOCKS: blocks.length,
    MAX_BLOCK_ROWS: maxBlockRowsPadded,
    CLOS_SMALL_MAX: smallBlockMax,
    CLOS_WARM: warmStart,
    F_CLOS_RANK_FLOOR: rankFloor,
    F_CLOS_CFM: cfm,
    F_CLOS_PIVOT_SHIFT: pivotShift,
    F_CLOS_PHI_MAX: CONNECT_PHI_MAX,
    F_CLOS_ROW_REL_TOL: CONNECT_ROW_REL_TOL,
  };

  return {
    closures: eligible,
    excluded,
    blocks,
    overflowBlocks,
    closureDescF,
    closureDescU,
    blockDescU,
    blockOrderU,
    directFactoredArtMask,
    constants,
    sizes: {
      statFVec4s: nClosPadded * 6,
      statUWords: nClosPadded * 4 + nBlocksPadded * 8 + nClosPadded,
      workFloats,
      workLayout,
    },
  };
}

// ---------------------------------------------------------------------------
// Exact CPU reference rank-floored Cholesky factorization & solve (c5c4e21 / 4de17c4).

function parseSolveOpts(rankFloorOrOpts) {
  if (typeof rankFloorOrOpts === 'number') {
    return { rankFloor: rankFloorOrOpts, cfm: 0, pivotShift: 0 };
  }
  if (rankFloorOrOpts && typeof rankFloorOrOpts === 'object') {
    return {
      rankFloor: rankFloorOrOpts.rankFloor ?? CLOSURE_RANK_FLOOR,
      cfm: rankFloorOrOpts.cfm ?? 0,
      pivotShift: rankFloorOrOpts.pivotShift ?? 0,
    };
  }
  return { rankFloor: CLOSURE_RANK_FLOOR, cfm: 0, pivotShift: 0 };
}

/**
 * Rank-floored Cholesky factorization G = L L^T of an n x n symmetric matrix G (row-major).
 * Rows whose Schur complement falls below max(cfm, |G_aa| * rankFloor) are dropped cleanly
 * (L[a*n + a] = -1, matching steel-metal commit c5c4e21) to prevent float32 roundoff blowup.
 *
 * @param {ArrayLike<number>} G
 * @param {number} n
 * @param {number | { rankFloor?: number, cfm?: number, pivotShift?: number }} [rankFloorOrOpts]
 */
export function factorClosureBlockCPU(G, n, rankFloorOrOpts = CLOSURE_RANK_FLOOR) {
  const { rankFloor, cfm, pivotShift } = parseSolveOpts(rankFloorOrOpts);
  const L = new Float32Array(n * n);

  const attempt = (shift) => {
    L.fill(0);
    const dropped = [];
    let activeCount = 0;

    for (let a = 0; a < n; a++) {
      const rawDiag = G[a * n + a];
      const diagA = rawDiag + cfm + (shift > 0 ? shift * Math.abs(rawDiag) : 0);
      for (let b = 0; b <= a; b++) {
        let sum = a === b ? diagA : 0.5 * (G[a * n + b] + G[b * n + a]);
        for (let k = 0; k < b; k++) {
          sum -= L[a * n + k] * L[b * n + k];
        }
        if (a === b) {
          const floor = Math.max(cfm, Math.abs(diagA) * rankFloor, 1e-30);
          if (Number.isFinite(sum) && diagA > 0 && sum > floor) {
            L[a * n + a] = Math.sqrt(sum);
            activeCount++;
          } else {
            L[a * n + a] = -1;
            dropped.push(a);
          }
        } else if (L[b * n + b] < 0) {
          L[a * n + b] = 0;
        } else {
          L[a * n + b] = sum / L[b * n + b];
        }
      }
    }
    return { activeCount, dropped };
  };

  let res = attempt(0);
  let shifted = false;
  if (pivotShift > 0 && res.activeCount === 0 && n > 0) {
    // Only retry with pivot shift if at least one diagonal was positive.
    let anyPos = false;
    for (let a = 0; a < n; a++) {
      if (G[a * n + a] > 0) {
        anyPos = true;
        break;
      }
    }
    if (anyPos) {
      res = attempt(pivotShift);
      shifted = true;
    }
  }

  return { L, rank: res.activeCount, dropped: res.dropped, shifted };
}

/**
 * Solves G * lambda = rhs via rank-floored Cholesky (G = L L^T).
 * Rank-deficient rows (L_aa < 0) receive lambda_a = 0 without injecting roundoff noise.
 *
 * @param {ArrayLike<number>} G
 * @param {ArrayLike<number>} rhs
 * @param {number} n
 * @param {number | { rankFloor?: number, cfm?: number, pivotShift?: number }} [rankFloorOrOpts]
 */
export function solveClosureBlockCPU(G, rhs, n, rankFloorOrOpts = CLOSURE_RANK_FLOOR) {
  const { L, rank, dropped, shifted } = factorClosureBlockCPU(G, n, rankFloorOrOpts);
  const y = new Float32Array(n);
  const lambda = new Float32Array(n);

  // Forward substitution: L y = rhs
  for (let a = 0; a < n; a++) {
    const diag = L[a * n + a];
    if (diag <= 0) {
      y[a] = 0;
      continue;
    }
    let sum = rhs[a];
    for (let k = 0; k < a; k++) {
      sum -= L[a * n + k] * y[k];
    }
    y[a] = sum / diag;
  }

  // Backward substitution: L^T lambda = y
  for (let a = n - 1; a >= 0; a--) {
    const diag = L[a * n + a];
    if (diag <= 0) {
      lambda[a] = 0;
      continue;
    }
    let sum = y[a];
    for (let k = a + 1; k < n; k++) {
      sum -= L[k * n + a] * lambda[k];
    }
    lambda[a] = sum / diag;
  }

  return { lambda, L, rank, dropped, shifted };
}

// ---------------------------------------------------------------------------
// Closed-loop sleeping misalignment veto & stationary fixed-boundary skip (0d77c88).

function readBodyPose(bodyPoses, bodyIdx) {
  if (bodyIdx < 0 || !bodyPoses) {
    return { p: [0, 0, 0], q: [0, 0, 0, 1] };
  }
  if (Array.isArray(bodyPoses)) {
    const pose = bodyPoses[bodyIdx];
    if (!pose) return { p: [0, 0, 0], q: [0, 0, 0, 1] };
    return {
      p: pose.p ?? pose.pos ?? [0, 0, 0],
      q: pose.q ?? pose.rot ?? [0, 0, 0, 1],
    };
  }
  // Flat typed array in steel-webgpu poses layout: 8 floats per body [px,py,pz,_, qx,qy,qz,qw].
  const o = bodyIdx * 8;
  return {
    p: [bodyPoses[o] ?? 0, bodyPoses[o + 1] ?? 0, bodyPoses[o + 2] ?? 0],
    q: [bodyPoses[o + 4] ?? 0, bodyPoses[o + 5] ?? 0, bodyPoses[o + 6] ?? 0, bodyPoses[o + 7] ?? 1],
  };
}

/**
 * Detailed closed-loop sleep misalignment evaluation matching steel-metal commit 0d77c88:
 * - Veto sleep if any active closure has nonzero targetLinear / targetAngular.
 * - Veto sleep if world-space anchor gap exceeds max(1e-4, linThreshold * dt).
 * - Veto sleep if weld orientation error (2*|qErr.xyz|) or hinge axis misalignment
 *   exceeds max(1e-3, angThreshold * dt) (or hinge axes are anti-parallel).
 *
 * @param {Array<object>} closures
 * @param {Array<object> | Float32Array} bodyPoses
 * @param {number | { pos?: number, ang?: number, linThreshold?: number, angThreshold?: number, dt?: number }} [tol]
 */
export function evaluateClosureSleep(closures = [], bodyPoses = [], tol = {}) {
  let posTol;
  let angTol;
  if (typeof tol === 'number') {
    posTol = tol;
    angTol = tol * 10;
  } else {
    const dt = tol?.dt ?? DEFAULT_DT;
    const linThreshold = tol?.linThreshold ?? DEFAULT_SLEEP_LIN;
    const angThreshold = tol?.angThreshold ?? DEFAULT_SLEEP_ANG;
    posTol = tol?.pos ?? Math.max(1e-4, linThreshold * dt);
    angTol = tol?.ang ?? Math.max(1e-3, angThreshold * dt);
  }
  const posTolSq = posTol * posTol;
  const angTolSq = angTol * angTol;

  const vetoedClosures = [];
  let maxPosErr = 0;
  let maxAngErr = 0;

  for (let i = 0; i < closures.length; i++) {
    const c = closures[i];
    if (!c || c.disabled || c.broken) continue;

    const tLin = c.targetLinear ?? [0, 0, 0];
    const tAng = c.targetAngular ?? [0, 0, 0];
    let veto =
      tLin[0] !== 0 || tLin[1] !== 0 || tLin[2] !== 0 ||
      tAng[0] !== 0 || tAng[1] !== 0 || tAng[2] !== 0;

    const kind = normalizeClosureKind(c);
    if (!veto && kind !== CLOSURE_KIND.MIMIC) {
      const bodyA = c.bodyA ?? -1;
      const bodyB = c.bodyB ?? -1;
      const poseA = readBodyPose(bodyPoses, bodyA);
      const poseB = readBodyPose(bodyPoses, bodyB);
      const rA = c.rA ?? [0, 0, 0];
      const rB = c.rB ?? [0, 0, 0];

      const pA = bodyA >= 0
        ? (() => {
            const rr = qrot(poseA.q, rA);
            return [poseA.p[0] + rr[0], poseA.p[1] + rr[1], poseA.p[2] + rr[2]];
          })()
        : rA;
      const pB = bodyB >= 0
        ? (() => {
            const rr = qrot(poseB.q, rB);
            return [poseB.p[0] + rr[0], poseB.p[1] + rr[1], poseB.p[2] + rr[2]];
          })()
        : rB;

      const dP = [pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2]];

      if (kind === CLOSURE_KIND.DISTANCE) {
        const distErr = Math.abs(norm3(dP) - (c.restLength ?? 0));
        if (distErr > maxPosErr) maxPosErr = distErr;
        if (distErr > posTol) veto = true;
      } else if (kind === CLOSURE_KIND.PRISMATIC) {
        const axisA = qrot(poseA.q, normalize3(c.axisA ?? c.parentAxis ?? [0, 0, 1]));
        const slide = dot3(dP, axisA);
        const perp = [dP[0] - slide * axisA[0], dP[1] - slide * axisA[1], dP[2] - slide * axisA[2]];
        const perpSq = dot3(perp, perp);
        const posErr = Math.sqrt(perpSq);
        if (posErr > maxPosErr) maxPosErr = posErr;
        if (perpSq > posTolSq) {
          veto = true;
        } else {
          const restQ = c.restRotation ?? [0, 0, 0, 1];
          const qErr = qmul(poseB.q, qconj(qmul(poseA.q, restQ)));
          const angErrSq = 4 * (qErr[0] * qErr[0] + qErr[1] * qErr[1] + qErr[2] * qErr[2]);
          const angErr = Math.sqrt(angErrSq);
          if (angErr > maxAngErr) maxAngErr = angErr;
          if (angErrSq > angTolSq) veto = true;
        }
      } else {
        const dPSq = dot3(dP, dP);
        const posErr = Math.sqrt(dPSq);
        if (posErr > maxPosErr) maxPosErr = posErr;
        if (dPSq > posTolSq) {
          veto = true;
        } else if (kind === CLOSURE_KIND.FIXED) {
          const restQ = c.restRotation ?? [0, 0, 0, 1];
          const qErr = qmul(poseB.q, qconj(qmul(poseA.q, restQ)));
          const angErrSq = 4 * (qErr[0] * qErr[0] + qErr[1] * qErr[1] + qErr[2] * qErr[2]);
          const angErr = Math.sqrt(angErrSq);
          if (angErr > maxAngErr) maxAngErr = angErr;
          if (angErrSq > angTolSq) veto = true;
        } else if (kind === CLOSURE_KIND.REVOLUTE) {
          const axisA = qrot(poseA.q, normalize3(c.axisA ?? c.hingeAxisA ?? [0, 0, 1]));
          const axisB = qrot(poseB.q, normalize3(c.axisB ?? c.hingeAxisB ?? [0, 0, 1]));
          const cAxis = cross3(axisA, axisB);
          const cSq = dot3(cAxis, cAxis);
          const angErr = dot3(axisA, axisB) < 0 ? Math.PI : Math.sqrt(cSq);
          if (angErr > maxAngErr) maxAngErr = angErr;
          if (dot3(axisA, axisB) < 0 || cSq > angTolSq) veto = true;
        }
      }
    }

    if (veto) vetoedClosures.push(i);
  }

  return {
    veto: vetoedClosures.length > 0,
    vetoedClosures,
    maxPosErr,
    maxAngErr,
  };
}

/**
 * Returns true if any active loop closure is misaligned beyond tolerance (or has a nonzero target
 * velocity), vetoing sleep for its mechanism (steel-metal commit 0d77c88).
 */
export function shouldVetoClosureSleep(closures, bodyPoses, tol) {
  return evaluateClosureSleep(closures, bodyPoses, tol).veto;
}

/**
 * Returns true when a closure's endpoints are both at rest (asleep or stationary fixed boundary),
 * allowing row emission and direct solve to be skipped (steel-metal commit 0d77c88 P2).
 *
 * @param {object} closure
 * @param {{ asleep: ArrayLike<number|boolean>, fixedBoundary?: ArrayLike<number|boolean>, velocities?: Array<ArrayLike<number>> }} sleepState
 */
export function shouldSkipSleepingClosure(closure, sleepState) {
  if (!closure || !sleepState) return false;
  const artA = closure.artA ?? -1;
  const artB = closure.artB ?? closure.art ?? -1;
  if (artA < 0 && artB < 0) return false;

  const endpointAtRest = (art) => {
    if (art < 0) return true;
    if (sleepState.asleep?.[art]) return true;
    if (!sleepState.fixedBoundary?.[art]) return false;
    const v = sleepState.velocities?.[art];
    if (!v) return true;
    for (let i = 0; i < v.length; i++) {
      if (v[i] !== 0) return false;
    }
    return true;
  };

  return endpointAtRest(artA) && endpointAtRest(artB);
}

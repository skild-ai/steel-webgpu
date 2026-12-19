// GPU-resident Pinch Block helpers, configuration validation, buffer layout,
// and CPU reference implementations (detection + exact Delassus APG solver).
//
// Ported from steel-metal commits:
//   - b667f07 (PR #62): GPU-resident pinch block detection & exact Delassus block solve
//   - f095b8a (PR #71): 4-subgroup G assembly & bank-conflict-free APG
//   - dda8723 (PR #81): Avoid silent solver downgrades for pinchBlocks

export const PINCH_DEFAULTS = Object.freeze({
  KMAX: 64,          // max candidate contacts per world
  KG: 16,            // max contacts per pinch block (48 rows: fits SRAM)
  NB: 48,            // max rows per pinch block (3 * KG)
  MAX_BLOCKS: 4,     // default max pinch blocks per world (KMAX / KG)
  TAU: 0.75,         // normal diagonal share threshold (mass ratio > 3)
  OPPOSE: 0.5,       // Frank-Wolfe convex-hull distance-to-origin threshold (>120 deg)
  FW_STEPS: 8,       // Frank-Wolfe iterations for convex-hull opposition test
  COUPLING: 0.05,    // Delassus off-diagonal coupling threshold |G_pq| / sqrt(G_pp G_qq)
  INNER_MAX: 64,     // APG inner iteration cap per block solve
  TOL: 1e-5,         // velocity-residual convergence tolerance [m/s]
  MAX_DOFS: 1024,    // max DOFs per world supported by pinch blocks
});

function align16(bytes) {
  return Math.max(16, Math.ceil(bytes / 16) * 16);
}

/**
 * Validate solver options for pinch blocks, enforcing the no-silent-downgrade
 * rules from steel-metal commit dda8723.
 *
 * When `pinchBlocks` (or `pinch_blocks`) is enabled, incompatible solver options
 * throw a descriptive Error instead of silently disabling pinch blocks.
 *
 * Optionally accepts topology hints (`articulationCount`, `hasNonFreeArticulation`,
 * `worldDofs`) to report structured active/downgrade diagnostics matching
 * `SteelSolverActiveFeatures`.
 */
export function validatePinchBlockConfig(solverOpts = {}) {
  const opts = solverOpts ?? {};
  const enabled = Boolean(opts.pinchBlocks ?? opts.pinch_blocks ?? false);

  if (!enabled) {
    return {
      active: false,
      disabledReason: 'disabled by pinchBlocks = false',
      downgrades: [],
    };
  }

  // 1. Contact compliance
  const compliance = Boolean(opts.contactCompliance ?? opts.contact_compliance ?? false);
  if (compliance) {
    throw new Error('pinchBlocks is incompatible with contact_compliance');
  }

  // 2. Coupled friction model
  const frictionMode = opts.frictionMode ?? opts.friction_mode ?? 'fixed_normal';
  const coupledMode = opts.coupledMode ?? 0;
  const isCoupledMode =
    coupledMode !== 0 ||
    (typeof frictionMode === 'string' && frictionMode !== 'fixed_normal') ||
    (typeof frictionMode === 'number' && frictionMode !== 0);
  if (isCoupledMode) {
    throw new Error(
      `pinchBlocks requires a decoupled friction model (incompatible with friction_mode=${String(frictionMode)})`,
    );
  }

  // 3. Contact adhesion
  const adhesive = Boolean(
    opts.contactAdhesion ?? opts.contact_adhesion ?? opts.adhesive ?? opts.adhesion ?? false,
  );
  if (adhesive) {
    throw new Error('pinchBlocks is incompatible with contact adhesion');
  }

  // 4. Angular / torsional-rolling friction
  const angular = Boolean(
    opts.enableTorsionalRollingFriction ??
      opts.enable_torsional_rolling_friction ??
      opts.angularFriction ??
      opts.angular ??
      false,
  );
  if (angular) {
    throw new Error('pinchBlocks is incompatible with angular or torsional contact friction');
  }

  // 5. Articulated contact torsion (shared Coulomb budget)
  const torsion = Boolean(
    opts.torsion ??
      opts.contactTorsion ??
      opts.contact_torsion ??
      opts.hasTorsion ??
      (typeof opts.torsionRadius === 'number' && opts.torsionRadius > 0),
  );
  if (torsion) {
    throw new Error(
      'pinchBlocks is incompatible with articulated contact torsion (shared Coulomb budget)',
    );
  }

  // 6. World DOF cap
  if (opts.worldDofs !== undefined && opts.worldDofs > PINCH_DEFAULTS.MAX_DOFS) {
    throw new Error(
      `pinchBlocks supports at most ${PINCH_DEFAULTS.MAX_DOFS} DOFs per world (got ${opts.worldDofs})`,
    );
  }

  // Optional topology checks (reported as explicit downgrades, never silent).
  let disabledReason = null;
  if (opts.worldDofs !== undefined && opts.worldDofs <= 0) {
    disabledReason = 'model has no degrees of freedom';
  } else if (opts.articulationCount !== undefined && opts.articulationCount < 1) {
    disabledReason = 'requires at least one articulation';
  } else if (
    opts.maxArtsInWorld !== undefined &&
    opts.maxArtsInWorld < 2
  ) {
    disabledReason = `requires at least 2 articulations per world (found ${opts.maxArtsInWorld})`;
  } else if (opts.hasNonFreeArticulation === false) {
    disabledReason = 'requires at least one non-free articulation';
  }

  if (disabledReason !== null) {
    return {
      active: false,
      disabledReason,
      downgrades: [`pinchBlocks: ${disabledReason}`],
    };
  }

  return {
    active: true,
    disabledReason: null,
    downgrades: [],
  };
}

/**
 * Compute WGSL constants and GPU storage buffer byte sizes for pinch block
 * detection, Delassus matrix G, RHS, warm/solution impulses, and contact ownership.
 *
 * Buffers:
 *  - `pinchU` (`array<u32>`, binding 15): metadata, block offsets, row IDs, directions,
 *    64-bit patch masks (split into lo/hi u32), and per-contact ownership flags.
 *  - `pinchF` (`array<f32>`, binding 16): per-row mu, regularization creg, per-block
 *    Lipschitz L, assembled Delassus matrices G, RHS vector, warm impulses, and solved impulses.
 */
export function pinchBufferLayout(
  maxPinchBlocks = PINCH_DEFAULTS.MAX_BLOCKS,
  maxBlockContacts = PINCH_DEFAULTS.KG,
  maxContacts = 1024,
) {
  if (!Number.isInteger(maxPinchBlocks) || maxPinchBlocks < 1) {
    throw new Error(`maxPinchBlocks must be a positive integer (got ${maxPinchBlocks})`);
  }
  if (!Number.isInteger(maxBlockContacts) || maxBlockContacts < 1) {
    throw new Error(`maxBlockContacts must be a positive integer (got ${maxBlockContacts})`);
  }
  if (!Number.isInteger(maxContacts) || maxContacts < 1) {
    throw new Error(`maxContacts must be a positive integer (got ${maxContacts})`);
  }

  const PINCH_MAX_BLOCKS = maxPinchBlocks;
  const PINCH_KG = maxBlockContacts;
  const PINCH_NB = 3 * PINCH_KG;
  const PINCH_KMAX = Math.max(PINCH_DEFAULTS.KMAX, PINCH_MAX_BLOCKS * PINCH_KG);
  const PINCH_MAX_ROWS = 3 * PINCH_KMAX;
  const PINCH_GCAP = PINCH_MAX_BLOCKS * PINCH_NB * PINCH_NB;
  // Shared memory matrix capacity: stride-33 transposed for n <= 32, or NB * NB for n <= 48.
  const PINCH_SHG = Math.max(32 * 33, PINCH_NB * PINCH_NB);

  // pinchU (u32) layout
  let uOff = 0;
  const PINCH_U_META = uOff;      uOff += 4;                        // [0]=ng, [1]=status, [2]=totalRows, [3]=candCount
  const PINCH_U_GS = uOff;        uOff += PINCH_MAX_BLOCKS + 1;     // prefix sum of row counts per block
  const PINCH_U_GOFF = uOff;      uOff += PINCH_MAX_BLOCKS + 1;     // prefix sum of G matrix float offsets
  const PINCH_U_ROWID = uOff;     uOff += PINCH_MAX_ROWS;           // contact row index in rows[]
  const PINCH_U_DIR = uOff;       uOff += PINCH_MAX_ROWS;           // 0=n, 1=t1, 2=t2
  const PINCH_U_PATCH_LO = uOff;  uOff += PINCH_MAX_ROWS;           // lower 32 bits of pooled patch load mask
  const PINCH_U_PATCH_HI = uOff;  uOff += PINCH_MAX_ROWS;           // upper 32 bits of pooled patch load mask
  const PINCH_U_OWNED = uOff;     uOff += maxContacts;              // 1u if contact row is owned by a pinch block
  const pinchUWords = uOff;
  const pinchUBytes = align16(pinchUWords * 4);

  // pinchF (f32) layout
  let fOff = 0;
  const PINCH_F_MU = fOff;        fOff += PINCH_MAX_ROWS;           // >=0 normal mu, <0 -(nSlot+1) tangent parent
  const PINCH_F_CREG = fOff;      fOff += PINCH_MAX_ROWS;           // effective diagonal regularization
  const PINCH_F_L = fOff;         fOff += PINCH_MAX_BLOCKS;         // per-block Lipschitz constant L
  const PINCH_F_RHS = fOff;       fOff += PINCH_MAX_ROWS;           // evaluated RHS / free velocity u
  const PINCH_F_LAM0 = fOff;      fOff += PINCH_MAX_ROWS;           // warm / starting impulse
  const PINCH_F_LAM = fOff;       fOff += PINCH_MAX_ROWS;           // solved impulse
  const PINCH_F_G = fOff;         fOff += PINCH_GCAP;               // packed Delassus matrices G
  const pinchFFloats = fOff;
  const pinchFBytes = align16(pinchFFloats * 4);

  const constants = {
    PINCH_BLOCKS: 1,
    PINCH_MAX_BLOCKS,
    PINCH_KMAX,
    PINCH_KG,
    PINCH_NB,
    PINCH_MAX_ROWS,
    PINCH_GCAP,
    PINCH_SHG,
    PINCH_FW_STEPS: PINCH_DEFAULTS.FW_STEPS,
    PINCH_INNER_MAX: PINCH_DEFAULTS.INNER_MAX,
    F_PINCH_TAU: PINCH_DEFAULTS.TAU,
    F_PINCH_OPPOSE: PINCH_DEFAULTS.OPPOSE,
    F_PINCH_COUPLING: PINCH_DEFAULTS.COUPLING,
    F_PINCH_TOL: PINCH_DEFAULTS.TOL,
    PINCH_U_META,
    PINCH_U_GS,
    PINCH_U_GOFF,
    PINCH_U_ROWID,
    PINCH_U_DIR,
    PINCH_U_PATCH_LO,
    PINCH_U_PATCH_HI,
    PINCH_U_OWNED,
    PINCH_F_MU,
    PINCH_F_CREG,
    PINCH_F_L,
    PINCH_F_RHS,
    PINCH_F_LAM0,
    PINCH_F_LAM,
    PINCH_F_G,
  };

  return {
    constants,
    buffers: {
      pinchU: {
        binding: 15,
        words: pinchUWords,
        bytes: pinchUBytes,
      },
      pinchF: {
        binding: 16,
        floats: pinchFFloats,
        bytes: pinchFBytes,
      },
    },
    sizes: {
      metaBytes: 4 * 4,
      delassusGBytes: PINCH_GCAP * 4,
      rhsBytes: PINCH_MAX_ROWS * 4,
      warmImpulseBytes: PINCH_MAX_ROWS * 4,
      solvedImpulseBytes: PINCH_MAX_ROWS * 4,
      ownedMaskBytes: maxContacts * 4,
      pinchUBytes,
      pinchFBytes,
      totalBytes: pinchUBytes + pinchFBytes,
    },
  };
}

// ---------------------------------------------------------------------------
// 3D vector & rigid-body response helpers for CPU reference detector
// ---------------------------------------------------------------------------

function v3(v) {
  if (!v) return [0, 0, 0];
  return [v[0] ?? 0, v[1] ?? 0, v[2] ?? 0];
}
function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(a) {
  return Math.hypot(a[0], a[1], a[2]);
}
function normalize3(a) {
  const l = norm3(a);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1];
}

function bodyInvMass(body) {
  if (!body || body.isStatic || body.kind === 0) return 0;
  if (typeof body.invMass === 'number') return Math.max(0, body.invMass);
  if (typeof body.mass === 'number' && body.mass > 0 && Number.isFinite(body.mass)) {
    return 1 / body.mass;
  }
  return 0;
}

function mulInvInertia(body, v) {
  if (!body || body.isStatic || body.kind === 0) return [0, 0, 0];
  const invI = body.invInertia;
  if (typeof invI === 'number') {
    return [invI * v[0], invI * v[1], invI * v[2]];
  }
  if (Array.isArray(invI) || ArrayBuffer.isView(invI)) {
    if (invI.length === 3) {
      return [invI[0] * v[0], invI[1] * v[1], invI[2] * v[2]];
    }
    if (invI.length === 9) {
      return [
        invI[0] * v[0] + invI[1] * v[1] + invI[2] * v[2],
        invI[3] * v[0] + invI[4] * v[1] + invI[5] * v[2],
        invI[6] * v[0] + invI[7] * v[1] + invI[8] * v[2],
      ];
    }
  }
  // Fallback: isotropic sphere-like inertia from invMass if not specified.
  const im = bodyInvMass(body);
  return [im * v[0], im * v[1], im * v[2]];
}

function isBodyFree(body) {
  if (!body || body.isStatic || body.kind === 0) return false;
  if (body.isFree !== undefined) return Boolean(body.isFree);
  if (body.kind !== undefined) return body.kind === 1;
  return bodyInvMass(body) > 0;
}

function leverArm(contact, body, side) {
  const explicit = side === 0 ? contact.ra : contact.rb;
  if (explicit) return v3(explicit);
  if (contact.point && body?.com) return sub3(v3(contact.point), v3(body.com));
  if (contact.point && body?.pos) return sub3(v3(contact.point), v3(body.pos));
  return [0, 0, 0];
}

function bodyNormalDiag(body, r, n) {
  const im = bodyInvMass(body);
  if (im <= 0) return 0;
  const rxn = cross3(r, n);
  const irxn = mulInvInertia(body, rxn);
  return im + dot3(rxn, irxn);
}

function bodyPairCrossDiag(body, rP, nP, rQ, nQ) {
  const im = bodyInvMass(body);
  if (im <= 0) return 0;
  const rxnP = cross3(rP, nP);
  const rxnQ = cross3(rQ, nQ);
  const irxnQ = mulInvInertia(body, rxnQ);
  return im * dot3(nP, nQ) + dot3(rxnP, irxnQ);
}

function ufFind(uf, x) {
  while (uf[x] !== x) {
    uf[x] = uf[uf[x]];
    x = uf[x];
  }
  return x;
}

/**
 * 8-step Frank-Wolfe convex-hull distance-to-origin test (`_hull_distance` from newton#58 / PinchBlockCore.metal).
 * Returns the minimum Euclidean distance from the origin to the convex hull of `normals`.
 */
export function frankWolfeHullDistance(normals, steps = PINCH_DEFAULTS.FW_STEPS) {
  if (!normals || normals.length === 0) return Infinity;
  let v = v3(normals[0]);
  for (let step = 0; step <= steps; step++) {
    let best = Infinity;
    let nbest = v;
    for (let i = 0; i < normals.length; i++) {
      const n = normals[i];
      const d = dot3(v, n);
      if (d < best) {
        best = d;
        nbest = n;
      }
    }
    if (step === steps || dot3(v, v) - best <= 1e-7) break;
    const dv = sub3(nbest, v);
    const dd = dot3(dv, dv);
    if (dd <= 0) break;
    const t = Math.max(0, Math.min(1, -dot3(v, dv) / dd));
    v = [v[0] + t * dv[0], v[1] + t * dv[1], v[2] + t * dv[2]];
  }
  return norm3(v);
}

/**
 * CPU reference pinch block detector matching `PinchBlockCore.metal` + `PinchBlocks.metal`.
 *
 * Each contact object should have:
 *   `{ bodyA, bodyB, normal, point?, ra?, rb?, g0?, g1?, mu?, active? }`
 * Each body object should have:
 *   `{ mass?, invMass?, invInertia?, com?, pos?, isStatic?, isFree?, kind? }`
 */
export function detectPinchBlocksCPU(contacts, bodies, opts = {}) {
  const tau = opts.tau ?? PINCH_DEFAULTS.TAU;
  const oppose = opts.oppose ?? PINCH_DEFAULTS.OPPOSE;
  const fwSteps = opts.fwSteps ?? PINCH_DEFAULTS.FW_STEPS;
  const coupling = opts.coupling ?? PINCH_DEFAULTS.COUPLING;
  const maxCandidates = opts.kMax ?? PINCH_DEFAULTS.KMAX;
  const maxBlockContacts = opts.maxBlockContacts ?? PINCH_DEFAULTS.KG;
  const maxBlocks = opts.maxBlocks ?? PINCH_DEFAULTS.MAX_BLOCKS;

  const ownedContacts = new Uint8Array(contacts.length);
  let status = 0;

  // 1. Scan moving-moving contacts where either side holds > tau of normal diagonal.
  const candidates = [];
  for (let cIdx = 0; cIdx < contacts.length; cIdx++) {
    const c = contacts[cIdx];
    if (!c || c.active === false) continue;
    const ba = c.bodyA ?? -1;
    const bb = c.bodyB ?? -1;
    if (ba < 0 || bb < 0 || ba >= bodies.length || bb >= bodies.length) continue;

    const bodyA = bodies[ba];
    const bodyB = bodies[bb];
    const n = normalize3(v3(c.normal));
    const ra = leverArm(c, bodyA, 0);
    const rb = leverArm(c, bodyB, 1);

    const g0 = c.g0 !== undefined ? c.g0 : bodyNormalDiag(bodyA, ra, n);
    const g1 = c.g1 !== undefined ? c.g1 : bodyNormalDiag(bodyB, rb, n);
    const tot = g0 + g1;
    if (!(tot > 0 && g0 > 0 && g1 > 0)) continue;

    let flag = 0;
    if (g0 > tau * tot) flag |= 1;
    if (g1 > tau * tot) flag |= 2;
    if (flag === 0) continue;

    if (candidates.length >= maxCandidates) {
      status |= 4; // candidate overflow
      break;
    }
    candidates.push({
      contactIndex: cIdx,
      flag,
      bodyA: ba,
      bodyB: bb,
      normal: n,
      ra,
      rb,
      diag: tot,
      core: false,
    });
  }

  const k = candidates.length;
  if (k < 2) {
    return { blocks: [], ownedContacts, candidateCount: k, status };
  }

  // 2. 8-step Frank-Wolfe convex-hull opposition test on each flagged body.
  const testedPinched = new Map();
  let anyCore = false;
  for (let p = 0; p < k; p++) {
    const cp = candidates[p];
    for (let side = 0; side < 2; side++) {
      if ((cp.flag & (1 << side)) === 0) continue;
      const bodyId = side === 0 ? cp.bodyA : cp.bodyB;
      let isPinched = testedPinched.get(bodyId);
      if (isPinched === undefined) {
        const bodyNormals = [];
        for (let q = 0; q < k; q++) {
          const cq = candidates[q];
          for (let ys = 0; ys < 2; ys++) {
            if ((cq.flag & (1 << ys)) === 0) continue;
            const by = ys === 0 ? cq.bodyA : cq.bodyB;
            if (by !== bodyId) continue;
            bodyNormals.push(
              ys === 0
                ? cq.normal
                : [-cq.normal[0], -cq.normal[1], -cq.normal[2]],
            );
          }
        }
        const dist = frankWolfeHullDistance(bodyNormals, fwSteps);
        isPinched = bodyNormals.length > 0 && dist < oppose;
        testedPinched.set(bodyId, isPinched);
      }
      if (isPinched) {
        cp.core = true;
        anyCore = true;
      }
    }
  }

  if (!anyCore) {
    return { blocks: [], ownedContacts, candidateCount: k, status };
  }

  // 3. Build Delassus coupling graph & Union-Find components.
  const uf = Array.from({ length: k }, (_, i) => i);
  for (let p = 0; p < k; p++) {
    const cp = candidates[p];
    if (cp.diag <= 0) continue;
    for (let q = p + 1; q < k; q++) {
      const cq = candidates[q];
      if (cq.diag <= 0) continue;
      let gpq = 0;
      if (cp.bodyA === cq.bodyA) {
        gpq += bodyPairCrossDiag(bodies[cp.bodyA], cp.ra, cp.normal, cq.ra, cq.normal);
      }
      if (cp.bodyA === cq.bodyB) {
        gpq -= bodyPairCrossDiag(bodies[cp.bodyA], cp.ra, cp.normal, cq.rb, cq.normal);
      }
      if (cp.bodyB === cq.bodyA) {
        gpq -= bodyPairCrossDiag(bodies[cp.bodyB], cp.rb, cp.normal, cq.ra, cq.normal);
      }
      if (cp.bodyB === cq.bodyB) {
        gpq += bodyPairCrossDiag(bodies[cp.bodyB], cp.rb, cp.normal, cq.rb, cq.normal);
      }
      const denom = Math.sqrt(cp.diag * cq.diag);
      if (denom > 1e-20 && Math.abs(gpq) >= coupling * denom) {
        const rp = ufFind(uf, p);
        const rq = ufFind(uf, q);
        if (rp !== rq) {
          if (rp < rq) uf[rq] = rp;
          else uf[rp] = rq;
        }
      }
    }
  }

  // 4. Collect connected components, attach static contacts of pinched free bodies, split <= maxBlockContacts.
  const blocks = [];
  for (let root = 0; root < k; root++) {
    if (ufFind(uf, root) !== root) continue;
    const compContacts = [];
    const compBodies = new Set();
    const pinchedBodies = new Set();
    let hasCore = false;

    for (let p = 0; p < k; p++) {
      if (ufFind(uf, p) !== root) continue;
      const cp = candidates[p];
      compContacts.push(cp.contactIndex);
      compBodies.add(cp.bodyA);
      compBodies.add(cp.bodyB);
      if (cp.core) {
        hasCore = true;
        if (testedPinched.get(cp.bodyA)) pinchedBodies.add(cp.bodyA);
        if (testedPinched.get(cp.bodyB)) pinchedBodies.add(cp.bodyB);
      }
    }

    if (compContacts.length < 2 || !hasCore) continue;
    if (compContacts.length > maxBlockContacts) status |= 1;

    // Attach static-geometry contacts of any pinched free body in this component.
    let hasFree = false;
    for (const bId of compBodies) {
      if (isBodyFree(bodies[bId])) {
        hasFree = true;
        break;
      }
    }
    if (hasFree) {
      const seen = new Set(compContacts);
      for (let cIdx = 0; cIdx < contacts.length; cIdx++) {
        if (seen.has(cIdx)) continue;
        const c = contacts[cIdx];
        if (!c || c.active === false) continue;
        const ba = c.bodyA ?? -1;
        const bb = c.bodyB ?? -1;
        const movA = ba >= 0 && ba < bodies.length && bodyInvMass(bodies[ba]) > 0;
        const movB = bb >= 0 && bb < bodies.length && bodyInvMass(bodies[bb]) > 0;
        if (movA === movB) continue; // must be exactly one moving body + static geometry
        const fb = movA ? ba : bb;
        if (!isBodyFree(bodies[fb]) || !compBodies.has(fb)) continue;
        if (compContacts.length < maxBlockContacts) {
          compContacts.push(cIdx);
          seen.add(cIdx);
        } else {
          status |= 1;
        }
      }
    }

    for (let first = 0; first < compContacts.length; first += maxBlockContacts) {
      if (blocks.length >= maxBlocks) {
        status |= 1;
        break;
      }
      const slice = compContacts.slice(first, first + maxBlockContacts);
      let rowCount = 0;
      for (const cIdx of slice) {
        ownedContacts[cIdx] = 1;
        const mu = contacts[cIdx].mu ?? 0;
        rowCount += mu > 0 ? 3 : 1;
      }
      blocks.push({
        contactIndices: slice,
        pinchedBodies: Array.from(pinchedBodies).sort((a, b) => a - b),
        rowCount,
      });
    }
  }

  return {
    blocks,
    ownedContacts,
    candidateCount: k,
    status,
  };
}

// ---------------------------------------------------------------------------
// CPU reference Lipschitz estimator & exact APG friction-cone solver
// ---------------------------------------------------------------------------

/**
 * 20-step power iteration Lipschitz constant L for symmetric (G + diag(creg)),
 * scaled by 1.25 and capped by the Gershgorin bound (matching `steel_pinch_lipschitz`).
 */
export function estimateLipschitzCPU(G, n, creg = null) {
  if (n <= 0) return 1e-20;
  const v = new Float64Array(n);
  const y = new Float64Array(n);
  for (let a = 0; a < n; a++) {
    v[a] = 1.0 + 0.37 * ((a * 7) % 5);
  }

  let lg = 0;
  for (let a = 0; a < n; a++) {
    let rowSum = creg ? creg[a] : 0;
    const off = a * n;
    for (let b = 0; b < n; b++) {
      rowSum += Math.abs(G[off + b]);
    }
    if (rowSum > lg) lg = rowSum;
  }

  let lmax = 0;
  for (let it = 0; it < 20; it++) {
    let nrm2 = 0;
    for (let a = 0; a < n; a++) {
      let acc = (creg ? creg[a] : 0) * v[a];
      const off = a * n;
      for (let b = 0; b < n; b++) {
        acc += G[off + b] * v[b];
      }
      y[a] = acc;
      nrm2 += acc * acc;
    }
    const nrm = Math.sqrt(nrm2);
    if (!(nrm > 1e-20)) {
      lmax = 0;
      break;
    }
    lmax = nrm;
    const invNrm = 1 / nrm;
    for (let a = 0; a < n; a++) v[a] = y[a] * invNrm;
  }

  lmax = Math.min(1.25 * lmax, lg);
  if (!(lmax > 0)) lmax = lg;
  return Math.max(lmax, 1e-20);
}

/**
 * Exact CPU reference Nesterov Accelerated Projected Gradient (APG) solver on the
 * coupled Delassus Coulomb friction cone:
 *
 *   min  0.5 * lambda^T (G + diag(creg)) lambda + b^T lambda
 *   s.t. lambda_{3c} >= 0,  sqrt(lambda_{3c+1}^2 + lambda_{3c+2}^2) <= mu_c * lambda_{3c}
 *
 * Uses adaptive gradient restart (rdot = grad . (x_next - x) > 0) matching
 * `steel_pinch_apg_solve` in `PinchBlockCore.metal` (b667f07 / f095b8a).
 *
 * @param {Float32Array|Float64Array|number[]|number[][]} G - symmetric n x n Delassus matrix (n = 3 * nContacts)
 * @param {Float32Array|Float64Array|number[]} b - free velocity / RHS vector of length n
 * @param {number|number[]|Float32Array} mu - scalar friction coefficient or per-contact array of length nContacts
 * @param {number} nContacts - number of contacts in the block (n = 3 * nContacts)
 * @param {object} [opts] - { maxIter, tol, creg, lambda0, friction, patchMask }
 */
export function solvePinchBlockAPGCPU(G, b, mu, nContacts, opts = {}) {
  const n = 3 * nContacts;
  if (n <= 0) {
    return {
      lambda: new Float64Array(0),
      iterations: 0,
      converged: true,
      lipschitz: 0,
      residual: 0,
      restarts: 0,
    };
  }

  // Flatten 2D G if provided as array-of-arrays.
  let Gflat;
  if (Array.isArray(G) && Array.isArray(G[0])) {
    Gflat = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) Gflat[i * n + j] = G[i][j];
    }
  } else {
    Gflat = G;
  }

  const maxIter = opts.maxIter ?? PINCH_DEFAULTS.INNER_MAX;
  const tol = opts.tol ?? PINCH_DEFAULTS.TOL;
  const friction = opts.friction ?? true;
  const creg = opts.creg ?? null;
  const patchMask = opts.patchMask ?? null;

  const muPerContact = new Float64Array(nContacts);
  if (typeof mu === 'number') {
    muPerContact.fill(Math.max(0, mu));
  } else {
    for (let c = 0; c < nContacts; c++) {
      muPerContact[c] = Math.max(0, mu[c] ?? 0);
    }
  }

  const l0 = new Float64Array(n);
  if (opts.lambda0) {
    for (let a = 0; a < n; a++) l0[a] = opts.lambda0[a] ?? 0;
  }

  const pinchL = estimateLipschitzCPU(Gflat, n, creg);
  const step = 1 / pinchL;

  const x = new Float64Array(l0);
  const y = new Float64Array(l0);
  const xn = new Float64Array(n);
  const grad = new Float64Array(n);

  let theta = 1.0;
  let iterations = 0;
  let converged = false;
  let restarts = 0;
  let lastResidual = Infinity;

  for (let it = 0; it < maxIter; it++) {
    iterations = it + 1;

    // grad = b + (G + diag(creg)) * y
    for (let a = 0; a < n; a++) {
      let acc = b[a] + (creg ? creg[a] * y[a] : 0);
      const off = a * n;
      for (let j = 0; j < n; j++) {
        acc += Gflat[off + j] * y[j];
      }
      grad[a] = acc;
    }

    // Project normals first so pooled patch anchors can sum all normal loads.
    for (let c = 0; c < nContacts; c++) {
      const a = 3 * c;
      xn[a] = Math.max(y[a] - step * grad[a], 0);
    }

    // Project tangents onto Coulomb disk of radius mu_c * load_c.
    for (let c = 0; c < nContacts; c++) {
      const a = 3 * c;
      const muC = muPerContact[c];
      let t1 = 0;
      let t2 = 0;
      if (friction && muC > 0) {
        let load = xn[a];
        if (patchMask && patchMask[c]) {
          const pm = patchMask[c];
          load = 0;
          for (let j = 0; j < nContacts; j++) {
            if ((pm & (1 << j)) !== 0) load += xn[3 * j];
          }
        }
        const radius = Math.max(muC * load, 0);
        if (radius > 0) {
          t1 = y[a + 1] - step * grad[a + 1];
          t2 = y[a + 2] - step * grad[a + 2];
          const mag = Math.hypot(t1, t2);
          if (mag > radius) {
            const sc = mag > 0 ? radius / mag : 0;
            t1 *= sc;
            t2 *= sc;
          }
        }
      }
      xn[a + 1] = t1;
      xn[a + 2] = t2;
    }

    // Adaptive gradient restart & Nesterov momentum.
    let rdot = 0;
    let moved = 0;
    for (let a = 0; a < n; a++) {
      const dx = xn[a] - x[a];
      rdot += grad[a] * dx;
      const adx = Math.abs(dx);
      if (adx > moved) moved = adx;
    }

    let thetaNext = 0.5 * (-theta * theta + theta * Math.sqrt(theta * theta + 4));
    let beta = (theta * (1 - theta)) / (theta * theta + thetaNext);
    if (rdot > 0) {
      beta = 0;
      thetaNext = 1;
      restarts++;
    }

    for (let a = 0; a < n; a++) {
      y[a] = xn[a] + beta * (xn[a] - x[a]);
      x[a] = xn[a];
    }
    theta = thetaNext;

    lastResidual = moved * pinchL;
    if (lastResidual < tol) {
      converged = true;
      break;
    }
  }

  // Non-finite safeguard: restore starting impulses.
  let anyBad = false;
  for (let a = 0; a < n; a++) {
    if (!Number.isFinite(x[a])) {
      anyBad = true;
      break;
    }
  }
  if (anyBad) {
    x.set(l0);
    converged = false;
  }

  return {
    lambda: x,
    iterations,
    converged,
    lipschitz: pinchL,
    residual: lastResidual,
    restarts,
  };
}

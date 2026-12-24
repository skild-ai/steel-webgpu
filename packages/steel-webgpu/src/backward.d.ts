export declare const ROW_TYPE_CONTACT_NORMAL: number;
export declare const ROW_TYPE_FRICTION_T1: number;
export declare const ROW_TYPE_FRICTION_T2: number;
export declare const ROW_TYPE_CLOSURE: number;
export declare const ROW_TYPE_PINCH_NORMAL: number;
export declare const ROW_TYPE_PINCH_T1: number;
export declare const ROW_TYPE_PINCH_T2: number;

export declare const ACTIVE_INACTIVE: number;
export declare const ACTIVE_NORMAL: number;
export declare const ACTIVE_STICKING: number;
export declare const ACTIVE_SLIDING: number;
export declare const ACTIVE_BILATERAL: number;

export declare const BACKWARD_DEFAULTS: {
  slideTol: number;
  activeTol: number;
  contactImplicitReg: number;
  fallbackReg: number;
  rankTol: number;
  residualTol: number;
};

export interface ContactTapeRecord {
  normal?: ArrayLike<number>;
  t1?: ArrayLike<number>;
  t2?: ArrayLike<number>;
  J_n: ArrayLike<number>;
  J_t1?: ArrayLike<number>;
  J_t2?: ArrayLike<number>;
  lambdaN: number;
  lambdaT?: [number, number] | ArrayLike<number>;
  mu?: number;
  biasN?: number;
  biasT?: [number, number] | ArrayLike<number>;
  regN?: number;
  regT?: number | [number, number];
  diagN?: number;
  diagT?: number | [number, number];
  dbDq0N?: ArrayLike<number>;
  dbDq0T?: [ArrayLike<number> | null, ArrayLike<number> | null];
  pinchGroup?: number;
  loadIndices?: number[];
  forceTangentRows?: boolean;
}

export interface ClosureTapeRecord {
  J: ArrayLike<number>;
  lambda: number;
  bias?: number;
  reg?: number;
  diag?: number;
  dbDq0?: ArrayLike<number>;
}

export interface CableTapeRecord {
  dofOffset?: number;
  extensible?: boolean;
  pLin?: ArrayLike<number>;
  qAng: ArrayLike<number>;
  qRest: ArrayLike<number>;
  rAc?: ArrayLike<number>;
  vLin?: ArrayLike<number>;
  vAng: ArrayLike<number>;
  aLin?: ArrayLike<number>;
  aAng?: ArrayLike<number>;
  keLin?: ArrayLike<number>;
  kdLin?: ArrayLike<number>;
  keAng: ArrayLike<number>;
  kdAng: ArrayLike<number>;
  dt?: number;
}

export interface StepTapeMeta {
  dt?: number;
  nDofs?: number;
  nBodies?: number;
  M?: ArrayLike<number>;
  massDiag?: ArrayLike<number>;
  q0?: ArrayLike<number>;
  qd0?: ArrayLike<number>;
  qdFree?: ArrayLike<number>;
  q1?: ArrayLike<number>;
  qd1?: ArrayLike<number>;
  kp?: ArrayLike<number>;
  kd?: ArrayLike<number>;
  targetQ?: ArrayLike<number>;
  targetQd?: ArrayLike<number>;
  effortLimit?: ArrayLike<number>;
  tau?: ArrayLike<number>;
  bodyPoses0?: ArrayLike<number>;
  bodyVel0?: ArrayLike<number>;
  bodyPoses1?: ArrayLike<number>;
  bodyVel1?: ArrayLike<number>;
  bodyDofOffsets?: ArrayLike<number>;
  contacts?: ContactTapeRecord[];
  closures?: ClosureTapeRecord[];
  pinchBlocks?: Record<string, any>[];
  cables?: CableTapeRecord[];
  integrationMode?: 'semi_implicit' | 'explicit';
  pdMode?: 'implicit' | 'explicit' | 'scaled';
}

export interface StepTape {
  dt: number;
  nDofs: number;
  nBodies: number;
  M: Float64Array;
  q0: Float64Array;
  qd0: Float64Array;
  qdFree: Float64Array;
  q1: Float64Array;
  qd1: Float64Array;
  kp: Float64Array;
  kd: Float64Array;
  targetQ: Float64Array;
  targetQd: Float64Array;
  effortLimit: Float64Array;
  tau: Float64Array;
  bodyPoses0: Float64Array;
  bodyVel0: Float64Array;
  bodyPoses1: Float64Array;
  bodyVel1: Float64Array;
  bodyDofOffsets: Int32Array | null;
  contacts: ContactTapeRecord[];
  closures: ClosureTapeRecord[];
  pinchBlocks: Record<string, any>[];
  cables: CableTapeRecord[];
  integrationMode: 'semi_implicit' | 'explicit';
  pdMode: 'implicit' | 'explicit' | 'scaled';
}

export interface UpstreamGrad {
  dq1?: ArrayLike<number>;
  dqd1?: ArrayLike<number>;
  dlambda?: ArrayLike<number>;
}

export interface BackwardOptions {
  slideTol?: number;
  activeTol?: number;
  contactImplicitReg?: number;
  fallbackReg?: number;
  rankTol?: number;
  residualTol?: number;
}

export interface BackwardDiagnostics {
  activeCount: number;
  rank: number;
  usedFallback: boolean;
  residual: number;
  classifications: Int32Array;
}

export interface BackwardStepResult {
  dq0: Float64Array;
  dqd0: Float64Array;
  dtau: Float64Array;
  dTargetQ: Float64Array;
  dTargetQd: Float64Array;
  dBodyWrench: Float64Array;
  dbias: Float64Array;
  diagnostics: BackwardDiagnostics;
}

export interface TerminalGrad {
  dq?: ArrayLike<number>;
  dqd?: ArrayLike<number>;
  stepGrads?: Array<{ dq?: ArrayLike<number>; dqd?: ArrayLike<number>; dlambda?: ArrayLike<number> } | null>;
}

export interface BackwardRolloutResult {
  dq0: Float64Array;
  dqd0: Float64Array;
  dtau: Float64Array[];
  dTargetQ: Float64Array[];
  dTargetQd: Float64Array[];
  dBodyWrench: Float64Array[];
  diagnostics: BackwardDiagnostics[];
}

export declare function solveSPD(A: ArrayLike<number>, b: ArrayLike<number>, n: number): Float64Array;
export declare function solvePivotedQR(
  M: ArrayLike<number>,
  b: ArrayLike<number>,
  n: number,
  rankTol?: number,
): { x: Float64Array; rank: number; residual: number; normM: number };
export declare function solveDampedNormalEq(M: ArrayLike<number>, b: ArrayLike<number>, n: number, damping: number): Float64Array;

export declare function rodCableResidual(cable: CableTapeRecord): Float64Array;
export declare function rodCableResidualDtheta(cable: CableTapeRecord, dtheta: ArrayLike<number>): Float64Array;
export declare function rodCableJacobians(cable: CableTapeRecord): {
  dR_dq: Float64Array;
  dR_dv: Float64Array;
  dR_da: Float64Array;
};
export declare function rodCableResidualVJP(cable: CableTapeRecord, dR: ArrayLike<number>): { dq: Float64Array; dv: Float64Array; da: Float64Array };

export declare function createStepTape(meta?: StepTapeMeta): StepTape;
export declare function backwardStepCPU(tape: StepTape, upstreamGrad?: UpstreamGrad, opts?: BackwardOptions): BackwardStepResult;
export declare function backwardRolloutCPU(tapes: StepTape[], terminalGrad?: TerminalGrad, opts?: BackwardOptions): BackwardRolloutResult;

export declare function tapeBufferLayout(
  maxSteps?: number,
  maxContacts?: number,
  maxDofs?: number,
  maxBodies?: number,
  angular?: boolean,
): {
  constants: Record<string, number>;
  buffers: {
    tapeF: { group: number; binding: number; count: number; bytes: number };
    tapeU: { group: number; binding: number; count: number; bytes: number };
    adjointF: { group: number; binding: number; count: number; bytes: number };
  };
  sizes: {
    tapeFBytes: number;
    tapeUBytes: number;
    adjointFBytes: number;
    totalBytes: number;
  };
};

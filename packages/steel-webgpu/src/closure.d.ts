export declare const CLOSURE_KIND: Record<string, number>;
export declare const CLOSURE_TYPE: Record<string, number>;
export declare const CLOSURE_RANK_FLOOR: number;
export declare const CLOSURE_SMALL_BLOCK_MAX: number;
export declare function buildClosurePlan(
  loops: Record<string, any>[],
  arts: Record<string, any>[],
  opts?: Record<string, any>,
): {
  closures: any[];
  blocks: any[];
  excluded: { index: number; reason: string }[];
  closureDescF: Float32Array;
  closureDescU: Uint32Array;
  blockDescU: Uint32Array;
  blockOrderU: Uint32Array;
  directFactoredArtMask: Uint32Array;
  constants: Record<string, number>;
  sizes: Record<string, any>;
};
export declare function factorClosureBlockCPU(G: ArrayLike<number>, n: number, rankFloorOrOpts?: number | Record<string, any>): any;
export declare function solveClosureBlockCPU(
  G: ArrayLike<number>,
  rhs: ArrayLike<number>,
  n: number,
  rankFloorOrOpts?: number | Record<string, any>,
): { lambda: Float32Array; L: Float32Array; dropped: number[]; droppedRows?: number[]; rank: number; shifted: boolean; residual: number };
export declare function shouldVetoClosureSleep(closures: any[], bodyPoses: any, tol?: Record<string, any>): boolean;
export declare function evaluateClosureSleep(closures: any[], bodyPoses: any, tol?: Record<string, any>): any;
export declare function shouldSkipSleepingClosure(closure: any, sleepState: any): boolean;

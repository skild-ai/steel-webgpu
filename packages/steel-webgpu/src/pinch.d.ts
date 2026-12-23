export declare const PINCH_DEFAULTS: Record<string, number>;
export declare function validatePinchBlockConfig(solverOpts: Record<string, any>): {
  active: boolean;
  disabledReason: string | null;
  downgrades: string[];
};
export declare function pinchBufferLayout(
  maxPinchBlocks?: number,
  maxBlockContacts?: number,
  maxContacts?: number,
): {
  constants: Record<string, number>;
  buffers: {
    pinchU: { binding: number; bytes: number; count: number };
    pinchF: { binding: number; bytes: number; count: number };
  };
  sizes: {
    pinchUBytes: number;
    pinchFBytes: number;
    totalBytes: number;
    delassusGBytes: number;
  };
};
export declare function frankWolfeHullDistance(normals: number[][], steps?: number): number;
export declare function detectPinchBlocksCPU(contacts: any[], bodies: any[], opts?: Record<string, any>): any;
export declare function estimateLipschitzCPU(G: ArrayLike<number>, n: number, creg?: number): number;
export declare function solvePinchBlockAPGCPU(
  G: ArrayLike<number>,
  b: ArrayLike<number>,
  mu: number | ArrayLike<number>,
  nContacts: number,
  opts?: Record<string, any>,
): { lambda: Float32Array; iterations: number; converged: boolean; residual: number; lipschitz: number };

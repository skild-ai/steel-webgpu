export declare const SDF_BRICK_SIZE: number;
export declare const SDF_BRICK_DIM: number;
export declare const SDF_EMPTY_BRICK: number;
export interface CookedMeshSDF {
  center: [number, number, number];
  origin: [number, number, number];
  size: [number, number, number];
  lower?: [number, number, number];
  upper?: [number, number, number];
  voxelSize: number;
  cellSize: [number, number, number];
  invVoxelSize?: [number, number, number];
  dims: [number, number, number];
  coarseDims: [number, number, number];
  brickDims: [number, number, number];
  activeBrickCount: number;
  totalBrickCount: number;
  sparsity?: number;
  brickTable: Uint32Array;
  contactEdges: any[];
  packedFloats: Float32Array;
  packedTable: Uint32Array;
  packedEdges: Float32Array;
  edgeCount: number;
  coarseDistances: Float32Array;
  brickDistances: Float32Array;
}
export declare function cookBrickSparseMeshSDF(
  vertices: ArrayLike<number> | number[][],
  indices: ArrayLike<number> | number[][],
  opts?: { resolution?: number; margin?: number; padding?: number; narrowBandVoxels?: number; maxEdgeAngleCos?: number },
): CookedMeshSDF;
export declare function loadPreCookedMeshSDF(
  sc: {
    center: [number, number, number];
    size: [number, number, number];
    origin: [number, number, number];
    cell_size?: [number, number, number];
    voxel_size?: number;
    dims: [number, number, number];
    floats: { off: number; n: number };
    table: { off: number; n: number };
    edges: { off: number; n: number };
    edge_count?: number;
  },
  f32: (r: { off: number; n: number }) => Float32Array,
  u32: (r: { off: number; n: number }) => Uint32Array,
): CookedMeshSDF;
export declare function sampleBrickSparseSDF(
  sdf: CookedMeshSDF,
  p: ArrayLike<number>,
  opts?: { clamped?: boolean },
): { distance: number; gradient: [number, number, number]; insideGrid: boolean };
export declare function buildHullVertexAdjacency(hull: Record<string, any>): {
  nv: number;
  offsets: Uint32Array;
  ranges: Uint32Array;
  neighbors: Uint32Array;
  seed: number;
};

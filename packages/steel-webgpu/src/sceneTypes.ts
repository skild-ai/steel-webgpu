export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
/** Position then quaternion (x, y, z, w). */
export type Transform = [...Vec3, ...Quat];

export interface BinRange {
  off: number;
  n: number;
}

export interface HullRef {
  verts: BinRange;
  face_start: BinRange;
  face_verts: BinRange;
  nf: number;
}

/** A visual mesh stored in scene.bin. */
export interface BinMeshRef {
  v: BinRange;
  i: BinRange;
  uv?: BinRange;
  texture?: string;
  file?: undefined;
  crease?: boolean;
}

/**
 * A visual mesh in a shared file (path relative to the scene folder), stored once by content: `nv` float32 positions,
 * then `ni` indices, then, 4-byte aligned, `nv` float32 UV pairs when `uv` is set.
 */
export interface FileMeshRef {
  file: string;
  nv: number;
  ni: number;
  index: 'u16' | 'u32';
  uv: boolean;
  texture?: string;
  /** Vertices are shared across hard edges, so normals split at creases. */
  crease?: boolean;
}

export type MeshRef = BinMeshRef | FileMeshRef;

export interface VisualMeshData {
  pos: Float32Array;
  idx: Uint16Array | Uint32Array;
  uv: Float32Array | null;
}

export interface VisualJson {
  body: number;
  mesh?: MeshRef;
  hull?: HullRef;
  color: Vec3;
  xf: Transform;
  opacity?: number;
}

export interface CollisionMeshRef {
  v: BinRange;
  i: BinRange;
  nv: number;
  nt: number;
}

export interface PreCookedSdfJson {
  center: Vec3;
  size: Vec3;
  origin: Vec3;
  cell_size: Vec3;
  voxel_size: number;
  dims: [number, number, number];
  floats: BinRange;
  table: BinRange;
  edges: BinRange;
  edge_count: number;
}

export interface ShapeJson {
  sid?: number;
  type?: number;
  group?: number;
  body: number;
  xf: Transform;
  color: Vec3;
  mu?: number;
  mu_priority?: number;
  gap?: number;
  restitution?: number;
  mu_torsional?: number;
  mu_rolling?: number;
  condim?: number;
  ke?: number;
  kd?: number;
  torsion_radius?: number;
  world?: number;
  hull?: HullRef;
  mesh?: CollisionMeshRef;
  sdf?: boolean;
  sdf_resolution?: number;
  sdf_margin?: number;
  sdf_cooked?: PreCookedSdfJson;
  prim?: { kind: number; r: number; h: number };
  plane?: unknown;
  visible?: boolean;
}

export interface CableJointJson {
  parent: number;
  child: number;
  X_p?: Transform;
  X_c?: Transform;
  extensible: boolean;
  rest_length: number;
  shear_stiffness?: number;
  shear_damping?: number;
  stretch_stiffness: number;
  stretch_damping: number;
  bend_stiffness: number;
  bend_damping: number;
  twist_stiffness: number;
  twist_damping: number;
  rest_q?: number[];
  rest_rotation?: [number, number, number, number];
  dahl_eps_max?: number;
  dahl_tau?: number;
  label?: string;
}

export interface ActuatorJson {
  name: string;
  joint: number;
  dofIndex: number;
  jointName: string;
  kind: string;
  gear: number;
  controlRange: [number, number] | null;
  forceRange: [number, number] | null;
}

export interface CompareJson {
  option: string;
  off: unknown;
  label: string;
}

export interface SceneInfoJson {
  camera?: { eye: Vec3; target: Vec3 };
  compare?: CompareJson;
  pile_bin_bounds?: [Vec3, Vec3];
}

export interface SceneJson {
  geo_type_names?: { MESH: number; CONVEX_MESH: number; [name: string]: number };
  joint_type_names?: Record<string, number>;
  demo: string;
  fps: number;
  bodies: { count: number; mass?: number[]; inertia?: number[][]; com: Vec3[]; q: Transform[]; label?: string[] };
  joints?: Record<string, unknown>;
  visuals: VisualJson[];
  shapes: ShapeJson[];
  filters?: [number, number][];
  cables?: CableJointJson[];
  rod_anchors?: Record<string, unknown>[];
  rod_clamps?: Record<string, unknown>[];
  actuators?: ActuatorJson[];
  info: SceneInfoJson;
  /** False when the mouse spring may pull nothing in this scene; `'all'` when it may also pull the links of driven articulations. */
  mouse_drag?: boolean | 'all';
}

export interface LoadedScene {
  json: SceneJson;
  base: string;
  bin: ArrayBuffer;
  f32(range: BinRange): Float32Array;
  u32(range: BinRange): Uint32Array;
  /** A visual mesh's positions, indices and UVs, from scene.bin or its shared file. */
  mesh(ref: MeshRef): VisualMeshData;
}

export interface SceneEntry {
  name: string;
  title: string;
  about: string;
  /** The gallery and picker group the scene under this heading. */
  category?: string;
  /** A one-line description for gallery cards. */
  short?: string;
}

import type { ActuatorJson, LoadedScene, Quat, Transform, Vec3 } from './sceneTypes';

export type Vec = ArrayLike<number>;

/** Newton's shape settings; every field is optional. */
export interface ShapeOptions {
  xform?: Transform;
  mass?: number;
  density?: number;
  mu?: number;
  /** Higher priority owns sliding friction. Equal priorities use the scene combine rule. */
  muPriority?: number;
  restitution?: number;
  muTorsional?: number;
  muRolling?: number;
  /** Free contacts: 3 sliding, 4 adds torsion, 6 adds rolling. */
  condim?: 3 | 4 | 6;
  gap?: number;
  ke?: number;
  kd?: number;
  collisionGroup?: number;
  world?: number;
  color?: Vec3;
}

export interface ConvexHullFace {
  n?: Vec3;
  d?: number;
  v: number[];
}

export interface ConvexHullOptions extends ShapeOptions {
  vertices: number[][] | Vec;
  /** Complete authored polygon faces preserved directly instead of rebuilding the hull. */
  faces?: ConvexHullFace[];
  /** CSR authored face planes (4 floats per face: nx, ny, nz, d). */
  facePlanes?: Vec;
  /** CSR authored face vertex starts (nf + 1 entries). */
  faceStart?: Vec;
  /** CSR authored face vertex indices. */
  faceVertices?: Vec;
}

export interface MeshShapeOptions extends ShapeOptions {
  vertices: number[][] | Vec;
  indices: Vec;
  /** Preserve triangle mesh for MeshSDF collision (default true) instead of forcing convex hull. */
  sdf?: boolean;
  sdfResolution?: number;
  sdfMargin?: number;
  scale?: Vec3;
}

export interface CableJointOptions {
  parentXform?: Transform;
  childXform?: Transform;
  extensible?: boolean;
  restLength?: number;
  stretchStiffness?: number;
  stretchDamping?: number;
  bendStiffness?: number;
  bendDamping?: number;
  twistStiffness?: number;
  twistDamping?: number;
  collisionFilterParent?: boolean;
  label?: string;
}

export interface LoopClosureOptions {
  type?: 'spherical' | 'ball' | 'revolute' | 'fixed' | 'prismatic';
  parent?: number;
  child: number;
  parentXform?: Transform;
  childXform?: Transform;
  axis?: Vec3;
  label?: string;
  collisionFilterParent?: boolean;
  relativeDamping?: number;
  relativeInertia?: number;
}

export interface PrincipalInertiaResult {
  mass: number;
  invMass: number;
  com: Vec3;
  /** Symmetrized 3x3 row-major inertia tensor in the body frame. */
  inertia: number[];
  /** 3x3 row-major inverse inertia tensor in the body frame. */
  invInertia: number[];
  /** Principal moments [Ix, Iy, Iz]. */
  principalInertia: Vec3;
  /** Inverse principal moments [1/Ix, 1/Iy, 1/Iz] (0 where moment <= 0). */
  invPrincipalInertia: Vec3;
  /** 3x3 row-major proper rotation R (det = +1) such that I = R diag(principalInertia) R^T. */
  principalAxes: number[];
  /** Unit quaternion [qx, qy, qz, qw] corresponding to `principalAxes`. */
  principalQuat: Quat;
  /** True when the tensor was already diagonal in the body frame. */
  isIdentity: boolean;
}

/** Newton's JointDofConfig. */
export interface DofOptions {
  limitLower?: number;
  limitUpper?: number;
  targetPos?: number;
  targetVel?: number;
  targetKe?: number;
  targetKd?: number;
  damping?: number;
  armature?: number;
  effortLimit?: number;
  velocityLimit?: number;
  friction?: number;
  springStiffness?: number;
  springRef?: number;
  /**
   * MuJoCo's position-servo damping ratio: when `targetKd` is 0, `finalize()` sets the drive damping to
   * `dampratio * 2 * sqrt(targetKe / w)`, with `w` the dof's inverse weight at the initial pose (armature included).
   */
  dampratio?: number;
}

export interface JointOptions extends DofOptions {
  parentXform?: Transform;
  childXform?: Transform;
  q?: number | number[];
  label?: string;
  collisionFilterParent?: boolean;
}

export interface BodyOptions {
  xform?: Transform;
  mass?: number;
  com?: Vec3;
  /** 3x3 row-major, about the COM. */
  inertia?: number[];
  label?: string;
  kinematic?: boolean;
  gravity?: boolean;
  twist?: [number, number, number, number, number, number];
}

export type D6Axis = Vec3 | ({ axis: Vec3 } & DofOptions);

/** The transform a joint's coordinates give between its parent and child frames. The first `linear` axes slide. */
export declare function jointTransform(type: number, axes: number[][], linear: number, q: ArrayLike<number>): number[];
/** Builds a scene in code, the way Newton's ModelBuilder does; `finalize()` returns a scene for `Sim`. */
export declare class SceneBuilder {
  constructor(options?: { gravity?: Vec3; fps?: number; boundMass?: number; boundInertia?: number });
  setMassBounds(boundMass?: number, boundInertia?: number): void;
  addBody(options?: BodyOptions): number;
  setBodyInertia(body: number, props: { mass?: number; com?: Vec3; inertia?: number[] }): void;
  addShape(body: number, type: number, size: Vec3, options?: ShapeOptions, hullPoints?: number[][] | null): number;
  addShapeBox(body: number, options?: { hx?: number; hy?: number; hz?: number } & ShapeOptions): number;
  addShapeSphere(body: number, options?: { radius?: number } & ShapeOptions): number;
  addShapeCapsule(body: number, options?: { radius?: number; halfHeight?: number } & ShapeOptions): number;
  addShapeCylinder(body: number, options?: { radius?: number; halfHeight?: number } & ShapeOptions): number;
  addShapeConvexHull(body: number, options: ConvexHullOptions): number;
  addShapeMesh(body: number, options: MeshShapeOptions): number;
  addGroundPlane(options?: { height?: number } & ShapeOptions): number;
  addVisualMesh(body: number, options: { vertices: Vec | number[][]; indices: Vec; xform?: Transform; color?: Vec3 }): void;
  addCollisionFilter(shapeA: number, shapeB: number): void;
  addJoint(
    type: number,
    parent: number,
    child: number,
    options?: JointOptions & { axes?: Vec3[]; linear?: number; isLoop?: boolean; dofs?: DofOptions[] },
  ): number;
  addJointRevolute(parent: number, child: number, options?: { axis?: Vec3 } & JointOptions): number;
  addJointPrismatic(parent: number, child: number, options?: { axis?: Vec3 } & JointOptions): number;
  addJointBall(parent: number, child: number, options?: JointOptions): number;
  addJointFixed(parent: number, child: number, options?: JointOptions): number;
  addJointD6(parent: number, child: number, options?: { linearAxes?: D6Axis[]; angularAxes?: D6Axis[] } & JointOptions): number;
  addJointCable(parent: number, child: number, options?: CableJointOptions): number;
  addLoopClosure(options: LoopClosureOptions): number;
  addJointDistance(parent: number, child: number, options?: { minDistance?: number; maxDistance?: number } & JointOptions): number;
  addActuator(actuator: ActuatorJson): number;
  addJointFree(child: number, options?: JointOptions): number;
  setJointDofConfig(joint: number, axisIndex: number, config: DofOptions): void;
  setJointMimic(joint: number, reference: number | null, coeffs?: [number, number]): void;
  /** Newton dof index of a joint's first dof, valid after `finalize()`. */
  jointDof(joint: number): number;
  finalize(options?: { solver?: Record<string, unknown> }): LoadedScene;
}

export declare function convexHull(points: number[][]): { verts: number[][]; faces: { n: Vec3; d: number; v: number[] }[] };
export declare function computePrincipalInertia(mass: number, com?: Vec3, inertia3x3?: Vec): PrincipalInertiaResult;

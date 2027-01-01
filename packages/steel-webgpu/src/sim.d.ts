import type { LoadedScene } from './sceneTypes';

export { SceneBuilder, convexHull, computePrincipalInertia } from './builder.js';
export { fetchMesh, loadMJCF, loadURDF, loadUSDA, parseOBJ, parseSTL, parseUSDA, quatRpy } from './loaders.js';
export { cookBrickSparseMeshSDF, sampleBrickSparseSDF, buildHullVertexAdjacency } from './sdf.js';
export { buildClosurePlan, solveClosureBlockCPU, shouldVetoClosureSleep } from './closure.js';
export { validatePinchBlockConfig, pinchBufferLayout, detectPinchBlocksCPU, solvePinchBlockAPGCPU } from './pinch.js';
export { JOINT_CABLE, validateCableDescriptor, compileRodTree, createRodTreeState, stepRodTreeCPU, serializeCableScene, parseCableScene } from './cable.js';

export declare const KERNELS: readonly ['shapes', 'broad', 'args', 'narrow', 'csort', 'prepare', 'solve'];

export interface AmortizationSchedule {
  collisionInterval: number;
  massMatrixInterval: number;
  prepareInterval: number;
}

export declare function resolveAmortizationSchedule(opts?: SimOptions, solver?: Record<string, unknown>, caps?: Record<string, boolean>): AmortizationSchedule;

export declare function loadScene(base: string): Promise<LoadedScene>;

/** Newton's SolverSteel options; unset fields keep the scene's own values. */
export interface SimOptions {
  substeps?: number;
  iterations?: number;
  /** Frequency-based normal contact impedance [Hz] (Newton `contact_hertz`). */
  contactHertz?: number;
  /** Damping ratio for `contactHertz` (Newton `contact_damping_ratio`, default `1.0`). */
  contactDampingRatio?: number;
  warmStart?: number;
  /** Solver block overrides, e.g. `{ enable_sleeping: true }`. */
  solver?: Record<string, unknown>;
  /** Enable independently controlled dry-friction brakes on scalar articulation DOFs. */
  jointBrakes?: boolean;
  /** Enable GPU forward tape recording and `sim.backward()` implicit adjoint pass. */
  differentiable?: boolean;
  /** Maximum substeps stored in the GPU tape when `differentiable` is true (default 64). */
  maxTapeSteps?: number;
  maxTapeContacts?: number;
  /**
   * Detect contacts every this many substeps, at most `substeps`; `'frame'` is once per frame. Between detections,
   * contacts follow the bodies. Default: `prepareInterval`, so 1. (steel-metal detects once per frame by default.)
   * Creating a Sim throws when the scene uses something an interval above 1 does not support.
   */
  collisionInterval?: number | 'frame';
  /**
   * Factor articulation mass matrices every this many substeps (default 1), or at the next `prepareInterval` rebuild
   * after that. `setBodyMassProperties` always takes effect at the next rebuild.
   */
  massMatrixInterval?: number;
  /**
   * Rebuild the constraint rows every this many substeps, at most `collisionInterval` (default 1). Substeps in between
   * reuse the rows with updated gaps, and poses advance once per block.
   */
  prepareInterval?: number;
  /**
   * Solve separate contact islands on several GPU cores at once (default false). Islands are packed into a fixed number
   * of bins with a solve workgroup each; `nesterov_momentum` then restarts per bin. It pays off when
   * several large islands are awake; the extra scheduling makes one-island scenes slower. Ignored with `differentiable`,
   * `convergence_epsilon`, pinch grasps, the `longest_first` color order, or more bodies and articulations than
   * the device allows invocations in one workgroup (256 to 1024).
   */
  solveIslands?: boolean;
  /**
   * Step this many independent copies of the scene in one dispatch (default 1). They share shapes, masses and solver
   * settings, and each has its own state, targets and forces: pass a world index to the setters and `state()`. Throws
   * with `differentiable`, cables, pinch blocks, direct loop closures and SDF meshes.
   */
  worlds?: number;
}

/** A body being pulled toward a world point by the mouse spring. */
export interface DragState {
  body: number;
  /** Grab point in the body frame. */
  local: number[];
  /** World point the spring pulls toward. */
  target: number[];
  /** Multiplier for point-spring stiffness and acceleration limit, 1 (default) to 6. */
  strength?: number;
}

export interface SimStats {
  maxContacts: number;
  maxColors: number;
  maxUnits: number;
  maxPairs: number;
  contacts: number;
  colors: number;
  maxDense: number;
  asleep: number;
  /** Buffers that filled up at some point and dropped work. */
  overflow: string[];
  /** Physics GPU time of the last timestamped frame. */
  gpuFrameMs?: number;
}

/** Newton State: body origin poses (7 per body), body twists (6 per body) and joint coordinates. */
export interface SimState {
  bodyQ: Float32Array;
  bodyQd: Float32Array;
  jointQ: Float32Array;
  jointQd: Float32Array;
}

export declare class Sim {
  constructor(device: GPUDevice, scene: LoadedScene, opts?: SimOptions);
  /** Like `new Sim`, but compiles the kernels in parallel off the main thread. */
  static create(device: GPUDevice, scene: LoadedScene, opts?: SimOptions): Promise<Sim>;
  readonly device: GPUDevice;
  readonly scene: LoadedScene;
  readonly opts: Required<Pick<SimOptions, 'substeps' | 'iterations'>> & SimOptions;
  readonly amortization: AmortizationSchedule;
  readonly solver: Record<string, unknown> & { enable_sleeping?: boolean };
  readonly pinchActive: boolean;
  readonly pinchStatus: ReturnType<typeof import('./pinch.js').validatePinchBlockConfig>;
  /** Simulated seconds since the last reset. */
  readonly time: number;
  readonly frame: number;
  /** Independent copies of the scene. */
  readonly worlds: number;
  /** Number of bodies. */
  readonly NB: number;
  /** Per body: 0 static, 1 loose (draggable), 2 articulated or kinematic. */
  readonly bodyKind: readonly number[];
  /**
   * Per body: whether the mouse spring may pull it. Free bodies and links of undriven articulations; links of driven ones too when the
   * scene sets `mouse_drag` to `'all'`, and none when it sets it false.
   */
  readonly draggable: readonly boolean[];
  /** Poses: per body COM position (vec4) then quaternion x, y, z, w (vec4). */
  readonly buffers: { poses: GPUBuffer } & Record<string, GPUBuffer>;
  readonly initial: { bodyPose: Float32Array };
  readonly hasTimestamps: boolean;
  pick: DragState | null;
  destroy(): void;
  /** Reset poses, velocities, and articulation state. Preserves the current body and articulation activity masks (matching Newton and `steel-metal`). */
  reset(): void;
  /** Encodes and submits `frames` frames; `timestamps` records physics GPU time for `stats()`. */
  step(frames?: number, timestamps?: boolean): void;
  run(frames: number, onFrame?: (sim: Sim, frame: number) => unknown): Promise<void>;
  /** Restart one world from the scene's initial state, or from joint coordinates and velocities in Newton's layout. */
  resetWorld(world: number, state?: { jointQ?: ArrayLike<number>; jointQd?: ArrayLike<number> }): void;
  setJointTarget(newtonDof: number, pos: number, vel?: number, world?: number): void;
  setJointTargets(pos: ArrayLike<number>, vel?: ArrayLike<number> | null, first?: number, world?: number): void;
  /** Position targets of every joint dof in every world, world after world. Velocity targets become zero. */
  setAllJointTargets(pos: ArrayLike<number>): void;
  setJointForce(newtonDof: number, value: number, world?: number): void;
  /** Additional joint friction limit in N or N·m. Held until changed or reset. Zero releases the brake. */
  setJointBrake(newtonDof: number, effort: number, world?: number): void;
  setBodyWrench(body: number, force: ArrayLike<number>, torque: ArrayLike<number>, world?: number): void;
  setBodyPose(body: number, com: ArrayLike<number>, quat: ArrayLike<number>, world?: number): void;
  setBodyTwist(body: number, twist: ArrayLike<number>, world?: number): void;
  /** Activate or deactivate a single free body at runtime without rebuilding pipelines or resizing buffers. Throws on articulated links or cable segments. */
  setBodyActive(body: number, active: boolean): void;
  /** Activate or deactivate a single packed articulation (`0 <= artIdx < NA`, excluding standalone free bodies; use `setBodyActive` for standalone free bodies) at runtime. */
  setArticulationActive(artIdx: number, active: boolean): void;
  /** Activate or deactivate all packed articulations from a boolean/numeric mask of length `NA` (excluding standalone free bodies; use `setBodyActive` for standalone free bodies). */
  setArticulationActivity(activeMask: ArrayLike<boolean | number>): void;
  setBodyMassProperties(
    body: number,
    props?: { mass?: number; com?: ArrayLike<number>; inertia?: ArrayLike<number> },
  ): ReturnType<typeof import('./builder.js').computePrincipalInertia>;
  /**
   * Gradients of a loss through the taped rollout, from its gradients at the final state. Contact normals are held
   * fixed, so gradients miss how a normal turns with a moving face or between two round shapes. Unsupported
   * features throw. Terminal gradients on links come back in the joint outputs; `dBodyQ` and `dBodyQd` are zero there.
   */
  backward(
    terminalGrad?: { dBodyQ?: ArrayLike<number>; dBodyQd?: ArrayLike<number>; dJointQ?: ArrayLike<number>; dJointQd?: ArrayLike<number> },
    opts?: { steps?: number },
  ): Promise<{
    steps: number;
    /** Position and world rotation tangent, six entries per body. */
    dBodyQ: Float32Array;
    /** One entry per DOF, using left rotation tangents for ball and free joints. */
    dJointQ: Float32Array;
    controls: Array<{ dJointForce: Float32Array; dTargetQ: Float32Array; dTargetQd: Float32Array }>;
    dBodyQd: Float32Array;
    dJointQd: Float32Array;
    dJointForce: Float32Array;
    dTargetQ: Float32Array;
    dTargetQd: Float32Array;
  }>;
  state(world?: number): Promise<SimState>;
  /** Joint coordinates and velocities of every world, world after world. Needs every joint in an articulation. */
  jointStates(): Promise<{ jointQ: Float32Array; jointQd: Float32Array }>;
  read(name: string, bytes: number, offset?: number, worlds?: number): Promise<ArrayBuffer>;
  poses(): Promise<Float32Array>;
  /** Pose readback through a small staging-buffer pool; resolves with a copy. */
  readPosesPooled(): Promise<Float32Array>;
  stats(): Promise<SimStats>;
}

export interface TemplatePoolPose {
  position: ArrayLike<number>;
  rotation: ArrayLike<number>;
}

/**
 * Pre-allocated slot pool for zero-allocation runtime spawning and recycling of
 * articulation or body slots at 60+ FPS (Newton PR #6127 TemplatePool).
 */
export declare class TemplatePool {
  constructor(slots: number | Iterable<number>);
  readonly slots: readonly number[];
  readonly capacity: number;
  readonly activeCount: number;
  readonly availableCount: number;
  readonly activeMask: boolean[];
  isActive(slot: number): boolean;
  getPose(slot: number): TemplatePoolPose | ArrayLike<number> | null;
  getTwist(slot: number): ArrayLike<number> | null;
  acquire(pose?: TemplatePoolPose | ArrayLike<number> | null, twist?: ArrayLike<number> | null): number | null;
  release(slot: number): boolean;
  releaseAll(): void;
}

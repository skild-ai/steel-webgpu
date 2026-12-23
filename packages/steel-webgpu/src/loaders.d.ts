import type { SceneBuilder } from './builder.js';
import type { ActuatorJson, Transform } from './sceneTypes';

export interface MeshData {
  vertices: Float32Array;
  indices: Uint32Array;
}

export type MeshLoader = (url: string) => Promise<MeshData>;
export type FileLoader = (url: string) => Promise<string>;

export interface RobotOptions {
  baseUrl?: string;
  xform?: Transform;
  material?: Record<string, unknown>;
  loadMesh?: MeshLoader;
  /** Custom text loader for MJCF `<include file="..."/>` elements. */
  loadFile?: FileLoader;
}

/** Bodies and joints added by a robot loader, keyed by link and joint name. */
export interface LoadedRobot {
  bodies: Map<string, number>;
  joints: Map<string, number>;
  /** URDF: the root link's body. */
  root?: number;
  /** MJCF: per hinge, slide or ball joint name, its joint and axis. */
  dofs?: Map<string, [joint: number, axis: number]>;
  /** MJCF: authored `ref` (radians for hinges, metres for slides) per joint name. */
  jointRefs?: Map<string, number>;
  /** MJCF: parsed actuator descriptors (with gear-scaled gains and shifted position ctrlrange). */
  actuators?: ActuatorJson[];
}

export declare const quatRpy: (roll: number, pitch: number, yaw: number) => [number, number, number, number];
export declare function parseSTL(data: ArrayBuffer | ArrayBufferView): MeshData;
export declare function parseOBJ(text: string): MeshData;
export declare function fetchMesh(url: string): Promise<MeshData>;
export declare function loadURDF(
  builder: SceneBuilder,
  text: string,
  options?: RobotOptions & { packages?: Record<string, string>; floating?: boolean; density?: number },
): Promise<LoadedRobot>;
/** `loadText` reads each `<include>` file; it defaults to `fetch`. */
export declare function loadMJCF(
  builder: SceneBuilder,
  text: string,
  options?: RobotOptions & { loadText?: (url: string) => Promise<string> },
): Promise<LoadedRobot>;
export declare function parseUSDA(text: string): unknown;
export declare function loadUSDA(builder: SceneBuilder, text: string, options?: { xform?: Transform }): LoadedRobot;

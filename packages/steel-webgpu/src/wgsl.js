// Barrel re-export for modular WGSL compute shader generators.
export { BUFFERS, BUFFER_NAMES, HEADER, MATH, BODY, PARAMS } from './wgsl/common.js';
export { shapesWGSL, broadWGSL } from './wgsl/broad.js';
export { narrowWGSL, narrowSdfWGSL, narrowSdfFlushWGSL } from './wgsl/narrow.js';
export { sdfWGSL, SDF_CHUNKS, SDF_SLOTS, sdfMaxPairs } from './wgsl/sdf.js';
export { prepareWGSL, prepareSplitStages } from './wgsl/prepare.js';
export { solveWGSL, solveSplitStages } from './wgsl/solve.js';
export { csortWGSL, argsWGSL, contactStoreWGSL, contactUpdateWGSL } from './wgsl/sort.js';
export { CLOSURE_USES, CLOSURE_HELPERS, closureBuildWGSL, closureSolveWGSL, closureWGSL } from './wgsl/closure.js';
export { pinchDetectWGSL, pinchSolveWGSL, pinchSolveHookWGSL } from './wgsl/pinch.js';
export {
  ROD_MATERIAL_WGSL,
  CABLE_COLORED_HELPERS,
  rodTreeForwardWGSL,
  rodTreeFactorWGSL,
  rodTreeIntegrateWGSL,
  rodTreeSolveHooksWGSL,
  rodTreeBackwardABAWGSL,
} from './wgsl/cable.js';
export { tapeCaptureWGSL, backwardAdjointWGSL } from './wgsl/backward.js';

// Barrel re-export for modular WGSL compute shader generators.
export { BUFFERS, BUFFER_NAMES, HEADER, MATH, BODY, PARAMS } from './wgsl/common.js';
export { shapesWGSL, broadWGSL } from './wgsl/broad.js';
export { narrowWGSL } from './wgsl/narrow.js';
export { prepareWGSL } from './wgsl/prepare.js';
export { solveWGSL } from './wgsl/solve.js';
export { csortWGSL, argsWGSL } from './wgsl/sort.js';

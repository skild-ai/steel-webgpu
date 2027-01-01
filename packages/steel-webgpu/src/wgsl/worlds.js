// Runs a kernel once per world. Each world has its own range of every writable buffer; statF and statU describe the
// scene and are shared. The dispatch's z dimension selects the world, so the kernels themselves stay unchanged.
import { BUFFERS } from './common.js';

const BYTES = { vec4f: 16, vec4u: 16, vec2u: 8, u32: 4, f32: 4 };
export const elementBytes = (name) => BYTES[BUFFERS[name].match(/(?:atomic<)?(\w+)>+$/)[1]];

function closing(code, at, open, close) {
  for (let i = at, depth = 0; i < code.length; i++) {
    if (code[i] === open) depth++;
    else if (code[i] === close && --depth === 0) return i;
  }
  throw new Error(`worlds: unbalanced ${open} at ${at}`);
}

// Moves every access to the buffer `name` into the current world's range, also inside another access's index.
function offsetAccesses(code, name, stride) {
  let out = '',
    last = 0;
  for (const { index } of code.matchAll(new RegExp(`(?<![\\w.])${name}\\[`, 'g'))) {
    if (index < last) continue;
    const open = index + name.length,
      end = closing(code, open, '[', ']');
    out += `${code.slice(last, index)}${name}[gworld * ${stride}u + u32(${offsetAccesses(code.slice(open + 1, end), name, stride)})]`;
    last = end + 1;
  }
  return out + code.slice(last);
}

/** Gives a kernel its world from the dispatch's z index. `strides` holds the elements per world of each buffer. */
export function worldsWGSL(source, strides) {
  let code = source.replace(/\/\/[^\n]*/g, '');
  for (const [name, stride] of Object.entries(strides)) code = offsetAccesses(code, name, stride);
  let result = '',
    last = 0;
  for (const m of [...code.matchAll(/@compute[^{;]*?\bfn\s+\w+\s*\(/g)]) {
    const open = m.index + m[0].length - 1,
      end = closing(code, open, '(', ')');
    const params = code.slice(open + 1, end).trim();
    const id = params.match(/@builtin\(workgroup_id\)\s*(\w+)/)?.[1];
    const brace = code.indexOf('{', end);
    result += `${code.slice(last, open + 1)}${id ? params : [params.replace(/,$/, ''), '@builtin(workgroup_id) gworld_id: vec3u'].filter(Boolean).join(', ')})${code.slice(end + 1, brace + 1)}\n  gworld = ${id ?? 'gworld_id'}.z;`;
    last = brace + 1;
  }
  return `${result}${code.slice(last)}\nvar<private> gworld: u32;\n`;
}

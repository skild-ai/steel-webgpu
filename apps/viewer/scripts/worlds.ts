// GPU check of the worlds option against single simulations. Needs a running dev server (R3F_URL).
import { R3F_URL, launch, openPage } from './browser';

const FRAMES = 60;
const WORLDS = 5;

const problems: string[] = [];
const failures: string[] = [];
const check = (ok: boolean, what: string) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`);
  if (!ok) failures.push(what);
};

// Runs in the page: gives every world its own inputs, and compares each with a single simulation given the same.
async function compareInPage({ frames, worlds, engine }: { frames: number; worlds: number; engine: string }) {
  const { Sim, SceneBuilder, initDevice } = await import(engine);
  const device = await initDevice();
  const at = (x: number, y: number, z: number) => [x, y, z, 0, 0, 0, 1];
  const all = Array.from({ length: worlds }, (_, w) => w);
  // A free body with two driven legs, dropped on the floor.
  const robot = () => {
    const b = new SceneBuilder();
    b.addGroundPlane();
    const body = b.addBody({ xform: at(0, 0, 0.45) });
    b.addShapeBox(body, { hx: 0.15, hy: 0.1, hz: 0.05 });
    b.addJointFree(body);
    for (const y of [-0.12, 0.12]) {
      const leg = b.addBody({ xform: at(0, y, 0.3) });
      b.addShapeBox(leg, { hx: 0.03, hy: 0.015, hz: 0.12 });
      b.addJointRevolute(body, leg, { axis: [0, 1, 0], parentXform: at(0, y, -0.03), childXform: at(0, 0, 0.12), targetKe: 40, targetKd: 1 });
    }
    return b.finalize({ solver: { substeps: 4, iterations: 8, enable_joint_limits: true } });
  };
  const boxes = () => {
    const b = new SceneBuilder();
    b.addGroundPlane();
    for (let i = 0; i < 6; i++) b.addShapeBox(b.addBody({ xform: at((i % 2) * 0.05, 0, 0.1 + i * 0.21) }), { hx: 0.1, hy: 0.1, hz: 0.1 });
    return b.finalize({ solver: { substeps: 4, iterations: 8 } });
  };
  const gap = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let most = 0;
    for (let i = 0; i < a.length; i++) most = Math.max(most, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
    return most;
  };
  const out: { name: string; diff: number; spread: number; overflow: number }[] = [];
  const compare = async (name: string, scene: () => any, options: object, drive: (sim: any, input: number, world: number, frame: number) => void) => {
    const many = await Sim.create(device, scene(), { ...options, worlds });
    const singles = [];
    for (const _ of all) singles.push(await Sim.create(device, scene(), options));
    let diff = 0;
    for (let f = 0; f < frames; f++) {
      for (const w of all) {
        drive(many, w, w, f);
        drive(singles[w], w, 0, f);
      }
      many.step(1);
      for (const s of singles) s.step(1);
      if (f % 10 !== 9) continue;
      for (const w of all) diff = Math.max(diff, gap((await many.state(w)).bodyQ, (await singles[w].state()).bodyQ));
    }
    const spread = gap((await many.state(0)).bodyQ, (await many.state(worlds - 1)).bodyQ);
    out.push({ name, diff, spread, overflow: (await many.stats()).overflow.length });
    for (const s of singles) s.destroy();
    return many;
  };

  const swing = (sim: any, input: number, world: number, frame: number) => {
    sim.setJointTarget(6, Math.sin(frame * 0.2 + input) * 0.6, 0, world);
    sim.setJointTarget(7, Math.cos(frame * 0.2 + input) * 0.6, 0, world);
  };
  const push = (sim: any, input: number, world: number, frame: number) => {
    if (frame === 5) sim.setBodyTwist(5, [input * 0.4, 0, 0, 0, 0, 0], world);
  };
  const robots = await compare('driven robot', robot, {}, swing);
  (await compare('driven robot, reused contacts', robot, { collisionInterval: 4, prepareInterval: 2 }, swing)).destroy();
  (await compare('pushed boxes', boxes, {}, push)).destroy();
  (await compare('pushed boxes, warm start', boxes, { warmStart: 1 }, push)).destroy();
  (await compare('pushed boxes, solveIslands', boxes, { solveIslands: true }, push)).destroy();

  // Reads and resets.
  const joints = await robots.jointStates();
  const nq = joints.jointQ.length / worlds;
  let joined = 0;
  for (const w of all) joined = Math.max(joined, gap((await robots.state(w)).jointQ, joints.jointQ.subarray(w * nq, (w + 1) * nq)));
  const before = await robots.state(1);
  const pose = await robots.state(3);
  robots.resetWorld(2, { jointQ: pose.jointQ, jointQd: pose.jointQd });
  const placed = gap((await robots.state(2)).bodyQ, pose.bodyQ);
  const others = gap((await robots.state(1)).bodyQ, before.bodyQ);
  robots.resetWorld(2);
  const fresh = await Sim.create(device, robot());
  for (let f = 0; f < 20; f++) {
    swing(robots, 0, 2, f);
    swing(fresh, 0, 0, f);
    robots.step(1);
    fresh.step(1);
  }
  const restarted = gap((await robots.state(2)).bodyQ, (await fresh.state()).bodyQ);
  // One call for every world gives the same targets as one call per dof.
  const nd = joints.jointQd.length / worlds;
  const targets = new Float32Array(nd * worlds).map((_, i) => (i % nd < 6 ? 0 : Math.sin(i)));
  robots.reset();
  robots.setAllJointTargets(targets);
  robots.step(20);
  const bulk = (await robots.jointStates()).jointQ;
  robots.reset();
  for (const w of all) for (let d = 6; d < nd; d++) robots.setJointTarget(d, targets[w * nd + d], 0, w);
  robots.step(20);
  const sameTargets = gap(bulk, (await robots.jointStates()).jointQ);
  // Unsupported scenes are refused instead of simulated wrongly.
  const refused = await Sim.create(device, robot(), { worlds: 2, differentiable: true }).then(
    () => 'nothing thrown',
    (e: Error) => e.message,
  );
  fresh.destroy();
  robots.destroy();
  device.destroy();
  return { out, joined, placed, others, restarted, sameTargets, refused };
}

const browser = await launch();
try {
  const url = new URL('/worlds-check', R3F_URL).href;
  const page = await openPage(browser, url, problems, async (p) => {
    await p.route(url, (r) => r.fulfill({ contentType: 'text/html', body: '<!doctype html><link rel="icon" href="data:," />' }));
  });
  const r = await page.evaluate(compareInPage, { frames: FRAMES, worlds: WORLDS, engine: '/@id/@skild-ai/steel-webgpu' });
  for (const { name, diff, spread, overflow } of r.out) {
    check(diff <= 1e-3, `${name}: every world matches its own single simulation (max difference ${diff})`);
    check(spread > 1e-2, `${name}: worlds with different inputs differ (${spread.toFixed(3)})`);
    check(overflow === 0, `${name}: nothing overflowed`);
  }
  check(r.joined === 0, `jointStates returns what state(world) does (max difference ${r.joined})`);
  check(r.placed <= 1e-5, `resetWorld places the bodies from joint coordinates (max difference ${r.placed})`);
  check(r.others === 0, `resetWorld leaves the other worlds alone (max difference ${r.others})`);
  check(r.restarted <= 1e-3, `a reset world runs like a new simulation (max difference ${r.restarted})`);
  check(r.sameTargets === 0, `setAllJointTargets equals one setJointTarget per dof (max difference ${r.sameTargets})`);
  check(r.refused.includes('worlds > 1 does not support differentiable'), `differentiable is refused (${r.refused})`);
  check(problems.length === 0, `no console errors or warnings ${problems.join(' | ')}`);
} finally {
  await browser.close();
}
if (failures.length) {
  console.error(`${failures.length} failed`);
  process.exit(1);
}

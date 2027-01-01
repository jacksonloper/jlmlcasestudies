// Measures herding in the trained Case Study 8 teams.
//
//     node case8/scripts/analyze.mjs
//
// Reads case8/data/ocean.json, plays rounds with the same JavaScript simulator
// the page uses, and writes case8/data/analysis.json. Nothing here is trained
// or fitted: every number is a count or an average over simulated rounds.
import { readFileSync, writeFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';
import { makeRng, makeWorld, runnersLeft, stepWorld } from '../frontend/sim.js';

const dataDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'data');
const data = JSON.parse(readFileSync(join(dataDir, 'ocean.json')));
const cfg = data.config;
const EDGE = 0.15; // "near" a boundary means within this distance of it
const NEAR_MATE = 0.3; // a second hunter "close by" at a tag means within this distance
const ROUNDS_PER_ERA = 200;
const ROUNDS_FINAL = 600;

// Which zones a point is in. A point can be near the surface and a side wall at once.
function zones(x, y, z) {
  const surface = z > cfg.BOX[2] - EDGE;
  const floor = z < EDGE;
  const side = x < EDGE || x > cfg.BOX[0] - EDGE || y < EDGE || y > cfg.BOX[1] - EDGE;
  return { surface, floor, side, boundary: surface || floor || side, open: !(surface || floor || side) };
}
const ZONES = ['surface', 'floor', 'side', 'boundary', 'open'];
const zeros = () => Object.fromEntries(ZONES.map((k) => [k, 0]));

// Share of the tank's volume in each zone, for comparison.
function volumeShares() {
  const [X, Y, Z] = cfg.BOX;
  const inner = (X - 2 * EDGE) * (Y - 2 * EDGE) * (Z - 2 * EDGE);
  const all = X * Y * Z;
  return {
    surface: EDGE / Z,
    floor: EDGE / Z,
    side: 1 - ((X - 2 * EDGE) * (Y - 2 * EDGE)) / (X * Y),
    boundary: 1 - inner / all,
    open: inner / all,
  };
}

function measure(hunter, runner, rounds, seed, { config = cfg, blind } = {}) {
  const rng = makeRng(seed);
  const nh = config.N_HUNTERS;
  const tagZone = zeros();
  const timeZone = zeros(); // runner-steps spent in each zone
  const tagged = [];
  let tags = 0;
  let runnerSteps = 0;
  let mateNear = 0;
  let hunterZ = 0, hunterSteps = 0, runnerZ = 0;
  let below = 0, chaseSteps = 0; // hunter lower than the runner nearest to it
  for (let e = 0; e < rounds; e++) {
    const w = makeWorld(config, rng, hunter, runner, { blind });
    for (let s = 0; s < config.EPISODE_STEPS; s++) {
      for (let i = nh; i < w.n; i++) {
        if (!w.alive[i]) continue;
        const z = zones(w.pos[3 * i], w.pos[3 * i + 1], w.pos[3 * i + 2]);
        for (const k of ZONES) if (z[k]) timeZone[k]++;
        runnerSteps++;
        runnerZ += w.pos[3 * i + 2];
      }
      for (let h = 0; h < nh; h++) {
        hunterZ += w.pos[3 * h + 2];
        hunterSteps++;
        let best = -1, bd = config.SIGHT;
        for (let i = nh; i < w.n; i++) {
          if (!w.alive[i]) continue;
          const d = Math.hypot(w.pos[3 * i] - w.pos[3 * h], w.pos[3 * i + 1] - w.pos[3 * h + 1], w.pos[3 * i + 2] - w.pos[3 * h + 2]);
          if (d < bd) { bd = d; best = i; }
        }
        if (best >= 0) {
          chaseSteps++;
          if (w.pos[3 * h + 2] < w.pos[3 * best + 2]) below++;
        }
      }
      for (const [i, h] of stepWorld(config, w)) {
        tags++;
        const z = zones(w.pos[3 * i], w.pos[3 * i + 1], w.pos[3 * i + 2]);
        for (const k of ZONES) if (z[k]) tagZone[k]++;
        for (let g = 0; g < nh; g++) {
          if (g === h) continue;
          if (Math.hypot(w.pos[3 * g] - w.pos[3 * i], w.pos[3 * g + 1] - w.pos[3 * i + 1], w.pos[3 * g + 2] - w.pos[3 * i + 2]) < NEAR_MATE) { mateNear++; break; }
        }
      }
    }
    tagged.push(config.N_RUNNERS - runnersLeft(config, w));
  }
  const mean = tagged.reduce((a, b) => a + b, 0) / rounds;
  const se = Math.sqrt(tagged.reduce((a, b) => a + (b - mean) ** 2, 0) / (rounds - 1) / rounds);
  const seconds = (k) => timeZone[k] * config.DT;
  const r = (x, d = 4) => (Number.isFinite(x) ? Number(x.toFixed(d)) : null);
  return {
    rounds,
    tagged: r(mean, 3),
    tagged_se: r(se, 3),
    tags,
    // of all tags, the share that happened in each zone
    tag_share: Object.fromEntries(ZONES.map((k) => [k, r(tagZone[k] / tags)])),
    // of all runner-time, the share spent in each zone
    time_share: Object.fromEntries(ZONES.map((k) => [k, r(timeZone[k] / runnerSteps)])),
    // tags per runner-second spent in each zone
    tags_per_second: Object.fromEntries(ZONES.map((k) => [k, r(tagZone[k] / seconds(k))])),
    second_hunter_near: r(mateNear / tags),
    hunter_depth: r(config.BOX[2] - hunterZ / hunterSteps),
    runner_depth: r(config.BOX[2] - runnerZ / runnerSteps),
    hunter_below_target: r(below / chaseSteps),
  };
}

const f32 = (a) => Float32Array.from(a);
const last = data.snapshots[data.snapshots.length - 1];
const H = f32(last.hunter);
const R = f32(last.runner);

const eras = data.snapshots.map((s, i) => ({
  generation: s.generation,
  ...measure(f32(s.hunter), f32(s.runner), ROUNDS_PER_ERA, 1000 + i),
}));
console.log('eras done');

const final = measure(H, R, ROUNDS_FINAL, 1);
const blindHunters = measure(H, R, ROUNDS_FINAL, 1, { blind: [true, false] });
const blindRunners = measure(H, R, ROUNDS_FINAL, 1, { blind: [false, true] });
const noHunters = measure(H, R, ROUNDS_FINAL, 1, { config: { ...cfg, N_HUNTERS: 0 } });
const teamSize = [1, 2, 4, 8].map((n) => {
  const m = measure(H, R, ROUNDS_FINAL, 1, { config: { ...cfg, N_HUNTERS: n } });
  return { hunters: n, tagged: m.tagged, tagged_se: m.tagged_se, per_hunter: Number((m.tagged / n).toFixed(3)), tag_share: m.tag_share, second_hunter_near: m.second_hunter_near };
});

const out = {
  edge: EDGE,
  near_mate: NEAR_MATE,
  volume_share: Object.fromEntries(Object.entries(volumeShares()).map(([k, v]) => [k, Number(v.toFixed(4))])),
  eras,
  final,
  hunters_blind_to_teammates: blindHunters,
  runners_blind_to_teammates: blindRunners,
  runners_alone: { time_share: noHunters.time_share, runner_depth: noHunters.runner_depth, rounds: noHunters.rounds },
  team_size: teamSize,
};
writeFileSync(join(dataDir, 'analysis.json'), JSON.stringify(out));
console.log(JSON.stringify({ final, blindHunters: blindHunters.tagged, blindRunners: blindRunners.tagged, runnersAlone: out.runners_alone, teamSize }, null, 1));

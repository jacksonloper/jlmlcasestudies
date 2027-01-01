// Compares the two kinds of team in Case Study 7: bots with local senses
// (case7/data/tag.json) and bots that see everything (case7/data/tag_omni.json).
//
//     node case7/scripts/compare.mjs
//
// Plays rounds with the same JavaScript simulator the page uses and writes
// case7/data/compare.json. Every number is a count or an average over
// simulated rounds between the final teams of each training run.
import { readFileSync, writeFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';
import { makeRng, makeWorld, runnersLeft, stepWorld } from '../frontend/sim.js';

const dataDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'data');
const local = JSON.parse(readFileSync(join(dataDir, 'tag.json')));
const omni = JSON.parse(readFileSync(join(dataDir, 'tag_omni.json')));
const cfg = local.config;
const ROUNDS = 400;
const NEAR = 0.4; // a second hunter counts as "close" to a tag within this distance of the runner

const last = (d) => d.snapshots[d.snapshots.length - 1];
const teams = {
  local: { hunter: Float32Array.from(last(local).hunter), runner: Float32Array.from(last(local).runner) },
  omni: {
    hunter: { kind: 'omni', dims: omni.policy, w: Float32Array.from(last(omni).hunter) },
    runner: { kind: 'omni', dims: omni.policy, w: Float32Array.from(last(omni).runner) },
  },
};

function measure(hunter, runner, { config = cfg, blind, seed = 1 } = {}) {
  const rng = makeRng(seed);
  const nh = config.N_HUNTERS;
  const tagged = [];
  let tags = 0, near = 0, pincer = 0;
  for (let e = 0; e < ROUNDS; e++) {
    const w = makeWorld(config, rng, hunter, runner, { blind });
    for (let s = 0; s < config.EPISODE_STEPS; s++) {
      for (const i of stepWorld(config, w)) {
        tags++;
        // the tagging hunter is the nearest one; is another hunter close, and on the far side of the runner?
        let first = -1, fd = Infinity;
        for (let h = 0; h < nh; h++) {
          const d = Math.hypot(w.x[h] - w.x[i], w.y[h] - w.y[i]);
          if (d < fd) { fd = d; first = h; }
        }
        let isNear = false, isPincer = false;
        for (let h = 0; h < nh; h++) {
          if (h === first) continue;
          const dx = w.x[h] - w.x[i], dy = w.y[h] - w.y[i];
          if (Math.hypot(dx, dy) >= NEAR) continue;
          isNear = true;
          if (dx * (w.x[first] - w.x[i]) + dy * (w.y[first] - w.y[i]) < 0) isPincer = true;
        }
        if (isNear) near++;
        if (isPincer) pincer++;
      }
    }
    tagged.push(config.N_RUNNERS - runnersLeft(config, w));
  }
  const mean = tagged.reduce((a, b) => a + b, 0) / ROUNDS;
  const se = Math.sqrt(tagged.reduce((a, b) => a + (b - mean) ** 2, 0) / (ROUNDS - 1) / ROUNDS);
  const r = (x) => Number(x.toFixed(3));
  return { tagged: r(mean), tagged_se: r(se), second_hunter_near: r(near / tags), pincer: r(pincer / tags) };
}

const out = { rounds: ROUNDS, near: NEAR, n_params: { local: local.training.n_params, omni: omni.training.n_params }, matchups: [], blind: [], team_size: [] };
for (const h of ['local', 'omni']) {
  for (const r of ['local', 'omni']) {
    out.matchups.push({ hunters: h, runners: r, ...measure(teams[h].hunter, teams[r].runner) });
    console.log(out.matchups[out.matchups.length - 1]);
  }
}
for (const kind of ['local', 'omni']) {
  const t = teams[kind];
  out.blind.push({
    kind,
    normal: measure(t.hunter, t.runner),
    hunters_blind: measure(t.hunter, t.runner, { blind: [true, false] }),
    runners_blind: measure(t.hunter, t.runner, { blind: [false, true] }),
  });
  console.log(out.blind[out.blind.length - 1]);
  for (const n of [1, 2, 4, 8]) {
    const m = measure(t.hunter, t.runner, { config: { ...cfg, N_HUNTERS: n } });
    out.team_size.push({ kind, hunters: n, ...m, per_hunter: Number((m.tagged / n).toFixed(3)) });
    console.log(out.team_size[out.team_size.length - 1]);
  }
}
writeFileSync(join(dataDir, 'compare.json'), JSON.stringify(out));

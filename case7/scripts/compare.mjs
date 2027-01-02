// Compares the teams of Case Study 7 against each other. A team is one kind of
// bot trained by one method:
//     es_local   local senses, evolution strategies   (tag.json)
//     es_omni    sees everything, evolution strategies (tag_omni.json)
//     ppo_local  local senses, PPO                     (tag_ppo_local.json)
//     ppo_omni   sees everything, PPO                  (tag_ppo_omni.json)
// Teams whose file is missing are left out.
//
//     node case7/scripts/compare.mjs
//
// Plays rounds with the same JavaScript simulator the page uses and writes
// case7/data/compare.json. Every number is a count or an average over
// simulated rounds between the final teams of each training run.
import { existsSync, readFileSync, writeFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';
import { makeRng, makeWorld, runnersLeft, stepWorld } from '../frontend/sim.js';

const dataDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'data');
const FILES = { es_local: 'tag.json', es_omni: 'tag_omni.json', ppo_local: 'tag_ppo_local.json', ppo_omni: 'tag_ppo_omni.json' };
const ROUNDS = 400;
const WALL = 0.1; // a runner counts as "at a wall" within this distance of the arena's edge
const NEAR = 0.4; // a second hunter counts as "close" to a tag within this distance of the runner

const teams = {};
const info = [];
let cfg = null;
for (const [id, file] of Object.entries(FILES)) {
  if (!existsSync(join(dataDir, file))) continue;
  const d = JSON.parse(readFileSync(join(dataDir, file)));
  cfg = cfg || d.config;
  if (JSON.stringify(d.config) !== JSON.stringify(cfg)) throw new Error(`${file} was trained in a different arena`);
  const snap = d.snapshots[d.snapshots.length - 1];
  const net = (w) => (d.policy ? { kind: 'omni', dims: d.policy, w: Float32Array.from(w) } : Float32Array.from(w));
  teams[id] = { hunter: net(snap.hunter), runner: net(snap.runner) };
  info.push({ id, senses: d.policy ? 'omni' : 'local', method: d.training.method || 'es', n_params: d.training.n_params,
    seconds: Math.round(d.training.seconds),
    rounds_played: d.training.rounds_played ?? d.training.generations * d.training.population * d.training.episodes });
}
const ids = info.map((t) => t.id);

function measure(hunter, runner, { config = cfg, blind, seed = 1 } = {}) {
  const rng = makeRng(seed);
  const nh = config.N_HUNTERS;
  const tagged = [];
  let tags = 0, near = 0, pincer = 0;
  let hunterSpeed = 0, hunterSteps = 0, runnerSpeed = 0, runnerSteps = 0, atWall = 0;
  const n = nh + config.N_RUNNERS;
  for (let e = 0; e < ROUNDS; e++) {
    const w = makeWorld(config, rng, hunter, runner, { blind });
    for (let s = 0; s < config.EPISODE_STEPS; s++) {
      // how the bots are moving, before this step's tags are applied
      for (let i = 0; i < n; i++) {
        if (!w.alive[i]) continue;
        if (i < nh) { hunterSpeed += w.v[i]; hunterSteps++; continue; }
        runnerSpeed += w.v[i];
        runnerSteps++;
        if (Math.min(w.x[i], w.y[i], config.ARENA_W - w.x[i], config.ARENA_H - w.y[i]) < WALL) atWall++;
      }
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
  return {
    tagged: r(mean), tagged_se: r(se), second_hunter_near: r(near / tags), pincer: r(pincer / tags),
    hunter_speed: r(hunterSpeed / hunterSteps), runner_speed: r(runnerSpeed / runnerSteps), runner_at_wall: r(atWall / runnerSteps),
  };
}

const out = { rounds: ROUNDS, near: NEAR, wall: WALL, teams: info, matchups: [], blind: [], team_size: [] };
for (const h of ids) {
  for (const r of ids) {
    out.matchups.push({ hunters: h, runners: r, ...measure(teams[h].hunter, teams[r].runner) });
    console.log(JSON.stringify(out.matchups[out.matchups.length - 1]));
  }
}
for (const id of ids) {
  const t = teams[id];
  out.blind.push({
    id,
    normal: out.matchups.find((m) => m.hunters === id && m.runners === id),
    hunters_blind: measure(t.hunter, t.runner, { blind: [true, false] }),
    runners_blind: measure(t.hunter, t.runner, { blind: [false, true] }),
  });
  console.log(JSON.stringify(out.blind[out.blind.length - 1]));
  for (const n of [1, 2, 4, 8]) {
    const m = n === cfg.N_HUNTERS ? out.blind[out.blind.length - 1].normal : measure(t.hunter, t.runner, { config: { ...cfg, N_HUNTERS: n } });
    out.team_size.push({ id, hunters: n, tagged: m.tagged, per_hunter: Number((m.tagged / n).toFixed(3)) });
    console.log(JSON.stringify(out.team_size[out.team_size.length - 1]));
  }
}
writeFileSync(join(dataDir, 'compare.json'), JSON.stringify(out));

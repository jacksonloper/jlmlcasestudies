// Measures what the learned hunters of case7/data/shoal.json do against the
// hand-written fish, next to the hand-written chasers.
//
//     node case7/scripts/shoal_analyze.mjs          (shoal.json -> shoal_analysis.json)
//     node case7/scripts/shoal_analyze.mjs thrust   (thrust.json -> thrust_analysis.json)
//
// Plays rounds with the JavaScript simulator the page uses and writes
// case7/data/shoal_analysis.json. Every number is a count or an average over
// simulated rounds.
import { readFileSync, writeFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';
import { makeRng, makeWorld, runnersLeft, stepWorld } from '../frontend/sim.js';

const dataDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'data');
const name = process.argv[2] || 'shoal';
const data = JSON.parse(readFileSync(join(dataDir, `${name}.json`)));
const cfg = data.config;
const ROUNDS = 400;
const NEAR = 0.4;   // a second hunter counts as "close" to a catch within this distance of the fish
const WALL = 0.15;  // a catch counts as "at a wall" within this distance of the arena's edge

const last = data.snapshots[data.snapshots.length - 1];
const fish = { kind: 'fish', rules: data.fish };
const hunters = {
  learned: { kind: 'omni', dims: data.policy, w: Float32Array.from(last.hunter) },
  chase: { kind: 'chase', rules: data.chase },
};

function measure(hunter, { config = cfg, blind, seed = 1 } = {}) {
  const rng = makeRng(seed);
  const nh = config.N_HUNTERS;
  const n = nh + config.N_RUNNERS;
  const caught = [];
  let catches = 0, near = 0, pincer = 0, atWall = 0;
  let fishSteps = 0, fishAtWall = 0, fishSpeed = 0, spread = 0, spreadSteps = 0, sameTarget = 0, hunterSteps = 0;
  const byTime = new Array(8).fill(0); // catches in each eighth of the round
  for (let e = 0; e < ROUNDS; e++) {
    const w = makeWorld(config, rng, hunter, fish, { blind });
    for (let s = 0; s < config.EPISODE_STEPS; s++) {
      // where the fish and hunters are, before this step
      let cx = 0, cy = 0, live = 0;
      for (let i = nh; i < n; i++) {
        if (!w.alive[i]) continue;
        live++; cx += w.x[i]; cy += w.y[i];
        fishSteps++; fishSpeed += w.v[i];
        if (Math.min(w.x[i], w.y[i], config.ARENA_W - w.x[i], config.ARENA_H - w.y[i]) < WALL) fishAtWall++;
      }
      if (live && nh > 1) {
        // how far apart the hunters are, and how often two hunters are after the same fish
        let d = 0, pairs = 0;
        const target = [];
        for (let h = 0; h < nh; h++) {
          let best = -1, bd = Infinity;
          for (let i = nh; i < n; i++) {
            if (!w.alive[i]) continue;
            const q = Math.hypot(w.x[i] - w.x[h], w.y[i] - w.y[h]);
            if (q < bd) { bd = q; best = i; }
          }
          target.push(best);
          for (let g = h + 1; g < nh; g++) { d += Math.hypot(w.x[h] - w.x[g], w.y[h] - w.y[g]); pairs++; }
        }
        spread += d / pairs; spreadSteps++;
        for (let h = 0; h < nh; h++) { hunterSteps++; if (target.some((t, g) => g !== h && t === target[h])) sameTarget++; }
      }
      for (const i of stepWorld(config, w)) {
        catches++;
        byTime[Math.min(7, Math.floor((s * 8) / config.EPISODE_STEPS))]++;
        if (Math.min(w.x[i], w.y[i], config.ARENA_W - w.x[i], config.ARENA_H - w.y[i]) < WALL) atWall++;
        let first = -1, fd = Infinity;
        for (let h = 0; h < nh; h++) {
          const q = Math.hypot(w.x[h] - w.x[i], w.y[h] - w.y[i]);
          if (q < fd) { fd = q; first = h; }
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
    caught.push(config.N_RUNNERS - runnersLeft(config, w));
  }
  const mean = caught.reduce((a, b) => a + b, 0) / ROUNDS;
  const se = Math.sqrt(caught.reduce((a, b) => a + (b - mean) ** 2, 0) / (ROUNDS - 1) / ROUNDS);
  const r = (x) => Number(x.toFixed(3));
  return {
    caught: r(mean), caught_se: r(se),
    catch_at_wall: r(atWall / catches), second_hunter_near: r(near / catches), pincer: r(pincer / catches),
    fish_at_wall: r(fishAtWall / fishSteps), fish_speed: r(fishSpeed / fishSteps),
    hunter_spread: nh > 1 ? r(spread / spreadSteps) : null, same_target: nh > 1 ? r(sameTarget / hunterSteps) : null,
    catches_by_eighth: byTime.map((c) => r(c / ROUNDS)),
  };
}

const out = { rounds: ROUNDS, near: NEAR, wall: WALL, hunters: {}, learned_blind: null, team_size: [], eras: [] };
for (const kind of ['learned', 'chase']) {
  out.hunters[kind] = measure(hunters[kind]);
  console.log(kind, JSON.stringify(out.hunters[kind]));
}
out.learned_blind = measure(hunters.learned, { blind: [true, false] });
console.log('blind', JSON.stringify(out.learned_blind));
for (const nh of [1, 2, 3, 6, 9, 12]) {
  const row = { hunters: nh };
  for (const kind of ['learned', 'chase']) {
    const m = nh === cfg.N_HUNTERS ? out.hunters[kind] : measure(hunters[kind], { config: { ...cfg, N_HUNTERS: nh } });
    row[kind] = m.caught; row[`${kind}_se`] = m.caught_se; row[`${kind}_per_hunter`] = Number((m.caught / nh).toFixed(3));
  }
  out.team_size.push(row);
  console.log(JSON.stringify(row));
}
writeFileSync(join(dataDir, `${name}_analysis.json`), JSON.stringify(out));

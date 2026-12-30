// Forest flags: compare the trained policies on held-out seeds.
//   node case6/scripts/forest_compare.mjs --dir v2_ranks_per_opponent [--stage sp] [--seeds 25]
// Reads case6/data/forest_runs/<dir>/{mute,arrows}[_sp]_seed<k>.json and plays, on seeds no run
// trained or was checked on, both colours each:
//   - every policy against each hand-written team,
//   - every arrow policy against every mute policy,
//   - every arrow policy against itself made deaf (shown no arrows, writes none).
// Also counts what the arrow policies write. Writes case6/data/forest_runs/<dir>/comparison[_sp].json.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { makeGame, step, ARROW_DIR, ARROW_NOTCHES } from '../frontend/forest/engine.js';
import { BOTS } from '../frontend/forest/bots.js';
import { makeForestPolicy } from '../frontend/forest/policy.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const stage = opt('--stage', '');
const nSeeds = Number(opt('--seeds', 25));
const here = dirname(fileURLToPath(import.meta.url));
const dir = join(here, '..', 'data', 'forest_runs', opt('--dir', ''));
const load = (kind) => {
  const out = [];
  for (let k = 0; k < 10; k++) {
    const file = join(dir, `${kind}${stage ? '_' + stage : ''}_seed${k}.json`);
    if (!existsSync(file)) continue;
    const run = JSON.parse(readFileSync(file, 'utf8'));
    out.push({ name: `${kind} ${k}`, w: Float64Array.from(run.weights), generations: run.generations });
  }
  return out;
};
const mute = load('mute');
const arrows = load('arrows');
const SEEDS = Array.from({ length: nSeeds }, (_, k) => 700000 + k);
const HAND = ['sitter', 'turtle', 'rush', 'guard', 'rush-arrows', 'guard-arrows', 'colonist', 'keeper-arrows'];

// a against b on every seed, both colours. Counts the arrows team a has on the board at the end.
function versus(a, b) {
  const r = { games: 0, wins: 0, draws: 0, losses: 0, capFor: 0, capAgainst: 0 };
  const written = new Array(13).fill(0);
  for (const seed of SEEDS)
    for (const side of [0, 1]) {
      const g = makeGame(seed);
      const bots = side === 0 ? [a, b] : [b, a];
      while (step(g, bots));
      const [mine, theirs] = [g.captures[side], g.captures[1 - side]];
      r.games++;
      r.capFor += mine;
      r.capAgainst += theirs;
      if (mine > theirs) r.wins++;
      else if (mine < theirs) r.losses++;
      else r.draws++;
      // Arrows are stored by board direction; turn them so that 0 is "towards the other flag".
      for (const code of g.arrows[side]) written[code === 0 ? 0 : 1 + ((ARROW_DIR(code) - (side === 0 ? 1 : 3) + 4) & 3) * 3 + ARROW_NOTCHES(code) - 1]++;
    }
  r.capFor /= r.games;
  r.capAgainst /= r.games;
  return { r, written };
}

const result = { stage: stage || 'hand', seeds: nSeeds, generations: Object.fromEntries([...mute, ...arrows].map((p) => [p.name, p.generations])), vsHand: [], headToHead: [], deaf: [], written: [] };
for (const p of [...mute, ...arrows])
  for (const id of HAND) result.vsHand.push({ policy: p.name, opponent: id, ...versus(makeForestPolicy(p.w), BOTS.find((b) => b.id === id).bot).r });
for (const a of arrows) {
  for (const m of mute) result.headToHead.push({ arrows: a.name, mute: m.name, ...versus(makeForestPolicy(a.w), makeForestPolicy(m.w)).r });
  const self = versus(makeForestPolicy(a.w), makeForestPolicy(a.w, { deaf: true }));
  result.deaf.push({ policy: a.name, ...self.r });
  const cells = self.written.reduce((s, v) => s + v, 0);
  const names = ['none', ...[0, 1, 2, 3].flatMap((d) => [1, 2, 3].map((n) => `${['towards their flag', 'to its right', 'towards own flag', 'to its left'][d]}, ${n} notch${n > 1 ? 'es' : ''}`))];
  result.written.push({ policy: a.name, share: Object.fromEntries(self.written.map((v, i) => [names[i], +(v / cells).toFixed(4)]).filter(([, v]) => v > 0)) });
}
const file = join(dir, `comparison${stage ? '_' + stage : ''}.json`);
writeFileSync(file, JSON.stringify(result, null, 1) + '\n');
const sum = (rows, key) => rows.reduce((s, r) => s + r[key], 0);
const line = (label, rows) => console.log(`${label.padEnd(34)} ${sum(rows, 'wins')}/${sum(rows, 'draws')}/${sum(rows, 'losses')}  captures ${(sum(rows, 'capFor') / rows.length).toFixed(1)}-${(sum(rows, 'capAgainst') / rows.length).toFixed(1)}`);
for (const id of HAND) {
  line(`mute v ${id}`, result.vsHand.filter((r) => r.opponent === id && r.policy.startsWith('mute')));
  line(`arrows v ${id}`, result.vsHand.filter((r) => r.opponent === id && r.policy.startsWith('arrows')));
}
line('arrows v mute (all pairs)', result.headToHead);
for (const r of result.headToHead) line(`  ${r.arrows} v ${r.mute}`, [r]);
for (const r of result.deaf) line(`${r.policy} v itself deaf`, [r]);
for (const r of result.written) console.log(r.policy, 'board at the end:', JSON.stringify(r.share));

// Compare the trained policies in case6/data/runs (written by modal_train_learned.py).
//   node case6/scripts/compare_learned.mjs [layouts] [--selfplay]
// Every pairing is played on the same held-out layouts, once with each side as red.
//   - every policy against Pair and against the original Learned robot;
//   - every speaking policy with the numbers taken away ("deaf": it is shown 0 everywhere and
//     writes nothing), against the same two, and against its own speaking self;
//   - every speaking policy against every mute policy.
// Also counts which numbers a speaking team leaves on the floor in games against Pair.
// Writes case6/data/speaker_comparison.json.
// With --selfplay it compares the policies in case6/data/runs_selfplay instead (each is one of
// the above, trained further by self-play), and also plays each against the policy it started
// from and against the starting policies of the other kind. Writes
// case6/data/selfplay_comparison.json.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { makeGame, step, tally } from '../frontend/engine.js';
import { BOTS, makeLinearBot } from '../frontend/bots.js';

const selfplay = process.argv.includes('--selfplay');
const layouts = Number(process.argv.slice(2).find((a) => !a.startsWith('--')) || 50);
const SEED0 = 700000; // not used by training (1..400000) or its held-out checks (500000..500009)
const here = dirname(fileURLToPath(import.meta.url));

const teams = {};
for (const id of ['pair', 'learned']) teams[id] = BOTS.find((b) => b.id === id).bot;
const info = {};
function load(dir) {
  const names = [];
  for (const file of readdirSync(dir).filter((f) => f.endsWith('.json')).sort()) {
    const name = file.replace('.json', '');
    const { weights, ...rest } = JSON.parse(readFileSync(join(dir, file), 'utf8'));
    info[name] = rest;
    teams[name] = makeLinearBot(weights);
    if (rest.speak) teams[name + '_deaf'] = makeLinearBot(weights, { deaf: true });
    names.push(name);
  }
  return names;
}
const before = load(join(here, '..', 'data', 'runs'));
const names = selfplay ? load(join(here, '..', 'data', 'runs_selfplay')) : before;
const speakers = names.filter((n) => info[n].speak);
const mutes = names.filter((n) => !info[n].speak);

// Returns the final score and how many cells carry each number 0..5.
function game(seed, red, blue) {
  const g = makeGame(seed);
  const bots = [red, blue];
  while (step(g, bots));
  const numbers = [0, 0, 0, 0, 0, 0];
  for (const v of g.nums) numbers[v]++;
  return { score: tally(g), numbers };
}

function match(a, b) {
  const row = { a, b, games: 0, wins: 0, draws: 0, losses: 0, cellsFor: 0, cellsAgainst: 0, numbers: [0, 0, 0, 0, 0, 0] };
  for (let k = 0; k < layouts; k++)
    for (const swap of [false, true]) {
      const { score, numbers } = swap ? game(SEED0 + k, teams[b], teams[a]) : game(SEED0 + k, teams[a], teams[b]);
      const [mine, theirs] = swap ? [score[1], score[0]] : score;
      row.games++;
      row.cellsFor += mine;
      row.cellsAgainst += theirs;
      if (mine > theirs) row.wins++;
      else if (mine < theirs) row.losses++;
      else row.draws++;
      numbers.forEach((n, v) => (row.numbers[v] += n));
    }
  row.cellsFor /= row.games;
  row.cellsAgainst /= row.games;
  row.numbers = row.numbers.map((n) => +(n / row.games).toFixed(1)); // mean cells holding each number at the end
  console.log(`${a.padEnd(18)} v ${b.padEnd(18)} ${row.wins}/${row.draws}/${row.losses}  ${row.cellsFor.toFixed(0)}-${row.cellsAgainst.toFixed(0)}  floor ${row.numbers.join(' ')}`);
  return row;
}

const results = [];
for (const base of ['pair', 'learned']) {
  for (const n of names) results.push(match(n, base));
  for (const n of speakers) results.push(match(n + '_deaf', base));
}
for (const n of speakers) results.push(match(n, n + '_deaf'));
for (const s of speakers) for (const m of mutes) results.push(match(s, m));

if (selfplay) {
  for (const n of names) results.push(match(n, info[n].init.replace('.json', '')));
  for (const n of names) for (const o of before) if (info[o].speak !== info[n].speak) results.push(match(n, o));
}

writeFileSync(join(here, '..', 'data', selfplay ? 'selfplay_comparison.json' : 'speaker_comparison.json'), JSON.stringify({ layouts, seed0: SEED0, runs: info, results }, null, 1) + '\n');

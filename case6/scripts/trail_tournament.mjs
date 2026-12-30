// Round robin between the hand-written robots (current rules; see frontend/trail/engine.js).
//   node case6/scripts/trail_tournament.mjs [layouts] [--turns n] [--take n] [--only a,b,c]
// Prints wins/draws/losses and mean largest region for the row team; writes
// case6/data/trail_tournament.json unless --no-save is given.
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { play, TURNS } from '../frontend/trail/engine.js';
import { BOTS } from '../frontend/trail/bots.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const layouts = Number(args.find((a, i) => !a.startsWith('--') && !(args[i - 1] || '').startsWith('--')) || 20);
const options = { turns: Number(opt('--turns', TURNS)), take: Number(opt('--take', 2)) };
const only = opt('--only', '');
const bots = only ? only.split(',').map((id) => BOTS.find((b) => b.id === id)) : BOTS;
const SEED0 = 1000;
const results = [];
for (const a of bots)
  for (const b of bots) {
    const row = { a: a.id, b: b.id, games: 0, wins: 0, draws: 0, losses: 0, regionFor: 0, regionAgainst: 0 };
    for (let k = 0; k < layouts; k++)
      for (const swap of [false, true]) {
        const s = swap ? play(SEED0 + k, b.bot, a.bot, options).reverse() : play(SEED0 + k, a.bot, b.bot, options);
        row.games++;
        row.regionFor += s[0];
        row.regionAgainst += s[1];
        if (s[0] > s[1]) row.wins++;
        else if (s[0] < s[1]) row.losses++;
        else row.draws++;
      }
    row.regionFor /= row.games;
    row.regionAgainst /= row.games;
    results.push(row);
  }
if (!args.includes('--no-save'))
  writeFileSync(join(dirname(fileURLToPath(import.meta.url)), '..', 'data', 'trail_tournament.json'), JSON.stringify({ ...options, layouts, seed0: SEED0, bots: bots.map(({ id, name }) => ({ id, name })), results }, null, 1) + '\n');
const pad = (s, n) => String(s).padEnd(n);
console.log(`turns ${options.turns}, take ${options.take}, ${2 * layouts} games a pair`);
console.log(pad('', 13) + bots.map((b) => pad(b.id, 14)).join(''));
for (const a of bots)
  console.log(pad(a.id, 13) + bots.map((b) => {
    const r = results.find((x) => x.a === a.id && x.b === b.id);
    return pad(`${r.wins}/${r.losses} ${r.regionFor.toFixed(0)}-${r.regionAgainst.toFixed(0)}`, 14);
  }).join(''));

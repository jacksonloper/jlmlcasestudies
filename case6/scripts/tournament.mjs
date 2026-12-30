// Round robin between the hand-written team robots.
//   node case6/scripts/tournament.mjs [seeds]
// Start positions are fixed, so a seed only changes the random integers the robots are given.
// Every pairing is played from each seed twice, once with each team as red (red moves first).
// Writes case6/data/tournament.json.
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { play, TURNS, TEAM } from '../frontend/engine.js';
import { BOTS } from '../frontend/bots.js';

const seeds = Number(process.argv[2] || 50);
const SEED0 = 1000;
const results = [];
for (const a of BOTS)
  for (const b of BOTS) {
    const row = { a: a.id, b: b.id, games: 0, cellsFor: 0, cellsAgainst: 0, wins: 0, draws: 0, losses: 0 };
    for (let k = 0; k < seeds; k++)
      for (const swap of [false, true]) {
        const s = swap ? play(SEED0 + k, b.bot, a.bot).reverse() : play(SEED0 + k, a.bot, b.bot);
        row.games++;
        row.cellsFor += s[0];
        row.cellsAgainst += s[1];
        if (s[0] > s[1]) row.wins++;
        else if (s[0] < s[1]) row.losses++;
        else row.draws++;
      }
    row.cellsFor /= row.games;
    row.cellsAgainst /= row.games;
    results.push(row);
  }

const out = join(dirname(fileURLToPath(import.meta.url)), '..', 'data', 'tournament.json');
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify({ turns: TURNS, team: TEAM, seeds, seed0: SEED0, bots: BOTS.map(({ id, name }) => ({ id, name })), results }, null, 1));

const pad = (s, n) => String(s).padEnd(n);
console.log(pad('', 10) + BOTS.map((b) => pad(b.name, 16)).join(''));
for (const a of BOTS)
  console.log(
    pad(a.name, 10) +
      BOTS.map((b) => {
        const r = results.find((x) => x.a === a.id && x.b === b.id);
        return pad(`${r.wins}/${r.draws}/${r.losses} ${r.cellsFor.toFixed(0)}-${r.cellsAgainst.toFixed(0)}`, 16);
      }).join(''),
  );

// Round-robin tournament between all robots in case6/frontend/bots.js.
// Every pair plays GAMES boards twice (once as red, once as blue).
// Usage: node case6/scripts/tournament.mjs [games]   -> writes case6/data/tournament.json
import { writeFileSync } from 'fs';
import { fileURLToPath } from 'url';
import { play, TURNS } from '../frontend/engine.js';
import { BOTS } from '../frontend/bots.js';

const GAMES = Number(process.argv[2] || 200);
const SEED0 = 1000;

const results = [];
for (const a of BOTS) {
  for (const b of BOTS) {
    // a's results against b, over both colours. a-vs-a is a mirror match.
    let cellsFor = 0, cellsAgainst = 0, wins = 0, draws = 0, losses = 0;
    for (let k = 0; k < GAMES; k++) {
      for (const aIsRed of [true, false]) {
        const s = aIsRed ? play(SEED0 + k, a.bot, b.bot) : play(SEED0 + k, b.bot, a.bot);
        const mine = aIsRed ? s[0] : s[1];
        const theirs = aIsRed ? s[1] : s[0];
        cellsFor += mine;
        cellsAgainst += theirs;
        if (mine > theirs) wins++;
        else if (mine < theirs) losses++;
        else draws++;
      }
    }
    const n = 2 * GAMES;
    results.push({ a: a.id, b: b.id, games: n, cellsFor: cellsFor / n, cellsAgainst: cellsAgainst / n, wins, draws, losses });
  }
}

const out = {
  turns: TURNS,
  boards: GAMES,
  seed0: SEED0,
  bots: BOTS.map(({ id, name }) => ({ id, name })),
  results,
};
writeFileSync(fileURLToPath(new URL('../data/tournament.json', import.meta.url)), JSON.stringify(out, null, 1));

const pad = (s, n) => String(s).padStart(n);
console.log(pad('', 9) + BOTS.map((b) => pad(b.name, 12)).join(''));
for (const a of BOTS)
  console.log(pad(a.name, 9) + BOTS.map((b) => {
    const r = results.find((x) => x.a === a.id && x.b === b.id);
    return pad(`${r.cellsFor.toFixed(0)}-${r.cellsAgainst.toFixed(0)} ${Math.round((100 * r.wins) / r.games)}%`, 12);
  }).join(''));

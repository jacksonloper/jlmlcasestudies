// Forest flags: play the hand-written robots against each other under one set of options.
//   node case6/scripts/forest_explore.mjs [layouts] [--seeding once|every] [--k 3] [--j 5] [--n 15]
//                                         [--W 31] [--H 15] [--rounds 400] [--only a,b,c] [--json]
// "Layouts" are seeds for the robots' random integers; start positions are fixed. Every pair
// plays each seed both ways round. Prints wins/draws/losses and mean captures for the row team,
// then a summary of how the options play.
import { play, DEFAULTS } from '../frontend/forest/engine.js';
import { BOTS } from '../frontend/forest/bots.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const layouts = Number(args.find((a, i) => !a.startsWith('--') && !(args[i - 1] || '').startsWith('--')) || 10);
const options = { ...DEFAULTS, seeding: opt('--seeding', DEFAULTS.seeding) };
for (const key of ['k', 'j', 'n', 'W', 'H', 'rounds']) options[key] = Number(opt(`--${key}`, DEFAULTS[key]));
const only = opt('--only', '');
const bots = only ? only.split(',').map((id) => BOTS.find((b) => b.id === id)) : BOTS;

export function roundRobin() {
  const results = [];
  for (const a of bots)
    for (const b of bots) {
      const row = { a: a.id, b: b.id, games: 0, wins: 0, draws: 0, losses: 0, capFor: 0, capAgainst: 0, scoreless: 0, treesFor: 0 };
      for (let s = 0; s < layouts; s++)
        for (const swap of [false, true]) {
          const res = swap ? play(1000 + s, b.bot, a.bot, options) : play(1000 + s, a.bot, b.bot, options);
          const [mine, theirs] = swap ? [res.captures[1], res.captures[0]] : res.captures;
          row.games++;
          row.capFor += mine;
          row.capAgainst += theirs;
          row.treesFor += res.trees[swap ? 1 : 0];
          if (mine + theirs === 0) row.scoreless++;
          if (mine > theirs) row.wins++;
          else if (mine < theirs) row.losses++;
          else row.draws++;
        }
      for (const key of ['capFor', 'capAgainst', 'treesFor']) row[key] /= row.games;
      results.push(row);
    }
  return results;
}

const results = roundRobin();
const cross = results.filter((r) => r.a !== r.b);
const total = (key) => cross.reduce((s, r) => s + r[key], 0);
const summary = {
  options,
  layouts,
  meanCapturesPerGame: +(cross.reduce((s, r) => s + (r.capFor + r.capAgainst) * r.games, 0) / total('games')).toFixed(2),
  drawn: +(total('draws') / total('games')).toFixed(3),
  scoreless: +(total('scoreless') / total('games')).toFixed(3),
  winShare: Object.fromEntries(bots.map((b) => {
    const rows = cross.filter((r) => r.a === b.id);
    const games = rows.reduce((s, r) => s + r.games, 0);
    return [b.id, +(rows.reduce((s, r) => s + r.wins + r.draws / 2, 0) / games).toFixed(3)];
  })),
};
if (args.includes('--json')) console.log(JSON.stringify({ summary, results }));
else {
  const pad = (s, n) => String(s).padEnd(n);
  console.log(JSON.stringify(options), `${2 * layouts} games a pair`);
  console.log(pad('', 16) + bots.map((b) => pad(b.id, 16)).join(''));
  for (const a of bots)
    console.log(pad(a.id, 16) + bots.map((b) => {
      const r = results.find((x) => x.a === a.id && x.b === b.id);
      return pad(`${r.wins}/${r.draws}/${r.losses} ${r.capFor.toFixed(1)}-${r.capAgainst.toFixed(1)}`, 16);
    }).join(''));
  console.log(`captures per game ${summary.meanCapturesPerGame}, drawn ${(100 * summary.drawn).toFixed(0)}%, scoreless ${(100 * summary.scoreless).toFixed(0)}%`);
  console.log('win share:', Object.entries(summary.winShare).map(([id, v]) => `${id} ${(100 * v).toFixed(0)}%`).join('  '));
}

// Forest flags: run forest_explore.mjs under a list of option settings and save a summary.
//   node case6/scripts/forest_sweep.mjs [layouts]
// Writes case6/data/forest_sweep.json: for each setting, captures per game, share of games drawn
// and scoreless, each robot's win share, and the head-to-head results of the robots with arrows
// against the same robots without.
import { execFile } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const layouts = process.argv[2] || '8';
const ROBOTS = 'rush,rush-arrows,guard,guard-arrows,keeper-arrows,fort-arrows,colonist,turtle';
const SETTINGS = [
  ['The defaults', []],
  ['Trees seed again every n rounds', ['--seeding', 'every']],
  ['Fast spread (n = 6)', ['--n', '6']],
  ['Slow spread (n = 40)', ['--n', '40']],
  ['Easy cutting (j = 2)', ['--j', '2']],
  ['Hard cutting (j = 10)', ['--j', '10']],
  ['Cheap planting (k = 1)', ['--k', '1']],
  ['Dear planting (k = 8)', ['--k', '8']],
  ['Seed every n rounds, hard cutting (j = 10)', ['--seeding', 'every', '--j', '10']],
  ['Seed every n rounds, fast spread (n = 6)', ['--seeding', 'every', '--n', '6']],
  ['Bigger board (41 × 21)', ['--W', '41', '--H', '21']],
  ['Short game (200 rounds)', ['--rounds', '200']],
];
const run = (flags) =>
  new Promise((resolve, reject) =>
    execFile('node', [join(here, 'forest_explore.mjs'), layouts, '--only', ROBOTS, '--json', ...flags], { maxBuffer: 1 << 26 }, (err, out) => (err ? reject(err) : resolve(JSON.parse(out)))),
  );
const queue = SETTINGS.map((s, i) => i);
const done = [];
await Promise.all(
  Array.from({ length: Math.min(availableParallelism(), SETTINGS.length) }, async () => {
    while (queue.length) {
      const i = queue.shift();
      const { summary, results } = await run(SETTINGS[i][1]);
      const versus = (a, b) => {
        const r = results.find((x) => x.a === a && x.b === b);
        return { wins: r.wins, draws: r.draws, losses: r.losses };
      };
      done[i] = { name: SETTINGS[i][0], ...summary, arrowsVsMute: { guard: versus('guard-arrows', 'guard'), rush: versus('rush-arrows', 'rush') } };
      console.log(`${SETTINGS[i][0]}: ${summary.meanCapturesPerGame} captures a game, ${Math.round(100 * summary.scoreless)}% scoreless`);
    }
  }),
);
writeFileSync(join(here, '..', 'data', 'forest_sweep.json'), JSON.stringify({ layouts: Number(layouts), settings: done }, null, 1) + '\n');

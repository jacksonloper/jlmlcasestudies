// Forest flags: train a linear policy (frontend/forest/policy.js) by evolution strategy.
//   node case6/scripts/forest_train.mjs [generations] [seed] --weights file.json --csv file.csv
//                                       [--arrows] [--workers n] [--init file.json] [--selfplay]
// --arrows trains the policy that sees its team's arrows and writes one on its own cell.
// Each generation tries 40 pairs of opposite random changes to the weights. A candidate plays
// six opponents with one random seed, once as red and once as blue. Candidates are ranked
// against each opponent separately and the ranks averaged. The score of a game is
//   (its captures - their captures) + (its reach - their reach),
// where reach runs from 0 (no robot ever got nearer the other flag than the start) to 1 (a robot
// touched it). Reach is there because a policy that knows nothing never captures, so captures
// alone give it nothing to climb. Policies are judged by captures only: every 10 generations the
// current weights play 10 held-out seeds (both colours) against each hand-written opponent, and
// the mean capture margin goes in the CSV.
// --init starts from the weights in a JSON file written by an earlier run.
// --selfplay changes the opponents: the weights at the start, and again every 25 generations,
// are frozen and added to a pool, and the candidates play Keeper + arrows, the newest frozen copy
// and four copies drawn at random from the pool, each with its own seed.
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { readFileSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mulberry32 } from '../frontend/engine.js';
import { play } from '../frontend/forest/engine.js';
import { BOTS } from '../frontend/forest/bots.js';
import { makeForestPolicy, N_WEIGHTS_MUTE, N_WEIGHTS_ARROWS } from '../frontend/forest/policy.js';

const LADDER = ['sitter', 'turtle', 'rush', 'guard', 'rush-arrows', 'keeper-arrows'];
// Teams a worker can play against: the hand-written ones by id, and frozen copies it has been sent.
const teams = new Map(BOTS.map((b) => [b.id, b.bot]));

// For each opponent, [mean training score, mean capture margin] over its seeds, both colours.
function score(w, opps, seeds) {
  const bot = makeForestPolicy(w);
  return opps.map((key, i) => {
    const other = teams.get(key);
    let fit = 0;
    let margin = 0;
    for (const seed of seeds[i]) {
      const a = play(seed, bot, other);
      const b = play(seed, other, bot);
      margin += a.captures[0] - a.captures[1] + b.captures[1] - b.captures[0];
      fit += a.reach[0] - a.reach[1] + b.reach[1] - b.reach[0];
    }
    const n = 2 * seeds[i].length;
    return [(fit + margin) / n, margin / n];
  });
}

if (!isMainThread) {
  parentPort.on('message', ({ id, w, opps, seeds, freeze }) => {
    if (freeze) teams.set(freeze, makeForestPolicy(w));
    else parentPort.postMessage({ id, m: score(w, opps, seeds) });
  });
} else {
  const args = process.argv.slice(2);
  const flag = (name, takesValue = true) => {
    const i = args.indexOf(name);
    if (i < 0) return undefined;
    return takesValue ? args.splice(i, 2)[1] : (args.splice(i, 1), true);
  };
  const initFile = flag('--init');
  const selfplay = flag('--selfplay', false);
  const init = initFile ? JSON.parse(readFileSync(initFile, 'utf8')) : null;
  const arrows = init ? init.arrows : !!flag('--arrows', false);
  const nWorkers = Number(flag('--workers') || availableParallelism());
  const weightsFile = flag('--weights');
  const csvFile = flag('--csv');
  if (!weightsFile || !csvFile) throw new Error('--weights and --csv are required');
  const generations = Number(args[0] || 200);
  const seed = Number(args[1] || 0);
  const N_WEIGHTS = arrows ? N_WEIGHTS_ARROWS : N_WEIGHTS_MUTE;
  const rng = mulberry32(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const PAIRS = 40;
  const SIGMA = 0.1;
  const LR = 0.03;
  const EVAL_SEEDS = Array.from({ length: 10 }, (_, k) => 500000 + k);

  const workers = Array.from({ length: Math.max(1, nWorkers) }, () => new Worker(fileURLToPath(import.meta.url)));
  const waiting = new Map();
  let next = 0;
  workers.forEach((wk) => wk.on('message', ({ id, m }) => waiting.get(id)(m)));
  const run = (w, opps, seeds) =>
    new Promise((resolve) => {
      const id = next++;
      waiting.set(id, (m) => (waiting.delete(id), resolve(m)));
      workers[id % workers.length].postMessage({ id, w, opps, seeds });
    });
  const pool = []; // keys of the frozen copies, oldest first
  const freeze = (w) => {
    const key = `frozen${pool.length}`;
    pool.push(key);
    workers.forEach((wk) => wk.postMessage({ freeze: key, w: Float64Array.from(w) }));
  };

  const theta = init ? Float64Array.from(init.weights) : new Float64Array(N_WEIGHTS);
  if (theta.length !== N_WEIGHTS) throw new Error('--init weights do not match the kind of policy');
  if (selfplay) freeze(theta);
  const checkOpps = selfplay ? [...LADDER, pool[0]] : LADDER;
  const m1 = new Float64Array(N_WEIGHTS);
  const m2 = new Float64Array(N_WEIGHTS);
  const rows = [['generation', 'margin', ...LADDER, ...(selfplay ? ['start'] : [])].join(',')];
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  let done = 0;
  const save = () => {
    const weights = Array.from(theta, (v) => +v.toFixed(4));
    writeFileSync(weightsFile, JSON.stringify({ arrows, seed, generations: done, selfplay: !!selfplay, init: initFile ? basename(initFile) : null, weights }) + '\n');
    writeFileSync(csvFile, rows.join('\n') + '\n');
  };

  for (let gen = 0; gen <= generations; gen++) {
    done = gen;
    if (gen % 10 === 0) {
      const per = await Promise.all(EVAL_SEEDS.map((s) => run(theta, checkOpps, checkOpps.map(() => [s]))));
      const m = checkOpps.map((o, i) => mean(per.map((row) => row[i][1])));
      const ladder = mean(m.slice(0, LADDER.length));
      rows.push([gen, ladder.toFixed(2), ...m.map((v) => v.toFixed(2))].join(','));
      console.log(`gen ${gen}  mean capture margin ${ladder.toFixed(2)}  ` + checkOpps.map((o, i) => `${o === pool[0] ? 'start' : o} ${m[i].toFixed(1)}`).join('  '));
      save();
    }
    if (gen === generations) break;
    if (selfplay && gen > 0 && gen % 25 === 0) freeze(theta);
    const pick = () => 1 + Math.floor(rng() * 400000);
    let opps = LADDER;
    let seeds;
    if (selfplay) {
      opps = ['keeper-arrows', pool[pool.length - 1]];
      while (opps.length < 6) opps.push(pool[Math.floor(rng() * pool.length)]);
      seeds = opps.map(() => [pick()]);
    } else {
      const one = [pick()];
      seeds = opps.map(() => one);
    }
    const noise = [];
    const jobs = [];
    for (let k = 0; k < PAIRS; k++) {
      const e = Float64Array.from({ length: N_WEIGHTS }, gauss);
      noise.push(e);
      for (const sign of [1, -1]) jobs.push(run(theta.map((v, i) => v + sign * SIGMA * e[i]), opps, seeds));
    }
    const fit = await Promise.all(jobs);
    // Rank shaping, one opponent at a time: against each opponent the candidates' scores are
    // replaced by their centred ranks (ties share a rank), and a candidate's fitness is the mean
    // of its ranks. So every opponent counts the same, however large or small its scores are;
    // otherwise the few captures to be had against a team that stays at home are drowned by the
    // swings against a team that rushes.
    const shaped = new Float64Array(fit.length);
    for (let o = 0; o < opps.length; o++) {
      const order = fit.map((f, i) => i).sort((x, y) => fit[x][o][0] - fit[y][o][0]);
      for (let lo = 0; lo < order.length; ) {
        let hi = lo;
        while (hi + 1 < order.length && fit[order[hi + 1]][o][0] === fit[order[lo]][o][0]) hi++;
        const rank = (lo + hi) / 2 / (fit.length - 1) - 0.5;
        for (let q = lo; q <= hi; q++) shaped[order[q]] += rank / opps.length;
        lo = hi + 1;
      }
    }
    const t = gen + 1;
    for (let i = 0; i < N_WEIGHTS; i++) {
      let g = 0;
      for (let k = 0; k < PAIRS; k++) g += (shaped[2 * k] - shaped[2 * k + 1]) * noise[k][i];
      g /= PAIRS * SIGMA;
      m1[i] = 0.9 * m1[i] + 0.1 * g;
      m2[i] = 0.999 * m2[i] + 0.001 * g * g;
      theta[i] += (LR * (m1[i] / (1 - 0.9 ** t))) / (Math.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8);
    }
  }
  save();
  await Promise.all(workers.map((wk) => wk.terminate()));
}

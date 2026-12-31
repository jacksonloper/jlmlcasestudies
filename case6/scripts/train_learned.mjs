// Train the Learned robot: a linear policy, by evolution strategy, against the hand-written teams.
//   node case6/scripts/train_learned.mjs [generations] [seed] [--speak] [--workers n] [--weights file.json] [--csv file.csv]
//                                        [--init file.json] [--selfplay]
// --speak trains the version that reads the floor numbers and writes one on its own cell.
// Each generation tries 40 pairs of opposite random changes to the weights. A candidate plays
// every opponent on one random layout, once as red and once as blue; its fitness is the mean
// margin in cells. Every 10 generations the current weights are scored on 10 held-out layouts
// (both colours) against every opponent, and the weights and history are saved.
// --init starts from the weights in a JSON file written by an earlier run (and takes --speak from it).
// --selfplay changes the opponents. The weights at the start, and again every 25 generations, are
// frozen and added to a pool. Each generation the candidates play six opponents, each on its own
// random layout: Pair, the newest frozen copy, and four copies drawn at random from the pool. The
// periodic check still plays the six hand-written teams, plus the frozen copy from the start.
// Writes case6/frontend/learnedWeights.js and case6/data/learned_training.csv, or, when --weights
// and --csv are given, a JSON file of weights and a CSV there instead.
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { play, mulberry32, CELLS } from '../frontend/engine.js';
import { BOTS, makeLinearBot, N_WEIGHTS as N_MUTE, N_WEIGHTS_SPEAK } from '../frontend/bots.js';

const OPPONENTS = ['painter', 'raider', 'vandal', 'warden', 'sapper', 'pair'].map((id) => BOTS.find((b) => b.id === id));

// Teams a worker can play against: the hand-written ones by id, and frozen copies it has been sent.
const teams = new Map(OPPONENTS.map((o) => [o.id, o.bot]));

// Mean margin (own cells - their cells) against each opponent, both colours. seeds[i] lists the
// layouts for opponent i.
function margins(w, opps, seeds) {
  const bot = makeLinearBot(w);
  return opps.map((key, i) => {
    const other = teams.get(key);
    let sum = 0;
    for (const seed of seeds[i]) {
      const a = play(seed, bot, other);
      const b = play(seed, other, bot);
      sum += a[0] - a[1] + b[1] - b[0];
    }
    return sum / (2 * seeds[i].length);
  });
}

if (!isMainThread) {
  parentPort.on('message', ({ id, w, opps, seeds, freeze }) => {
    if (freeze) teams.set(freeze, makeLinearBot(w));
    else parentPort.postMessage({ id, m: margins(w, opps, seeds) });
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
  const speak = init ? init.speak : flag('--speak', false);
  const nWorkers = Number(flag('--workers') || availableParallelism());
  const weightsFile = flag('--weights');
  const csvFile = flag('--csv');
  const generations = Number(args[0] || 200);
  const seed = Number(args[1] || 0);
  const N_WEIGHTS = speak ? N_WEIGHTS_SPEAK : N_MUTE;
  const rng = mulberry32(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const PAIRS = 40;
  const SIGMA = 0.1;
  const LR = 0.03;
  const EVAL_SEEDS = Array.from({ length: 10 }, (_, k) => 500000 + k);
  const here = dirname(fileURLToPath(import.meta.url));

  const workers = Array.from({ length: Math.max(1, nWorkers) }, () => new Worker(fileURLToPath(import.meta.url), { workerData }));
  const waiting = new Map();
  let next = 0;
  workers.forEach((wk) => wk.on('message', ({ id, m }) => waiting.get(id)(m)));
  const run = (w, opps, seeds) =>
    new Promise((resolve) => {
      const id = next++;
      waiting.set(id, (m) => (waiting.delete(id), resolve(m)));
      workers[id % workers.length].postMessage({ id, w, opps, seeds });
    });
  const LADDER = OPPONENTS.map((o) => o.id);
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
  const rows = [['generation', 'fitness', ...LADDER, ...(selfplay ? ['start'] : [])].join(',')];
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  let done = 0;
  const save = () => {
    const weights = Array.from(theta, (v) => +v.toFixed(4));
    if (weightsFile) writeFileSync(weightsFile, JSON.stringify({ speak: !!speak, seed, generations: done, selfplay: !!selfplay, init: initFile ? basename(initFile) : null, weights }) + '\n');
    else writeFileSync(join(here, '..', 'frontend', 'learnedWeights.js'), `// Written by case6/scripts/train_learned.mjs. Do not edit.\nexport const LEARNED_WEIGHTS = [${weights.join(',')}];\n`);
    mkdirSync(join(here, '..', 'data'), { recursive: true });
    writeFileSync(csvFile || join(here, '..', 'data', 'learned_training.csv'), rows.join('\n') + '\n');
  };

  for (let gen = 0; gen <= generations; gen++) {
    done = gen;
    if (gen % 10 === 0) {
      // One job per layout, so the check is spread over the workers; then average. "fitness" is
      // the mean over the six hand-written teams, as before.
      const per = await Promise.all(EVAL_SEEDS.map((seed) => run(theta, checkOpps, checkOpps.map(() => [seed]))));
      const m = checkOpps.map((o, i) => mean(per.map((row) => row[i])));
      const ladder = mean(m.slice(0, LADDER.length));
      rows.push([gen, ladder.toFixed(1), ...m.map((v) => v.toFixed(1))].join(','));
      console.log(`gen ${gen}  mean margin ${ladder.toFixed(1)} of ${CELLS}  ` + checkOpps.map((o, i) => `${o === pool[0] ? 'start' : o} ${m[i].toFixed(0)}`).join('  '));
      save();
    }
    if (gen === generations) break;
    if (selfplay && gen > 0 && gen % 25 === 0) freeze(theta);
    const layout = () => 1 + Math.floor(rng() * 400000);
    let opps = LADDER;
    let seeds;
    if (selfplay) {
      opps = ['pair', pool[pool.length - 1]];
      while (opps.length < 6) opps.push(pool[Math.floor(rng() * pool.length)]);
      seeds = opps.map(() => [layout()]);
    } else {
      const one = [layout()];
      seeds = opps.map(() => one);
    }
    const noise = [];
    const jobs = [];
    for (let k = 0; k < PAIRS; k++) {
      const e = Float64Array.from({ length: N_WEIGHTS }, gauss);
      noise.push(e);
      for (const sign of [1, -1]) jobs.push(run(theta.map((v, i) => v + sign * SIGMA * e[i]), opps, seeds));
    }
    const fit = (await Promise.all(jobs)).map(mean);
    // Rank shaping: replace fitness by centred rank.
    const order = fit.map((f, i) => i).sort((a, b) => fit[a] - fit[b]);
    const shaped = new Float64Array(fit.length);
    order.forEach((i, rank) => (shaped[i] = rank / (fit.length - 1) - 0.5));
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

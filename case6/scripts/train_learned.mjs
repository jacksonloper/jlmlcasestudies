// Train the Learned robot: a linear policy, by evolution strategy, against the hand-written teams.
//   node case6/scripts/train_learned.mjs [generations] [seed]
// Each generation tries 40 pairs of opposite random changes to the weights. A candidate plays
// every opponent on one random layout, once as red and once as blue; its fitness is the mean
// margin in cells. Every 10 generations the current weights are scored on 10 held-out layouts
// (both colours) against every opponent, and the weights and history are saved.
// Writes case6/frontend/learnedWeights.js and case6/data/learned_training.csv.
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { writeFileSync, mkdirSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { play, mulberry32, CELLS } from '../frontend/engine.js';
import { BOTS, makeLinearBot, N_WEIGHTS } from '../frontend/bots.js';

const OPPONENTS = ['painter', 'raider', 'vandal', 'warden', 'sapper', 'pair'].map((id) => BOTS.find((b) => b.id === id));

// Mean margin (own cells - their cells) against each opponent over the given layouts, both colours.
function margins(w, seeds) {
  const bot = makeLinearBot(w);
  return OPPONENTS.map((o) => {
    let sum = 0;
    for (const seed of seeds) {
      const a = play(seed, bot, o.bot);
      const b = play(seed, o.bot, bot);
      sum += a[0] - a[1] + b[1] - b[0];
    }
    return sum / (2 * seeds.length);
  });
}

if (!isMainThread) {
  parentPort.on('message', ({ id, w, seeds }) => parentPort.postMessage({ id, m: margins(w, seeds) }));
} else {
  const generations = Number(process.argv[2] || 200);
  const rng = mulberry32(Number(process.argv[3] || 0));
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const PAIRS = 40;
  const SIGMA = 0.1;
  const LR = 0.03;
  const EVAL_SEEDS = Array.from({ length: 10 }, (_, k) => 500000 + k);
  const here = dirname(fileURLToPath(import.meta.url));

  const workers = Array.from({ length: Math.max(1, availableParallelism()) }, () => new Worker(fileURLToPath(import.meta.url), { workerData }));
  const waiting = new Map();
  let next = 0;
  workers.forEach((wk) => wk.on('message', ({ id, m }) => waiting.get(id)(m)));
  const run = (w, seeds) =>
    new Promise((resolve) => {
      const id = next++;
      waiting.set(id, (m) => (waiting.delete(id), resolve(m)));
      workers[id % workers.length].postMessage({ id, w, seeds });
    });

  const theta = new Float64Array(N_WEIGHTS);
  const m1 = new Float64Array(N_WEIGHTS);
  const m2 = new Float64Array(N_WEIGHTS);
  const rows = [['generation', 'fitness', ...OPPONENTS.map((o) => o.id)].join(',')];
  const save = () => {
    writeFileSync(join(here, '..', 'frontend', 'learnedWeights.js'), `// Written by case6/scripts/train_learned.mjs. Do not edit.\nexport const LEARNED_WEIGHTS = [${Array.from(theta, (v) => +v.toFixed(4)).join(',')}];\n`);
    mkdirSync(join(here, '..', 'data'), { recursive: true });
    writeFileSync(join(here, '..', 'data', 'learned_training.csv'), rows.join('\n') + '\n');
  };
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

  for (let gen = 0; gen <= generations; gen++) {
    if (gen % 10 === 0) {
      const m = await run(theta, EVAL_SEEDS);
      rows.push([gen, mean(m).toFixed(1), ...m.map((v) => v.toFixed(1))].join(','));
      console.log(`gen ${gen}  mean margin ${mean(m).toFixed(1)} of ${CELLS}  ` + OPPONENTS.map((o, i) => `${o.id} ${m[i].toFixed(0)}`).join('  '));
      save();
    }
    if (gen === generations) break;
    const seeds = [1 + Math.floor(rng() * 400000)];
    const noise = [];
    const jobs = [];
    for (let k = 0; k < PAIRS; k++) {
      const e = Float64Array.from({ length: N_WEIGHTS }, gauss);
      noise.push(e);
      for (const sign of [1, -1]) jobs.push(run(theta.map((v, i) => v + sign * SIGMA * e[i]), seeds));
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

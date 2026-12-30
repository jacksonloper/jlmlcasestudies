// Test robots against each other and against the built-in ones, and print a link that opens a
// chosen game in the browser arena.
//   node case6/scripts/duel.mjs --red <robot> --blue <robot> [--layouts 20] [--seed 1]
//                               [--vs raider,lancer,...|all|none] [--site https://...] [--json]
// A robot is the id of a built-in robot (run with --list to see them) or the path of a file
// holding the body of a robot function: the same text as the page's "Write your own" box, with
// nums, cells, who, r, out in scope and a return of 0..3 (see public/llms.txt).
// The two robots play each other on `layouts` start layouts (seeds seed .. seed+layouts-1), once
// each way round. Each robot given as a file also plays every --vs robot the same way.
// Games are exactly reproducible: the browser arena with the same robots and seed plays the same
// game, with --red as red. The link printed is for the first seed; change seed= for another.
import { readFileSync, existsSync } from 'node:fs';
import { basename } from 'node:path';
import { play } from '../frontend/trail/engine.js';
import { BOTS } from '../frontend/trail/bots.js';
import { encodeBattle, compileRobot } from '../frontend/link.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  return i < 0 ? fallback : args[i + 1];
};
if (args.includes('--list')) {
  for (const b of BOTS) console.log(`${b.id.padEnd(10)} ${b.blurb}`);
  process.exit(0);
}
const DEFAULT_VS = 'claimer,raider,pusher,mender,lancemender,lancer';

function load(spec, label) {
  if (!spec) throw new Error(`--${label} is required (a built-in id or a file)`);
  const builtIn = BOTS.find((b) => b.id === spec);
  if (builtIn) return { name: builtIn.id, bot: builtIn.bot, side: { id: builtIn.id } };
  if (!existsSync(spec)) throw new Error(`--${label} ${spec}: not a built-in robot and not a file`);
  const code = readFileSync(spec, 'utf8');
  return { name: `${label}:${basename(spec)}`, bot: compileRobot(code), side: { code }, custom: true };
}

function match(a, b, layouts, seed0) {
  const row = { a: a.name, b: b.name, games: 0, wins: 0, draws: 0, losses: 0, cellsFor: 0, cellsAgainst: 0, perSeed: [] };
  for (let k = 0; k < layouts; k++) {
    const first = play(seed0 + k, a.bot, b.bot); // a is red
    const second = play(seed0 + k, b.bot, a.bot).reverse(); // a is blue
    row.perSeed.push({ seed: seed0 + k, aRed: first, aBlue: second });
    for (const [mine, theirs] of [first, second]) {
      row.games++;
      row.cellsFor += mine;
      row.cellsAgainst += theirs;
      if (mine > theirs) row.wins++;
      else if (mine < theirs) row.losses++;
      else row.draws++;
    }
  }
  row.cellsFor /= row.games;
  row.cellsAgainst /= row.games;
  return row;
}

try {
  const red = load(opt('--red'), 'red');
  const blue = load(opt('--blue'), 'blue');
  const layouts = Number(opt('--layouts', 20));
  const seed0 = Number(opt('--seed', 1));
  const site = opt('--site', 'https://jlmlcasestudies.netlify.app').replace(/\/$/, '');
  const vsArg = opt('--vs', DEFAULT_VS);
  const vs = (vsArg === 'none' ? [] : vsArg === 'all' ? BOTS.map((b) => b.id) : vsArg.split(',')).map((id) => load(id, 'vs'));

  const results = [match(red, blue, layouts, seed0)];
  for (const mine of [red, blue]) if (mine.custom) for (const other of vs) if (other.name !== red.name && other.name !== blue.name) results.push(match(mine, other, layouts, seed0));
  const link = `${site}/case6#${encodeBattle({ red: red.side, blue: blue.side, seed: seed0 })}`;

  if (args.includes('--json')) console.log(JSON.stringify({ layouts, seed0, results, link }, null, 1));
  else {
    console.log(`${layouts} layouts (seeds ${seed0}..${seed0 + layouts - 1}), each played both ways round: ${2 * layouts} games a row.`);
    console.log('wins/draws/losses and mean largest region are for the robot on the left.\n');
    for (const r of results) console.log(`${r.a.padEnd(28)} v ${r.b.padEnd(28)} ${r.wins}/${r.draws}/${r.losses}   ${r.cellsFor.toFixed(0)}-${r.cellsAgainst.toFixed(0)}`);
    const g = results[0].perSeed[0].aRed;
    console.log(`\nSeed ${seed0} with ${red.name} as red ends ${g[0]}-${g[1]}. Watch it:\n${link}`);
  }
} catch (e) {
  console.error(`duel: ${e.message}`);
  process.exit(1);
}

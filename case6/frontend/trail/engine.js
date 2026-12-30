// Case Study 6: Colour Wars, current rules ("Trail Wars"). Pure JS, no dependencies, shared by the
// browser arena and the Node scripts. The earlier rules are in ../engine.js.
//
// World: a 40x40 torus. Every cell holds a number 0..5 and is blank, red or blue. Each team has
// 16 robots on random start cells, which begin painted. Robots take turns one at a time,
// alternating teams. On its turn a robot sees the 5x5 window centred on it (numbers, colours,
// robots) and one random integer in [0, 1024]; it does not know where it is and has no memory.
// It writes a number 0..5 on the cell it is standing on, then steps N, E, S or W (or stays):
//   - onto a blank cell or its own colour: it moves there, and the cell becomes its colour;
//   - towards the other team's colour: that cell is worn down instead, and the robot stays
//     where it is. A cell that has been worn down `TAKE - 1` times goes blank (and its number
//     goes to 0), so with TAKE = 2 it takes two turns to step onto enemy colour.
//   - towards a cell with a robot on it: nothing happens.
// Score: the size of the team's largest connected region (cells joined N, E, S, W) at the end.
import { mulberry32 } from '../engine.js';

export { mulberry32 };
export const N = 40;
export const CELLS = N * N;
export const TEAM = 16;
export const TURNS = 6000; // total turns per game (187 or 188 per robot)
export const RAND_MAX = 1024;
export const NONE = 0;
export const RED = 1;
export const BLUE = 2;
// As a robot sees them.
export const OWN = 1;
export const ENEMY = 2;
export const FRIEND = 1;
export const FOE = 2;
export const DX = [0, 1, 0, -1];
export const DY = [-1, 0, 1, 0];
export const DIR_NAMES = ['north', 'east', 'south', 'west'];
export const V = (dx, dy) => (dy + 2) * 5 + (dx + 2);
export const ADJ = [V(0, -1), V(1, 0), V(0, 1), V(-1, 0)];

const wrap = (v) => ((v % N) + N) % N;

// options: turns (total turns in the game), take (turns needed to step onto an enemy cell: 1 =
// walk straight on, 2 = wear it down first, Infinity = enemy colour is a wall).
export function makeGame(seed, { turns = TURNS, take = 2 } = {}) {
  const rng = mulberry32(seed);
  const pos = [[], []];
  const taken = new Set();
  while (pos[1].length < TEAM) {
    const p = Math.floor(rng() * CELLS);
    if (taken.has(p)) continue;
    taken.add(p);
    pos[pos[0].length > pos[1].length ? 1 : 0].push(p);
  }
  const g = {
    turns,
    take,
    nums: new Uint8Array(CELLS),
    cols: new Uint8Array(CELLS),
    wear: new Uint8Array(CELLS), // how many times a coloured cell has been worn down
    pos,
    at: new Int8Array(CELLS).fill(-1),
    turn: 0,
    rng,
    last: null, // { team, k, action, r, result } for the most recent turn; result is 'moved', 'wore down', 'blocked' or 'stayed'
    vn: new Uint8Array(25),
    vc: new Uint8Array(25),
    vw: new Uint8Array(25),
    out: new Uint8Array(1),
  };
  pos.forEach((cells, team) => cells.forEach((p) => ((g.at[p] = team), (g.cols[p] = team + 1))));
  return g;
}

export function look(g, team, p) {
  const px = p % N;
  const py = (p - px) / N;
  let k = 0;
  for (let dy = -2; dy <= 2; dy++) {
    const row = wrap(py + dy) * N;
    for (let dx = -2; dx <= 2; dx++) {
      const i = row + wrap(px + dx);
      const c = g.cols[i];
      g.vn[k] = g.nums[i];
      g.vc[k] = c === NONE ? NONE : c === team + 1 ? OWN : ENEMY;
      g.vw[k] = g.at[i] < 0 || i === p ? 0 : g.at[i] === team ? FRIEND : FOE;
      k++;
    }
  }
}

// bots = [redBot, blueBot]; a bot is (nums25, cells25, who25, r, out1) => 0..3 (N, E, S, W) or
// anything else to stay. out[0] arrives holding the number under the robot; what the bot leaves
// there is written back.
export function step(g, bots) {
  if (g.turn >= g.turns) return false;
  const team = g.turn & 1;
  const k = (g.turn >> 1) % TEAM;
  const p = g.pos[team][k];
  look(g, team, p);
  const r = Math.floor(g.rng() * (RAND_MAX + 1));
  g.out[0] = g.nums[p];
  let d = -1;
  try {
    d = bots[team](g.vn, g.vc, g.vw, r, g.out);
    if (g.out[0] <= 5) g.nums[p] = g.out[0];
  } catch {
    d = -1;
  }
  g.turn++;
  g.last = { team, k, action: d, r, result: 'stayed' };
  if (!Number.isInteger(d) || d < 0 || d > 3) return true;
  g.last.result = 'blocked';
  const px = p % N;
  const t = wrap((p - px) / N + DY[d]) * N + wrap(px + DX[d]);
  if (g.at[t] >= 0) return true;
  const mine = team + 1;
  if (g.cols[t] !== NONE && g.cols[t] !== mine) {
    if (g.take === Infinity) return true;
    g.last.result = 'wore down';
    if (++g.wear[t] < g.take - 1) return true;
    g.cols[t] = NONE;
    g.nums[t] = 0;
    g.wear[t] = 0;
    if (g.take > 1) return true; // worn down to blank; the robot stays where it is
  }
  g.last.result = 'moved';
  g.at[p] = -1;
  g.at[t] = team;
  g.pos[team][k] = t;
  g.cols[t] = mine;
  g.wear[t] = 0;
  return true;
}

// For each team: [largest connected region, cells of its colour, number of regions].
export function tally(g) {
  const seen = new Uint8Array(CELLS);
  const stack = new Int32Array(CELLS);
  const res = [[0, 0, 0], [0, 0, 0]];
  for (let s = 0; s < CELLS; s++) {
    const c = g.cols[s];
    if (c === NONE || seen[s]) continue;
    let size = 0;
    let top = 0;
    stack[top++] = s;
    seen[s] = 1;
    while (top) {
      const i = stack[--top];
      size++;
      const x = i % N;
      const y = (i - x) / N;
      for (let j = 0; j < 4; j++) {
        const q = wrap(y + DY[j]) * N + wrap(x + DX[j]);
        if (!seen[q] && g.cols[q] === c) {
          seen[q] = 1;
          stack[top++] = q;
        }
      }
    }
    const r = res[c - 1];
    r[1] += size;
    r[2]++;
    if (size > r[0]) r[0] = size;
  }
  return res;
}

// Final [red, blue] scores: each team's largest connected region.
export function play(seed, redBot, blueBot, options) {
  const g = makeGame(seed, options);
  const bots = [redBot, blueBot];
  while (step(g, bots));
  const t = tally(g);
  return [t[0][0], t[1][0]];
}

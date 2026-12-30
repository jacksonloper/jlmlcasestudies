// Case Study 6: Colour Wars — game engine.
// Pure JS with no dependencies, shared by the browser arena and the Node scripts.
//
// World: a 20x20 torus. Every cell holds a number 0..5 (all 0 at the start) and is blank,
// red, half-red, blue or half-blue. Each team has four robots, which start at fixed, equally
// spaced cells: red down one column, blue down the opposite one. Robots take turns one at a
// time, alternating teams. A robot's action is a deterministic function of what is in the 5x5
// window centred on it (numbers, cell colours, other robots) plus one random integer in
// [0, 1024]. It does not know where it is. Each turn it may also rewrite, for free, the
// numbers in the 3x3 block centred on it: that is the only memory, and the only way
// team-mates can leave each other messages.
//
// A robot can walk on blank cells and on its own team's colour (full or half), never on the
// other team's. Score: at the end, each cell belongs to the team whose nearest robot has the
// strictly shorter walk to it. The team with more cells wins.

export const N = 20;
export const CELLS = N * N;
export const TEAM = 4; // robots per team
export const TURNS = 8000; // total turns per game (1000 per robot)
export const RAND_MAX = 1024; // random integer is uniform on 0..1024 inclusive

// Cell colours on the board.
export const NONE = 0;
export const RED = 1;
export const RED_HALF = 2;
export const BLUE = 3;
export const BLUE_HALF = 4;
// Cell colours as a robot sees them (so one policy can play either side).
export const OWN = 1;
export const OWN_HALF = 2;
export const ENEMY = 3;
export const ENEMY_HALF = 4;
export const N_STATES = 5;
// Robots as a robot sees them.
export const FRIEND = 1;
export const FOE = 2;

// Actions. Anything else (or an illegal action) is cancelled: the robot does nothing.
export const MOVE = 0; // MOVE + d  : step one cell in direction d (onto blank or own colour, if no robot is there)
export const LAY = 4; // LAY + d   : make the neighbour in direction d full own colour (from blank or own half)
export const ERASE = 8; // ERASE + d : wear the coloured neighbour in direction d down one level (either colour):
//                         full -> half, half -> blank. A half cell cannot go to blank while it
//                         touches a full cell of the same colour (N, E, S or W).
export const N_ACTIONS = 12;
export const DIRS = ['N', 'E', 'S', 'W'];
export const DX = [0, 1, 0, -1];
export const DY = [-1, 0, 1, 0];
export const ACTION_NAMES = [
  'move N', 'move E', 'move S', 'move W',
  'lay N', 'lay E', 'lay S', 'lay W',
  'erase N', 'erase E', 'erase S', 'erase W',
];

// Index into the 25-long view arrays for offset (dx, dy), each in -2..2. North is dy = -1.
export const V = (dx, dy) => (dy + 2) * 5 + (dx + 2);
// View indices of the four neighbours, in N, E, S, W order.
export const ADJ = [V(0, -1), V(1, 0), V(0, 1), V(-1, 0)];
// The 3x3 write block, row by row (index 4 is the robot's own cell), as view indices...
export const BLOCK = [V(-1, -1), V(0, -1), V(1, -1), V(-1, 0), V(0, 0), V(1, 0), V(-1, 1), V(0, 1), V(1, 1)];
// ...and the position in that block of each neighbour, in N, E, S, W order.
export const OUT_ADJ = [1, 5, 7, 3];
export const OUT_SELF = 4;

// Fixed start cells: red in column 5, blue in column 15, rows 2, 7, 12 and 17.
export const START_COLUMN = [5, 15];
export const START_ROWS = [2, 7, 12, 17];

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const wrap = (v) => ((v % N) + N) % N;
const fullOf = (c) => (c === RED_HALF ? RED : c === BLUE_HALF ? BLUE : c);
const teamOf = (c) => (c === NONE ? -1 : c <= RED_HALF ? 0 : 1);

// A fresh game. The seed only drives the per-turn random integers.
export function makeGame(seed) {
  const g = {
    nums: new Uint8Array(CELLS),
    cols: new Uint8Array(CELLS),
    pos: [0, 1].map((team) => START_ROWS.map((y) => y * N + START_COLUMN[team])), // pos[team][k]
    at: new Int8Array(CELLS).fill(-1), // which team has a robot on each cell (-1 = none)
    turn: 0,
    rng: mulberry32(seed),
    last: null, // { team, k, action, legal, r } for the most recent turn
    // scratch buffers handed to the bots
    vn: new Uint8Array(25),
    vc: new Uint8Array(25),
    vw: new Uint8Array(25),
    out: new Uint8Array(9),
  };
  g.pos.forEach((cells, team) => cells.forEach((p) => (g.at[p] = team)));
  return g;
}

// Fill g.vn / g.vc / g.vw with what the robot on cell p of `team` sees.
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
      // own colours keep codes 1, 2; enemy colours become 3, 4
      g.vc[k] = c === NONE ? NONE : teamOf(c) === team ? (c === fullOf(c) ? OWN : OWN_HALF) : c === fullOf(c) ? ENEMY : ENEMY_HALF;
      g.vw[k] = g.at[i] < 0 || i === p ? 0 : g.at[i] === team ? FRIEND : FOE;
      k++;
    }
  }
}

// Apply `action` for robot k of `team`. Returns true if it was legal (and so happened).
export function apply(g, team, k, action) {
  if (!Number.isInteger(action) || action < 0 || action >= N_ACTIONS) return false;
  const d = action & 3;
  const p = g.pos[team][k];
  const px = p % N;
  const py = (p - px) / N;
  const tx = wrap(px + DX[d]);
  const ty = wrap(py + DY[d]);
  const t = ty * N + tx;
  const c = g.cols[t];
  const mine = c !== NONE && teamOf(c) === team;
  if (action < LAY) {
    if (g.at[t] >= 0 || (c !== NONE && !mine)) return false;
    g.at[p] = -1;
    g.at[t] = team;
    g.pos[team][k] = t;
    return true;
  }
  if (action < ERASE) {
    // Blank or own half becomes full own colour. Not under one of the other team's robots.
    const full = team === 0 ? RED : BLUE;
    if (c === full || (c !== NONE && !mine) || g.at[t] === 1 - team) return false;
    g.cols[t] = full;
    return true;
  }
  if (c === NONE) return false;
  if (c === fullOf(c)) {
    g.cols[t] = c + 1; // full -> half
    return true;
  }
  const full = fullOf(c);
  for (let j = 0; j < 4; j++) if (g.cols[wrap(ty + DY[j]) * N + wrap(tx + DX[j])] === full) return false;
  g.cols[t] = NONE;
  return true;
}

// Write the robot's 3x3 block of numbers back to the board. Values outside 0..5 are ignored.
function write(g, p) {
  const px = p % N;
  const py = (p - px) / N;
  let k = 0;
  for (let dy = -1; dy <= 1; dy++) {
    const row = wrap(py + dy) * N;
    for (let dx = -1; dx <= 1; dx++) {
      const v = g.out[k++];
      if (v <= 5) g.nums[row + wrap(px + dx)] = v;
    }
  }
}

// Play one turn. bots = [redBot, blueBot]; every robot of a team runs the same bot, which is
// (nums25, cells25, who25, r, out9) => action. `out` arrives holding the current numbers of
// the 3x3 block; whatever the bot leaves in it is written back (before the action, and
// whether or not the action is legal).
export function step(g, bots) {
  if (g.turn >= TURNS) return false;
  const team = g.turn & 1; // red, blue, red, blue, ...
  const k = (g.turn >> 1) % TEAM; // ... each team cycling through its four robots
  const p = g.pos[team][k];
  look(g, team, p);
  const r = Math.floor(g.rng() * (RAND_MAX + 1));
  for (let j = 0; j < 9; j++) g.out[j] = g.vn[BLOCK[j]];
  let action = -1;
  try {
    action = bots[team](g.vn, g.vc, g.vw, r, g.out);
    write(g, p);
  } catch {
    action = -1; // a bot that throws forfeits its turn, writes included
  }
  const legal = apply(g, team, k, action);
  g.last = { team, k, action, legal, r };
  g.turn++;
  return true;
}

// Walking distance from the nearest robot of `team` to every cell (-1 if unreachable).
// A team walks through blank cells and its own colour. Robots do not block.
function distances(g, team) {
  const dist = new Int16Array(CELLS).fill(-1);
  const queue = new Int16Array(CELLS);
  let head = 0;
  let tail = 0;
  for (const p of g.pos[team]) {
    dist[p] = 0;
    queue[tail++] = p;
  }
  while (head < tail) {
    const p = queue[head++];
    const px = p % N;
    const py = (p - px) / N;
    for (let j = 0; j < 4; j++) {
      const t = wrap(py + DY[j]) * N + wrap(px + DX[j]);
      const c = g.cols[t];
      if (dist[t] < 0 && (c === NONE || teamOf(c) === team)) {
        dist[t] = dist[p] + 1;
        queue[tail++] = t;
      }
    }
  }
  return dist;
}

// Who holds each cell right now: 0 = nobody, 1 = red, 2 = blue. A cell belongs to the team
// with the strictly shorter walk to it; ties and cells nobody can reach belong to nobody.
export function territory(g) {
  const a = distances(g, 0);
  const b = distances(g, 1);
  const owner = new Uint8Array(CELLS);
  const score = [0, 0];
  for (let i = 0; i < CELLS; i++) {
    if (a[i] >= 0 && (b[i] < 0 || a[i] < b[i])) {
      owner[i] = 1;
      score[0]++;
    } else if (b[i] >= 0 && (a[i] < 0 || b[i] < a[i])) {
      owner[i] = 2;
      score[1]++;
    }
  }
  return { owner, score };
}

export function play(seed, redBot, blueBot) {
  const g = makeGame(seed);
  const bots = [redBot, blueBot];
  while (step(g, bots));
  return territory(g).score;
}

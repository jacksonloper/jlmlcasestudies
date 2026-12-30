// Case Study 6: Void Wars — game engine.
// Pure JS with no dependencies, shared by the browser arena and the Node scripts.
//
// World: a 20x20 torus. Every cell holds a number 0..5 (all 0 at the start) and is
// blank, void or half-erased void. Two robots, red and blue, take turns.
// A robot's action is a deterministic function of the numbers and cell states in the
// 5x5 window centred on it (including the other robot, if it is in the window), plus
// one random integer in [0, 1024]. Besides its action, a robot may each turn rewrite,
// for free, the numbers in the 3x3 block centred on it. The numbers are the only
// memory the robots have.
//
// Score: at the end, each cell that is not void belongs to the robot with the strictly
// shorter walking path to it (paths cannot cross void). The robot with more cells wins.

export const N = 20;
export const CELLS = N * N;
export const TURNS = 4000; // total turns per game (2000 per robot)
export const RAND_MAX = 1024; // random integer is uniform on 0..1024 inclusive

// Cell states, on the board and as a robot sees them.
export const NONE = 0; // blank: the only kind of cell a robot can stand on or walk through
export const FOE = 1; // (view only) the blank cell the other robot is standing on
// It takes two erases to turn void back into blank: VOID -> HALF -> blank. The second
// step is not allowed while any of the cell's four neighbours is full VOID, so a wall of
// void two cells thick can never be opened from one side.
export const VOID = 2;
export const HALF = 3;
export const N_STATES = 4;

// Actions. Anything else (or an illegal action) is cancelled: the robot does nothing.
export const MOVE = 0; // MOVE + d  : step one cell in direction d (onto a blank cell)
export const FILL = 4; // FILL + d  : turn the blank neighbour in direction d into void
export const ERASE = 8; // ERASE + d : wear down the void neighbour in direction d by one step
export const N_ACTIONS = 12;
export const DIRS = ['N', 'E', 'S', 'W'];
export const DX = [0, 1, 0, -1];
export const DY = [-1, 0, 1, 0];
export const ACTION_NAMES = [
  'move N', 'move E', 'move S', 'move W',
  'void N', 'void E', 'void S', 'void W',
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

// A fresh game: all numbers 0, all cells blank, two distinct random start cells.
export function makeGame(seed) {
  const rng = mulberry32(seed);
  const red = Math.floor(rng() * CELLS);
  let blue = Math.floor(rng() * CELLS);
  while (blue === red) blue = Math.floor(rng() * CELLS);
  return {
    nums: new Uint8Array(CELLS),
    cols: new Uint8Array(CELLS), // NONE, VOID or HALF
    pos: [red, blue], // cell index of the red robot, then the blue robot
    turn: 0,
    rng,
    last: null, // { who, action, legal, r } for the most recent turn
    // scratch buffers handed to the bots
    vn: new Uint8Array(25),
    vc: new Uint8Array(25),
    out: new Uint8Array(9),
  };
}

// Fill g.vn / g.vc with what robot `who` (0 = red, 1 = blue) sees.
export function look(g, who) {
  const p = g.pos[who];
  const px = p % N;
  const py = (p - px) / N;
  const foe = g.pos[1 - who];
  let k = 0;
  for (let dy = -2; dy <= 2; dy++) {
    const row = wrap(py + dy) * N;
    for (let dx = -2; dx <= 2; dx++) {
      const i = row + wrap(px + dx);
      g.vn[k] = g.nums[i];
      g.vc[k] = i === foe ? FOE : g.cols[i];
      k++;
    }
  }
}

// Apply `action` for robot `who`. Returns true if it was legal (and so happened).
export function apply(g, who, action) {
  if (!Number.isInteger(action) || action < 0 || action >= N_ACTIONS) return false;
  const d = action & 3;
  const p = g.pos[who];
  const px = p % N;
  const py = (p - px) / N;
  const tx = wrap(px + DX[d]);
  const ty = wrap(py + DY[d]);
  const t = ty * N + tx;
  const c = g.cols[t];
  if (action < ERASE) {
    // Moving and voiding both need a blank target that the other robot is not standing on.
    if (c !== NONE || g.pos[1 - who] === t) return false;
    if (action < FILL) g.pos[who] = t;
    else g.cols[t] = VOID;
    return true;
  }
  if (c === VOID) {
    g.cols[t] = HALF;
    return true;
  }
  if (c !== HALF) return false;
  for (let k = 0; k < 4; k++) if (g.cols[wrap(ty + DY[k]) * N + wrap(tx + DX[k])] === VOID) return false;
  g.cols[t] = NONE;
  return true;
}

// Write the robot's 3x3 block of numbers back to the board. Values outside 0..5 are ignored.
function write(g, who) {
  const p = g.pos[who];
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

// Play one turn. bots = [redBot, blueBot]; a bot is (nums25, cells25, r, out9) => action.
// `out` arrives holding the current numbers of the 3x3 block; whatever the bot leaves in it
// is written back (before the action, and whether or not the action is legal).
export function step(g, bots) {
  if (g.turn >= TURNS) return false;
  const who = g.turn & 1; // red moves on even turns, blue on odd
  look(g, who);
  const r = Math.floor(g.rng() * (RAND_MAX + 1));
  for (let k = 0; k < 9; k++) g.out[k] = g.vn[BLOCK[k]];
  let action = -1;
  try {
    action = bots[who](g.vn, g.vc, r, g.out);
    write(g, who);
  } catch {
    action = -1; // a bot that throws forfeits its turn, writes included
  }
  const legal = apply(g, who, action);
  g.last = { who, action, legal, r };
  g.turn++;
  return true;
}

// Walking distance from robot `who` to every cell (-1 if unreachable). Only blank cells can be
// walked through; the other robot does not block.
function distances(g, who) {
  const dist = new Int16Array(CELLS).fill(-1);
  const queue = new Int16Array(CELLS);
  let head = 0;
  let tail = 0;
  dist[g.pos[who]] = 0;
  queue[tail++] = g.pos[who];
  while (head < tail) {
    const p = queue[head++];
    const px = p % N;
    const py = (p - px) / N;
    for (let k = 0; k < 4; k++) {
      const t = wrap(py + DY[k]) * N + wrap(px + DX[k]);
      if (dist[t] < 0 && g.cols[t] === NONE) {
        dist[t] = dist[p] + 1;
        queue[tail++] = t;
      }
    }
  }
  return dist;
}

// Who holds each cell right now: 0 = nobody, 1 = red, 2 = blue. A cell belongs to the robot
// with the strictly shorter walking path to it; ties and unreachable cells belong to nobody.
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

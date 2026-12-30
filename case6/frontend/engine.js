// Case Study 6: Paint Wars — game engine.
// Pure JS with no dependencies, shared by the browser arena and the Node scripts.
//
// World: a 20x20 torus. Every cell holds a number 0..5 (all 0 at the start) and is
// blank, red, blue or void. One red robot and one blue robot take turns.
// The goal is to finish with more cells in your colour than the other robot.
// A robot's action is a deterministic function of the numbers and colours in
// the 5x5 window centred on it (including the other robot, if it is in the window),
// plus one random integer in [0, 1024].
// Besides its action, a robot may each turn rewrite, for free, the numbers in the
// 3x3 block centred on it. The numbers are the only memory the robots have.

export const N = 20;
export const CELLS = N * N;
export const TURNS = 2000; // total turns per game (1000 per robot)
export const RAND_MAX = 1024; // random integer is uniform on 0..1024 inclusive

// Colours on the board.
export const NONE = 0;
export const RED = 1;
export const BLUE = 2;
// Colours as a robot sees them (so one policy can play either side).
export const OWN = 1;
export const ENEMY = 2;
export const FOE = 3; // the (blank) cell the other robot is standing on
// Void: a cell that is neither blank nor coloured. Nobody can enter it or paint it.
// It takes two erases to turn void back into blank: VOID -> HALF -> blank. The second
// step is not allowed while any of the cell's four neighbours is full VOID, so a wall of
// void two cells thick can never be opened from one side.
export const VOID = 4;
export const HALF = 5;

// Actions. Anything else (or an illegal action) is cancelled: the robot does nothing.
export const MOVE = 0; // MOVE + d  : step one cell in direction d
export const PAINT = 4; // PAINT + d : colour the blank neighbour in direction d with own colour
export const ERASE = 8; // ERASE + d : blank the coloured neighbour in direction d (either colour),
//                         or wear down a void neighbour by one step
export const FILL = 12; // FILL + d  : turn the blank neighbour in direction d into void
export const N_ACTIONS = 16;
export const DIRS = ['N', 'E', 'S', 'W'];
export const DX = [0, 1, 0, -1];
export const DY = [-1, 0, 1, 0];
export const ACTION_NAMES = [
  'move N', 'move E', 'move S', 'move W',
  'paint N', 'paint E', 'paint S', 'paint W',
  'erase N', 'erase E', 'erase S', 'erase W',
  'void N', 'void E', 'void S', 'void W',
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

// A fresh game: all numbers 0, all colours blank, two distinct random start cells.
export function makeGame(seed) {
  const rng = mulberry32(seed);
  const nums = new Uint8Array(CELLS);
  const red = Math.floor(rng() * CELLS);
  let blue = Math.floor(rng() * CELLS);
  while (blue === red) blue = Math.floor(rng() * CELLS);
  return {
    nums,
    cols: new Uint8Array(CELLS),
    pos: [red, blue], // cell index of the red robot, then the blue robot
    turn: 0,
    score: [0, 0], // number of red cells, number of blue cells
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
  const mine = who + 1;
  let k = 0;
  for (let dy = -2; dy <= 2; dy++) {
    const row = wrap(py + dy) * N;
    for (let dx = -2; dx <= 2; dx++) {
      const i = row + wrap(px + dx);
      const c = g.cols[i];
      g.vn[k] = g.nums[i];
      g.vc[k] = i === g.pos[1 - who] ? FOE : c === NONE || c >= VOID ? c : c === mine ? OWN : ENEMY;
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
  const t = wrap(py + DY[d]) * N + wrap(px + DX[d]);
  const occupied = g.pos[1 - who] === t;
  const c = g.cols[t];
  if (action < PAINT) {
    // Robots cannot enter coloured cells (of either colour), void, or the other robot's cell.
    if (c !== NONE || occupied) return false;
    g.pos[who] = t;
    return true;
  }
  if (action < ERASE) {
    // Only blank cells can be painted, and not the cell the other robot stands on.
    if (c !== NONE || occupied) return false;
    g.cols[t] = who + 1;
    g.score[who]++;
    return true;
  }
  if (action < FILL) {
    // Any coloured cell can be blanked in one go; void takes two.
    if (c === NONE) return false;
    if (c === VOID) g.cols[t] = HALF;
    else {
      if (c === HALF) {
        const tx = t % N;
        const ty = (t - tx) / N;
        for (let k = 0; k < 4; k++) if (g.cols[wrap(ty + DY[k]) * N + wrap(tx + DX[k])] === VOID) return false;
      }
      g.cols[t] = NONE;
      if (c !== HALF) g.score[c - 1]--;
    }
    return true;
  }
  // Only blank cells can be turned into void, and not the cell the other robot stands on.
  if (c !== NONE || occupied) return false;
  g.cols[t] = VOID;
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

// Play one turn. bots = [redBot, blueBot]; a bot is (nums25, cols25, r, out9) => action.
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

export function play(seed, redBot, blueBot) {
  const g = makeGame(seed);
  const bots = [redBot, blueBot];
  while (step(g, bots));
  return g.score;
}

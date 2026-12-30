// Case Study 6: Paint Wars — game engine.
// Pure JS with no dependencies, shared by the browser arena and the Node scripts.
//
// World: a 20x20 torus. Every cell holds a fixed number 0..5 and a colour
// (none / red / blue). One red robot and one blue robot take turns.
// The goal is to finish with more cells in your colour than the other robot.
// A robot's action is a deterministic function of the numbers and colours in
// the 5x5 window centred on it, plus one random integer in [0, 1024].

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

// Actions. Anything else (or an illegal action) is cancelled: the robot does nothing.
export const MOVE = 0; // MOVE + d  : step one cell in direction d
export const PAINT = 4; // PAINT + d : colour the blank neighbour in direction d with own colour
export const ERASE = 8; // ERASE + d : blank the coloured neighbour in direction d (either colour)
export const N_ACTIONS = 12;
export const DIRS = ['N', 'E', 'S', 'W'];
export const DX = [0, 1, 0, -1];
export const DY = [-1, 0, 1, 0];
export const ACTION_NAMES = [
  'move N', 'move E', 'move S', 'move W',
  'paint N', 'paint E', 'paint S', 'paint W',
  'erase N', 'erase E', 'erase S', 'erase W',
];

// Index into the 25-long view arrays for offset (dx, dy), each in -2..2. North is dy = -1.
export const V = (dx, dy) => (dy + 2) * 5 + (dx + 2);
// View indices of the four neighbours, in N, E, S, W order.
export const ADJ = [V(0, -1), V(1, 0), V(0, 1), V(-1, 0)];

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

// A fresh game: iid uniform numbers, blank colours, two distinct random start cells.
export function makeGame(seed) {
  const rng = mulberry32(seed);
  const nums = new Uint8Array(CELLS);
  for (let i = 0; i < CELLS; i++) nums[i] = Math.floor(rng() * 6);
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
      g.vc[k] = c === NONE ? NONE : c === mine ? OWN : ENEMY;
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
    // Robots cannot enter coloured cells (of either colour) or the other robot's cell.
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
  // Any coloured cell can be blanked.
  if (c === NONE) return false;
  g.cols[t] = NONE;
  g.score[c - 1]--;
  return true;
}

// Play one turn. bots = [redBot, blueBot]; a bot is (nums25, cols25, r) => action.
export function step(g, bots) {
  if (g.turn >= TURNS) return false;
  const who = g.turn & 1; // red moves on even turns, blue on odd
  look(g, who);
  const r = Math.floor(g.rng() * (RAND_MAX + 1));
  let action = -1;
  try {
    action = bots[who](g.vn, g.vc, r);
  } catch {
    action = -1; // a bot that throws forfeits its turn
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

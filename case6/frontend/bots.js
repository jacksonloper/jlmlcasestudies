// Case Study 6: Paint Wars — the robots.
// A robot is a pure function (nums, cols, r) => action where
//   nums[25] : the numbers 0..5 in the 5x5 window (row by row, north first; index 12 is the robot's cell)
//   cols[25] : the colours in the window: 0 = blank, 1 = own colour, 2 = enemy colour
//   r        : one random integer in 0..1024
// Robots have no memory and cannot see each other: the board is their only memory.
import { V, ADJ, MOVE, PAINT, ERASE, NONE, OWN, ENEMY, RAND_MAX } from './engine.js';
import EVOLVED_WEIGHTS from './evolvedWeights.js';

// View indices of the cells on each side of the robot (the two rows/columns facing direction d).
const SIDE = [0, 1, 2, 3].map((d) => {
  const out = [];
  for (let dy = -2; dy <= 2; dy++)
    for (let dx = -2; dx <= 2; dx++) {
      const ahead = d === 0 ? -dy : d === 1 ? dx : d === 2 ? dy : -dx;
      if (ahead > 0) out.push(V(dx, dy));
    }
  return out;
});
// For each direction d: the three cells next to the neighbour in direction d, other than the robot's own cell.
const BEYOND = [
  [V(0, -2), V(-1, -1), V(1, -1)],
  [V(2, 0), V(1, -1), V(1, 1)],
  [V(0, 2), V(-1, 1), V(1, 1)],
  [V(-2, 0), V(-1, -1), V(-1, 1)],
];

const count = (cols, cells, colour) => {
  let n = 0;
  for (const i of cells) if (cols[i] === colour) n++;
  return n;
};

// Pick the direction with the best score among `dirs`; ties are broken by the random integer.
function best(dirs, score, r) {
  let top = -Infinity;
  let pick = [];
  for (const d of dirs) {
    const s = score(d);
    if (s > top) {
      top = s;
      pick = [d];
    } else if (s === top) pick.push(d);
  }
  return pick[r % pick.length];
}

// --- Random: a uniformly random action, most of which are illegal. -----------------------
export function randomBot(nums, cols, r) {
  return r % 12;
}

// --- Magpie: paint everything next to you, but always keep one way out. ------------------
function magpieCore(cols, r) {
  const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE);
  const open = (d) => count(cols, SIDE[d], NONE);
  if (blank.length >= 2) {
    // Paint the neighbour that leads to the least open space; keep the best exit for last.
    return PAINT + best(blank, (d) => -open(d), r);
  }
  if (blank.length === 1) {
    const d = blank[0];
    if (count(cols, BEYOND[d], NONE) > 0) return MOVE + d;
    // The only exit is a dead end. With no memory, "step in" and "fill it" must be told apart by
    // direction alone or the robot dithers: step in if it lies north or east, fill it otherwise.
    return d < 2 ? MOVE + d : PAINT + d;
  }
  // Boxed in. Erase enemy paint if any is in reach (and then repaint it, by the rule above).
  const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === ENEMY);
  if (enemy.length) return ERASE + enemy[r % enemy.length];
  // Otherwise tunnel through own paint, north or east only, towards whichever side shows more
  // cells that are not yet ours. Together with the dead-end rule this makes a straight tunnel:
  // erase ahead, step in, repaint behind.
  return ERASE + best([0, 1], (d) => SIDE[d].length - count(cols, SIDE[d], OWN), r);
}
export function magpie(nums, cols, r) {
  return magpieCore(cols, r);
}

// --- Raider: go after enemy paint first, otherwise behave like Magpie. --------------------
export function raider(nums, cols, r) {
  const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === ENEMY);
  if (enemy.length) return ERASE + enemy[r % enemy.length];
  if (count(cols, SIDE[0], ENEMY) + count(cols, SIDE[2], ENEMY) + count(cols, SIDE[1], ENEMY) + count(cols, SIDE[3], ENEMY) > 0) {
    // Enemy paint in sight but not in reach: walk towards it if a blank cell leads that way.
    const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE && count(cols, SIDE[d], ENEMY) > 0);
    if (blank.length) return MOVE + best(blank, (d) => count(cols, SIDE[d], ENEMY), r);
  }
  return magpieCore(cols, r);
}

// --- Vandal: never paints. Erases enemy paint and wanders looking for more. --------------
export function vandal(nums, cols, r) {
  const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === ENEMY);
  if (enemy.length) return ERASE + enemy[r % enemy.length];
  const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE);
  if (!blank.length) return ERASE + (r % 4);
  // Mostly head for enemy paint; one move in eight is random so it does not get stuck.
  if (r % 8 === 0) return MOVE + blank[(r >> 3) % blank.length];
  return MOVE + best(blank, (d) => count(cols, SIDE[d], ENEMY), r >> 3);
}

// --- Plough: drive east painting the cells to the north and south. -----------------------
// It uses the numbers as a convention: cells numbered 0 are never painted, so they stay
// open as doors between its lanes.
export function plough(nums, cols, r) {
  const [n, e, s, w] = ADJ;
  // Own paint to the east or west means it is standing in a door: go through without painting.
  if (cols[e] === OWN || cols[w] === OWN) {
    if (cols[s] === NONE) return MOVE + 2;
    if (cols[n] === NONE) return MOVE + 0;
  }
  if (cols[n] === NONE && nums[n] !== 0) return PAINT + 0;
  if (cols[s] === NONE && nums[s] !== 0) return PAINT + 2;
  // Nothing to paint here. One time in four, change lane if there is a door.
  if (r % 4 === 0) {
    if (cols[s] === NONE) return MOVE + 2;
    if (cols[n] === NONE) return MOVE + 0;
  }
  if (cols[e] === NONE) return MOVE + 1;
  if (cols[e] === ENEMY) return ERASE + 1;
  if (cols[s] === NONE) return MOVE + 2;
  if (cols[n] === NONE) return MOVE + 0;
  if (cols[w] === NONE) return MOVE + 3;
  return ERASE + 1;
}

// --- Evolved: a linear softmax policy whose weights were found by an evolution strategy. --
// For each action type (move / paint / erase) and direction, the view is rotated so that
// direction points north, and the logit is
//     bias[type] + sum over the 25 cells of  A[type][cell][colour] + B[type][cell][colour] * number / 5.
// Actions the view shows to be illegal are masked out, and the random integer picks from
// the softmax. 3 * (1 + 25 * 3 * 2) = 453 weights in all.
export const N_WEIGHTS = 3 * (1 + 150);
// ROT[d][k]: the view index that sits at canonical position k once direction d is rotated to north.
const ROT = [0, 1, 2, 3].map((d) => {
  const out = new Uint8Array(25);
  for (let dy = -2; dy <= 2; dy++)
    for (let dx = -2; dx <= 2; dx++) {
      let x = dx;
      let y = dy;
      for (let i = 0; i < d; i++) [x, y] = [-y, x];
      out[V(dx, dy)] = V(x, y);
    }
  return out;
});

export function makeLinearBot(w) {
  const logits = new Float64Array(12);
  return (nums, cols, r) => {
    let max = -Infinity;
    for (let t = 0; t < 3; t++) {
      const base = t * 151;
      for (let d = 0; d < 4; d++) {
        const a = t * 4 + d;
        const target = cols[ADJ[d]];
        // move and paint need a blank target; erase needs a coloured one
        if (t === 2 ? target === NONE : target !== NONE) {
          logits[a] = -Infinity;
          continue;
        }
        const rot = ROT[d];
        let z = w[base];
        for (let k = 0; k < 25; k++) {
          const i = rot[k];
          const j = base + 1 + (k * 3 + cols[i]) * 2;
          z += w[j] + w[j + 1] * nums[i] * 0.2;
        }
        logits[a] = z;
        if (z > max) max = z;
      }
    }
    let total = 0;
    for (let a = 0; a < 12; a++) {
      logits[a] = Math.exp(logits[a] - max);
      total += logits[a];
    }
    let u = ((r + 0.5) / (RAND_MAX + 1)) * total;
    for (let a = 0; a < 12; a++) {
      u -= logits[a];
      if (u <= 0) return a;
    }
    return 11;
  };
}

export const BOTS = [
  { id: 'random', name: 'Random', bot: randomBot, blurb: 'Picks one of the 12 actions uniformly at random. Most of them are illegal and get cancelled.' },
  { id: 'vandal', name: 'Vandal', bot: vandal, blurb: 'Never paints. Walks towards enemy paint and erases it.' },
  { id: 'plough', name: 'Plough', bot: plough, blurb: 'Drives east painting the cells to its north and south. Cells numbered 0 are left blank as doors between lanes.' },
  { id: 'magpie', name: 'Magpie', bot: magpie, blurb: 'Paints every blank neighbour but one, leaves through the last, and digs its way out when boxed in.' },
  { id: 'raider', name: 'Raider', bot: raider, blurb: 'Magpie, except that any enemy paint in view comes first: walk to it and erase it.' },
];
if (EVOLVED_WEIGHTS) {
  BOTS.push({
    id: 'evolved',
    name: 'Evolved',
    bot: makeLinearBot(EVOLVED_WEIGHTS),
    blurb: 'A 453-weight linear softmax policy trained by an evolution strategy against the hand-written robots.',
  });
}

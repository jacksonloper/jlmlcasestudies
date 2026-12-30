// Case Study 6: Paint Wars — the robots.
// A robot is a pure function (nums, cols, r, out) => action where
//   nums[25] : the numbers 0..5 in the 5x5 window (row by row, north first; index 12 is the robot's cell)
//   cols[25] : the window's colours: 0 = blank, 1 = own colour, 2 = enemy colour,
//              3 = the (blank) cell the other robot is standing on, 4 = void, 5 = half-erased void
//   r        : one random integer in 0..1024
//   out[9]   : the numbers of the 3x3 block around the robot (index 4 is its own cell). Whatever
//              the robot leaves here is written to the board for free. This is its only memory.
import { V, ADJ, BLOCK, OUT_ADJ, OUT_SELF, MOVE, PAINT, ERASE, FILL, NONE, OWN, ENEMY, FOE, VOID, HALF, RAND_MAX } from './engine.js';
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

// The four neighbours of each neighbour, as view indices.
const AROUND = [[0, -1], [1, 0], [0, 1], [-1, 0]].map(([x, y]) => [V(x, y - 1), V(x + 1, y), V(x, y + 1), V(x - 1, y)].filter((i) => i !== V(0, 0)));
// Can the neighbour in direction d be erased? Half-erased void cannot while it touches full void.
const erasable = (cols, d) => {
  const c = cols[ADJ[d]];
  if (c === HALF) return !AROUND[d].some((i) => cols[i] === VOID);
  return c === OWN || c === ENEMY || c === VOID;
};
// Directions a boxed-in robot can dig in: through its own paint, or through void that can be cleared.
const soft = (cols, d) => cols[ADJ[d]] !== ENEMY && erasable(cols, d);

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
  return r % 16;
}

// --- Magpie: paint everything next to you, but always keep one way out. ------------------
function magpieCore(cols, r, digVoid = true) {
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
  const diggable = (d) => soft(cols, d) && (digVoid || cols[ADJ[d]] === OWN);
  const walls = [0, 1].filter(diggable);
  if (!walls.length) {
    const rest = [2, 3].filter(diggable);
    return rest.length ? ERASE + rest[0] : -1;
  }
  return ERASE + best(walls, (d) => SIDE[d].length - count(cols, SIDE[d], OWN), r);
}
export function magpie(nums, cols, r) {
  return magpieCore(cols, r);
}

// --- Raider: go after enemy paint first, otherwise behave like Magpie. --------------------
function raiderCore(cols, r, digVoid = true) {
  const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === ENEMY);
  if (enemy.length) return ERASE + enemy[r % enemy.length];
  // Enemy paint in sight but not in reach: walk towards it if a blank cell leads that way.
  const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE && count(cols, SIDE[d], ENEMY) > 0);
  if (blank.length) return MOVE + best(blank, (d) => count(cols, SIDE[d], ENEMY), r);
  return magpieCore(cols, r, digVoid);
}
export function raider(nums, cols, r) {
  return raiderCore(cols, r);
}

// --- Vandal: never paints. Erases enemy paint and wanders looking for more. --------------
export function vandal(nums, cols, r) {
  const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === ENEMY);
  if (enemy.length) return ERASE + enemy[r % enemy.length];
  const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE);
  if (!blank.length) {
    const own = [0, 1, 2, 3].filter((d) => soft(cols, d));
    return own.length ? ERASE + own[r % own.length] : -1;
  }
  // Mostly head for enemy paint; one move in eight is random so it does not get stuck.
  if (r % 8 === 0) return MOVE + blank[(r >> 3) % blank.length];
  return MOVE + best(blank, (d) => count(cols, SIDE[d], ENEMY), r >> 3);
}

// --- Plough: drive east painting the cells to the north and south. -----------------------
// It needs doors between its lanes, and uses the numbers to remember where they are: before
// painting a cell it flips a coin (one in eight) and, if it comes up "door", writes a 5 there
// instead. A cell marked 5 is never painted.
const DOOR = 5;
export function plough(nums, cols, r, out) {
  const [n, e, s, w] = ADJ;
  // Own paint to the east or west means it is standing in a door: go through without painting.
  if (cols[e] === OWN || cols[w] === OWN) {
    if (cols[s] === NONE) return MOVE + 2;
    if (cols[n] === NONE) return MOVE + 0;
  }
  if (cols[n] === NONE && nums[n] !== DOOR) {
    if (r % 8 !== 0) return PAINT + 0;
    out[OUT_ADJ[0]] = DOOR;
  }
  if (cols[s] === NONE && nums[s] !== DOOR) {
    if ((r >> 3) % 8 !== 0) return PAINT + 2;
    out[OUT_ADJ[2]] = DOOR;
  }
  // Nothing to paint here. One time in four, change lane if there is a door.
  if ((r >> 6) % 4 === 0) {
    if (cols[s] === NONE) return MOVE + 2;
    if (cols[n] === NONE) return MOVE + 0;
  }
  if (cols[e] === NONE) return MOVE + 1;
  if (cols[e] === ENEMY) return ERASE + 1;
  if (cols[s] === NONE) return MOVE + 2;
  if (cols[n] === NONE) return MOVE + 0;
  if (cols[w] === NONE) return MOVE + 3;
  return soft(cols, 1) ? ERASE + 1 : -1;
}

// --- Scribe: Magpie with a compass. -------------------------------------------------------
// Magpie can only tunnel north or east, because it cannot remember which way it was going.
// Scribe writes its heading (1..4 = N, E, S, W) on its own cell and on the cell it is about to
// open, so it can tunnel in any direction and keep going straight.
export function scribe(nums, cols, r, out) {
  const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE);
  if (blank.length >= 2) {
    out[OUT_SELF] = 0;
    return magpieCore(cols, r);
  }
  if (blank.length === 1) {
    const d = blank[0];
    if (count(cols, BEYOND[d], NONE) > 0) {
      out[OUT_SELF] = 0;
      return MOVE + d;
    }
    // A dead end marked with a heading that points into it is the tunnel it just opened: step in.
    // Any other dead end gets filled.
    return nums[ADJ[d]] === d + 1 ? MOVE + d : PAINT + d;
  }
  const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === ENEMY);
  if (enemy.length) return ERASE + enemy[r % enemy.length];
  const walls = [0, 1, 2, 3].filter((d) => soft(cols, d));
  if (!walls.length) return -1;
  // Head for cells that are not ours if any are in sight; otherwise keep the heading written
  // underfoot; otherwise pick a new one at random.
  const pull = (d) => SIDE[d].length - count(cols, SIDE[d], OWN);
  let d = best(walls, pull, r);
  const kept = nums[V(0, 0)] - 1;
  if (pull(d) === 0 && walls.includes(kept)) d = kept;
  out[OUT_SELF] = d + 1;
  out[OUT_ADJ[d]] = d + 1;
  return ERASE + d;
}

// --- Mason: Magpie that walls the other robot in with void. -------------------------------
// Void costs one turn to lay and two to clear. Whenever the other robot is close enough that
// a blank cell touches both robots, Mason turns that cell into void.
const TOUCHES = [0, 1, 2, 3].map((d) => {
  // view indices of the cells adjacent to the neighbour in direction d (other than the robot's own)
  const dx = [0, 1, 0, -1][d];
  const dy = [-1, 0, 1, 0][d];
  return [[0, -1], [1, 0], [0, 1], [-1, 0]]
    .map(([ex, ey]) => [dx + ex, dy + ey])
    .filter(([x, y]) => x !== 0 || y !== 0)
    .map(([x, y]) => V(x, y));
});
export function mason(nums, cols, r) {
  const shared = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === NONE && TOUCHES[d].some((i) => cols[i] === FOE));
  if (shared.length) return FILL + shared[r % shared.length];
  return magpieCore(cols, r);
}

// --- Warden: seal off a strip of the torus with void, then paint it from the inside. ------
// A void wall two cells thick can never be opened from one side, so two such walls that wrap
// right round the torus enclose a strip for good. Warden builds one wall to its north, walks
// nine rows south, builds a second wall to its south, and then takes the strip like Raider.
// With no memory, every step of that plan is read off the board:
//   numbers on void cells  1, 2 = outer and inner layer of the north wall; 3, 4 = same for the south wall
//   numbers on blank cells 1,1,2,2,3,3,4,4,5 down one column = the nine-row walk south
//   5 everywhere it has been since = "building is over"
const isVoid = (c) => c >= VOID;
const step = (cols, d) => (cols[ADJ[d]] === NONE ? MOVE + d : erasable(cols, d) ? ERASE + d : -1);
const DONE = -2;
// Work on the wall on side `side` (0 = north, 2 = south). Returns an action, DONE when the wall
// overhead is finished, or undefined when there is no such wall here.
function wall(nums, cols, out, side) {
  const f = side === 0 ? -1 : 1;
  const m1 = side === 0 ? 1 : 3;
  const w1 = V(0, f);
  const w2 = V(0, 2 * f);
  const wE = V(1, f);
  const wW = V(-1, f);
  const outer = (i) => isVoid(cols[i]) && nums[i] === m1;
  const second = outer(w2); // the cell beyond is outer wall: this one belongs to the inner layer
  const first = !isVoid(cols[w2]) && (outer(wE) || outer(wW)); // continue the outer layer
  const c = cols[w1];
  if (!isVoid(c)) {
    if (!second && !first) return undefined;
    if (c !== NONE) return erasable(cols, side) ? ERASE + side : -1; // clear paint off the wall line, or wait for the other robot
    out[OUT_ADJ[side]] = second ? m1 + 1 : m1;
    return FILL + side;
  }
  const mark = nums[w1];
  if (mark !== m1 && mark !== m1 + 1) return undefined;
  if (!isVoid(cols[wE])) return step(cols, 1); // wall not yet built to the east: keep going
  if (mark === m1) return isVoid(cols[wW]) ? step(cols, 2 - side) : undefined; // outer lap done: step back one row
  return DONE;
}
export function warden(nums, cols, r, out) {
  const me = V(0, 0);
  const [n, e, s, w] = ADJ;
  const south = wall(nums, cols, out, 2);
  if (south !== undefined && south !== DONE) return south;
  const north = wall(nums, cols, out, 0);
  if (north !== undefined && north !== DONE) return north;
  const fresh = nums[s] === 0 && nums[e] === 0 && nums[w] === 0;
  const t = nums[me];
  // North wall finished and nothing written here yet: start the walk south.
  // On the walk, a number is written twice before it goes up by one, which makes 9 rows from 5 symbols.
  if ((north === DONE && t === 0 && fresh) || (t >= 1 && t <= 4 && fresh)) {
    if (cols[s] === NONE) out[OUT_ADJ[2]] = t === 0 ? 1 : t === nums[n] ? t + 1 : t;
    return step(cols, 2);
  }
  // End of the walk: lay the first cell of the south wall.
  if (t === 5 && nums[n] === 4 && fresh) {
    if (cols[s] !== NONE) return erasable(cols, 2) ? ERASE + 2 : -1;
    out[OUT_ADJ[2]] = 3;
    return FILL + 2;
  }
  // Start of the game (nothing written in sight, no void in sight): lay the first cell of the north wall.
  if (nums.every((v) => v === 0) && !cols.some(isVoid)) {
    if (cols[n] !== NONE) return erasable(cols, 0) ? ERASE + 0 : -1;
    out[OUT_ADJ[0]] = 1;
    return FILL + 0;
  }
  // Otherwise take the strip like Raider (erase enemy paint, paint everything), leaving 5s so
  // that none of the rules above fires again. It never digs at its own walls.
  for (let k = 0; k < 9; k++) if (!isVoid(cols[BLOCK[k]])) out[k] = 5;
  return raiderCore(cols, r, false);
}

// --- Jammer: Magpie that also scribbles 5 over every number it can reach. -----------------
// It does not use the numbers itself; the point is to wreck the notes of robots that do.
export function jammer(nums, cols, r, out) {
  out.fill(5);
  return magpieCore(cols, r);
}

// --- Evolved: a linear softmax policy whose weights were found by an evolution strategy. --
// Each cell of the window is in one of 6 states (blank / own / enemy / other robot / void /
// half-erased void). For each action type (move / paint / erase / void) and direction, the view is rotated so that direction
// points north, and the logit is
//     bias[type] + sum over the 25 cells of  A[type][cell][state] + B[type][cell][state] * number / 5.
// Actions the view shows to be illegal are masked out, and the random integer picks from the
// softmax. A second, unrotated head of the same form scores the six numbers 0..5, and the
// highest-scoring one is written on the robot's own cell.
const STATES = 6;
const TYPES = 4; // move, paint, erase, void
const HEAD = 1 + 25 * STATES * 2; // weights per head
export const N_WEIGHTS = (TYPES + 6) * HEAD;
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

export function makeLinearBot(w, { writes = true } = {}) {
  const logits = new Float64Array(16);
  return (nums, cols, r, out) => {
    if (writes) {
      let top = -Infinity;
      let value = 0;
      for (let v = 0; v < 6; v++) {
        const base = (TYPES + v) * HEAD;
        let z = w[base];
        for (let k = 0; k < 25; k++) {
          const j = base + 1 + (k * STATES + cols[k]) * 2;
          z += w[j] + w[j + 1] * nums[k] * 0.2;
        }
        if (z > top) {
          top = z;
          value = v;
        }
      }
      out[OUT_SELF] = value;
    }
    let max = -Infinity;
    for (let t = 0; t < TYPES; t++) {
      const base = t * HEAD;
      for (let d = 0; d < 4; d++) {
        const a = t * 4 + d;
        const target = cols[ADJ[d]];
        // move, paint and void need a blank target; erase needs a target that can be erased
        if (t === 2 ? !erasable(cols, d) : target !== NONE) {
          logits[a] = -Infinity;
          continue;
        }
        const rot = ROT[d];
        let z = w[base];
        for (let k = 0; k < 25; k++) {
          const i = rot[k];
          const j = base + 1 + (k * STATES + cols[i]) * 2;
          z += w[j] + w[j + 1] * nums[i] * 0.2;
        }
        logits[a] = z;
        if (z > max) max = z;
      }
    }
    if (max === -Infinity) return -1; // hemmed in by the other robot with nothing to erase
    let total = 0;
    for (let a = 0; a < 16; a++) {
      logits[a] = Math.exp(logits[a] - max);
      total += logits[a];
    }
    let u = ((r + 0.5) / (RAND_MAX + 1)) * total;
    for (let a = 0; a < 16; a++) {
      u -= logits[a];
      if (u <= 0) return a;
    }
    return 15;
  };
}

export const BOTS = [
  { id: 'random', name: 'Random', bot: randomBot, blurb: 'Picks one of the 16 actions uniformly at random. Most of them are illegal and get cancelled. Writes nothing.' },
  { id: 'vandal', name: 'Vandal', bot: vandal, blurb: 'Never paints. Walks towards enemy paint and erases it. Writes nothing.' },
  { id: 'plough', name: 'Plough', bot: plough, blurb: 'Drives east painting the cells to its north and south. One cell in eight it marks with a 5 instead, and leaves blank as a door between lanes.' },
  { id: 'magpie', name: 'Magpie', bot: magpie, blurb: 'Paints every blank neighbour but one, leaves through the last, and digs its way out when boxed in. Ignores the numbers.' },
  { id: 'raider', name: 'Raider', bot: raider, blurb: 'Magpie, except that any enemy paint in view comes first: walk to it and erase it. Ignores the numbers.' },
  { id: 'scribe', name: 'Scribe', bot: scribe, blurb: 'Magpie with a compass: it writes its heading on the board so it can tunnel straight in any direction.' },
  { id: 'mason', name: 'Mason', bot: mason, blurb: 'Magpie that lays void on any blank cell touching both robots, to wall the other one in. Ignores the numbers.' },
  { id: 'warden', name: 'Warden', bot: warden, blurb: 'Builds two wrap-around void walls, each two cells thick, to seal off a nine-row strip, then paints the strip from the inside, erasing any enemy paint caught in it. Uses the numbers to keep its place in the plan.' },
  { id: 'jammer', name: 'Jammer', bot: jammer, blurb: 'Magpie that also overwrites every number within reach with a 5, to spoil other robots\' notes.' },
];
if (EVOLVED_WEIGHTS) {
  BOTS.push({
    id: 'evolved',
    name: 'Evolved',
    bot: makeLinearBot(EVOLVED_WEIGHTS),
    blurb: 'A linear softmax policy trained by an evolution strategy against the hand-written robots. It reads the numbers and writes one on its own cell each turn.',
  });
  BOTS.push({
    id: 'evolved_mute',
    name: 'Evolved, mute',
    bot: makeLinearBot(EVOLVED_WEIGHTS, { writes: false }),
    blurb: 'The same weights with the writing switched off, to show how much the Evolved robot relies on its own notes.',
  });
}

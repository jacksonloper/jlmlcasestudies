// Case Study 6: Void Wars — the robots.
// A robot is a pure function (nums, cells, r, out) => action where
//   nums[25]  : the numbers 0..5 in the 5x5 window (row by row, north first; index 12 is the robot's cell)
//   cells[25] : the window's cell states: 0 = blank, 1 = the other robot, 2 = void, 3 = half-erased void
//   r         : one random integer in 0..1024
//   out[9]    : the numbers of the 3x3 block around the robot (index 4 is its own cell). Whatever
//               the robot leaves here is written to the board for free. This is its only memory.
import { V, ADJ, BLOCK, OUT_ADJ, OUT_SELF, MOVE, FILL, ERASE, NONE, FOE, VOID, HALF, N_STATES, RAND_MAX } from './engine.js';
import EVOLVED_WEIGHTS from './evolvedWeights.js';

const DIRS4 = [0, 1, 2, 3];
const OFFSET = [[0, -1], [1, 0], [0, 1], [-1, 0]];
// The other three neighbours of each neighbour, as view indices.
const AROUND = OFFSET.map(([x, y]) => OFFSET.map(([ex, ey]) => [x + ex, y + ey]).filter(([ax, ay]) => ax !== 0 || ay !== 0).map(([ax, ay]) => V(ax, ay)));
const isVoid = (c) => c >= VOID;
// Can the neighbour in direction d be erased? Half-erased void cannot while it touches full void.
const erasable = (cells, d) => {
  const c = cells[ADJ[d]];
  return c === VOID || (c === HALF && !AROUND[d].some((i) => cells[i] === VOID));
};
// Walk in direction d, digging through void if that is what is in the way.
const step = (cells, d) => (cells[ADJ[d]] === NONE ? MOVE + d : erasable(cells, d) ? ERASE + d : -1);

// --- Random: a uniformly random action, most of which are illegal. -----------------------
export function randomBot(nums, cells, r) {
  return r % 12;
}

// --- Sitter: never does anything. With no walls the board is split by distance alone. ----
export function sitter() {
  return -1;
}

// --- Fencer and Warden: seal off a strip of the torus, then sit in it. --------------------
// A wall of void that wraps right round the torus cuts it open; two such walls enclose a
// strip. The robot builds one wall to its north, walks nine rows south, builds a second wall
// to its south, and stops. Fencer's walls are one cell thick (a 10-row strip, quick to build,
// but an opponent can dig through). Warden's are two thick, which can never be opened from
// one side (a 9-row strip). With no memory, every step of the plan is read off the board:
//   numbers on void cells  1, 2 = outer and inner layer of the north wall; 3, 4 = same for the south wall
//   numbers on blank cells 1,1,2,2,3,3,4,4,5 down one column = the nine-row walk south
//   5 written around itself = "building is over"
const DONE = -2;
// Work on the wall on side `side` (0 = north, 2 = south). Returns an action, DONE when the wall
// here is finished, or undefined when there is no such wall here.
function wall(nums, cells, out, side, thick, sealFirst) {
  const f = side === 0 ? -1 : 1;
  const m1 = side === 0 ? 1 : 3;
  const w1 = V(0, f);
  const w2 = V(0, 2 * f);
  const wE = V(1, f);
  const wW = V(-1, f);
  const outer = (i) => isVoid(cells[i]) && nums[i] === m1;
  // The cell beyond is outer wall: this one belongs to the inner layer. A sealFirst builder lays the
  // north wall's inner layer only on its way back (number under its feet's southern neighbour is
  // set), or when carrying on a layer already begun.
  const inner = (i) => isVoid(cells[i]) && nums[i] === m1 + 1;
  const hold = sealFirst && side === 0 && nums[V(0, 1)] === 0 && !inner(wE) && !inner(wW);
  const second = thick === 2 && outer(w2) && !hold;
  const first = !isVoid(cells[w2]) && (outer(wE) || outer(wW)); // continue the outer layer
  const c = cells[w1];
  if (!isVoid(c)) {
    if (!second && !first) return undefined;
    if (c !== NONE) return -1; // the other robot is standing on the wall line: wait
    out[OUT_ADJ[side]] = second ? m1 + 1 : m1;
    return FILL + side;
  }
  const mark = nums[w1];
  if (mark !== m1 && mark !== m1 + 1) return undefined;
  if (!isVoid(cells[wE])) return step(cells, 1); // wall not yet built to the east: keep going
  // Outer lap done: step back one row to lay the inner layer (a sealFirst builder leaves the north wall's inner layer for later).
  if (mark === m1 && thick === 2 && !(sealFirst && side === 0)) return isVoid(cells[wW]) ? step(cells, 2 - side) : undefined;
  return DONE;
}
function builder(thick, sealFirst = false) {
  return (nums, cells, r, out) => {
    const me = V(0, 0);
    const [n, e, s, w] = ADJ;
    const over = () => {
      // Leave 5s so that none of the building rules fires again.
      for (let k = 0; k < 9; k++) if (!isVoid(cells[BLOCK[k]])) out[k] = 5;
    };
    if (sealFirst && cells.includes(FOE)) {
      // Keeper drops everything when the other robot shows up, and deals with it.
      over();
      return hunt(cells, r);
    }
    const south = wall(nums, cells, out, 2, thick, sealFirst);
    if (south !== undefined && south !== DONE) return south;
    const north = wall(nums, cells, out, 0, thick, sealFirst);
    if (north !== undefined && north !== DONE) return north;
    const fresh = nums[s] === 0 && nums[e] === 0 && nums[w] === 0;
    const t = nums[me];
    // North wall finished and nothing written here yet: start the walk south.
    // On the walk, a number is written twice before it goes up by one, which makes 9 rows from
    // 5 symbols (10 for a sealFirst builder, which carries on to a second 5).
    if (fresh && ((north === DONE && t === 0) || (t >= 1 && t <= 4) || (sealFirst && t === 5 && nums[n] === 4))) {
      if (cells[s] === NONE) out[OUT_ADJ[2]] = t === 0 ? 1 : t === nums[n] && t < 5 ? t + 1 : t;
      return step(cells, 2);
    }
    // End of the walk: lay the first cell of the south wall.
    if (t === 5 && nums[n] === (sealFirst ? 5 : 4) && fresh) {
      if (cells[s] !== NONE) return erasable(cells, 2) ? ERASE + 2 : -1;
      out[OUT_ADJ[2]] = 3;
      return FILL + 2;
    }
    // South wall finished. The laps end a column or two west of the numbered column: step east to
    // it, then walk back up it to give the north wall its inner layer.
    if (sealFirst && south === DONE && t === 0) return step(cells, 1);
    if (sealFirst && t >= 1 && nums[s] !== 0 && nums[e] === 0 && nums[w] === 0 && cells[n] === NONE && (nums[n] >= 1 || nums[V(0, -2)] === 1)) return MOVE + 0;
    // Start of the game (nothing written in sight, no void in sight): lay the first cell of the north wall.
    if (nums.every((v) => v === 0) && !cells.some(isVoid)) {
      if (cells[n] !== NONE) return -1;
      out[OUT_ADJ[0]] = 1;
      return FILL + 0;
    }
    // Otherwise building is over (or was spoiled).
    over();
    return sealFirst ? hunt(cells, r) : -1;
  };
}
export const fencer = builder(1);
export const warden = builder(2);
// Keeper: seal first with one-thick walls (an 11-row strip), then thicken both from the inside
// (leaving 9 rows), then hunt for the other robot inside. See below for hunt().
export const keeper = builder(2, true);

// --- Digger: finds void and erases it. ----------------------------------------------------
export function digger(nums, cells, r) {
  // Finish half-erased cells first, then start on full void.
  const halves = DIRS4.filter((d) => cells[ADJ[d]] === HALF && erasable(cells, d));
  if (halves.length) return ERASE + halves[r % halves.length];
  const voids = DIRS4.filter((d) => cells[ADJ[d]] === VOID);
  if (voids.length) return ERASE + voids[r % voids.length];
  const blank = DIRS4.filter((d) => cells[ADJ[d]] === NONE);
  if (!blank.length) return -1;
  // Walk towards full void if any is in sight (half-erased cells nearby are locked, so move along
  // the wall); otherwise keep heading east, with the odd random turn.
  const pull = (d) => SIDE[d].filter((i) => cells[i] === VOID).length;
  const towards = blank.filter((d) => pull(d) > 0);
  if (towards.length) return MOVE + best(towards, pull, r);
  if (r % 8 !== 0 && cells[ADJ[1]] === NONE) return MOVE + 1;
  return MOVE + blank[(r >> 3) % blank.length];
}

// --- Jailer: hunts the other robot and walls it in. ---------------------------------------
// View indices of the cells on each side of the robot (the two rows/columns facing direction d).
const SIDE = DIRS4.map((d) => {
  const out = [];
  for (let dy = -2; dy <= 2; dy++)
    for (let dx = -2; dx <= 2; dx++) {
      const ahead = d === 0 ? -dy : d === 1 ? dx : d === 2 ? dy : -dx;
      if (ahead > 0) out.push(V(dx, dy));
    }
  return out;
});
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
export function jailer(nums, cells, r) {
  const blank = DIRS4.filter((d) => cells[ADJ[d]] === NONE);
  // A blank cell that touches both robots is one of the other robot's exits: void it.
  const shared = blank.filter((d) => AROUND[d].some((i) => cells[i] === FOE));
  if (shared.length) return FILL + shared[r % shared.length];
  if (!blank.length) {
    const dig = DIRS4.filter((d) => erasable(cells, d));
    return dig.length ? ERASE + dig[r % dig.length] : -1;
  }
  // Otherwise close in if the other robot is in sight, and patrol east (with the odd random turn) if not.
  const foe = cells.indexOf(FOE);
  if (foe >= 0) {
    // Head for the nearest exit it still has (a blank cell next to it), without stepping onto the
    // exit itself: once next to an exit, the rule above voids it.
    const fx = (foe % 5) - 2;
    const fy = Math.floor(foe / 5) - 2;
    const exits = OFFSET.map(([x, y]) => [fx + x, fy + y]).filter(([x, y]) => Math.abs(x) <= 2 && Math.abs(y) <= 2 && cells[V(x, y)] === NONE);
    if (!exits.length) return -1; // no exit left in sight: it is walled in
    const gap = (d) => Math.min(...exits.map(([x, y]) => Math.abs(x - OFFSET[d][0]) + Math.abs(y - OFFSET[d][1])));
    const steps = blank.filter((d) => gap(d) > 0);
    if (steps.length) return MOVE + best(steps, (d) => -gap(d), r);
    return -1;
  }
  if (r % 8 !== 0 && cells[ADJ[1]] === NONE) return MOVE + 1;
  return MOVE + blank[(r >> 3) % blank.length];
}

// --- Hunter: finds the other robot and builds a jail round it that cannot be opened. ------
// Jailer voids only the four exits, and a prisoner can dig those out again. Hunter walks a
// ring two cells out from its target and voids all eight cells round it. Each exit then
// touches two full-void corners, so once the prisoner half-erases it, it is locked for good.
const dist = (x, y) => Math.max(Math.abs(x), Math.abs(y));
function hunt(cells, r) {
  const blank = DIRS4.filter((d) => cells[ADJ[d]] === NONE);
  const foe = cells.indexOf(FOE);
  if (foe < 0) {
    // Patrol: mostly east, sometimes north or south, so that every row gets looked at. Never digs.
    if (!blank.length) return -1;
    const want = r % 8 === 0 ? 2 : r % 8 === 1 ? 0 : 1;
    if (cells[ADJ[want]] === NONE) return MOVE + want;
    return MOVE + blank[(r >> 3) % blank.length];
  }
  const fx = (foe % 5) - 2;
  const fy = Math.floor(foe / 5) - 2;
  const away = (d) => Math.abs(OFFSET[d][0] - fx) + Math.abs(OFFSET[d][1] - fy);
  // An exit of the target that is in reach: void it.
  const exits = blank.filter((d) => away(d) === 1);
  if (exits.length) return FILL + exits[r % exits.length];
  if (!blank.length) {
    // Walled in myself: dig out on the side away from the other robot.
    const open = DIRS4.filter((d) => erasable(cells, d));
    return open.length ? ERASE + best(open, away, r) : -1;
  }
  // Exits it still has, as far as the window shows: go and stand next to the nearest one.
  const open = OFFSET.map(([x, y]) => [fx + x, fy + y]).filter(([x, y]) => dist(x, y) <= 2 && cells[V(x, y)] === NONE && (x !== 0 || y !== 0));
  if (open.length) {
    const gap = (d) => Math.min(...open.map(([x, y]) => Math.abs(x - OFFSET[d][0]) + Math.abs(y - OFFSET[d][1])));
    const steps = blank.filter((d) => gap(d) > 0);
    if (steps.length) return MOVE + best(steps, (d) => -gap(d), r);
  }
  // No exit left in sight. Lock the jail: void the corner cells, walking clockwise round it two cells out.
  const corners = blank.filter((d) => dist(OFFSET[d][0] - fx, OFFSET[d][1] - fy) === 1);
  if (corners.length) return FILL + corners[r % corners.length];
  const px = -fx;
  const py = -fy;
  if (dist(px, py) < 2) {
    const out = blank.filter((d) => dist(px + OFFSET[d][0], py + OFFSET[d][1]) === 2);
    return MOVE + (out.length ? out : blank)[r % (out.length || blank.length)];
  }
  const d = py === -2 && px < 2 ? 1 : px === 2 && py < 2 ? 2 : py === 2 && px > -2 ? 3 : 0;
  if (cells[ADJ[d]] === NONE) return MOVE + d;
  return MOVE + blank[r % blank.length];
}
export function hunter(nums, cells, r) {
  return hunt(cells, r);
}

// --- Evolved: a linear softmax policy whose weights were found by an evolution strategy. --
// Each cell of the window is in one of 4 states (blank / other robot / void / half-erased
// void). For each action type (move / void / erase) and direction, the view is rotated so
// that direction points north, and the logit is
//     bias[type] + sum over the 25 cells of  A[type][cell][state] + B[type][cell][state] * number / 5.
// Illegal actions are masked out, and the random integer picks from the softmax. A second,
// unrotated head of the same form scores the six numbers 0..5, and the highest-scoring one
// is written on the robot's own cell.
const TYPES = 3;
const HEAD = 1 + 25 * N_STATES * 2; // weights per head
export const N_WEIGHTS = (TYPES + 6) * HEAD;
// ROT[d][k]: the view index that sits at canonical position k once direction d is rotated to north.
const ROT = DIRS4.map((d) => {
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
  const logits = new Float64Array(12);
  return (nums, cells, r, out) => {
    if (writes) {
      let top = -Infinity;
      let value = 0;
      for (let v = 0; v < 6; v++) {
        const base = (TYPES + v) * HEAD;
        let z = w[base];
        for (let k = 0; k < 25; k++) {
          const j = base + 1 + (k * N_STATES + cells[k]) * 2;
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
        // move and void need a blank target; erase needs a target that can be erased
        if (t === 2 ? !erasable(cells, d) : cells[ADJ[d]] !== NONE) {
          logits[a] = -Infinity;
          continue;
        }
        const rot = ROT[d];
        let z = w[base];
        for (let k = 0; k < 25; k++) {
          const i = rot[k];
          const j = base + 1 + (k * N_STATES + cells[i]) * 2;
          z += w[j] + w[j + 1] * nums[i] * 0.2;
        }
        logits[a] = z;
        if (z > max) max = z;
      }
    }
    if (max === -Infinity) return -1; // nothing legal to do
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
  { id: 'sitter', name: 'Sitter', bot: sitter, blurb: 'Never does anything. Against it, the board is split by distance from where the robots happen to stand.' },
  { id: 'digger', name: 'Digger', bot: digger, blurb: 'Looks for void and erases it. It can take a one-thick wall apart; a two-thick wall it can only half-erase.' },
  { id: 'jailer', name: 'Jailer', bot: jailer, blurb: 'Hunts the other robot and voids any blank cell that touches both of them, to wall it in.' },
  { id: 'hunter', name: 'Hunter', bot: hunter, blurb: 'Patrols until it finds the other robot, then circles it and voids all eight cells round it, which makes a jail that cannot be dug out of.' },
  { id: 'keeper', name: 'Keeper', bot: keeper, blurb: 'Seals a strip quickly with one-thick walls, thickens them to two from the inside, then hunts for the other robot inside the strip. If the other robot turns up while it is building, it stops and hunts it at once.' },
  { id: 'fencer', name: 'Fencer', bot: fencer, blurb: 'Builds two wrap-around void walls, one cell thick, to fence off a ten-row strip (half the board), then sits in it.' },
  { id: 'warden', name: 'Warden', bot: warden, blurb: 'Like Fencer, but its walls are two cells thick and so can never be opened. They cost twice as long to build and leave it a nine-row strip.' },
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

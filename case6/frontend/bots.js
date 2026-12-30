// Case Study 6: Colour Wars — the robots.
// All four robots of a team run the same function (nums, cells, who, r, out) => action, where
//   nums[25]  : the numbers 0..5 in the 5x5 window (row by row, north first; index 12 is the robot's cell)
//   cells[25] : the window's colours: 0 = blank, 1 = own, 2 = own half, 3 = enemy, 4 = enemy half
//   who[25]   : robots in the window: 0 = none, 1 = team-mate, 2 = enemy
//   r         : one random integer in 0..1024
//   out[9]    : the numbers of the 3x3 block around the robot (index 4 is its own cell). Whatever
//               the robot leaves here is written to the board for free. This is the only memory,
//               and the only way team-mates can leave each other messages.
import { V, ADJ, OUT_ADJ, OUT_SELF, MOVE, LAY, ERASE, NONE, OWN, OWN_HALF, ENEMY, ENEMY_HALF, FRIEND, FOE } from './engine.js';

const DIRS4 = [0, 1, 2, 3];
const OFFSET = [[0, -1], [1, 0], [0, 1], [-1, 0]];
const ME = V(0, 0);
// The four neighbours of each neighbour, as view indices (one of them is the robot's own cell).
const AROUND = OFFSET.map(([x, y]) => OFFSET.map(([ex, ey]) => V(x + ex, y + ey)));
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

const mine = (c) => c === OWN || c === OWN_HALF;
const theirs = (c) => c === ENEMY || c === ENEMY_HALF;
const canMove = (cells, who, d) => !theirs(cells[ADJ[d]]) && who[ADJ[d]] === 0;
// Laying raises a cell one level: blank -> half -> full. A wall builder keeps laying until it is full.
const canLay = (cells, who, d) => (cells[ADJ[d]] === NONE || cells[ADJ[d]] === OWN_HALF) && who[ADJ[d]] !== FOE;
// Can the neighbour in direction d be erased? A half cell cannot while it touches a full cell of its colour.
const erasable = (cells, d) => {
  const c = cells[ADJ[d]];
  if (c === OWN || c === ENEMY) return true;
  if (c === NONE) return false;
  return !AROUND[d].some((i) => cells[i] === c - 1);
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
const count = (cells, list, test) => list.filter((i) => test(cells[i])).length;

// --- Sitter: never does anything. ---------------------------------------------------------
export function sitter() {
  return -1;
}

// --- Random: a uniformly random action. ---------------------------------------------------
export function randomBot(nums, cells, who, r) {
  return r % 12;
}

// --- Painting, shared by every robot below. -----------------------------------------------
// A blank cell takes two lays to become full colour. Half colour scores the same as full, but a
// half cell with no full neighbour of its colour can be wiped out with a single erase.
//   solid: finish every cell in reach to full before moving on (slower, but hard to undo).
//   raid:  wipe out the other team's unprotected half cells and repaint them.
const blankish = (c) => c === NONE;
function paint(cells, who, r, { solid = false, raid = false } = {}) {
  const pick = (list) => list[r % list.length];
  const fresh = DIRS4.filter((d) => cells[ADJ[d]] === NONE && who[ADJ[d]] !== FOE);
  const harden = DIRS4.filter((d) => cells[ADJ[d]] === OWN_HALF);
  const wipe = raid ? DIRS4.filter((d) => cells[ADJ[d]] === ENEMY_HALF && erasable(cells, d)) : [];
  if (wipe.length) return ERASE + pick(wipe);
  if (fresh.length) return LAY + pick(fresh);
  if (solid && harden.length) return LAY + pick(harden);
  const moves = DIRS4.filter((d) => canMove(cells, who, d));
  const towards = (test) => {
    const pull = (d) => count(cells, SIDE[d], test);
    return moves.some((d) => pull(d) > 0) ? MOVE + best(moves, pull, r) : -1;
  };
  let a = towards(blankish);
  if (a >= 0) return a;
  if (raid) {
    a = towards((c) => c === ENEMY_HALF);
    if (a >= 0) return a;
  }
  // No blank cells in sight: finish our own half cells.
  if (harden.length) return LAY + pick(harden);
  a = towards((c) => c === OWN_HALF);
  if (a >= 0) return a;
  if (raid) {
    // Wear down full enemy colour: once a half cell has no full neighbour left it can be wiped.
    const full = DIRS4.filter((d) => cells[ADJ[d]] === ENEMY);
    if (full.length && r % 2) return ERASE + pick(full);
    a = towards(theirs);
    if (a >= 0 && r % 4) return a;
  }
  if (!moves.length) return -1;
  // Nothing to do in sight: drift east, with the odd random turn.
  if (r % 8 !== 0 && moves.includes(1)) return MOVE + 1;
  return MOVE + moves[(r >> 3) % moves.length];
}
// --- Painter: half-colour every blank cell first; go back and finish them when none are left. --
export const painter = (nums, cells, who, r) => paint(cells, who, r);
// --- Mason: like Painter, but finishes every cell to full before moving on. ---------------
export const mason = (nums, cells, who, r) => paint(cells, who, r, { solid: true });
// --- Raider: like Painter, but wipes out and repaints the other team's unprotected colour. -
export const raider = (nums, cells, who, r) => paint(cells, who, r, { raid: true });
// --- Vandal: Raider's attack with Mason's care. --------------------------------------------
export const vandal = (nums, cells, who, r) => paint(cells, who, r, { solid: true, raid: true });

// --- Wall building, shared by Fence and Squeeze. ------------------------------------------
// The four robots start in one column, five rows apart. If each lays the cell on one side of
// it and steps north, five times, the four stretches join into one wall right round the
// torus. Nobody needs to know where it is: a robot continues a wall when the cell diagonally
// behind it is already laid, and knows its stretch is finished when the cell diagonally ahead
// is already laid (by the team-mate to the north). If a team-mate never got there, the robot
// simply keeps going and builds that stretch too.
const DONE = -2;
const BLOCKED = -3;
function wall(cells, who, side, begin) {
  const x = side === 1 ? 1 : -1;
  const c = cells[ADJ[side]];
  if (!mine(c) && !(begin || mine(cells[V(x, 1)]))) return undefined; // no wall of ours here
  if (canLay(cells, who, side)) return LAY + side;
  if (theirs(c)) return erasable(cells, side) ? ERASE + side : BLOCKED; // their colour on our wall line
  if (!mine(c)) return BLOCKED; // one of their robots is standing on the wall line
  if (mine(cells[V(x, -1)])) return DONE;
  return canMove(cells, who, 0) ? MOVE + 0 : who[ADJ[0]] === FOE || theirs(cells[ADJ[0]]) ? BLOCKED : -1;
}
// Counting steps without memory: walking in direction `dir`, write a number on each cell before
// stepping onto it. Each number is written `rep` times before it goes up by one, so the numbers
// 1..4 can count up to 12 steps. Returns true on arrival, BLOCKED, or an action.
function walk(nums, cells, who, out, dir, steps, rep) {
  const t = nums[ME];
  const [bx, by] = OFFSET[(dir + 2) % 4];
  let run = 1; // how many cells in a row, ending here, carry this number
  while (run < rep && nums[V(bx * run, by * run)] === t) run++;
  if (t === steps / rep && run === rep) return true;
  if (!canMove(cells, who, dir)) return who[ADJ[dir]] === FRIEND ? -1 : BLOCKED;
  out[OUT_ADJ[dir]] = t === 0 ? 1 : run === rep ? t + 1 : t;
  return MOVE + dir;
}
const untouched = (nums, cells) => nums.every((v) => v === 0) && cells.every((c) => c === NONE);

// Two walls right round the torus, one `east` + 1 columns east of the start column and one
// `west` columns west of that, then paint outside them. The plan is carried by the numbers:
// 1..4 count steps, and a robot standing on a 5 has finished with the plan (or given it up
// because the other team got in the way) and just paints.
function fencer(east, west, style) {
  const repE = east > 8 ? 3 : 2;
  const repW = west > 8 ? 3 : 2;
  return (nums, cells, who, r, out) => {
    const t = nums[ME];
    const [, e, , w] = ADJ;
    const freestyle = () => {
      const a = paint(cells, who, r, style);
      out[OUT_SELF] = 5;
      if (a >= 0 && a < LAY) out[OUT_ADJ[a]] = 5;
      return a;
    };
    if (t === 5) {
      // Just through the west wall: take one more step, so as to start painting on the far side.
      if (mine(cells[ME]) && cells[w] === NONE && nums[w] === 0 && nums[e] !== 5 && who[w] === 0) {
        out[OUT_ADJ[3]] = 5;
        return MOVE + 3;
      }
      return freestyle();
    }
    const act = (a) => (a === BLOCKED ? freestyle() : a);
    const eastbound = t >= 1 && nums[e] === 0 && (nums[w] !== 0 || t === 1) && !mine(cells[w]) && !mine(cells[V(-1, 1)]);
    const westbound = t >= 1 && nums[w] === 0 && nums[e] !== 0;
    let arrived = false;
    if (eastbound) {
      const step = walk(nums, cells, who, out, 1, east, repE);
      if (step !== true) return act(step);
      arrived = true;
    }
    const first = wall(cells, who, 1, arrived);
    if (first === DONE) {
      // Stretch finished: set off west. The 4 left here tells the next cell which way it is going.
      if (!canMove(cells, who, 3)) return who[w] === FRIEND ? -1 : freestyle();
      out[OUT_SELF] = 4;
      out[OUT_ADJ[3]] = 1;
      return MOVE + 3;
    }
    if (first !== undefined) return act(first);
    if (westbound) {
      const step = walk(nums, cells, who, out, 3, west, repW);
      if (step !== true) return act(step);
      arrived = true;
    }
    const second = wall(cells, who, 3, arrived);
    if (second === DONE) {
      // Both walls up. Step onto the wall, leaving a 5 there, and go and paint beyond it.
      if (who[w] !== 0) return -1;
      out[OUT_ADJ[3]] = 5;
      return MOVE + 3;
    }
    if (second !== undefined) return act(second);
    if (t === 0 && untouched(nums, cells)) {
      out[OUT_ADJ[1]] = 1;
      return canMove(cells, who, 1) ? MOVE + 1 : -1;
    }
    return freestyle();
  };
}
// Fence: walls midway between the teams (5 columns from each), enclosing 11 columns of 20.
export const fence = fencer(4, 8, { raid: true });
// Squeeze: walls 3 columns from the other team's start, enclosing 15 columns of 20.
export const squeeze = fencer(6, 12, { raid: true });

export const BOTS = [
  { id: 'sitter', name: 'Sitter', bot: sitter, blurb: 'Never does anything.' },
  { id: 'random', name: 'Random', bot: randomBot, blurb: 'Picks one of the 12 actions uniformly at random.' },
  { id: 'painter', name: 'Painter', bot: painter, blurb: 'Half-colours every blank cell in reach and walks towards more. Only when no blank cell is in sight does it go back and finish cells to full.' },
  { id: 'mason', name: 'Mason', bot: mason, blurb: 'Like Painter, but finishes every cell in reach to full colour before moving on.' },
  { id: 'raider', name: 'Raider', bot: raider, blurb: 'Like Painter, but also wipes out any enemy half cell that is not protected by a full neighbour, and repaints it.' },
  { id: 'vandal', name: 'Vandal', bot: vandal, blurb: 'Wipes out unprotected enemy colour like Raider, and finishes its own cells to full like Mason.' },
  { id: 'fence', name: 'Fence', bot: fence, blurb: 'The four robots first build two full-colour walls right round the torus, midway between the teams, to keep the other team out of 11 columns of the 20. Then they play as Raider. If the other team gets in the way of the plan, they give it up at once.' },
  { id: 'squeeze', name: 'Squeeze', bot: squeeze, blurb: 'The same plan as Fence with the walls pushed out to three columns from where the other team starts, to keep 15 columns of the 20.' },
];

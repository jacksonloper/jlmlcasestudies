// Case Study 6: Colour Wars — the robots.
// All the robots of a team run the same function (nums, cells, who, r, out) => action, where
//   nums[25]  : the numbers 0..5 in the 5x5 window (row by row, north first; index 12 is the robot's cell)
//   cells[25] : the window's colours: 0 = blank, 1 = own, 2 = own half, 3 = enemy, 4 = enemy half
//   who[25]   : robots in the window: 0 = none, 1 = team-mate, 2 = enemy
//   r         : one random integer in 0..1024
//   out[9]    : the numbers of the 3x3 block around the robot (index 4 is its own cell). Whatever
//               the robot leaves here is written to the board for free. This is the only memory,
//               and the only way team-mates can leave each other messages.
import { LEARNED_WEIGHTS } from './learnedWeights.js';
import { SCRIBE_WEIGHTS } from './scribeWeights.js';
import { LEARNED2_WEIGHTS } from './learned2Weights.js';
import { SCRIBE2_WEIGHTS } from './scribe2Weights.js';
import { V, ADJ, OUT_SELF, MOVE, LAY, ERASE, NONE, OWN, OWN_HALF, ENEMY, ENEMY_HALF, FRIEND, FOE } from './engine.js';

const DIRS4 = [0, 1, 2, 3];
const OFFSET = [[0, -1], [1, 0], [0, 1], [-1, 0]];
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

// View indices that will still be in the window after a step in direction d.
const FRIENDS_AFTER = OFFSET.map(([x, y]) => {
  const out = [];
  for (let dy = -2; dy <= 2; dy++)
    for (let dx = -2; dx <= 2; dx++) if (Math.abs(dx - x) <= 2 && Math.abs(dy - y) <= 2 && (dx !== x || dy !== y)) out.push(V(dx, dy));
  return out;
});
const theirs = (c) => c === ENEMY || c === ENEMY_HALF;
const canMove = (cells, who, d) => !theirs(cells[ADJ[d]]) && who[ADJ[d]] === 0;
// Can the neighbour in direction d be erased? A half cell cannot while it touches a full cell of its
// colour, unless it is enemy colour and a team-mate is in sight.
const erasable = (cells, who, d) => {
  const c = cells[ADJ[d]];
  if (c === OWN || c === ENEMY) return true;
  if (c === NONE) return false;
  if (c === ENEMY_HALF && who.includes(FRIEND)) return true;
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

// --- One routine, six robots. --------------------------------------------------------------
// A blank cell takes two lays to become full colour. Half colour scores the same as full, but a
// half cell with no full neighbour of its colour can be wiped out with a single erase.
//   solid: finish every cell in reach to full before moving on (slow, hard to undo).
//   raid:  wipe out the other team's unprotected half cells and repaint them.
//   guard: finish just enough cells that every half cell in reach has a full neighbour.
//   sap:   next to full enemy colour, always wear down the cell that protects the most half cells
//          (a plain raider walks up and down beside protected colour and attacks it only by chance).
//   buddy: stay within sight of a team-mate once one is in sight (an encouraged robot can wipe
//          protected enemy colour).
//   beacon: mark the way to the front line on the floor, and follow the marks when idle.
const exposed = (cells, d) => cells[ADJ[d]] === OWN_HALF && !AROUND[d].some((i) => cells[i] === OWN);
function paint(nums, cells, who, r, out, { solid = false, raid = false, guard = false, sap = false, beacon = false, buddy = false } = {}) {
  const pick = (list) => list[r % list.length];
  let here = 0;
  if (beacon) {
    // 5 where the other team is in sight; elsewhere one less than the largest number next door.
    // The numbers fall away from the front line, and fade when the front moves on.
    here = cells.some(theirs) || who.includes(FOE) ? 5 : Math.max(0, ...DIRS4.map((d) => nums[ADJ[d]] - 1));
    out[OUT_SELF] = here;
  }
  const fresh = DIRS4.filter((d) => cells[ADJ[d]] === NONE && who[ADJ[d]] !== FOE);
  const harden = DIRS4.filter((d) => cells[ADJ[d]] === OWN_HALF);
  if (raid) {
    const wipe = DIRS4.filter((d) => cells[ADJ[d]] === ENEMY_HALF && erasable(cells, who, d));
    if (wipe.length) return ERASE + pick(wipe);
  }
  if (fresh.length) return LAY + pick(fresh);
  if (solid && harden.length) return LAY + pick(harden);
  if (guard) {
    // Finish the exposed half cell that would protect the most other half cells.
    const open = DIRS4.filter((d) => exposed(cells, d));
    if (open.length) return LAY + best(open, (d) => count(cells, AROUND[d], (c) => c === OWN_HALF), r);
  }
  let moves = DIRS4.filter((d) => canMove(cells, who, d));
  if (buddy && cells.some(theirs) && !cells.includes(NONE)) {
    // At the front line, with no blank cells left to claim: do not walk out of sight of every
    // team-mate now in sight.
    const stays = moves.filter((d) => FRIENDS_AFTER[d].some((i) => who[i] === FRIEND));
    if (stays.length) moves = stays;
  }
  const towards = (test) => {
    const pull = (d) => count(cells, SIDE[d], test);
    return moves.some((d) => pull(d) > 0) ? MOVE + best(moves, pull, r) : -1;
  };
  let a = towards((c) => c === NONE);
  if (a >= 0) return a;
  if (raid && sap) {
    // Next to full enemy colour: wear down the cell that is protecting the most half cells.
    const full = DIRS4.filter((d) => cells[ADJ[d]] === ENEMY);
    if (full.length) return ERASE + best(full, (d) => count(cells, AROUND[d], (c) => c === ENEMY_HALF), r);
  }
  if (raid) {
    a = towards((c) => c === ENEMY_HALF);
    if (a >= 0) return a;
  }
  if (!guard) {
    // No blank cells in sight: finish our own half cells.
    if (harden.length) return LAY + pick(harden);
    a = towards((c) => c === OWN_HALF);
    if (a >= 0) return a;
  }
  if (raid) {
    // Wear down full enemy colour: once a half cell has no full neighbour left it can be wiped.
    const full = DIRS4.filter((d) => cells[ADJ[d]] === ENEMY);
    if (full.length && r % 2) return ERASE + pick(full);
    a = towards(theirs);
    if (a >= 0 && (sap || r % 4)) return a;
  }
  if (!moves.length) return -1;
  if (beacon) {
    const best4 = Math.max(...DIRS4.map((d) => nums[ADJ[d]]));
    if (best4 > here) return MOVE + best(moves, (d) => nums[ADJ[d]], r);
  }
  // Nothing to do in sight: drift east, with the odd random turn.
  if (r % 8 !== 0 && moves.includes(1)) return MOVE + 1;
  return MOVE + moves[(r >> 3) % moves.length];
}
const make = (style) => (nums, cells, who, r, out) => paint(nums, cells, who, r, out, style);
export const painter = make({});
export const mason = make({ solid: true });
export const raider = make({ raid: true });
export const vandal = make({ solid: true, raid: true });
export const warden = make({ raid: true, guard: true });
export const herald = make({ raid: true, guard: true, beacon: true });
export const pair = make({ raid: true, guard: true, sap: true, buddy: true });
export const legion = make({ raid: true, guard: true, sap: true, buddy: true, beacon: true });
export const sapper = make({ raid: true, guard: true, sap: true });

// --- Learned: a linear policy trained by evolution strategy (case6/scripts/train_learned.mjs). --
// For each direction the window is turned so that direction points north, and three scores are
// read off it: move, lay, erase. A score is a sum of one weight per cell for the cell's colour and
// one for who is standing on it. Illegal actions are struck out and the action is drawn from the
// softmax of the rest, using the random integer. It neither reads nor writes the floor numbers.
export const N_WEIGHTS = 3 * (25 * 8 + 1);
// The speaking version sees the floor numbers too (six more weights per cell, one for each number),
// and has six more scores, one for each number it could write. Each of those is the sum of the same
// kind of score over the four turns of the window, so that what it writes does not depend on which
// way the window is facing. It writes the number with the highest score on its own cell, and
// leaves the other eight cells of its block alone.
const SPEAK_CELL = 14; // weights per cell: 5 colours, 3 kinds of occupant, 6 numbers
const SPEAK_HEAD = 25 * SPEAK_CELL + 1;
export const N_WEIGHTS_SPEAK = 9 * SPEAK_HEAD; // 3 action scores, 6 write scores
// TURN[d][i]: the view index that sits at index i once the window is turned so that d is north.
const TURN = DIRS4.map((d) => {
  const map = new Uint8Array(25);
  for (let y = -2; y <= 2; y++)
    for (let x = -2; x <= 2; x++) {
      let [sx, sy] = [x, y];
      for (let k = 0; k < d; k++) [sx, sy] = [-sy, sx]; // turn a quarter clockwise, d times
      map[V(x, y)] = V(sx, sy);
    }
  return map;
});
// `deaf` (speaking weights only): the robot is shown 0 for every number and writes nothing, which
// measures how much of its play depends on the numbers.
export function makeLinearBot(w, { deaf = false } = {}) {
  const speak = w.length === N_WEIGHTS_SPEAK;
  if (!speak && w.length !== N_WEIGHTS) throw new Error(`expected ${N_WEIGHTS} or ${N_WEIGHTS_SPEAK} weights, got ${w.length}`);
  const per = speak ? SPEAK_CELL : 8;
  const head = 25 * per + 1;
  const score = new Float64Array(12);
  // The write scores, with the four turns already added up: say[v * head + cell * per + feature].
  let say = null;
  if (speak && !deaf) {
    say = new Float64Array(6 * head);
    for (let v = 0; v < 6; v++) {
      const from = (3 + v) * head;
      say[v * head + 25 * per] = 4 * w[from + 25 * per];
      for (let d = 0; d < 4; d++)
        for (let i = 0; i < 25; i++) for (let f = 0; f < per; f++) say[v * head + TURN[d][i] * per + f] += w[from + i * per + f];
    }
  }
  const zeros = new Uint8Array(25);
  return (nums, cells, who, r, out) => {
    const seen = deaf ? zeros : nums;
    if (say) {
      let bestV = 0;
      let bestS = -Infinity;
      for (let v = 0; v < 6; v++) {
        const base = v * head;
        let sum = say[base + 25 * per];
        for (let i = 0; i < 25; i++) sum += say[base + i * per + cells[i]] + say[base + i * per + 5 + who[i]] + say[base + i * per + 8 + nums[i]];
        if (sum > bestS) {
          bestS = sum;
          bestV = v;
        }
      }
      out[OUT_SELF] = bestV;
    }
    let top = -Infinity;
    for (let d = 0; d < 4; d++) {
      const t = ADJ[d];
      const c = cells[t];
      const legal = [
        !theirs(c) && who[t] === 0,
        (c === NONE || c === OWN_HALF) && who[t] !== FOE,
        c !== NONE && erasable(cells, who, d),
      ];
      const turn = TURN[d];
      for (let h = 0; h < 3; h++) {
        const a = h * 4 + d;
        if (!legal[h]) {
          score[a] = -Infinity;
          continue;
        }
        const base = h * head;
        let sum = w[base + 25 * per];
        for (let i = 0; i < 25; i++) {
          const j = turn[i];
          sum += w[base + i * per + cells[j]] + w[base + i * per + 5 + who[j]];
          if (speak) sum += w[base + i * per + 8 + seen[j]];
        }
        score[a] = sum;
        if (sum > top) top = sum;
      }
    }
    if (top === -Infinity) return -1;
    let total = 0;
    for (let a = 0; a < 12; a++) total += score[a] = Math.exp(score[a] - top);
    let u = ((r + 0.5) / 1025) * total;
    for (let a = 0; a < 12; a++) {
      u -= score[a];
      if (u <= 0) return a;
    }
    return -1;
  };
}

export const BOTS = [
  { id: 'sitter', name: 'Sitter', bot: sitter, blurb: 'Never does anything.' },
  { id: 'random', name: 'Random', bot: randomBot, blurb: 'Picks one of the 12 actions uniformly at random.' },
  { id: 'painter', name: 'Painter', bot: painter, blurb: 'Half-colours every blank cell in reach and walks towards more. Only when no blank cell is in sight does it go back and finish cells to full.' },
  { id: 'mason', name: 'Mason', bot: mason, blurb: 'Like Painter, but finishes every cell in reach to full colour before moving on.' },
  { id: 'raider', name: 'Raider', bot: raider, blurb: 'Like Painter, but also wipes out any enemy half cell that is not protected by a full neighbour, and repaints it.' },
  { id: 'vandal', name: 'Vandal', bot: vandal, blurb: 'Wipes out unprotected enemy colour like Raider, and finishes its own cells to full like Mason.' },
  { id: 'warden', name: 'Warden', bot: warden, blurb: 'Raider, plus it finishes just enough of its own cells that every half cell it leaves behind has a full neighbour and so cannot be wiped.' },
  { id: 'herald', name: 'Herald', bot: herald, blurb: 'Warden, plus a message to its team-mates: a robot that can see the other team writes a 5 under itself, and every other robot writes one less than the largest number beside it. A robot with nothing to do walks up the numbers, which lead to the front line.' },
  { id: 'pair', name: 'Pair', bot: pair, blurb: 'Sapper, plus: once a team-mate is in sight, it will not walk out of sight of it. Robots that meet stay together and encourage each other.' },
  { id: 'legion', name: 'Legion', bot: legion, blurb: 'Pair with Herald\'s floor numbers, so that robots with nothing to do find the front line, and each other.' },
  { id: 'sapper', name: 'Sapper', bot: sapper, blurb: 'Warden, with a methodical attack on protected colour: whenever it stands next to a full enemy cell it wears down the one protecting the most half cells, then wipes those.' },
  { id: 'learned', name: 'Learned', bot: makeLinearBot(LEARNED_WEIGHTS), blurb: 'A linear policy with 603 weights, trained by evolution strategy against Painter, Raider, Vandal, Warden, Sapper and Pair. It sees colours and robots but neither reads nor writes the floor numbers.' },
  { id: 'scribe', name: 'Scribe', bot: makeLinearBot(SCRIBE_WEIGHTS), blurb: 'The same kind of linear policy as Learned, trained the same way for 600 generations, but it also sees the floor numbers and writes one on its own cell (3,159 weights). It learned to mark every cell it stands on and to prefer stepping onto cells that are not yet marked.' },
  { id: 'learned2', name: 'Learned II', bot: makeLinearBot(LEARNED2_WEIGHTS), blurb: 'A policy without numbers, like Learned, trained for 600 generations against the hand-written teams and then for 500 more by self-play: against Pair and frozen copies of its own earlier selves.' },
  { id: 'scribe2', name: 'Scribe II', bot: makeLinearBot(SCRIBE2_WEIGHTS), blurb: 'Scribe trained for 500 more generations by self-play, against Pair and frozen copies of its own earlier selves. It still marks every cell it stands on.' },
];

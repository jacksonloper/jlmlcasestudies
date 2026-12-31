// Case Study 6, experiment: "Forest flags". Capture the flag with trees. Pure JS, no dependencies.
//
// Board: W x H cells with edges (no wrap-round). Each team has a flag at a fixed cell and four
// robots that start two cells from it (north, east, south and west), facing the other team's flag. Robots take
// turns one at a time, alternating teams; a round is one turn for every robot.
//
// A robot has a heading (the way it last stepped) and no other memory. It is shown the 7x7
// window centred on it, turned so that its heading is up, and one random integer in [0, 1024].
// It may first write arrows, for free, on the 3x3 block around it, and then takes one action in
// a direction relative to its heading (forward, right, back, left):
//   step:  onto an empty cell, a sapling, or one of its own team's trees. Not onto another
//          robot, the other team's tree, its own flag, or (if keepOut is on) any of the four
//          cells next to its own flag: a team may grow trees there but not stand there, or four
//          robots standing round their flag could never be beaten. Stepping onto the other team's flag is
//          a capture: its team scores one and the robot is put back beside its own flag.
//   plant: adds one unit of work to a sapling of its team on that cell (starting one if the cell
//          is empty). After k units the sapling is a tree.
//   cut:   a sapling is removed at once. A tree gets a notch; after j notches it is gone.
//          Work and notches stay on the cell, so two robots get a tree down in half the time.
// Trees spread: n rounds after it becomes a tree, a tree seeds each empty neighbouring cell (N,
// E, S, W) with a full tree of its team. With seeding 'once' that happens one time per tree;
// with 'every' it happens again every n rounds. A cell both teams seed at once stays empty, and
// nothing is seeded onto a robot, a sapling or a flag.
// Arrows: each team has its own layer, which the other team cannot see. An arrow has a direction
// and one, two or three notches, so there are twelve different arrows. It is stored as a
// direction on the board and shown to each robot relative to that robot's heading.
// Score: captures.
import { mulberry32 } from '../engine.js';

export const DEFAULTS = { W: 31, H: 15, k: 3, j: 5, n: 15, seeding: 'once', rounds: 400, keepOut: true };
export const TEAM = 4;
export const RAND_MAX = 1024;
export const DX = [0, 1, 0, -1]; // world directions N, E, S, W
export const DY = [-1, 0, 1, 0];
// What a robot sees in each cell of its window.
export const EMPTY = 0;
export const OWN_TREE = 1;
export const ENEMY_TREE = 2;
export const OWN_SAPLING = 3;
export const ENEMY_SAPLING = 4;
export const EDGE = 5; // off the board
export const OWN_FLAG = 6;
export const ENEMY_FLAG = 7;
export const FRIEND = 1;
export const FOE = 2;
// Actions: type * 4 + relative direction (0 forward, 1 right, 2 back, 3 left). Anything else: stay.
export const STEP = 0;
export const PLANT = 4;
export const CUT = 8;
export const REL_NAMES = ['forward', 'right', 'back', 'left'];
// Arrow codes as a robot sees and writes them: 0 = no arrow, else ARROW(direction, notches) with
// direction 0 forward, 1 right, 2 back, 3 left and notches 1..3. So 1..12.
export const ARROW = (direction, notches = 1) => 1 + direction * 3 + (notches - 1);
export const ARROW_DIR = (code) => Math.floor((code - 1) / 3);
export const ARROW_NOTCHES = (code) => ((code - 1) % 3) + 1;
export const N_ARROWS = 12;
// Window index of the cell `f` ahead and `r` to the right (each -3..3). The robot is at 24.
export const VIEW = (f, r) => (3 - f) * 7 + (3 + r);
export const ADJ = [VIEW(1, 0), VIEW(0, 1), VIEW(-1, 0), VIEW(0, -1)]; // forward, right, back, left
// The 3x3 block the robot may write arrows on, row by row from the forward row, as window indices.
export const BLOCK = [VIEW(1, -1), VIEW(1, 0), VIEW(1, 1), VIEW(0, -1), VIEW(0, 0), VIEW(0, 1), VIEW(-1, -1), VIEW(-1, 0), VIEW(-1, 1)];
const BLOCK_OFFSET = [[1, -1], [1, 0], [1, 1], [0, -1], [0, 0], [0, 1], [-1, -1], [-1, 0], [-1, 1]];

export function makeGame(seed, options = {}) {
  const o = { ...DEFAULTS, ...options };
  const { W, H } = o;
  const mid = (H - 1) >> 1;
  const cell = (x, y) => y * W + x;
  const flag = [cell(3, mid), cell(W - 4, mid)];
  // Start cells around each flag. Blue's are red's turned half way round, so robot i of each
  // team is in the mirror-image place.
  const around = [[0, -1], [1, 0], [0, 1], [-1, 0]];
  const reach = o.keepOut ? 2 : 1;
  const start = [around.map(([x, y]) => cell(3 + reach * x, mid + reach * y)), around.map(([x, y]) => cell(W - 4 - reach * x, mid - reach * y))];
  // Cells a team's robots may not stand on: the four next to its own flag.
  const barred = [new Uint8Array(W * H), new Uint8Array(W * H)];
  if (o.keepOut) around.forEach(([x, y]) => ((barred[0][cell(3 + x, mid + y)] = 1), (barred[1][cell(W - 4 + x, mid + y)] = 1)));
  const g = {
    ...o,
    cells: W * H,
    owner: new Uint8Array(W * H), // 0 nobody, 1 red, 2 blue: whose sapling or tree
    grow: new Uint8Array(W * H), // units of planting work; a tree when it reaches k
    notch: new Uint8Array(W * H),
    age: new Uint16Array(W * H), // rounds since it became a tree
    seeded: new Uint8Array(W * H),
    arrows: [new Uint8Array(W * H), new Uint8Array(W * H)], // per team: 0 none, else ARROW(world direction, notches)
    at: new Int8Array(W * H).fill(-1),
    flag,
    start,
    barred,
    pos: [start[0].slice(), start[1].slice()],
    heading: [[1, 1, 1, 1], [3, 3, 3, 3]],
    captures: [0, 0],
    closest: [Infinity, Infinity], // the nearest any robot of the team has been to the other flag (in steps)
    turn: 0,
    turns: o.rounds * 2 * TEAM,
    rng: mulberry32(seed),
    last: null,
    vc: new Uint8Array(49),
    vk: new Uint8Array(49),
    vw: new Uint8Array(49),
    va: new Uint8Array(49),
    out: new Uint8Array(9),
    claim: new Uint8Array(W * H),
  };
  g.pos.forEach((list, team) => list.forEach((p) => (g.at[p] = team)));
  g.span = Math.abs((flag[0] % W) - (flag[1] % W));
  for (const team of [0, 1]) for (const p of g.pos[team]) note(g, team, p);
  return g;
}

function note(g, team, p) {
  const f = g.flag[1 - team];
  const d = Math.abs((p % g.W) - (f % g.W)) + Math.abs(Math.floor(p / g.W) - Math.floor(f / g.W));
  if (d < g.closest[team]) g.closest[team] = d;
}

const isTree = (g, i) => g.owner[i] !== 0 && g.grow[i] >= g.k;

// The board cell `f` ahead and `r` to the right of cell p for a robot heading h, or -1 if off the board.
function offset(g, p, h, f, r) {
  const x = (p % g.W) + f * DX[h] + r * DX[(h + 1) & 3];
  const y = Math.floor(p / g.W) + f * DY[h] + r * DY[(h + 1) & 3];
  return x < 0 || y < 0 || x >= g.W || y >= g.H ? -1 : y * g.W + x;
}

function look(g, team, p, h) {
  const mine = team + 1;
  for (let f = 3; f >= -3; f--)
    for (let r = -3; r <= 3; r++) {
      const v = VIEW(f, r);
      const i = offset(g, p, h, f, r);
      if (i < 0) {
        g.vc[v] = EDGE;
        g.vk[v] = g.vw[v] = g.va[v] = 0;
        continue;
      }
      const own = g.owner[i];
      g.vc[v] =
        i === g.flag[team] ? OWN_FLAG : i === g.flag[1 - team] ? ENEMY_FLAG
        : own === 0 ? EMPTY
        : isTree(g, i) ? (own === mine ? OWN_TREE : ENEMY_TREE)
        : own === mine ? OWN_SAPLING : ENEMY_SAPLING;
      g.vk[v] = own === 0 ? 0 : isTree(g, i) ? g.notch[i] : g.grow[i];
      g.vw[v] = g.at[i] < 0 || i === p ? 0 : g.at[i] === team ? FRIEND : FOE;
      const a = g.arrows[team][i];
      g.va[v] = a === 0 ? 0 : ARROW((ARROW_DIR(a) - h + 4) & 3, ARROW_NOTCHES(a));
    }
}

function clear(g, i) {
  g.owner[i] = g.grow[i] = g.notch[i] = g.age[i] = g.seeded[i] = 0;
}

// Put a robot that has just captured back beside its own flag: its start cell if free, else the
// nearest cell with no robot, flag or enemy tree on it.
function sendHome(g, team, k) {
  const free = (i) => g.at[i] < 0 && i !== g.flag[0] && i !== g.flag[1] && !g.barred[team][i] && !(isTree(g, i) && g.owner[i] !== team + 1);
  let to = [g.start[team][k], ...g.start[team]].find(free);
  if (to === undefined) {
    const fx = g.flag[team] % g.W;
    const fy = Math.floor(g.flag[team] / g.W);
    let bestD = Infinity;
    for (let i = 0; i < g.cells; i++) {
      const d = Math.abs((i % g.W) - fx) + Math.abs(Math.floor(i / g.W) - fy);
      if (d < bestD && free(i)) [bestD, to] = [d, i];
    }
  }
  g.at[g.pos[team][k]] = -1;
  g.at[to] = team;
  g.pos[team][k] = to;
  g.heading[team][k] = team === 0 ? 1 : 3;
}

function grow(g) {
  const { W, H, claim } = g;
  claim.fill(0);
  for (let i = 0; i < g.cells; i++) {
    if (!isTree(g, i)) continue;
    const age = ++g.age[i];
    const due = g.seeding === 'every' ? age % g.n === 0 : age >= g.n && !g.seeded[i];
    if (!due) continue;
    g.seeded[i] = 1;
    const x = i % W;
    const y = (i - x) / W;
    for (let d = 0; d < 4; d++) {
      const tx = x + DX[d];
      const ty = y + DY[d];
      if (tx < 0 || ty < 0 || tx >= W || ty >= H) continue;
      const t = ty * W + tx;
      if (g.owner[t] === 0 && g.at[t] < 0 && t !== g.flag[0] && t !== g.flag[1]) claim[t] |= g.owner[i];
    }
  }
  for (let t = 0; t < g.cells; t++)
    if (claim[t] === 1 || claim[t] === 2) {
      g.owner[t] = claim[t];
      g.grow[t] = g.k;
      g.notch[t] = g.age[t] = g.seeded[t] = 0;
    }
}

// bots = [redBot, blueBot]; a bot is (cells49, work49, who49, arrows49, r, out9) => action.
//   work:   notches on a tree, or units of planting work in a sapling.
//   arrows: its own team's arrows, 0 none, else ARROW(direction, notches): 1..12.
//   out:    the arrows of the 3x3 block, same code; what the bot leaves is written back.
export function step(g, bots) {
  if (g.turn >= g.turns) return false;
  const team = g.turn & 1;
  const k = (g.turn >> 1) % TEAM;
  const p = g.pos[team][k];
  const h = g.heading[team][k];
  look(g, team, p, h);
  const r = Math.floor(g.rng() * (RAND_MAX + 1));
  for (let b = 0; b < 9; b++) g.out[b] = g.va[BLOCK[b]];
  let a = -1;
  try {
    a = bots[team](g.vc, g.vk, g.vw, g.va, r, g.out);
    for (let b = 0; b < 9; b++) {
      const i = offset(g, p, h, BLOCK_OFFSET[b][0], BLOCK_OFFSET[b][1]);
      const c = g.out[b];
      if (i >= 0 && c <= N_ARROWS) g.arrows[team][i] = c === 0 ? 0 : ARROW((ARROW_DIR(c) + h) & 3, ARROW_NOTCHES(c));
    }
  } catch {
    a = -1;
  }
  g.last = { team, k, action: a, r, result: 'stayed' };
  g.turn++;
  if (Number.isInteger(a) && a >= 0 && a < 12) {
    const d = (h + (a & 3)) & 3;
    const t = offset(g, p, d, 1, 0);
    const mine = team + 1;
    g.last.result = 'blocked';
    if (t >= 0) {
      if (a < PLANT) {
        if (t === g.flag[1 - team]) {
          g.captures[team]++;
          g.closest[team] = 0;
          sendHome(g, team, k);
          g.last.result = 'captured the flag';
        } else if (g.at[t] < 0 && t !== g.flag[team] && !g.barred[team][t] && !(isTree(g, t) && g.owner[t] !== mine)) {
          g.at[p] = -1;
          g.at[t] = team;
          g.pos[team][k] = t;
          g.heading[team][k] = d;
          g.last.result = 'moved';
          note(g, team, t);
        }
      } else if (a < CUT) {
        const ok = g.at[t] < 0 && t !== g.flag[0] && t !== g.flag[1] && (g.owner[t] === 0 || (g.owner[t] === mine && !isTree(g, t)));
        if (ok) {
          g.owner[t] = mine;
          g.grow[t]++;
          g.last.result = isTree(g, t) ? 'finished a tree' : 'planted';
        }
      } else if (g.owner[t] !== 0) {
        if (!isTree(g, t) || ++g.notch[t] >= g.j) clear(g, t);
        g.last.result = g.owner[t] === 0 ? 'cleared it' : 'cut';
      }
    }
  }
  if (g.turn % (2 * TEAM) === 0) grow(g);
  return true;
}

// [red, blue] trees on the board.
export function trees(g) {
  const n = [0, 0];
  for (let i = 0; i < g.cells; i++) if (isTree(g, i)) n[g.owner[i] - 1]++;
  return n;
}

export function play(seed, redBot, blueBot, options) {
  const g = makeGame(seed, options);
  const bots = [redBot, blueBot];
  while (step(g, bots));
  // reach: 0 at the start line, 1 once a robot has touched the other flag.
  const reach = g.closest.map((d) => Math.max(0, 1 - d / (g.span - 2)));
  return { captures: g.captures.slice(), trees: trees(g), reach };
}

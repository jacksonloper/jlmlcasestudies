// Trail Wars: hand-written robots. A robot is (nums, cells, who, r, out) => 0..3 (step N, E, S,
// W) or -1 (stay); out[0] is the number it leaves on its own cell.
//   cells[25]: 0 blank, 1 own colour, 2 enemy colour.   who[25]: 0 nobody, 1 team-mate, 2 enemy.
import { V, ADJ, NONE, OWN, ENEMY, FRIEND, FOE } from './engine.js';

const DIRS4 = [0, 1, 2, 3];
const OFFSET = [[0, -1], [1, 0], [0, 1], [-1, 0]];
// The cell two steps away in each direction, and the two cells diagonally ahead.
const FAR = OFFSET.map(([x, y]) => V(2 * x, 2 * y));
// The three other neighbours of the neighbour in direction d (not the robot's own cell).
const BEYOND = OFFSET.map(([x, y]) => OFFSET.filter(([ex, ey]) => ex !== -x || ey !== -y).map(([ex, ey]) => V(x + ex, y + ey)));
// The ten cells of the window on the side of direction d.
const SIDE = DIRS4.map((d) => {
  const list = [];
  for (let dy = -2; dy <= 2; dy++)
    for (let dx = -2; dx <= 2; dx++) if ((d === 0 ? -dy : d === 1 ? dx : d === 2 ? dy : -dx) > 0) list.push(V(dx, dy));
  return list;
});
const count = (cells, list, what) => list.reduce((n, i) => n + (cells[i] === what), 0);
function best(dirs, score, r) {
  let top = -Infinity;
  let pick = [];
  for (const d of dirs) {
    const s = score(d);
    if (s > top) [top, pick] = [s, [d]];
    else if (s === top) pick.push(d);
  }
  return pick[r % pick.length];
}

// One routine with switches.
//   claim:   step onto a blank neighbour when there is one, else walk towards blank cells in sight.
//   compact: among blank neighbours prefer the one touching most own colour (grow a solid blob);
//   line:    ... prefer the one that continues straight on from own colour behind (grow a line).
//   raid:    with no blank in sight, take enemy cells, and walk towards enemy colour.
//   bridge:  prefer to take the cell (blank or enemy) that has own colour on its far side: this
//            joins two of our areas, mends a cut, and cuts a thin enemy line.
//   deep:    when taking enemy cells, prefer to go straight on (drive a line into their land)...
//   edge:    ... or prefer the enemy cell touching most own colour (push the border evenly).
//   beacon:  floor numbers: 5 where the other team is in sight, else one less than the largest
//            neighbouring number; a robot with nothing to do walks up the numbers.
//   idle:    'east' (drift east with the odd random turn) or 'random'.
function walk(nums, cells, who, r, out, s) {
  let here = 0;
  if (s.beacon) {
    here = cells.includes(ENEMY) || who.includes(FOE) ? 5 : Math.max(0, ...DIRS4.map((d) => (cells[ADJ[d]] === OWN ? nums[ADJ[d]] - 1 : 0)));
    out[0] = here;
  }
  const free = DIRS4.filter((d) => who[ADJ[d]] === 0);
  if (!free.length) return -1;
  const behind = (d) => cells[ADJ[(d + 2) % 4]] === OWN; // own colour directly behind a step in direction d
  const joins = (d) => (cells[FAR[d]] === OWN ? 1 : 0);
  const touching = (d) => count(cells, BEYOND[d], OWN);
  const blank = free.filter((d) => cells[ADJ[d]] === NONE);
  const enemy = free.filter((d) => cells[ADJ[d]] === ENEMY);

  if (s.bridge) {
    // A one-cell gap between two of our cells, blank or enemy: close it first.
    const gap = [...blank, ...enemy].filter((d) => joins(d));
    if (gap.length) return best(gap, (d) => touching(d) + (cells[ADJ[d]] === NONE ? 0.5 : 0), r);
  }
  if (s.claim && blank.length) {
    if (s.compact) return best(blank, touching, r);
    if (s.line) return best(blank, (d) => (behind(d) ? 1 : 0), r);
    return blank[r % blank.length];
  }
  const towards = (what) => {
    const pull = (d) => count(cells, SIDE[d], what);
    return free.some((d) => pull(d) > 0) ? best(free, pull, r) : -1;
  };
  if (s.claim) {
    // Walk over own colour towards blank cells; never bump enemy colour on the way.
    const open = free.filter((d) => cells[ADJ[d]] !== ENEMY);
    const pull = (d) => count(cells, SIDE[d], NONE);
    if (open.some((d) => pull(d) > 0)) return best(open, pull, r);
  }
  if (s.raid) {
    if (enemy.length) {
      if (s.deep) return best(enemy, (d) => (behind(d) ? 2 : 0) + (cells[FAR[d]] === ENEMY ? 1 : 0), r);
      if (s.edge) return best(enemy, touching, r);
      return enemy[r % enemy.length];
    }
    const a = towards(ENEMY);
    if (a >= 0) return a;
  }
  if (s.beacon) {
    const own = free.filter((d) => cells[ADJ[d]] === OWN);
    if (own.length && Math.max(...own.map((d) => nums[ADJ[d]])) > here) return best(own, (d) => nums[ADJ[d]], r);
  }
  if (s.idle === 'east') {
    if (r % 8 !== 0 && free.includes(1) && cells[ADJ[1]] !== ENEMY) return 1;
    return free[(r >> 3) % free.length];
  }
  return free[r % free.length];
}
const make = (style) => (nums, cells, who, r, out) => walk(nums, cells, who, r, out, style);

export const BOTS = [
  { id: 'sitter', name: 'Sitter', bot: () => -1, blurb: 'Never moves.' },
  { id: 'wanderer', name: 'Wanderer', bot: make({ idle: 'random' }), blurb: 'Steps in a random direction.' },
  { id: 'claimer', name: 'Claimer', bot: make({ claim: true, idle: 'east' }), blurb: 'Steps onto a blank neighbour if there is one, else walks towards blank cells in sight, else drifts east.' },
  { id: 'liner', name: 'Liner', bot: make({ claim: true, line: true, idle: 'east' }), blurb: 'Claimer that keeps going straight while it can: it draws long lines.' },
  { id: 'blobber', name: 'Blobber', bot: make({ claim: true, compact: true, idle: 'east' }), blurb: 'Claimer that takes the blank cell touching most of its own colour: it grows a solid blob.' },
  { id: 'raider', name: 'Raider', bot: make({ claim: true, raid: true, idle: 'east' }), blurb: 'Claimer that, with no blank cell in sight, takes enemy cells, any of them.' },
  { id: 'pusher', name: 'Pusher', bot: make({ claim: true, raid: true, edge: true, idle: 'east' }), blurb: 'Raider that takes the enemy cell touching most of its own colour: it pushes the border evenly.' },
  { id: 'lancer', name: 'Lancer', bot: make({ claim: true, raid: true, deep: true, idle: 'east' }), blurb: 'Raider that keeps going straight through enemy colour: it drives lines into their land.' },
  { id: 'mender', name: 'Mender', bot: make({ claim: true, raid: true, edge: true, bridge: true, idle: 'east' }), blurb: 'Pusher that first closes any one-cell gap between two of its own cells, blank or enemy.' },
  { id: 'lancemender', name: 'Lance-mender', bot: make({ claim: true, raid: true, deep: true, bridge: true, idle: 'east' }), blurb: 'Lancer that first closes one-cell gaps.' },
  { id: 'beacon', name: 'Beacon', bot: make({ claim: true, raid: true, edge: true, bridge: true, beacon: true, idle: 'east' }), blurb: 'Mender with floor numbers: 5 where the other team is in sight, falling by one per step away; idle robots climb the numbers to the front.' },
];

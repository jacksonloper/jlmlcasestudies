// Forest flags: hand-written robots. A robot is
//   (cells, work, who, arrows, r, out) => action
// over the 7x7 window turned so its heading is up (see engine.js). All relative directions are
// 0 forward, 1 right, 2 back, 3 left.
import { ARROW, ARROW_DIR, VIEW, ADJ, STEP, PLANT, CUT, EMPTY, OWN_TREE, ENEMY_TREE, OWN_SAPLING, ENEMY_SAPLING, EDGE, OWN_FLAG, ENEMY_FLAG, FRIEND, FOE } from './engine.js';

const REL = [[1, 0], [0, 1], [-1, 0], [0, -1]]; // (forward, right) of each relative direction
const ALL = [];
for (let f = -3; f <= 3; f++) for (let r = -3; r <= 3; r++) ALL.push([f, r]);
const DIRS4 = [0, 1, 2, 3];
const dist = (f, r) => Math.abs(f) + Math.abs(r);
const find = (cells, what) => ALL.find(([f, r]) => cells[VIEW(f, r)] === what);
// Can the robot step in relative direction d? Not onto a robot, their tree, the edge, its own
// flag or a cell next to its own flag.
const walkable = (cells, who, d) => {
  const c = cells[ADJ[d]];
  if (who[ADJ[d]] !== 0 || c === ENEMY_TREE || c === EDGE || c === OWN_FLAG) return false;
  const [f, r] = REL[d];
  return !REL.some(([df, dr]) => Math.abs(f + df) <= 3 && Math.abs(r + dr) <= 3 && cells[VIEW(f + df, r + dr)] === OWN_FLAG);
};

// Step towards the window cell (f, r), cutting the other team's trees that are in the way.
function approach(cells, who, f, r, rnd) {
  const want = [];
  if (f > 0) want.push(0);
  if (f < 0) want.push(2);
  if (r > 0) want.push(1);
  if (r < 0) want.push(3);
  // Longer axis first; the random integer breaks ties.
  want.sort((a, b) => Math.abs(REL[b][0] * f + REL[b][1] * r) - Math.abs(REL[a][0] * f + REL[a][1] * r) || (rnd & 1) - 0.5);
  for (const d of want) if (walkable(cells, who, d)) return STEP + d;
  for (const d of want) if (cells[ADJ[d]] === ENEMY_TREE) return CUT + d;
  const others = DIRS4.filter((d) => !want.includes(d) && walkable(cells, who, d));
  return others.length ? STEP + others[rnd % others.length] : -1;
}

// One routine with switches.
//   compass:   arrows. Every arrow a team writes means "their flag is this way". A robot that
//              knows the way (it is where it started, facing as it started, or it can see an
//              arrow) writes it on the nine cells around it. Without arrows a robot's only
//              sense of direction is its heading, which is lost the first time it turns.
//   defenders: how many robots stay by their own flag (the ones nearest to it).
//   rings:     defenders plant trees on every cell within this distance of their flag.
//   colonise:  an attacker in open ground now and then plants a tree, to start a forest there.
//   weed:      attackers cut enemy saplings they pass.
function forest(cells, work, who, arrows, rnd, out, s) {
  const ownFlag = find(cells, OWN_FLAG);
  const theirFlag = find(cells, ENEMY_FLAG);
  // Which relative direction is "towards their flag"?
  let east = -1;
  if (s.compass) {
    const votes = [0, 0, 0, 0];
    for (let v = 0; v < 49; v++) if (arrows[v]) votes[ARROW_DIR(arrows[v])]++;
    const top = Math.max(...votes);
    if (top > 0) east = votes.indexOf(top);
  }
  const fresh = ownFlag && dist(...ownFlag) === 2 && (ownFlag[0] === 0 || ownFlag[1] === 0) && !arrows.some((a) => a); // as at the start
  if (east < 0 && fresh) east = 0;
  if (s.compass && east >= 0) out.fill(ARROW(east));
  if (east < 0) east = 0; // no better idea than straight on

  // Finish a sapling of ours that is next to us before anything else.
  const sapling = DIRS4.filter((d) => cells[ADJ[d]] === OWN_SAPLING && who[ADJ[d]] === 0);
  if (sapling.length) return PLANT + sapling[0];

  // Am I a defender? The `defenders` robots nearest our flag are; ties go by position.
  let defend = false;
  if (ownFlag && s.defenders > 0) {
    const [ff, fr] = ownFlag;
    const key = (f, r) => dist(f - ff, r - fr) * 100 + (f - ff + 6) * 13 + (r - fr + 6); // (0,0) is me
    const mine = key(0, 0);
    let nearer = 0;
    for (const [f, r] of ALL) if (who[VIEW(f, r)] === FRIEND && key(f, r) < mine) nearer++;
    defend = nearer < s.defenders;
  }

  if (defend) {
    const [ff, fr] = ownFlag;
    const near = (f, r) => dist(f - ff, r - fr);
    // Cut anything of theirs within the rings.
    const theirs = DIRS4.filter((d) => (cells[ADJ[d]] === ENEMY_TREE || cells[ADJ[d]] === ENEMY_SAPLING) && near(...REL[d]) <= s.rings + 1);
    if (theirs.length) return CUT + theirs[0];
    // Plant the empty ring cell nearest the flag; walk to it if it is not beside us.
    let best = null;
    for (const [f, r] of ALL) {
      const v = VIEW(f, r);
      const n = near(f, r);
      if (cells[v] !== EMPTY || who[v] !== 0 || n === 0 || n > s.rings || (f === 0 && r === 0)) continue;
      const cost = n * 10 + dist(f, r);
      if (!best || cost < best.cost) best = { f, r, cost };
    }
    if (best) {
      const d = DIRS4.find((x) => REL[x][0] === best.f && REL[x][1] === best.r);
      return d !== undefined ? PLANT + d : approach(cells, who, best.f, best.r, rnd);
    }
    // Nothing to plant: stand between the flag and the nearest of their robots, if any is in sight.
    const foe = ALL.filter(([f, r]) => who[VIEW(f, r)] === FOE).sort((a, b) => near(...a) - near(...b))[0];
    if (foe) {
      const along = Math.abs(foe[0] - ff) >= Math.abs(foe[1] - fr);
      const tf = ff + 2 * Math.sign(foe[0] - ff) * (along ? 1 : 0);
      const tr = fr + 2 * Math.sign(foe[1] - fr) * (along ? 0 : 1);
      return tf === 0 && tr === 0 ? -1 : approach(cells, who, tf, tr, rnd);
    }
    return near(0, 0) > 2 ? approach(cells, who, ff, fr, rnd) : -1;
  }

  // Attacker.
  if (theirFlag) return approach(cells, who, theirFlag[0], theirFlag[1], rnd);
  if (s.weed) {
    const weeds = DIRS4.filter((d) => cells[ADJ[d]] === ENEMY_SAPLING);
    if (weeds.length) return CUT + weeds[0];
  }
  if (s.colonise && rnd % 24 === 0 && !ownFlag) {
    const open = !cells.includes(OWN_TREE) && !cells.includes(OWN_SAPLING);
    if (open && cells[ADJ[east]] === EMPTY && who[ADJ[east]] === 0) return PLANT + east;
  }
  if (walkable(cells, who, east)) return STEP + east;
  if (cells[ADJ[east]] === ENEMY_TREE) return CUT + east;
  // Blocked by the edge, a robot or our own flag: step sideways (away from an edge if one is beside us).
  const side = [(east + 1) & 3, (east + 3) & 3].filter((d) => walkable(cells, who, d));
  if (side.length) return STEP + side[rnd % side.length];
  const cut = [(east + 1) & 3, (east + 3) & 3].filter((d) => cells[ADJ[d]] === ENEMY_TREE);
  if (cut.length) return CUT + cut[rnd % cut.length];
  return walkable(cells, who, (east + 2) & 3) ? STEP + ((east + 2) & 3) : -1;
}
const make = (style) => (cells, work, who, arrows, r, out) => forest(cells, work, who, arrows, r, out, { rings: 1, ...style });

export const BOTS = [
  { id: 'sitter', name: 'Sitter', bot: () => -1, blurb: 'Never does anything.' },
  { id: 'rush', name: 'Rush', bot: make({ defenders: 0 }), blurb: 'All four walk straight on and cut whatever is in the way. No arrows: a robot that has to turn has lost its way.' },
  { id: 'rush-arrows', name: 'Rush + arrows', bot: make({ defenders: 0, compass: true }), blurb: 'Rush, with arrows: every robot writes "their flag is this way" around itself and follows the arrows it sees.' },
  { id: 'guard', name: 'Guard', bot: make({ defenders: 2 }), blurb: 'The two robots nearest their own flag stay, plant trees on the four cells around it and get in the way of intruders. The other two rush. No arrows.' },
  { id: 'guard-arrows', name: 'Guard + arrows', bot: make({ defenders: 2, compass: true }), blurb: 'Guard, with the arrow compass.' },
  { id: 'keeper-arrows', name: 'Keeper + arrows', bot: make({ defenders: 1, compass: true }), blurb: 'One defender, three attackers, arrows.' },
  { id: 'fort-arrows', name: 'Fort + arrows', bot: make({ defenders: 2, rings: 2, compass: true }), blurb: 'Guard + arrows, but the defenders plant every cell within two steps of the flag.' },
  { id: 'colonist', name: 'Colonist', bot: make({ defenders: 2, compass: true, colonise: true, weed: true }), blurb: 'Guard + arrows whose attackers now and then plant a tree in open ground, to start a forest there, and cut enemy saplings they pass.' },
  { id: 'turtle', name: 'Turtle', bot: make({ defenders: 4, rings: 2 }), blurb: 'All four stay home and plant.' },
];

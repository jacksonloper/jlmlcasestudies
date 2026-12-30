// Forest flags: a linear policy for training (scripts/forest_train.mjs).
// Each score is a sum of one weight per window cell for what is on the cell (8 kinds), one for
// who is standing there (3 kinds), and, for a policy that uses arrows, one for the arrow on it
// (12 arrows, on the inner 5x5 of the window only). Nine scores choose the action: step, plant
// and cut, each forward, back and right. The three "left" scores are the "right" scores applied
// to the mirror image of the window, and the forward and back scores are averaged over the
// window and its mirror image, so the robot treats left and right alike by construction. The action is
// drawn from the softmax of the twelve scores using the random integer.
// A policy that uses arrows has ten more scores for what to write on its own cell: no arrow, or
// one of the nine arrows pointing forward, back or right; the three pointing left are again
// mirror images. It writes the one with the highest score and leaves the other eight cells alone.
import { VIEW, ARROW, ARROW_DIR, ARROW_NOTCHES } from './engine.js';

const MUTE_HEAD = 49 * 11 + 1;
const ARROW_HEAD = MUTE_HEAD + 25 * 12;
export const N_WEIGHTS_MUTE = 9 * MUTE_HEAD;
export const N_WEIGHTS_ARROWS = 19 * ARROW_HEAD;
// Window index of each cell's mirror image (left and right swapped).
const MIRROR = Uint8Array.from({ length: 49 }, (_, v) => v - (v % 7) + (6 - (v % 7)));
// The inner 5x5, as window indices, and each one's mirror image as a position in that list.
const INNER = [];
for (let f = 2; f >= -2; f--) for (let r = -2; r <= 2; r++) INNER.push(VIEW(f, r));
const INNER_MIRROR = INNER.map((v) => INNER.indexOf(MIRROR[v]));
// An arrow seen in the mirror: left and right swap.
const flip = (code) => (code === 0 ? 0 : ARROW([0, 3, 2, 1][ARROW_DIR(code)], ARROW_NOTCHES(code)));
const FLIP = Uint8Array.from({ length: 13 }, (_, c) => flip(c));
const HEAD_DIR = [0, 2, 1]; // the relative direction of each of the three trained scores per action type

// `deaf` (arrow weights only): the robot is shown no arrows and writes none.
export function makeForestPolicy(w, { deaf = false } = {}) {
  const useArrows = w.length === N_WEIGHTS_ARROWS;
  if (!useArrows && w.length !== N_WEIGHTS_MUTE) throw new Error(`expected ${N_WEIGHTS_MUTE} or ${N_WEIGHTS_ARROWS} weights, got ${w.length}`);
  const head = useArrows ? ARROW_HEAD : MUTE_HEAD;
  const read = useArrows && !deaf;
  const score = new Float64Array(12);
  // One score: head h, on the window as it is (mirror false) or its mirror image.
  const sum = (h, cells, who, arrows, mirror) => {
    const base = h * head;
    let s = w[base + head - 1];
    for (let v = 0; v < 49; v++) {
      const u = mirror ? MIRROR[v] : v;
      s += w[base + v * 11 + cells[u]] + w[base + v * 11 + 8 + who[u]];
    }
    if (read)
      for (let q = 0; q < 25; q++) {
        const a = mirror ? FLIP[arrows[INNER[INNER_MIRROR[q]]]] : arrows[INNER[q]];
        if (a) s += w[base + 539 + q * 12 + a - 1];
      }
    return s;
  };
  // A score that must not care about left and right: the average over the window and its mirror.
  const even = (h, cells, who, arrows) => (sum(h, cells, who, arrows, false) + sum(h, cells, who, arrows, true)) / 2;
  return (cells, work, who, arrows, r, out) => {
    if (read) {
      // What to write: none, forward 1-3, back 1-3, right 1-3, then left 1-3 by mirror.
      let bestCode = 0;
      let bestScore = even(9, cells, who, arrows);
      for (let t = 0; t < 9; t++) {
        const d = HEAD_DIR[Math.floor(t / 3)];
        const s = d === 1 ? sum(10 + t, cells, who, arrows, false) : even(10 + t, cells, who, arrows);
        if (s > bestScore) [bestScore, bestCode] = [s, ARROW(d, (t % 3) + 1)];
        if (d === 1) {
          const m = sum(10 + t, cells, who, arrows, true);
          if (m > bestScore) [bestScore, bestCode] = [m, ARROW(3, (t % 3) + 1)];
        }
      }
      out[4] = bestCode; // the middle of the 3x3 block: its own cell
    }
    let top = -Infinity;
    for (let type = 0; type < 3; type++)
      for (let k = 0; k < 3; k++) {
        const s = HEAD_DIR[k] === 1 ? sum(type * 3 + k, cells, who, arrows, false) : even(type * 3 + k, cells, who, arrows);
        score[type * 4 + HEAD_DIR[k]] = s;
        if (s > top) top = s;
        if (HEAD_DIR[k] === 1) {
          const m = sum(type * 3 + k, cells, who, arrows, true);
          score[type * 4 + 3] = m;
          if (m > top) top = m;
        }
      }
    let total = 0;
    for (let a = 0; a < 12; a++) total += score[a] = Math.exp(score[a] - top);
    let u = ((r + 0.5) / 1025) * total;
    for (let a = 0; a < 12; a++) {
      u -= score[a];
      if (u <= 0) return a;
    }
    return 11;
  };
}

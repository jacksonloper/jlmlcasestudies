// Case Study 6: links to a specific battle. Shared by the page and by scripts/duel.mjs.
//
//   <site>/case6#red=<robot>&blue=<robot>&seed=<n>
//
// A robot is either the id of a built-in robot (lancer, mender, ...) or "code:" followed by the
// base64url (UTF-8, no padding) of the body of a robot function, as in the page's "Write your
// own" box. Everything sits after the #, which browsers do not send to the server, so a long
// robot is not cut off or logged on the way.
import * as engine from './trail/engine.js';

const toBase64Url = (text) => {
  let bin = '';
  for (const byte of new TextEncoder().encode(text)) bin += String.fromCharCode(byte);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
};
const fromBase64Url = (b64) => {
  // Also accept ordinary base64: a '+' in an address arrives here as a space.
  const bin = atob(b64.replace(/[- ]/g, '+').replace(/_/g, '/'));
  return new TextDecoder().decode(Uint8Array.from(bin, (ch) => ch.charCodeAt(0)));
};

// side: { id } for a built-in robot or { code } for a custom one.
const encodeSide = (side) => (side.code != null ? `code:${toBase64Url(side.code)}` : side.id);
function decodeSide(text) {
  if (!text) return null;
  if (!text.startsWith('code:')) return { id: text };
  try {
    return { code: fromBase64Url(text.slice(5)) };
  } catch {
    return null;
  }
}

// The part of the address after the #.
export function encodeBattle({ red, blue, seed }) {
  return `red=${encodeSide(red)}&blue=${encodeSide(blue)}&seed=${seed}`;
}

// Returns { red, blue, seed } with red/blue null when absent or unreadable, or null if the
// fragment names no robot at all.
export function decodeBattle(fragment) {
  const params = new URLSearchParams(fragment.replace(/^#/, ''));
  const red = decodeSide(params.get('red'));
  const blue = decodeSide(params.get('blue'));
  if (!red && !blue) return null;
  const seed = Number(params.get('seed'));
  return { red, blue, seed: Number.isInteger(seed) && seed >= 0 ? seed : 1 };
}

// Turn the body of a robot function into a robot. Throws if it does not compile or fails on an
// empty window. The body sees nums, cells, who, r, out, and the engine's exports as `engine`.
export function compileRobot(code) {
  const fn = new Function('nums', 'cells', 'who', 'r', 'out', 'engine', code);
  const bot = (nums, cells, who, r, out) => fn(nums, cells, who, r, out, engine);
  bot(new Uint8Array(25), new Uint8Array(25), new Uint8Array(25), 0, new Uint8Array(1)); // smoke test
  return bot;
}

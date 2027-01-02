// JavaScript port of the 3D tank simulator in case8/scripts/ocean_es.py.
// The browser uses it to replay the trained teams live, and
// case8/scripts/analyze.mjs uses it to measure herding. It has to match the
// Python step for step, so every constant comes from the `config` object the
// training run wrote into ocean.json.

const BIG = 1e9;

// Small seedable random generator (mulberry32).
export function makeRng(seed) {
  let a = seed >>> 0;
  const rng = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  rng.normal = () => Math.sqrt(-2 * Math.log(Math.max(rng(), 1e-12))) * Math.cos(2 * Math.PI * rng());
  return rng;
}

// Keeps bot i inside the tank. Returns true if it touched a boundary.
function keepIn(cfg, world, i) {
  let touched = false;
  for (let a = 0; a < 3; a++) {
    const p = world.pos[3 * i + a];
    const c = Math.min(Math.max(p, cfg.AGENT_R), cfg.BOX[a] - cfg.AGENT_R);
    if (c !== p) touched = true;
    world.pos[3 * i + a] = c;
  }
  return touched;
}

// A fresh round: hunters bunched in the middle of the tank, runners around them.
// `hunter` and `runner` are the two networks' weights. `options.blind[team]`
// hides teammates from that team (used by the analysis, never by the show).
export function makeWorld(cfg, rng, hunter, runner, options = {}) {
  const n = cfg.N_HUNTERS + cfg.N_RUNNERS;
  const rays = cfg.RAYS.map((r) => {
    const len = Math.hypot(r[0], r[1], r[2]);
    return [r[0] / len, r[1] / len, r[2] / len];
  });
  const world = {
    n,
    rays,
    blind: options.blind || [false, false],
    theta: [hunter, runner],
    pos: new Float32Array(3 * n),
    yaw: new Float32Array(n),
    pitch: new Float32Array(n),
    v: new Float32Array(n),
    alive: new Uint8Array(n).fill(1),
    // previous step, for drawing in between
    ppos: new Float32Array(3 * n),
    steps: 0,
    obs: new Float32Array(cfg.LAYERS[0]),
    layers: cfg.LAYERS.slice(1).map((k) => new Float32Array(k)),
    act: new Float32Array(3 * n),
  };
  const c = cfg.BOX.map((b) => b / 2);
  for (let i = 0; i < n; i++) {
    if (i < cfg.N_HUNTERS) {
      const d = [rng.normal(), rng.normal(), rng.normal()];
      const len = Math.hypot(d[0], d[1], d[2]);
      const rad = cfg.HUNTER_SPAWN_R * Math.cbrt(rng());
      for (let a = 0; a < 3; a++) world.pos[3 * i + a] = c[a] + (d[a] / len) * rad;
    } else {
      const off = [0, 1, 2].map((a) => rng() * cfg.BOX[a] - c[a]);
      const dist = Math.sqrt(off[0] * off[0] + off[1] * off[1] + off[2] * off[2] + 1e-12);
      const k = Math.max(dist, cfg.RUNNER_SPAWN_MIN) / dist;
      for (let a = 0; a < 3; a++) world.pos[3 * i + a] = c[a] + off[a] * k;
    }
    keepIn(cfg, world, i);
    world.yaw[i] = 2 * Math.PI * rng();
  }
  world.ppos.set(world.pos);
  return world;
}

// Fills `out` (9 numbers) with bot i's forward, left and up unit vectors.
export function axes(yaw, pitch, out) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  out[0] = cp * cy; out[1] = cp * sy; out[2] = sp;
  out[3] = -sy; out[4] = cy; out[5] = 0;
  out[6] = -sp * cy; out[7] = -sp * sy; out[8] = cp;
  return out;
}

const AX = new Float64Array(9);
const AXJ = new Float64Array(9);

// Fills world.obs with what bot i senses (see observe() in ocean_es.py for the layout).
function observe(cfg, world, i) {
  const { pos, yaw, pitch, v, alive, obs, n, rays } = world;
  const nh = cfg.N_HUNTERS;
  const iHunter = i < nh;
  const team = iHunter ? 0 : 1;
  const ax = axes(yaw[i], pitch[i], AX);
  const px = pos[3 * i], py = pos[3 * i + 1], pz = pos[3 * i + 2];
  const o = [px, py, pz];
  let k = 0;
  for (const r of rays) {
    let best = BIG;
    for (let a = 0; a < 3; a++) {
      const d = r[0] * ax[a] + r[1] * ax[3 + a] + r[2] * ax[6 + a];
      const t = d > 1e-9 ? (cfg.BOX[a] - o[a]) / d : d < -1e-9 ? -o[a] / d : BIG;
      if (t < best) best = t;
    }
    obs[k++] = Math.min(Math.max(best, 0), cfg.RAY_RANGE) / cfg.RAY_RANGE;
  }
  obs[k++] = Math.sin(pitch[i]);
  obs[k++] = (cfg.BOX[2] - pz) / cfg.BOX[2];
  obs[k++] = v[i] / cfg.V_MAX[team];
  // two nearest opponents and two nearest teammates
  let o1 = -1, o2 = -1, m1 = -1, m2 = -1;
  let d1 = BIG, d2 = BIG, e1 = BIG, e2 = BIG;
  for (let j = 0; j < n; j++) {
    if (j === i || !alive[j]) continue;
    const dx = pos[3 * j] - px, dy = pos[3 * j + 1] - py, dz = pos[3 * j + 2] - pz;
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
    if (j < nh !== iHunter) {
      if (d < d1) { d2 = d1; o2 = o1; d1 = d; o1 = j; }
      else if (d < d2) { d2 = d; o2 = j; }
    } else if (d < e1) { e2 = e1; m2 = m1; e1 = d; m1 = j; }
    else if (d < e2) { e2 = d; m2 = j; }
  }
  if (world.blind[team]) { m1 = -1; m2 = -1; }
  const put = (j, d, withVelocity) => {
    const close = j < 0 ? 0 : Math.min(Math.max(1 - d / cfg.SIGHT, 0), 1);
    const width = withVelocity ? 6 : 3;
    if (close > 0) {
      const dx = pos[3 * j] - px, dy = pos[3 * j + 1] - py, dz = pos[3 * j + 2] - pz;
      const s = close / Math.max(d, 1e-6);
      for (let a = 0; a < 3; a++) obs[k + a] = (dx * ax[3 * a] + dy * ax[3 * a + 1] + dz * ax[3 * a + 2]) * s;
      if (withVelocity) {
        const aj = axes(yaw[j], pitch[j], AXJ);
        const rx = v[j] * aj[0] - v[i] * ax[0];
        const ry = v[j] * aj[1] - v[i] * ax[1];
        const rz = v[j] * aj[2] - v[i] * ax[2];
        for (let a = 0; a < 3; a++) obs[k + 3 + a] = rx * ax[3 * a] + ry * ax[3 * a + 1] + rz * ax[3 * a + 2];
      }
    } else {
      for (let a = 0; a < width; a++) obs[k + a] = 0;
    }
    k += width;
  };
  put(o1, d1, true);
  put(o2, d2, true);
  put(m1, e1, false);
  put(m2, e2, false);
}

// The policy network: tanh layers, weights packed as (out, in) then bias.
function policy(cfg, theta, obs, scratch) {
  let h = obs;
  let i = 0;
  const L = cfg.LAYERS;
  for (let l = 0; l < L.length - 1; l++) {
    const a = L[l];
    const b = L[l + 1];
    const out = scratch[l];
    const biasAt = i + a * b;
    for (let j = 0; j < b; j++) {
      let s = theta[biasAt + j];
      const row = i + j * a;
      for (let q = 0; q < a; q++) s += theta[row + q] * h[q];
      out[j] = Math.tanh(s);
    }
    i = biasAt + b;
    h = out;
  }
  return h;
}

// Advances the whole tank by one DT. Returns [runner, hunter] index pairs for runners tagged on this step.
export function stepWorld(cfg, world) {
  const { pos, yaw, pitch, v, alive, n, act } = world;
  const nh = cfg.N_HUNTERS;
  const dt = cfg.DT;
  world.ppos.set(pos);
  // everyone senses and decides on the same snapshot of the world
  for (let i = 0; i < n; i++) {
    if (!alive[i]) continue;
    observe(cfg, world, i);
    const out = policy(cfg, world.theta[i < nh ? 0 : 1], world.obs, world.layers);
    act[3 * i] = out[0];
    act[3 * i + 1] = out[1];
    act[3 * i + 2] = out[2];
  }
  for (let i = 0; i < n; i++) {
    if (!alive[i]) continue;
    const team = i < nh ? 0 : 1;
    const throttle = act[3 * i + 2];
    let s = v[i] + (throttle > 0 ? cfg.ACCEL[team] : cfg.BRAKE[team]) * throttle * dt;
    s = Math.min(Math.max(s, 0), cfg.V_MAX[team]);
    yaw[i] += act[3 * i] * cfg.OMEGA_MAX[team] * dt;
    pitch[i] = Math.min(Math.max(pitch[i] + act[3 * i + 1] * cfg.OMEGA_MAX[team] * dt, -cfg.PITCH_MAX), cfg.PITCH_MAX);
    const ax = axes(yaw[i], pitch[i], AX);
    pos[3 * i] += s * ax[0] * dt;
    pos[3 * i + 1] += s * ax[1] * dt;
    pos[3 * i + 2] += s * ax[2] * dt;
    if (keepIn(cfg, world, i)) s *= cfg.BUMP_SLOWDOWN;
    v[i] = s;
  }
  const tagged = [];
  const c2 = cfg.CATCH_R * cfg.CATCH_R;
  for (let i = nh; i < n; i++) {
    if (!alive[i]) continue;
    for (let h = 0; h < nh; h++) {
      const dx = pos[3 * i] - pos[3 * h], dy = pos[3 * i + 1] - pos[3 * h + 1], dz = pos[3 * i + 2] - pos[3 * h + 2];
      if (dx * dx + dy * dy + dz * dz < c2) {
        alive[i] = 0;
        v[i] = 0;
        tagged.push([i, h]);
        break;
      }
    }
  }
  world.steps += 1;
  return tagged;
}

export function runnersLeft(cfg, world) {
  let k = 0;
  for (let i = cfg.N_HUNTERS; i < world.n; i++) k += world.alive[i];
  return k;
}

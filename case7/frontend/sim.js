// JavaScript port of the hunters-and-runners simulator in
// case7/scripts/tag_es.py. The browser uses it to replay the trained teams
// live. It has to match the Python step for step, so every constant comes
// from the `config` object the training run wrote into tag.json.

const BIG = 1e9;

// Small seedable random generator (mulberry32).
export function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Keeps agent i inside the walls and outside the obstacles. Returns true if it touched anything.
function pushOut(cfg, world, i) {
  let x = world.x[i];
  let y = world.y[i];
  let touched = false;
  for (const o of world.obstacles) {
    const r = o.r + cfg.AGENT_R;
    const dx = x - o.x;
    const dy = y - o.y;
    const dist = Math.sqrt(dx * dx + dy * dy + 1e-12);
    if (dist < r) {
      x = o.x + (dx / dist) * r;
      y = o.y + (dy / dist) * r;
      touched = true;
    }
  }
  const cx = Math.min(Math.max(x, cfg.AGENT_R), cfg.ARENA_W - cfg.AGENT_R);
  const cy = Math.min(Math.max(y, cfg.AGENT_R), cfg.ARENA_H - cfg.AGENT_R);
  if (cx !== x || cy !== y) touched = true;
  world.x[i] = cx;
  world.y[i] = cy;
  return touched;
}

// A fresh arena: random obstacles, hunters bunched in the middle, runners around them.
// `hunter` and `runner` are the two networks' weights.
export function makeWorld(cfg, rng, hunter, runner) {
  const n = cfg.N_HUNTERS + cfg.N_RUNNERS;
  const m = cfg.OBSTACLE_R_MAX;
  const obstacles = Array.from({ length: cfg.N_OBSTACLES }, () => ({
    x: m + rng() * (cfg.ARENA_W - 2 * m),
    y: m + rng() * (cfg.ARENA_H - 2 * m),
    r: cfg.OBSTACLE_R_MIN + rng() * (cfg.OBSTACLE_R_MAX - cfg.OBSTACLE_R_MIN),
  }));
  const world = {
    n,
    obstacles,
    theta: [hunter, runner],
    x: new Float32Array(n),
    y: new Float32Array(n),
    heading: new Float32Array(n),
    v: new Float32Array(n),
    alive: new Uint8Array(n).fill(1),
    // previous step, for drawing in between
    px: new Float32Array(n),
    py: new Float32Array(n),
    pheading: new Float32Array(n),
    steps: 0,
    obs: new Float32Array(cfg.LAYERS[0]),
    layers: cfg.LAYERS.slice(1).map((k) => new Float32Array(k)),
    act: new Float32Array(2 * n),
  };
  for (let i = 0; i < n; i++) {
    const hunterHere = i < cfg.N_HUNTERS;
    const r = hunterHere
      ? cfg.HUNTER_SPAWN_R * Math.sqrt(rng())
      : cfg.RUNNER_SPAWN_MIN + (cfg.RUNNER_SPAWN_MAX - cfg.RUNNER_SPAWN_MIN) * rng();
    const a = 2 * Math.PI * rng();
    world.x[i] = cfg.ARENA_W / 2 + r * Math.cos(a);
    world.y[i] = cfg.ARENA_H / 2 + r * Math.sin(a);
    pushOut(cfg, world, i);
    world.heading[i] = 2 * Math.PI * rng();
    world.px[i] = world.x[i];
    world.py[i] = world.y[i];
    world.pheading[i] = world.heading[i];
  }
  return world;
}

// Distance along one ray to the nearest wall or obstacle, capped at RAY_RANGE.
export function castRay(cfg, world, ox, oy, ang) {
  const ux = Math.cos(ang);
  const uy = Math.sin(ang);
  const tx = ux > 1e-9 ? (cfg.ARENA_W - ox) / ux : ux < -1e-9 ? -ox / ux : BIG;
  const ty = uy > 1e-9 ? (cfg.ARENA_H - oy) / uy : uy < -1e-9 ? -oy / uy : BIG;
  let best = Math.min(tx, ty);
  for (const o of world.obstacles) {
    const dx = o.x - ox;
    const dy = o.y - oy;
    const t = dx * ux + dy * uy;
    const d2 = dx * dx + dy * dy - t * t;
    if (d2 < o.r * o.r && t > 0) {
      const hit = Math.max(t - Math.sqrt(Math.max(o.r * o.r - d2, 0)), 0);
      if (hit < best) best = hit;
    }
  }
  return Math.min(Math.max(best, 0), cfg.RAY_RANGE);
}

// Fills world.obs with what agent i senses (see observe() in tag_es.py for the layout).
function observe(cfg, world, i) {
  const { x, y, heading, v, alive, obs, n } = world;
  const nh = cfg.N_HUNTERS;
  const iHunter = i < nh;
  const ch = Math.cos(heading[i]);
  const sh = Math.sin(heading[i]);
  const nRays = cfg.RAY_ANGLES_DEG.length;
  for (let r = 0; r < nRays; r++) {
    obs[r] = castRay(cfg, world, x[i], y[i], heading[i] + (cfg.RAY_ANGLES_DEG[r] * Math.PI) / 180) / cfg.RAY_RANGE;
  }
  obs[nRays] = v[i] / cfg.V_MAX[iHunter ? 0 : 1];
  // two nearest opponents and the nearest teammate
  let o1 = -1, o2 = -1, m1 = -1;
  let d1 = BIG, d2 = BIG, dm = BIG;
  for (let j = 0; j < n; j++) {
    if (j === i || !alive[j]) continue;
    const dx = x[j] - x[i];
    const dy = y[j] - y[i];
    const d = Math.sqrt(dx * dx + dy * dy + 1e-12);
    if (j < nh !== iHunter) {
      if (d < d1) { d2 = d1; o2 = o1; d1 = d; o1 = j; }
      else if (d < d2) { d2 = d; o2 = j; }
    } else if (d < dm) { dm = d; m1 = j; }
  }
  const vix = v[i] * ch;
  const viy = v[i] * sh;
  let k = nRays + 1;
  const put = (j, d, withVelocity) => {
    const close = j < 0 ? 0 : Math.min(Math.max(1 - d / cfg.SIGHT, 0), 1);
    if (close > 0) {
      const dx = x[j] - x[i];
      const dy = y[j] - y[i];
      obs[k] = ((dx * ch + dy * sh) / Math.max(d, 1e-6)) * close;
      obs[k + 1] = ((-dx * sh + dy * ch) / Math.max(d, 1e-6)) * close;
      if (withVelocity) {
        const rx = v[j] * Math.cos(heading[j]) - vix;
        const ry = v[j] * Math.sin(heading[j]) - viy;
        obs[k + 2] = rx * ch + ry * sh;
        obs[k + 3] = -rx * sh + ry * ch;
      }
    } else {
      obs[k] = 0;
      obs[k + 1] = 0;
      if (withVelocity) { obs[k + 2] = 0; obs[k + 3] = 0; }
    }
    k += withVelocity ? 4 : 2;
  };
  put(o1, d1, true);
  put(o2, d2, true);
  put(m1, dm, false);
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

// Advances the whole arena by one DT. Returns the indices of runners tagged on this step.
export function stepWorld(cfg, world) {
  const { x, y, heading, v, alive, n, act } = world;
  const nh = cfg.N_HUNTERS;
  const dt = cfg.DT;
  // everyone senses and decides on the same snapshot of the world
  for (let i = 0; i < n; i++) {
    world.px[i] = x[i];
    world.py[i] = y[i];
    world.pheading[i] = heading[i];
    if (!alive[i]) continue;
    observe(cfg, world, i);
    const out = policy(cfg, world.theta[i < nh ? 0 : 1], world.obs, world.layers);
    act[2 * i] = out[0];
    act[2 * i + 1] = out[1];
  }
  for (let i = 0; i < n; i++) {
    if (!alive[i]) continue;
    const team = i < nh ? 0 : 1;
    const throttle = act[2 * i + 1];
    let s = v[i] + (throttle > 0 ? cfg.ACCEL[team] : cfg.BRAKE[team]) * throttle * dt;
    s = Math.min(Math.max(s, 0), cfg.V_MAX[team]);
    heading[i] += act[2 * i] * cfg.OMEGA_MAX[team] * dt;
    x[i] += s * Math.cos(heading[i]) * dt;
    y[i] += s * Math.sin(heading[i]) * dt;
    if (pushOut(cfg, world, i)) s *= cfg.BUMP_SLOWDOWN;
    v[i] = s;
  }
  const tagged = [];
  const c2 = cfg.CATCH_R * cfg.CATCH_R;
  for (let i = nh; i < n; i++) {
    if (!alive[i]) continue;
    for (let h = 0; h < nh; h++) {
      const dx = x[i] - x[h];
      const dy = y[i] - y[h];
      if (dx * dx + dy * dy < c2) {
        alive[i] = 0;
        v[i] = 0;
        tagged.push(i);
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

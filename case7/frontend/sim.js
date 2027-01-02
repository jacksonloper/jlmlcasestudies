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
// `hunter` and `runner` are the two teams' networks. Each is either a plain
// array of weights (the local-sensing network of tag_es.py) or
// { kind: 'omni', dims, w } (the all-seeing attention network of tag_omni_es.py),
// or hand-written: { kind: 'fish', rules } for runners and { kind: 'chase', rules }
// for hunters (shoal_es.py).
// `options.blind[team]` hides teammates from that team; only the analysis uses it.
export function makeWorld(cfg, rng, hunter, runner, options = {}) {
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
    blind: options.blind || [false, false],
    x: new Float32Array(n),
    y: new Float32Array(n),
    heading: new Float32Array(n),
    v: new Float32Array(n),
    // only used with thruster physics (cfg.THRUST, from thrust_es.py): velocity and spin
    vx: new Float32Array(n),
    vy: new Float32Array(n),
    omega: new Float32Array(n),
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
  put(world.blind[iHunter ? 0 : 1] ? -1 : m1, dm, false);
}

// ---- the all-seeing attention network (tag_omni_es.py) ----------------------

const omniScratch = new Map();
function scratchFor(dims, maxTokens) {
  const key = `${dims.D},${dims.HEADS},${dims.HIDDEN},${dims.SELF},${maxTokens}`;
  if (!omniScratch.has(key)) {
    omniScratch.set(key, {
      me: new Float64Array(dims.SELF),
      token: new Float64Array(dims.TOKEN),
      e: new Float64Array(maxTokens * dims.D),
      score: new Float64Array(maxTokens),
      pooled: new Float64Array(dims.HEADS * dims.D + dims.SELF),
      hidden: new Float64Array(dims.HIDDEN),
      out: new Float64Array(2),
    });
  }
  return omniScratch.get(key);
}

// Steering and throttle for bot i when its team uses the attention network.
function omniPolicy(cfg, world, i, net) {
  const { x, y, heading, v, alive, n } = world;
  const { dims, w } = net;
  const { D, HEADS, HIDDEN, SELF, TOKEN } = dims;
  const nh = cfg.N_HUNTERS;
  const iHunter = i < nh;
  const sc = scratchFor(dims, n + world.obstacles.length);
  const ch = Math.cos(heading[i]);
  const sh = Math.sin(heading[i]);
  const drift = Boolean(cfg.THRUST);
  const vix = drift ? world.vx[i] : v[i] * ch;
  const viy = drift ? world.vy[i] : v[i] * sh;
  // the bot's own features
  const nRays = cfg.RAY_ANGLES_DEG.length;
  for (let r = 0; r < nRays; r++) {
    sc.me[r] = castRay(cfg, world, x[i], y[i], heading[i] + (cfg.RAY_ANGLES_DEG[r] * Math.PI) / 180) / cfg.RAY_RANGE;
  }
  sc.me[nRays] = v[i] / cfg.V_MAX[iHunter ? 0 : 1];
  sc.me[nRays + 1] = (2 * x[i]) / cfg.ARENA_W - 1;
  sc.me[nRays + 2] = (2 * y[i]) / cfg.ARENA_H - 1;
  sc.me[nRays + 3] = ch;
  sc.me[nRays + 4] = sh;
  // weight offsets, in the order of SHAPES in tag_omni_es.py
  const embedB = D * TOKEN;
  const queryW = embedB + D;
  const queryB = queryW + HEADS * D * SELF;
  const hiddenW = queryB + HEADS * D;
  const width = HEADS * D + SELF;
  const hiddenB = hiddenW + HIDDEN * width;
  const outW = hiddenB + HIDDEN;
  const outB = outW + 2 * HIDDEN;
  // every other live bot and every obstacle becomes one vector
  let m = 0;
  const add = (dx, dy, rvx, rvy, mate, opp, obstacle, radius) => {
    const t = sc.token;
    t[0] = dx * ch + dy * sh;
    t[1] = -dx * sh + dy * ch;
    t[2] = rvx * ch + rvy * sh;
    t[3] = -rvx * sh + rvy * ch;
    t[4] = mate; t[5] = opp; t[6] = obstacle; t[7] = radius;
    for (let d = 0; d < D; d++) {
      let a = w[embedB + d];
      for (let k = 0; k < TOKEN; k++) a += w[d * TOKEN + k] * t[k];
      sc.e[m * D + d] = Math.tanh(a);
    }
    m++;
  };
  for (let j = 0; j < n; j++) {
    if (j === i || !alive[j]) continue;
    const mate = j < nh === iHunter;
    if (mate && world.blind[iHunter ? 0 : 1]) continue;
    const vjx = drift ? world.vx[j] : v[j] * Math.cos(heading[j]);
    const vjy = drift ? world.vy[j] : v[j] * Math.sin(heading[j]);
    add(x[j] - x[i], y[j] - y[i], vjx - vix, vjy - viy, mate ? 1 : 0, mate ? 0 : 1, 0, 0);
  }
  for (const o of world.obstacles) add(o.x - x[i], o.y - y[i], -vix, -viy, 0, 0, 1, o.r * dims.RADIUS_SCALE);
  // each head attends over those vectors with a query built from the bot's own features
  const norm = 1 / Math.sqrt(D);
  for (let h = 0; h < HEADS; h++) {
    let top = -Infinity;
    for (let j = 0; j < m; j++) sc.score[j] = 0;
    for (let d = 0; d < D; d++) {
      const row = h * D + d;
      let q = w[queryB + row];
      for (let k = 0; k < SELF; k++) q += w[queryW + row * SELF + k] * sc.me[k];
      for (let j = 0; j < m; j++) sc.score[j] += q * sc.e[j * D + d];
    }
    for (let j = 0; j < m; j++) { sc.score[j] *= norm; if (sc.score[j] > top) top = sc.score[j]; }
    let total = 0;
    for (let j = 0; j < m; j++) { sc.score[j] = Math.exp(sc.score[j] - top); total += sc.score[j]; }
    for (let d = 0; d < D; d++) {
      let a = 0;
      for (let j = 0; j < m; j++) a += sc.score[j] * sc.e[j * D + d];
      sc.pooled[h * D + d] = a / total;
    }
  }
  for (let k = 0; k < SELF; k++) sc.pooled[HEADS * D + k] = sc.me[k];
  for (let u = 0; u < HIDDEN; u++) {
    let a = w[hiddenB + u];
    for (let k = 0; k < width; k++) a += w[hiddenW + u * width + k] * sc.pooled[k];
    sc.hidden[u] = Math.tanh(a);
  }
  for (let o = 0; o < 2; o++) {
    let a = w[outB + o];
    for (let u = 0; u < HIDDEN; u++) a += w[outW + o * HIDDEN + u] * sc.hidden[u];
    sc.out[o] = Math.tanh(a);
  }
  return sc.out;
}

// The policy network: tanh layers, weights packed as (out, in) then bias.
// ---- hand-written behaviour (shoal_es.py) -----------------------------------

const handOut = new Float64Array(2);
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp1 = (a) => Math.min(Math.max(a, -1), 1);

// A schooling fish: see fish_actions in shoal_es.py for the rules.
function fishPolicy(cfg, world, i, F) {
  const { x, y, heading, v, alive, n } = world;
  const nh = cfg.N_HUNTERS;
  const fx = Math.cos(heading[i]);
  const fy = Math.sin(heading[i]);
  let count = 0, sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0;
  for (let j = nh; j < n; j++) {
    if (j === i || !alive[j]) continue;
    const dx = x[j] - x[i];
    const dy = y[j] - y[i];
    const d = Math.sqrt(dx * dx + dy * dy);
    if (d < F.NEIGHBOUR_R) {
      count++;
      sx += x[j]; sy += y[j];
      ax += Math.cos(heading[j]); ay += Math.sin(heading[j]);
    }
    if (d < F.CROWD_R) {
      const push = (1 - d / F.CROWD_R) / Math.max(d, 1e-6);
      cx -= dx * push; cy -= dy * push;
    }
  }
  let tx = 0, ty = 0;
  if (count) {
    tx = (sx / count - x[i]) / F.NEIGHBOUR_R; ty = (sy / count - y[i]) / F.NEIGHBOUR_R;
    ax /= count; ay /= count;
  }
  let flx = 0, fly = 0, dgx = 0, dgy = 0, fear = 0;
  for (let h = 0; h < nh; h++) {
    const dx = x[i] - x[h];
    const dy = y[i] - y[h];
    const d = Math.sqrt(dx * dx + dy * dy);
    const f = Math.max(0, 1 - d / F.FEAR_R);
    flx += (dx / Math.max(d, 1e-6)) * f; fly += (dy / Math.max(d, 1e-6)) * f;
    if (f > fear) fear = f;
    const hx = Math.cos(heading[h]);
    const hy = Math.sin(heading[h]);
    const side = hx * dy - hy * dx >= 0 ? 1 : -1;
    const g = Math.max(0, 1 - d / F.DODGE_R) * side;
    dgx += -hy * g; dgy += hx * g;
  }
  const a = F.AVOID_R;
  const wallX = Math.max(0, 1 - x[i] / a) - Math.max(0, 1 - (cfg.ARENA_W - x[i]) / a);
  const wallY = Math.max(0, 1 - y[i] / a) - Math.max(0, 1 - (cfg.ARENA_H - y[i]) / a);
  let rx = 0, ry = 0;
  for (const o of world.obstacles) {
    const dx = x[i] - o.x;
    const dy = y[i] - o.y;
    const d = Math.sqrt(dx * dx + dy * dy);
    const k = Math.max(0, 1 - Math.max(0, d - o.r) / a) / Math.max(d, 1e-6);
    rx += dx * k; ry += dy * k;
  }
  let wx = F.W_FORWARD * fx + F.W_TOGETHER * tx + F.W_ALIGN * ax + F.W_CROWD * cx + F.W_FLEE * flx + F.W_DODGE * dgx + F.W_AVOID * (wallX + rx);
  let wy = F.W_FORWARD * fy + F.W_TOGETHER * ty + F.W_ALIGN * ay + F.W_CROWD * cy + F.W_FLEE * fly + F.W_DODGE * dgy + F.W_AVOID * (wallY + ry);
  // close to a wall, slide along it instead of pushing into it
  wx = wx * (wx < 0 ? Math.min(Math.max(x[i] / a, 0), 1) : Math.min(Math.max((cfg.ARENA_W - x[i]) / a, 0), 1)) + F.W_AVOID * wallX;
  wy = wy * (wy < 0 ? Math.min(Math.max(y[i] / a, 0), 1) : Math.min(Math.max((cfg.ARENA_H - y[i]) / a, 0), 1)) + F.W_AVOID * wallY;
  handOut[0] = clamp1(F.TURN_GAIN * wrapAngle(Math.atan2(wy, wx) - heading[i]));
  const target = cfg.V_MAX[1] * (F.CRUISE + (1 - F.CRUISE) * Math.min(1, F.FEAR_GAIN * fear));
  handOut[1] = clamp1(F.SPEED_GAIN * (target - v[i]));
  return handOut;
}

// The yardstick hunter: turn towards the nearest live fish, full throttle.
function chasePolicy(cfg, world, i, rules) {
  const { x, y, heading, alive, n } = world;
  let best = -1, bd = Infinity;
  for (let j = cfg.N_HUNTERS; j < n; j++) {
    if (!alive[j]) continue;
    const d = Math.hypot(x[j] - x[i], y[j] - y[i]);
    if (d < bd) { bd = d; best = j; }
  }
  // with no fish left, the Python version aims at the first fish's last position
  if (best < 0) best = cfg.N_HUNTERS;
  handOut[0] = clamp1(rules.TURN_GAIN * wrapAngle(Math.atan2(y[best] - y[i], x[best] - x[i]) - heading[i]));
  handOut[1] = 1;
  return handOut;
}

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
  const { x, y, heading, alive, n, act } = world;
  const nh = cfg.N_HUNTERS;
  // everyone senses and decides on the same snapshot of the world
  for (let i = 0; i < n; i++) {
    world.px[i] = x[i];
    world.py[i] = y[i];
    world.pheading[i] = heading[i];
    if (!alive[i]) continue;
    const net = world.theta[i < nh ? 0 : 1];
    let out;
    if (net.kind === 'omni') {
      out = omniPolicy(cfg, world, i, net);
    } else if (net.kind === 'fish') {
      out = fishPolicy(cfg, world, i, net.rules);
    } else if (net.kind === 'chase') {
      out = chasePolicy(cfg, world, i, net.rules);
    } else {
      observe(cfg, world, i);
      out = policy(cfg, net, world.obs, world.layers);
    }
    act[2 * i] = out[0];
    act[2 * i + 1] = out[1];
    if (cfg.THRUST) {
      // turn the decision into (left, right) thrusters in [0, 1]
      if (net.kind === 'omni') {
        act[2 * i] = (out[0] + 1) / 2;
        act[2 * i + 1] = (out[1] + 1) / 2;
      } else {
        const power = Math.min(Math.max(out[1], 0), 1);
        act[2 * i] = Math.min(Math.max(power - out[0], 0), 1);
        act[2 * i + 1] = Math.min(Math.max(power + out[0], 0), 1);
      }
    }
  }
  if (cfg.THRUST) thrustPhysics(cfg, world);
  else oldPhysics(cfg, world);
  return applyTags(cfg, world);
}

// Thruster physics (thrust_es.py): two thrusters, drag on motion and spin, and hunters that pull on each other.
function thrustPhysics(cfg, world) {
  const { x, y, heading, v, vx, vy, omega, alive, n, act, px, py } = world;
  const T = cfg.THRUST;
  const nh = cfg.N_HUNTERS;
  const dt = cfg.DT;
  const soft = T.GRAVITY_SOFTEN * T.GRAVITY_SOFTEN;
  for (let i = 0; i < n; i++) {
    if (!alive[i]) continue;
    const team = i < nh ? 0 : 1;
    const left = act[2 * i];
    const right = act[2 * i + 1];
    let ax = (T.PUSH[team] * (left + right)) / 2 * Math.cos(heading[i]) - T.DRAG * vx[i];
    let ay = (T.PUSH[team] * (left + right)) / 2 * Math.sin(heading[i]) - T.DRAG * vy[i];
    if (i < nh) {
      for (let j = 0; j < nh; j++) {
        if (j === i) continue;
        const dx = px[j] - px[i];
        const dy = py[j] - py[i];
        const k = T.GRAVITY / (dx * dx + dy * dy + soft) ** 1.5;
        ax += dx * k;
        ay += dy * k;
      }
    }
    vx[i] += ax * dt;
    vy[i] += ay * dt;
    omega[i] += (T.TWIST[team] * (right - left) - T.SPIN_DRAG * omega[i]) * dt;
    heading[i] += omega[i] * dt;
    x[i] += vx[i] * dt;
    y[i] += vy[i] * dt;
    if (pushOut(cfg, world, i)) { vx[i] *= cfg.BUMP_SLOWDOWN; vy[i] *= cfg.BUMP_SLOWDOWN; }
    v[i] = Math.hypot(vx[i], vy[i]);
  }
}

function oldPhysics(cfg, world) {
  const { x, y, heading, v, alive, n, act } = world;
  const nh = cfg.N_HUNTERS;
  const dt = cfg.DT;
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
}

function applyTags(cfg, world) {
  const { x, y, v, alive, n } = world;
  const nh = cfg.N_HUNTERS;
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

// JavaScript port of the racing simulator in case6/scripts/racer_es.py.
//
// The browser uses this to replay the trained policies live. It has to match
// the Python step for step, so every constant comes from the `config` object
// that the training run wrote into racers.json.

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
  rng.normal = () => {
    const u = Math.max(rng(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  };
  return rng;
}

export function sampleTrack(cfg, rng) {
  const amp = cfg.AMP_MAX.map((a) => a * rng());
  const phase = cfg.HARMONICS.map(() => 2 * Math.PI * rng());
  return { amp, phase };
}

function centerPoint(cfg, track, t) {
  let s = 0;
  for (let i = 0; i < cfg.HARMONICS.length; i++) {
    s += track.amp[i] * Math.cos(cfg.HARMONICS[i] * t + track.phase[i]);
  }
  const r = cfg.R0 * (1 + s);
  return [cfg.SX * r * Math.cos(t), r * Math.sin(t)];
}

// Builds the centreline polyline and the grid of distances to it.
export function buildTrack(cfg, track) {
  const M = cfg.N_CENTER;
  const cx = new Float32Array(M);
  const cy = new Float32Array(M);
  for (let i = 0; i < M; i++) {
    const p = centerPoint(cfg, track, (2 * Math.PI * i) / M);
    cx[i] = p[0];
    cy[i] = p[1];
  }
  const { GRID_NX: nx, GRID_NY: ny, GRID_H: h, GRID_X0: x0, GRID_Y0: y0 } = cfg;
  const grid = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) {
    const py = y0 + h * j;
    for (let i = 0; i < nx; i++) {
      const px = x0 + h * i;
      let best = Infinity;
      for (let k = 0; k < M; k++) {
        const k2 = k + 1 === M ? 0 : k + 1;
        const abx = cx[k2] - cx[k];
        const aby = cy[k2] - cy[k];
        const apx = px - cx[k];
        const apy = py - cy[k];
        let u = (apx * abx + apy * aby) / (abx * abx + aby * aby);
        u = u < 0 ? 0 : u > 1 ? 1 : u;
        const dx = apx - u * abx;
        const dy = apy - u * aby;
        const d2 = dx * dx + dy * dy;
        if (d2 < best) best = d2;
      }
      grid[j * nx + i] = Math.sqrt(best);
    }
  }
  return { params: track, cx, cy, grid };
}

// Bilinear lookup of the distance to the centreline.
export function distanceAt(cfg, grid, x, y) {
  const nx = cfg.GRID_NX;
  let gx = (x - cfg.GRID_X0) / cfg.GRID_H;
  let gy = (y - cfg.GRID_Y0) / cfg.GRID_H;
  gx = gx < 0 ? 0 : gx > nx - 1.001 ? nx - 1.001 : gx;
  gy = gy < 0 ? 0 : gy > cfg.GRID_NY - 1.001 ? cfg.GRID_NY - 1.001 : gy;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  const o = iy * nx + ix;
  return (
    (grid[o] * (1 - fx) + grid[o + 1] * fx) * (1 - fy) +
    (grid[o + nx] * (1 - fx) + grid[o + nx + 1] * fx) * fy
  );
}

// Fills `out` with the 7 lidar readings (each a fraction of RAY_RANGE).
export function lidar(cfg, grid, x, y, heading, out) {
  const n = cfg.RAY_ANGLES_DEG.length;
  const step = cfg.RAY_RANGE / cfg.RAY_SAMPLES;
  const f0 = cfg.HALF_WIDTH - distanceAt(cfg, grid, x, y);
  for (let r = 0; r < n; r++) {
    const ang = heading + (cfg.RAY_ANGLES_DEG[r] * Math.PI) / 180;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    let prev = f0;
    let dist = cfg.RAY_RANGE;
    for (let k = 1; k <= cfg.RAY_SAMPLES; k++) {
      const f = cfg.HALF_WIDTH - distanceAt(cfg, grid, x + c * step * k, y + s * step * k);
      if (f < 0) {
        let frac = prev / (prev - f + 1e-9);
        frac = frac < 0 ? 0 : frac > 1 ? 1 : frac;
        dist = (k - 1 + frac) * step;
        break;
      }
      prev = f;
    }
    out[r] = dist / cfg.RAY_RANGE;
  }
}

// The policy network: tanh layers, weights packed as (out, in) then bias.
export function policy(cfg, theta, obs, scratch) {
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
      for (let k = 0; k < a; k++) s += theta[row + k] * h[k];
      out[j] = Math.tanh(s);
    }
    i = biasAt + b;
    h = out;
  }
  return h;
}

export function makeScratch(cfg) {
  return {
    obs: new Float32Array(cfg.LAYERS[0]),
    layers: cfg.LAYERS.slice(1).map((n) => new Float32Array(n)),
  };
}

// start = { t0, lateral in [-1,1], headingJitter in [-1,1] }
export function makeBot(cfg, track, theta, start) {
  const eps = 1e-3;
  const p = centerPoint(cfg, track.params, start.t0);
  const q = centerPoint(cfg, track.params, start.t0 + eps);
  const len = Math.hypot(q[0] - p[0], q[1] - p[1]);
  const tx = (q[0] - p[0]) / len;
  const ty = (q[1] - p[1]) / len;
  const off = start.lateral * cfg.START_LATERAL * cfg.HALF_WIDTH;
  const x = p[0] - ty * off;
  const y = p[1] + tx * off;
  return {
    theta,
    x,
    y,
    px: x, // previous position and heading, for drawing between steps
    py: y,
    heading: Math.atan2(ty, tx) + start.headingJitter * cfg.START_HEADING,
    pheading: 0,
    v: 0,
    alive: true,
    progress: 0, // radians round the track
    steer: 0,
    throttle: 0,
    crashedAt: -1,
  };
}

// Advances one bot by one DT. Returns true if it crashed on this step.
export function stepBot(cfg, track, bot, scratch) {
  bot.px = bot.x;
  bot.py = bot.y;
  bot.pheading = bot.heading;
  if (!bot.alive) return false;
  const obs = scratch.obs;
  lidar(cfg, track.grid, bot.x, bot.y, bot.heading, obs);
  obs[obs.length - 1] = bot.v / cfg.V_MAX;
  const act = policy(cfg, bot.theta, obs, scratch.layers);
  const steer = act[0];
  const throttle = act[1];
  const dt = cfg.DT;
  let v = bot.v + (throttle > 0 ? cfg.ACCEL : cfg.BRAKE) * throttle * dt;
  v = v < 0 ? 0 : v > cfg.V_MAX ? cfg.V_MAX : v;
  const omega = steer * Math.min(cfg.OMEGA_MAX, cfg.A_LAT / Math.max(v, 1e-3));
  const heading = bot.heading + omega * dt;
  const x = bot.x + v * Math.cos(heading) * dt;
  const y = bot.y + v * Math.sin(heading) * dt;
  let d = Math.atan2(y, x / cfg.SX) - Math.atan2(bot.y, bot.x / cfg.SX);
  d = d - 2 * Math.PI * Math.floor((d + Math.PI) / (2 * Math.PI));
  bot.progress += d;
  bot.x = x;
  bot.y = y;
  bot.heading = heading;
  bot.steer = steer;
  bot.throttle = throttle;
  if (distanceAt(cfg, track.grid, x, y) < cfg.HALF_WIDTH) {
    bot.v = v;
    return false;
  }
  bot.v = 0;
  bot.alive = false;
  return true;
}

export function randomStart(rng) {
  return { t0: 2 * Math.PI * rng(), lateral: 2 * rng() - 1, headingJitter: 2 * rng() - 1 };
}

// One member of a generation's population: the mean policy plus Gaussian noise
// of that generation's search width.
export function perturb(theta, sigma, rng) {
  const out = new Float32Array(theta.length);
  for (let i = 0; i < theta.length; i++) out[i] = theta[i] + sigma * rng.normal();
  return out;
}

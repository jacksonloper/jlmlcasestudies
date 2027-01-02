"""
Case Study 6: bots that learn to race.

A pure-JAX racing simulator plus an evolution-strategies trainer. The same
simulator is re-implemented in JavaScript (case6/frontend/sim.js) so the
browser can replay the saved policies live on tracks they have never seen.
Every constant the two implementations must agree on lives in CONFIG and is
written into the output JSON; the frontend reads it from there.

World: a closed track around the origin. The centreline is
    c(t) = (SX * r(t) * cos t,  r(t) * sin t),   r(t) = R0 * (1 + sum_k a_k cos(k t + phi_k))
and a bot is on the track while its distance to the centreline is below
HALF_WIDTH. That distance is read (bilinearly) from a grid, which is also how
the lidar rays are cast.

Bot: position, heading, speed. Two actions in [-1, 1]: steer and throttle.
Turning is grip-limited (the faster you go, the wider you turn), so a bot has
to brake for corners. Leaving the track ends its run.

Policy: 8 inputs (7 lidar distances + speed) -> 16 tanh -> 16 tanh -> 2 tanh.

Learning: OpenAI-style evolution strategies. Each generation samples a
population of perturbed policies around a mean, scores each by how far round
the track it gets in 30 simulated seconds, and moves the mean towards the
better ones. No gradients through the simulator, no demonstrations.
"""

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

CONFIG = dict(
    # track
    R0=0.62,
    SX=1.6,
    HARMONICS=[2, 3, 4, 5],
    AMP_MAX=[0.16, 0.13, 0.09, 0.06],
    HALF_WIDTH=0.075,
    N_CENTER=160,
    # distance grid
    GRID_X0=-1.7,
    GRID_Y0=-1.054,
    GRID_H=0.017,
    GRID_NX=200,
    GRID_NY=124,
    # bot
    DT=0.05,
    V_MAX=1.2,
    ACCEL=1.0,
    BRAKE=2.0,
    A_LAT=1.3,
    OMEGA_MAX=5.0,
    # lidar
    RAY_ANGLES_DEG=[-90, -50, -22, 0, 22, 50, 90],
    RAY_RANGE=0.6,
    RAY_SAMPLES=12,
    # start-line jitter
    START_LATERAL=0.3,   # fraction of HALF_WIDTH
    START_HEADING=0.15,  # radians
    # episode
    EPISODE_STEPS=600,
    # policy
    LAYERS=[8, 16, 16, 2],
)

C = CONFIG
N_PARAMS = sum((a + 1) * b for a, b in zip(C["LAYERS"][:-1], C["LAYERS"][1:]))


# ---------------------------------------------------------------- track ----

def sample_track(key):
    """Random track parameters: (amplitudes, phases), one per harmonic."""
    k1, k2 = jax.random.split(key)
    amp = jax.random.uniform(k1, (len(C["HARMONICS"]),)) * jnp.array(C["AMP_MAX"])
    phase = jax.random.uniform(k2, (len(C["HARMONICS"]),)) * 2 * jnp.pi
    return amp, phase


def radius(track, t):
    amp, phase = track
    ks = jnp.array(C["HARMONICS"], dtype=jnp.float32)
    return C["R0"] * (1.0 + jnp.sum(amp * jnp.cos(ks * t[..., None] + phase), axis=-1))


def centerline(track, t):
    r = radius(track, t)
    return jnp.stack([C["SX"] * r * jnp.cos(t), r * jnp.sin(t)], axis=-1)


def distance_grid(track):
    """(NY, NX) grid of distances to the centreline polyline."""
    t = jnp.arange(C["N_CENTER"]) * (2 * jnp.pi / C["N_CENTER"])
    a = centerline(track, t)                      # (M, 2)
    b = jnp.roll(a, -1, axis=0)
    ab = b - a
    ab2 = jnp.sum(ab * ab, axis=-1)
    xs = C["GRID_X0"] + C["GRID_H"] * jnp.arange(C["GRID_NX"])
    ys = C["GRID_Y0"] + C["GRID_H"] * jnp.arange(C["GRID_NY"])

    def row(y):
        p = jnp.stack([xs, jnp.full_like(xs, y)], axis=-1)      # (NX, 2)
        ap = p[:, None, :] - a[None, :, :]                       # (NX, M, 2)
        u = jnp.clip(jnp.sum(ap * ab[None], axis=-1) / ab2[None], 0.0, 1.0)
        d = ap - u[..., None] * ab[None]
        return jnp.sqrt(jnp.min(jnp.sum(d * d, axis=-1), axis=-1))

    return jax.lax.map(row, ys)


def grid_lookup(grid, x, y):
    """Bilinear lookup; x, y may be any (matching) shape."""
    gx = jnp.clip((x - C["GRID_X0"]) / C["GRID_H"], 0.0, C["GRID_NX"] - 1.001)
    gy = jnp.clip((y - C["GRID_Y0"]) / C["GRID_H"], 0.0, C["GRID_NY"] - 1.001)
    ix = jnp.floor(gx).astype(jnp.int32)
    iy = jnp.floor(gy).astype(jnp.int32)
    fx = gx - ix
    fy = gy - iy
    g00 = grid[iy, ix]
    g01 = grid[iy, ix + 1]
    g10 = grid[iy + 1, ix]
    g11 = grid[iy + 1, ix + 1]
    return (g00 * (1 - fx) + g01 * fx) * (1 - fy) + (g10 * (1 - fx) + g11 * fx) * fy


# ------------------------------------------------------------------ bot ----

RAY_ANGLES = jnp.array(C["RAY_ANGLES_DEG"], dtype=jnp.float32) * (jnp.pi / 180.0)
RAY_STEP = C["RAY_RANGE"] / C["RAY_SAMPLES"]
RAY_DISTS = RAY_STEP * jnp.arange(1, C["RAY_SAMPLES"] + 1)


def lidar(grid, x, y, heading):
    """Distance to the track edge along each ray, as a fraction of RAY_RANGE."""
    ang = heading + RAY_ANGLES                                   # (R,)
    px = x + jnp.cos(ang)[:, None] * RAY_DISTS[None, :]          # (R, S)
    py = y + jnp.sin(ang)[:, None] * RAY_DISTS[None, :]
    # f > 0 inside the track, < 0 outside
    f = C["HALF_WIDTH"] - grid_lookup(grid, px, py)
    f0 = C["HALF_WIDTH"] - grid_lookup(grid, x, y)
    f_prev = jnp.concatenate([jnp.broadcast_to(f0, (f.shape[0], 1)), f[:, :-1]], axis=1)
    outside = f < 0
    first = jnp.argmax(outside, axis=1)                          # first sample outside
    any_out = jnp.any(outside, axis=1)
    fa = jnp.take_along_axis(f_prev, first[:, None], axis=1)[:, 0]
    fb = jnp.take_along_axis(f, first[:, None], axis=1)[:, 0]
    frac = jnp.clip(fa / (fa - fb + 1e-9), 0.0, 1.0)
    dist = (first + frac) * RAY_STEP
    return jnp.where(any_out, dist, C["RAY_RANGE"]) / C["RAY_RANGE"]


def policy(theta, obs):
    h = obs
    i = 0
    n = len(C["LAYERS"]) - 1
    for li, (a, b) in enumerate(zip(C["LAYERS"][:-1], C["LAYERS"][1:])):
        w = theta[i:i + a * b].reshape(b, a)
        i += a * b
        bias = theta[i:i + b]
        i += b
        h = jnp.tanh(w @ h + bias)
    return h


def init_theta(key):
    parts = []
    for a, b in zip(C["LAYERS"][:-1], C["LAYERS"][1:]):
        key, k = jax.random.split(key)
        parts.append((jax.random.normal(k, (a * b,)) / math.sqrt(a)))
        parts.append(jnp.zeros((b,)))
    return jnp.concatenate(parts)


def start_state(track, start):
    """start = (t0, lateral in [-1,1], heading jitter in [-1,1])."""
    t0, lat, hj = start
    eps = 1e-3
    p = centerline(track, t0)
    q = centerline(track, t0 + eps)
    tan = (q - p) / jnp.linalg.norm(q - p)
    nrm = jnp.array([-tan[1], tan[0]])
    p = p + nrm * lat * C["START_LATERAL"] * C["HALF_WIDTH"]
    heading = jnp.arctan2(tan[1], tan[0]) + hj * C["START_HEADING"]
    return dict(x=p[0], y=p[1], heading=heading, v=jnp.float32(0.0),
                alive=jnp.float32(1.0), progress=jnp.float32(0.0))


def track_angle(x, y):
    return jnp.arctan2(y, x / C["SX"])


def step(theta, grid, s):
    obs = jnp.concatenate([lidar(grid, s["x"], s["y"], s["heading"]), s["v"][None] / C["V_MAX"]])
    act = policy(theta, obs)
    steer, throttle = act[0], act[1]
    dt = C["DT"]
    v = s["v"] + jnp.where(throttle > 0, C["ACCEL"], C["BRAKE"]) * throttle * dt
    v = jnp.clip(v, 0.0, C["V_MAX"])
    omega = steer * jnp.minimum(C["OMEGA_MAX"], C["A_LAT"] / jnp.maximum(v, 1e-3))
    heading = s["heading"] + omega * dt
    x = s["x"] + v * jnp.cos(heading) * dt
    y = s["y"] + v * jnp.sin(heading) * dt
    d_ang = track_angle(x, y) - track_angle(s["x"], s["y"])
    d_ang = (d_ang + jnp.pi) % (2 * jnp.pi) - jnp.pi
    on_track = grid_lookup(grid, x, y) < C["HALF_WIDTH"]
    a = s["alive"]
    alive = a * on_track
    # a bot that has left the track stays where it crashed
    return dict(
        x=jnp.where(a > 0, x, s["x"]),
        y=jnp.where(a > 0, y, s["y"]),
        heading=jnp.where(a > 0, heading, s["heading"]),
        v=jnp.where(alive > 0, v, 0.0),
        alive=alive,
        progress=s["progress"] + a * d_ang,
    )


def rollout(theta, grid, track, start):
    """Run one episode. Returns (laps completed, survived?, mean speed while alive)."""
    s0 = start_state(track, start)

    def body(carry, _):
        s, vsum, n = carry
        s = step(theta, grid, s)
        return (s, vsum + s["v"] * s["alive"], n + s["alive"]), None

    (s, vsum, n), _ = jax.lax.scan(body, (s0, 0.0, 0.0), None, length=C["EPISODE_STEPS"])
    return s["progress"] / (2 * jnp.pi), s["alive"], vsum / jnp.maximum(n, 1.0)


def sample_episodes(key, n_tracks, starts_per_track):
    """Random (track, start) pairs plus the tracks' distance grids."""
    kt, ks = jax.random.split(key)
    tracks = jax.vmap(sample_track)(jax.random.split(kt, n_tracks))
    grids = jax.vmap(distance_grid)(tracks)
    u = jax.random.uniform(ks, (n_tracks, starts_per_track, 3))
    starts = (u[..., 0] * 2 * jnp.pi, u[..., 1] * 2 - 1, u[..., 2] * 2 - 1)
    return tracks, grids, starts


def evaluate(thetas, tracks, grids, starts):
    """thetas (P, D) x tracks (T) x starts (T, S) -> laps, alive, speed, each (P, T, S)."""
    per_start = jax.vmap(rollout, in_axes=(None, None, None, 0))
    per_track = jax.vmap(per_start, in_axes=(None, 0, 0, 0))
    per_theta = jax.vmap(per_track, in_axes=(0, None, None, None))
    return per_theta(thetas, grids, tracks, starts)


# ------------------------------------------------------------- training ----

def train(seed=0, generations=200, half_pop=256, n_tracks=8, starts_per_track=2,
          sigma_start=0.12, sigma_end=0.03, lr=0.03, lr_end=0.003,
          test_tracks=32, test_starts=2, n_snapshots=48, log=print):
    key = jax.random.PRNGKey(seed)
    key, k_init, k_test = jax.random.split(key, 3)
    mean = init_theta(k_init)
    # Step size decays (cosine) so the late generations settle instead of wandering.
    opt = optax.adam(optax.cosine_decay_schedule(lr, generations, alpha=lr_end / lr))
    opt_state = opt.init(mean)

    # Held-out test episodes: fixed for the whole run, never used for training.
    test_tr, test_gr, test_st = sample_episodes(k_test, test_tracks, test_starts)

    @jax.jit
    def test_fn(mean):
        laps, alive, speed = evaluate(mean[None], test_tr, test_gr, test_st)
        return laps.mean(), 1.0 - alive.mean(), speed.mean()

    @jax.jit
    def generation(mean, opt_state, key, sigma):
        k_ep, k_noise = jax.random.split(key)
        tracks, grids, starts = sample_episodes(k_ep, n_tracks, starts_per_track)
        eps = jax.random.normal(k_noise, (half_pop, N_PARAMS))
        eps = jnp.concatenate([eps, -eps])                       # antithetic pairs
        laps, alive, _ = evaluate(mean[None] + sigma * eps, tracks, grids, starts)
        fit = laps.mean(axis=(1, 2))                             # (P,)
        ranks = jnp.argsort(jnp.argsort(fit)).astype(jnp.float32)
        shaped = ranks / (fit.shape[0] - 1) - 0.5
        grad = -(shaped @ eps) / (fit.shape[0] * sigma)          # ascend fitness
        updates, opt_state = opt.update(grad, opt_state)
        mean = optax.apply_updates(mean, updates)
        return mean, opt_state, fit.mean(), fit.max(), 1.0 - alive.mean()

    # Which generations to keep policies for: dense early, sparser later.
    snap_gens = sorted(set(
        [0] + [int(round(g)) for g in np.geomspace(1, generations, n_snapshots - 1)]))

    history = []
    snapshots = []
    t0 = time.time()

    def record(gen, mean, sigma, pop_mean=None, pop_best=None, pop_crash=None):
        tl, tc, tv = (float(v) for v in test_fn(mean))
        row = dict(generation=gen, sigma=float(sigma), test_laps=tl, test_crash_rate=tc,
                   test_speed=tv, pop_mean_laps=pop_mean, pop_best_laps=pop_best,
                   pop_crash_rate=pop_crash, seconds=time.time() - t0)
        history.append(row)
        if gen in snap_gens:
            snapshots.append(dict(generation=gen, sigma=float(sigma), test_laps=tl,
                                  test_crash_rate=tc, test_speed=tv,
                                  theta=[round(float(v), 5) for v in np.asarray(mean)]))
        if gen % 10 == 0 or gen == generations:
            log(f"gen {gen:4d}  test laps {tl:6.3f}  crash {tc:5.2f}  speed {tv:5.3f}"
                f"  pop mean {pop_mean if pop_mean is None else round(pop_mean, 3)}"
                f"  [{time.time() - t0:6.1f}s]")

    def sigma_at(g):
        return sigma_start * (sigma_end / sigma_start) ** (g / max(generations - 1, 1))

    # Generation 0 is the untrained, randomly initialised policy.
    record(0, mean, sigma_at(0))
    for g in range(generations):
        key, k = jax.random.split(key)
        sigma = sigma_at(g)
        mean, opt_state, pm, pb, pc = generation(mean, opt_state, k, sigma)
        # The mean after g+1 updates, reported with the search width that
        # would be used to sample the next population around it.
        record(g + 1, mean, sigma_at(g + 1), float(pm), float(pb), float(pc))

    return dict(
        config=CONFIG,
        training=dict(seed=seed, generations=generations, population=2 * half_pop,
                      tracks_per_generation=n_tracks, starts_per_track=starts_per_track,
                      sigma_start=sigma_start, sigma_end=sigma_end, learning_rate=lr, learning_rate_end=lr_end,
                      test_tracks=test_tracks, test_starts=test_starts,
                      n_params=N_PARAMS, seconds=time.time() - t0),
        history=history,
        snapshots=snapshots,
    )


if __name__ == "__main__":
    # Tiny CPU smoke test; the real run happens on Modal (modal_train.py).
    out = train(generations=20, half_pop=16, n_tracks=2, test_tracks=4, n_snapshots=6)
    print(len(out["snapshots"]), "snapshots,", N_PARAMS, "params")

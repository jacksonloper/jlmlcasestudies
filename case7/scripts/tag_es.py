"""
Case Study 7: hunters and runners.

Two teams learn against each other in a walled arena with round obstacles.
Hunters try to tag runners; a tagged runner is out for the rest of the round.
Every hunter runs the same network and every runner runs the same (other)
network, so there are exactly two sets of weights being learned.

The simulator here is pure JAX. It is re-implemented in JavaScript
(case7/frontend/sim.js) so the browser can replay saved policies live. Every
constant the two must agree on is in CONFIG, which is written to the output
JSON for the frontend to read.

Learning: evolution strategies on both sides at once. Each generation the
hunters' network is perturbed and scored against the runners, and the
runners' network is perturbed and scored against the hunters. Half of each
side's rounds are played against the opponent as it is now and half against
an opponent saved from an earlier generation, which stops either side from
forgetting how to beat old tricks. The score is zero-sum: the fraction of
runner-time survived (runners want it high, hunters low).
"""

import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

CONFIG = dict(
    # arena
    ARENA_W=3.2,
    ARENA_H=1.8,
    N_OBSTACLES=6,
    OBSTACLE_R_MIN=0.08,
    OBSTACLE_R_MAX=0.2,
    # teams
    N_HUNTERS=4,
    N_RUNNERS=16,
    AGENT_R=0.02,
    CATCH_R=0.05,
    # motion: [hunter, runner]
    V_MAX=[1.0, 0.8],
    OMEGA_MAX=[3.5, 7.0],
    ACCEL=[1.5, 2.5],
    BRAKE=[3.0, 3.0],
    BUMP_SLOWDOWN=0.7,
    DT=0.05,
    EPISODE_STEPS=400,
    # senses
    RAY_ANGLES_DEG=[0, 30, -30, 70, -70, 120, -120, 180],
    RAY_RANGE=0.5,
    SIGHT=1.0,
    # spawn
    HUNTER_SPAWN_R=0.25,
    RUNNER_SPAWN_MIN=0.5,
    RUNNER_SPAWN_MAX=1.6,
    # policy: 8 rays + speed + 2 nearest opponents (4 each) + nearest teammate (2)
    LAYERS=[19, 24, 24, 2],
)

# Another experiment in the same arena can change a few of these before this module
# is imported (shoal_es.py uses it for bigger teams). Empty for the original experiments.
CONFIG.update(json.loads(os.environ.get("CASE7_CONFIG", "{}")))

C = CONFIG
NH = C["N_HUNTERS"]
NR = C["N_RUNNERS"]
N = NH + NR
N_PARAMS = sum((a + 1) * b for a, b in zip(C["LAYERS"][:-1], C["LAYERS"][1:]))
IS_HUNTER = jnp.arange(N) < NH
TEAM = jnp.where(IS_HUNTER, 0, 1)
V_MAX = jnp.array(C["V_MAX"])[TEAM]
OMEGA_MAX = jnp.array(C["OMEGA_MAX"])[TEAM]
ACCEL = jnp.array(C["ACCEL"])[TEAM]
BRAKE = jnp.array(C["BRAKE"])[TEAM]
RAY_ANGLES = jnp.array(C["RAY_ANGLES_DEG"], dtype=jnp.float32) * (jnp.pi / 180.0)
BIG = 1e9


# ---------------------------------------------------------------- arena ----

def push_out(pos, obstacles):
    """Keep agents inside the walls and outside the obstacles. Returns (pos, touched)."""
    touched = jnp.zeros(pos.shape[0], dtype=bool)
    for k in range(C["N_OBSTACLES"]):
        c = obstacles[k, :2]
        r = obstacles[k, 2] + C["AGENT_R"]
        d = pos - c
        dist = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-12)
        inside = dist < r
        pos = jnp.where(inside[:, None], c + d / dist[:, None] * r, pos)
        touched = touched | inside
    lo = C["AGENT_R"]
    hi = jnp.array([C["ARENA_W"] - C["AGENT_R"], C["ARENA_H"] - C["AGENT_R"]])
    clipped = jnp.clip(pos, lo, hi)
    touched = touched | jnp.any(clipped != pos, axis=-1)
    return clipped, touched


def sample_episode(key):
    ko, kr, kh, kr1, kr2, ka = jax.random.split(key, 6)
    W, H = C["ARENA_W"], C["ARENA_H"]
    m = C["OBSTACLE_R_MAX"]
    oxy = jax.random.uniform(ko, (C["N_OBSTACLES"], 2)) * jnp.array([W - 2 * m, H - 2 * m]) + m
    orad = C["OBSTACLE_R_MIN"] + jax.random.uniform(kr, (C["N_OBSTACLES"], 1)) * (C["OBSTACLE_R_MAX"] - C["OBSTACLE_R_MIN"])
    obstacles = jnp.concatenate([oxy, orad], axis=1)
    centre = jnp.array([W / 2, H / 2])
    # hunters start bunched in the middle, runners scattered around them
    uh = jax.random.uniform(kh, (NH, 2))
    rh = C["HUNTER_SPAWN_R"] * jnp.sqrt(uh[:, 0])
    ah = 2 * jnp.pi * uh[:, 1]
    ur = jax.random.uniform(kr1, (NR, 2))
    rr = C["RUNNER_SPAWN_MIN"] + (C["RUNNER_SPAWN_MAX"] - C["RUNNER_SPAWN_MIN"]) * ur[:, 0]
    ar = 2 * jnp.pi * ur[:, 1]
    r = jnp.concatenate([rh, rr])
    a = jnp.concatenate([ah, ar])
    pos = centre + r[:, None] * jnp.stack([jnp.cos(a), jnp.sin(a)], axis=-1)
    pos, _ = push_out(pos, obstacles)
    heading = 2 * jnp.pi * jax.random.uniform(ka, (N,))
    return obstacles, dict(pos=pos, heading=heading, v=jnp.zeros(N), alive=jnp.ones(N),
                           survived=jnp.float32(0.0))


# --------------------------------------------------------------- senses ----

def lidar(pos, heading, obstacles):
    """(N, R) distances to the nearest wall or obstacle, as a fraction of RAY_RANGE."""
    ang = heading[:, None] + RAY_ANGLES[None, :]
    ux, uy = jnp.cos(ang), jnp.sin(ang)
    ox, oy = pos[:, 0:1], pos[:, 1:2]
    tx = jnp.where(ux > 1e-9, (C["ARENA_W"] - ox) / jnp.maximum(ux, 1e-9),
                   jnp.where(ux < -1e-9, -ox / jnp.minimum(ux, -1e-9), BIG))
    ty = jnp.where(uy > 1e-9, (C["ARENA_H"] - oy) / jnp.maximum(uy, 1e-9),
                   jnp.where(uy < -1e-9, -oy / jnp.minimum(uy, -1e-9), BIG))
    best = jnp.minimum(tx, ty)
    for k in range(C["N_OBSTACLES"]):
        cx, cy, r = obstacles[k, 0], obstacles[k, 1], obstacles[k, 2]
        dx, dy = cx - ox, cy - oy
        t = dx * ux + dy * uy
        d2 = dx * dx + dy * dy - t * t
        hit = t - jnp.sqrt(jnp.maximum(r * r - d2, 0.0))
        ok = (d2 < r * r) & (t > 0)
        best = jnp.minimum(best, jnp.where(ok, jnp.maximum(hit, 0.0), BIG))
    return jnp.clip(best, 0.0, C["RAY_RANGE"]) / C["RAY_RANGE"]


def observe(s, obstacles):
    pos, heading, v, alive = s["pos"], s["heading"], s["v"], s["alive"]
    ch, sh = jnp.cos(heading), jnp.sin(heading)
    vel = v[:, None] * jnp.stack([ch, sh], axis=-1)
    diff = pos[None, :, :] - pos[:, None, :]                    # diff[i, j] = pos[j] - pos[i]
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)
    other_team = IS_HUNTER[:, None] != IS_HUNTER[None, :]
    live = alive[None, :] > 0
    not_self = ~jnp.eye(N, dtype=bool)

    def ego(w):                                                  # (N, 2) world -> each agent's own frame
        return jnp.stack([w[:, 0] * ch + w[:, 1] * sh, -w[:, 0] * sh + w[:, 1] * ch], axis=-1)

    def slot(masked, rank, with_velocity):
        j = jnp.argsort(masked, axis=1)[:, rank]
        d = jnp.take_along_axis(masked, j[:, None], axis=1)[:, 0]
        close = jnp.clip(1.0 - d / C["SIGHT"], 0.0, 1.0)         # 0 when absent or out of sight
        rel = ego(pos[j] - pos) / jnp.maximum(d, 1e-6)[:, None] * close[:, None]
        if not with_velocity:
            return [rel]
        seen = (close > 0).astype(jnp.float32)
        return [rel, ego(vel[j] - vel) * seen[:, None]]

    opp = jnp.where(other_team & live, dist, BIG)
    mate = jnp.where(~other_team & live & not_self, dist, BIG)
    parts = [lidar(pos, heading, obstacles), (v / V_MAX)[:, None]]
    parts += slot(opp, 0, True) + slot(opp, 1, True) + slot(mate, 0, False)
    return jnp.concatenate(parts, axis=-1)                       # (N, 19)


def policy(theta, obs):
    h = obs
    i = 0
    for a, b in zip(C["LAYERS"][:-1], C["LAYERS"][1:]):
        w = theta[i:i + a * b].reshape(b, a)
        i += a * b
        bias = theta[i:i + b]
        i += b
        h = jnp.tanh(h @ w.T + bias)
    return h


def init_theta(key):
    parts = []
    for a, b in zip(C["LAYERS"][:-1], C["LAYERS"][1:]):
        key, k = jax.random.split(key)
        parts.append(jax.random.normal(k, (a * b,)) / math.sqrt(a))
        parts.append(jnp.zeros((b,)))
    return jnp.concatenate(parts)


# ----------------------------------------------------------------- step ----

def step(theta_h, theta_r, obstacles, s):
    obs = observe(s, obstacles)
    act = jnp.concatenate([policy(theta_h, obs[:NH]), policy(theta_r, obs[NH:])], axis=0)
    return advance(s, act, obstacles)


def advance(s, act, obstacles):
    """Move every bot by one DT given its (steer, throttle), then apply tags."""
    steer, throttle = act[:, 0], act[:, 1]
    dt = C["DT"]
    alive = s["alive"]
    v = jnp.clip(s["v"] + jnp.where(throttle > 0, ACCEL, BRAKE) * throttle * dt, 0.0, V_MAX)
    heading = s["heading"] + steer * OMEGA_MAX * dt
    pos = s["pos"] + (v * dt)[:, None] * jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=-1)
    pos, touched = push_out(pos, obstacles)
    v = jnp.where(touched, v * C["BUMP_SLOWDOWN"], v)
    # a tagged runner stays where it was caught
    moving = alive > 0
    pos = jnp.where(moving[:, None], pos, s["pos"])
    heading = jnp.where(moving, heading, s["heading"])
    v = jnp.where(moving, v, 0.0)
    d = pos[NH:, None, :] - pos[None, :NH, :]                    # (runners, hunters, 2)
    caught = jnp.any(jnp.sum(d * d, axis=-1) < C["CATCH_R"] ** 2, axis=1)
    alive = alive.at[NH:].set(alive[NH:] * (1.0 - caught))
    return dict(pos=pos, heading=heading, v=v, alive=alive,
                survived=s["survived"] + jnp.sum(alive[NH:]))


def play(theta_h, theta_r, episode, step=step):
    """One round. Returns (fraction of runner-time survived, fraction of runners left at the end)."""
    obstacles, s0 = episode
    s = jax.lax.fori_loop(0, C["EPISODE_STEPS"], lambda _, s: step(theta_h, theta_r, obstacles, s), s0)
    return s["survived"] / (NR * C["EPISODE_STEPS"]), jnp.mean(s["alive"][NH:])


# ------------------------------------------------------------- training ----

def train(seed=0, generations=500, half_pop=128, episodes=8, sigma=0.08, lr=0.02,
          snapshot_every=20, archive_every=10, test_episodes=64, cross_episodes=32, log=print,
          play=play, init_theta=init_theta, N_PARAMS=N_PARAMS, extra=None):
    """`play`, `init_theta` and `N_PARAMS` can be swapped to train a different kind of network
    in the same arena (see tag_omni_es.py); `extra` is merged into the output."""
    key = jax.random.PRNGKey(seed)
    key, kh, kr, kt, kc = jax.random.split(key, 5)
    mean_h, mean_r = init_theta(kh), init_theta(kr)
    opt = optax.adam(lr)
    st_h, st_r = opt.init(mean_h), opt.init(mean_r)
    test_eps = jax.vmap(sample_episode)(jax.random.split(kt, test_episodes))
    cross_eps = jax.vmap(sample_episode)(jax.random.split(kc, cross_episodes))

    n_arch = generations // archive_every + 1
    arch_h = jnp.zeros((n_arch, N_PARAMS)).at[0].set(mean_h)
    arch_r = jnp.zeros((n_arch, N_PARAMS)).at[0].set(mean_r)

    play_eps = jax.vmap(play, in_axes=(None, None, 0))           # over episodes, same two teams

    @jax.jit
    def test_fn(th, tr):
        time_frac, left = play_eps(th, tr, test_eps)
        return time_frac.mean(), left.mean()

    def es_step(mean, st, fitness, eps):
        ranks = jnp.argsort(jnp.argsort(fitness)).astype(jnp.float32)
        shaped = ranks / (fitness.shape[0] - 1) - 0.5
        grad = -(shaped @ eps) / (fitness.shape[0] * sigma)
        updates, st = opt.update(grad, st)
        return optax.apply_updates(mean, updates), st

    @jax.jit
    def generation(mean_h, mean_r, st_h, st_r, old_h, old_r, key):
        ke, k1, k2 = jax.random.split(key, 3)
        eps_set = jax.vmap(sample_episode)(jax.random.split(ke, episodes))
        half = episodes // 2
        # per-episode opponent: the current one for the first half, an old one for the rest
        opp_r = jnp.where((jnp.arange(episodes) < half)[:, None], mean_r[None], old_r[None])
        opp_h = jnp.where((jnp.arange(episodes) < half)[:, None], mean_h[None], old_h[None])
        per_ep = jax.vmap(play, in_axes=(None, 0, 0))
        per_ep_r = jax.vmap(play, in_axes=(0, None, 0))

        e_h = jax.random.normal(k1, (half_pop, N_PARAMS))
        e_h = jnp.concatenate([e_h, -e_h])
        surv_h, _ = jax.vmap(lambda th: per_ep(th, opp_r, eps_set))(mean_h[None] + sigma * e_h)
        e_r = jax.random.normal(k2, (half_pop, N_PARAMS))
        e_r = jnp.concatenate([e_r, -e_r])
        surv_r, _ = jax.vmap(lambda tr: per_ep_r(opp_h, tr, eps_set))(mean_r[None] + sigma * e_r)

        new_h, st_h = es_step(mean_h, st_h, -surv_h.mean(axis=1), e_h)   # hunters want less survival
        new_r, st_r = es_step(mean_r, st_r, surv_r.mean(axis=1), e_r)    # runners want more
        return new_h, new_r, st_h, st_r

    history, snapshots = [], []
    t0 = time.time()

    def record(gen):
        tf, left = (float(x) for x in test_fn(mean_h, mean_r))
        history.append(dict(generation=gen, survival_time=tf, runners_left=left, seconds=time.time() - t0))
        if gen % snapshot_every == 0:
            snapshots.append(dict(generation=gen, survival_time=tf, runners_left=left,
                                  hunter=[round(float(x), 4) for x in np.asarray(mean_h)],
                                  runner=[round(float(x), 4) for x in np.asarray(mean_r)]))
        if gen % 20 == 0:
            log(f"gen {gen:4d}  runners left {left * NR:5.2f}/{NR}  survival time {tf:5.3f}  [{time.time() - t0:6.1f}s]")

    record(0)
    for g in range(generations):
        key, k, ka = jax.random.split(key, 3)
        filled = g // archive_every + 1
        j = int(jax.random.randint(ka, (), 0, filled))
        mean_h, mean_r, st_h, st_r = generation(mean_h, mean_r, st_h, st_r, arch_h[j], arch_r[j], k)
        if (g + 1) % archive_every == 0:
            arch_h = arch_h.at[(g + 1) // archive_every].set(mean_h)
            arch_r = arch_r.at[(g + 1) // archive_every].set(mean_r)
        record(g + 1)

    # Every saved hunter team against every saved runner team, on one fixed set of arenas.
    # Uses the rounded weights the browser will get.
    sh = jnp.array([s["hunter"] for s in snapshots])
    sr = jnp.array([s["runner"] for s in snapshots])
    cross_fn = jax.jit(jax.vmap(jax.vmap(lambda th, tr: play_eps(th, tr, cross_eps)[1].mean(),
                                         in_axes=(None, 0)), in_axes=(0, None)))
    cross = np.asarray(cross_fn(sh, sr))                         # [hunter generation, runner generation]

    return dict(
        **(extra or {}),
        config=CONFIG,
        training=dict(seed=seed, generations=generations, population=2 * half_pop, episodes=episodes,
                      sigma=sigma, learning_rate=lr, archive_every=archive_every,
                      test_episodes=test_episodes, cross_episodes=cross_episodes,
                      n_params=N_PARAMS, seconds=time.time() - t0),
        history=history,
        snapshots=snapshots,
        cross_play=dict(generations=[s["generation"] for s in snapshots],
                        runners_left=[[round(float(x), 4) for x in row] for row in cross]),
    )


if __name__ == "__main__":
    # Tiny CPU smoke test; the real run happens on Modal (modal_train.py).
    out = train(generations=20, half_pop=8, episodes=4, snapshot_every=10, test_episodes=8, cross_episodes=4)
    print(N_PARAMS, "params per network;", np.round(np.array(out["cross_play"]["runners_left"]), 2))

"""
Case Study 8: herding in 3D.

The hunters and runners of Case Study 7, moved into a tank of water: a box
with a floor, four side walls and the surface on top. Bots swim in three
dimensions (turn, pitch, throttle). Hunters tag runners by touching them; a
tagged runner is out for the rest of the round. Touching any boundary,
the surface included, slows a bot down. There are no obstacles.

As before there are two networks: every hunter runs one, every runner runs the
other. The question for this study is whether the hunters learn to herd:
to drive runners against the surface or the walls and work together there.

The simulator is pure JAX and is re-implemented in JavaScript
(case8/frontend/sim.js). Every constant the two must agree on is in CONFIG,
which is written to the output JSON.

Learning is the two-sided evolution strategies of Case Study 7: each side's
network is perturbed and scored against the other side, half the rounds
against the opponent as it is now and half against an opponent saved from an
earlier generation. The score is the fraction of runner-time survived.
"""

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

CONFIG = dict(
    # tank: x and y are horizontal, z is up; the surface is at z = BOX[2]
    BOX=[2.4, 1.6, 1.2],
    # teams
    N_HUNTERS=4,
    N_RUNNERS=16,
    AGENT_R=0.02,
    CATCH_R=0.06,
    # motion: [hunter, runner]
    V_MAX=[1.0, 0.8],
    OMEGA_MAX=[3.5, 7.0],
    ACCEL=[1.5, 2.5],
    BRAKE=[3.0, 3.0],
    PITCH_MAX=1.3,
    BUMP_SLOWDOWN=0.7,
    DT=0.05,
    EPISODE_STEPS=400,
    # senses: rays in the bot's own frame, as (forward, left, up) directions
    RAYS=[[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
          [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1]],
    RAY_RANGE=0.6,
    SIGHT=1.0,
    # spawn
    HUNTER_SPAWN_R=0.25,
    RUNNER_SPAWN_MIN=0.5,
    # policy: 10 rays + sin(pitch) + depth + speed
    #         + 2 nearest opponents (6 each) + 2 nearest teammates (3 each)
    LAYERS=[31, 32, 32, 3],
)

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
BOX = jnp.array(C["BOX"])
RAYS = jnp.array(C["RAYS"], dtype=jnp.float32)
RAYS = RAYS / jnp.linalg.norm(RAYS, axis=1, keepdims=True)
BIG = 1e9


def axes(yaw, pitch):
    """Each bot's forward, left and up unit vectors, (N, 3) each."""
    cy, sy, cp, sp = jnp.cos(yaw), jnp.sin(yaw), jnp.cos(pitch), jnp.sin(pitch)
    f = jnp.stack([cp * cy, cp * sy, sp], axis=-1)
    l = jnp.stack([-sy, cy, jnp.zeros_like(sy)], axis=-1)
    u = jnp.stack([-sp * cy, -sp * sy, cp], axis=-1)
    return f, l, u


def keep_in(pos):
    clipped = jnp.clip(pos, C["AGENT_R"], BOX - C["AGENT_R"])
    return clipped, jnp.any(clipped != pos, axis=-1)


def sample_episode(key):
    kh, kd, kr, ka = jax.random.split(key, 4)
    centre = BOX / 2
    # hunters start bunched in the middle
    d = jax.random.normal(kd, (NH, 3))
    d = d / jnp.linalg.norm(d, axis=1, keepdims=True)
    rad = C["HUNTER_SPAWN_R"] * jax.random.uniform(kh, (NH, 1)) ** (1 / 3)
    hunters = centre + d * rad
    # runners anywhere in the tank, but not within RUNNER_SPAWN_MIN of the middle
    runners = jax.random.uniform(kr, (NR, 3)) * BOX
    off = runners - centre
    dist = jnp.sqrt(jnp.sum(off * off, axis=1, keepdims=True) + 1e-12)
    runners = centre + off / dist * jnp.maximum(dist, C["RUNNER_SPAWN_MIN"])
    pos, _ = keep_in(jnp.concatenate([hunters, runners]))
    yaw = 2 * jnp.pi * jax.random.uniform(ka, (N,))
    return dict(pos=pos, yaw=yaw, pitch=jnp.zeros(N), v=jnp.zeros(N), alive=jnp.ones(N),
                survived=jnp.float32(0.0))


def observe(s):
    pos, v, alive = s["pos"], s["v"], s["alive"]
    f, l, u = axes(s["yaw"], s["pitch"])
    vel = v[:, None] * f

    def ego(w):                                                  # (N, 3) world -> each bot's own frame
        return jnp.stack([jnp.sum(w * f, -1), jnp.sum(w * l, -1), jnp.sum(w * u, -1)], axis=-1)

    # rays to the tank's boundaries
    dirs = RAYS[None, :, 0:1] * f[:, None, :] + RAYS[None, :, 1:2] * l[:, None, :] + RAYS[None, :, 2:3] * u[:, None, :]
    o = pos[:, None, :]
    t = jnp.where(dirs > 1e-9, (BOX - o) / jnp.maximum(dirs, 1e-9),
                  jnp.where(dirs < -1e-9, -o / jnp.minimum(dirs, -1e-9), BIG))
    rays = jnp.clip(jnp.min(t, axis=-1), 0.0, C["RAY_RANGE"]) / C["RAY_RANGE"]    # (N, 10)

    diff = pos[None, :, :] - pos[:, None, :]
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)
    other_team = IS_HUNTER[:, None] != IS_HUNTER[None, :]
    live = alive[None, :] > 0
    not_self = ~jnp.eye(N, dtype=bool)

    def slot(masked, order, rank, with_velocity):
        j = order[:, rank]
        d = jnp.take_along_axis(masked, j[:, None], axis=1)[:, 0]
        close = jnp.clip(1.0 - d / C["SIGHT"], 0.0, 1.0)         # 0 when absent or out of sight
        rel = ego(pos[j] - pos) / jnp.maximum(d, 1e-6)[:, None] * close[:, None]
        if not with_velocity:
            return [rel]
        return [rel, ego(vel[j] - vel) * (close > 0)[:, None]]

    opp = jnp.where(other_team & live, dist, BIG)
    mate = jnp.where(~other_team & live & not_self, dist, BIG)
    o_order, m_order = jnp.argsort(opp, axis=1), jnp.argsort(mate, axis=1)
    parts = [rays, jnp.sin(s["pitch"])[:, None], ((BOX[2] - pos[:, 2]) / BOX[2])[:, None], (v / V_MAX)[:, None]]
    parts += slot(opp, o_order, 0, True) + slot(opp, o_order, 1, True)
    parts += slot(mate, m_order, 0, False) + slot(mate, m_order, 1, False)
    return jnp.concatenate(parts, axis=-1)                       # (N, 31)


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


def step(theta_h, theta_r, s):
    obs = observe(s)
    act = jnp.concatenate([policy(theta_h, obs[:NH]), policy(theta_r, obs[NH:])], axis=0)
    turn, tilt, throttle = act[:, 0], act[:, 1], act[:, 2]
    dt = C["DT"]
    alive = s["alive"]
    v = jnp.clip(s["v"] + jnp.where(throttle > 0, ACCEL, BRAKE) * throttle * dt, 0.0, V_MAX)
    yaw = s["yaw"] + turn * OMEGA_MAX * dt
    pitch = jnp.clip(s["pitch"] + tilt * OMEGA_MAX * dt, -C["PITCH_MAX"], C["PITCH_MAX"])
    f, _, _ = axes(yaw, pitch)
    pos, touched = keep_in(s["pos"] + (v * dt)[:, None] * f)
    v = jnp.where(touched, v * C["BUMP_SLOWDOWN"], v)
    # a tagged runner stays where it was caught
    moving = alive > 0
    pos = jnp.where(moving[:, None], pos, s["pos"])
    yaw = jnp.where(moving, yaw, s["yaw"])
    pitch = jnp.where(moving, pitch, s["pitch"])
    v = jnp.where(moving, v, 0.0)
    d = pos[NH:, None, :] - pos[None, :NH, :]                    # (runners, hunters, 3)
    caught = jnp.any(jnp.sum(d * d, axis=-1) < C["CATCH_R"] ** 2, axis=1)
    alive = alive.at[NH:].set(alive[NH:] * (1.0 - caught))
    return dict(pos=pos, yaw=yaw, pitch=pitch, v=v, alive=alive,
                survived=s["survived"] + jnp.sum(alive[NH:]))


def play(theta_h, theta_r, s0):
    """One round. Returns (fraction of runner-time survived, fraction of runners left at the end)."""
    s = jax.lax.fori_loop(0, C["EPISODE_STEPS"], lambda _, s: step(theta_h, theta_r, s), s0)
    return s["survived"] / (NR * C["EPISODE_STEPS"]), jnp.mean(s["alive"][NH:])


def train(seed=0, generations=500, half_pop=128, episodes=8, sigma=0.08, lr=0.02,
          snapshot_every=20, archive_every=10, test_episodes=64, cross_episodes=32, log=print):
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

    # Every saved hunter team against every saved runner team, on one fixed set of starts.
    # Uses the rounded weights the browser will get.
    sh = jnp.array([s["hunter"] for s in snapshots])
    sr = jnp.array([s["runner"] for s in snapshots])
    cross_fn = jax.jit(jax.vmap(jax.vmap(lambda th, tr: play_eps(th, tr, cross_eps)[1].mean(),
                                         in_axes=(None, 0)), in_axes=(0, None)))
    cross = np.asarray(cross_fn(sh, sr))                         # [hunter generation, runner generation]

    return dict(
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
    out = train(generations=10, half_pop=8, episodes=4, snapshot_every=5, test_episodes=8, cross_episodes=4)
    print(N_PARAMS, "params per network;", np.round(np.array(out["cross_play"]["runners_left"]), 2))

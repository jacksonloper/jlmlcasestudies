"""
Case Study 7, fourth experiment: all-seeing hunters against hand-written fish.

In the earlier experiments both teams learned, so each team was only ever
measured against an opponent that was changing with it. Here only the hunters
learn. The other side is a shoal of fish whose behaviour is written by hand
below and never changes, so "better" means one thing for the whole run.

Same arena, obstacles, physics and tagging rule as tag_es.py, with bigger
teams (SHOAL below). The hunters use the all-seeing attention network from
tag_omni_es.py. They are trained with the same evolution strategies as the
first experiment, but one-sided: the score is how little fish-time survives.

The fish follow the classic schooling rules. Each fish looks only at what is
near it and steers towards a blend of:
    keep going          its current heading
    stay together       towards the middle of nearby fish
    swim the same way   the average heading of nearby fish
    don't crowd         away from fish that are very close
    flee                away from any hunter within its fear radius
    dodge               sideways out of the path of a hunter that is very close
    avoid               away from walls and obstacles that are close
It cruises slowly and sprints when a hunter is near. All the numbers are in
FISH and are passed to the browser with the results.

There is also a hand-written hunter, CHASE: turn towards the nearest fish and
go flat out. It is the yardstick the learned hunters are compared with.
"""

import json
import os
import time

SHOAL = dict(N_HUNTERS=6, N_RUNNERS=40)
os.environ["CASE7_CONFIG"] = json.dumps(SHOAL)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import tag_es as T  # noqa: E402
import tag_omni_es as O  # noqa: E402

C = T.CONFIG
NH, NR, N = T.NH, T.NR, T.N
assert (NH, NR) == (SHOAL["N_HUNTERS"], SHOAL["N_RUNNERS"]), "tag_es was imported before shoal_es"

FISH = dict(
    NEIGHBOUR_R=0.30,   # a fish notices other fish within this distance
    CROWD_R=0.06,       # and moves away from fish closer than this
    FEAR_R=0.45,        # a fish notices hunters within this distance
    AVOID_R=0.12,       # and walls and obstacles within this distance
    DODGE_R=0.18,       # closer than this to a hunter, a fish darts sideways
    W_FORWARD=1.0,
    W_TOGETHER=0.8,
    W_ALIGN=1.0,
    W_CROWD=2.0,
    W_FLEE=4.0,
    W_DODGE=6.0,
    W_AVOID=3.0,
    TURN_GAIN=2.0,
    CRUISE=0.45,        # fraction of top speed when nothing is chasing
    FEAR_GAIN=2.0,      # how quickly fear turns into a sprint
    SPEED_GAIN=5.0,
)
CHASE = dict(TURN_GAIN=2.0)
F = FISH
EPS = 1e-6


def wrap(a):
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


def fish_actions(s, obstacles):
    """(steer, throttle) for every fish, from the schooling rules above. Shape (NR, 2)."""
    pos, heading, v, alive = s["pos"], s["heading"], s["v"], s["alive"]
    fp, fh, fv, fa = pos[NH:], heading[NH:], v[NH:], alive[NH:]
    hp = pos[:NH]
    fwd = jnp.stack([jnp.cos(fh), jnp.sin(fh)], axis=-1)                    # (NR, 2)

    d = fp[None, :, :] - fp[:, None, :]                                     # [i, j] = from i to j
    dist = jnp.sqrt(jnp.sum(d * d, axis=-1))
    other = (fa[None, :] > 0) & ~jnp.eye(NR, dtype=bool)
    near = (other & (dist < F["NEIGHBOUR_R"])).astype(jnp.float32)
    count = near.sum(axis=1)
    has = (count > 0)[:, None]
    together = jnp.where(has, (near @ fp) / jnp.maximum(count, 1)[:, None] - fp, 0.0) / F["NEIGHBOUR_R"]
    align = jnp.where(has, (near @ fwd) / jnp.maximum(count, 1)[:, None], 0.0)
    push = jnp.where(other & (dist < F["CROWD_R"]), 1 - dist / F["CROWD_R"], 0.0)
    crowd = -jnp.sum(d / jnp.maximum(dist, EPS)[..., None] * push[..., None], axis=1)

    dh = fp[:, None, :] - hp[None, :, :]                                    # from hunter to fish
    disth = jnp.sqrt(jnp.sum(dh * dh, axis=-1))
    fear_each = jnp.maximum(0.0, 1 - disth / F["FEAR_R"])                   # (NR, NH)
    flee = jnp.sum(dh / jnp.maximum(disth, EPS)[..., None] * fear_each[..., None], axis=1)
    fear = fear_each.max(axis=1)
    # very close to a hunter, a fish darts sideways out of its path: a hunter turns much more slowly than a fish
    hv = jnp.stack([jnp.cos(heading[:NH]), jnp.sin(heading[:NH])], axis=-1)          # (NH, 2)
    side = jnp.where(hv[None, :, 0] * dh[..., 1] - hv[None, :, 1] * dh[..., 0] >= 0, 1.0, -1.0)
    perp = side[..., None] * jnp.stack([-hv[:, 1], hv[:, 0]], axis=-1)[None]
    dodge = jnp.sum(perp * jnp.maximum(0.0, 1 - disth / F["DODGE_R"])[..., None], axis=1)

    a = F["AVOID_R"]
    wall = jnp.stack([
        jnp.maximum(0.0, 1 - fp[:, 0] / a) - jnp.maximum(0.0, 1 - (C["ARENA_W"] - fp[:, 0]) / a),
        jnp.maximum(0.0, 1 - fp[:, 1] / a) - jnp.maximum(0.0, 1 - (C["ARENA_H"] - fp[:, 1]) / a)], axis=-1)
    do = fp[:, None, :] - obstacles[None, :, :2]                            # from obstacle to fish
    disto = jnp.sqrt(jnp.sum(do * do, axis=-1))
    gap = jnp.maximum(0.0, disto - obstacles[None, :, 2])
    rock = jnp.sum(do / jnp.maximum(disto, EPS)[..., None] * jnp.maximum(0.0, 1 - gap / a)[..., None], axis=1)

    want = (F["W_FORWARD"] * fwd + F["W_TOGETHER"] * together + F["W_ALIGN"] * align + F["W_CROWD"] * crowd
            + F["W_FLEE"] * flee + F["W_DODGE"] * dodge + F["W_AVOID"] * (wall + rock))
    # a fish close to a wall does not push into it; it slides along
    wx = jnp.where(want[:, 0] < 0, jnp.clip(fp[:, 0] / a, 0, 1), jnp.clip((C["ARENA_W"] - fp[:, 0]) / a, 0, 1))
    wy = jnp.where(want[:, 1] < 0, jnp.clip(fp[:, 1] / a, 0, 1), jnp.clip((C["ARENA_H"] - fp[:, 1]) / a, 0, 1))
    want = want * jnp.stack([wx, wy], axis=-1) + F["W_AVOID"] * wall
    steer = jnp.clip(F["TURN_GAIN"] * wrap(jnp.arctan2(want[:, 1], want[:, 0]) - fh), -1.0, 1.0)
    target = C["V_MAX"][1] * (F["CRUISE"] + (1 - F["CRUISE"]) * jnp.minimum(1.0, F["FEAR_GAIN"] * fear))
    throttle = jnp.clip(F["SPEED_GAIN"] * (target - fv), -1.0, 1.0)
    return jnp.stack([steer, throttle], axis=-1)


def chase_actions(s):
    """The hand-written hunter: turn towards the nearest live fish, full throttle. Shape (NH, 2)."""
    d = s["pos"][None, NH:, :] - s["pos"][:NH, None, :]                     # (NH, NR, 2)
    dist = jnp.where(s["alive"][None, NH:] > 0, jnp.sqrt(jnp.sum(d * d, axis=-1)), T.BIG)
    j = jnp.argmin(dist, axis=1)
    to = d[jnp.arange(NH), j]
    steer = jnp.clip(CHASE["TURN_GAIN"] * wrap(jnp.arctan2(to[:, 1], to[:, 0]) - s["heading"][:NH]), -1.0, 1.0)
    return jnp.stack([steer, jnp.ones(NH)], axis=-1)


def step(theta, obstacles, s):
    me, tokens, real = O.observe(s, obstacles)
    act_h = jax.vmap(O.policy, in_axes=(None, 0, 0, 0))(theta, me[:NH], tokens[:NH], real[:NH])
    return T.advance(s, jnp.concatenate([act_h, fish_actions(s, obstacles)], axis=0), obstacles)


def chase_step(obstacles, s):
    return T.advance(s, jnp.concatenate([chase_actions(s), fish_actions(s, obstacles)], axis=0), obstacles)


def play(theta, episode):
    """One round. Returns (fraction of fish-time survived, fraction of fish left at the end)."""
    obstacles, s0 = episode
    s = jax.lax.fori_loop(0, C["EPISODE_STEPS"], lambda _, s: step(theta, obstacles, s), s0)
    return s["survived"] / (C["EPISODE_STEPS"] * NR), jnp.mean(s["alive"][NH:])


def play_chase(episode):
    obstacles, s0 = episode
    s = jax.lax.fori_loop(0, C["EPISODE_STEPS"], lambda _, s: chase_step(obstacles, s), s0)
    return s["survived"] / (C["EPISODE_STEPS"] * NR), jnp.mean(s["alive"][NH:])


def train(seed=0, generations=300, half_pop=128, episodes=8, sigma=0.08, lr=0.02,
          snapshot_every=None, test_episodes=128, log=print, play=None, play_chase=None, sample=None, extra=None):
    """`play`, `play_chase` and `sample` can be swapped for another physics (thrust_es.py); `extra` is merged
    into the output."""
    play = play or globals()["play"]
    play_chase = play_chase or globals()["play_chase"]
    sample = sample or T.sample_episode
    snapshot_every = snapshot_every or max(1, generations // 25)
    key = jax.random.PRNGKey(seed)
    key, kh, kt = jax.random.split(key, 3)
    mean = O.init_theta(kh)
    opt = optax.adam(lr)
    st = opt.init(mean)
    test_eps = jax.vmap(sample)(jax.random.split(kt, test_episodes))
    play_eps = jax.vmap(play, in_axes=(None, 0))

    @jax.jit
    def test_fn(theta):
        time_frac, left = play_eps(theta, test_eps)
        return time_frac.mean(), left.mean()

    @jax.jit
    def generation(mean, st, key):
        ke, k1 = jax.random.split(key)
        eps_set = jax.vmap(sample)(jax.random.split(ke, episodes))
        e = jax.random.normal(k1, (half_pop, O.N_PARAMS))
        e = jnp.concatenate([e, -e])
        survival, _ = jax.vmap(lambda th: play_eps(th, eps_set))(mean[None] + sigma * e)
        fitness = -survival.mean(axis=1)                                   # hunters want less fish-time
        ranks = jnp.argsort(jnp.argsort(fitness)).astype(jnp.float32)
        shaped = ranks / (fitness.shape[0] - 1) - 0.5
        grad = -(shaped @ e) / (fitness.shape[0] * sigma)
        updates, st = opt.update(grad, st)
        return optax.apply_updates(mean, updates), st

    chase_time, chase_left = (float(x.mean()) for x in jax.jit(jax.vmap(play_chase))(test_eps))
    log(f"hand-written chasers: fish left {chase_left * NR:5.2f}/{NR}  survival time {chase_time:5.3f}")

    history, snapshots = [], []
    t0 = time.time()

    def record(gen):
        tf, left = (float(x) for x in test_fn(mean))
        history.append(dict(generation=gen, survival_time=tf, runners_left=left, seconds=time.time() - t0))
        if gen % snapshot_every == 0:
            snapshots.append(dict(generation=gen, survival_time=tf, runners_left=left,
                                  hunter=[round(float(x), 4) for x in np.asarray(mean)]))
        if gen % 10 == 0:
            log(f"gen {gen:4d}  fish left {left * NR:5.2f}/{NR}  survival time {tf:5.3f}  [{time.time() - t0:6.1f}s]")

    record(0)
    for g in range(generations):
        key, k = jax.random.split(key)
        mean, st = generation(mean, st, k)
        record(g + 1)

    out = dict(
        policy=O.POLICY, fish=FISH, chase=CHASE, config=C,
        training=dict(method="es", seed=seed, generations=generations, population=2 * half_pop, episodes=episodes,
                      sigma=sigma, learning_rate=lr, test_episodes=test_episodes, n_params=O.N_PARAMS,
                      seconds=time.time() - t0),
        baseline=dict(survival_time=chase_time, runners_left=chase_left),
        history=history,
        snapshots=snapshots,
    )
    out.update(extra or {})
    return out


if __name__ == "__main__":
    # Tiny CPU smoke test; the real run happens on Modal (modal_train.py --shoal).
    out = train(generations=4, half_pop=8, episodes=2, snapshot_every=2, test_episodes=16)
    print(out["training"]["n_params"], "params;", [round(h["runners_left"], 3) for h in out["history"]])

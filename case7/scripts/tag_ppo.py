"""
Case Study 7, third experiment: the same game learned with PPO.

tag_es.py and tag_omni_es.py learn by evolution strategies: perturb a whole
network, play whole rounds, keep what scored well. That gives one number per
round to learn from. PPO (proximal policy optimisation) learns from every
step of every bot: each bot's action is sampled from its network, a second
network (the critic) estimates how well things are going, and the first
network is nudged by gradient descent towards actions that turned out better
than the critic expected.

The arena, rules and physics are tag_es.py's. The networks that act are the
same two kinds, with the same weight layout, so the browser replays them with
the code it already has:
    kind="local"  the 19-input network with local senses (tag_es.py)
    kind="omni"   the all-seeing attention network (tag_omni_es.py)

Rewards: each hunter gets +1 whenever any hunter tags a runner (a shared team
reward); a runner gets -1 when it is tagged. Nothing else is rewarded.

As in the other experiments, both teams learn at once, and part of the time
each plays an opponent saved from earlier in training: half the arenas are
current hunters against current runners, a quarter are current hunters against
old runners, and a quarter are old hunters against current runners.
"""

import math
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import tag_es as T
import tag_omni_es as O

C = T.CONFIG
NH, NR, N = T.NH, T.NR, T.N
STEPS = C["EPISODE_STEPS"]
CRITIC_HIDDEN = 64


def mlp(theta, x, layers):
    """tanh layers, weights packed as in tag_es.policy; the last layer is left unsquashed."""
    i = 0
    last = len(layers) - 2
    for li, (a, b) in enumerate(zip(layers[:-1], layers[1:])):
        w = theta[i:i + a * b].reshape(b, a)
        i += a * b
        x = w @ x + theta[i:i + b]
        i += b
        if li < last:
            x = jnp.tanh(x)
    return x


def init_mlp(key, layers):
    parts = []
    for a, b in zip(layers[:-1], layers[1:]):
        key, k = jax.random.split(key)
        parts += [jax.random.normal(k, (a * b,)) / math.sqrt(a), jnp.zeros((b,))]
    return jnp.concatenate(parts)


def networks(kind):
    """observe, actor (unsquashed steer/throttle), critic, their initialisers, and the deterministic round."""
    if kind == "local":
        critic_layers = [C["LAYERS"][0] + 1, CRITIC_HIDDEN, CRITIC_HIDDEN, 1]
        return dict(
            observe=T.observe,
            actor=lambda th, o: mlp(th, o, C["LAYERS"]),
            critic=lambda th, o, t: mlp(th, jnp.concatenate([o, t[None]]), critic_layers)[0],
            init_actor=T.init_theta,
            init_critic=lambda k: init_mlp(k, critic_layers),
            play=T.play, extra=None)
    critic_shapes = O.shapes_for(self_size=O.P["SELF"] + 1, outputs=1)
    return dict(
        observe=O.observe,
        actor=lambda th, o: O.pre(th, o[0], o[1], o[2]),
        critic=lambda th, o, t: O.pre(th, jnp.concatenate([o[0], t[None]]), o[1], o[2], critic_shapes)[0],
        init_actor=O.init_theta,
        init_critic=lambda k: O.init_theta(k, critic_shapes),
        play=O.play, extra=dict(policy=O.POLICY))


def train(kind="omni", seed=0, iterations=1500, n_envs=1024, rollout=50, epochs=3, minibatches=4,
          lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, value_coef=0.5, init_log_std=-0.5, min_log_std=-2.0,
          snapshot_every=60, archive_every=30, test_every=5, test_episodes=64, cross_episodes=32, log=print,
          checkpoint=None, checkpoint_every=25, on_checkpoint=None):
    """`checkpoint` is a file path. If given, progress is saved there every `checkpoint_every` iterations
    and a run that finds the file carries on from it (cloud GPUs can be taken away mid-run)."""
    net = networks(kind)
    observe, actor, critic = net["observe"], net["actor"], net["critic"]
    key = jax.random.PRNGKey(seed)
    key, k1, k2, k3, k4, kt, kc, ke = jax.random.split(key, 8)
    params = dict(
        actor_h=net["init_actor"](k1), actor_r=net["init_actor"](k2),
        critic_h=net["init_critic"](k3), critic_r=net["init_critic"](k4),
        log_std_h=jnp.full((2,), init_log_std), log_std_r=jnp.full((2,), init_log_std))
    n_params = int(params["actor_h"].shape[0])
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))
    opt_state = opt.init(params)

    # which arenas play an old opponent: 0 = both current, 1 = old runners, 2 = old hunters
    mode = jnp.where(jnp.arange(n_envs) < n_envs // 2, 0, jnp.where(jnp.arange(n_envs) < 3 * n_envs // 4, 1, 2))
    is_h = T.IS_HUNTER

    def team_slices(obs):
        return jax.tree_util.tree_map(lambda x: x[:NH], obs), jax.tree_util.tree_map(lambda x: x[NH:], obs)

    def act_and_value(p, th_h, th_r, s, obstacles, t):
        """Action means (N, 2) and value estimates (N,) for one arena."""
        oh, orr = team_slices(observe(s, obstacles))
        mean = jnp.concatenate([jax.vmap(actor, in_axes=(None, 0))(th_h, oh),
                                jax.vmap(actor, in_axes=(None, 0))(th_r, orr)])
        tf = t / STEPS
        value = jnp.concatenate([jax.vmap(critic, in_axes=(None, 0, None))(p["critic_h"], oh, tf),
                                 jax.vmap(critic, in_axes=(None, 0, None))(p["critic_r"], orr, tf)])
        return mean, value

    def log_prob(u, mean, log_std):
        return jnp.sum(-0.5 * ((u - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi), axis=-1)

    def std_rows(p):
        # The exploration noise may shrink as the bots get surer, but never grow past where it started:
        # the outputs are squashed to [-1, 1], so beyond that more noise only makes the actions random.
        rows = jnp.where(is_h[:, None], p["log_std_h"][None], p["log_std_r"][None])      # (N, 2)
        return jnp.clip(rows, min_log_std, init_log_std)

    def env_step(p, th_h, th_r, env, key):
        obstacles, s, t = env
        k_act, k_reset = jax.random.split(key)
        mean, value = act_and_value(p, th_h, th_r, s, obstacles, t)
        log_std = std_rows(p)
        u = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape)
        s2 = T.advance(s, jnp.tanh(u), obstacles)
        tagged = s["alive"][NH:] - s2["alive"][NH:]
        reward = jnp.concatenate([jnp.full((NH,), jnp.sum(tagged)), -tagged])
        over = (t + 1 >= STEPS).astype(jnp.float32)
        done = jnp.concatenate([jnp.full((NH,), over), jnp.maximum(tagged, over)])
        fresh_obstacles, fresh = T.sample_episode(k_reset)
        pick = lambda a, b: jnp.where(over > 0, a, b)
        nxt = (pick(fresh_obstacles, obstacles), jax.tree_util.tree_map(pick, fresh, s2), pick(0.0, t + 1))
        step = dict(obstacles=obstacles, s=s, t=t, u=u, logp=log_prob(u, mean, log_std), value=value,
                    reward=reward, done=done)
        return nxt, step

    def collect(p, old_h, old_r, envs, key):
        th_h = jnp.where((mode == 2)[:, None], old_h[None], p["actor_h"][None])
        th_r = jnp.where((mode == 1)[:, None], old_r[None], p["actor_r"][None])

        def one(envs, k):
            return jax.vmap(env_step, in_axes=(None, 0, 0, 0, 0))(p, th_h, th_r, envs, jax.random.split(k, n_envs))

        envs, traj = jax.lax.scan(one, envs, jax.random.split(key, rollout))            # traj: (L, E, ...)
        _, last_value = jax.vmap(act_and_value, in_axes=(None, 0, 0, 0, 0, 0))(p, th_h, th_r, envs[1], envs[0], envs[2])

        def gae(carry, x):
            adv, nxt = carry
            reward, value, done = x
            delta = reward + gamma * nxt * (1 - done) - value
            adv = delta + gamma * lam * (1 - done) * adv
            return (adv, value), adv

        _, adv = jax.lax.scan(gae, (jnp.zeros_like(last_value), last_value),
                              (traj["reward"], traj["value"], traj["done"]), reverse=True)
        traj["adv"] = adv
        traj["ret"] = adv + traj["value"]
        # learn only from bots that are alive and are not the old opponent
        learner = jnp.where(is_h[None, :], (mode != 2)[:, None], (mode != 1)[:, None])    # (E, N)
        traj["mask"] = traj["s"]["alive"] * learner[None].astype(jnp.float32)
        return envs, jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), traj)        # (E, L, ...)

    def loss_fn(p, batch):
        flat = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), batch)    # (B * L, ...)
        mean, value = jax.vmap(act_and_value, in_axes=(None, None, None, 0, 0, 0))(
            p, p["actor_h"], p["actor_r"], flat["s"], flat["obstacles"], flat["t"])
        log_std = std_rows(p)
        ratio = jnp.exp(log_prob(flat["u"], mean, log_std[None]) - flat["logp"])
        mask = flat["mask"]

        def team(sel):
            m = mask * sel[None]
            count = jnp.maximum(m.sum(), 1.0)
            adv = flat["adv"]
            mu = (adv * m).sum() / count
            sd = jnp.sqrt((((adv - mu) ** 2) * m).sum() / count) + 1e-8
            a = (adv - mu) / sd
            pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - clip, 1 + clip) * a)
            v = 0.5 * (flat["ret"] - value) ** 2
            return ((pg + value_coef * v) * m).sum() / count

        return team(is_h.astype(jnp.float32)) + team((~is_h).astype(jnp.float32))

    @jax.jit
    def iteration(p, opt_state, envs, old_h, old_r, key):
        k_roll, k_perm = jax.random.split(key)
        envs, traj = collect(p, old_h, old_r, envs, k_roll)

        def epoch(carry, k):
            def minibatch(carry, idx):
                p, opt_state = carry
                batch = jax.tree_util.tree_map(lambda x: x[idx], traj)
                grads = jax.grad(loss_fn)(p, batch)
                updates, opt_state = opt.update(grads, opt_state)
                return (optax.apply_updates(p, updates), opt_state), None

            order = jax.random.permutation(k, n_envs).reshape(minibatches, -1)
            return jax.lax.scan(minibatch, carry, order)

        (p, opt_state), _ = jax.lax.scan(epoch, (p, opt_state), jax.random.split(k_perm, epochs))
        return p, opt_state, envs

    # test rounds and cross-play use the deterministic networks, exactly as the browser will
    play = net["play"]
    play_eps = jax.vmap(play, in_axes=(None, None, 0))
    test_eps = jax.vmap(T.sample_episode)(jax.random.split(kt, test_episodes))
    cross_eps = jax.vmap(T.sample_episode)(jax.random.split(kc, cross_episodes))

    @jax.jit
    def test_fn(th, tr):
        time_frac, left = play_eps(th, tr, test_eps)
        return time_frac.mean(), left.mean()

    obstacles0, s0 = jax.vmap(T.sample_episode)(jax.random.split(ke, n_envs))
    # start the arenas at different points in a round so the batch is not all openings
    key, k0 = jax.random.split(key)
    envs = (obstacles0, s0, jnp.floor(jax.random.uniform(k0, (n_envs,)) * STEPS))

    n_arch = iterations // archive_every + 1
    arch_h = jnp.zeros((n_arch, n_params)).at[0].set(params["actor_h"])
    arch_r = jnp.zeros((n_arch, n_params)).at[0].set(params["actor_r"])
    history, snapshots = [], []
    start = 0
    t0 = time.time()
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as f:
            saved = pickle.load(f)
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        params, opt_state, envs, arch_h, arch_r, key = (to_jax(saved[k]) for k in
                                                        ["params", "opt_state", "envs", "arch_h", "arch_r", "key"])
        history, snapshots, start = saved["history"], saved["snapshots"], saved["iteration"]
        t0 = time.time() - saved["seconds"]
        log(f"resuming from iteration {start}")

    def save(it):
        to_np = lambda tree: jax.tree_util.tree_map(np.asarray, tree)
        state = dict(params=to_np(params), opt_state=to_np(opt_state), envs=to_np(envs), arch_h=np.asarray(arch_h),
                     arch_r=np.asarray(arch_r), key=np.asarray(key), history=history, snapshots=snapshots,
                     iteration=it, seconds=time.time() - t0)
        with open(checkpoint + ".tmp", "wb") as f:
            pickle.dump(state, f)
        os.replace(checkpoint + ".tmp", checkpoint)
        if on_checkpoint:
            on_checkpoint()

    def record(it):
        if it % test_every and it != iterations:
            return
        tf, left = (float(x) for x in test_fn(params["actor_h"], params["actor_r"]))
        history.append(dict(generation=it, survival_time=tf, runners_left=left, seconds=time.time() - t0))
        if it % snapshot_every == 0:
            snapshots.append(dict(generation=it, survival_time=tf, runners_left=left,
                                  hunter=[round(float(x), 4) for x in np.asarray(params["actor_h"])],
                                  runner=[round(float(x), 4) for x in np.asarray(params["actor_r"])]))
        if it % (4 * test_every) == 0:
            log(f"iter {it:5d}  runners left {left * NR:5.2f}/{NR}  survival time {tf:5.3f}"
                f"  noise {float(jnp.exp(std_rows(params)[0]).mean()):.2f}/{float(jnp.exp(std_rows(params)[-1]).mean()):.2f}"
                f"  [{time.time() - t0:6.1f}s]")

    if start == 0:
        record(0)
    for it in range(start, iterations):
        key, k, ka = jax.random.split(key, 3)
        j = int(jax.random.randint(ka, (), 0, it // archive_every + 1))
        params, opt_state, envs = iteration(params, opt_state, envs, arch_h[j], arch_r[j], k)
        if (it + 1) % archive_every == 0:
            arch_h = arch_h.at[(it + 1) // archive_every].set(params["actor_h"])
            arch_r = arch_r.at[(it + 1) // archive_every].set(params["actor_r"])
        record(it + 1)
        if checkpoint and (it + 1) % checkpoint_every == 0:
            save(it + 1)

    sh = jnp.array([s["hunter"] for s in snapshots])
    sr = jnp.array([s["runner"] for s in snapshots])
    cross_fn = jax.jit(jax.vmap(jax.vmap(lambda th, tr: play_eps(th, tr, cross_eps)[1].mean(),
                                         in_axes=(None, 0)), in_axes=(0, None)))
    cross = np.asarray(cross_fn(sh, sr))

    return dict(
        **(net["extra"] or {}),
        config=T.CONFIG,
        training=dict(method="ppo", kind=kind, seed=seed, generations=iterations, n_envs=n_envs, rollout=rollout,
                      epochs=epochs, minibatches=minibatches, learning_rate=lr, gamma=gamma, gae_lambda=lam,
                      clip=clip, archive_every=archive_every, test_every=test_every,
                      test_episodes=test_episodes, cross_episodes=cross_episodes, n_params=n_params,
                      rounds_played=iterations * n_envs * rollout // STEPS, seconds=time.time() - t0),
        history=history,
        snapshots=snapshots,
        cross_play=dict(generations=[s["generation"] for s in snapshots],
                        runners_left=[[round(float(x), 4) for x in row] for row in cross]),
    )


if __name__ == "__main__":
    # Tiny CPU smoke test; the real run happens on Modal (modal_train.py --ppo).
    for kind in ["local", "omni"]:
        out = train(kind=kind, iterations=6, n_envs=16, rollout=20, snapshot_every=3, archive_every=2,
                    test_every=1, test_episodes=8, cross_episodes=4)
        print(kind, out["training"]["n_params"], [round(h["runners_left"], 2) for h in out["history"]])

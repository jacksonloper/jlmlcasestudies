"""
Case Study 7, second experiment: bots that see everything.

Same arena, same rules and same physics as tag_es.py. What changes is what a
bot senses and the network that uses it. Here each bot is given the whole
situation: every other live bot (where it is and how it is moving, relative
to itself, and which team it is on) and every obstacle, at any distance, plus
its own position and heading in the arena and the same 8 distance rays.

Because that is a set of things with no natural order, the network treats it
as one: each thing is turned into a small vector by the same layer, the bot
then attends over those vectors (a few attention heads whose queries depend on
the bot's own state), and a final layer turns the result into steering and
throttle. Reordering the bots or obstacles cannot change the output, and the
same weights work for any number of them.

There is still no memory and no communication between teammates.

Training is tag_es.train with this network swapped in.
"""

import math

import jax
import jax.numpy as jnp

import tag_es as T

C = T.CONFIG
NH, NR, N = T.NH, T.NR, T.N

POLICY = dict(
    KIND="omni",
    TOKEN=8,     # per thing: relative position (2), relative velocity (2), teammate, opponent, obstacle, radius
    SELF=13,     # 8 rays, speed, position (2), heading as cos/sin
    D=24,        # size of each thing's vector
    HEADS=3,
    HIDDEN=32,
    RADIUS_SCALE=5.0,
)
P = POLICY
SHAPES = [
    ("embed_w", (P["D"], P["TOKEN"])), ("embed_b", (P["D"],)),
    ("query_w", (P["HEADS"] * P["D"], P["SELF"])), ("query_b", (P["HEADS"] * P["D"],)),
    ("hidden_w", (P["HIDDEN"], P["HEADS"] * P["D"] + P["SELF"])), ("hidden_b", (P["HIDDEN"],)),
    ("out_w", (2, P["HIDDEN"])), ("out_b", (2,)),
]
N_PARAMS = sum(math.prod(shape) for _, shape in SHAPES)


def shapes_for(self_size=P["SELF"], outputs=2):
    """The same network with a different number of own-state inputs or outputs (the PPO critic uses this)."""
    return [
        ("embed_w", (P["D"], P["TOKEN"])), ("embed_b", (P["D"],)),
        ("query_w", (P["HEADS"] * P["D"], self_size)), ("query_b", (P["HEADS"] * P["D"],)),
        ("hidden_w", (P["HIDDEN"], P["HEADS"] * P["D"] + self_size)), ("hidden_b", (P["HIDDEN"],)),
        ("out_w", (outputs, P["HIDDEN"])), ("out_b", (outputs,)),
    ]


def unpack(theta, shapes=SHAPES):
    out, i = {}, 0
    for name, shape in shapes:
        n = math.prod(shape)
        out[name] = theta[i:i + n].reshape(shape)
        i += n
    return out


def init_theta(key, shapes=SHAPES):
    parts = []
    for name, shape in shapes:
        key, k = jax.random.split(key)
        if name.endswith("_w"):
            parts.append((jax.random.normal(k, shape) / math.sqrt(shape[1])).reshape(-1))
        else:
            parts.append(jnp.zeros(shape).reshape(-1))
    return jnp.concatenate(parts)


def observe(s, obstacles):
    """For every bot: its own features (N, SELF), the things it sees (N, N + K, TOKEN) and which are real."""
    pos, heading, v, alive = s["pos"], s["heading"], s["v"], s["alive"]
    ch, sh = jnp.cos(heading), jnp.sin(heading)
    # with thruster physics (thrust_es.py) a bot can drift sideways, so its velocity is stored separately
    vel = s["vel"] if "vel" in s else v[:, None] * jnp.stack([ch, sh], axis=-1)

    def ego(w):                                   # (N, M, 2) world vectors -> each observer's own frame
        return jnp.stack([w[..., 0] * ch[:, None] + w[..., 1] * sh[:, None],
                          -w[..., 0] * sh[:, None] + w[..., 1] * ch[:, None]], axis=-1)

    me = jnp.concatenate([
        T.lidar(pos, heading, obstacles), (v / T.V_MAX)[:, None],
        (2 * pos[:, 0:1] / C["ARENA_W"] - 1), (2 * pos[:, 1:2] / C["ARENA_H"] - 1),
        ch[:, None], sh[:, None]], axis=-1)

    same = (T.IS_HUNTER[:, None] == T.IS_HUNTER[None, :]).astype(jnp.float32)
    zeros = jnp.zeros((N, N))
    bots = jnp.concatenate([
        ego(pos[None, :, :] - pos[:, None, :]), ego(vel[None, :, :] - vel[:, None, :]),
        same[..., None], (1 - same)[..., None], zeros[..., None], zeros[..., None]], axis=-1)
    k = obstacles.shape[0]
    ones = jnp.ones((N, k))
    things = jnp.concatenate([
        ego(obstacles[None, :, :2] - pos[:, None, :]), ego(jnp.broadcast_to(-vel[:, None, :], (N, k, 2))),
        0 * ones[..., None], 0 * ones[..., None], ones[..., None],
        jnp.broadcast_to(obstacles[None, :, 2:3] * P["RADIUS_SCALE"], (N, k, 1))], axis=-1)
    tokens = jnp.concatenate([bots, things], axis=1)
    real = jnp.concatenate([(alive[None, :] > 0) & ~jnp.eye(N, dtype=bool), ones > 0], axis=1)
    return me, tokens, real


def policy(theta, me, tokens, real):
    """One bot: me (SELF,), tokens (M, TOKEN), real (M,) -> (steer, throttle)."""
    return jnp.tanh(pre(theta, me, tokens, real))


def pre(theta, me, tokens, real, shapes=SHAPES):
    """The network's output before the final squashing to [-1, 1]."""
    w = unpack(theta, shapes)
    e = jnp.tanh(tokens @ w["embed_w"].T + w["embed_b"])                      # (M, D)
    q = (w["query_w"] @ me + w["query_b"]).reshape(P["HEADS"], P["D"])        # (HEADS, D)
    score = q @ e.T / math.sqrt(P["D"])                                       # (HEADS, M)
    attn = jax.nn.softmax(jnp.where(real[None, :], score, -1e9), axis=-1)
    pooled = (attn @ e).reshape(-1)                                           # (HEADS * D,)
    h = jnp.tanh(w["hidden_w"] @ jnp.concatenate([pooled, me]) + w["hidden_b"])
    return w["out_w"] @ h + w["out_b"]


def step(theta_h, theta_r, obstacles, s):
    me, tokens, real = observe(s, obstacles)
    act_h = jax.vmap(policy, in_axes=(None, 0, 0, 0))(theta_h, me[:NH], tokens[:NH], real[:NH])
    act_r = jax.vmap(policy, in_axes=(None, 0, 0, 0))(theta_r, me[NH:], tokens[NH:], real[NH:])
    return T.advance(s, jnp.concatenate([act_h, act_r], axis=0), obstacles)


def play(theta_h, theta_r, episode):
    return T.play(theta_h, theta_r, episode, step=step)


def train(**kwargs):
    return T.train(play=play, init_theta=init_theta, N_PARAMS=N_PARAMS, extra=dict(policy=POLICY), **kwargs)


if __name__ == "__main__":
    # Tiny CPU smoke test; the real run happens on Modal (modal_train.py --omni).
    out = train(generations=6, half_pop=8, episodes=4, snapshot_every=3, test_episodes=8, cross_episodes=4)
    print(N_PARAMS, "params per network;", out["cross_play"]["runners_left"])

"""
Case Study 7, fifth experiment: thrusters, drag and hunters that attract each other.

The same hunters-against-hand-written-fish set-up as shoal_es.py, with
different physics. Every bot has a left and a right thruster, each between
off and full. Both together push it forward; one stronger than the other
turns it. The bots move through a thick fluid: drag slows both their motion
and their spin, so a bot that stops thrusting coasts to a halt, and it can
drift sideways while it turns.

The strange part: every hunter pulls on every other hunter with a force that
falls off as the square of the distance between them, like gravity. The fish
feel nothing of the kind. Nobody chooses this; it is just how the world is.

The fish use the same schooling rules as before, turned into thruster
settings. The all-seeing hunters' two network outputs are their two
thrusters. All the numbers are in THRUST.
"""

import jax
import jax.numpy as jnp

import shoal_es as S          # sets the team sizes, and must come before tag_es
import tag_es as T
import tag_omni_es as O

C = T.CONFIG
NH, NR, N = T.NH, T.NR, T.N

THRUST = dict(
    DRAG=3.0,                 # per second, on motion
    SPIN_DRAG=6.0,            # per second, on spin
    PUSH=[3.0, 2.4],          # [hunter, fish] forward acceleration with both thrusters full; top speed = PUSH / DRAG
    TWIST=[21.0, 42.0],       # [hunter, fish] spin acceleration with one thruster full; top spin = TWIST / SPIN_DRAG
    GRAVITY=0.02,             # strength of the pull between two hunters
    GRAVITY_SOFTEN=0.05,      # keeps the pull finite when two hunters touch
)
TH = THRUST
PUSH = jnp.array(TH["PUSH"])[T.TEAM]
TWIST = jnp.array(TH["TWIST"])[T.TEAM]
CONFIG = dict(C, THRUST=THRUST)


def sample_episode(key):
    obstacles, s = T.sample_episode(key)
    return obstacles, dict(s, vel=jnp.zeros((N, 2)), omega=jnp.zeros(N))


def thrusters(steer, power):
    """Turn 'steer this much, push this hard' into (left, right) thrusters in [0, 1]. Positive steer turns left."""
    return jnp.stack([jnp.clip(power - steer, 0.0, 1.0), jnp.clip(power + steer, 0.0, 1.0)], axis=-1)


def advance(s, thr, obstacles):
    """One DT of thruster physics for every bot, given (left, right) thrusters in [0, 1], then catches."""
    dt = C["DT"]
    alive = s["alive"]
    left, right = thr[:, 0], thr[:, 1]
    fwd = jnp.stack([jnp.cos(s["heading"]), jnp.sin(s["heading"])], axis=-1)
    hp = s["pos"][:NH]
    d = hp[None, :, :] - hp[:, None, :]                                    # [i, j] = from hunter i to hunter j
    pull = TH["GRAVITY"] * jnp.sum(d / (jnp.sum(d * d, axis=-1) + TH["GRAVITY_SOFTEN"] ** 2)[..., None] ** 1.5, axis=1)
    pull = jnp.concatenate([pull, jnp.zeros((NR, 2))])
    vel = s["vel"] + ((PUSH * (left + right) / 2)[:, None] * fwd - TH["DRAG"] * s["vel"] + pull) * dt
    omega = s["omega"] + (TWIST * (right - left) - TH["SPIN_DRAG"] * s["omega"]) * dt
    heading = s["heading"] + omega * dt
    pos, touched = T.push_out(s["pos"] + vel * dt, obstacles)
    vel = jnp.where(touched[:, None], vel * C["BUMP_SLOWDOWN"], vel)
    moving = alive > 0
    pos = jnp.where(moving[:, None], pos, s["pos"])
    heading = jnp.where(moving, heading, s["heading"])
    vel = jnp.where(moving[:, None], vel, 0.0)
    omega = jnp.where(moving, omega, 0.0)
    gap = pos[NH:, None, :] - pos[None, :NH, :]
    caught = jnp.any(jnp.sum(gap * gap, axis=-1) < C["CATCH_R"] ** 2, axis=1)
    alive = alive.at[NH:].set(alive[NH:] * (1.0 - caught))
    return dict(pos=pos, heading=heading, v=jnp.sqrt(jnp.sum(vel * vel, axis=-1)), vel=vel, omega=omega, alive=alive,
                survived=s["survived"] + jnp.sum(alive[NH:]))


def fish_thrusters(s, obstacles):
    a = S.fish_actions(s, obstacles)
    return thrusters(a[:, 0], jnp.clip(a[:, 1], 0.0, 1.0))


def step(theta, obstacles, s):
    me, tokens, real = O.observe(s, obstacles)
    out = jax.vmap(O.policy, in_axes=(None, 0, 0, 0))(theta, me[:NH], tokens[:NH], real[:NH])
    return advance(s, jnp.concatenate([(out + 1) / 2, fish_thrusters(s, obstacles)]), obstacles)


def chase_step(obstacles, s):
    a = S.chase_actions(s)
    return advance(s, jnp.concatenate([thrusters(a[:, 0], a[:, 1]), fish_thrusters(s, obstacles)]), obstacles)


def _play(step_fn, episode):
    obstacles, s0 = episode
    s = jax.lax.fori_loop(0, C["EPISODE_STEPS"], lambda _, s: step_fn(obstacles, s), s0)
    return s["survived"] / (C["EPISODE_STEPS"] * NR), jnp.mean(s["alive"][NH:])


def play(theta, episode):
    return _play(lambda obstacles, s: step(theta, obstacles, s), episode)


def play_chase(episode):
    return _play(chase_step, episode)


def train(**kwargs):
    return S.train(play=play, play_chase=play_chase, sample=sample_episode, extra=dict(config=CONFIG), **kwargs)


if __name__ == "__main__":
    # Tiny CPU smoke test; the real run happens on Modal (modal_train.py --thrust).
    out = train(generations=4, half_pop=8, episodes=2, test_episodes=32)
    print([round(h["runners_left"], 3) for h in out["history"]], "chasers", round(out["baseline"]["runners_left"], 3))

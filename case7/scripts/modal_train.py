"""
Train the Case Study 7 hunters and runners on Modal (T4 GPU).

    modal run case7/scripts/modal_train.py

Writes case7/data/tag.json: the simulator constants, the per-generation test
log, both teams' networks at regular generations, and the table of every saved
hunter team against every saved runner team. The page replays those networks
live in the browser; nothing on the site talks to Modal.

The simulator and the trainer are in tag_es.py.

    modal run case7/scripts/modal_train.py --omni

trains the second experiment instead: the same arena with bots that see
everything, using the attention network in tag_omni_es.py. It writes
case7/data/tag_omni.json.

    modal run case7/scripts/modal_train.py --ppo local
    modal run case7/scripts/modal_train.py --ppo omni

train the third experiment: either kind of bot with PPO instead of evolution
strategies (tag_ppo.py). They write case7/data/tag_ppo_local.json and
case7/data/tag_ppo_omni.json.

    modal run case7/scripts/modal_train.py --shoal

trains the fourth experiment: all-seeing hunters against hand-written fish
(shoal_es.py). It writes case7/data/shoal.json.

    modal run case7/scripts/modal_train.py --thrust --generations 170

trains the fifth experiment: the same, with thruster physics, drag and
hunters that attract each other (thrust_es.py). It writes
case7/data/thrust.json.
"""

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent

app = modal.App("case7-tag")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "optax", "numpy")
    .add_local_file(HERE / "tag_es.py", "/root/tag_es.py")
    .add_local_file(HERE / "tag_omni_es.py", "/root/tag_omni_es.py")
    .add_local_file(HERE / "tag_ppo.py", "/root/tag_ppo.py")
    .add_local_file(HERE / "shoal_es.py", "/root/shoal_es.py")
    .add_local_file(HERE / "thrust_es.py", "/root/thrust_es.py")
)


@app.function(image=image, gpu="T4", timeout=2 * 60 * 60)
def train_remote(omni=False, **kwargs):
    import jax
    import tag_es
    import tag_omni_es

    print("JAX devices:", jax.devices())
    return (tag_omni_es if omni else tag_es).train(**kwargs)


@app.function(image=image, gpu="T4", timeout=3 * 60 * 60)
def train_shoal_remote(thrust=False, **kwargs):
    import jax
    import shoal_es          # sets the bigger team sizes before the arena is imported
    import thrust_es

    print("JAX devices:", jax.devices())
    return (thrust_es if thrust else shoal_es).train(**kwargs)


# Modal can take a GPU away mid-run and start the function again with the same
# input. PPO runs are long enough for that to matter, so they save their
# progress to this volume and a restarted run carries on from it.
checkpoints = modal.Volume.from_name("case7-ppo-checkpoints", create_if_missing=True)


@app.function(image=image, gpu="T4", timeout=6 * 60 * 60, volumes={"/checkpoints": checkpoints})
def train_ppo_remote(run_id, **kwargs):
    import os

    import jax
    import tag_ppo

    print("JAX devices:", jax.devices())
    path = f"/checkpoints/{run_id}.pkl"
    out = tag_ppo.train(checkpoint=path, on_checkpoint=checkpoints.commit, **kwargs)
    if os.path.exists(path):
        os.remove(path)
        checkpoints.commit()
    return out


@app.local_entrypoint()
def main(seed: int = 0, generations: int = 500, half_pop: int = 128, episodes: int = 8,
         sigma: float = 0.08, lr: float = 0.02, snapshot_every: int = 20, output_suffix: str = "",
         omni: bool = False, ppo: str = "", iterations: int = 1500, n_envs: int = 1024, shoal: bool = False, thrust: bool = False):
    if shoal or thrust:
        out = train_shoal_remote.remote(thrust=thrust, seed=seed, generations=generations)
        path = HERE.parent / "data" / f"{'thrust' if thrust else 'shoal'}{output_suffix}.json"
        path.write_text(json.dumps(out, separators=(",", ":")))
        last = out["history"][-1]
        print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB). Final test: {last['runners_left'] * 100:.0f}% of fish left; "
              f"hand-written chasers leave {out['baseline']['runners_left'] * 100:.0f}%.")
        return
    if ppo:
        output_suffix = output_suffix or f"_ppo_{ppo}"
        out = train_ppo_remote.remote(f"{ppo}-{int(time.time())}", kind=ppo, seed=seed, iterations=iterations, n_envs=n_envs)
    else:
        if omni and not output_suffix:
            output_suffix = "_omni"
        out = train_remote.remote(omni=omni, seed=seed, generations=generations, half_pop=half_pop,
                                  episodes=episodes, sigma=sigma, lr=lr, snapshot_every=snapshot_every)
    path = HERE.parent / "data" / f"tag{output_suffix}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    last = out["history"][-1]
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB). "
          f"Final test: {last['runners_left'] * 100:.0f}% of runners left after a round.")

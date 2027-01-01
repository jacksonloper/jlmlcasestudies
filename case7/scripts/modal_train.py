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
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent

app = modal.App("case7-tag")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "optax", "numpy")
    .add_local_file(HERE / "tag_es.py", "/root/tag_es.py")
    .add_local_file(HERE / "tag_omni_es.py", "/root/tag_omni_es.py")
)


@app.function(image=image, gpu="T4", timeout=2 * 60 * 60)
def train_remote(omni=False, **kwargs):
    import jax
    import tag_es
    import tag_omni_es

    print("JAX devices:", jax.devices())
    return (tag_omni_es if omni else tag_es).train(**kwargs)


@app.local_entrypoint()
def main(seed: int = 0, generations: int = 500, half_pop: int = 128, episodes: int = 8,
         sigma: float = 0.08, lr: float = 0.02, snapshot_every: int = 20, output_suffix: str = "",
         omni: bool = False):
    if omni and not output_suffix:
        output_suffix = "_omni"
    out = train_remote.remote(omni=omni, seed=seed, generations=generations, half_pop=half_pop,
                              episodes=episodes, sigma=sigma, lr=lr, snapshot_every=snapshot_every)
    path = HERE.parent / "data" / f"tag{output_suffix}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    last = out["history"][-1]
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB). "
          f"Final test: {last['runners_left'] * 100:.0f}% of runners left after a round.")

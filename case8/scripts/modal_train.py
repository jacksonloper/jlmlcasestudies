"""
Train the Case Study 8 hunters and runners (3D tank) on Modal (T4 GPU).

    modal run case8/scripts/modal_train.py

Writes case8/data/ocean.json: the simulator constants, the per-generation test
log, both teams' networks at regular generations, and the table of every saved
hunter team against every saved runner team. The page replays those networks
live in the browser; nothing on the site talks to Modal.

The simulator and the trainer are in ocean_es.py.
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent

app = modal.App("case8-ocean")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "optax", "numpy")
    .add_local_file(HERE / "ocean_es.py", "/root/ocean_es.py")
)


@app.function(image=image, gpu="T4", timeout=2 * 60 * 60)
def train_remote(**kwargs):
    import jax
    import ocean_es

    print("JAX devices:", jax.devices())
    return ocean_es.train(**kwargs)


@app.local_entrypoint()
def main(seed: int = 0, generations: int = 500, half_pop: int = 128, episodes: int = 8,
         sigma: float = 0.08, lr: float = 0.02, snapshot_every: int = 20, output_suffix: str = ""):
    out = train_remote.remote(seed=seed, generations=generations, half_pop=half_pop,
                              episodes=episodes, sigma=sigma, lr=lr, snapshot_every=snapshot_every)
    path = HERE.parent / "data" / f"ocean{output_suffix}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    last = out["history"][-1]
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB). "
          f"Final test: {last['runners_left'] * 100:.0f}% of runners left after a round.")

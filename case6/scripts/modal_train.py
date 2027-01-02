"""
Train the Case Study 6 racing bots on Modal (T4 GPU).

    modal run case6/scripts/modal_train.py

Writes case6/data/racers.json: the simulator constants, the per-generation
training history, and the mean policy at ~48 generations. The page replays
those policies live in the browser; nothing on the site talks to Modal.

The simulator and the evolution-strategies trainer are in racer_es.py.
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent

app = modal.App("case6-racers")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "optax", "numpy")
    .add_local_file(HERE / "racer_es.py", "/root/racer_es.py")
)


@app.function(image=image, gpu="T4", timeout=60 * 60)
def train_remote(**kwargs):
    import jax
    import racer_es

    print("JAX devices:", jax.devices())
    return racer_es.train(**kwargs)


@app.local_entrypoint()
def main(seed: int = 0, generations: int = 200, half_pop: int = 256,
         n_tracks: int = 8, starts_per_track: int = 2,
         sigma_start: float = 0.12, sigma_end: float = 0.03, lr: float = 0.03, lr_end: float = 0.003,
         output_suffix: str = ""):
    out = train_remote.remote(
        seed=seed, generations=generations, half_pop=half_pop, n_tracks=n_tracks,
        starts_per_track=starts_per_track, sigma_start=sigma_start,
        sigma_end=sigma_end, lr=lr, lr_end=lr_end)
    path = HERE.parent / "data" / f"racers{output_suffix}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    last = out["history"][-1]
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB). "
          f"Final held-out laps per episode: {last['test_laps']:.3f}, "
          f"crash rate {last['test_crash_rate']:.2f}")

"""Run case6/scripts/train_learned.mjs on Modal, several seeds and both kinds of policy at once.

    modal run case6/scripts/modal_train_learned.py --generations 600 --seeds 0,1,2

Each run is one container with 40 CPUs running the plain Node trainer on 80 threads (a Modal
CPU is a physical core: two threads per CPU measured twice the games per second of one). Results come back as
case6/data/runs/{mute,speak}_seed<k>.json (weights) and .csv (training history). They are also
kept in the Modal volume "case6-runs" in case the local command is interrupted.
"""
import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).resolve().parent.parent
CPUS = 40

image = (
    modal.Image.from_registry("node:22-slim", add_python="3.12")
    .add_local_dir(HERE / "frontend", "/repo/case6/frontend", ignore=["*.jsx"])
    .add_local_dir(HERE / "scripts", "/repo/case6/scripts", ignore=["*.py"])
    .add_local_file(HERE.parent / "package.json", "/repo/package.json")
)
app = modal.App("case6-train-learned", image=image)
volume = modal.Volume.from_name("case6-runs", create_if_missing=True)


@app.function(cpu=CPUS, memory=8192, timeout=4 * 3600, volumes={"/runs": volume})
def train(speak: bool, seed: int, generations: int):
    name = f"{'speak' if speak else 'mute'}_seed{seed}"
    cmd = ["node", "case6/scripts/train_learned.mjs", str(generations), str(seed), "--workers", str(2 * CPUS),
           "--weights", f"/runs/{name}.json", "--csv", f"/runs/{name}.csv"]
    if speak:
        cmd.append("--speak")
    proc = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"{name}: trainer exited with {proc.returncode}")
    volume.commit()
    return name, pathlib.Path(f"/runs/{name}.json").read_text(), pathlib.Path(f"/runs/{name}.csv").read_text()


@app.local_entrypoint()
def main(generations: int = 600, seeds: str = "0,1,2", kinds: str = "mute,speak", out_dir: str = ""):
    out = pathlib.Path(out_dir) if out_dir else HERE / "data" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(kind == "speak", int(s), generations) for kind in kinds.split(",") for s in seeds.split(",")]
    for name, weights, csv in train.starmap(jobs, order_outputs=False):
        (out / f"{name}.json").write_text(weights)
        (out / f"{name}.csv").write_text(csv)
        print(f"saved {name}: {csv.strip().splitlines()[-1]}")

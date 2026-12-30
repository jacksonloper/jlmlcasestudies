"""Run case6/scripts/train_learned.mjs on Modal, several seeds and both kinds of policy at once.

    modal run case6/scripts/modal_train_learned.py --generations 600 --seeds 0,1,2

Each run is one container with 40 CPUs running the plain Node trainer on 80 threads (a Modal
CPU is a physical core: two threads per CPU measured twice the games per second of one). Results come back as
case6/data/runs/{mute,speak}_seed<k>.json (weights) and .csv (training history). They are also
kept in the Modal volume "case6-runs" in case the local command is interrupted.

    modal run case6/scripts/modal_train_learned.py --selfplay --generations 500 --seeds 0,1,2

continues each of those runs by self-play (see train_learned.mjs) and writes
case6/data/runs_selfplay/{mute,speak}_sp_seed<k>.*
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
    .add_local_dir(HERE / "data" / "runs", "/repo/case6/data/runs", ignore=["*.csv"])
)
app = modal.App("case6-train-learned", image=image)
volume = modal.Volume.from_name("case6-runs", create_if_missing=True)


@app.function(cpu=CPUS, memory=8192, timeout=4 * 3600, volumes={"/runs": volume})
def train(speak: bool, seed: int, generations: int, selfplay: bool = False):
    start = f"{'speak' if speak else 'mute'}_seed{seed}"
    name = start.replace("_seed", "_sp_seed") if selfplay else start
    cmd = ["node", "case6/scripts/train_learned.mjs", str(generations), str(seed), "--workers", str(2 * CPUS),
           "--weights", f"/runs/{name}.json", "--csv", f"/runs/{name}.csv"]
    if selfplay:
        cmd += ["--selfplay", "--init", f"case6/data/runs/{start}.json"]
    elif speak:
        cmd.append("--speak")
    proc = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"{name}: trainer exited with {proc.returncode}")
    volume.commit()
    return name, pathlib.Path(f"/runs/{name}.json").read_text(), pathlib.Path(f"/runs/{name}.csv").read_text()


@app.local_entrypoint()
def main(generations: int = 600, seeds: str = "0,1,2", kinds: str = "mute,speak", selfplay: bool = False, out_dir: str = ""):
    out = pathlib.Path(out_dir) if out_dir else HERE / "data" / ("runs_selfplay" if selfplay else "runs")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(kind == "speak", int(s), generations, selfplay) for kind in kinds.split(",") for s in seeds.split(",")]
    for name, weights, csv in train.starmap(jobs, order_outputs=False):
        (out / f"{name}.json").write_text(weights)
        (out / f"{name}.csv").write_text(csv)
        print(f"saved {name}: {csv.strip().splitlines()[-1]}")

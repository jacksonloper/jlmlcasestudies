"""Run case6/scripts/forest_train.mjs on Modal, several seeds and both kinds of policy at once.

    modal run case6/scripts/modal_forest_train.py --generations 1500 --seeds 0,1,2

Each run is one container with 40 CPUs running the plain Node trainer on 80 threads. Results come
back as case6/data/forest_runs/{mute,arrows}_seed<k>.json (weights) and .csv (training history),
and are kept in the Modal volume "case6-forest-runs" in case the local command is interrupted.

    modal run case6/scripts/modal_forest_train.py --selfplay --generations 1000 --seeds 0,1,2

continues each of those runs by self-play (see forest_train.mjs) and writes
case6/data/forest_runs/{mute,arrows}_sp_seed<k>.*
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
app = modal.App("case6-forest-train", image=image)
volume = modal.Volume.from_name("case6-forest-runs", create_if_missing=True)


@app.function(cpu=CPUS, memory=8192, timeout=4 * 3600, volumes={"/runs": volume})
def train(kind: str, seed: int, generations: int, init: str = ""):
    name = f"{kind}{'_sp' if init else ''}_seed{seed}"
    cmd = ["node", "case6/scripts/forest_train.mjs", str(generations), str(seed), "--workers", str(2 * CPUS),
           "--weights", f"/runs/{name}.json", "--csv", f"/runs/{name}.csv"]
    if init:
        pathlib.Path("/tmp/init.json").write_text(init)
        cmd += ["--selfplay", "--init", "/tmp/init.json"]
    elif kind == "arrows":
        cmd.append("--arrows")
    proc = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"{name}: trainer exited with {proc.returncode}")
    volume.commit()
    return name, pathlib.Path(f"/runs/{name}.json").read_text(), pathlib.Path(f"/runs/{name}.csv").read_text()


@app.local_entrypoint()
def main(generations: int = 1500, seeds: str = "0,1,2", kinds: str = "mute,arrows", selfplay: bool = False, out_dir: str = ""):
    out = pathlib.Path(out_dir) if out_dir else HERE / "data" / "forest_runs"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for kind in kinds.split(","):
        for s in seeds.split(","):
            init = (out / f"{kind}_seed{s}.json").read_text() if selfplay else ""
            jobs.append((kind, int(s), generations, init))
    for name, weights, csv in train.starmap(jobs, order_outputs=False):
        (out / f"{name}.json").write_text(weights)
        (out / f"{name}.csv").write_text(csv)
        print(f"saved {name}: {csv.strip().splitlines()[-1]}")

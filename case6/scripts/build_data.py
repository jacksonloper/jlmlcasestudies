"""Build case6/data/walk.json for the Case Study 6 page from the recorded experiment.

Everything here is derived from files the experiment actually produced:
  experiment/results/iter_<N>.json   recorded trajectories (25 fps)
  experiment/limbs/<LIMB>/history/   the controller each author submitted each round
  data/raw/author_reports.json       excerpts of each author's end-of-round report

The second run (experiment_haiku/, with a censored haiku channel) is written to data/haiku.json
from the same kinds of files plus data/raw/haiku_censor_log.json (the censor's verdicts).

It also re-runs the simulator once with all four round-2 controllers together, to check
that the simulation is deterministic (i.e. that the best run could have been replayed).
"""
import difflib
import importlib.util
import json
import math
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parent.parent
EXP = CASE / "experiment"
sys.path.insert(0, str(EXP))
import sim  # noqa: E402

LIMBS = ["FL", "FR", "BL", "BR"]
ROUNDS = range(1, 11)


def code(limb, n):
    return (EXP / "limbs" / limb / "history" / f"iter_{n}.py").read_text()


def body_lines(src):
    """Code lines only: drop blanks, comments and docstrings so wording changes don't count."""
    out, in_doc = [], False
    for ln in src.splitlines():
        s = ln.strip()
        if s.startswith('"""') or s.startswith("'''"):
            if not (len(s) > 3 and s.endswith(s[:3])):
                in_doc = not in_doc
            continue
        if in_doc or not s or s.startswith("#"):
            continue
        out.append(s.split("  #")[0].rstrip())
    return out


def load(limb, n):
    path = EXP / "limbs" / limb / "history" / f"iter_{n}.py"
    spec = importlib.util.spec_from_file_location(f"c_{limb}_{n}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.control


reports = json.loads((CASE / "data" / "raw" / "author_reports.json").read_text())
rounds = []
for n in ROUNDS:
    d = json.loads((EXP / "results" / f"iter_{n}.json").read_text())
    frames, flip_t, contact = [], None, {l: [] for l in LIMBS}
    for f in d["frames"]:
        R = f["R"]
        if flip_t is None and R[8] < 0:
            flip_t = f["t"]
        frames.append([f["p"], R, [f["legs"][l] for l in LIMBS]])
        for l in LIMBS:
            contact[l].append(1 if f["legs"][l][3] else 0)
    last = d["frames"][-1]
    sim_to_r2 = {}
    for l in LIMBS:
        a, b = body_lines(code(l, 2)), body_lines(code(l, n))
        sim_to_r2[l] = round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 3)
    rounds.append({
        "round": n,
        "distance": d["distance"],
        "final_y": last["p"][1],
        "final_yaw": math.atan2(last["R"][3], last["R"][0]),
        "flip_t": flip_t,
        "contact": contact,          # per limb, 25 samples per second
        "similarity_to_round2": sim_to_r2,
        "reports": reports[str(n)],
        "code": {l: code(l, n) for l in LIMBS},
        "frames": frames,
    })

replay = sim.run({l: load(l, 2) for l in LIMBS}, record=False)["distance"]
print(f"round-2 controllers re-run together: {replay:+.3f} m (recorded {rounds[1]['distance']:+.3f} m)")

out = {
    "limbs": LIMBS,
    "round2_replay_distance": replay,
    "spec": (EXP / "SPEC.md").read_text(),
    "instructions": (EXP / "AUTHOR_INSTRUCTIONS.md").read_text(),
    "rounds": rounds,
}
(CASE / "data" / "walk.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote data/walk.json", (CASE / "data" / "walk.json").stat().st_size // 1024, "KB")
for r in rounds:
    print(r["round"], f"{r['distance']:+.2f}", "flip", r["flip_t"], r["similarity_to_round2"])


# ---- second run: the haiku channel (rounds 1-10), then a pole and a ball (11-20), then a craggy hill (21-30) ----
import re

HEXP = CASE / "experiment_haiku"
HROUNDS = range(1, 31)
censor = json.loads((CASE / "data" / "raw" / "haiku_censor_log.json").read_text())
hspec = (HEXP / "SPEC.md").read_text()

# Rule changes announced to the authors, quoted from SPEC.md: the section heading and its first bold sentence.
notices = {}
for m in re.finditer(r"^## NEW FROM ROUND (\d+): (.+)\n((?:.*\n)*?)(?=^## )", hspec, re.M):
    bold = re.search(r"\*\*(.+?)\*\*", m.group(3), re.S)
    notices[int(m.group(1))] = {"title": m.group(2).strip(), "body": " ".join(bold.group(1).split())}
assert sorted(notices) == [11, 13, 14, 19, 21], sorted(notices)

hrounds = []
for n in HROUNDS:
    d = json.loads((HEXP / "results" / f"iter_{n}.json").read_text())
    frames, flip_t, contact = [], None, {l: [] for l in LIMBS}
    for f in d["frames"]:
        if flip_t is None and f["R"][8] < 0:
            flip_t = f["t"]
        fr = [f["p"], f["R"], [f["legs"][l] for l in LIMBS]]
        if "pole" in f:
            fr.append(["pole", *f["pole"]])    # base, tip, fallen
        elif "ball" in f:
            fr.append(["ball", *f["ball"]])    # position, lost
        frames.append(fr)
        for l in LIMBS:
            contact[l].append(1 if f["legs"][l][3] else 0)
    last = d["frames"][-1]
    hcode = {l: (HEXP / "limbs" / l / "history" / f"iter_{n}.py").read_text() for l in LIMBS}
    # which legs changed their code (ignoring comments and docstrings) since the previous round
    changed = None
    if n > 1:
        changed = [l for l in LIMBS if body_lines(hcode[l]) != body_lines(
            (HEXP / "limbs" / l / "history" / f"iter_{n - 1}.py").read_text())]
    haiku = None
    if str(n) in censor:
        haiku = {}
        for l in LIMBS:
            written = (HEXP / "limbs" / l / "haiku" / f"after_round_{n}.txt").read_text().strip()
            c = censor[str(n)][l]
            assert c["haiku"].strip() == written, (n, l)
            haiku[l] = {"text": written, "posted": c["verdict"] == "post", "reason": c["reason"]}
    hrounds.append({
        "round": n,
        "distance": d["distance"],          # the score: with cargo, x when the cargo was lost
        "walked": d.get("walked", d["distance"]),
        "cargo": "pole" if "pole" in d["frames"][0] else "dish" if "ball" in d["frames"][0] else None,
        "hill": bool(d.get("hill")),        # rounds 21-30: the ground is the craggy hill of sim.terrain_height
        "climbed": d.get("climbed"),        # height gained on the hill, m
        "lost_t": d.get("pole_fall_t"),     # when the pole fell or the ball left, if it did
        "max_tilt": d.get("pole_max_tilt"), # peak pole lean (rad) or peak ball offset (m)
        "notice": notices.get(n),           # rule change announced before this round
        "final_y": last["p"][1],
        "flip_t": flip_t,
        "contact": contact,
        "changed": changed,
        "haiku": haiku,               # written after watching this round; None after the last
        "code": hcode,
        "frames": frames,
    })
hout = {
    "limbs": LIMBS,
    "spec": hspec,
    "instructions": (HEXP / "AUTHOR_INSTRUCTIONS.md").read_text(),
    "rounds": hrounds,
}
(CASE / "data" / "haiku.json").write_text(json.dumps(hout, separators=(",", ":")))
print("wrote data/haiku.json", (CASE / "data" / "haiku.json").stat().st_size // 1024, "KB")
for r in hrounds:
    blocked = [l for l in LIMBS if r["haiku"] and not r["haiku"][l]["posted"]]
    print(r["round"], f"{r['distance']:+.2f}", r["cargo"], "lost", r["lost_t"], "changed", r["changed"], "blocked", blocked,
          "NOTICE " + r["notice"]["title"] if r["notice"] else "")

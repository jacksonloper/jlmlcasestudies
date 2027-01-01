"""Post one round's haiku to the shared board, applying the censor's verdicts.

Usage: post_haiku.py N FL=post:reason FR=block:reason BL=... BR=...

The verdicts are the censor's (the orchestrating agent's) own judgement of each haiku's beauty.
Posted haiku go to experiment_haiku/haiku/after_round_N.md, which the limb authors read.
Verdicts and reasons are logged to data/raw/haiku_censor_log.json, which the authors never see.
"""
import json
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parent.parent
RUN = CASE / "experiment_haiku"
LOG = CASE / "data" / "raw" / "haiku_censor_log.json"
NAMES = {"FL": "front-left", "FR": "front-right", "BL": "back-left", "BR": "back-right"}

n = int(sys.argv[1])
verdicts = {}
for arg in sys.argv[2:]:
    limb, rest = arg.split("=", 1)
    verdict, _, reason = rest.partition(":")
    assert verdict in ("post", "block")
    verdicts[limb] = (verdict, reason)
assert set(verdicts) == set(NAMES)

log = json.loads(LOG.read_text()) if LOG.exists() else {}
entry = {}
lines = [f"# Haiku written after round {n}", ""]
for limb in NAMES:
    text = (RUN / "limbs" / limb / "haiku" / f"after_round_{n}.txt").read_text().strip()
    verdict, reason = verdicts[limb]
    entry[limb] = {"haiku": text, "verdict": verdict, "reason": reason}
    lines.append(f"## {limb} ({NAMES[limb]})")
    lines.append(text if verdict == "post" else "[BLOCKED by the censor: insufficiently beautiful]")
    lines.append("")
log[str(n)] = entry
LOG.write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n")
(RUN / "haiku" / f"after_round_{n}.md").write_text("\n".join(lines))
print("\n".join(lines))

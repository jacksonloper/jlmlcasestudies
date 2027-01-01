#!/bin/bash
# Usage: ./run_round.sh N  -- simulate this run's current controllers as round N and archive them.
set -e
cd "$(dirname "$0")"
N=$1
for L in FL FR BL BR; do cp limbs/$L/controller.py limbs/$L/history/iter_$N.py; done
# From round 11 on the creature carries a pole (see SPEC.md).
if [ "$N" -ge 11 ]; then export LIMB_POLE=1; fi
LIMB_RUN_DIR="$(pwd)" python3 ../experiment/sim.py $N

#!/bin/bash
# Usage: ./run_round.sh N  -- simulate this run's current controllers as round N and archive them.
set -e
cd "$(dirname "$0")"
N=$1
for L in FL FR BL BR; do cp limbs/$L/controller.py limbs/$L/history/iter_$N.py; done
# From round 11 on the creature carries a pole (see SPEC.md).
if [ "$N" -ge 11 ]; then export LIMB_POLE=1; fi
# From round 13 on the pole is harder: it counts as fallen at 0.20 rad of lean instead of 0.38.
if [ "$N" -ge 13 ]; then export LIMB_POLE_FALL=0.20; fi
# From round 14 on the pole is replaced by a ball in a dish.
if [ "$N" -ge 14 ]; then unset LIMB_POLE; export LIMB_DISH=1; fi
# From round 21 on nothing is carried and the ground is a slightly craggy hill.
if [ "$N" -ge 21 ]; then unset LIMB_DISH; export LIMB_HILL=1; fi
LIMB_RUN_DIR="$(pwd)" python3 ../experiment/sim.py $N

# FL notes

## Round 1 (no results seen yet)
Strategy: trot keyed purely off shared clock `t`.
- phase = (2.0 Hz * t + offset) mod 1; offset 0 for FL & BR, 0.5 for FR & BL (diagonal pairs).
- phase 0..0.5 = SWING (foot lifted 6 cm, moves back->front), 0.5..1 = STANCE (foot sweeps front->back, 14 cm stride).
  So FL (and hopefully BR) is in the air first, starting t=0; amplitude ramps in over 0.6 s.
- Foot trajectory in hip frame, IK with knee >= 0 (knee bends so shin points backward; hip goes negative to compensate).
- Stance leg length 0.47 m (slight crouch from 0.50). Target speed ~0.56 m/s => ~5 m if everyone matches.
- Small roll/pitch levelling (leg length +-3 cm, abd = -0.3*roll). Sign assumptions: +pitch = nose down, +roll = left side up. UNVERIFIED.

Assumptions about others (guesses): they also use a t-keyed trot with FL+BR vs FR+BL; frequency and which pair swings first are coin flips.

## What to check in round-1 results
- Gait diagram: do FL & BR contact together, opposite to FR & BL? What frequency do the others use? MATCH THE MAJORITY (frequency, phase, standing height) rather than insisting on mine.
- Torso pitch/roll/z: if the body tilts, other limbs chose a different standing height -> adapt STAND.
- If torso_rpy drifts the wrong way, the levelling sign may be wrong: remove it.
- If stable and synced: raise STRIDE (0.20+) and F (2.5-3) gradually; larger jumps risk desync with the others, so signal frequency via haiku (e.g. "two steps each second", "left-front and right-rear rise first").
- Haiku must be genuinely beautiful or it is blocked; embed hints (tempo, diagonal pairing) in real imagery.

## Round 1 results (score -0.138 m: slid slowly BACKWARD, upright, z~0.50, yaw +0.4 then back)
- Everyone already uses a 0.5 s period (2 Hz). Contact within each 0.5 s window: FR on ground ~[0,0.4),
  BL ~[0,0.2), BR only ~[0,0.1) (duty 0.27), FL ~[0.1,0.3) -- i.e. my foot touched during my SWING
  (t mod 0.5 < 0.25) and so pushed the body backward.
- Diagnosis: FR was in anti-phase with the plan. FR's haiku: "left-front, right-hind press the shore,
  then mirrors follow" = FR believed FL+BR are in STANCE first, so FR swung at the same time as me ->
  both front feet in the air together, front drops, swing feet drag backward.
- Leg lengths differed (from knee stats): BR ~0.435 mean (short; torso tipped nose-up/left-up toward BR),
  BL ~0.42, FR ~0.45, me 0.47. rpy signs look standard (+pitch nose down, +roll left up): my levelling sign OK.
- Haiku after round 1: mine (posted): 2 beats/s, FL+BR lift first. BL (posted): "Half-second heartbeat:
  front-left, back-right rise like cranes; the crossed pair answers" = agrees with me exactly.
  FR (posted): opposite phase (see above). BR: BLOCKED. Majority (FL, BL) = FL+BR SWING first at t=0.

## Round 2 change
- KEPT frequency 2 Hz and phase (FL swings for t mod 0.5 in [0,0.25)); expecting FR to flip to the majority.
- STAND 0.47 -> 0.46 (closer to others), STRIDE 0.14 -> 0.16. Nothing else.

## Next
- Check diagram: FL+BR should contact in second half of each 0.5 s window, FR+BL in first half.
  If FR did NOT flip and BL/BR did something else, follow the majority of what the diagram shows.
- If FR flipped and we go forward: raise STRIDE (0.20-0.24), keep 2 Hz (the agreed tempo; change only via haiku).
- Haiku idea if still split: restate "front-left and back-right fly on the first quarter-second".

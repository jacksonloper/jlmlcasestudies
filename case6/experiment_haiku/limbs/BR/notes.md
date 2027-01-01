# BR notes

## Round 1 (no results seen yet)
Strategy: open-loop TROT keyed off shared clock `t`, guessing the others pick the same "obvious" convention.
- phase = (t*2.0 Hz + offset) mod 1; offset 0 for FL & BR (diagonal pair), 0.5 for FR & BL.
- phase [0,0.5) = SWING (foot lifted 6 cm, moves forward); [0.5,1) = STANCE (foot sweeps backward).
  So BR (and, I assume, FL) swings FIRST at t=0. This "who swings first" choice is the biggest guess.
- Foot path in hip frame via IK: stride 0.12 m, leg length 0.45 (slight crouch, knee bends forward:
  hip<0, knee>0), abd fixed -0.08 (foot slightly outward). Stride fades in over 0.6 s.
- Nominal speed if everything matched: stride*freq/0.5 duty = 0.48 m/s -> ~4.5 m.
- No feedback used (no contact, roll, pitch). memory unused.

## What to check in results/iter_1.md
- Gait diagram: is BR in contact when FL is (trot)? Or are others doing something else (e.g. bound,
  walk with 0.25 offsets, different frequency)? If the others clearly share a frequency/phase, ADAPT TO THEM
  rather than insisting on mine -- everyone changes at once, so move only partway / toward the majority.
- If my phase is opposite to FL (FL stance while I swing), flip my offset by 0.5 -- but beware FL may
  flip too in the same round (both flipping = still wrong). Use the haiku to say what I will do
  (e.g. "back-right lifts with front-left at the even beat / on the whole second").
- If the creature pitches/falls: lower HEIGHT, shorten STRIDE, widen ABD (more negative).
- If stable and slow: raise STRIDE (0.16-0.20) and FREQ (2.5-3).
- If yawing: right legs can shorten/lengthen stride to steer (yaw>0 = turning left -> right side is
  pushing harder -> reduce my stride), could add yaw feedback from obs['torso_rpy'][2].

## Round 1 result: -0.138 m (drifted backward at ~-0.2 m/s, stayed upright, z~0.50, yaw wandered)
- Gait diagram: everyone steps at ~2 Hz. FR on ground 75%, FL 42%, BL 39%, me only 27% (short taps):
  my foot barely bore load. BL's leg is shorter than mine (knee mean 1.18), fronts about like mine.
- Haiku after round 1: MINE WAS BLOCKED ("Each second, two beats-- / dawn lifts front-left and back-right, /
  their cross-kin hold earth" -- too plain/instructional; next time more imagery, fewer left/right labels).
  FL and BL both posted the SAME convention as mine: 2 Hz, FL+BR lift first at t=0, FR+BL second.
  FR: "left-front, right-hind press the shore, then mirrors follow" -- same pairs, same 0.5 s beat, but
  maybe FR thinks FL+BR are in STANCE first. Majority = my convention, so I keep phase unchanged.
## Round 2 change
- Phase/frequency UNCHANGED (2 Hz, BR swings in [0,0.5) of the cycle starting t=0). Do not flip.
- HEIGHT 0.45 -> 0.46, STRIDE 0.12 -> 0.14, and contact feedback in stance: if foot not touching, extend the
  leg up to +0.03 m (memory["ext"]), relax slowly when touching. Goal: actually push during my stance.
- Next: check BR duty (want ~0.5 aligned with FL), and the sign of vx. If forward and stable, raise stride
  (0.18) / freq only if the haiku agree on a new beat. If still backward with a clean trot, suspect the
  stance sweep is slipping -> lower HEIGHT for everyone via haiku / reduce my stride.

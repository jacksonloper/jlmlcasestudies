# BL notes (to my future self)

## Round 1 (no results existed yet)
Strategy: open-loop **trot** keyed purely off the shared clock `t`.
- Period T = 0.5 s, `phase = (t/T + offset) % 1`; stance for phase in [0, 0.5), swing in [0.5, 1).
- My guess at the convention a sensible stranger picks: FL offset 0, BR offset 0 (diagonal partner of FL),
  FR and BL offset 0.5. So **BL swings first** (t in [0, 0.25)), and is in stance in [0.25, 0.5), etc.
  This is an ASSUMPTION. Check the gait diagram in results/iter_1.md: BL should touch down together
  with FR and alternate with FL/BR. If the others clearly use another period/phase, ADAPT TO THE MAJORITY
  rather than insisting on mine (and don't flip if it already matches 2 of 3 -- others may flip too;
  prefer staying put when it's ambiguous, change only on clear evidence).
- Foot path by 2-link IK in the hip frame: stance height 0.43 m (crouched from 0.50), stride 0.18 m
  centred under the hip, swing lift 0.07 m, knee angle positive (knee points forward, hip negative).
- abd fixed at +0.08 (slight outward splay for a left leg).
- Stride ramps in over the first 1.0 s; crouch over first 0.3 s.
- Mild heading hold: stride scaled by (1 + 0.8*yaw) clipped to +-30% (left leg strides longer if yawed
  left). Sign is a guess at what helps; if yaw drift grows in results, reconsider/flip/remove.
- Nominal no-slip speed = 0.18 / 0.25 = 0.72 m/s -> ~6.5 m ideal. Expect much less in round 1.

## What to look at / try next
- If creature fell/pitched: lower HEIGHT (0.40), shorten STEP, reduce LIFT; check pitch in trajectory.
- If upright but slow: raise STEP (0.22-0.26) and/or shorten T only if the others' periods match (look at
  the contact diagram to infer their period!). Frequency changes are risky without coordination; stride
  length and height are safe for me to tune alone.
- Back legs carry the push: could shift X_OFF slightly negative (foot behind hip) for more propulsion.
- If my foot drags in swing (contact shown during my swing half), increase LIFT.
- Servo is soft (kp 90, 35 N*m cap), so actual joint motion lags targets; compare commanded vs per-limb
  joint stats in the report.

## Round 1 RESULT: +0.84 m, rolled over at t~5 s
- Good news: contact diagram shows all four agree on trot, T=0.5: FR/BL touch at x.3-x.4 & x.8-x.9,
  FL/BR at x.0-x.2 & x.6-x.7. **Keep my timing** (BL stance = old window t mod 0.5 in [0.25,0.5)).
- Moved ~0.5 m/s until t=4, but bouncy (duties 0.09-0.35 instead of 0.5), persistent roll<0 (left side
  low), pitch>0 (nose down), yaw drifting left to +1.0, then rolled over its left side.
- My leg was the shortest (my down 0.42 vs others ~0.43-0.45 inferred from knee means) -> left-rear low.

## Round 2 changes (history/iter_2.py once archived)
- HEIGHT 0.43->0.44; duty 0.5->0.6 (stance widened symmetrically, same stance foot speed 0.72 m/s);
  LIFT 0.07->0.055; ramp 1.5 s smoothstep; X_OFF -0.01.
- Levelling feedback: leg length -= 0.6*hip_above + 0.03*rate (clip +-5 cm), hip_above =
  0.15*sin(roll) + 0.30*sin(pitch) (roll>0 = left up, pitch>0 = nose down/back up).
- abd = 0.10 - 0.6*roll - 0.05*wx (step outward when falling left), clip [-0.05, 0.45].
- Stride shrinks when max(|roll|,|pitch|) > 0.15 (down to 25% at 0.5); yaw steer gain 1.0, clip +-35%.
- Neutral crouch if |roll|>1.3 or |pitch|>1.2.
## Next: if upright for 10 s, raise V_STANCE (0.72 -> 0.9+) / stride; if levelling oscillates (roll/pitch
  flip sign each 0.5 s, growing) halve the 0.6 gain -- the other three probably added similar feedback.
  If yaw still drifts, check whether my steer sign is helping (yaw>0 => I stride longer).

## Round 2 RESULT: +4.195 m, upright all 10 s (big win; keep the round-2 structure)
- But: persistent pitch>0 (nose down ~0.1-0.2), roll<0 (left low), back feet barely touching (BL duty
  0.24, BR 0.20; fronts 0.31/0.43 with knee torque saturating 7-10%), motion in surges (vx 0.2..1.3),
  yaw drifted left to +1.8 and the creature stalled from t=8.5 (x stuck at ~4.15, FR foot planted).
- My mean leg length was again the shortest (knee mean 1.17 vs 1.0-1.06 for others).

## Round 3 changes
- Pitch-compensated foot placement: x += 0.7*down*sin(pitch) (clip -0.06..+0.08). Foot x is in the
  torso frame, so nose-down put every foot behind its hip in the world -> self-reinforcing nose dive.
- Ground-seeking: in stance with no foot_contact, memory["reach"] grows 0.005/tick (max 0.045 m) and
  extends the leg; decays slowly with contact; reset in swing. Goal: back-foot traction.
- Levelling: roll gain 0.6->0.8, pitch gain 0.6->0.3 (pitch term was shortening my already-airborne leg).
- V_STANCE 0.72->0.76, X_OFF -0.01->0, steer = yaw + 0.15*wz, clip +-0.5 (was +-0.35).
- Timing (T=0.5, duty 0.6, phase) unchanged.
## Next: check BL duty rose (target 0.4+) and pitch mean dropped. If pitch got WORSE (back pushed up),
  cut reach max to 0.02 or remove. If yaw still runs away, raise steer gain / consider abd-based steering.
  If stable all 10 s with yaw under control, push V_STANCE to 0.85-0.9.

## Round 3 RESULT: +3.989 m (slightly worse than r2's 4.195), upright all 10 s
- Path length was ~7 m but yaw jumped to ~+1.1 rad by t=2 (lurch at t=1-1.5: roll +0.33, yaw 0.19->0.81)
  and stayed 0.9-1.3, so most travel went to +y (final y=+5.75). YAW IS THE WHOLE PROBLEM NOW.
- Stride-differential steer was saturated (+0.5; left hips swing to -1.12 vs right -0.84) and did not
  bring yaw back. Pitch improved (~0.05-0.1), roll now slightly positive, BL duty 0.24->0.31.
  All duties still low (0.22-0.37): bouncy gait.

## Round 4 changes
- NEW abd sweep steering: delta = clip(0.25*yaw + 0.05*wz, +-0.15)*amp; abd += delta*(1-2s) in stance
  (foot sweeps left->right under body when yaw>0, pushing rear left => nose right), returns in swing.
- reach max 0.045 -> 0.03 (roll went positive = left side high; my extension may have contributed).
- Everything else as round 3 (timing, stride steer, levelling).
## Next: if yaw now stays near 0 -> keep, then raise V_STANCE. If yaw oscillates +/- (all four probably
  strengthened steering this round) halve sweep gain (0.25->0.12). If yaw is still stuck positive,
  raise gain/clip (0.4, +-0.25) and consider cutting stride steer clip to 0.3 (huge left strides bounce).
  If clearly worse than r2 for unclear reasons, revert toward history/iter_2.py + abd sweep only.

## Round 4 RESULT: +3.745 m, ROLLED OVER at t~4-4.5 (upside down from 5.5 s)
- Before the fall it was the best run yet: x=2.82 at t=4 (avg 0.7 m/s, surges 1.2-1.4), yaw held 0.3-0.8
  (better than r3's 1.1), y only +0.9. So steering helped but the gait got too fast/bouncy: roll flipped
  sign every 0.5 s (+-0.15..0.3), duties 0.07-0.17, then roll -0.77 (fell LEFT, my side), pitch +1.09.

## Round 5 changes (stability first; expect the others to calm down too, so only moderate)
- V_STANCE 0.76->0.72; stride-steer 0.8*yaw clip +-0.3 (was 1.0, +-0.5); abd sweep 0.18*yaw clip +-0.10.
- ABD base 0.10->0.14 (wider stance); abd roll gain 0.6->0.7, roll-rate 0.05->0.09, clip [0, 0.50].
- Levelling may extend up to 7 cm (was 5) when my corner is low; rate term 0.03->0.04.
- Swing lift shrinks to 40% when roll < -0.15 (falling to my side -> foot back down sooner).
- Tilt slow-down starts at 0.12 (was 0.15), full at 0.42.
## Next: if upright 10 s and yaw ok -> raise V_STANCE in small steps (0.76, 0.80). If it still rolls
  over, go further: HEIGHT 0.42, V 0.66, LIFT 0.045. If yaw runs away again (>1), restore sweep 0.25/0.15.
  Best-scoring full-upright code is history/iter_2.py (4.195); r4 structure was faster but fell.

## Round 5 RESULT: +1.779 m (worst since r1), flipped over its RIGHT side at t~1.5-2.5
- t=0.5-1.0: roll -0.15 (left low, as always at start), vx already 1.26; then roll shot to +0.74 by
  t=1.5 with yaw +1.36 -> upside down by 3.5 s. Left-side legs overreacted to the initial left dip
  (my abd hit 0.45-0.50, FL's 0.53; my leg could extend 7 cm) and threw the body over to the right.
  LESSON: all four stack roll feedback; my r5 "stronger roll correction" was the wrong direction.

## Round 6 changes (back toward r2 gains, keep pitch-comp + small steering)
- V_STANCE 0.72->0.68; ABD 0.14->0.12; abd = ABD - 0.4*roll - 0.06*wx, clip [0.02, 0.32] (was 0.7/0.09,
  max 0.50); levelling roll gain 0.8->0.5, clip -0.035..+0.045 (extension max 3.5 cm, was 7); reach max
  0.02; swing-lift cut when rolling left only to 60%; stride steer 0.7*yaw clip +-0.25; abd sweep
  0.15*yaw clip +-0.08; tilt slow-down back to r2 (0.15/0.35).
## Next: if upright 10 s -> DON'T touch roll gains; only nudge V_STANCE up (0.72, 0.76) and steering if
  yaw > 1. If it still flips early, go to exact history/iter_2.py (best upright: 4.195) with V 0.66.
  The initial left dip (roll ~-0.13 at t=0.5) appears every round; tolerate it, don't fight it hard.

## Round 6 RESULT: +1.402 m, flipped at t~2.5-3 (roll +0.38 at 1.5, yaw ran to +2.2, then over)
- Same early signature as every round (roll -0.14 @0.5, -0.22 @1.0, swings + @1.5 with yaw jumping +),
  vx 1.0 at t=1 (faster than nominal: it falls forward, pitch +0.18..0.56). Duties 0.06-0.17.
- r3..r6 (all my additions: pitch-comp, reach, abd sweep, retuned gains) never beat r2. The system is
  chaotic; nothing I add alone is verifiable.

## Round 7 change: controller.py = EXACT copy of history/iter_2.py (the 4.195 m, 10-s-upright code)
- Rationale: the sim looks deterministic, so if all four revert to their r2 code we get 4.195 again;
  r2 is the obvious Schelling point after two flips in a row. No tweaks on purpose.
## Next: if r7 ~4.2 and upright -> others reverted too; make at most ONE tiny change (e.g. steer clip
  0.35->0.4 since r2 stalled from yaw +1.8 late) or none. If r7 still flips, others did not revert:
  stay on iter_2 code anyway but lower V_STANCE to 0.64 and LIFT to 0.045 (calmer), nothing else.

## Round 7 RESULT: -0.658 m, upright all 10 s but yaw ran away to the RIGHT (-1.0 by t=2, -2.5 by t=7)
- Others clearly did NOT revert to r2 (different early trajectory). x reached +1.46 at t=5, then the
  creature, facing backwards, marched back past the origin. roll -0.2..-0.7 (left low), BR duty 0.16.
- My stride steer was saturated (-0.35) and useless once |yaw|>1: the gait keeps walking "body-forward".

## Round 8 changes (iter_2 base kept: same timing/levelling/abd-roll gains)
- Replaced stride-steer with WORLD-FRAME stride: desired hip velocity in torso frame =
  R(-yaw)*(V,0) + w_des x r_hip, w_des = clip(-2*yaw - 0.3*wz, +-1.5); stance foot moves opposite
  (x stride = vxb*DUTY*T, lateral stride via abd offset = vyb*DUTY*T/down; low-passed, vx clip +-0.95,
  vy clip +-0.45). Small yaw ~ old steer (+30% stride at yaw 0.5); big yaw -> my leg side/back-steps
  toward world +x instead of marching off-course. V_STANCE 0.72->0.68.
## Next: if yaw stayed small and upright -> keep, maybe V 0.72. If the lateral abd sweep seems to
  destabilise roll (abd swinging, roll flips), cut vy clip to 0.25. If yaw oscillates +-, halve w_des gain.
  For the FINAL round prefer minimal changes to whatever was best among r8/r9.

## Round 8 RESULT: -1.076 m, upright, but yaw ran away RIGHT again (-0.8 @2.5, -1.7 @4, kept spinning)
- Fast start (x=1.44 @2.5, vx 1.4 @1.5), nose dive pitch +0.5 @2-2.5, then spin; walked backwards after.
- Steady posture: roll ~-0.3, pitch ~+0.2 => corner heights FL -10 cm, FR -2, BL +2, BR +10 cm.
  BR duty 0.14 (0.16 in r7) -> right-rear gives no push -> left side out-pushes -> RIGHT yaw. My
  world-frame steer had the right signs (leg back-stepped when facing backwards) but BL duty 0.26 lost.
- Planar argument: BR corner height = FR + BL - FL, so RAISING my corner lifts BR off the ground.

## Round 9 changes (r8 code +3 small things, all aimed at lowering the rear / BR traction / less nose-dive)
- HEIGHT 0.44->0.425; levelling roll term halved (was extending my leg ~3 cm at roll -0.3);
  pitch-comp foot placement back (x += 0.5*down*sin(pitch), clip -0.03..+0.07; r3 had it, pitch improved).
- World-frame steering, timing, abd unchanged.
## Next (FINAL round): if r9 better & BR duty up -> keep as is (maybe nothing). If worse/flipped,
  go back to history/iter_8.py or iter_2.py; minimal changes only.

## Round 9 RESULT: -0.040 m, flipped over its right side at t~2.5-3 (roll -0.46 @1.0, then +0.99 @2.5, yaw -1.5)
- Lower rear (HEIGHT 0.425) made the early left dip WORSE (-0.28 @0.5 vs -0.13 in r2). All duties 0.06-0.10.

## Round 10 (FINAL) change
- controller.py = bit-exact history/iter_2.py behaviour (V 0.72, HEIGHT 0.44, stride steer) as long as
  |yaw| has never exceeded 1.0 (unit-tested: zero output difference vs iter_2 on random obs). If the others
  also revert to their r2 code the sim should replay the 4.195 m run up to t~8.5 (where r2 stalled at yaw>1).
- Once |yaw| > 1.0 (latched in memory["lost"]), the r8 world-frame stride takes over (leg side/back-steps
  toward world +x) -- only matters when the run is already going off-course.

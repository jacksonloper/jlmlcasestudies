# FR notes

## Round 1 (written blind, no results yet)
Strategy: open-loop trot keyed off shared clock `t`, foot trajectory in hip frame + 2-link IK.

Conventions I GUESSED the others would share (verify against the gait diagram in results/iter_1.md!):
- Period T = 0.5 s (2 Hz). phase = (t/T + offset) % 1.
- Diagonal pairs: FL & BR offset 0.0; FR & BL offset 0.5.
- phase < 0.4 = swing, rest = stance -> FL/BR lift first at t=0, FR (me) starts in stance
  and first lifts at t = 0.25 s.
- If the diagram shows the others use a different period or FR lifts at the same time as FL or BR,
  CHANGE MY TIMING to fit the majority (match their period first; it matters most).

Parameters: stride 0.14 m, body lowered to hip-foot 0.45 m (0.50 = straight), swing lift 0.07,
abd -0.08 (foot slightly outward for FR), 0.4 s ramp-in from standing.
Knee config: knee >= 0, hip negative (thigh forward, shin back). Nominal ~ hip -0.45, knee +0.9.
Expected speed if all cooperate: stride/stance time = 0.14/0.3 ~ 0.47 m/s -> ~4.5 m.

Small attitude feedback in stance: down += clamp(0.10*roll + 0.15*pitch, +-0.02), assuming
roll>0 = right side low, pitch>0 = nose low. UNVERIFIED sign; remove or flip if results suggest trouble.
If |roll| or |pitch| > 1 rad, I just stand still.

## What to try next
- Look at the contact diagram: is FR's foot contact pattern matching my intended stance (phase 0.4-1.0)?
- If upright and stable: increase STRIDE (0.18-0.22) and/or shorten T only if others also have that period.
- If yaw drift/sideways drift: bias my stride (longer on the right turns the body left).
- If pitching/falling: lower body (DOWN 0.42), reduce stride, widen abd.
- Servo is soft (kp 90, 35 Nm cap): expect sag; check joint stats vs targets.

## Round 1 RESULT: +0.84 m, fell over
- Walked to x=1.67 by t=4.5 (so ~0.4 m/s while upright), but body persistently leaned LEFT (roll -0.15..-0.2)
  and nose-down, yawed left (+0.5..+1.0), then rolled over to the left at t~5 and lay upside down.
- Right feet barely touched (FR duty 0.15, BR 0.09; FL 0.35). FL was the loaded corner.
- Everyone seems to use period ~0.5 s and same knee config (hip ~-0.5, knee ~+1.0, height ~0.43-0.45). Kept my timing.
- Sign conventions CONFIRMED from report: roll>0 = right side low, pitch>0 = nose low, yaw>0 = turned left.

## Round 2 changes
- Same T=0.5, offset, SWING=0.4. DOWN 0.45->0.43, LIFT 0.07->0.06, STRIDE 0.14->0.16, ABD_OUT -0.08->-0.14 (wider).
- Added feedback: abd = ABD_OUT - clamp(0.5*roll + 0.06*wx) (falling right -> foot out; falling left -> foot in);
  stance leg length += clamp(0.15*roll + 0.20*pitch, +-0.04); stride scaled by 1 - clamp(0.6*yaw + 0.08*wz, +-0.4)
  (yaw steering); stride reduced when tilt > 0.25 rad.
- Next: if still falling, check which side/when; if stable, raise STRIDE (0.20+). If yaw oscillates or reverses
  sign, the others probably added yaw steering too -> halve my yaw gain. Same for roll gains if roll oscillates.

## Round 2 RESULT: +4.20 m, stayed upright (big improvement)
- Reached x=4.17 by t=8.5 (bursts of ~1 m/s), then yaw ran away to +1.6..+1.8 (turned left) and x stalled for the
  last 1.5 s. Yaw also wandered to +0.7 at t=5 and t=7. Persistent nose-low pitch (+0.1..0.2) and left-low roll (-0.2).
- Contact duties low (0.2-0.43; FR highest): bouncy gait, but it works. Everyone still at 0.5 s period.
- Lesson: YAW (left turn) is the main loss now; my yaw gain (0.6, clamp +-0.4) was too weak.

## Round 3 changes (only yaw + small pitch tweak; gait timing/stride unchanged)
- Stride scale = 1 - clamp(0.9*yaw + 0.10*wz, -0.7, 1.15) (can go slightly negative when badly turned left).
- NEW abd sweep: sweep = clamp(0.30*yaw + 0.03*wz, +-0.13); stance abd += sweep*(2s-1), swing returns. (yaw>0 -> foot
  sweeps toward +y in stance -> front of body pushed right.)
- DOWN 0.43->0.44, pitch gain on stance leg length 0.20->0.28 (clamp -0.04..+0.05) to fight nose-low.
- Next: if yaw now oscillates / goes negative (others also added steering), halve yaw gains (0.9->0.45, sweep 0.30->0.15).
  If yaw is fine and upright: raise STRIDE 0.16 -> 0.19. If it fell, revert to history/iter_2.py.

## Round 3 RESULT: +3.99 m, upright, but yaw STILL ran to +1.0..+1.2 from t=1.5 on (ended +2.07), y=+5.75
- Path length ~7 m: creature walks along its heading (~1 rad left), so straightening yaw is worth ~+3 m.
- Yaw jumped 0.19->0.81 between t=1.0 and 1.5 (with a roll +0.33 stumble), then sat near +1.1, which is exactly where
  my stride scale hit ~0 -> my steering was saturated and still only balanced the left-turn bias. Left legs take huge
  strides (hip -1.1..+0.16) with low duty (0.24-0.31). Roll now slightly positive, pitch nose-low ~+0.08.

## Round 4 changes (yaw only; gait timing/stride/height unchanged)
- yerr = clamp(1.3*yaw + 0.15*wz + 0.6*yi, -0.8, 1.35), yi = clamped (+-0.6) integral of yaw (rad*s) in memory.
- sweep = clamp(0.50*yaw + 0.05*wz + 0.2*yi, +-0.22); abd clamp widened to -0.52..+0.20.
- Next: if yaw oscillates/goes negative -> drop integral first, then gains back to iter_3 values. If yaw holds
  near 0 and upright -> raise STRIDE 0.16 -> 0.19. If it fell -> revert to history/iter_2.py (best, 4.20 m).

## Round 4 RESULT: +3.75 m but FELL at t~4.2 (reached 3.74 m in 5 s, ~1 m/s; would have been ~7 m if upright)
- Yaw better (0.35-0.8 instead of 1.1) -> yaw steering helps, keep it. But roll alternated sign every 0.5 s sample
  (-0.31,+0.16,-0.20,+0.15,-0.15,+0.17,-0.77): a ~1 s roll rocking that grew, then rolled over LEFT with nose dive
  (pitch +1.09). Contact duties tiny (0.07-0.17): very bouncy. Left legs take huge strides (hip -1.06..+0.3).
- Guess: collective roll feedback too strong/badly phased (all four added it), plus my foot nearly stalling
  (stride scale ~0.2) and sweeping under the body (abd actual up to +0.34) at 1.2 m/s.

## Round 5 changes (gait timing/stride/height unchanged)
- roll->abd is placement only: computed in swing (0.35*roll + 0.05*wx, clamp -0.15..+0.28), latched in stance.
- stance leg length: 0.15*roll + 0.015*wx + 0.28*pitch, clamp -0.06..+0.05 (added roll-rate damping).
- yaw: same gains/integral, but yerr clamp -0.6..0.8 (stride never < 20%), sweep clamp +-0.15, abd max +0.12.
- Next: if upright and yaw < 0.5 -> raise STRIDE 0.16 -> 0.19 (body already moves ~1 m/s, my stance foot only 0.53).
  If it fell again the same way -> go back toward history/iter_2.py roll handling with iter_5 yaw caps, lower DOWN to 0.42.
  If yaw got worse (>1) but upright -> restore yerr clamp upper to 1.1.

## Round 5 RESULT: +1.78 m, FELL at t~1.5-2.5 (worst since round 1)
- vx already 1.26 m/s at t=1.0 (whole creature much more aggressive than iter 2's ~0.6), then roll +0.74 (fell RIGHT)
  with yaw jumping 0.21 -> 1.36 -> 2.62, rolled onto back. Left feet nearly never touched (FL duty 0.03, BL 0.05),
  my FR foot was planted continuously t=0.9-1.6 (body toppled over it). Left legs' abd targets up to +0.57.
- Trend: 4.20 (r2) -> 3.99 -> 3.75 -> 1.78. Every round of added feedback (mine and others') made it worse.

## Round 6 changes: REVERT to history/iter_2.py (best), single tweak
- controller = iter_2 exactly (DOWN 0.43, no sweep, no integral, continuous roll->abd 0.5*roll+0.06*wx, pitch 0.20),
  except yaw->stride: 1 - clamp(0.8*yaw + 0.08*wz, -0.4, 0.6) (was 0.6, +-0.4).
- Next: if upright for 10 s, change ONE small thing per round at most (e.g. yaw clamp upper 0.6 -> 0.8 if yaw still
  drifts > +1). Do NOT re-add abd sweep / yaw integral / latched placement (iters 3-5 all regressed).
  If it still falls with this near-iter_2 code, the others are the cause; keep this and don't over-correct.

## Round 6 RESULT: +1.40 m, FELL at t~2.5-3 (even with my near-iter_2 code -> not only my feedback's fault)
- vx 1.0 m/s at t=1.0 again; roll +0.38 at 1.5 (right low), nose-low pitch growing 0.17->0.56, yaw 0.43->1.15->2.2,
  then rolled over right. My FR foot planted continuously t=1.4-2.3 again (same as iter 5); left feet duty 0.06-0.07.
  Left legs stride hugely (hip -1.08..0), mine only -0.81..-0.02 with stride scaled to 40% by yaw steering.
- Diagnosis: at ~1 m/s my short/stalled stride (0.16 * 0.4) makes FR a brake/pivot; body vaults over it forward-right.

## Round 7 changes (one idea: don't brake)
- Base stride = clamp(vfwd_lowpassed * 0.3 s, 0.16, 0.28) (vfwd = torso vel along heading; filter alpha 0.15).
- Yaw->stride milder: 1 - clamp(0.6*yaw + 0.08*wz, -0.25, 0.35) (stride never < 65%).
- Stance leg extension clamp upper 0.04 -> 0.06. Everything else = iter_6/iter_2.
- Next: if upright -> keep, maybe raise max stride / yaw gain slightly. If fell forward-right again -> also shift foot
  centre forward with speed (x offset +0.03..0.05) and lower DOWN to 0.41. If it got too fast/unstable because of longer
  strides -> cap base stride at 0.20. Still do NOT re-add abd sweep / yaw integral.

## Round 7 RESULT: -0.66 m, but UPRIGHT all 10 s (first time since iter 3). Lost to YAW: turned RIGHT this time
- vx ~1.0 till t=1.5, then roll -0.70 (left low) stumble at t=2 and yaw 0.17 -> -1.0, later spiralled to -2.8
  (walked a clockwise circle, y=-3.1). Roll persistently left-low (-0.2..-0.5), pitch nose-low +0.1..0.3.
- My fault in part: yaw<0 only lengthened my stride 25%, AND my tilt rule (|roll|>0.25 -> stride down to 30%)
  shortened the right side exactly when left-low -> fed the right turn. Speed-tracked stride seems OK (no fall).

## Round 8 changes (yaw only)
- yaw->stride: 1 - clamp(0.8*yaw + 0.08*wz, -0.5, 0.45) (up to 150% when turned right, 55% when turned left).
- Tilt stride-cut now only above 0.5 rad, floor 60%. Final stride capped at 0.32 m.
- Next: if upright and yaw stays within +-0.5 -> keep as is for the final rounds (maybe max base stride 0.28->0.30).
  If yaw now oscillates/flips left (others also fixed) -> gain 0.8 -> 0.6, clamp -0.35..0.4. If it fell -> back to
  history/iter_7.py with only the tilt-rule change. Still no abd sweep / yaw integral.

## Round 8 RESULT: -1.08 m, upright, but yaw spun RIGHT again (-0.8 at t=2.5, -1.7 by 4, then full circle backward)
- Stronger yaw->stride did not prevent it. Real cause looks like a NOSE-DIVE: t=1.3-2.6 both BACK feet were in the air
  the whole time, pitch +0.5 nose-low, roll -0.3; my FR foot planted continuously t=1.9-2.6 and the body pivoted
  clockwise about it. vx peaked 1.4 m/s at 1.5. BR knee mean 0.85 (longer leg) vs my 1.14 -> rear rides higher than front.

## Round 9 changes (pitch only; yaw/stride logic = iter_8)
- DOWN 0.43 -> 0.455 (taller front), stance pitch gain 0.20 -> 0.35 (clamp -0.04..+0.04, down capped 0.495).
- Foot centre x shifted forward: +0.015 + clamp(0.12*pitch, -0.015, 0.05) (nose-low -> foot further ahead).
- Next (FINAL round): if upright and pitch smaller/back feet touching -> keep as is. If nose-up/rear dragging or it fell
  backward -> DOWN back to 0.44 and x shift 0. If anything got worse with no clear cause -> history/iter_2.py is the
  best-scoring code (4.20 m) though the others have changed since. Still no abd sweep / yaw integral.

## Round 9 RESULT: -0.04 m, FELL at t~2.5 (rolled over RIGHT after yaw -1.5)
- Roll went left-low immediately (-0.28 at 0.5 s, -0.46 at 1.0) - new; my taller front-right leg (DOWN 0.455 + pitch
  extension) probably tipped the body toward the short BL leg (BL knee mean 1.25). Pitch was small though. Duties 0.06-0.10.

## Round 10 (FINAL) changes
- Back to iter_8 (upright in rounds 7-8) with mild leftovers: DOWN 0.44, pitch gain 0.25 (clamp -0.04..+0.05),
  fixed foot-forward shift +0.01 (no pitch-dependent shift). Yaw/stride logic unchanged from iter_8.

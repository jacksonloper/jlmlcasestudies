# BR notes

## Clock convention I use (unchanged since round 1 -- DON'T change, others match it)
FREQ 2.0 Hz, p = (2*t + offset) mod 1, offsets FL 0, BR 0, FR 0.5, BL 0.5; stance centred on p=0.25
(i.e. BR/FL on ground around t = 0.125 mod 0.5, FR/BL around t = 0.375 mod 0.5).
Foot path in Cartesian space + IK, knee bent backward (hip<0, knee>0).

## Round 1: score +0.84 m (flipped over at ~5.5 s; had reached x=1.67 at 4.5 s)
Code: 50% duty trot, stride 0.16, height 0.44, lift 0.06, abd 0.08.
Results: gait diagram shows FR and BL touching every 0.5 s in sync with each other (t~0.4 mod 0.5)
=> others DO run a 2 Hz trot with my phase convention. All limbs' mean hip/knee imply stance
height ~0.42-0.44 and similar abd (~0.06-0.08). So timing/height agree; problem was stability:
very bouncy (contact duty FL .35, FR .15, BL .20, BR .09), roll drifted negative + pitch positive
(= body tipped onto FL corner, my BR corner high and airborne), yaw drifted +0.5..1.1 (left turn),
then rolled over. Speed while upright was ~0.4-0.6 m/s.

## Round 2 changes (result unknown yet)
- stance duty 0.5 -> 0.62, same phase centre; foot speed 0.60 m/s (stride = 0.186 m).
- abd 0.08 -> 0.14 (wider), height 0.43, lift 0.055.
- "reach": if in stance phase but no contact, extend leg up to +0.05 m (integrator in memory).
- levelling: leg length += clip(-0.5*dz - 0.03*dzdot, +-0.05), dz = my corner height from
  roll/pitch (dz = 0.3*sin(pitch) - 0.15*sin(roll)); high corner shortens, low corner pushes.
- yaw steer: stride *= clip(1 - 0.8*yaw, 0.6, 1.3). Stride fades to 0 for tilt 0.25 -> 0.55 rad.

## What to check next round
1. Did it stay upright 10 s? If not: which corner went low; consider lower height (only if
   others' joint stats show they lowered too), more abd, smaller stride/lift.
2. BR contact duty should be ~0.5+. If still tiny, raise REACH_MAX / check my height vs others
   (compute down = .25cos(h)+.25cos(h+k) from each limb's mean hip/knee in the stats).
3. If oscillating in roll/pitch (everyone adding feedback at once -> too much gain), halve
   K_LEVEL / steer gain. If yaw still drifts, raise steer gain.
4. Only once stable for 10 s: raise FOOT_SPEED (0.8, 1.0) -- keep 2 Hz and phase fixed.

## Round 2 RESULT: +4.195 m, upright all 10 s (big win: keep structure)
Problems seen: (a) yaw drifted left: +0.5..0.8 from t=4.5, +1.8 by t=9 => x stalled at 4.1-4.2 from
t=8.5 (walking sideways). (b) body persistently roll<0, pitch>0 = FL corner low, my BR corner high;
BR contact duty only 0.20 (BL 0.24, FL 0.31, FR 0.43). Front knees torque-saturate 7-10% (front sags).
Speed while straight ~0.7-1.0 m/s. All limbs' stats still imply ~same height/2 Hz trot.

## Round 3 changes (result unknown yet)
- Yaw: yawerr = clip(yaw + 0.15*wz, +-1); stride *= clip(1 - 1.1*yawerr, 0.35, 1.4) (was 0.8 gain,
  0.6..1.3). NEW abd sweep in stance: abd goes from -0.14+sw to -0.14-sw over stance,
  sw = clip(0.25*yawerr, +-0.10) (rear foot swept toward -y pushes rear left => yaw right).
- Reach: rate 0.3->0.6 m/s, max 0.05->0.07. Levelling never shortens a stance leg that is airborne.
- FOOT_SPEED 0.60 -> 0.70. Everything else (clock, duty 0.62, height 0.43, lift) unchanged.

## Check next round
- Yaw: if it now oscillates (everyone added steering) halve gains (1.1->0.6, sweep 0.25->0.12);
  if sign looks wrong (yaw runs away faster) suspect the abd sweep first and remove it.
- BR duty should rise above 0.3. If the body is still FL-low/BR-high it's mostly front sag; I can't fix
  it alone -- don't lower my height unless front stats show they raised theirs.
- If stable & straight: FOOT_SPEED 0.85.

## Round 3 RESULT: +3.989 m (slightly worse than r2), upright all 10 s, path length ~7 m but heading wrong
Yaw ran away LEFT even faster: +0.8 at t=1.5 (with a roll +0.33 jolt), then sat at +1.0..1.3 all run,
+2.0 at end; final y=+5.75. So speed is fine (~0.7 m/s along the heading); heading is the whole problem.
My steer was saturated at its floor (0.35) nearly all run and still didn't turn it => too little authority.
Front legs showed big abd excursions (FL target up to +0.60, FR down to -0.50) = they steer with abd.
BR duty still 0.22 (FL .24, BL .31, FR .37); everyone hops. Re-derived abd-sweep sign: it is correct.

## Round 4 changes (result unknown yet)
- steer = clip(1 - 1.4*yawerr, -0.5, 1.4): stride may go NEGATIVE (pivot) for yaw > ~0.7.
- yawerr = clip(yaw + 0.20*wz + yi, +-1.2); yi = slow integral of yaw (0.4/s, clip +-0.25, memory["yi"]).
- abd sweep clip 0.10 -> 0.13. Speed 0.70, clock, duty, height, reach, levelling unchanged.

## Check next round
- If yaw now oscillates +/- (all four boosted steering): gain 1.4->0.9, floor -0.5->0, drop integral.
- If yaw still pinned left with my stride negative: steering via stride is not the lever; problem is
  probably a front limb's abd steering sign. Then go back to round-2 controller (history/iter_2.py,
  best score) with FOOT_SPEED 0.6 and only mild steering.
- If straight: raise FOOT_SPEED to 0.85.

## Round 4 RESULT: +3.745 m but FLIPPED at ~4.5-5.5 s (was at x=3.75 by 5.5 s => ~0.9 m/s, fastest yet)
Heading was much better (yaw +0.35..0.8, y only +0.9 at 4 s) but roll oscillated +-0.15..0.3 from t=1,
then roll -0.77 at t=4.0, pitch +1.09 at 4.5, rolled over onto FL side. Everyone boosted steering at once
(front abd targets +0.60 / -0.52) and speed (vx 1.0-1.4). BR contact duty tiny (0.07 over 10 s, ~0.13
while upright); body still FL-low / BR-high. My foot (0.7 m/s * reduced steer) was much slower than the
body (1.2 m/s) => braking when it landed (nose-down pitch moment).

## Round 5 changes (result unknown yet)
- Steering calmed: gain 1.4->1.0, range 0.25..1.3 (NO negative stride), integral removed,
  yaw-rate term 0.20->0.15, abd sweep 0.25/clip .13 -> 0.20/clip .08.
- Stance foot speed = clip(0.95 * lowpassed forward speed, 0.70, 0.95) (memory["vlp"]); stride clip +-0.30.
- Levelling may shorten up to 0.08 (was 0.05) when my corner is high; extension limit still 0.05.
- Clock, duty 0.62, height 0.43, lift, reach unchanged.

## Check next round
- If upright 10 s and straighter than r2: keep; maybe V_MAX 1.05.
- If flipped again: go to history/iter_2.py structure (best upright run) + this round's mild steering,
  fixed FOOT_SPEED 0.6, and drop speed matching.
- If yaw ran away left again (like r3): steering gain back up to 1.2, floor 0.1 (still no reverse).

## Round 5 RESULT: +1.779 m, FLIPPED at ~1.5-2.5 s (worst since r1)
vx hit 1.26 m/s by t=1.0, then roll +0.74 & yaw +1.36 at 1.5 s, rolled over by 2.5 s. Trend r2->r5:
every round everyone added speed/steering and it got worse (4.20, 3.99, 3.75, 1.78). Speed matching
(mine and probably others') is positive feedback on speed -- do NOT reintroduce.

## Round 6 changes (result unknown yet)
- REVERTED to history/iter_2.py (best, only clean upright run): FOOT_SPEED 0.60 fixed, reach 0.05 @0.3 m/s,
  levelling +-0.05, no abd sweep, no speed matching.
- Only difference from r2: steer = clip(1 - 0.9*clip(yaw + 0.10*wz, +-1), 0.5, 1.3) (r2: 1-0.8*yaw, 0.6..1.3).

## Check next round
- If upright 10 s and ~4 m+: keep it; change at most ONE small thing (e.g. FOOT_SPEED 0.65, or steer gain
  1.0 if yaw still drifts left late in the run). Do not add new mechanisms; rounds 3-5 showed that four
  authors all adding things at once destabilises it.
- If still flipping early although I am back at r2: others are too fast; keep my r2 code, maybe widen
  ABD_OUT to 0.18 and lower LIFT to 0.045 for stability. Don't chase their speed.

## Round 6 RESULT: +1.402 m, FLIPPED at ~2.5-3 s even though I was back on the r2 controller
vx 1.01 m/s at t=1.0 (others still fast), roll -0.22 -> +0.38 (t=1.5), yaw ran left +1.15 at 2.0, +2.2 at 2.5,
rolled over by 3.0. All duties tiny (.06-.17): creature hops. So my r2 code alone does not restore r2.

## Round 7 changes (result unknown yet)
- Stability only, on top of r6: ABD_OUT 0.14->0.17, LIFT 0.055->0.045, levelling extension limit 0.05->0.07,
  NEW roll catch: abd goes further outward by clip(0.5*(roll+0.15*wx), 0, 0.15) when body tips to the right
  (roll>0 = right side low; verified sign in unit test: roll +0.3 -> abd -0.32). FOOT_SPEED 0.60, steering unchanged.

## Check next round
- If upright 10 s: keep exactly; at most FOOT_SPEED 0.65. If still flipping: it is the others' speed; keep
  this, maybe catch gain 0.7 / yaw steer gain 1.1. Never add speed matching or negative strides.

## Round 7 RESULT: -0.658 m. Upright all 10 s (first time since r3) but heading lost to the RIGHT
Near-fall at t=2.0 (roll -0.70 = left side low, yaw kicked to -1.0); after that yaw drifted -1 -> -2.8 and the
creature walked backward in x (was +1.46 at 5 s). vx still 1.0 m/s at t=1-1.5. Body still FL-low/BR-high
(roll -0.2..-0.5, pitch +0.1..0.3); BR duty 0.16 (FL .48, FR .37, BL .28) => my steering has little grip.
Mean leg length from stats: FL .40, FR .42, BL .415, BR .436 (I was the tallest leg). Others' abd now biased
(probably over-corrected the old left drift); they will likely re-correct in r8.

## Round 8 changes (result unknown yet)
- Heading-aware stride: steer = clip(fwd - 0.9*yawerr, 0, 1.5), fwd = clip(1.6*cos(yaw), 0, 1) (was
  clip(1-0.9*yawerr, 0.5, 1.3)). Identical near yaw 0; when facing sideways/backward I stop marching forward
  but still take turn-only strides toward heading 0. Never negative.
- Contact: REACH_MAX 0.07, reach rate 0.5 m/s, retracts 0.3 m/s while touching (soft landing), levelling
  never shortens an airborne stance leg, down clip 0.49. HEIGHT 0.43 -> 0.42 (closer to the others).
- FOOT_SPEED 0.60, clock, duty, abd 0.17, roll catch unchanged.

## Check next round
- If upright and heading held (|yaw|<0.5): keep exactly for r9/r10; at most FOOT_SPEED 0.65.
- If BR duty rose but the body bounced/flipped more: undo the reach change (REACH_MAX 0.05, rate 0.3).
- If yaw still runs away: the cos(yaw) fade at least limits damage; keep it. Final round: be conservative.

## Round 8 RESULT: -1.076 m. Upright 10 s, heading lost to the RIGHT again (nose-dive stumble at t=2.0, pitch +0.53,
FR planted 0.6 s, yaw -0.8 -> -1.3 -> wrapped through pi; walked backward from 4.5 s). vx peaked 1.40 at t=1.5.
BR duty 0.14 (FL .42 FR .39 BL .26): my r8 reach changes did NOT give contact. Body still roll -0.2..-0.36,
pitch +0.1..0.3. Others' mean leg length ~0.415, mine 0.455 and still airborne.
Insight: world-down in the body frame is (sin(pitch), -sin(roll), ..) = forward and to the LEFT when left-low/nose-down,
but my abd was -0.17..-0.32 (outward right) => ~0.5 rad off vertical, wasting ~6 cm of reach.

## Round 9 changes (result unknown yet)
- Gravity-aligned leg: abd = -0.17 - 0.8*(roll + 0.08*wx), clip [-0.50, +0.28] (replaces the one-sided roll catch);
  foot x += clip(0.7*down*tan(pitch), -0.08, 0.10). Everything else identical to r8 (FOOT_SPEED 0.60, clock, duty,
  reach, levelling, cos(yaw) heading-aware stride).

## Check next round (r10 is FINAL: be conservative)
- If BR duty rose (>0.25) and score/heading improved: keep exactly.
- If BR duty rose but it flipped / pitched nose-down harder (my push lifting the rear): halve K_ROLL/K_PITCH (0.4/0.35)
  or revert to history/iter_8.py.
- If nothing changed: keep; heading is decided by the others' speed (vx 1.4 stumble) and abd steering.

## Round 9 RESULT: -0.040 m, FLIPPED at ~2.5-3 s over the RIGHT side (roll -0.46 at 1.0 -> +0.04 at 2.0 -> +0.99 at 2.5)
yaw again went right (-0.5 at 1.0 s, -1.5 at 2.5). BR duty 0.06: gravity alignment gave no contact. Likely my
fault in part: with roll<0 my abd went inward (+0.2, foot under the body), so when the body swung back to the
right there was no support on my side. Gravity-aligned abd/pitch shift = bad idea, do not reuse.

## Round 10 (FINAL) changes
- Reverted to history/iter_8.py (upright 10 s in r7/r8); only change: outward-only roll catch limit 0.15 -> 0.22.

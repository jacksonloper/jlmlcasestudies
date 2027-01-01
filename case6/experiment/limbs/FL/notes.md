# FL notes

## Round 1 (blind) -> 0.84 m, flipped over at ~5.3 s
Mine: clock trot, phase=(2.0*t) mod 1, stance = phase [0,0.55), stride 0.18, height 0.44, lift 0.07, foot-space + IK.
What the report showed:
- GOOD: all four limbs use ~2 Hz and FR/BL are anti-phase to FL (FR touches at 0.4,0.9,1.4...). Everybody uses a
  similar crouch (hip ~-0.5, knee ~+1.0). DO NOT change FREQ or phase offset.
- Walked ~0.4 m/s for 4.5 s (x=1.67), then yaw reached +1.1, roll -0.6, and it rolled over onto its LEFT side.
- Throughout: roll ~ -0.2 (left down), pitch ~ +0.2 (nose down), yaw steadily positive (turning left), y drifting +.
  I.e. the body leans onto the FL corner. FL contact duty 0.35 overall (~0.7 while upright, touching even in swing),
  BR only 0.09 (in the air). FL foot dragging during swing = brake on front-left = left yaw.
- Sign conventions CONFIRMED by this: pitch>0 nose down, roll<0 left side down (my leveling sign was right, just weak).

## Round 2 changes (all feedback-based, so harmless if others fix the lean themselves)
- Leveling gain 0.5 -> 1.0, stance extension clip up to +5.5 cm; in swing, extra lift (up to +4 cm) when FL corner low.
- LIFT 0.07 -> 0.085, DUTY 0.55 -> 0.58, X_OFF 0 -> +0.02 (foot slightly ahead to prop the nose).
- abd roll catch: abd = 0.07 + clip(-1.3*roll (0.6 if roll>0) - 0.06*wx, -0.15, 0.45).
- Steering: stride *= 1 + clip(0.5*yaw + 0.3*y, +-0.3).
- Expected that BR/BL authors lengthen/lower their legs (BR was airborne) and others add yaw correction too.

## What to check next round
1. Did it stay upright 10 s? If roll/pitch now lean the OTHER way (roll>0, pitch<0), reduce X_OFF to 0 and K to 0.7.
2. If yaw oscillates or goes negative, everyone added steering: cut my steer gains in half.
3. If stable: raise STRIDE (0.22, then 0.26) one step per round; keep FREQ 2.0 unless the gait diagram shows the
   others moved (then follow the majority: FL in phase with BR, anti-phase with FR/BL).
4. If still falling: lower HEIGHT to 0.40, DUTY 0.65, STRIDE 0.14.

## Round 2 result -> 4.195 m, upright all 10 s (big win; keep the round-2 structure)
- Still leans on FL corner (roll ~-0.15, pitch ~+0.12) but survivable. All duties low (0.2-0.43): bouncy trot.
- Main loss = YAW: oscillates with growing amplitude (peaks +0.15@2s, +0.69@5s, +0.79@7s, +1.66@9s) and x STALLS at each
  peak (2.0-2.5, 6.5-7.0, and 8.5-10.0 completely: ~1 m lost). vx between stalls is 0.8-1.3 m/s.
- My knee: tracking err 0.22, saturated 10% (FL carries the load).

## Round 3 changes
- Steer: yerr = 0.6*yaw + 0.25*lowpass(wz) + 0.1*y (was 0.5*yaw+0.3*y), clip +-0.5 (was 0.3). Rate damping is the key new bit.
- New abd sweep in stance: amplitude clip(0.4*yerr, +-0.10) rad, foot moves toward +y through stance when yaw>0
  (pushes front of body to -y => yaw torque negative). If yaw gets WORSE/diverges faster next round, this sign is wrong: remove it.
- STRIDE 0.18 -> 0.20, X_OFF 0.02 -> 0.03.

## What to check next round
1. Yaw: if |yaw| stays < 0.4 -> good, raise STRIDE to 0.23. If yaw oscillates faster/larger (everyone added gain):
   halve P (0.3) but keep the wz damping; drop the sweep.
2. If fell over: revert to history/iter_2.py and only add the wz damping term.
3. Lean reversed (roll>0, pitch<0)? then X_OFF back to 0.0-0.02.

## Round 3 result -> 3.989 m (slightly worse), upright. y = +5.75 !
- Yaw jumped 0.19 -> 0.81 between t=1.0 and 1.5 (roll +0.33 then), then LOCKED at ~+1.1 rad for 6 s, 1.9 at the end.
  The creature walked diagonally at ~0.78 m/s path speed: with heading held at 0 this would be ~7 m. Yaw is everything.
- Stride steering (me + BL lengthened strides, hip min -1.12) evidently did NOT correct yaw, even saturated. Hypothesis:
  contact is brief (duty 0.24) and mostly at touchdown, so a longer forward reach brakes instead of pushing.
- Lean is now mild (roll ~0 to +0.15, pitch ~+0.08). FL knee saturated 7%.

## Round 4 changes
- Steer only extends the REARWARD end of the stance (centre shifts back by 0.5*STRIDE*max(steer,0)); clip 0.35; y gain 0.1->0.05.
- abd stance sweep is now the main yaw actuator: 0.5*yerr, clip +-0.20 rad (was 0.4, 0.10).
- Everything else unchanged (FREQ 2, DUTY 0.58, STRIDE 0.20, HEIGHT 0.44).

## What to check next round
1. If yaw stays small: raise STRIDE to 0.23. If yaw now goes NEGATIVE/oscillates: halve sweep gain (0.25, clip 0.12).
2. If yaw still runs away positive as fast or faster: the sweep sign is wrong or useless -> set sweep 0, and try the
   opposite stride idea (steer>0 => SHORTER forward reach only, no rear extension), or revert to history/iter_2.py.
3. If it fell (roll): sweep clip back to 0.10.

## Round 4 result -> 3.745 m, FELL (rolled over LEFT at ~4.0-4.5 s; roll -0.77 @4.0, upside down by 5.5)
- Before the fall it was the fastest yet: x=2.82 at t=4 (vx 0.8-1.4), y only +0.9, yaw 0.35-0.8 (better than iter 3's 1.1 lock).
  On pace for ~7 m. So speed is fine; ROLL stability is now the limiter. Roll rocked +-0.15..0.3 at ~1 Hz and grew.
- Duties tiny (FL .17, FR .15, BL .17, BR .07): very bouncy. Suspect my two-sided abd sweep put the FL foot INSIDE nominal
  at touchdown whenever yaw>0 (always) -> narrower left support -> left roll.

## Round 5 changes (stability first, keep speed)
- abd sweep one-sided (abd_sw >= 0 always: touchdown at nominal & sweep out for yaw>0), gain 0.5->0.35, clip 0.20->0.12.
- Roll-rate damping: leveling term now uses sin(roll)+clip(0.08*wx,+-0.2); abd catch rate gain 0.06->0.09.
- Everything else as iter 4 (STRIDE 0.20, rear-only stride steer clip 0.35).

## What to check next round
1. Upright 10 s? If yes and yaw < 0.5: raise STRIDE to 0.22. If yaw locks >1 again: sweep gain back up to 0.5 (still one-sided).
2. If it fell again by roll: revert to history/iter_2.py + only the wz damping (iter 2 is the only 10 s-upright fast run), HEIGHT 0.42.
3. If everyone slowed down and score < 4: restore iter-4 stride settings but keep the one-sided sweep.

## Round 5 result -> 1.779 m, FLIPPED OVER TO THE RIGHT at ~1.5 s (worst since iter 1)
- t=1.0: roll -0.15, vx 1.26 (fastest start yet). t=1.5: roll +0.74, yaw +1.36; upside down by 2.5 s.
- FR was on the ground continuously 0.9-1.6 s while FL/BL were in the air: the left side was thrown UP.
- Pattern in iters 2-5: roll is negative at t~1.0 then snaps positive at 1.5 (+0.10, +0.33, +0.16, +0.74). Trend since
  iter 2: every round faster at t=1 (vx .79, .94, 1.16, 1.26) and less stable. Scores 4.2 -> 4.0 -> 3.7 -> 1.8.
  The group's added complexity has only hurt. My one-sided sweep did not cause a left fall, but did not help either.

## Round 6 changes: REVERT to history/iter_2.py (STRIDE 0.18, X_OFF 0.02, plain symmetric stride steer, no abd sweep)
- plus only: steer = 0.5*yaw + 0.15*lowpass(wz) + 0.2*clip(y) (clip 0.3); roll-rate damping in stance extension
  (sin(roll)+clip(0.08*wx)); stance shortening clip -0.04 -> -0.07 so FL gives way when the left side is high.

## What to check next round
1. If upright 10 s and ~4 m+: change ONE thing only (STRIDE 0.18 -> 0.20). Do not re-add the abd sweep.
2. If it flips right again at ~1.5 s: reduce my push when roll<0 (abd gain 1.3 -> 0.8, extension clip +0.055 -> +0.035).
3. If it falls left: keep iter-2 values exactly (undo the -0.07 clip).

## Round 6 result -> 1.402 m, FLIPPED RIGHT again (roll -0.22 @1.0 -> +0.38 @1.5 -> over by 3.0 s; yaw +1.15 @2.0)
- Reverting to iter 2 on my side was not enough (others changed too; vx 1.0 at t=1). Duties tiny (FL .07).
- NEW DIAGNOSIS (fits all 6 runs): samples at t=0.5 and 1.0 are the END of FL swing; body is always leaning on the FL
  corner then (roll -0.13/-0.2..-0.3, pitch +0.1/+0.2). So FL foot lands EARLY (contact at 0.9-1.0 in the diagram, before
  the clock's stance at 1.0), reaching forward on a stiff leg, then I extend +5.5 cm and splay: the body VAULTS over FL.
  Brake at front-left => yaw + (always the sign of the runaway); left side thrown up => roll + snap, FR stuck on ground.
  Also explains iter 3: longer forward reach for yaw>0 made yaw worse.

## Round 7 changes (all feedback; identical to iter 6 when the foot lands on time)
- Early-touchdown latch: in swing, s>0.5, t>0.6, foot_contact -> stop reaching/extending, sweep foot back at stance speed.
- Stance starts from the last commanded (x, d) (memory px/pd); leveling extension eased in over first 30% of stance.
- Softer low-corner push: extension clip +0.055 -> +0.04, abd roll gain 1.3 -> 1.0. Swing extra lift clip .04 -> .06.
- Steer: yaw>0 lengthens only the REAR end of the stance; forward reach only ever shrinks (steer<0).
- Unchanged: FREQ 2, DUTY .58, STRIDE .18, HEIGHT .44, X_OFF .02.

## What to check next round
1. Is roll at t=1.5 still snapping positive / yaw running +? If yes and FL contact still begins before x.0/x.5 marks:
   go further - X_OFF 0.02 -> -0.01, LIFT 0.085 -> 0.10, extension clip +0.04 -> +0.02.
2. If it now falls LEFT/forward onto FL (roll<0, pitch>0 growing): the latch makes FL too soft -> floor the latched d at
   HEIGHT-0.04 and restore extension clip 0.055.
3. If upright 10 s: change nothing structural; STRIDE 0.18 -> 0.20 at most. Final rounds: prefer stability.

## Round 7 result -> -0.658 m, upright all 10 s but SAGGED onto FL corner and spun RIGHT
- Vault/right-flip is gone (roll at 1.5 = -0.32, not +), but overcorrected: roll -0.3..-0.7, pitch +0.2..0.3 throughout,
  FL duty 0.48 (BR 0.16), yaw -0.25@1.5 -> -1.0@2.0 -> -2.5 by 7 s, so it walked backwards in world x. x=1.14 at t=2 (fast start).
- Cause on my side: latched leg stayed SHORT (d=min(pd,HEIGHT) kept the swing lift) + softer push => FL too soft;
  FL loaded and sweeping back while BR is in the air = yaw negative.
- So iter 6 (stiff) flips right / yaw +, iter 7 (soft) sags left / yaw -. Truth is in between.

## Round 8 changes (midpoint between iter 6 and 7)
- Latch kept, but latched d re-extends to HEIGHT at 0.4 m/s (+0.008/tick). Stance ease-in 30% -> 20%.
- Extension clip +0.04 -> +0.05; abd roll gain 1.0 -> 1.15.
- Steer clip [-0.3,0.3] -> [-0.6,0.3]: for yaw<0 FL stride shrinks up to 60% (gain unchanged 0.5).

## What to check next round
1. Upright + yaw small: change NOTHING for the final rounds (maybe STRIDE 0.20).
2. Still sagging left / yaw negative: extension clip 0.055, abd gain 1.3, latched d target HEIGHT+0.02.
3. Flips right / yaw + again (as iter 5/6): go back toward iter 7 softness (clip 0.04, abd 1.0) but keep the re-extend.

## Round 8 result -> -1.076 m, upright 10 s, but yaw ran away NEGATIVE again (-0.8@2.5, -1.7@4, wrapped through pi) 
- Path speed is fine (0.8-1.4 m/s until t=2: x=1.22; later ~0.9 m/s BACKWARDS in world x). Heading is the whole score.
- Still sagging on FL: roll -0.2..-0.36, pitch +0.1..+0.5 (nose dive at t=2.0-2.5, FR stuck down 1.9-2.5), FL duty .42, BR .14.
- FL knee tracking err 0.24 rad, saturated 9%: the servo sags under load => leg ~2-3 cm shorter than commanded.
- Stride steering saturated (-0.6) and still did not hold yaw. Differential stride has NEVER held yaw in 8 rounds.

## Round 9 changes
- Firmer (notes option 2): extension clip .05 -> .055, abd roll gain 1.15 -> 1.3 (latch + re-extend kept).
- Stance knee load compensation: knee target -= lowpass(clip(0.5*(knee_actual - prev_target), 0, 0.12)) while in contact.
- Re-added abd stance sweep as yaw actuator, now CENTRED (abd += amp*(2s-1) in stance, returns in swing), so the mean
  splay/support width is unchanged (iter 4's version narrowed support). amp = clip(0.4*yaw + 0.2*wzf, +-0.14) rad.
  Sign: yaw>0 -> foot sweeps toward +y in stance. (iter 4 with this sign had the best yaw before falling for roll reasons.)
- Stride steer unchanged (0.5*yaw + 0.15*wzf + 0.2*y, clip [-0.6, 0.3]).

## What to check next (final) round
1. Yaw held (|yaw|<0.5) and upright: CHANGE NOTHING for round 10.
2. Yaw oscillating with growing amplitude (everyone added yaw gain): halve sweep (0.2*yaw, clip 0.08), keep the rest.
3. Flipped right early (roll + snap at ~1.5 s, like iters 5/6): FL too stiff -> remove knee compensation, clip .05, abd 1.15
   (= iter 8 + sweep). 
4. Yaw still runs away the same sign as before and faster: sweep sign wrong -> set amp 0 (history/iter_8.py).
5. Best-ever run is history/iter_2.py (4.2 m) but the others have changed since; reverting alone (iter 6) did not restore it.

## Round 9 result -> -0.040 m, FLIPPED RIGHT at ~2.5 s (roll -0.46@1.0 -> +0.04@2.0 -> +0.99@2.5), yaw -0.5 by t=1, slow start (x=.19@1s)
- Firmer FL + knee compensation + centred abd sweep did not help. Seven rounds of added feedback (by all four) only hurt:
  4.2, 4.0, 3.7, 1.8, 1.4, -0.7, -1.1, -0.04.

## Round 10 (final): controller.py = history/iter_2.py byte-for-byte logic (only the docstring line differs)
- Rationale: iter 2 is the only fast, 10 s-upright run and the obvious common fallback for all four authors in the last round.
  No extras (iter 6 = iter 2 + extras flipped).

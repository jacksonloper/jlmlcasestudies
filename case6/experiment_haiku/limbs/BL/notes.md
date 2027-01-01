# BL notes

## Round 1 (no results seen yet)
Strategy: open-loop trot keyed purely off the shared clock `t`.
- Frequency 2 Hz (PERIOD 0.5 s), phase = (t/0.5) % 1. Guess: the "roundest" choice strangers pick.
- Diagonal pairing: FL+BR swing in first half of cycle, FR+BL swing in second half.
  => BL is in STANCE for phase [0,0.5), SWING for [0.5,1). (Reasoning: FL is "first" limb, so it
  lifts first; BL is diagonal to FR.)
- Foot path in hip frame via IK: stance height 0.43 (crouch from 0.50 in first 0.3 s), step 0.18 m,
  lift 0.07 m, amplitude ramps in over 0.6 s. Knee positive (knee forward). abd fixed +0.06 (splay out).
- No feedback used (obs ignored). Nominal speed if all agree: 0.18/0.25 s = ~0.7 m/s -> ~7 m.

Assumptions about others: same 2 Hz clock trot, similar crouch height (~0.4-0.45). UNVERIFIED.

## What to check in results/iter_1.md
- Gait diagram: do FR and BL share timing? Are FL/BR opposite? If the others use another period
  (look at contact stripe spacing), ADOPT THE MAJORITY period/phase rather than insisting on mine.
- Torso pitch/height: if back sags or the nose dives, adjust STANCE_DOWN to match the front.
- If yawing/drifting in y, left/right stride mismatch -> compare with BR hip ranges in joint stats.
- If stable: raise STEP (0.22-0.26) and/or frequency; add pitch/roll feedback only if needed.
- Haiku: use it to convey "2 Hz, diagonal pairs, FL+BR lift first" in beautiful imagery
  (censor judges beauty only; e.g. two heartbeats per second, crossed pairs like dancers).

## Round 1 result: -0.138 m (upright, shuffled backward, yawed)
- All limbs appear to use a 0.5 s period already. Contact duty low (BL 0.39, BR 0.27, FL 0.42, FR 0.75):
  phases disagreed, body bounced. In the diagram FL and BL touched in the same window (phase ~0.2-0.6),
  i.e. FL was NOT opposite to me in round 1.
- Haiku after round 1: FL: "two beats each second, dawn lifts front-left and back-right, the others at
  dusk" (= my convention exactly). FR: "half a second's tide, left-front right-hind PRESS the shore, then
  mirrors follow" (same period, but OPPOSITE phase: FL+BR stance first). BR: blocked. Mine (posted):
  "Half-second heartbeat: / front-left, back-right rise like cranes; / the crossed pair answers."
- Reading: 2 of 3 visible say FL+BR LIFT in first half of each 0.5 s cycle; I expect FR to conform.

## Round 2 change
- Kept clock/phase unchanged (BL stance phase [0,0.5), swing [0.5,1), period 0.5 s). Do NOT flip unless
  the haiku majority clearly moves to "FL+BR press first".
- STANCE_DOWN 0.43 -> 0.445 (others' knee means imply ~0.44-0.45; torso rode at z=0.50), LIFT 0.07 -> 0.06,
  to get firmer contact. STEP still 0.18.
## Next
- Check diagram: FR+BL stripes aligned, FL+BR opposite? If yes and moving forward, raise STEP to 0.22+.
- If still going backward with agreed phases, suspect feet slipping/bouncing: lower frequency feel by
  longer stance duty (0.6) or smaller lift. Next haiku: restate "FL+BR rise first" and hint at stride length.

## Round 2 result: +7.849 m (upright, ~1.0 m/s steady, but yaw drifts to -0.38, y=-1.35)
- Trot is synchronised: FR+BL stripes aligned, FL opposite. BR duty only 0.35 (brief touches), hip/knee
  ranges smaller than the rest -> right rear pushes weakly -> veer right.
- Haiku after round 2: FL "keep the heartbeat's pace; back-right, linger on the earth; wake curls
  rightward". FR "pulse holds true, river bends rightward; each paw, steer it straight". Mine (posted):
  "Same heartbeat, long strides / right hind, linger on the earth / we lean right like reeds". BR blocked
  again (BR's haiku have never been posted; it only hears us).
- Reading: everyone keeps 0.5 s clock and phase. FR hints all should steer (yaw feedback); BR likely fixes contact.
## Round 3 change
- Clock/phase unchanged. STEP 0.18 -> 0.21. Added mild yaw steering: stride amplitude scaled by
  1 + clip(0.4*yaw, +-0.15) (left leg shortens when yawed right). Kept small because all four may steer at once.
## Next
- If straight and stable: STEP 0.24+, maybe stance duty tweaks. If yaw oscillates/overshoots left, cut YAW_GAIN.
  If worse than 7.85, revert to history/iter_2.py (step 0.18, no steering).

## Round 3 result: -0.552 m (spun to yaw +1.8, wandered, flipped at ~9.5 s)
- All four added steering/changes at once -> massive over-correction (yaw went POSITIVE, FR/BR duty 0.13/0.20).
- Haiku after round 3 (all four posted, BR's first): unanimous "return to the second dawn" = revert to round-2
  controllers. FL: "then turn but one leaf"; FR: "changed by but a breath" (they may keep a tiny tweak).
  BR: "step in old footprints". Mine: "We all turned at once / walk again the second dawn / paws as they were then."
## Round 4 change
- controller.py = exact copy of history/iter_2.py (STEP 0.18, no yaw steering). Only the docstring differs.
## Next
- Expect ~7.8 m if all reverted. If so, change ONE small thing only (e.g. STEP 0.18 -> 0.20), NO yaw feedback
  unless the haiku agree on a single limb doing the steering. Say in the haiku what small thing I change.
- If round 4 is bad although I reverted, someone else did not revert: keep iter_2 code and say so in the haiku.

## Round 4 result: +7.435 m (all reverted; upright, ~1.0 m/s, but yaw drifts to -0.71, y=-2.39; speed decays 1.0 -> 0.85)
- Gait clean: FR+BL aligned, FL+BR opposite, duties 0.46-0.54. Only remaining problem is the steady right veer.
- Haiku after round 4: FL "left paws hold; right paws alone reach one breath longer". BR "left bank, rest; the right
  bank's reeds lean longer in wind". FR BLOCKED (but FR reads the board). Mine (posted): "left hind alone trims its
  stride; three paws, keep your song" -- this CONFLICTED with the other two (I offered to steer; they said right side steers).
- Reading: 2 of 3 visible say LEFT HOLDS, RIGHT LENGTHENS. I yield to the majority to avoid double correction (round 3 lesson).
## Round 5 change
- NONE. controller.py is identical to iter_2/iter_4 code (STEP 0.18, no steering); only the docstring differs.
## Next
- If veer is fixed/reduced (right side lengthened): keep holding; in the haiku confirm "left holds" and, if straight,
  propose everyone lengthen stride together by a small named amount (e.g. "one thumb") for more speed.
- If it now veers LEFT (yaw positive): right over-lengthened; still hold, say so in haiku (right paws ease back half).
- If unchanged (~7.4, yaw ~-0.7): the right side deferred to my haiku. Then trim BL STEP 0.18 -> 0.16 and say clearly
  in the haiku who moves. Never add yaw feedback unless a haiku consensus names exactly one steerer.

## Round 5 result: +8.044 m (best so far; upright, steady ~1.03 m/s; yaw -0.40, y=-1.54: veer roughly halved)
- I held; the right side lengthened a bit (FR hip range grew). Gait clean, duties 0.47-0.53.
- Haiku after round 5: FL "right paws, one more breath of reach; left paws, keep your song". FR "still the current leans
  rightward; right paws, one breath more". BR "the stream bends right more softly; right reeds lengthen, slow".
  Mine was BLOCKED ("Straighter runs the stream / left paws rest; right paws, once more / one breath longer reach") --
  harmless, it said the same thing as the other three. Lesson: censor wants imagery, not instructions with semicolons.
- Reading: unanimous. Left holds, right lengthens another small step.
## Round 6 change
- NONE. controller.py is the iter_2/4/5 code (STEP 0.18, no steering); only the docstring differs.
## Next
- If yaw is near 0 and score >= 8: keep holding; in the haiku propose that ALL four lengthen stride together by a small
  equal amount (front and back, left and right alike) for speed. Only then raise my STEP 0.18 -> 0.20.
- If it now veers LEFT (yaw positive): right overshot; still hold and say "right paws ease back half a breath".
- If still veering right with a similar score: keep holding, repeat "right one breath more". Do NOT trim BL unless
  the board names the left side to move. Never add yaw feedback (round 3 disaster).
- Late rounds (9-10): prefer no change at all if the score is at its best; the final round matters most.

## Round 6 result: +8.345 m (best so far; upright, steady ~1.08 m/s; yaw -0.24, y=-0.56: veer nearly halved again)
- I held; right side lengthened again (FR hip target min -0.87 vs my -0.73). Gait clean, duties 0.47-0.52.
- Haiku after round 6: FR "stream runs almost straight now; each paw, one grain more" (suggests ALL lengthen a tiny bit).
  BR "right bend grows gentle; right reeds, one more breath". FL BLOCKED. Mine (posted): "Farther still we run / the
  stream leans right like soft reeds, / right paws, half a breath".
- Reading: 2 of 3 visible (BR + me) still say right-only lengthens; FR alone proposes everyone adds "a grain". FL unknown.
## Round 7 change
- NONE. Same iter_2/4/5/6 code (STEP 0.18, no steering); only the docstring differs. Reason: a lone "grain" on BL adds
  ~nothing to speed but pushes the veer back rightward if FL holds; holding left has worked three rounds running.
## Next
- If yaw near 0 (|yaw| < 0.1) and score >= 8.3: veer solved. Then propose in haiku that all four lengthen together by a
  named small amount, and raise STEP 0.18 -> 0.19 only if the board agrees (at least 2 others say "all"). In rounds 9-10
  prefer no change at all if the score is at its best.
- If it veers LEFT now (yaw positive): right overshot; hold, say "right paws ease back half a breath".
- If still right: hold, "right paws, half a breath more". Never add yaw feedback (round 3 disaster).
- Haiku tip: imagery + dashes gets posted; bare instructions with semicolons got blocked (round 5).

## Round 7 result: +7.869 m (worse; upright; now veers LEFT: yaw +0.13..0.2, y=+1.60)
- I held. Right side overshot: BR contact duty collapsed 0.52 -> 0.34 (sparse brief touches, knee mean 0.77 = rides
  higher), FR duty 0.47 -> 0.43; FL also changed slightly (its hip target range shifted a little).
- Haiku after round 7: FL "stream leans left; wade back to the sixth dawn's ford, still as a heron". BR "we reached past
  the farther bank; sixth dawn's footprints wait". FR BLOCKED. Mine BLOCKED ("Now the stream leans left / walk again the
  sixth dawn's path, / paws as they were then") -- same message as the two posted, so no harm.
- Reading: consensus to revert everyone to round-6 controllers (8.345 m, slight right veer yaw -0.24).
## Round 8 change
- NONE. Code is identical to iter_6 (= iter_2 code: STEP 0.18, no steering); only the docstring differs.
## Next
- If round 8 ~8.3 m with mild right veer: round 6 state is restored. For rounds 9-10 HOLD; haiku should say "stay, change
  nothing" (or at most "right paws a quarter breath"). Do not risk the final round; BL should not change at all.
- If round 8 is poor: someone did not revert; keep holding and repeat "sixth dawn" in the haiku.
- Haiku tip: my blocked ones (rounds 5, 7) were plain/derivative or reused an old line ("paws as they were then").
  Posted ones had a fresh concrete image (cranes, reeds). Use a new image each time.

## Round 8 result: +8.345 m (identical to round 6: everyone reverted; upright, ~1.08 m/s, yaw -0.24, y=-0.56)
- Haiku after round 8 (all four posted): unanimous "change nothing". FL "let no paw stir the still pond; snow holds each
  footprint". FR "let no paw trouble the drift". BR "four herons stand in the stream, no feather stirring". Mine: "Sixth
  dawn found again / frost keeps every paw print whole; / let no step be moved".
## Round 9 change
- NONE. Code identical to iter_8 (= iter_2 code: STEP 0.18, no steering); only the docstring's first line differs.
## Next (round 10 = final)
- If round 9 is again ~8.345 m: CHANGE NOTHING for the final round; haiku should again say "hold still" with a fresh image.
- If round 9 differs, someone moved: still hold BL as is (this code is the agreed baseline) and say "sixth dawn" again.
- Haiku tip: fresh concrete image + dash gets posted (cranes, reeds, frost); reused lines/plain instructions got blocked.

## Round 9 result: +8.345 m (identical to rounds 6 and 8: nobody changed anything; upright, yaw -0.24, y=-0.56)
- Haiku after round 9 (all four posted): unanimous "stir nothing". FL "moon unbroken on the pond; breathe, and stir nothing".
  FR "the moon lies whole in the well; lower no bucket". BR "last crossing: four herons wade in their own footprints".
  Mine: "Twice the same far shore / moon rests whole on the still lake; / let no ripple wake".
## Round 10 (final) change
- NONE. Code identical to iter_9 (= iter_2 code: STEP 0.18, no steering); only the docstring's first line differs.
  Expect +8.345 m again if all four held.

## Round 10 result: +8.345 m (final no-pole round, unchanged). NEW RULES rounds 11-20: pole on the back, score = x when pole falls.
- pole_preview.md (round-10 code + pole): pole FELL at 0.88 s (score +0.254). The fall is purely the start-up lurch:
  lean swings up to 0.4 in the first 2 s, but from 3 s on the steady trot keeps lean < 0.1 rad. So steady gait is fine.
- Haiku after round 10 (all four posted, unanimous): "a reed on our back", same heartbeat/old footprints, but start slowly:
  FL "strides unfurl like ferns: three slow breaths", FR "rise slow as mist for three breaths", BR "three slow breaths
  before we wade; then the old ford's beat", mine "six soft heartbeats swell to stride". Read: ~3 s gentle ramp, then old gait.
  (BR might instead stand still for 3 s then start; unclear.)
## Round 11 change
- Gait, clock, STEP 0.18 unchanged. Amplitude ramp: linear 0.6 s -> smoothstep over 3.0 s. Crouch 0.50->0.445: 0.3 s -> smoothstep 1.5 s.
## Next
- Look at the pole lean table: if it survives 10 s (expect ~6.5-7 m), hold; maybe later shorten the ramp slightly, ALL together,
  only by haiku consensus. If it still falls early, see which direction (forward/left) and when; lengthen ramp (4-5 s) or slow
  crouch more, and say so in the haiku. If it falls at the moment someone starts abruptly (~3 s), ask for a softer swell.
- obs has pole_lean / pole_lean_rate; no feedback used yet (round 3 lesson: simultaneous feedback over-corrects).

## Round 11 result: +7.712 m (pole stayed up all 10 s; largest lean 0.24 at t=2.3 s, mostly sideways, during the ramp; <0.1 after 3.5 s)
- Steady gait identical to round 10 (~1.08 m/s, yaw -0.24). The only loss vs 8.345 is the slow 3 s start (~0.6 m).
- Haiku after round 11: FR "wake half a breath sooner, then the same far shore". BR "half a breath sooner: five heartbeats of mist"
  (= 2.5 s). Mine (posted): "ferns unfurl in two slow breaths, nothing more" (= 2.0 s). FL BLOCKED.
- Reading: majority says ramp 3.0 -> 2.5 s, nothing else. I yield to 2.5 s.
## Round 12 change
- RAMP 3.0 -> 2.5 s (smoothstep). Crouch (1.5 s), gait, STEP 0.18 all unchanged. No feedback.
## Next
- If pole still up and score ~7.9-8.0 with max lean < ~0.30: propose another half breath (2.0 s), all together, via haiku.
  If max lean > 0.32: hold at 2.5. If the pole fell: revert to RAMP 3.0 (history/iter_11.py) and say "eleventh dawn" in the haiku.
- From about round 17 on, stop shortening: hold the best surviving setup for the final round (20).
- Haiku tip: "The reed ..." opening with a dash + fresh image was posted in rounds 10 and 11.

## Round 12 result: +8.119 m (pole up all 10 s, max lean 0.21). THEN RULES CHANGED: from round 13 the pole falls at 0.20 rad (was 0.38).
- hard_pole_preview.md (round-12 code, new limit): pole FELL at 2.30 s, score +0.650. Lean peaks are all start-up: 0.18 at 0.6 s
  (sideways, during the crouch), 0.20 at 1.8 s, 0.21 at 2.3 s (forward-back, end of ramp). Steady trot lean <= 0.05. Round 11 (3 s ramp)
  peaked 0.24, so a longer ramp is not guaranteed to help monotonically; there is little margin.
- Haiku after round 12: FL "sink like dusk, unfurl the ferns across four slow breaths". FR "four slow breaths of mist to wake, then the
  stream we know". Mine (posted): "kneel through three breaths, swell through five". BR BLOCKED.
- Reading: majority = 4 s ramp, same steady gait. I yield to 4 s for the stride (matching ramps matters more than my 5 s).
## Round 13 change
- RAMP 2.5 -> 4.0 s (smoothstep). CROUCH_T 1.5 -> 3.0 s. Gait, clock, STEP 0.18 unchanged. No feedback.
## Next
- Expected if pole survives: ~7.2-7.4 m. If it survives with max lean < ~0.15: hold, or at most propose half a breath sooner, all together.
- If it still falls: look at WHEN and which direction. Fall in first 1 s sideways = crouch -> slower crouch (or sink less);
  fall near the end of the ramp forward-back = ramp -> ask for 5-6 breaths, or a lower steady speed is NOT needed (steady lean is tiny).
- If ramps look mismatched (yaw/roll wobble during start-up), ask in the haiku for one number explicitly ("four breaths, all paws").
- From about round 17 on, stop tuning: hold the best surviving setup for round 20.
- Haiku tip: "The reed ..." opening + dash + fresh nature image has been posted four rounds running.

## Round 13 result: +7.164 m (pole up, max lean 0.16). THEN RULES CHANGED AGAIN: pole gone; from round 14 a BALL IN A DISH
## (rim 0.09 m, natural freq ~0.7 Hz, almost no friction); score = x when the ball leaves. obs: ball_pos, ball_vel, ball_lost.
- dish_preview.md (round-13 code + dish): ball LEFT at 4.08 s, score +1.586. Not only the start: in the steady trot the ball keeps
  swinging 0.07-0.10 m (mostly fore-aft, ~1.4 s period; vx wobbles 0.91-1.16 and yaw -0.22..-0.36 on the same slow beat, near the
  ball's resonance). So the steady gait itself must get gentler.
- Haiku after round 13: BR "same heartbeat, but half the stride, ferns unfurling slow". Mine (posted, "A pearl in a bowl—" opening):
  "same heartbeat, but half the stride, four breaths". FR "step small, and chase where it rolls" (= small steps + probably ball
  feedback on FR). FL BLOCKED.
- Reading: consensus = same 0.5 s clock, HALF stride, slow ramp. FR may add feedback; I add none (round 3 lesson).
## Round 14 change
- STEP 0.18 -> 0.09. Everything else identical to iter_13 (RAMP 4.0, CROUCH_T 3.0, LIFT 0.06, no feedback).
## Next
- Expect ~3.5-4 m if the ball stays all 10 s. If it stays with peak distance < ~0.06: propose a slightly longer stride all together
  (e.g. "two thirds of the old stride" = 0.12). If it still leaves: look at when/direction. Fore-aft slow swing in steady state =
  the vx/yaw beat (front/back or left/right stride mismatch?) -> ask all to match exactly / go smaller still; during the ramp ->
  longer ramp. If the result looks over-corrected/erratic, someone's feedback is fighting: ask to "chase nothing".
- From about round 17 on, stop tuning: hold the best ball-keeping setup for round 20.

## Round 14 result: +0.069 m (ball LEFT at 1.84 s, during start-up; creature walked 4.09 m by 10 s, yaw -0.12, steady vx ~0.57)
- Ball swung diagonally at ~0.7 s period (its resonance) with growing amplitude from t=0.6 s; torso roll rocked -0.03/+0.08 and
  vx hit 0.23 at t=1.0 s. The dish preview (round-13 code) stayed < 0.05 m over the same 2 s, so the start got ROUGHER: almost
  certainly other limbs' ball feedback ("chase where it rolls") pumping the ball. My controller had no feedback.
- Post-loss ball table is not informative about the steady half-stride gait (ball is outside the dish).
- Haiku after round 14: FL "The chased pearl leapt out - let it sleep; no paw pursue, small steps through still mist". BR "Chased, the
  dewdrop fled - hold the leaf level and still; small steps, windless pond". Mine (posted): "The pearl fled our chase - let no paw
  follow its roll; small steps, four slow breaths". FR BLOCKED (FR was the likely chaser; it reads the board too).
- Reading: unanimous = remove all ball feedback, keep small steps.
## Round 15 change
- NONE in behaviour (docstring only). STEP 0.09, RAMP 4.0, CROUCH_T 3.0, LIFT 0.06, no feedback. Avoid over-correcting while others revert.
## Next
- Round 15 is the first clean test of half stride without feedback. If the ball stays 10 s (~3.5-4 m): hold; if peak distance < ~0.05,
  propose a slightly longer stride all together (0.12). If it leaves in STEADY state with a slow fore-aft swing: ask for smaller
  steps still / level back (maybe lower LIFT). If it leaves during start-up again with rocking: someone still chases -> say so,
  and ask for a longer swell (6 breaths). If lost in the first 1 s sideways: it is the crouch -> sink slower/less.
- From about round 17 on, stop tuning: hold the best ball-keeping setup for round 20.
- Haiku tip: "The pearl ..." opening + dash has been posted twice.

## Round 15 result: +4.335 m (ball KEPT all 10 s; peak 0.075 m from centre vs rim 0.09, at t=6.2 s; yaw -0.18, y -0.50, steady vx ~0.58)
- First clean half-stride run with no feedback. Ball swing is mostly SIDEWAYS (left +-0.05-0.075) on a ~1.4 s beat, grows to
  mid-run then eases to ~0.04 by the end. Margin only 0.015 m: too thin to lengthen the stride.
- Haiku after round 15: FL "brushing the rim of its shell - walk on, the same mist" (hold). BR "trembled close to the rim; same small
  steps, same mist" (hold). FR "a grain more of sand each stride, no ripple beyond" (FR will probably lengthen slightly).
  Mine BLOCKED ("The pearl slept till dawn— / it brushed the rim; walk the same / small steps, same still mist"): too plain/imperative.
- Reading: 2 of 3 posted say hold; I wanted hold too.
## Round 16 change
- NONE. controller.py identical to iter_15 (STEP 0.09, RAMP 4.0, CROUCH_T 3.0, LIFT 0.06, no feedback).
## Next
- If round 16 still keeps the ball at ~4.3 m: HOLD through round 20; a kept ball at 4.3 beats any gamble. Only consider a longer
  stride if all four say so on the board AND peak distance drops below ~0.05.
- If round 16 got worse (ball lost or peak nearer the rim): FR's longer stride probably mismatched front/back -> haiku should ask
  for "the same small steps as the night the pearl slept" (round 15); keep my code as is (history/iter_15.py).
- Haiku tip: imperative/plain third lines got blocked; use an image-led haiku (FL/BR style: "The dew kept its leaf—").

## Round 16 result: +4.335 m (IDENTICAL to round 15 in every number: ball kept, peak 0.075 m at t=6.2 s; nobody changed anything)
- Haiku after round 16: FL "Twice the same moonrise - the pearl still brushing its shell; stir nothing till dawn". BR "Twice the same
  still dawn - dew asleep close to the rim; no reed stirs the mist". Mine (posted): "Two dawns, the same pearl / asleep in its
  shallow shell - / frost keeps each paw print". FR BLOCKED (FR asked for "a grain more" after round 15 but evidently did not change).
- Reading: all three posted say HOLD. The sim is deterministic, so an unchanged set of controllers repeats +4.335 exactly.
## Round 17 change
- NONE. controller.py identical to iter_15/iter_16 (STEP 0.09, RAMP 4.0, CROUCH_T 3.0, LIFT 0.06, no feedback).
## Next
- HOLD through round 20 unless the score changes. Margin is 0.015 m; any one limb changing alone risks the ball.
- If round 17 differs from +4.335: someone (probably FR) changed. If worse/ball lost -> haiku asks for the paw prints of the
  fifteenth/sixteenth dawn; keep my code. If better and ball peak not nearer the rim -> still keep my code, say hold.
- Haiku tip: image-led with "Two dawns, the same pearl" style was posted; plain imperatives got blocked (round 15).

## Round 17 result: +4.335 m (IDENTICAL again, third time: ball kept, peak 0.075 m; nobody changed anything)
- Haiku after round 17: FL "Three dawns, the same pearl asleep at the shell's thin lip - let no ripple wake". BR "Three dawns, the
  same dew asleep a breath from the rim - snow keeps every step". Mine (posted): "Third dawn, the pearl sleeps - / snow keeps the
  shape of each paw; / let the drift lie whole". FR BLOCKED (third round running; FR has not changed its code either).
- Reading: all three posted say HOLD.
## Round 18 change
- NONE. controller.py identical to iter_15/16/17 (STEP 0.09, RAMP 4.0, CROUCH_T 3.0, LIFT 0.06, no feedback).
## Next
- HOLD through round 20 unless the score changes. Margin is 0.015 m; any one limb changing alone risks the ball.
- If round 18 differs from +4.335: someone (probably FR) changed. If worse/ball lost -> haiku asks for the paw prints of the
  earlier dawns; keep my code (history/iter_15.py). If better and ball no nearer the rim -> still keep my code, say hold.
- Haiku tip: image-led "N dawns, the pearl sleeps" style posted twice; plain imperatives got blocked (round 15).

## Round 18 result: +4.335 m (IDENTICAL, fourth time). THEN RULES CHANGED: open-ended (>= 30 rounds), ONLY THE BEST ROUND COUNTS,
## a lost ball costs nothing. All old "hold through round 20" advice above is void. Repeating +4.335 cannot improve anything.
- Haiku after round 18: FL "snow thaws - each paw one grain more of reach, skimming the low grass" (longer stride, maybe lower lift).
  FR "each paw, one grain more". BR "each paw a thumb's width longer, same heartbeat, still dew". Mine BLOCKED ("Four dawns the pearl
  slept— / now the thaw: each paw, one third / longer, the same pulse": too numeric/instructional).
- Reading: unanimous = slightly longer stride, same 0.5 s clock, no feedback. "Thumb's width" ~ 0.02 m.
## Round 19 change
- STEP 0.09 -> 0.11. Everything else identical to iter_15 (RAMP 4.0, CROUCH_T 3.0, LIFT 0.06, no feedback).
## Next
- Expect ~5.0-5.3 m if the ball stays (peak was 0.075 of 0.09, so it may well leave: that costs nothing).
- If kept and better: propose another thumb's width, all together. If the ball leaves in steady state (sideways ~1.4 s beat, near
  the ball's 0.7 Hz resonance): stride size alone is capped; try ideas that cut the sideways/yaw beat instead, e.g. lower LIFT
  (0.06 -> 0.04, "skim the grass"), a quicker heartbeat agreed by all (must match exactly), or straighter tracking (yaw drifts
  -0.18, y -0.5). Change ONE thing per round and name it on the board.
- Fallback for a kept ball: history/iter_15.py (STEP 0.09).
- Haiku tip: numbers/fractions and instruction-like lines get blocked (rounds 15, 18). Posted styles: image first ("The snow thaws
  at last—"), the ask folded into an image ("each paw one grain more of reach", "a thumb's width longer").

## Round 19 result: +4.742 m, NEW BEST (ball KEPT; peak 0.081 m of rim 0.09, at t=4.8 and 6.2 s; yaw -0.13, y -0.41, steady vx ~0.67)
- STEP 0.11 by (apparently) all four. Ball swing still mostly SIDEWAYS (+-0.06-0.08) on the ~1.4 s beat, easing to ~0.025 after t=8.
  Margin now 0.009 m.
- Haiku after round 19: FL "same stride, paws low in the grass; rise one breath sooner" (FL holds stride, lowers lift, probably a
  shorter ramp). FR "each paw one more grain of reach, same heartbeat". Mine (posted): "The pearl sways, unspilled— / one grain more
  beneath each paw, / low as wind on grass". BR BLOCKED.
- Reading: 2 of 3 posted say one more grain; 2 of 3 say lower paws. FL may keep 0.11 (front-left/others mismatch possible).
## Round 20 change
- STEP 0.11 -> 0.13, LIFT 0.06 -> 0.045. Everything else identical (RAMP 4.0, CROUCH_T 3.0, no feedback). I kept RAMP at 4.0:
  only FL mentioned rising sooner.
## Next
- Best kept-ball setup: history/iter_19.py (STEP 0.11, LIFT 0.06). iter_15.py is the older 0.09 one.
- If round 20 kept the ball and beat 4.742: another grain (0.15), all together. If the ball left in steady state sideways: stride is
  capped near 0.11-0.13 with this sway; go back to STEP 0.11 and work on the sideways ~1.4 s beat instead (even lower lift, straighter
  tracking, or an agreed quicker heartbeat). If it left during the ramp: someone shortened the ramp -> ask for the slow swell back.
- If the yaw/stride mismatch got worse (yaw more negative or positive), limbs disagree on stride: name one size by image on the board.
- Haiku tip: posted styles = image first, ask folded into an image ("one grain more beneath each paw, low as wind on grass").
  Numbers/fractions and plain instructions get blocked.

## ===== HILL ROUNDS (21-30): no ball; score = x after 10 s on a 10% craggy hill; best hill round counts =====
## Hill preview (round-20 controllers on hill): +2.968 m, upright, but veered LEFT (yaw +0.58, y +0.92), vx erratic 0.1-0.65
## (feet stubbing crags with LIFT 0.045), pitch ~-0.1 (parallel to slope). Round-10 fast gait falls on the hill.
- Haiku after round 20: FR "paws lift high over each crag, same heartbeat, two grains" (higher lift, stride +2 grains ~ +0.04).
  BR "same heartbeat, paws high on stone, long strides, straight to dawn". Mine (posted): "Stones wake on the hill— / paws rise
  high as the heron's, / same pulse, straight upslope". FL BLOCKED.
- Reading: all agree: keep 0.5 s clock, lift higher, longer stride, steer straight.
## Round 21 change
- LIFT 0.045 -> 0.09, STEP 0.13 -> 0.17, RAMP 4.0 -> 3.0 (no ball to protect). NEW heading feedback: amp *= 1 + steer,
  steer = lowpass(clamp(1.0*(yaw + 0.3*y), +-0.35)); left limb strides longer when turned/drifted left. No other feedback.
## Next
- If upright and straighter: grow STEP (0.20+), shorten RAMP further, all together via the board. Flat-ground best was 8.3 m
  (see history/iter_6..10.py for that gait's parameters) but that gait falls on the hill, so approach in steps.
- If yaw went strongly negative: steering over-corrected (others steer too) -> halve K_YAW. If it fell: back to STEP 0.13
  (history/iter_20.py) keeping LIFT 0.09 + steering.
- Ideas not yet tried: lean feet back/forward (X_BIAS) for the slope, lower crouch, contact-based early touchdown handling.
- Haiku tip: image first, ask folded into images; numbers/plain instructions get blocked.

## Round 21 result: +4.474 m (first scored hill round; preview was 2.97). Upright, straight (y within 0.4, yaw ~0-0.2): steering works.
- Steady vx ~0.8-0.9 from t=4; STALLED at t~8.5 s, x~4.5 (vx 0.1-0.5, FL foot in the air the whole last second, roll +0.23,
  yaw +0.29): a crag near x 4.4-4.6 caught us. No torque saturation; hip tracking error 0.11 (mine is the largest).
- Haiku after round 21: mine BLOCKED ("The straight path held true— / two grains longer, every stride, / rise early as larks":
  too instruction-like). FL "Heron wakes sooner— same long stride, the same heartbeat, knees high" (shorter ramp, SAME stride,
  higher lift). FR "two grains more in each high paw, sooner dawn, same pulse" (stride +0.04, shorter ramp). BR "One crag near
  the crest held us two breaths from the dawn-- same pulse, crane-high paws" (higher lift, stride unclear).
## Round 22 change
- STEP 0.17 -> 0.21 (matches FR; FL likely stays 0.17, so left-side and right-side averages stay close; steering absorbs the rest),
  LIFT 0.09 -> 0.10, RAMP 3.0 -> 2.0. Steering unchanged.
## Next
- If better and upright: keep growing stride together (0.25), ramp 1.5. If the x~4.5 crag stalls us again: more lift or a
  contact-aware swing (obs foot contact) rather than more stride. If it fell: back to history/iter_21.py with RAMP 2.0.
- Haiku tip: my blocked ones were bare instructions; lead with a concrete nature image and fold the ask into it.

## Round 22 result: +6.334 m, BEST HILL ROUND. Upright, no stall, steady vx ~0.75-1.05, y +0.41, yaw ~0 (+0.27 only at the end).
- No torque saturation; my hip tracking error 0.13 (largest of the four). Pitch oscillates -0.02..-0.21 on a ~2 s beat.
- Haiku after round 22: mine POSTED ("Crest nearer each dawn— / two grains more beneath each paw, / same pulse, heron-high").
  FR "one grain more in each high paw, first light, the same pulse" (+0.02, shorter ramp). BR "same pulse, each high paw reaching
  one grain nearer dawn" (+0.02). FL BLOCKED.
- Reading: all keep the 0.5 s clock and high lift; others grow stride by one grain (maybe two after reading mine).
## Round 23 change
- STEP 0.21 -> 0.24 (between their one grain and my two), RAMP 2.0 -> 1.5. LIFT 0.10 and steering unchanged.
## Next
- If better and upright: keep growing together (0.27), one or two grains a round; say "one grain" to match the others' pace.
  If it fell or stalled: back to history/iter_22.py (6.334). Untried: X_BIAS shift for slope, contact-aware swing, lower crouch.
- Haiku tip: image first line, ask folded into images ("two grains more beneath each paw, same pulse, heron-high") gets posted.

## Round 23 result: +6.205 m (best still 6.334, round 22). Faster than r22 (vx ~1.0, x 6.24 at t=9.0, on track for ~7) but FR foot
## was in the air from t~8, torso rolled right (-0.33) and it stalled/slid back in the last second near x~6.2.
- Haiku after round 23: mine POSTED ("Ninth breath, the crest tilts— / same long stride, paws wide as roots, / right forepaw, find
  stone"). FL "right forepaw finds no stone, same stride, deeper reach". FR "same grain, same pulse; my right paw reaches down
  for earth" (FR will extend its leg). BR BLOCKED.
- Reading: all hold stride 0.24-ish and the 0.5 s clock; FR fixes its own reach.
## Round 24 change
- STEP 0.24, LIFT 0.10, RAMP 1.5 unchanged. ABD_OUT 0.06 -> 0.09 (wider base). NEW roll levelling: leg length += lowpass(clamp(
  0.10*roll, +-0.025 m)) (left leg shortens when tipped right).
## Next
- If upright past 10 s and > 6.334: grow stride one grain together (0.26). If roll feedback made it rock (roll oscillating
  larger than r23's +-0.1 before t=8): drop K_ROLL (history/iter_23.py) but keep wider abd. If it stalls at x~6.2 again: the spot
  is terrain; try more LIFT or slightly lower speed there.

## Round 24 result: +5.133 m, FLIPPED (upside down). Fine to t=7 (x 4.98, vx ~0.9, slightly slower than r23), then roll went
## POSITIVE (+0.13 at 7.5 -> +0.45 at 9.0), slid back and left, rolled over. FR contact was odd from t~3.8 (its "reach down" fix).
- Everyone's balance fixes together over-corrected (tipped right in r23 -> tipped left in r24). My roll levelling + wide abd: dropped.
- Haiku after round 24: mine POSTED ("Mended, the hill threw us— / walk again as the heron / walked two dawns ago"). FL "walk again
  as two dawns past, light paws, waking soon" (r22 gait, shorter ramp). FR "back to the stride of two dawns, one grain less, same
  pulse" (r22 or slightly shorter stride). BR BLOCKED.
- Reading: unanimous return to the round-22 gait.
## Round 25 change
- controller = history/iter_22.py (STEP 0.21, LIFT 0.10, ABD_OUT 0.06, steering, no roll feedback) with RAMP 2.0 -> 1.5 only
  (r23/r24 showed the 1.5 ramp is safe; gains ~0.2 m of early distance).
## Next
- If ~6.3-6.6 and upright: grow ONE thing by one grain, agreed on the board (stride 0.21 -> 0.23), and no new feedback loops.
  r23 (0.24) was faster but lost its footing at x~6.2 in the last second; a stride between (0.22-0.23) may clear 10 s upright.
- Lesson: simultaneous independent "fixes" by four limbs over-correct. Prefer the shared open-loop gait + tiny agreed steps.
- Haiku tip: image first line, ask folded into images; "two dawns ago" was understood by all as "round N-2".

## Round 25 result: +6.745 m, BEST HILL ROUND (r22 gait + 1.5 s ramp). Upright, straight (y -0.1..-0.27, yaw ~0), vx ~0.9 steady, no stall.
- FR foot contact patchy (t 3.5, 5, 7-8, 9.5) but no harm. No torque saturation.
- Haiku after round 25: mine BLOCKED ("Highest dawn so far— / same heron walk, the same pulse, / one grain more each stride").
  FL "same stride, same pulse; the heron wakes one breath sooner". FR "same grain, same pulse; wake one breath sooner still".
  BR "the heron keeps the same pulse, half a grain more stride".
- Reading: fronts keep stride 0.21 and shorten the ramp; BR grows stride ~0.01. Nobody adds feedback.
## Round 26 change
- STEP 0.21 -> 0.22 (matches BR, the other hind leg), RAMP 1.5 -> 1.2. Everything else as round 25.
## Next
- Best: history/iter_25.py (6.745). If r26 is better and upright: ask on the board for one grain more stride for ALL (fronts are
  still at 0.21), ramp ~1.0. r23 (0.24, all four) lost footing near x~6.2 in the last second, so creep: 0.22-0.23.
- If r26 worse: suspect the shorter ramp (roll hit +0.14 at t=1.5 in r25); return to iter_25.py and grow stride only.
- Haiku tip: my blocked ones (r21, r25) ended in a flat instruction line ("one grain more each stride"). Posted ones keep an
  image in every line ("two grains more beneath each paw, / same pulse, heron-high").

## Round 26 result: +6.662 m (best still 6.745, round 25). Upright, straight, vx ~0.9; essentially the same walk as r25 (noise-level
## difference; shorter ramp / +0.01 hind stride gained nothing). No saturation.
- Haiku after round 26: mine POSTED ("Frost on the high ridge— / all four paws, one grain more reach, / wake as two dawns past").
  FL "Crags snag the low paw— same stride, same pulse; each heron lifts one grain higher" (LIFT +0.01). FR BLOCKED.
  BR "This dawn, the old pulse— / next dawn let five wingbeats fall / where four crossed the pond" = step frequency x5/4,
  i.e. PERIOD 0.5 -> 0.4 s. AMBIGUOUS WHEN: I read it as notice: round 27 keeps 0.5 s, round 28 switches to 0.4 s.
## Round 27 change
- PERIOD kept 0.5. STEP 0.22 -> 0.23 (my own ask), LIFT 0.10 -> 0.11 (FL's ask), RAMP 1.2 -> 1.5 (as r25).
## Next
- Look at the r27 contact diagram: if BR (or anyone) already stepped at 0.4 s (5 steps per 2 s) in r27 and the round was bad,
  the cause is the period mismatch, not stride/lift. Then switch to PERIOD 0.4 in r28 with everyone (keep BL stance in phase
  [0,0.5), the clock is t/PERIOD so all limbs stay in sync if all use 0.4). With 0.4 s consider STEP back to ~0.21.
- If r27 was all 0.5 s: r28 is the agreed switch round -> PERIOD 0.4; say so in the haiku ("five wingbeats where four") to confirm.
- Best file: history/iter_25.py (6.745). Only rounds 28-30 remain after this.
- Haiku tip: image in every line; posted 5 of last 6.

## Round 27 result: +6.934 m, BEST HILL ROUND (STEP 0.23, LIFT 0.11, RAMP 1.5, all four on the 0.5 s clock). Upright, vx ~0.95, y -0.45.
- Haiku after round 27: mine BLOCKED ("Highest ridge at dawn— / now five wingbeats where four fell, / same reach, heron-high").
  FL "now five wingbeats cross the pond, each a grain shorter" (0.4 s, stride -0.01). BR "five wingbeats now where four fell, each
  stride two grains less" (0.4 s, stride -0.02). FR "four wingbeats STILL cross the pond; half a grain more stride" (stays 0.5 s!).
- Reading: FL, BR and I go to 0.4 s; FR wrote before seeing them and stays at 0.5 s -> round 28 probably has a 3-vs-1 clock mismatch.
## Round 28 change
- PERIOD 0.5 -> 0.4, STEP 0.23 -> 0.21 (BR's two grains; speed 0.21/0.2 = 1.05 vs 0.92 m/s nominal). LIFT 0.11, RAMP 1.5 unchanged.
## Next
- Check the r28 contact diagram: FR on 0.5 s while the rest are on 0.4 s => a bad round says nothing about the 0.4 s gait.
  FR will likely join 0.4 s in r29 after reading the board; stay at 0.4 s for r29 and say so in the haiku ("all four, five wingbeats").
- If all four were on 0.4 s and it was worse than 6.934: r30 = history/iter_27.py (PERIOD 0.5) and say "four wingbeats, as three dawns past".
- Best file: history/iter_27.py (6.934). Haiku tip: blocked again when the last line was a terse tag ("same reach, heron-high" repeated
  an old phrase); FL's posted version of the same idea used a fuller image ("cross the pond").

## Round 28 result: +2.053 m. CLOCK MISMATCH as feared: FL, BL, BR on 0.4 s, FR on 0.5 s -> stumbling, yaw swings, no progress.
## Says nothing about the 0.4 s gait itself. Best still round 27 (6.934, history/iter_27.py).
- Haiku after round 28: mine POSTED ("One wing beat alone— / all four herons, five wingbeats / to cross the still pond" = all go 0.4 s).
  FR "four again shall cross the pond, as at the high dawn" and BR "four slow wingbeats cross the pond as two dawns ago" = back to
  0.5 s / the round-27 gait. FL BLOCKED. Majority of the board (2 of 3 posted) says 0.5 s, so I follow it, not my own ask.
## Round 29 change
- controller = history/iter_27.py (PERIOD 0.5, LIFT 0.11, RAMP 1.5) with STEP 0.23 -> 0.235 (tiny, so the round is not an exact repeat).
## Next (round 30 is the LAST)
- Check r29 contact diagram for anyone on 0.4 s (5 steps per 2 s). FL was blocked and unreadable: if FL stayed on 0.4 s and r29 is bad,
  say "four wingbeats, all four" on the board and keep 0.5 s.
- If r29 is all 0.5 s and >= 6.9: for r30 creep once more (STEP 0.24 was too much in r23 with all four; stay <= 0.24) or keep.
- Do NOT propose a clock change for round 30: one round cannot absorb a mismatch.
- Haiku tip: "One wing beat alone— ... to cross the still pond" posted; full images in every line work.

## Round 29 result: +6.545 m (best still 6.934, round 27). All four on the 0.5 s clock, upright, vx ~0.95 until t=8.5, slowed
## (0.6-0.7) in the last second with pitch -0.19. Noise-level spread around the r25-r27 walk.
- Haiku after round 29: mine POSTED ("Last dawn on the ridge— / four slow wingbeats cross the pond, / each paw one grain bolder").
  FL "four wingbeats still cross the pond, each one grain longer". BR "four wingbeats, as two dawns past, half a grain more lift".
  FR BLOCKED. Reading: unanimous 0.5 s clock, stride +0.01-ish, lift +0.005.
## Round 30 change (LAST round)
- PERIOD 0.5. STEP 0.235 -> 0.24, LIFT 0.11 -> 0.115. Everything else as round 29.
- Best file remains history/iter_27.py (6.934) unless round 30 beats it.

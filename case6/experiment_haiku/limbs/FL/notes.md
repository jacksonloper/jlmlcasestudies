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

## Round 2 results (score +7.849 m, upright, ~1.0 m/s steady)
- FR flipped to the majority phase; clean trot at 2 Hz. Problems: veers right (yaw -0.38, y -1.35 at end);
  BR duty only 0.35 (brief taps), FL 0.51, FR 0.46, BL 0.44. BR's leg is shorter (knee mean 0.79 vs ~1.0).
- Haiku after round 2: FL (posted) keep tempo, BR linger, we curl right. FR (posted): pulse holds, river
  bends right, "each paw, steer it straight". BL (posted): "Same heartbeat, long strides", right hind linger,
  we lean right. BR BLOCKED again (2nd time; BR may not be able to tell us anything).
  Reading: everyone keeps 2 Hz + phase, everyone lengthens stride and adds some yaw correction.

## Round 3 change
- Tempo/phase/STAND unchanged. STRIDE 0.16 -> 0.22.
- Added gentle heading hold: stride scaled by 1 + clamp(0.6*side*yaw, +-0.2), side=+1 for left legs
  (yaw<0 = veering right -> left stride shorter). Kept small because all four are probably correcting too.

## Next
- If yaw now overshoots LEFT (yaw > 0, y > 0): everyone over-corrected; halve my gain (0.6 -> 0.3).
- If still stable/upright and faster: STRIDE 0.26-0.28 (reach limit: sqrt(0.46^2+half^2)+0.03 < 0.50 => half <~0.13
  unless STAND lowered to ~0.44), or propose a faster tempo by haiku first (never change F unilaterally).
- If it got worse or fell: revert to history/iter_2.py (7.85 m).

## Round 3 results (score -0.552 m: spun LEFT to yaw +1.8, walked backward, flipped at ~9.3 s)
- All four over-corrected the right veer at once and lengthened strides. Right feet barely touched
  (duty FR 0.13, BR 0.20, FL 0.60, BL 0.39); roll negative throughout. My iter_3 (STRIDE .22 + yaw steer) was part of it.
- Haiku after round 3: ALL FOUR POSTED (BR for the first time) and unanimous: go back to round 2.
  FL "return to the second dawn, then turn but one leaf"; FR "walk again the second dawn, changed by but a
  breath"; BL "paws as they were then"; BR "step in old footprints".

## Round 4 change
- controller.py = EXACT copy of history/iter_2.py (only the docstring differs). No yaw steering, STRIDE 0.16.
  Chose zero change because BL/BR asked for an exact revert; FR may add a tiny tweak.

## Next
- Expect ~7.8 m with a right veer (yaw -0.38, y -1.35). If so, propose by haiku ONE coordinated small change
  and say who makes it (e.g. "only the right side lengthens a little" or "back-right linger"), rather than
  all four steering. Candidate for me alone if agreed: STRIDE .16 -> .18, or a very weak yaw gain (0.15, clamp +-0.05).
- If round 4 is NOT ~7.8 m, someone did not fully revert: keep iter_2 and say so in the haiku.
- Never change F (2 Hz) or phase (FL+BR swing in first 0.25 s of each 0.5 s).

## Round 4 results (score +7.435 m, upright, clean 2 Hz trot, but veers right MORE: yaw -0.71, y -2.39)
- Duties now even (FL .48, FR .49, BL .46, BR .54). Someone changed slightly vs round 2 (BR duty .35 -> .54), veer grew.
- Haiku after round 4: FL (posted) "left paws hold; right paws alone reach one breath longer". BR (posted) agrees:
  "left bank, rest; the right bank's reeds lean longer". BL (posted) differs: "left hind alone trims its stride;
  three paws, keep your song". FR BLOCKED. All proposals steer LEFT; majority (FL, BR) = right side lengthens, left holds.

## Round 5 change
- NONE (logic identical to iter_2/iter_4; docstring only). I asked the left side to hold, so I hold. Expect BR to
  lengthen, maybe FR too, maybe BL to trim: enough correction without me; adding mine risks a round-3 style overshoot.

## Next
- If veer is fixed/reduced and score >= 7.8: keep holding; propose by haiku that all four lengthen stride together
  by a small named amount (e.g. "each paw a thumb longer"), never touch F/phase.
- If now veering LEFT (yaw > 0): still hold; haiku: right side give back half.
- If still veering right the same: then I alone shorten slightly (STRIDE .16 -> .145) and say so in haiku.
- If it fell/collapsed: haiku "second dawn" again; keep this file.

## Round 5 results (score +8.044 m = BEST; upright, clean 2 Hz trot; right veer halved: yaw -0.40, y -1.54)
- Steady ~1.03 m/s from t=3.5. Duties FL .49, FR .47, BL .47, BR .53. FR hip/knee range grew (FR lengthened); I held.
- Yaw still creeping negative but flattening (-0.21 at 5 s, -0.39 at 9 s).
- Haiku after round 5: FL (posted) "right paws, one more breath of reach; left paws, keep your song".
  FR (posted) "right paws, one breath more". BR (posted) "right reeds lengthen, slow". BL BLOCKED.
  Unanimous among posted: right side lengthens a little again, left holds.

## Round 6 change
- NONE (logic identical to iter_2/4/5; docstring only). Consensus says left holds; FR+BR lengthen slightly.

## Next
- If veer ~gone (|yaw| < 0.15) and score >= 8: haiku proposing ALL four lengthen together by a small amount
  (e.g. STRIDE .16 -> .18 for me), speed is now the only lever; never touch F/phase.
- If now veering LEFT (yaw > 0): hold; haiku: right side give back half.
- If veer unchanged: hold once more / ask right side again; only if it persists by round 8, trim my STRIDE to .15.
- If it fell or dropped well below 8: haiku "walk the fifth dawn again"; keep this file (= iter_5).
- Rounds 9-10: prefer safety; final round should be the best known-good configuration, no experiments.

## Round 6 results (score +8.345 m = BEST; upright, clean 2 Hz trot; veer smaller again: yaw -0.24, y -0.56)
- Steady ~1.08 m/s from t=4.5. Duties FL .48, FR .47, BL .47, BR .52. FR hip/knee range grew again; I held.
- Haiku after round 6: FL BLOCKED (mine: "stream nearly straight / right paws one last breath / left paws keep your song";
  too plain/repetitive? use fresher imagery next time). FR (posted) "each paw, one grain more" (all lengthen a hair).
  BL (posted) "right paws, half a breath". BR (posted) "right reeds, one more breath". Majority: right lengthens a little, left holds.

## Round 7 change
- NONE (logic identical to iter_2/4/5/6; docstring only). Right side will lengthen again; FR may add a grain everywhere.

## Next
- If |yaw| < 0.15 and score >= 8.3: veer is solved. For round 8 either hold, or (only if proposed by haiku and echoed)
  all four lengthen a hair (me STRIDE .16 -> .17). Rounds 9-10: no experiments, keep best known-good.
- If now veering LEFT (yaw > 0): hold; haiku: right side give back half.
- If it fell or dropped well below 8: haiku "walk the sixth dawn again"; keep this file (= iter_6).
- Never touch F (2 Hz) or phase. Make the haiku genuinely image-rich (two of four limbs have been blocked for plainness).

## Round 7 results (score +7.869 m, down from 8.345; upright, 2 Hz trot; now veers LEFT: yaw +0.15, y +1.60)
- Right side over-lengthened: BR duty fell to .34 (brief taps), FR .43, BL .45, FL .51. I had held.
- Haiku after round 7: FL (posted) "Now the stream leans left / wade back to the sixth dawn's ford / still as a heron".
  BR (posted) agrees: "we reached past the farther bank; sixth dawn's footprints wait". FR and BL BLOCKED.
  Reading: everyone reverts to their round-6 controller (BR certainly; FR/BL saw the same score drop + two haiku).

## Round 8 change
- NONE (my round 6 == round 7 == iter_2 logic; docstring only). STAND .46, STRIDE .16, F 2 Hz, no yaw steering.

## Next
- If ~8.3 m again with slight right veer (yaw ~-0.2): this is the known-good. Haiku: "stay, change nothing" for rounds 9-10.
  Do NOT experiment in rounds 9-10; keep this file.
- If still veering left / below 8: someone on the right did not revert; haiku asks again for sixth dawn; I still hold.
- Never touch F (2 Hz) or phase. Haiku needs fresh, concrete imagery (plain/repetitive ones get blocked).

## Round 8 results (score +8.345 m = ties BEST, identical to round 6: yaw -0.24, y -0.56, upright, ~1.08 m/s)
- Everyone reverted to their round-6 controller; the sim is deterministic, so the same code gives the same 8.345 m.
- Haiku after round 8: ALL FOUR POSTED and unanimous = change nothing. FL "let no paw stir the still pond; snow holds
  each footprint". FR "let no paw trouble the drift". BL "let no step be moved". BR "four herons stand, no feather stirring".

## Round 9 change
- NONE (logic identical to iter_2/4/5/6/7/8; docstring only). STAND .46, STRIDE .16, F 2 Hz, no yaw steering.

## Next (round 10 = FINAL, matters most)
- If round 9 = 8.345 m again: CHANGE NOTHING for round 10. Haiku: hold still once more (fresh imagery, still gets censored).
- If round 9 differs: someone moved; haiku asks for the sixth dawn again; I still keep this file exactly.
- No experiments of any kind in the final round.

## Round 9 results (score +8.345 m, third time: identical to rounds 6 and 8; yaw -0.24, y -0.56, upright)
- Haiku after round 9: ALL FOUR POSTED, unanimous = change nothing. FL "moon unbroken on the pond; breathe, and stir
  nothing". FR "the moon lies whole in the well; lower no bucket". BL "let no ripple wake". BR "four herons wade in
  their own footprints".

## Round 10 (FINAL) change
- NONE: controller.py left byte-for-byte identical to history/iter_9.py (STAND .46, STRIDE .16, F 2 Hz, no yaw steering).
  Deterministic sim + nobody moving => expect 8.345 m again.

## Round 10 results (score +8.345 m, fourth time). END OF THE NO-POLE PHASE.

# ROUNDS 11-20: THE POLE (score = x when the pole leans > 0.38 rad, or x at 10 s)
## Pole preview (round-10 controllers + pole): pole FELL at 0.88 s, score +0.254 m
- The fall is purely a START-UP problem: in the first ~2 s the torso drops (z .56 -> .50), rolls -0.12, yaws +0.28
  and lurches (vx 0.5 -> 0.33 -> 1.07); pole lean peaks 0.40 at 0.9 s and 0.39 at 1.6 s. From t = 2.5 s on the
  steady trot keeps lean <= 0.16, and <= 0.09 after 3.5 s. So the steady gait is fine; only the start must be gentle.
- Haiku after round 10: ALL FOUR POSTED, unanimous: ease in over ~3 s, then the old gait. FL "same heartbeat, but
  strides unfurl like ferns: three slow breaths". FR "rise slow as mist for three breaths, then the old footprints".
  BL "six soft heartbeats swell to stride" (6 beats at 2 Hz = 3 s). BR "three slow breaths before we wade; then the
  old ford's beat" (could mean BR stands still 3 s then starts; watch BR in the diagram).

## Round 11 change
- Steady state identical to iter_9/10 from t >= 3 s (unit-checked). Start: RAMP 0.6 -> 3.0 s with smoothstep, applied
  to stride, lift AND leg length (STAND eases .495 -> .46 instead of an instant crouch at t = 0). F/phase untouched.

## Next
- Read the lean table: if the pole survives 10 s, score should be ~6.5-7 m (3 s lost to the ramp). Then shorten the
  ramp carefully (3 -> 2.5 -> 2 s) ONLY by haiku agreement, one step per round; keep the best surviving config for round 20.
- If it still falls early: see which axis (forward = stride surge, left = roll/uneven crouch) and when; if the limbs
  ramped differently (e.g. BR waited), ask by haiku for one shared shape ("stride grows from the first heartbeat, full at the sixth").
- If it falls late in steady state (unlikely): consider a tiny lean feedback; discuss by haiku first.
- Never touch F (2 Hz) or phase. Haiku must be image-rich or it is blocked.

## Round 11 results (score +7.712 m; POLE STAYED UP all 10 s, max lean 0.24 at 2.3 s, mostly sideways; <= 0.08 after 3.5 s)
- Everyone ramped over ~3 s; steady trot ~1.08 m/s from t=3, yaw -0.24, y -1.34. Only lever now: shorter ramp (margin 0.24 vs 0.38).
- Haiku after round 11: FL BLOCKED (mine asked "two slow breaths, not three"; plain numeric phrasing again gets blocked).
  FR "wake half a breath sooner" (2.5 s). BR "half a breath sooner: five heartbeats of mist" (2.5 s). BL "unfurl in two slow breaths" (2 s).

## Round 12 change
- RAMP 3.0 -> 2.5 s (majority FR+BR; BL probably 2.0). Nothing else; steady state identical.

## Next
- If pole survives with max lean < ~0.30: propose 2.0 s by haiku (one half-breath per round), stop shortening once max lean > ~0.30.
- If pole FELL: revert to history/iter_11.py (RAMP 3.0, 7.712 m) and say "three breaths again" in haiku.
- Rounds 19-20: no experiments; best surviving config. Never touch F/phase. Haiku needs real imagery, not instructions with numbers.

## Round 12 results (score +8.119 m with 2.5 s ramp; pole up, max lean 0.21). THEN THE POLE GOT HARDER: falls at 0.20 rad from round 13.
- hard_pole_preview (round-12 code, 0.20 limit): fell at 2.30 s, score 0.65 m. Lean peaks: 0.18 at 0.6 s (sideways, initial sag
  z .56 -> .51), 0.20 at 1.8 s, 0.21 at 2.3 s (forward surge as stride grows). Steady trot lean <= 0.11 after 4 s, <= 0.04 after 3.5 s.
  The 3 s ramp (round 11) peaked 0.24, so it would fall too. Only a gentler/longer start can work.
- Haiku after round 12: FL posted "sink like dusk, unfurl the ferns across four slow breaths". FR "four slow breaths of mist to wake,
  then the stream we know" (4 s). BL "kneel through three breaths, swell through five" (crouch 3 s, stride 5 s). BR BLOCKED.

## Round 13 change
- RAMP 2.5 -> 4.0 s (stride, lift, crouch all together). Nothing else; steady state identical from t >= 4 s. Expect ~6.5 m if pole survives.

## Next
- If pole survives: HOLD (maybe shave the ramp half a breath only with haiku agreement and if max lean < ~0.15).
- If it falls early (< 1 s, sideways): the initial sag is the culprit -> propose a still first breath (no stride/lift until ~1 s, crouch only), by haiku.
- If it falls mid-ramp (forward lean): propose a longer ramp (5 s, as BL already does) or a gentler ramp shape.
- If it falls in steady state: small stride reduction (0.16 -> 0.14) agreed by haiku. Never touch F/phase. Haiku needs imagery.

## Round 13 results (score +7.164 m with 4 s ramp; pole up, max lean 0.16). THEN THE POLE WAS REPLACED BY A BALL IN A DISH (round 14 on).
# ROUNDS 14-20: BALL IN A DISH (score = x when ball is > 0.09 m from dish centre, or x at 10 s)
- dish_preview (round-13 code): ball lost at 4.08 s (score 1.586 m), mostly sideways (-0.09 left). Even in the steady trot the ball
  swings 0.07-0.10 m (forward axis +-0.08 at ~0.7 Hz, its own resonance), so the steady gait itself must be gentler, not just the start.
- Haiku after round 13: FL BLOCKED (mine: "Dew cupped on our back / same heartbeat, but half the stride / unfurled through six breaths";
  oddly BL and BR posted the very same middle line). FR "step small, and chase where it rolls" (small steps + ball feedback).
  BL "same heartbeat, but half the stride, four breaths". BR "same heartbeat, but half the stride, ferns unfurling slow".
  Consensus: 2 Hz + phase kept, stride halved, ~4 s ramp.

## Round 14 change
- STRIDE .16 -> .08 (expect ~0.5 m/s, ~4 m if ball stays). RAMP 4.0 kept. F/phase/STAND untouched.
- Added ball damping: leg length += lowpass(sx*(0.08*vf + 0.10*pf) + sy*(0.04*vl + 0.05*pl)), clamp +-0.02 m (sx=+1 front, sy=+1 left):
  raises the corner the ball is at / rolling toward. Gains are ~half of what would give damping ratio 0.5 if all four did it. Sign UNVERIFIED in sim.

## Next
- If ball stays all 10 s: hold the feedback; propose by haiku lengthening stride a little at a time (.08 -> .10), stop when ball distance peaks > ~0.07.
- If ball lost and the table shows growing oscillation (worse than preview at same speed): my feedback sign/gain may be wrong or over-stacked
  with others' -> halve or remove it (KV/KP = 0).
- If lost early in the ramp: longer ramp (6 s) by haiku. If lost sideways in steady state: roll rocking; ask for smaller lift / shorter stride.
- Never touch F/phase. Haiku: vivid imagery; my numeric/instruction-heavy ones get blocked (3 times now).

## Round 14 results (score +0.069 m: BALL LOST at 1.84 s, mid-ramp, before really moving; creature walked 4.09 m, ~0.55 m/s steady)
- Ball swung along the FL-BR diagonal +-0.05 from 0.8 s and torso roll hit +-0.08 (preview at same time: ball ~0.025, roll 0.01).
  => the ball-chase feedback (mine + others', stacked) SHOOK the dish. It was worse than doing nothing.
- Haiku after round 14: FL posted "The chased pearl leapt out / let it sleep; no paw pursue / small steps through still mist".
  BL "let no paw follow its roll; small steps, four slow breaths". BR "hold the leaf level and still; small steps". FR BLOCKED.
  Consensus: remove ball feedback, keep half stride (.08), 2 Hz, 4 s ramp.

## Round 15 change
- Ball chase gains zeroed (KV/KP = 0); everything else identical to round 14 (STRIDE .08, RAMP 4, LIFT .06, torso levelling kept).

## Next
- This is the first clean test of the half-stride gait with the dish. Expect ~4 m if the ball stays.
- If ball stays with peak distance < ~0.06: propose slightly longer stride (.10) by haiku; else HOLD.
- If lost in steady state: see axis. Forward +-: surge per step -> shorter stride (.06). Sideways: roll rocking -> lower LIFT (.04), by haiku.
- If lost in the ramp: longer ramp (6 s). Do NOT re-add ball feedback. Never touch F/phase. Haiku: imagery (pearl/dew/leaf works).

## Round 15 results (score +4.335 m: BALL STAYED all 10 s; peak distance 0.075 at 6.2 s, rim 0.09; ~0.58 m/s steady)
- Ball swing is mostly SIDEWAYS (left axis +-0.05..0.075, slow ~0.7 Hz resonance beating), forward only +-0.04. Yaw drifts to -0.18, y -0.5.
- Haiku after round 15: FL posted "pearl slept all night, brushing the rim; walk on, the same mist" (hold). BR "trembled close to the rim;
  same small steps, same mist" (hold). FR "a grain more of sand each stride" (tiny stride increase). BL BLOCKED.

## Round 16 change
- NONE: controller.py identical to round 15 (STRIDE .08, RAMP 4, LIFT .06, ball chase off). Margin is only 0.015 m; 2 of 3 posted haiku said hold.

## Next
- If ball stays and peak < ~0.06: may follow FR with a grain (STRIDE .09) if haiku agree; otherwise HOLD through round 20.
- If ball lost sideways (someone lengthened stride): ask by haiku to return to the round-15 steps exactly; consider LIFT .06 -> .05 to cut roll.
- Rounds 19-20: no experiments; round-15 config (history/iter_15.py) is the safe best. Never re-add ball feedback, never touch F/phase.

## Round 16 results (score +4.335 m, IDENTICAL to round 15: ball stayed, peak 0.075 at 6.2 s; all four evidently held)
- Haiku after round 16: FL posted "Twice the same moonrise / the pearl still brushing its shell / stir nothing till dawn" (hold).
  BL "frost keeps each paw print" (hold). BR "no reed stirs the mist" (hold). FR BLOCKED (in round 15 FR wanted "a grain more" stride,
  but evidently did not change anything in round 16).

## Round 17 change
- NONE: controller.py identical to rounds 15/16 (= history/iter_15.py: STRIDE .08, RAMP 4, LIFT .06, ball chase off). Three posted haiku all say hold.

## Next
- HOLD through round 20 unless the score changes. Margin is 0.015 m, too thin for experiments this late.
- If score drops / ball lost (someone, likely FR, lengthened stride): ask by haiku for the round-15 steps exactly; keep my own code unchanged.
- Never re-add ball feedback, never touch F/phase. Haiku: imagery (pearl/dew/mist/dawn posts reliably).

## Round 17 results (score +4.335 m, IDENTICAL to rounds 15/16: ball stayed, peak 0.075 at 6.2 s; all four held again)
- Haiku after round 17: FL posted "Three dawns, the same pearl / asleep at the shell's thin lip / let no ripple wake" (hold).
  BL "snow keeps the shape of each paw; let the drift lie whole" (hold). BR "snow keeps every step" (hold). FR BLOCKED again.

## Round 18 change
- NONE: controller.py identical to rounds 15-17 (= history/iter_15.py: STRIDE .08, RAMP 4, LIFT .06, ball chase off). All posted haiku say hold.

## Next
- HOLD through round 20 unless the score changes; margin 0.015 m, rounds 19-20 are no time for experiments.
- If score drops / ball lost (someone, likely FR, changed): ask by haiku for the round-15 steps exactly; keep my own code unchanged.
- Never re-add ball feedback, never touch F/phase. Haiku: imagery (pearl/dew/mist/dawn/snow posts reliably).

## Round 18 results (score +4.335 m, fourth identical round). RULES CHANGED FROM ROUND 19: open-ended (>= 30 rounds), ONLY THE BEST
## ROUND COUNTS, a worse round costs nothing, repeating an old round gains nothing. All older "hold through round 20" notes are void.
- Haiku after round 18: FL posted "snow thaws; each paw one grain more of reach, skimming the low grass" (stride a bit longer, lower lift).
  FR "a spilled pearl returns at dawn; each paw, one grain more". BR "each paw a thumb's width longer, same heartbeat" (maybe +.02). BL BLOCKED.
  Consensus: everyone lengthens stride a little; 2 Hz/phase kept.

## Round 19 change
- STRIDE .08 -> .09, LIFT .06 -> .05 (less roll rocking; ball swing is mostly sideways). Everything else = iter_15 (RAMP 4, chase off).

## Next
- Best-so-far config is history/iter_15.py (4.335 m). Experiments are free now; never just repeat a round.
- If score rose and ball peak < ~0.08: another grain (STRIDE .10) by haiku. Other free levers to propose one at a time: shorter ramp
  (4 -> 3 s, ~+0.3 m), lower lift.
- If ball lost: see when/axis. Sideways in steady state -> keep stride .08 but try lower LIFT / shorter ramp instead; say so in haiku.
  If BL (blocked, may not have lengthened) makes the gait lopsided (yaw/roll change), ask for "all four alike".
- Never re-add ball chase feedback (round 14 disaster) unless agreed and much weaker; never touch F/phase unilaterally.

## Round 19 results (score +4.742 m, NEW BEST; ball stayed, peak 0.081 at 4.8/6.2 s, rim 0.09; ~0.66 m/s steady)
- Ball swing still mostly SIDEWAYS (left axis up to +0.080), forward +-0.05. Margin only 0.009. Swing calms after 8 s.
- Haiku after round 19: FL posted "pearl at the shell's lip; same stride, paws low in the grass; rise one breath sooner" (hold stride,
  lower lift, shorter ramp). FR "each paw one more grain of reach, same heartbeat". BL "one grain more beneath each paw, low as wind on
  grass". BR BLOCKED. Majority (2 of 3) = another grain of stride; BL + me = lower lift. Nobody else mentioned the ramp.

## Round 20 change
- STRIDE .09 -> .10, LIFT .05 -> .04 (followed the majority so all four stay alike). RAMP kept 4 (my own ramp idea not echoed; a lone
  ramp change would mismatch limbs during start-up). Chase off, F/phase untouched.

## Next
- Best-so-far config is history/iter_19.py (4.742 m; STRIDE .09, LIFT .05). Failed rounds cost nothing; never just repeat.
- If ball lost sideways in steady state at stride .10: go back to .09 and propose by haiku ONE other lever for all four: shorter ramp
  (4 -> 3 s, ~+0.3 m) or lower lift; or a slightly different frequency is NOT mine to change alone.
- If it stayed: another grain (.11) by haiku. Keep haiku imagery (pearl/dew/grass/wind posts reliably).
- Never re-add ball chase feedback (round 14 disaster); never touch F/phase unilaterally.

## ROUND 21+: HILL (ball gone; score = x after 10 s on a 10% craggy slope starting at x=0.6). Ball notes above are void.
- Hill preview (round-20 gait on hill): +2.968 m, upright, but slow (~0.4 m/s), yaw drifted to +0.58, y +0.92, feet stubbing
  (lift was only .04, crags 5 cm). Round-10 flat gait (stride .16, ramp .6) falls on the hill.
- Haiku after round 20: mine BLOCKED ("The pearl gone, stones rise / lift each paw high, stride longer / same heartbeat uphill":
  too plain; use imagery). FR "paws lift high over each crag, same heartbeat, two grains" (stride +.02?). BL "paws rise high as the
  heron's, same pulse, straight upslope". BR "same heartbeat, paws high on stone, long strides, straight to dawn".
  Consensus: 2 Hz/phase kept, high lift, longer stride, hold heading straight.

## Round 21 change
- STRIDE .10 -> .13, LIFT .04 -> .08, RAMP 4 -> 3 s, ball code removed. Added mild heading hold: stride scaled by
  1 +- clip(0.4*yaw + 0.15*y, +-0.2) (+ for left legs, - for right), so yawed/drifted left -> left legs stride longer -> turn right.
  Levelling feedback (pitch/roll -> leg length, abd = -0.3*roll) unchanged.

## Next
- If yaw now swings the other way (all four added steering -> overcorrection): halve K_YAW. If still drifting left: raise it.
- If faster and upright: more stride (.16) / shorter ramp by haiku; if it stumbles/falls: back to stride .10 with lift .08.
- If feet still stub (FL duty > 0.6, irregular contacts): lift .10. Ideas: shift feet back a little to lean into the slope.
- Haiku: plain instructions get blocked; wrap in imagery (heron, dawn, stones, wind).

## Round 21 results (+4.474 m, best hill round so far; preview was 2.968)
- Upright, ~0.85 m/s from 4-8 s. Lost ~1.5 s to slow start, then STALLED after 8.5 s near x=4.5 (roll +0.23, yaw +0.29, FL foot in
  the air the whole last second: body tipped left-side-up, probably a right/back foot caught on a crag). Yaw mostly within +-0.2, y +0.4.
- Haiku after round 21: FL posted "Heron wakes sooner / same long stride, the same heartbeat / knees high through the stones".
  FR "two grains more in each high paw, sooner dawn, same pulse" (stride +.02, higher lift, shorter ramp). BL BLOCKED.
  BR "one crag near the crest held us two breaths; same pulse, crane-high paws" (higher lift). Consensus: higher lift, shorter ramp, 2 Hz kept.

## Round 22 change
- STRIDE .13 -> .14 (halfway to FR's two grains), LIFT .08 -> .10, RAMP 3 -> 2 s. Levelling: roll gain doubled (0.5 -> 1.0 * HIPY*roll),
  clip .03 -> .05, and pitch reference moved to the slope (pitch + 0.10*amp) so the levelling no longer fights the -0.10 slope pitch.
  Steering unchanged.

## Next
- If stall at x~4.5 repeats: lift .12, or ask by haiku. If it fell early: ramp back to 3. If clean: stride .16 and ramp 1.5 by haiku.
- Best hill config so far: history/iter_21.py (4.474) unless round 22 beats it.

## Round 22 results (+6.334 m, BEST HILL ROUND; config = history/iter_22.py)
- Clean: upright, no stall, ~0.9 m/s from 1.5 s on, yaw within +-0.1 until the end (+0.27 final), y +0.4, roll swings +-0.1-0.2.
  First ~1.2 s still lost to the ramp. No torque saturation, tracking fine.
- Haiku after round 22: mine BLOCKED ("Crest nearer at dawn / two grains more in each high stride / wake sooner, same pulse").
  FR "one grain more in each high paw, first light, the same pulse". BL "two grains more beneath each paw, same pulse, heron-high".
  BR "same pulse, each high paw reaching one grain nearer dawn". Consensus: stride +.01 (BL +.02), lift kept high, 2 Hz kept.

## Round 23 change
- STRIDE .14 -> .15 (majority one grain), RAMP 2 -> 1.5 s (FR's "first light" read as sooner start; mild). LIFT .10, levelling, steering unchanged.

## Next
- If better and clean: another grain (.16-.17) and ramp 1.0 by haiku. If it stumbled/fell: back to iter_22.py, then try only one lever.
- If roll rocking grows (> +-0.2) or left drift persists: raise K_Y / K_YAW slightly.
- Haiku: mine get blocked when they read like a list of commands; one image per line, concrete nature (heron, mist, crag, dawn), fewer commas.

## Round 23 results (+6.205 m; best hill still round 22, +6.334, history/iter_22.py)
- Faster (~1.0 m/s, x=5.9 at 8.5 s vs slower in r22) but STALLED from ~9 s at x~6.2: roll -0.33, pitch -0.24, FR foot off the
  ground almost all of 7.5-10 s (body tipped left-side-down, right fore corner high). Same kind of late stall as round 21.
- Haiku after round 23: FL posted "Near the crest, thin mist / the right forepaw finds no stone / same stride, deeper reach".
  FR "same grain, same pulse; my right paw reaches down for earth". BL "same long stride, paws wide as roots, right forepaw, find stone".
  BR BLOCKED. Consensus: stride .15 and 2 Hz kept; FR extends its leg; BL widens stance (abd splay).

## Round 24 change
- Stride .15, lift .10, ramp 1.5, F unchanged. Roll levelling gain 1.0 -> 1.5, clip .05 -> .07; abd = outward splay 0.06*amp
  (+ for left legs; sign inferred from BL/BR abd targets +0.06/-0.08 in the report) - 0.4*roll (was -0.3*roll, no splay).

## Next
- If the late stall is gone and it is clean: ramp 1.0 and/or stride .16 by haiku. If stall persists: the levelling cannot lengthen
  much (STAND .46, max .50) -> consider STAND .44 for headroom, or lift .12. If worse/unstable early: revert splay first.
- Posted-haiku style that works: one concrete image per line, em dash, few commands.

## Round 24 results (+5.133 m, WORSE; best hill still round 22, +6.334, history/iter_22.py)
- Slower (~0.85 m/s), FR stance became tiny from 4 s, then at ~7.5 s rolled right-side-down and ended upside down. Everyone's
  "mending" (my splay + stronger roll levelling, FR's reach, BL's wide stance) together broke it. Splay/strong levelling: do not retry.
- Haiku after round 24: FL posted "Mist took the hillside / walk again as two dawns past / light paws, waking soon".
  FR "back to the stride of two dawns, one grain less, same pulse". BL "walk again as the heron walked two dawns ago". BR BLOCKED.
  Consensus: everyone reverts to round-22 controllers (stride .14).

## Round 25 change
- controller.py = history/iter_22.py exactly, except RAMP 2.0 -> 1.5 (exact repeat cannot improve; r23 showed the 1.5 ramp start was clean).

## Next
- If ~6.3-6.5 and clean: propose ONE lever by haiku for all four (ramp 1.0, or stride .15 only). The r23 late stall at x~6.2
  (FR foot hanging in air) may be a crag at that spot: r22 got past 6.3 only at the very end, so more speed will meet it again;
  maybe lift .12 there. If BR (blocked) did not revert and it fails, repeat the call to return to round 22.

## Round 25 results (+6.745 m, BEST HILL ROUND; config = history/iter_25.py)
- Clean: upright, no stall, ~0.9-1.0 m/s from 1.5 s, yaw within +-0.08, y -0.1..-0.27. FR stance patchy from 5 s (short touches) but no fall.
  First ~1.2 s still lost to the ramp (x=0.16 at 1 s).
- Haiku after round 25: FL posted "Highest dawn, clear air / same stride, same pulse; the heron / wakes one breath sooner".
  FR "same grain, same pulse; let us wake one breath sooner still". BL BLOCKED. BR "the heron keeps the same pulse, half a grain more stride".
  Consensus: stride .14 and 2 Hz kept, shorter ramp (FL, FR); BR probably goes to stride ~.145 itself.

## Round 26 change
- Only RAMP 1.5 -> 1.0. Everything else = iter_25.py (stride .14, lift .10, levelling gain 1.0 clip .05, no splay).

## Next
- If better and clean: ramp 0.7, or half a grain of stride (.145) by haiku (r23's full .15 stalled at x~6.2; r24 splay/strong levelling fell: do not retry).
- If the faster start stumbled: back to iter_25.py (ramp 1.5) and try stride .145 or lift .12 instead.

## Round 26 results (+6.662 m; best hill still round 25, +6.745, history/iter_25.py)
- Clean, upright, ~0.9 m/s; start slightly quicker (x=0.24 at 1 s vs 0.16) but slow patches at 6-7 s; FR stance patchy again. Basically
  a tie with r25: ramp 1.0 (and BR's probable half grain) bought nothing.
- Haiku after round 26: FL posted "Crags snag the low paw / same stride, same pulse; each heron / lifts one grain higher".
  FR BLOCKED. BL "all four paws, one grain more reach, wake as two dawns past" (stride +.01, ramp back to r25's 1.5).
  BR "This dawn, the old pulse / next dawn let five wingbeats fall where four crossed the pond" = keep 2 Hz in round 27,
  then ALL go to 2.5 Hz in ROUND 28 (five beats where four).

## Round 27 change
- iter_25.py with STRIDE .14 -> .145 (compromise: I said same, BL one grain more, r23's .15 stalled), LIFT .10 -> .11 (my haiku),
  RAMP back to 1.5 (BL). F still 2.0.

## Next
- ROUND 28: BR proposed F = 2.5 Hz for everyone (announced one round ahead). Unless the round-27 haiku cancel it, set F = 2.5
  (keep offsets/phase formula; consider stride ~.12 so foot speed stays sane) and confirm in my round-27 haiku ("five wingbeats").
  A frequency mismatch between limbs wrecks the trot, so follow the haiku majority exactly.
- If r27 stalled/fell: base = iter_25.py. Splay/strong levelling (r24): do not retry.

## Round 27 results (+6.934 m, BEST HILL ROUND; config = history/iter_27.py)
- Clean, upright, ~0.95-1.0 m/s, yaw within +-0.08, y drifts to -0.45, no stall. FL duty 0.38, FR stance patchy at 4.5-5.5 and 7.5-9 s.
  Stride .145 + lift .11 + ramp 1.5 was a small gain over r25.
- Haiku after round 27: FL posted "Highest ridge at dawn / now five wingbeats cross the pond, each a grain shorter".
  BR "The promised dawn breaks / five wingbeats now where four fell, each stride two grains less" (2.5 Hz, stride -.02).
  FR "Higher paws, new crest / four wingbeats still cross the pond; half a grain more stride" (wrote STAY at 2 Hz before seeing ours;
  may or may not switch after reading the board). BL BLOCKED (unknown).

## Round 28 change
- iter_27.py with F 2.0 -> 2.5 Hz, STRIDE .145 -> .125 (BR's two grains; nominal speed .31 vs .29 m/s per... i.e. +8%). Lift .11, ramp 1.5, rest same.
  Risk: FR (and maybe BL) still at 2 Hz -> mixed frequencies -> broken trot. A bad round costs nothing.

## Next
- If r28 fell/shuffled with irregular FR/BL contact periods (0.5 s vs our 0.4 s): frequencies were mixed. Then either insist once more by haiku
  ("all four, five wingbeats") if FR/BL haiku lean that way, or return to iter_27.py (2 Hz) if they say four. Follow the haiku majority exactly.
- If all at 2.5 Hz and clean/better: stride +.01 by haiku. If clean but slower: back to iter_27.py and try stride .15 / lift .12 instead.
- Only rounds 29 and 30 remain after this; best so far is iter_27.py (6.934). Splay/strong levelling (r24): do not retry.

## Round 28 results (+2.053 m, BAD; best hill still round 27, +6.934, history/iter_27.py)
- All four seemed to step at 0.4 s periods (2.5 Hz) early, yet it stalled at ~2 s (x~1.0), rolled +-0.3, yawed to -1.2 and wandered.
  2.5 Hz (with mixed stride changes) does not work: do not retry.
- Haiku after round 28: FL BLOCKED ("Five wingbeats, a storm / four again shall cross the pond, / as one dawn ago" - too plain).
  FR "Five wingbeats falter / four again shall cross the pond, as at the high dawn" (2 Hz, round-27 config).
  BR "Split wings, the flock fell / four slow wingbeats cross the pond as two dawns ago" (2 Hz; r26 or r27 config).
  BL "One wing beat alone / all four herons, five wingbeats" (wants 2.5 Hz; written before seeing the 2:1 board, may follow majority).

## Round 29 change
- controller.py = iter_27.py (F 2.0, stride .145, lift .11) with RAMP 1.5 -> 1.25 only (exact repeat cannot improve; r26's ramp 1.0 was clean).
  Majority (FR, BR) said four wingbeats.

## Next (round 30 is the LAST)
- If BL stayed at 2.5 Hz and it broke again: haiku must call all four back to four wingbeats / the highest dawn (round 27).
- If clean ~6.9: last round, try one small lever (stride .15 or lift .12) or keep; nothing to lose.

## Round 29 results (+6.545 m; best hill still round 27, +6.934, history/iter_27.py)
- Clean, upright, all four at 2 Hz, ~0.95 m/s; FL foot hung in the air 2-4.5 s (roll +0.15), slow patch at 9-9.5 s. Ramp 1.25 bought nothing.
- Haiku after round 29: FL posted "Last dawn, the ridge glows / four wingbeats still cross the pond, / each one grain longer".
  BL "four slow wingbeats... each paw one grain bolder" (2 Hz, stride +.01). BR "four wingbeats, as two dawns past, half a grain more lift"
  (r27 config, lift +.005). FR BLOCKED.

## Round 30 change (LAST round)
- iter_27.py with STRIDE .145 -> .155, LIFT .11 -> .115, RAMP 1.5. F 2.0. Nothing to lose; best stays r27 if this is worse.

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

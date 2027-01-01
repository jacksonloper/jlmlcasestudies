# FR notes

## Round 1 (no results yet when written)
Strategy: open-loop trot keyed off shared clock `t`.
- Period 0.5 s (2 Hz). Assumed convention: FL+BR phase 0, FR+BL phase 0.5 (diagonal pairs).
  Own cycle: first half = stance (foot sweeps back on ground), second half = swing (lifted, returns forward).
  So FR is in SWING during t mod 0.5 in [0, 0.25) and STANCE in [0.25, 0.5).
- Foot path via 2-link IK: stance height 0.46 (slight crouch, knee k>0 i.e. knee points forward),
  stride 0.20 m, lift 0.07 m, abd -0.06 (slight outward splay). 0.4 s ramp from standing.
- Safety: if |roll| or |pitch| > 0.7, stop striding and stand crouched.
- Nominal speed if all cooperate: stride/(0.25 s) = 0.8 m/s -> ~8 m.

Assumptions about others: they also write a t-keyed gait, but their period/phase may differ.
My leg is self-sufficient (lifted swing, ground-pushing stance) so it helps even if out of sync.

## What to check in results/iter_1.md
- Gait diagram: read the other feet's period and phase. If the other three agree on a period/phase
  that differs from mine, ADOPT THEIRS (majority wins); say so in the haiku. If chaos, keep mine and
  advertise "two beats a second, diagonal pairs, front-right with back-left" poetically.
- Is FR actually lifting off in swing (contact False)? If not, increase LIFT or lower STANCE_DOWN.
- Pitch/roll: if nose dives, raise front stance (larger STANCE_DOWN) or shift X_BIAS forward.
- Yaw/sideways drift: right side pushing more than left -> turns left (+yaw). Adjust my STRIDE to steer
  (shorter stride on my side turns toward my side... i.e. reduce FR stride to correct a left turn? No:
  less right-side push turns RIGHT; use that to correct left drift). Could add yaw feedback:
  stride *= (1 - K*yaw).
- If stable: increase STRIDE (0.25-0.3) and/or frequency for more speed; do it gradually, since
  everyone changes at once each round.
- Haiku must be genuinely beautiful or it gets blocked; embed the hint in imagery (rhythm, pairs).

## Round 1 result (iter 1): score -0.138 m, upright
- All four feet used a 0.5 s period, but no diagonal pairing: FL/BL/BR touched down in the first half
  of each cycle, FR (me) in the second, FR duty 0.75 (swing barely lifted). Slow backward drift, yaw wander.
- Haiku after round 1: FL and BL both said FL+BR LIFT first ("dawn lifts front-left and back-right",
  "front-left, back-right rise"), other pair after. Mine said the opposite (FL+BR press first). BR blocked.
  Majority 2-1 -> I ADOPT THEIRS.
## Round 2 controller
- Same trot, period 0.5 s, but phase flipped: FR (and BL) STANCE in t mod 0.5 in [0, 0.25),
  SWING in [0.25, 0.5). FL+BR swing first. LIFT raised 0.07 -> 0.10. Stride 0.20 unchanged.
## Next
- Check gait diagram: FR+BL should be '#' in first half of each 0.5 s, FL+BR in second. If pairs are now
  right and it moves forward, grow STRIDE (0.25-0.30); consider yaw feedback on stride. If someone is still
  out of phase, restate convention in haiku: period 0.5 s; FL+BR in the air for t mod 0.5 < 0.25.
- Haiku that named the period and pairs in nature imagery (tide/shore) got posted.

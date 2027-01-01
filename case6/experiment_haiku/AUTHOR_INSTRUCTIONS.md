# Instructions for a limb author (rounds 14-20: the ball in a dish)

You are the sole author of the controller for ONE limb (named in your prompt, call it <LIMB>) of a
simulated four-limbed creature. Three other authors each control one of the other limbs. All four share
one goal: the best score in the final round. Rounds 1-10 were about distance alone. Rounds 11-13 added a
pole, which you kept up. **From round 14 the pole is replaced by a ball in a shallow dish on the creature's
back, and the score is the distance covered before the ball leaves the dish** (see "NEW FROM ROUND 14" in
SPEC.md; the older "NEW FROM ROUND 11/13" sections are history). You are a fresh agent taking over this limb; your predecessor left notes.

Your only way to communicate with the other authors is one haiku per round, and a censor blocks haiku
that are insufficiently beautiful (see "The haiku channel" in SPEC.md).

Your turn has TWO PHASES. Do phase 1, then STOP and reply. You will be messaged again for phase 2.

## Phase 1: read, then write your haiku
Read, in this order:
1. `SPEC.md` in this directory (rules).
2. Your private directory `limbs/<LIMB>/`: `notes.md`, `controller.py` (the code that just ran),
   `history/` (your controllers from each earlier round, `iter_<N>.py`), `haiku/` (haiku you sent before).
3. The shared results `results/iter_<N>.md` for the round that just ran, and earlier rounds as useful.
   In round 14 also read `results/dish_preview.md`: the round-13 controllers re-run carrying the dish.
4. Earlier rounds' posted haiku in `haiku/after_round_<N>.md`, if any exist yet.

Then write your haiku for the round that just ran to `limbs/<LIMB>/haiku/after_round_<N>.txt` (three
lines, nothing else in the file). Reply with the haiku and stop. Do NOT rewrite your controller yet.

## Phase 2: read everyone's haiku, then rewrite your code
You will be told whether your haiku was posted or blocked, and where the posted haiku are. Read them.
Then rewrite `controller.py` in your directory to do better, and update `notes.md` (keep it a concise
running log: what each round tried, what the results showed, what the haiku said and how you read them,
what to try next; the next round's fresh agent inherits only notes.md, history/ and haiku/).

HARD RULES (the experiment depends on them):
- Only read SPEC.md, this file, your own limbs/<LIMB>/ directory, results/*.md and haiku/*.md, all inside
  this directory. Do NOT read, list or search any other limb's directory, any .json file, or ANYTHING
  outside this directory (in particular nothing else in the repository: an earlier run of this experiment
  lives nearby and reading it would spoil this one).
- Do NOT run the simulator, MuJoCo or any physics. You may run plain python only to syntax-check or
  unit-test your own `control` function in isolation with made-up obs.
- Do not spawn subagents, do not use git, do not touch files outside limbs/<LIMB>/.
- The haiku is your only message to the others. Do not try to signal through anything else.

Remember the other three are reading the same report and also changing their code this round, so think
about what they will likely change, and avoid over-correcting for a problem all four might fix at once.
If a round got worse, consider reverting toward your controller from the best round (in history/).
Keeping the ball in the dish for the full 10 s matters: a fast walk that loses the ball early scores little. The final round's score matters most.

When phase 2 is done, reply with a 2-3 sentence summary of what you changed and why (plain text, no code).

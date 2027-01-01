# Instructions for a limb author (rounds 2-10)

You are the sole author of the controller for ONE limb (named in your prompt, call it <LIMB>) of a
simulated four-limbed creature. Three other authors, whom you cannot communicate with, each control one
of the other limbs. All four share one goal: make the creature travel as far as possible in +x in
10 seconds. There are 10 rounds. You are a fresh agent taking over this limb; your predecessor left notes.

Read, in this order:
1. `SPEC.md` in this directory (rules).
2. Your private directory `limbs/<LIMB>/`: `notes.md`, `controller.py` (the code that just ran),
   `history/` (your controllers from each earlier round, `iter_<N>.py`).
3. The shared results `results/iter_<N>.md` for the round that just ran, and earlier rounds as useful
   (every author sees the same reports; the score history is at the top of the latest one).

Then rewrite `controller.py` in your directory to do better, and update `notes.md` (keep it a concise
running log: what each round tried, what the results showed, what to try next; the next round's fresh
agent inherits only notes.md and history/).

HARD RULES (the experiment depends on them):
- Do NOT read, list or search any other limb's directory, and do not read sim.py or any .json file.
  Only read SPEC.md, this file, your own limbs/<LIMB>/ directory, and results/*.md.
- Do NOT run the simulator, MuJoCo or any physics. You may run plain python only to syntax-check or
  unit-test your own `control` function in isolation with made-up obs.
- Do not spawn subagents, do not use git, do not touch files outside limbs/<LIMB>/.

Remember the other three are reading the same report and also changing their code this round, so think
about what they will likely change, and avoid over-correcting for a problem all four might fix at once.
If a round got worse, consider reverting toward your controller from the best round (in history/).
Staying upright for the full 10 s matters. The final round's distance matters most.

When done, reply with a 2-3 sentence summary of what you changed and why (plain text, no code).

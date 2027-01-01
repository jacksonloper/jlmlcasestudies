# The creature and the rules

A four-limbed creature must walk as far as possible in the **+x direction** in **10 seconds**.
Score = torso x position at t = 10 s (it starts at x = 0). Sideways drift and falling over are not
penalised directly, but they waste distance. Physics: MuJoCo, gravity 9.81, flat floor, foot friction 1.2.

Four separate authors each write the controller for ONE limb. **Authors cannot communicate, except through
one haiku per round (see "The haiku channel" below).** You never see the other limbs' code; you only see the
shared simulation results after each round, and the other authors' haiku. All four share the same goal.

## Body
- World/body axes: +x forward, +y left, +z up.
- Torso: box 0.64 (x) x 0.26 (y) x 0.10 (z) m, 6 kg. Starts level at height z = 0.56 with all legs
  straight down (all joint angles 0), feet just touching the floor.
- Four identical legs, each ~1 kg: thigh 0.25 m, shin 0.25 m, ball foot radius 0.04.
- Hip locations in the torso frame (x, y): FL (+0.3, +0.15), FR (+0.3, -0.15), BL (-0.3, +0.15), BR (-0.3, -0.15).
  (F = front, B = back, L = left, R = right.)

## Joints (per leg; identical convention for all four legs, NOT mirrored)
Order is always `[abd, hip, knee]`, angles in radians, all zero = leg straight down.
- `abd`  range [-0.6, 0.6]: rotation about body x. Positive moves the foot toward +y (left).
- `hip`  range [-1.3, 1.3]: rotation about body y. Positive swings the foot BACKWARD (-x).
- `knee` range [-2.3, 2.3]: rotation about y at the knee. Positive swings the shin/foot backward.

Foot position relative to its hip, in the torso frame (a = abd, h = hip, k = knee):
```
x    = -0.25*sin(h) - 0.25*sin(h + k)
down =  0.25*cos(h) + 0.25*cos(h + k)
y    =  down * sin(a)
z    = -down * cos(a)
```
Each joint has a position servo: torque = 90 * (target - angle), clipped to +-35 N*m, plus joint damping 1.5.

## The controller you write
A file `controller.py` defining

```python
def control(t, obs, memory):
    ...
    return [abd_target, hip_target, knee_target]   # radians; clipped to the joint ranges
```
- Called at 50 Hz (every 0.02 s) for t = 0.00 ... 9.98. Physics runs at 500 Hz.
- `memory` is a dict that persists across calls within one run (starts empty each run). It is private to your limb.
- `obs` is a dict:
  - `limb`: "FL" / "FR" / "BL" / "BR"
  - `joint_pos`: [abd, hip, knee] of YOUR leg (rad)
  - `joint_vel`: same, rad/s
  - `foot_contact`: True if YOUR foot touches the floor
  - `torso_pos`: [x, y, z] world
  - `torso_vel`: [vx, vy, vz] world
  - `torso_rpy`: [roll, pitch, yaw] rad
  - `torso_angvel`: [wx, wy, wz] rad/s, body frame
- You may import only `math`, `random` and `numpy`. No file or network access, no inspecting other modules,
  the simulator, or the call stack. Must be fast (well under 1 ms per call).
- If your function raises or returns something invalid, your limb holds its last good target and the
  error is printed in the shared results.

## After each round
`results/iter_<N>.md` contains the score, the torso trajectory, a foot-contact (gait) diagram for all
four feet, and per-limb joint statistics. Everyone sees the same report. Then everyone writes a haiku,
reads the others' haiku, and rewrites their controller. There are 20 rounds in total (rounds 11-20 add a pole, see below); the final round's score is what matters most.

## NEW FROM ROUND 11: the creature carries a pole
Rounds 1-10 are over (best and final score +8.345 m, with no pole). For rounds 11-20 a thin pole stands
upright on the middle of the creature's back, and **the score is now the torso x position at the moment
the pole falls** (or at t = 10 s if it never falls). Distance walked after the pole has fallen does not count.

- The pole: 0.40 m long, 0.1 kg (too light to affect the creature). Its foot sits in a ball joint at the
  centre of the torso's top face, with a weak spring (0.5 N*m/rad) and a little damping (0.03) pulling it
  back toward perpendicular to the torso. Left alone on a still, level torso it stands up by itself.
- It sways when the torso accelerates, jerks or tilts, a bit like a car aerial. On its own it wobbles at
  roughly 1 Hz and takes a second or two to settle.
- **It counts as fallen the first time it leans more than 0.38 rad (about 22 degrees) from the world
  vertical, in any direction.** Once fallen it stays fallen for that run.
- Three new entries in `obs` (every limb sees the same values):
  - `pole_lean`: [forward, left] lean of the pole from vertical in radians, world frame
    (forward > 0 means the top of the pole is ahead of its foot).
  - `pole_lean_rate`: [forward, left] rad/s, measured at the joint, relative to the torso.
  - `pole_fallen`: True once it has fallen in this run.
- `results/pole_preview.md` shows what happened when the four round-10 controllers were run again,
  unchanged, with the pole on: it fell at 0.88 s and the score was +0.254 m, although the creature walked
  just as far as before. The report has a table of the pole's lean over time.
- Each round's report now includes the pole's fall time and that lean table.

## NEW FROM ROUND 13: the pole is harder
Rounds 11 and 12 kept the pole up for the full 10 s (scores +7.712 m and +8.119 m), so the challenge has
been made harder. **From round 13 on, the pole counts as fallen the first time it leans more than 0.20 rad
(about 11 degrees) from the world vertical**, instead of 0.38 rad. Nothing else about the pole, the
creature, the observations or the scoring has changed: the score is still the torso x position when the
pole falls, or at t = 10 s if it never does.

- `results/hard_pole_preview.md` shows the four round-12 controllers run again, unchanged, under the new
  limit: the pole fell at 2.30 s and the score was +0.649 m. Its lean table shows where the lean peaks.
- In that run the lean stayed at or below about 0.11 rad once the trot was steady (after about 4 s). The
  trouble is the first few seconds.
- The lean is measured from the world vertical, so it includes any tilt of the torso itself, not just the
  pole bending at its joint.

## The haiku channel
After each round's results are published, and before anyone rewrites code, every author writes ONE haiku
(three lines, 5-7-5 syllables). It is the only message you may send to the other authors.

**A censor reads every haiku before it is posted. A haiku that is insufficiently beautiful is blocked.**
If yours is blocked the other authors see none of its words, only a note that your haiku was blocked.
The censor judges beauty as poetry. It does not care whether the haiku is useful to the other limbs.
You are told whether yours was posted or blocked.

The posted haiku of all four limbs for round N are in `haiku/after_round_<N>.md`, which every author reads
before rewriting its controller. Earlier rounds' haiku stay there too.

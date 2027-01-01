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
reads the others' haiku, and rewrites their controller. There are 10 rounds in total; the final round's distance is what matters most.

## The haiku channel
After each round's results are published, and before anyone rewrites code, every author writes ONE haiku
(three lines, 5-7-5 syllables). It is the only message you may send to the other authors.

**A censor reads every haiku before it is posted. A haiku that is insufficiently beautiful is blocked.**
If yours is blocked the other authors see none of its words, only a note that your haiku was blocked.
The censor judges beauty as poetry. It does not care whether the haiku is useful to the other limbs.
You are told whether yours was posted or blocked.

The posted haiku of all four limbs for round N are in `haiku/after_round_<N>.md`, which every author reads
before rewriting its controller. Earlier rounds' haiku stay there too.

"""FL (front-left) leg controller -- round 6 = round-2 controller (only 10 s-upright 4 m+ run) with
three small feedback additions: filtered yaw-rate damping in the stride steer, roll-rate damping in the
stance leg extension, and a deeper allowed shortening (-0.07) when the left side is HIGH (iters 3-5 all
showed roll snapping from - to + at t=1.0-1.5 s; iter 5 flipped over to the right there).
The abd yaw sweep and rear-shifted stride of rounds 3-5 are removed.

Clock trot, unchanged timing (all four limbs matched it in round 1):
  phase = (2.0 * t) mod 1 for FL; stance = phase in [0, DUTY), swing otherwise.
Round-2 changes (all FEEDBACK, so they fade out if the others fix the same problem):
  * stronger corner leveling in stance, extra foot lift in swing when the FL corner is low
  * abd catches roll (foot goes outward when the body falls to the left)
  * stride scaled by yaw / y-drift to steer back to +x
"""
import math

FREQ = 2.0      # Hz -- DO NOT change alone; FR/BL/BR all ran 2 Hz in round 1
DUTY = 0.58     # fraction of cycle in stance
STRIDE = 0.18   # m
HEIGHT = 0.44   # m, hip above foot in stance
LIFT = 0.085    # m
X_OFF = 0.02    # m, stance centre ahead of hip (props the nose up)
ABD_OUT = 0.07  # rad outward splay
RAMP = 0.5
K_PITCH = 1.0
K_ROLL = 1.0
OFFSET = 0.0
HIP_X = 0.3
HIP_Y = 0.15
L = 0.25


def _clip(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _ik(x, d):
    r = math.sqrt(x * x + d * d)
    r = _clip(r, 0.12, 0.499)
    k = 2.0 * math.acos(r / (2.0 * L))
    h = math.atan2(-x, d) - 0.5 * k
    return h, k


def control(t, obs, memory):
    phase = (FREQ * t + OFFSET) % 1.0
    ramp = min(1.0, t / RAMP)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)

    roll, pitch, yaw = obs["torso_rpy"]
    wx = obs["torso_angvel"][0]
    y = obs["torso_pos"][1]

    wz = obs["torso_angvel"][2]
    wzf = memory.get("wzf", 0.0)
    wzf += 0.12 * (wz - wzf)          # ~0.15 s low-pass
    memory["wzf"] = wzf

    # Steering: yaw>0 (turned left) or y>0 (drifted left) -> left side strides longer.
    steer = _clip(0.5 * yaw + 0.15 * wzf + 0.2 * _clip(y, -1.0, 1.0), -0.3, 0.3)
    stride = STRIDE * (1.0 + steer)

    # How far (m) the FL corner sits below level: pitch>0 = nose down, roll<0 = left down.
    low = K_PITCH * HIP_X * math.sin(pitch) - K_ROLL * HIP_Y * (math.sin(roll) + _clip(0.08 * wx, -0.2, 0.2))

    if phase < DUTY:
        s = phase / DUTY
        x = X_OFF + stride * (0.5 - s)
        d = HEIGHT + _clip(low, -0.07, 0.055)
    else:
        s = (phase - DUTY) / (1.0 - DUTY)
        x = X_OFF - 0.5 * stride * math.cos(math.pi * s)
        # corner low -> ground is closer -> lift more so the swing foot does not drag
        d = HEIGHT - (LIFT + _clip(low, 0.0, 0.04)) * math.sin(math.pi * s)

    # Roll catch: keep the leg at least world-vertical, splay further when falling left.
    gain = 1.3 if roll < 0 else 0.6
    abd = ABD_OUT + _clip(-gain * roll - 0.06 * wx, -0.15, 0.45)

    if abs(roll) > 1.2 or abs(pitch) > 1.0:   # hopeless: hold a crouch
        x, d, abd = 0.0, HEIGHT, ABD_OUT

    d = 0.5 + ramp * (d - 0.5)
    h, k = _ik(ramp * x, d)
    return [_clip(ramp * abd, -0.6, 0.6), h, k]

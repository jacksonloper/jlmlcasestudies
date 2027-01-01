"""FL (front-left) leg controller -- round 5.

Round-5: iter 4 was fastest yet (x=2.8 at 4 s) but rolled over LEFT at 4-4.5 s. The abd yaw sweep is now
one-sided (foot never inside its nominal splay, so left support is never narrowed), gain/clip reduced
(0.35, 0.12); roll-RATE damping added to the stance leg extension and a stronger abd rate catch.

Round-4: iter 3 locked at yaw ~+1.1 (walked diagonally, 0.78 m/s path speed). Stride steer now only
extends the rearward push (clip 0.35); abd stance sweep doubled (clip 0.20 rad) as the direct yaw actuator.

Round-3: yaw control is the priority (iter 2 stalled 3x when yaw spiked, ended at yaw +1.8):
filtered yaw-rate damping + stronger yaw P in the stride steer, plus a small abd sweep in stance
that pushes the front sideways against the yaw error. STRIDE 0.18->0.20, X_OFF 0.02->0.03.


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
STRIDE = 0.20   # m
HEIGHT = 0.44   # m, hip above foot in stance
LIFT = 0.085    # m
X_OFF = 0.03    # m, stance centre ahead of hip (props the nose up)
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
    wzf += 0.12 * (wz - wzf)          # ~0.15 s low-pass (gait-frequency wobble removed)
    memory["wzf"] = wzf

    # Steering (round 4): yaw>0 (turned left) or turning left -> left side pushes further BACK (no extra
    # forward reach: a far-forward touchdown acts as a brake, which may be why stride steering failed in iter 3).
    yerr = 0.6 * yaw + 0.25 * wzf + 0.05 * _clip(y, -1.0, 1.0)
    steer = _clip(yerr, -0.35, 0.35)
    stride = STRIDE * (1.0 + steer)
    x_c = X_OFF - 0.5 * STRIDE * max(steer, 0.0)
    # abd sweep during stance: foot moves toward +y rel. body -> front of body pushed to -y -> yaw decreases.
    # Direct lateral force at a 0.3 m lever: the main yaw actuator now (was clipped at 0.10 in round 3).
    sweep = _clip(0.35 * yerr, -0.12, 0.12)
    # one-sided: the foot only ever moves OUTWARD of nominal (never narrows the left support base)
    if sweep >= 0.0:
        sw_td, sw_lo = 0.0, sweep          # touchdown at nominal, sweep outward through stance
    else:
        sw_td, sw_lo = -sweep, 0.0         # touchdown outward, sweep in to nominal

    # How far (m) the FL corner sits below level: pitch>0 = nose down, roll<0 = left down.
    low = K_PITCH * HIP_X * math.sin(pitch) - K_ROLL * HIP_Y * (math.sin(roll) + _clip(0.08 * wx, -0.2, 0.2))

    if phase < DUTY:
        s = phase / DUTY
        x = x_c + stride * (0.5 - s)
        d = HEIGHT + _clip(low, -0.04, 0.055)
        abd_sw = sw_td + (sw_lo - sw_td) * s
    else:
        s = (phase - DUTY) / (1.0 - DUTY)
        x = x_c - 0.5 * stride * math.cos(math.pi * s)
        # corner low -> ground is closer -> lift more so the swing foot does not drag
        d = HEIGHT - (LIFT + _clip(low, 0.0, 0.04)) * math.sin(math.pi * s)
        abd_sw = sw_lo + (sw_td - sw_lo) * (0.5 - 0.5 * math.cos(math.pi * s))

    # Roll catch: keep the leg at least world-vertical, splay further when falling left.
    gain = 1.3 if roll < 0 else 0.6
    abd = ABD_OUT + abd_sw + _clip(-gain * roll - 0.09 * wx, -0.15, 0.45)

    if abs(roll) > 1.2 or abs(pitch) > 1.0:   # hopeless: hold a crouch
        x, d, abd = 0.0, HEIGHT, ABD_OUT

    d = 0.5 + ramp * (d - 0.5)
    h, k = _ik(ramp * x, d)
    return [_clip(ramp * abd, -0.6, 0.6), h, k]

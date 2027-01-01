"""FR limb controller, round 10 (= iter_8 which stayed upright, with DOWN 0.44, pitch gain 0.25,
fixed +0.01 foot-forward shift; round 9 tall-front-leg changes undone: it rolled left at once).
Round 9 text: FR limb controller, round 9 (iter_8 + anti-nose-dive: taller front leg DOWN 0.455,
pitch->leg-extension gain 0.35, foot centre shifted forward with nose-low pitch).
Round 8 text: FR limb controller, round 8 (iter_7 + stronger symmetric yaw steering, tilt
stride-cut only above 0.5 rad, stride cap 0.32). Round 7 text: round-2/6 controller, but the stride now tracks
the measured forward body speed (stride ~ v * stance time, 0.16..0.28 m) so my
foot no longer stalls/brakes under a body moving ~1 m/s (iters 5 and 6 both
toppled forward-right over a continuously planted FR foot). Yaw steering is
milder (never below 65% stride); roll-low leg extension clamp +0.06.

Timing convention (unchanged, appeared to match the others' 0.5 s period):
  T = 0.5 s, phase = (t/T + offset) % 1, FR offset 0.5, phase < SWING = swing.
Signs verified from iter_1 report: roll>0 = right side low, pitch>0 = nose low,
yaw>0 = turned left.
"""
import math

T = 0.5
SWING = 0.4
STRIDE = 0.16
DOWN = 0.44        # hip-to-foot vertical distance (0.50 = straight)
LIFT = 0.06
ABD_OUT = -0.14    # FR: negative abd = foot outward (-y)
RAMP = 0.4
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
L = 0.25


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _ik(x, down):
    r = math.hypot(x, down)
    r = min(max(r, 0.12), 2 * L - 1e-4)
    k = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)
    return phi - 0.5 * k, k


def control(t, obs, memory):
    limb = obs.get("limb", "FR")
    off = OFFSETS.get(limb, 0.5)
    amp = min(1.0, t / RAMP)
    phase = (t / T + off) % 1.0

    roll = pitch = yaw = wx = wz = 0.0
    try:
        roll, pitch, yaw = [float(v) for v in obs["torso_rpy"]]
        wx, _, wz = [float(v) for v in obs["torso_angvel"]]
    except Exception:
        pass

    if abs(roll) > 1.2 or abs(pitch) > 1.2:
        h, k = _ik(0.0, DOWN)          # badly tipped: stand, don't thrash
        return [ABD_OUT, h, k]

    # Yaw steering: turned left (yaw>0) -> right side takes shorter strides.
    # Base stride follows the (low-passed) forward body speed so the stance
    # foot moves back at about body speed instead of braking.
    vf = 0.0
    try:
        vx, vy, _ = [float(v) for v in obs["torso_vel"]]
        vf = vx * math.cos(yaw) + vy * math.sin(yaw)
    except Exception:
        pass
    if not math.isfinite(vf):
        vf = 0.0
    vfilt = memory.get("vf", 0.0)
    vfilt += 0.15 * (vf - vfilt)
    memory["vf"] = vfilt
    base = _clamp(vfilt * T * (1.0 - SWING), STRIDE, 0.28)
    stride = base * (1.0 - _clamp(0.8 * yaw + 0.08 * wz, -0.5, 0.45))
    # Only calm the stride when tilting a LOT (round 7: cutting stride at
    # |roll|>0.25 shortened the right side and fed a right-turn spiral).
    tilt = max(abs(roll), abs(pitch))
    if tilt > 0.5:
        stride *= _clamp(1.0 - 1.5 * (tilt - 0.5), 0.6, 1.0)
    stride = min(stride, 0.32)

    if phase < SWING:
        s = phase / SWING
        x = -0.5 * stride * math.cos(math.pi * s)
        lift = LIFT * math.sin(math.pi * s)
        stance = False
    else:
        s = (phase - SWING) / (1.0 - SWING)
        x = 0.5 * stride * (1.0 - 2.0 * s)
        lift = 0.0
        stance = True

    # nose-low -> place/keep my front foot further forward to catch the body
    x += 0.01
    x *= amp
    lift *= amp
    down = 0.50 - (0.50 - DOWN) * amp - lift
    if stance:
        # right side low / nose low -> extend my (front-right) leg; else shorten
        down += _clamp(0.15 * roll + 0.25 * pitch, -0.04, 0.05) * amp
    down = min(down, 0.495)

    # Lateral balance: falling right (roll>0) -> foot further out; falling
    # left -> pull foot in under the body (pushes body back to the right).
    abd = ABD_OUT * amp - _clamp(0.5 * roll + 0.06 * wx, -0.22, 0.30)
    abd = _clamp(abd, -0.45, 0.10)

    h, k = _ik(x, down)
    return [abd, h, k]

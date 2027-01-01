"""FR limb controller, round 4: round-3 trot + balance feedback, with stronger
yaw correction (higher gains, slow yaw integral, bigger lateral abd sweep).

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

    # Yaw steering: turned left (yaw>0) -> right side takes shorter strides
    # (down to a slightly reversed stride when badly turned).
    # Slow integral of yaw removes the persistent left-turn bias (clamped).
    yi = memory.get("yi", 0.0)
    if t > RAMP and abs(yaw) < 1.6:
        yi = _clamp(yi + 0.02 * yaw, -0.6, 0.6)
    memory["yi"] = yi
    yerr = _clamp(1.3 * yaw + 0.15 * wz + 0.6 * yi, -0.8, 1.35)
    stride = STRIDE * (1.0 - yerr)
    # Lateral sweep: in stance my foot moves toward +y (relative to body) when
    # yaw>0, pushing the front of the body to -y, i.e. turning it back right.
    sweep = _clamp(0.50 * yaw + 0.05 * wz + 0.2 * yi, -0.22, 0.22)
    # If the body is tilting a lot, calm down the stride.
    tilt = max(abs(roll), abs(pitch))
    if tilt > 0.25:
        stride *= _clamp(1.0 - 2.0 * (tilt - 0.25), 0.3, 1.0)

    if phase < SWING:
        s = phase / SWING
        x = -0.5 * stride * math.cos(math.pi * s)
        lift = LIFT * math.sin(math.pi * s)
        stance = False
        dabd = sweep * math.cos(math.pi * s)
    else:
        s = (phase - SWING) / (1.0 - SWING)
        x = 0.5 * stride * (1.0 - 2.0 * s)
        lift = 0.0
        stance = True
        dabd = sweep * (2.0 * s - 1.0)

    x *= amp
    lift *= amp
    down = 0.50 - (0.50 - DOWN) * amp - lift
    if stance:
        # right side low / nose low -> extend my (front-right) leg; else shorten
        down += _clamp(0.15 * roll + 0.28 * pitch, -0.04, 0.05) * amp

    # Lateral balance: falling right (roll>0) -> foot further out; falling
    # left -> pull foot in under the body (pushes body back to the right).
    abd = ABD_OUT * amp - _clamp(0.5 * roll + 0.06 * wx, -0.22, 0.30)
    abd += dabd * amp
    abd = _clamp(abd, -0.52, 0.20)

    h, k = _ik(x, down)
    return [abd, h, k]

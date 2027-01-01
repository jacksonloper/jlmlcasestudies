"""FR limb controller, round 1: clock-driven trot, foot-space trajectory + IK.

Convention (guessing what strangers would pick):
  period T = 0.5 s (2 Hz), phase = (t/T + offset) % 1
  offsets: FL 0.0, BR 0.0, FR 0.5, BL 0.5  (diagonal pairs)
  phase in [0, SWING) -> swing, else stance. So FL/BR lift first at t=0,
  FR/BL start in stance.
"""
import math

T = 0.5            # gait period (s)
SWING = 0.4        # fraction of cycle in swing (stance = 0.6, overlap for safety)
STRIDE = 0.14      # foot travel during stance (m)
DOWN = 0.45        # nominal hip-to-foot vertical distance (m); 0.50 = straight
LIFT = 0.07        # swing clearance (m)
ABD_OUT = -0.08    # FR: negative abd = foot outward (toward -y)
RAMP = 0.4         # seconds to blend from standing into gait
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
L = 0.25


def _ik(x, down):
    """Foot (x forward, down) relative to hip -> (hip, knee), knee >= 0."""
    r = math.hypot(x, down)
    r = min(max(r, 0.12), 2 * L - 1e-4)
    k = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)      # leg direction, positive = foot backward
    return phi - 0.5 * k, k


def control(t, obs, memory):
    limb = obs.get("limb", "FR")
    off = OFFSETS.get(limb, 0.5)
    amp = min(1.0, t / RAMP)
    phase = (t / T + off) % 1.0

    if phase < SWING:
        s = phase / SWING                       # 0..1 through swing
        x = -0.5 * STRIDE * math.cos(math.pi * s)   # back -> front
        lift = LIFT * math.sin(math.pi * s)
    else:
        s = (phase - SWING) / (1.0 - SWING)     # 0..1 through stance
        x = 0.5 * STRIDE * (1.0 - 2.0 * s)      # front -> back
        lift = 0.0

    x *= amp
    lift *= amp
    down = 0.50 - (0.50 - DOWN) * amp - lift

    # Gentle attitude correction (FR = front, right). Small and clamped in
    # case the sign convention of rpy is not what I assume.
    try:
        roll, pitch, _ = obs["torso_rpy"]
        if abs(roll) > 1.0 or abs(pitch) > 1.0:
            # Badly tipped: just stand, don't thrash.
            h, k = _ik(0.0, DOWN)
            return [ABD_OUT, h, k]
        if lift == 0.0:
            corr = 0.10 * roll + 0.15 * pitch   # right side low / nose low -> extend
            down += max(-0.02, min(0.02, corr))
    except Exception:
        pass

    h, k = _ik(x, down)
    return [ABD_OUT * amp, h, k]

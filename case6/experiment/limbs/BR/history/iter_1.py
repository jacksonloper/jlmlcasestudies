"""BR (back-right) leg controller -- round 1.

Open-loop TROT keyed off the shared clock t.
Convention (my guess at what a sensible stranger picks):
  FREQ = 2.0 Hz, phase p = (FREQ*t + offset) mod 1
  offsets: FL 0.0, BR 0.0 (diagonal pair), FR 0.5, BL 0.5
  p in [0, 0.5)  -> STANCE (foot on ground, sweeping backward)
  p in [0.5, 1)  -> SWING  (foot lifted, returning forward)
So at t=0 FL+BR are on the ground pushing, FR+BL lift first.
"""
import math

L = 0.25            # thigh = shin length
FREQ = 2.0          # Hz, gait cycles per second
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
STRIDE = 0.16       # m, foot travel during stance (speed ~ STRIDE*FREQ*2)
HEIGHT = 0.44       # m, hip-to-foot vertical distance in stance (crouched from 0.50)
LIFT = 0.06         # m, swing foot clearance
X_BIAS = 0.0        # m, fore/aft shift of the foot path centre relative to hip
ABD_OUT = 0.08      # rad, splay feet outward for a wider base
RAMP = 0.5          # s, ramp stride in from zero


def _ik(x, down):
    """Foot (x forward, down) relative to hip -> (hip, knee), knee bent backward (k>0)."""
    r = math.sqrt(x * x + down * down)
    r = min(max(r, 0.05), 2 * L - 1e-4)
    k = 2.0 * math.acos(r / (2 * L))
    m = math.atan2(-x, down)          # angle of hip->foot line (positive = foot back)
    return m - 0.5 * k, k


def control(t, obs, memory):
    limb = obs.get("limb", "BR")
    p = (FREQ * t + OFFSETS.get(limb, 0.0)) % 1.0
    amp = min(1.0, t / RAMP)
    s = STRIDE * amp

    if p < 0.5:                        # stance: foot moves front -> back
        u = p / 0.5
        x = X_BIAS + s * (0.5 - u)
        down = HEIGHT
    else:                              # swing: foot moves back -> front, lifted
        u = (p - 0.5) / 0.5
        x = X_BIAS + s * (-0.5 + 0.5 * (1 - math.cos(math.pi * u)))
        down = HEIGHT - LIFT * amp * math.sin(math.pi * u)

    # If the body is badly tilted, stop striding and just stand (don't thrash).
    rpy = obs.get("torso_rpy", [0.0, 0.0, 0.0])
    if abs(rpy[0]) > 0.9 or abs(rpy[1]) > 0.9:
        x, down = 0.0, HEIGHT

    hip, knee = _ik(x, down)
    side = 1.0 if limb.endswith("L") else -1.0   # right legs splay toward -y
    abd = side * ABD_OUT
    return [abd, hip, knee]

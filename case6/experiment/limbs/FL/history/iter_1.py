"""FL (front-left) leg controller -- round 1.

Trot keyed off the shared clock t:
  phase = (FREQ * t + offset) mod 1, offset 0.0 for FL and BR, 0.5 for FR and BL.
  phase in [0, DUTY)  -> stance (foot on ground, sweeping backward)
  phase in [DUTY, 1)  -> swing  (foot lifted, returning forward)
Foot path is defined in hip-relative foot space and converted by IK.
"""
import math

FREQ = 2.0      # Hz, gait cycles per second
DUTY = 0.55     # fraction of cycle in stance
STRIDE = 0.18   # m, foot travel during stance
HEIGHT = 0.44   # m, hip height above foot in stance (0.50 = straight leg)
LIFT = 0.07     # m, swing foot clearance
X_OFF = 0.0     # m, stance centre ahead (+) of the hip
ABD_OUT = 0.06  # rad, splay outward for a wider base
RAMP = 0.5      # s, blend from standing pose into the gait
K_PITCH = 0.5   # fraction of geometric leveling correction
K_ROLL = 0.5
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
HIP_X = {"FL": 0.3, "FR": 0.3, "BL": -0.3, "BR": -0.3}
HIP_Y = {"FL": 0.15, "BL": 0.15, "FR": -0.15, "BR": -0.15}
L = 0.25


def _ik(x, d):
    """Foot at x (forward) and d (down) from hip -> (hip, knee), knee >= 0."""
    r = math.sqrt(x * x + d * d)
    r = min(max(r, 0.12), 0.499)
    k = 2.0 * math.acos(r / (2.0 * L))
    h = math.atan2(-x, d) - 0.5 * k
    return h, k


def control(t, obs, memory):
    limb = obs.get("limb", "FL")
    phase = (FREQ * t + OFFSETS.get(limb, 0.0)) % 1.0
    ramp = min(1.0, t / RAMP)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)

    if phase < DUTY:
        s = phase / DUTY
        x = X_OFF + STRIDE * (0.5 - s)
        lift = 0.0
    else:
        s = (phase - DUTY) / (1.0 - DUTY)
        x = X_OFF - 0.5 * STRIDE * math.cos(math.pi * s)
        lift = LIFT * math.sin(math.pi * s)

    roll, pitch = obs["torso_rpy"][0], obs["torso_rpy"][1]
    # Level the body: lengthen this leg if its corner is low (stance only).
    corr = 0.0
    if phase < DUTY:
        corr = K_PITCH * HIP_X[limb] * math.sin(pitch) - K_ROLL * HIP_Y[limb] * math.sin(roll)
        corr = min(max(corr, -0.04), 0.04)

    # Badly tipped: stop striding, just hold a crouch.
    if abs(roll) > 1.0 or abs(pitch) > 1.0:
        x, lift, corr = 0.0, 0.0, 0.0

    d = 0.5 + ramp * (HEIGHT - 0.5) - ramp * lift + ramp * corr
    h, k = _ik(ramp * x, d)
    abd = ramp * ABD_OUT * (1.0 if HIP_Y[limb] > 0 else -1.0)
    return [abd, h, k]

"""FL controller, round 3 (phase/tempo unchanged; STRIDE .16->.22; gentle yaw steering via stride length): clock-keyed trot, foot-space trajectory + IK.

Convention (guess at what strangers pick): phase = (F*t + offset) mod 1,
offset 0 for FL & BR, 0.5 for FR & BL. First half of the cycle = SWING
(foot in the air moving forward), second half = STANCE (foot pushes back).
"""
import math

L = 0.25
F = 2.0            # Hz gait frequency
STRIDE = 0.22      # m, foot travel during stance
STAND = 0.46       # m, hip-to-foot distance in stance (slight crouch)
LIFT = 0.06        # m, swing foot clearance
RAMP = 0.6         # s, amplitude ramp-in
OFFSET = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
HIPX = {"FL": 0.3, "FR": 0.3, "BL": -0.3, "BR": -0.3}
HIPY = {"FL": 0.15, "FR": -0.15, "BL": 0.15, "BR": -0.15}


def ik(x, down):
    """Foot (x forward, down) relative to hip -> (hip, knee), knee >= 0."""
    r = math.sqrt(x * x + down * down)
    r = min(max(r, 0.12), 2 * L - 1e-4)
    k = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)
    return phi - 0.5 * k, k


def control(t, obs, memory):
    limb = obs.get("limb", "FL")
    amp = min(1.0, t / RAMP)
    ph = (F * t + OFFSET.get(limb, 0.0)) % 1.0
    # heading hold: yaw<0 means veering right -> left legs shorten stride, right legs lengthen
    try:
        yaw = obs["torso_rpy"][2]
        side = 1.0 if HIPY.get(limb, 0.15) > 0 else -1.0
        steer = 1.0 + max(-0.2, min(0.2, 0.6 * side * yaw))
    except Exception:
        steer = 1.0
    half = 0.5 * STRIDE * amp * steer
    if ph < 0.5:                       # swing: back -> front, lifted
        s = ph / 0.5
        x = -half + 2 * half * (0.5 - 0.5 * math.cos(math.pi * s))
        down = STAND - LIFT * amp * math.sin(math.pi * s)
    else:                              # stance: front -> back at constant speed
        s = (ph - 0.5) / 0.5
        x = half - 2 * half * s
        down = STAND

    # small levelling feedback: lengthen the leg at a corner that has dropped
    try:
        roll, pitch = obs["torso_rpy"][0], obs["torso_rpy"][1]
        # +pitch = nose down -> front hips low; +roll = left side up
        corr = 0.5 * (HIPX[limb] * pitch) - 0.5 * (HIPY[limb] * roll)
        down += max(-0.03, min(0.03, corr))
        abd = max(-0.2, min(0.2, -0.3 * roll))   # keep foot under hip in world
    except Exception:
        abd = 0.0

    h, k = ik(x, down)
    return [abd, h, k]

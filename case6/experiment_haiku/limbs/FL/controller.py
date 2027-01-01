"""FL controller, round 13 (HARDER pole, falls at 0.20; ramp lengthened 2.5 -> 4.0 s by haiku majority; earlier: round 12 ramp 2.5 s): same 2 Hz trot as rounds 6-10 (STAND .46, STRIDE .16, no yaw
steering), but the start is gentle: stride, lift and crouch all ease in over 3 s (smoothstep), as all
four haiku agreed ("three slow breaths" / "six soft heartbeats"). Phase convention unchanged:
phase = (F*t + offset) mod 1, offset 0 for FL & BR, 0.5 for FR & BL; first half = SWING, second = STANCE.
"""
import math

L = 0.25
F = 2.0            # Hz gait frequency
STRIDE = 0.16      # m, foot travel during stance
STAND = 0.46       # m, hip-to-foot distance in stance (slight crouch)
LIFT = 0.06        # m, swing foot clearance
RAMP = 4.0         # s, smooth ramp-in of stride, lift and crouch
STAND0 = 0.495     # m, leg length at t = 0 (nearly straight, as the creature starts)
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
    u = min(1.0, max(0.0, t / RAMP))
    amp = u * u * (3.0 - 2.0 * u)      # smoothstep: zero slope at both ends
    stand = STAND0 + (STAND - STAND0) * amp
    ph = (F * t + OFFSET.get(limb, 0.0)) % 1.0
    half = 0.5 * STRIDE * amp
    if ph < 0.5:                       # swing: back -> front, lifted
        s = ph / 0.5
        x = -half + 2 * half * (0.5 - 0.5 * math.cos(math.pi * s))
        down = stand - LIFT * amp * math.sin(math.pi * s)
    else:                              # stance: front -> back at constant speed
        s = (ph - 0.5) / 0.5
        x = half - 2 * half * s
        down = stand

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

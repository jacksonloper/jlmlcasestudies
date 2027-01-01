"""FL controller, round 20: STRIDE .09 -> .10, LIFT .05 -> .04 (FR+BL haiku: one grain more, low). Before:
round 19: STRIDE .08 -> .09, LIFT .06 -> .05 (haiku consensus "one grain more"); otherwise round 15.
Round 15 text: FL controller, round 15 (ball chase gains zeroed by haiku consensus; otherwise round 14)
Round 14 text: FL controller, round 14 (BALL IN A DISH): same 2 Hz trot and phase as always, but STRIDE halved
(.16 -> .08, haiku consensus "same heartbeat, but half the stride"), 4 s smoothstep ramp kept, plus a gentle
"chase the ball" term: the leg lengthens when the ball sits at / rolls toward this corner (tilts the dish
to damp the ball). Phase: phase = (F*t + offset) mod 1, offset 0 for FL & BR, 0.5 for FR & BL;
first half = SWING, second = STANCE.
"""
import math

L = 0.25
F = 2.0            # Hz gait frequency
STRIDE = 0.10      # m, foot travel during stance
STAND = 0.46       # m, hip-to-foot distance in stance (slight crouch)
LIFT = 0.04        # m, swing foot clearance
RAMP = 4.0         # s, smooth ramp-in of stride, lift and crouch
STAND0 = 0.495     # m, leg length at t = 0 (nearly straight, as the creature starts)
KV_F, KP_F = 0.0, 0.0   # round 15: ball chase OFF (it shook the dish)  #  # m per m/s, m per m: ball forward -> front legs longer
KV_L, KP_L = 0.0, 0.0   #  # ball left -> left legs longer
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
        corr = max(-0.03, min(0.03, corr))
        # ball damping: raise the corner the ball is at / is rolling toward
        try:
            bp, bv = obs["ball_pos"], obs["ball_vel"]
            if not obs.get("ball_lost", False):
                sx = 1.0 if HIPX[limb] > 0 else -1.0
                sy = 1.0 if HIPY[limb] > 0 else -1.0
                raw = sx * (KV_F * bv[0] + KP_F * bp[0]) + sy * (KV_L * bv[1] + KP_L * bp[1])
                f = memory.get("bf", 0.0)
                f += 0.4 * (raw - f)          # light low-pass against step noise
                memory["bf"] = f
                corr += max(-0.02, min(0.02, f))
        except Exception:
            pass
        down += corr
        abd = max(-0.2, min(0.2, -0.3 * roll))   # keep foot under hip in world
    except Exception:
        abd = 0.0

    h, k = ik(x, down)
    return [abd, h, k]

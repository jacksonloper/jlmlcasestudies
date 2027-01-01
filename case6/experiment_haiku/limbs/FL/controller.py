"""FL controller, round 30 (HILL, last): round 27 (best, 6.934) with STRIDE .145 -> .155, LIFT .11 -> .115, RAMP 1.5 (haiku: four wingbeats, one grain longer, half a grain more lift).
Round 29 text: FL controller, round 29 (HILL): round 27 (best, 6.934; 2 Hz, stride .145, lift .11) with RAMP 1.5 -> 1.25 only.
Round 28 (2.5 Hz, stride .125) broke the trot: +2.05. Round 27 text: FL controller, round 27 (HILL): round 25 (best, 6.745) with STRIDE .14 -> .145, LIFT .10 -> .11 (RAMP back to 1.5).
Round 26 text: FL controller, round 26 (HILL): round 25 (best, 6.745) with RAMP 1.5 -> 1.0 only.
Round 25 text: FL controller, round 25 (HILL): exactly round 22 (best, 6.334) except RAMP 2.0 -> 1.5.
Round 22 text: FL controller, round 22 (HILL): STRIDE .13 -> .14, LIFT .08 -> .10, RAMP 3 -> 2, levelling gain x2 (clip .03 -> .05).
Round 21 text: FL controller, round 21 (HILL, no ball): STRIDE .10 -> .13, LIFT .04 -> .08, RAMP 4 -> 3, ball code removed,
mild heading hold by differential stride (left legs stride longer when yawed/drifted left). Same 2 Hz / phase.
Round 20: STRIDE .09 -> .10, LIFT .05 -> .04 (FR+BL haiku: one grain more, low). Before:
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
STRIDE = 0.155     # m, foot travel during stance
STAND = 0.46       # m, hip-to-foot distance in stance (slight crouch)
LIFT = 0.115       # m, swing foot clearance
RAMP = 1.5         # s, smooth ramp-in of stride, lift and crouch
STAND0 = 0.495     # m, leg length at t = 0 (nearly straight, as the creature starts)
K_YAW, K_Y, STEER_MAX = 0.4, 0.15, 0.2   # heading hold: stride scale = 1 +- clip(K_YAW*yaw + K_Y*y)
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
    steer = 0.0
    try:
        steer = K_YAW * obs["torso_rpy"][2] + K_Y * obs["torso_pos"][1]
        steer = max(-STEER_MAX, min(STEER_MAX, steer))
        if HIPY[limb] < 0:
            steer = -steer             # yawed left -> left legs longer, right legs shorter
    except Exception:
        steer = 0.0
    half = 0.5 * STRIDE * amp * (1.0 + steer)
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
        corr = 0.5 * (HIPX[limb] * (pitch + 0.10 * amp)) - 1.0 * (HIPY[limb] * roll)
        corr = max(-0.05, min(0.05, corr))
        down += corr
        abd = max(-0.2, min(0.2, -0.3 * roll))   # keep foot under hip in world
    except Exception:
        abd = 0.0

    h, k = ik(x, down)
    return [abd, h, k]

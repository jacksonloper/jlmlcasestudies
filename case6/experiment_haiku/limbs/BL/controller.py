"""BL (back-left) limb controller -- round 24 (hill; score = x after 10 s).
Round 24 vs round 23 (history/iter_23.py): ABD_OUT 0.06 -> 0.09 (wider base), and roll levelling: stance/swing
leg length changed by K_ROLL*roll (low-passed, clamped +-0.025 m) so the left leg shortens when the torso
tips right (roll < 0). STEP, LIFT, RAMP, clock, steering identical.
Round 23 vs round 22 (history/iter_22.py): STEP 0.21 -> 0.24, RAMP 2.0 -> 1.5; rest identical.
Round 22 vs round 21 (history/iter_21.py): STEP 0.17 -> 0.21, LIFT 0.09 -> 0.10, RAMP 3.0 -> 2.0; rest identical.

Clock trot, period 0.5 s, BL stance in phase [0,0.5), smoothstep ramp, 3.0 s crouch.
Round 21 vs round 20 (history/iter_20.py): LIFT 0.045 -> 0.09 (clear 5 cm crags), STEP 0.13 -> 0.17,
RAMP 4.0 -> 3.0, and heading feedback: stride scaled by (1 + K*(yaw + KY*y)) so the left side strides
longer when the torso has turned / drifted left (low-passed, clamped).
"""
import math

PERIOD = 0.5        # s  (2 Hz)
STANCE_DOWN = 0.445 # m, hip-to-foot vertical distance in stance (start is 0.50)
STEP = 0.24         # m, foot travel during stance
LIFT = 0.10         # m, swing foot clearance
RAMP = 1.5          # s, amplitude ramp-in (smoothstep)
CROUCH_T = 3.0      # s, crouch ease-in
X_BIAS = -0.02      # m, back feet slightly behind the hip
ABD_OUT = 0.09      # rad, splay left foot outward (+y) for a wider base
L = 0.25
K_YAW = 1.0         # stride gain per rad of heading error (left limb: + sign)
K_Y = 0.3           # rad of desired right turn per m of leftward drift
K_ROLL = 0.10        # m of leg length per rad of roll (left limb: + sign)
ROLL_MAX = 0.025     # m
STEER_MAX = 0.35    # max fractional stride change


def _ik(x, down):
    """Foot at (x forward, down) relative to hip -> (hip, knee), knee >= 0."""
    r = math.hypot(x, down)
    r = min(max(r, 0.12), 0.495)
    knee = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)          # leg-line angle, positive = foot back
    return phi - 0.5 * knee, knee


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def control(t, obs, memory):
    amp = _smooth(t / RAMP)
    down0 = 0.50 + (STANCE_DOWN - 0.50) * _smooth(t / CROUCH_T)
    phase = (t / PERIOD) % 1.0

    # heading feedback: yaw > 0 = turned left, y > 0 = drifted left -> left limb strides longer
    try:
        err = float(obs["torso_rpy"][2]) + K_Y * float(obs["torso_pos"][1])
    except Exception:
        err = 0.0
    raw = max(-STEER_MAX, min(STEER_MAX, K_YAW * err))
    st = memory.get("steer", 0.0)
    st += 0.1 * (raw - st)               # ~0.2 s low-pass
    memory["steer"] = st
    amp = amp * (1.0 + st)

    # roll levelling: roll < 0 = tipped right -> shorten the left leg
    try:
        rr = max(-ROLL_MAX, min(ROLL_MAX, K_ROLL * float(obs["torso_rpy"][0])))
    except Exception:
        rr = 0.0
    rl = memory.get("rl", 0.0)
    rl += 0.1 * (rr - rl)
    memory["rl"] = rl
    down0 = down0 + _smooth(t / CROUCH_T) * rl

    if phase < 0.5:                      # stance: foot sweeps front -> back
        s = phase / 0.5
        x = X_BIAS + amp * STEP * (0.5 - s)
        down = down0
    else:                                # swing: foot lifts and returns to the front
        s = (phase - 0.5) / 0.5
        c = 0.5 - 0.5 * math.cos(math.pi * s)   # smooth 0 -> 1
        x = X_BIAS + amp * STEP * (c - 0.5)
        down = down0 - amp * LIFT * math.sin(math.pi * s)

    hip, knee = _ik(x, down)

    abd = ABD_OUT
    return [abd, hip, knee]

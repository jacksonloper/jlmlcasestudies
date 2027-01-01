"""FR (front-right) limb controller -- round 3.

Trot keyed off the shared clock t: period 0.5 s. Convention agreed via round-1 haiku (FL, BL):
FL+BR LIFT (swing) in the first half of each 0.5 s, FR+BL press (stance) then; swapped in second half.
So FR+BL are at phase 0 (stance first), FL+BR at phase 0.5.
Phase 0.0-0.5 of a leg's own cycle = stance (foot sweeps backward on the ground),
0.5-1.0 = swing (foot lifted, returns forward).
"""
import math

L = 0.25
PERIOD = 0.5          # s, full gait cycle
OFFSET = {"FL": 0.5, "BR": 0.5, "FR": 0.0, "BL": 0.0}
STANCE_DOWN = 0.46    # hip-to-foot vertical distance in stance (crouched from 0.50)
STRIDE = 0.24         # m, foot travel during stance
LIFT = 0.10           # m, swing clearance
X_BIAS = 0.0          # m, fore/aft centre of the foot path relative to the hip
ABD = -0.06           # slight outward splay (right leg: outward = -y = negative)
RAMP = 0.4            # s, blend from standing into the gait
K_YAW = 0.6           # stride gain on heading error (right leg: longer stride turns body left)
YAW_CLIP = 0.25       # max fractional stride change from steering


def ik(x, down):
    """Foot (x forward, down) relative to hip -> (hip, knee), knee bent with k > 0."""
    r = math.sqrt(x * x + down * down)
    r = min(max(r, 0.12), 2 * L - 1e-4)
    k = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)
    return phi - 0.5 * k, k


def control(t, obs, memory):
    limb = obs.get("limb", "FR")
    ph = (t / PERIOD + OFFSET.get(limb, 0.0)) % 1.0
    amp = min(1.0, t / RAMP)

    # Heading hold: yaw < 0 means we veer right -> right-side legs push longer, left-side shorter.
    yaw = obs["torso_rpy"][2]
    side = -1.0 if limb in ("FR", "BR") else 1.0
    steer = max(-YAW_CLIP, min(YAW_CLIP, K_YAW * yaw * side))
    stride = STRIDE * (1.0 + steer)

    if ph < 0.5:                      # stance: sweep front -> back
        s = ph / 0.5
        x = X_BIAS + stride * (0.5 - s)
        down = STANCE_DOWN
    else:                             # swing: back -> front, lifted
        s = (ph - 0.5) / 0.5
        x = X_BIAS + stride * (-0.5 * math.cos(math.pi * s))
        down = STANCE_DOWN - LIFT * math.sin(math.pi * s)

    x *= amp
    down = 0.5 - 1e-3 + amp * (down - (0.5 - 1e-3))

    # If the body is badly tilted, stop striding and just stand crouched.
    roll, pitch = obs["torso_rpy"][0], obs["torso_rpy"][1]
    if abs(roll) > 0.7 or abs(pitch) > 0.7:
        x, down = 0.0, STANCE_DOWN

    h, k = ik(x, down)
    return [ABD * amp, h, k]

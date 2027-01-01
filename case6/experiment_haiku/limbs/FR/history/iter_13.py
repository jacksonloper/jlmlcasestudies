"""FR (front-right) limb controller -- round 13 (harder pole, falls at 0.20 rad): round-6/10 gait, gentler start: stride ramp 4 s, crouch ramp 2.5 s.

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
STRIDE = 0.21         # m, foot travel during stance
LIFT = 0.10           # m, swing clearance
X_BIAS = 0.0          # m, fore/aft centre of the foot path relative to the hip
ABD = -0.06           # slight outward splay (right leg: outward = -y = negative)
K_YAW = 0.5           # stride gain per rad of heading error (target yaw 0)
YAW_CLIP = 0.10       # max fractional stride change, either way
RAMP_STRIDE = 4.0     # s, smoothstep blend of stride (r11: 3.0, r12: 2.5 max lean 0.21; r13 limit 0.20 -> 4.0, "four slow breaths")
RAMP_CROUCH = 2.5     # s, smoothstep blend of the crouch from standing height (was 1.0; FL "sink like dusk", BL "kneel through three breaths")
LIFT_MIN = 0.2        # fraction of LIFT used while the stride is still ~0


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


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
    amp = smooth(t / RAMP_STRIDE)          # stride amplitude
    camp = smooth(t / RAMP_CROUCH)         # crouch amplitude
    lift = LIFT * (LIFT_MIN + (1.0 - LIFT_MIN) * amp) * camp

    # Gentle heading hold: veering right (yaw < 0) -> right leg strides slightly longer.
    yaw = obs["torso_rpy"][2]
    stride = STRIDE * (1.0 + max(-YAW_CLIP, min(YAW_CLIP, -K_YAW * yaw)))

    if ph < 0.5:                      # stance: sweep front -> back
        s = ph / 0.5
        x = X_BIAS + stride * (0.5 - s)
        down = STANCE_DOWN
    else:                             # swing: back -> front, lifted
        s = (ph - 0.5) / 0.5
        x = X_BIAS + stride * (-0.5 * math.cos(math.pi * s))
        down = STANCE_DOWN - lift * math.sin(math.pi * s)

    x *= amp
    stand = 0.5 - 1e-3
    base = stand + camp * (STANCE_DOWN - stand)
    down = base + (down - STANCE_DOWN)     # swing lift (already ramped) on top of the ramped crouch

    # If the body is badly tilted, stop striding and just stand crouched.
    roll, pitch = obs["torso_rpy"][0], obs["torso_rpy"][1]
    if abs(roll) > 0.7 or abs(pitch) > 0.7:
        x, down = 0.0, STANCE_DOWN

    h, k = ik(x, down)
    return [ABD * camp, h, k]

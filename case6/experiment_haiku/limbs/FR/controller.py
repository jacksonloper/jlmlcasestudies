"""FR (front-right) limb controller -- round 24 (HILL): stride 0.195 KEPT; NEW contact-reach: in stance with the foot not
touching, extend the leg down (up to REACH_MAX) until it finds ground (r23 +6.205: FR foot in the air from 7.6 s, stall and
slide back at x~6.25; haiku FL "same stride, deeper reach", BL "same long stride, right forepaw, find stone").
Round 23 (HILL): STRIDE 0.18 -> 0.195, RAMP_STRIDE 2 -> 1.5,
RAMP_CROUCH 1.5 -> 1.2, LIFT 0.12 kept (r22 +6.334 upright; haiku: "one/two grains more", "same pulse", "heron-high").
Round 22 (HILL): STRIDE 0.165 -> 0.18, LIFT 0.10 -> 0.12,
RAMP_STRIDE 3 -> 2, RAMP_CROUCH 2 -> 1.5 (r21 +4.474 upright; haiku: "wakes sooner", "crane-high paws", same pulse).
Round 21 (HILL, no ball): STRIDE 0.135 -> 0.165, LIFT 0.055 -> 0.10,
RAMP_STRIDE 4 -> 3, RAMP_CROUCH 2.5 -> 2, YAW_CLIP 0.10 -> 0.20 (hill preview veered left, yaw +0.58).
Round 20: round-19 gait (+4.742, ball kept) with STRIDE 0.12 -> 0.135 and LIFT 0.06 -> 0.055.
Round 19 (ball in a dish, open-ended rules): round-15 gait with STRIDE 0.105 -> 0.12 and LIFT 0.07 -> 0.06
(haiku after r18: "each paw one grain more", "a thumb's width longer, same heartbeat", "skimming the low grass").
Round-13 gait at reduced stride, same 0.5 s beat,
4 s stride ramp. Ball-damping term from round 14 switched OFF (K_BALL = 0): pure clock-driven open loop plus yaw hold.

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
STRIDE = 0.195        # m, foot travel during stance (r6-13: 0.21; halved for the dish, agreed in round-13 haiku)
LIFT = 0.12           # m, swing clearance
X_BIAS = 0.0          # m, fore/aft centre of the foot path relative to the hip
ABD = -0.06           # slight outward splay (right leg: outward = -y = negative)
K_YAW = 0.5           # stride gain per rad of heading error (target yaw 0)
YAW_CLIP = 0.20       # max fractional stride change, either way
RAMP_STRIDE = 1.5     # s, smoothstep blend of stride (r11: 3.0, r12: 2.5 max lean 0.21; r13 limit 0.20 -> 4.0, "four slow breaths")
RAMP_CROUCH = 1.2     # s, smoothstep blend of the crouch from standing height (was 1.0; FL "sink like dusk", BL "kneel through three breaths")
K_BALL = 0.0   # r15: OFF (r14 2.0; all four chased the ball at once and lost it at 1.84 s; haiku: "no paw pursue")          # fractional stride change per metre of ball forward offset (speed ~ ball pos => accel ~ ball vel => damping)
BALL_CLIP = 0.15      # max fractional stride change from the ball term
REACH_MAX = 0.035     # m, max extra leg extension when the stance foot finds no ground (0.46 + 0.035 < 0.5 straight leg)
REACH_RATE = 0.35     # m/s, how fast the reach grows (no contact in stance) and relaxes (swing)
REACH_WAIT = 0.12     # fraction of stance to wait before reaching (normal touchdown lag)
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
    ball = obs.get("ball_pos", [0.0, 0.0])
    bterm = 0.0 if obs.get("ball_lost", False) else max(-BALL_CLIP, min(BALL_CLIP, K_BALL * ball[0]))
    stride = STRIDE * (1.0 + max(-YAW_CLIP, min(YAW_CLIP, -K_YAW * yaw)) + bterm)

    if ph < 0.5:                      # stance: sweep front -> back
        s = ph / 0.5
        x = X_BIAS + stride * (0.5 - s)
        down = STANCE_DOWN
    else:                             # swing: back -> front, lifted
        s = (ph - 0.5) / 0.5
        x = X_BIAS + stride * (-0.5 * math.cos(math.pi * s))
        down = STANCE_DOWN - lift * math.sin(math.pi * s)

    # Contact-reach: stance foot not touching -> grow an extra downward extension; hold it while touching; relax in swing.
    reach = memory.get("reach", 0.0)
    dt = 0.02
    if ph < 0.5 and amp > 0.99:
        if (not obs.get("foot_contact", True)) and ph / 0.5 > REACH_WAIT:
            reach = min(REACH_MAX, reach + REACH_RATE * dt)
    else:
        reach = max(0.0, reach - REACH_RATE * dt)
    memory["reach"] = reach
    down += reach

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

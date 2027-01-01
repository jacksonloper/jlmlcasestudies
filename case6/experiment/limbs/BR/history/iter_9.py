"""BR (back-right) leg controller -- round 9.

Round 9: r8 + gravity-aligned leg. The body sits chronically left-low / nose-down (roll ~-0.3, pitch ~+0.2)
and my foot was pointing outward-right in the BODY frame = up and away from the floor in the world
(contact duty 0.14). Now abd = outward offset - 0.8*roll and the foot path is shifted in x by
0.7*down*tan(pitch), so the leg points along world-down and actually reaches the floor. This replaces
the r7 one-sided roll catch (same sign for roll>0, stronger). Nothing else changed.

Round 8: r7 + (a) heading-aware stride: forward part fades with cos(yaw) so I stop marching when the
body points sideways/backward, additive turn term keeps steering (stride factor 0..1.5, never negative);
(b) more ground reach (0.07, faster, quick retract on contact = soft landing), levelling no longer
shortens an airborne stance leg; HEIGHT 0.43 -> 0.42.

Round 7: round-6 (= round-2) controller + stability only: wider stance (abd 0.17), lower lift
(0.045), levelling may extend up to 0.07, and a roll "catch": foot steps outward (-y) when the
body rolls/falls toward my (right) side. No speed increase.

Round 6: REVERT to the round-2 controller (best score, only clean upright run) after rounds 4-5
flipped; only change is slightly firmer, rate-damped yaw steering (gain 0.9, floor 0.5).
(Round 2 text follows.)

Same clock convention as round 1 (results showed FR/BL also run 2 Hz in the expected
anti-phase, so timing is NOT changed):
  p = (2.0*t + offset) mod 1, offsets FL 0, BR 0, FR 0.5, BL 0.5; stance centred on p = 0.25.
Changes: stance duty 0.5 -> 0.62 (overlap, less hopping), wider abd, ground-reach when my
foot is airborne during stance, body-levelling feedback on leg length, yaw steering via
stride, stride fades out when the torso is badly tilted.
"""
import math

L = 0.25
FREQ = 2.0
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
DUTY = 0.62          # fraction of cycle in stance (centred at p = 0.25)
FOOT_SPEED = 0.60    # m/s backward foot speed during stance
HEIGHT = 0.42        # m hip-to-foot in stance (others ran ~0.42-0.44)
LIFT = 0.045
ABD_OUT = 0.17
RAMP = 0.6
HIP_X, HIP_Y = -0.3, -0.15   # BR hip in torso frame
K_LEVEL = 0.5        # leg-length change per metre of corner height error
K_RATE = 0.03        # ... per m/s of corner vertical speed
REACH_MAX = 0.07     # extra extension when foot should be down but is not
DT = 0.02
K_ROLL = 0.8         # abd compensation of body roll (1.0 = leg exactly world-vertical)
K_PITCH = 0.7        # foot x shift compensation of body pitch


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _ik(x, down):
    r = math.sqrt(x * x + down * down)
    r = min(max(r, 0.05), 2 * L - 1e-4)
    k = 2.0 * math.acos(r / (2 * L))
    m = math.atan2(-x, down)
    return m - 0.5 * k, k


def control(t, obs, memory):
    limb = obs.get("limb", "BR")
    rpy = obs.get("torso_rpy", [0.0, 0.0, 0.0])
    w = obs.get("torso_angvel", [0.0, 0.0, 0.0])
    roll, pitch, yaw = rpy[0], rpy[1], rpy[2]
    contact = bool(obs.get("foot_contact", False))

    # phase measured from start of stance
    q = (FREQ * t + OFFSETS.get(limb, 0.0) - 0.25 + 0.5 * DUTY) % 1.0
    amp = min(1.0, t / RAMP)

    tilt = max(abs(roll), abs(pitch))
    calm = _clip(1.0 - (tilt - 0.25) / 0.30, 0.0, 1.0)      # fade stride when tilted
    yawerr = _clip(yaw + 0.10 * w[2], -1.0, 1.0)
    fwd = _clip(1.6 * math.cos(yaw), 0.0, 1.0)              # no forward marching when facing away
    steer = _clip(fwd - 0.9 * yawerr, 0.0, 1.5)             # right leg: shorter stride turns right
    s = FOOT_SPEED * (DUTY / FREQ) * amp * calm * steer     # stride length

    in_stance = q < DUTY
    if in_stance:
        u = q / DUTY
        x = s * (0.5 - u)
        down = HEIGHT
    else:
        u = (q - DUTY) / (1.0 - DUTY)
        x = s * (-0.5 + 0.5 * (1 - math.cos(math.pi * u)))
        down = HEIGHT - LIFT * amp * math.sin(math.pi * u)

    # reach for the ground if I should be supporting but am not touching
    reach = memory.get("reach", 0.0)
    if in_stance and not contact and t > 0.3:
        reach += 0.50 * DT
    elif in_stance:
        reach -= 0.30 * DT          # touching: yield a little (soft landing, no kick)
    else:
        reach -= 0.15 * DT
    reach = _clip(reach, 0.0, REACH_MAX)
    memory["reach"] = reach

    # levelling: my corner height relative to torso centre (+ = my corner is high)
    dz = -HIP_X * math.sin(pitch) + HIP_Y * math.sin(roll)
    dzdot = -HIP_X * w[1] + HIP_Y * w[0]
    level = _clip(-K_LEVEL * dz - K_RATE * dzdot, -0.05, 0.07)
    if in_stance:
        if not contact:
            level = max(level, 0.0)   # never shorten a stance leg that is not touching
        down += level + reach
    else:
        down += 0.5 * level
    down = _clip(down, 0.30, 0.49)

    fallen = abs(roll) > 1.0 or abs(pitch) > 1.0
    if fallen:
        x, down = 0.0, HEIGHT
    else:
        # keep the leg along world-vertical: nose-down (pitch>0) -> foot forward in body frame
        x += _clip(K_PITCH * down * math.tan(pitch), -0.08, 0.10)

    hip, knee = _ik(x, down)
    side = 1.0 if limb.endswith("L") else -1.0
    abd = side * ABD_OUT
    if not fallen:
        # world-vertical leg in roll: left-low (roll<0) -> foot toward +y; right-low -> further out (catch)
        abd -= K_ROLL * (roll + 0.08 * w[0])
    abd = _clip(abd, -0.50, 0.28)
    return [abd, hip, knee]

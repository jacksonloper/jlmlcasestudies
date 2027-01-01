"""BR (back-right) leg controller -- round 5.

Round 5: round 4 went straighter and faster but flipped at ~4.5 s (everyone over-steered).
Calmer steering (no reverse stride, no integral, smaller sweep), stance foot speed matched to
the measured forward speed (less braking when my foot lands), stronger shortening when my corner
is high.

Round 4: yaw steering may reverse my stride (pivot) when heading error is large, yaw integral,
more yaw-rate damping, slightly larger abd sweep. Rest as round 3.

Round 3: stronger yaw steering (stride + yaw-rate term + lateral abd sweep in stance),
faster/larger ground reach, no leg-shortening while my stance foot is airborne, speed 0.70.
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
V_MAX = 0.95
FOOT_SPEED = 0.70    # m/s backward foot speed during stance
HEIGHT = 0.43        # m hip-to-foot in stance (others ran ~0.42-0.44)
LIFT = 0.055
ABD_OUT = 0.14
RAMP = 0.6
HIP_X, HIP_Y = -0.3, -0.15   # BR hip in torso frame
K_LEVEL = 0.5        # leg-length change per metre of corner height error
K_RATE = 0.03        # ... per m/s of corner vertical speed
REACH_MAX = 0.07     # extra extension when foot should be down but is not
DT = 0.02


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
    # slow integral of yaw (yaw drifted left in every round so far)
    yawerr = _clip(yaw + 0.15 * w[2], -1.0, 1.0)
    # right leg: shorter stride turns right; NEGATIVE stride (walk backward on my side) when the
    # heading error is large = pivot back toward +x instead of walking sideways
    steer = _clip(1.0 - 1.0 * yawerr, 0.25, 1.3)
    # match stance foot speed to the measured forward speed (low-pass), bounded
    tv = obs.get("torso_vel", [0.0, 0.0, 0.0])
    vf = tv[0] * math.cos(yaw) + tv[1] * math.sin(yaw)
    vlp = memory.get("vlp", FOOT_SPEED)
    vlp += 0.1 * (vf - vlp)
    memory["vlp"] = vlp
    speed = _clip(0.95 * vlp, FOOT_SPEED, V_MAX)
    s = speed * (DUTY / FREQ) * amp * calm * steer     # stride length
    s = _clip(s, -0.30, 0.30)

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
        reach += 0.60 * DT
    else:
        reach -= 0.20 * DT
    reach = _clip(reach, 0.0, REACH_MAX)
    memory["reach"] = reach

    # levelling: my corner height relative to torso centre (+ = my corner is high)
    dz = -HIP_X * math.sin(pitch) + HIP_Y * math.sin(roll)
    dzdot = -HIP_X * w[1] + HIP_Y * w[0]
    level = _clip(-K_LEVEL * dz - K_RATE * dzdot, -0.08, 0.05)
    if in_stance:
        if not contact:
            level = max(level, 0.0)      # never shorten a stance leg that is not yet loaded
        down += level + reach
    else:
        down += 0.5 * level
    down = _clip(down, 0.30, 0.485)

    if abs(roll) > 1.0 or abs(pitch) > 1.0:
        x, down = 0.0, HEIGHT

    hip, knee = _ik(x, down)
    side = 1.0 if limb.endswith("L") else -1.0
    abd = side * ABD_OUT
    if in_stance:
        # lateral sweep: rear foot moving toward -y (abd decreasing) pushes the rear left => yaw right
        sweep = _clip(0.20 * yawerr, -0.08, 0.08) * amp * calm
        abd += sweep * (1.0 - 2.0 * (q / DUTY))
    abd = _clip(abd, -0.45, 0.45)
    return [abd, hip, knee]

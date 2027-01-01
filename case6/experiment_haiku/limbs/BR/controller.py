"""BR (back-right) limb controller -- round 24 (fourth HILL round).
Round 23: +6.205 m (best is round 22, +6.334): ~1.0 m/s to x=6.24 at 9 s, then reared on a crag
(pitch -0.24, roll -0.33, FR foot in the air from 7.5 s) and slid back.
Changes from round 23 (board: "same stride", "same pulse", "paws wide as roots", FR reaches down):
stride/beat/lift kept; ABD -0.08 -> -0.10; new tilt levelling of the stance leg length
(nose-up beyond the slope -> extend; right side high -> shorten), with deadbands.

Trot keyed off the shared clock t:
  phase = (t * FREQ + OFFSET) mod 1, OFFSET = 0.0 for FL and BR, 0.5 for FR and BL.
  phase in [0, 0.5)  -> SWING  (foot lifted, moves forward)
  phase in [0.5, 1)  -> STANCE (foot on floor, pushes backward)
Foot trajectory is specified in the hip frame and converted with inverse kinematics.
"""
import math

FREQ = 2.0        # gait cycles per second
STRIDE = 0.16     # m, stance travel (0.08: +4.335 in; 0.10: +4.742 in, peak 0.081; 0.16 lost the ball at 4.08 s in preview)
HEIGHT = 0.46     # m, hip-to-foot distance in stance (0.50 = straight leg)
LIFT = 0.11       # m, foot clearance in swing (0.06 through round 19)
ABD = -0.10       # rad, right foot slightly outward (-y) for a wider base
RAMP = 1.2        # s, fade stride and lift in from standing (2.5: peak lean 0.21; 3.0: 0.24; limit is now 0.20)
SINK = 1.0        # s, ease from straight leg (0.50) down to HEIGHT
STAND = 0.50      # m, leg length at t=0
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
L = 0.25
YAW_GAIN = 0.6    # stride scale per rad of yaw, clamped to +-10% (yaw<0 = veering right -> push a bit more)
SLOPE_PITCH = -0.09  # rad, torso pitch when parallel to the hill
PITCH_DB, ROLL_DB = 0.07, 0.15   # deadbands (normal trot stays inside)
TILT_GAIN = 0.20  # m of leg length per rad of tilt beyond the deadband
TILT_MAX = 0.03   # m
MAX_EXT = 0.045   # m, extra leg extension in stance when the foot finds no floor


def _ik(x, down):
    """Foot at (x forward, down below hip) -> (hip, knee), knee bending forward (knee > 0)."""
    d = math.sqrt(x * x + down * down)
    d = min(max(d, 0.05), 2 * L - 1e-4)
    knee = 2.0 * math.acos(d / (2 * L))
    hip = -math.asin(max(-1.0, min(1.0, x / d))) - knee / 2.0
    return hip, knee


def _db(v, db):
    return v - db if v > db else (v + db if v < -db else 0.0)


def _tilt(obs, t):
    """Stance leg-length correction for a BACK-RIGHT leg. Nose up is negative pitch; roll < 0 = right side high."""
    if t < 2.0:
        return 0.0
    try:
        roll = float(obs["torso_rpy"][0])
        pitch = float(obs["torso_rpy"][1])
    except Exception:
        return 0.0
    c = TILT_GAIN * (-_db(pitch - SLOPE_PITCH, PITCH_DB)) + TILT_GAIN * _db(roll, ROLL_DB)
    return max(-TILT_MAX, min(TILT_MAX, c))


def control(t, obs, memory):
    limb = obs.get("limb", "BR")
    phase = (t * FREQ + OFFSETS.get(limb, 0.0)) % 1.0
    amp = min(1.0, t / RAMP)
    u = min(1.0, max(0.0, t / SINK))
    height = STAND + (HEIGHT - STAND) * 0.5 * (1.0 - math.cos(math.pi * u))
    try:
        yaw = float(obs["torso_rpy"][2])
    except Exception:
        yaw = 0.0
    amp *= max(0.75, min(1.25, 1.0 - YAW_GAIN * yaw))
    if phase < 0.5:                       # swing: back -> front, lifted
        s = phase / 0.5
        x = STRIDE * (-0.5 + 0.5 * (1 - math.cos(math.pi * s)))
        down = height - amp * LIFT * math.sin(math.pi * s)
    else:                                 # stance: front -> back at constant speed
        s = (phase - 0.5) / 0.5
        x = STRIDE * (0.5 - s)
        # reach for the floor: in round 1 my foot touched only 27% of the time
        ext = memory.get("ext", 0.0)
        if obs.get("foot_contact", False):
            ext = max(0.0, ext - 0.001)
        else:
            ext = min(MAX_EXT, ext + 0.004)
        memory["ext"] = ext
        down = height + ext + _tilt(obs, t)
    hip, knee = _ik(amp * x, down)
    return [ABD, hip, knee]

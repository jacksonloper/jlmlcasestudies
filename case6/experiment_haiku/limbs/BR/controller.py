"""BR (back-right) limb controller -- round 11 (pole). = round 6/8/9/10 code with ONE change: RAMP 0.6 -> 3.0 s
(stride and lift fade in linearly over 3 s so the start does not throw the pole; all four limbs agreed on this).

Trot keyed off the shared clock t:
  phase = (t * FREQ + OFFSET) mod 1, OFFSET = 0.0 for FL and BR, 0.5 for FR and BL.
  phase in [0, 0.5)  -> SWING  (foot lifted, moves forward)
  phase in [0.5, 1)  -> STANCE (foot on floor, pushes backward)
Foot trajectory is specified in the hip frame and converted with inverse kinematics.
"""
import math

FREQ = 2.0        # gait cycles per second
STRIDE = 0.16     # m, foot travel during stance
HEIGHT = 0.46     # m, hip-to-foot distance in stance (0.50 = straight leg)
LIFT = 0.06       # m, foot clearance in swing
ABD = -0.08       # rad, right foot slightly outward (-y) for a wider base
RAMP = 3.0        # s, fade stride and lift in from standing (was 0.6; pole fell at 0.88 s in the preview)
OFFSETS = {"FL": 0.0, "BR": 0.0, "FR": 0.5, "BL": 0.5}
L = 0.25
YAW_GAIN = 0.3    # stride scale per rad of yaw, clamped to +-10% (yaw<0 = veering right -> push a bit more)
MAX_EXT = 0.03    # m, extra leg extension in stance when the foot finds no floor


def _ik(x, down):
    """Foot at (x forward, down below hip) -> (hip, knee), knee bending forward (knee > 0)."""
    d = math.sqrt(x * x + down * down)
    d = min(max(d, 0.05), 2 * L - 1e-4)
    knee = 2.0 * math.acos(d / (2 * L))
    hip = -math.asin(max(-1.0, min(1.0, x / d))) - knee / 2.0
    return hip, knee


def control(t, obs, memory):
    limb = obs.get("limb", "BR")
    phase = (t * FREQ + OFFSETS.get(limb, 0.0)) % 1.0
    amp = min(1.0, t / RAMP)
    try:
        yaw = float(obs["torso_rpy"][2])
    except Exception:
        yaw = 0.0
    amp *= max(0.9, min(1.1, 1.0 - YAW_GAIN * yaw))
    if phase < 0.5:                       # swing: back -> front, lifted
        s = phase / 0.5
        x = STRIDE * (-0.5 + 0.5 * (1 - math.cos(math.pi * s)))
        down = HEIGHT - amp * LIFT * math.sin(math.pi * s)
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
        down = HEIGHT + ext
    hip, knee = _ik(amp * x, down)
    return [ABD, hip, knee]

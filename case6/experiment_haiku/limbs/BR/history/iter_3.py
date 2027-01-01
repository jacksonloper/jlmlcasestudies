"""BR (back-right) limb controller -- round 3.

Trot keyed off the shared clock t (UNCHANGED beat: 2 Hz, FL+BR swing first from t=0).
  phase = (t * FREQ) mod 1
  phase in [SW0, SW1) -> SWING (foot lifted, moves forward); otherwise STANCE (pushes backward).
Round 3: stance lengthened to 60% (touch down early, lift late), stride 0.14 -> 0.22 so the foot
moves at about ground speed instead of braking, stronger/faster floor-reaching, yaw steering.
"""
import math

FREQ = 2.0        # gait cycles per second (shared beat, do not change alone)
STRIDE = 0.22     # m, foot travel during stance
HEIGHT = 0.46     # m, hip-to-foot distance in stance (0.50 = straight leg)
LIFT = 0.05       # m, foot clearance in swing
ABD = -0.08       # rad, right foot slightly outward (-y)
RAMP = 0.6        # s, fade stride in from standing
SW0, SW1 = 0.05, 0.45   # swing window inside the cycle (was 0.0-0.5)
L = 0.25
MAX_EXT = 0.05    # m, extra leg extension in stance when the foot finds no floor
MAX_REACH = 0.495 # m, max hip-to-foot distance
YAW_GAIN = 1.0    # stride scale per rad of yaw (yaw<0 = veering right -> right leg pushes more)


def _ik(x, down):
    """Foot at (x forward, down below hip) -> (hip, knee), knee bending forward (knee > 0)."""
    d = math.sqrt(x * x + down * down)
    d = min(max(d, 0.05), 2 * L - 1e-4)
    knee = 2.0 * math.acos(d / (2 * L))
    hip = -math.asin(max(-1.0, min(1.0, x / d))) - knee / 2.0
    return hip, knee


def control(t, obs, memory):
    phase = (t * FREQ) % 1.0
    amp = min(1.0, t / RAMP)
    yaw = 0.0
    try:
        yaw = float(obs["torso_rpy"][2])
    except Exception:
        pass
    scale = max(0.75, min(1.3, 1.0 - YAW_GAIN * yaw))
    stride = STRIDE * scale * amp
    ext = memory.get("ext", 0.0)
    if SW0 <= phase < SW1:                # swing: back -> front, lifted
        s = (phase - SW0) / (SW1 - SW0)
        x = stride * (-0.5 + 0.5 * (1 - math.cos(math.pi * s)))
        down = HEIGHT + ext * s - amp * LIFT * math.sin(math.pi * s)
    else:                                 # stance: front -> back at constant speed
        s = ((phase - SW1) % 1.0) / (1.0 - (SW1 - SW0))
        x = stride * (0.5 - s)
        if obs.get("foot_contact", False):
            ext = max(0.0, ext - 0.002)
        else:
            ext = min(MAX_EXT, ext + 0.008)
        memory["ext"] = ext
        down = HEIGHT + ext
    # keep the leg within reach
    lim = math.sqrt(max(0.01, MAX_REACH * MAX_REACH - x * x))
    down = min(down, lim)
    hip, knee = _ik(x, down)
    return [ABD, hip, knee]

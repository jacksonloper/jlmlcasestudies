"""BL (back-left) limb controller -- round 3 (same clock+phase; step 0.21, mild yaw steering via stride length).

Clock-keyed trot.  Convention (guessing what strangers would pick):
  * gait frequency 2 Hz (period 0.5 s), phase = (t / 0.5) % 1, straight off the shared clock
  * diagonal pairs: FL+BR swing in the first half of each cycle, FR+BL swing in the second half
  * so BL: STANCE for phase in [0, 0.5), SWING for phase in [0.5, 1)
Foot path is planned in the hip frame (x forward, down) and converted with 2-link IK,
knee angle positive (knee points forward, shin slopes back).
"""
import math

PERIOD = 0.5        # s  (2 Hz)
STANCE_DOWN = 0.445 # m, hip-to-foot vertical distance in stance (start is 0.50)
STEP = 0.21         # m, foot travel during stance
LIFT = 0.06         # m, swing foot clearance
RAMP = 0.6          # s, amplitude ramp-in
X_BIAS = -0.02      # m, back feet slightly behind the hip
YAW_GAIN = 0.4     # stride scale per rad of yaw (left leg shortens when yawed right)
YAW_CLIP = 0.15
ABD_OUT = 0.06      # rad, splay left foot outward (+y) for a wider base
L = 0.25


def _ik(x, down):
    """Foot at (x forward, down) relative to hip -> (hip, knee), knee >= 0."""
    r = math.hypot(x, down)
    r = min(max(r, 0.12), 0.495)
    knee = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)          # leg-line angle, positive = foot back
    return phi - 0.5 * knee, knee


def control(t, obs, memory):
    amp = min(1.0, t / RAMP)
    try:
        yaw = float(obs['torso_rpy'][2])
    except Exception:
        yaw = 0.0
    # yaw < 0 (veering right): left side takes shorter strides to turn back left
    amp *= 1.0 + max(-YAW_CLIP, min(YAW_CLIP, YAW_GAIN * yaw))
    down0 = 0.50 + (STANCE_DOWN - 0.50) * min(1.0, t / 0.3)
    phase = (t / PERIOD) % 1.0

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

    # mild roll stabilisation: if torso rolls (left side down = negative roll? unknown sign
    # convention in practice), keep gain tiny so a wrong sign is harmless.
    abd = ABD_OUT
    return [abd, hip, knee]

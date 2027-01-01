"""BL (back-left) limb controller -- round 20 (ball in a dish; open-ended, only the best round counts).

Clock trot, period 0.5 s, BL stance in phase [0,0.5), 4.0 s smoothstep ramp, 3.0 s crouch, NO ball feedback.
Round 19 (STEP 0.11) gave the best score so far, +4.742 m (history/iter_19.py). Round 20: STEP 0.11 -> 0.13
and LIFT 0.06 -> 0.045, as the board after round 19 said ("one more grain", "paws low in the grass").
"""
import math

PERIOD = 0.5        # s  (2 Hz)
STANCE_DOWN = 0.445 # m, hip-to-foot vertical distance in stance (start is 0.50)
STEP = 0.13         # m, foot travel during stance
LIFT = 0.045        # m, swing foot clearance
RAMP = 4.0          # s, amplitude ramp-in (smoothstep)
CROUCH_T = 3.0      # s, crouch ease-in
X_BIAS = -0.02      # m, back feet slightly behind the hip
ABD_OUT = 0.06      # rad, splay left foot outward (+y) for a wider base
L = 0.25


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

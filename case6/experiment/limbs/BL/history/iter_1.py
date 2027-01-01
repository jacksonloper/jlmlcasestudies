"""BL (back-left) limb controller -- round 1.

Open-loop trot keyed off the shared clock t.
Convention assumed: period T = 0.5 s, phase = (t / T) mod 1,
FL and BR are in STANCE for phase in [0, 0.5); FR and BL are in stance for [0.5, 1).
So BL = FL shifted by half a cycle (BL swings first, starting at t = 0).
"""
import math

L = 0.25          # thigh = shin length
T = 0.5           # gait period (s)
HEIGHT = 0.43     # hip-to-foot distance in stance (m); 0.50 = fully straight
STEP = 0.18       # stride length (m) -> nominal speed STEP / (T/2) = 0.72 m/s if no slip
LIFT = 0.07       # swing foot clearance (m)
X_OFF = 0.0       # fore/aft offset of the foot path centre relative to the hip
ABD = 0.08        # outward splay (positive = toward +y = outward for a left leg)
RAMP = 1.0        # seconds to ramp stride in from standing
SIDE = 1.0        # +1 for left legs (used by the yaw correction)


def _ik(x, down):
    """Foot (x forward, down) relative to hip -> (hip, knee), knee >= 0 (knee points forward)."""
    r = math.hypot(x, down)
    r = min(max(r, 0.12), 2 * L - 0.005)
    knee = 2.0 * math.acos(r / (2 * L))
    phi = math.atan2(-x, down)
    hip = phi - knee / 2.0
    return hip, knee


def control(t, obs, memory):
    amp = min(1.0, t / RAMP)
    # crouch smoothly from straight to working height in the first 0.3 s
    c = min(1.0, t / 0.3)
    height = (2 * L - 0.005) * (1 - c) + HEIGHT * c

    # mild heading hold: if yawed left (yaw > 0), left legs stride longer to steer right
    try:
        yaw = float(obs["torso_rpy"][2])
    except Exception:
        yaw = 0.0
    steer = max(-0.3, min(0.3, 0.8 * yaw))
    step = STEP * amp * (1.0 + SIDE * steer)

    phase = (t / T + 0.5) % 1.0      # BL is half a cycle behind FL
    if phase < 0.5:                  # stance: foot sweeps front -> back
        s = phase / 0.5
        x = X_OFF + step * (0.5 - s)
        down = height
    else:                            # swing: foot returns back -> front, lifted
        s = (phase - 0.5) / 0.5
        x = X_OFF + step * (-0.5 * math.cos(math.pi * s))
        down = height - LIFT * amp * math.sin(math.pi * s)

    hip, knee = _ik(x, down)
    return [ABD, hip, knee]

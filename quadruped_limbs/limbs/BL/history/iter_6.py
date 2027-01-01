"""BL (back-left) limb controller -- round 6.
(round 6: r5 flipped over its RIGHT side at t~1.5 after roll -0.15 -> +0.74: left-side roll feedback
 overshot. Back toward the r2 gains: weaker/symmetric levelling, smaller abd reaction, V 0.68)
(round 5: after the r4 roll-over -- calmer: V 0.76->0.72, wider abd, smaller steering authority,
 stronger roll-rate damping, bigger leg extension + low fast swing when falling to my side)
(round 4 adds: lateral abd sweep in stance for yaw steering; reach max 0.045 -> 0.03)
(round 3 adds: pitch-compensated foot x, ground-seeking leg extension in stance, yaw-rate steer)


Open-loop trot keyed off the shared clock t (unchanged timing: T = 0.5 s, BL in phase with FR,
anti-phase with FL/BR -- round-1 contact diagram confirmed all four agree on this), plus:
  * 60% duty (stance window widened symmetrically about the old one) so diagonal pairs overlap
  * per-leg levelling: leg length reacts to how high/low MY hip corner is (roll, pitch)
  * abduction reacts to roll (step outward when falling to my side)
  * stride shrinks when the torso is badly tilted
"""
import math

L = 0.25
T = 0.5           # gait period (s) -- shared convention, do not change alone
DUTY = 0.60       # fraction of cycle in stance
HEIGHT = 0.44     # hip-to-foot distance in stance (others ran ~0.43-0.45 in round 1)
V_STANCE = 0.68   # foot speed rel. hip during stance (m/s) = nominal walking speed
LIFT = 0.055
X_OFF = 0.0
ABD = 0.12
RAMP = 1.5
HIP_X, HIP_Y = -0.30, 0.15   # my hip in the torso frame


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _ik(x, down):
    r = math.hypot(x, down)
    r = _clip(r, 0.15, 2 * L - 0.005)
    knee = 2.0 * math.acos(r / (2 * L))
    hip = math.atan2(-x, down) - knee / 2.0
    return hip, knee


def control(t, obs, memory):
    try:
        roll, pitch, yaw = [float(v) for v in obs["torso_rpy"]]
        wx, wy, wz = [float(v) for v in obs["torso_angvel"]]
        contact = bool(obs.get("foot_contact", True))
    except Exception:
        roll = pitch = yaw = wx = wy = wz = 0.0
        contact = True
    if not all(math.isfinite(v) for v in (roll, pitch, yaw, wx, wy, wz)):
        roll = pitch = yaw = wx = wy = wz = 0.0

    # Fallen / hopeless: hold a neutral crouch.
    if abs(roll) > 1.3 or abs(pitch) > 1.2:
        h, k = _ik(0.0, 0.40)
        return [ABD, h, k]

    amp = _clip(t / RAMP, 0.0, 1.0)
    amp = amp * amp * (3 - 2 * amp)
    c = _clip(t / 0.3, 0.0, 1.0)
    height = (2 * L - 0.005) * (1 - c) + HEIGHT * c

    # tilt -> slow down (keeps stepping in place so the gait can recover)
    tilt = max(abs(roll), abs(pitch))
    amp *= _clip(1.0 - (tilt - 0.15) / 0.35, 0.25, 1.0)

    # heading hold: yawed left (yaw > 0) -> left leg strides longer -> steer right
    steer = _clip(0.7 * yaw + 0.10 * wz, -0.25, 0.25)
    step = V_STANCE * DUTY * T * amp * (1.0 + steer)

    # levelling: how far my hip is above where it would be on a level torso
    # (roll > 0 lifts the left side; pitch > 0 is nose-down, i.e. back up)
    hip_above = HIP_Y * math.sin(roll) - HIP_X * math.sin(pitch)
    hip_rate = HIP_Y * wx - HIP_X * wy
    hip_above = 0.5 * HIP_Y * math.sin(roll) - 0.3 * HIP_X * math.sin(pitch)
    lev = _clip(hip_above + 0.04 * hip_rate, -0.035, 0.045)
    height = _clip(height - lev, 0.36, 0.49)

    # phase: old stance window was [0, 0.5) of this phase; widen symmetrically
    phase = (t / T + 0.5 + (DUTY - 0.5) / 2.0) % 1.0
    if phase < DUTY:
        s = phase / DUTY
        x = X_OFF + step * (0.5 - s)
        sweep = 1.0 - 2.0 * s
        # ground seeking: in stance but foot in the air -> reach down (servo sags / back end rides high)
        reach = memory.get("reach", 0.0)
        if s > 0.1 and t > 0.5:
            reach = reach + 0.005 if not contact else reach - 0.001
        reach = _clip(reach, 0.0, 0.02)
        memory["reach"] = reach
        down = _clip(height + reach, 0.36, 0.49)
    else:
        memory["reach"] = 0.0
        s = (phase - DUTY) / (1.0 - DUTY)
        x = X_OFF - 0.5 * step * math.cos(math.pi * s)
        sweep = -math.cos(math.pi * s)
        lift = LIFT * (0.4 + 0.6 * _clip(t / RAMP, 0.0, 1.0)) * c
        # falling toward my side: keep the swing low so the foot is back on the ground sooner
        lift *= _clip(1.0 + (roll + 0.20) / 0.40, 0.6, 1.0)
        down = height - lift * math.sin(math.pi * s)

    # foot x is in the torso frame; when nose-down (pitch > 0) torso "down" points backward in the
    # world, so shift the foot forward to keep it under the hip in the world frame (and vice versa)
    x += _clip(0.7 * down * math.sin(pitch), -0.06, 0.08)

    hip, knee = _ik(x, down)

    # falling toward my (left) side (roll < 0) -> plant foot further out
    # yaw steering with the rear foot: yawed left (yaw > 0) -> in stance sweep my foot from left to
    # right under the body (abd + -> -), which shoves the rear end left and turns the nose right
    delta = _clip(0.15 * yaw + 0.04 * wz, -0.08, 0.08) * amp
    abd = _clip(ABD - 0.4 * roll - 0.06 * wx, 0.02, 0.32)
    abd = _clip(abd + delta * sweep, -0.10, 0.40)
    return [abd, hip, knee]

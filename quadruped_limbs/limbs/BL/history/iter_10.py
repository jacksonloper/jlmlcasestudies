"""BL (back-left) limb controller -- round 10 (FINAL): bit-exact round-2 behaviour (the 4.195 m run) while |yaw| has
never exceeded 1.0; after that (latched) the round-8 world-frame heading-aware stride takes over.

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
V_STANCE = 0.72   # foot speed rel. hip during stance (m/s) = nominal walking speed
LIFT = 0.055
X_OFF = -0.01
ABD = 0.10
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
        wx, wy, _ = [float(v) for v in obs["torso_angvel"]]
    except Exception:
        roll = pitch = yaw = wx = wy = 0.0
    if not all(math.isfinite(v) for v in (roll, pitch, yaw, wx, wy)):
        roll = pitch = yaw = wx = wy = 0.0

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

    # World-frame goal: my hip should move at V along world +x while the torso yaws back to 0.
    # Desired hip velocity in the torso frame = R(-yaw)*(V,0) + w_des x r_hip; the stance foot moves
    # opposite to it (x via hip/knee, y via abd). For small yaw this is ~ the old stride-length steer;
    # for big yaw the leg side-steps / back-steps toward world +x instead of marching off-course.
    if abs(yaw) > 1.0:
        memory["lost"] = True
    if not memory.get("lost", False):
        # exact round-2 heading hold: yawed left (yaw > 0) -> left leg strides longer -> steer right
        steer = _clip(1.0 * yaw, -0.35, 0.35)
        step = V_STANCE * DUTY * T * amp * (1.0 + steer)
        step_y = 0.0
    else:
        try:
            wz = float(obs["torso_angvel"][2])
            if not math.isfinite(wz):
                wz = 0.0
        except Exception:
            wz = 0.0
        w_des = _clip(-2.0 * yaw - 0.3 * wz, -1.5, 1.5)
        vxb = _clip(V_STANCE * math.cos(yaw) - HIP_Y * w_des, -0.95, 0.95)
        vyb = _clip(-V_STANCE * math.sin(yaw) + HIP_X * w_des, -0.45, 0.45)
        a = 0.25
        vxb = memory["vx"] = memory.get("vx", V_STANCE) + a * (vxb - memory.get("vx", V_STANCE))
        vyb = memory["vy"] = memory.get("vy", 0.0) + a * (vyb - memory.get("vy", 0.0))
        step = vxb * DUTY * T * amp
        step_y = vyb * DUTY * T * amp

    # levelling: how far my hip is above where it would be on a level torso
    # (roll > 0 lifts the left side; pitch > 0 is nose-down, i.e. back up)
    hip_above = HIP_Y * math.sin(roll) - HIP_X * math.sin(pitch)
    hip_rate = HIP_Y * wx - HIP_X * wy
    lev = _clip(0.6 * hip_above + 0.03 * hip_rate, -0.05, 0.05)
    height = _clip(height - lev, 0.36, 0.49)

    # phase: old stance window was [0, 0.5) of this phase; widen symmetrically
    phase = (t / T + 0.5 + (DUTY - 0.5) / 2.0) % 1.0
    if phase < DUTY:
        s = phase / DUTY
        x = X_OFF + step * (0.5 - s)
        yo = step_y * (0.5 - s)
        down = height
    else:
        s = (phase - DUTY) / (1.0 - DUTY)
        x = X_OFF - 0.5 * step * math.cos(math.pi * s)
        yo = -0.5 * step_y * math.cos(math.pi * s)
        lift = LIFT * (0.4 + 0.6 * _clip(t / RAMP, 0.0, 1.0)) * c
        down = height - lift * math.sin(math.pi * s)

    hip, knee = _ik(x, down)

    # falling toward my (left) side (roll < 0) -> plant foot further out
    abd = _clip(ABD - 0.6 * roll - 0.05 * wx, -0.05, 0.45)
    if step_y != 0.0:
        abd = _clip(abd + yo / max(down, 0.3), -0.30, 0.55)
    return [abd, hip, knee]

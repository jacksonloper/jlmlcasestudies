"""FL (front-left) leg controller -- round 9 (round 8 + firmer FL again (extension clip .055, abd gain 1.3,
stance knee load compensation) because iter 8 still sagged left; plus a CENTRED abd stance sweep as yaw actuator
(lateral force at the front has twice the lever arm of differential stride, which has never held yaw)).
--- round 8 text: round 8 (round 7 + firmer FL: iter 7 stayed upright but the body
sagged onto the FL corner (roll -0.3..-0.7) and spun right (yaw -2.5). Latched leg now re-extends to HEIGHT,
extension clip .04 -> .05, abd gain 1.0 -> 1.15, steer clip for yaw<0 widened to -0.6 (FL pushes less).
--- round 7 text:
Base = round-2/6 clock trot (phase = (2.0*t) mod 1, stance = phase in [0, DUTY)); timing unchanged.
Round-7 diagnosis: in every run the body leans onto the FL corner during FL swing, the FL foot lands
EARLY (before the clock says stance) while reaching forward on a stiff leg, and the body vaults over it:
brake on the front-left => yaw +, left side thrown up => roll snaps + at t~1.5 (flips right in iters 5, 6).
Changes (all feedback, inactive when the foot lands on time):
  * early touchdown in late swing -> latch: stop reaching forward/extending, start sweeping back at once
  * stance starts from wherever the foot was commanded (no jump), leveling extension eased in
  * softer push when the FL corner is low (extension clip .055 -> .04, abd gain 1.3 -> 1.0)
  * more swing clearance when the corner is low (+.04 -> +.06); yaw>0 no longer lengthens the forward reach
"""
import math

FREQ = 2.0      # Hz -- DO NOT change alone; FR/BL/BR all ran 2 Hz in round 1
DUTY = 0.58     # fraction of cycle in stance
STRIDE = 0.18   # m
HEIGHT = 0.44   # m, hip above foot in stance
LIFT = 0.085    # m
X_OFF = 0.02    # m, stance centre ahead of hip (props the nose up)
ABD_OUT = 0.07  # rad outward splay
RAMP = 0.5
K_PITCH = 1.0
K_ROLL = 1.0
OFFSET = 0.0
HIP_X = 0.3
HIP_Y = 0.15
L = 0.25


def _clip(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _ik(x, d):
    r = math.sqrt(x * x + d * d)
    r = _clip(r, 0.12, 0.499)
    k = 2.0 * math.acos(r / (2.0 * L))
    h = math.atan2(-x, d) - 0.5 * k
    return h, k


def control(t, obs, memory):
    phase = (FREQ * t + OFFSET) % 1.0
    ramp = min(1.0, t / RAMP)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)

    roll, pitch, yaw = obs["torso_rpy"]
    wx = obs["torso_angvel"][0]
    y = obs["torso_pos"][1]

    wz = obs["torso_angvel"][2]
    wzf = memory.get("wzf", 0.0)
    wzf += 0.12 * (wz - wzf)          # ~0.15 s low-pass
    memory["wzf"] = wzf

    # Steering: yaw>0 (turned left) or y>0 (drifted left) -> left side strides longer.
    steer = _clip(0.5 * yaw + 0.15 * wzf + 0.2 * _clip(y, -1.0, 1.0), -0.6, 0.3)

    # How far (m) the FL corner sits below level: pitch>0 = nose down, roll<0 = left down.
    low = K_PITCH * HIP_X * math.sin(pitch) - K_ROLL * HIP_Y * (math.sin(roll) + _clip(0.08 * wx, -0.2, 0.2))

    # yaw>0 lengthens only the rearward (pushing) end; forward reach never grows (it only brakes).
    x_front = X_OFF + 0.5 * STRIDE * (1.0 + min(steer, 0.0))
    x_rear = X_OFF - 0.5 * STRIDE * (1.0 + steer)
    v_sweep = STRIDE * FREQ / DUTY            # m/s, stance foot speed relative to the hip
    contact = bool(obs.get("foot_contact", False))
    in_st = False
    s_st = 0.0

    if phase < DUTY:
        s = phase / DUTY
        if not memory.get("in_stance", False):
            memory["in_stance"] = True
            memory["x0"] = memory.get("px", x_front)
            memory["d0"] = memory.get("pd", HEIGHT)
        memory["td"] = False
        x0 = _clip(memory.get("x0", x_front), x_rear, x_front)
        x = x0 + (x_rear - x0) * s
        d_goal = HEIGHT + _clip(low, -0.07, 0.055)
        in_st = True
        s_st = s
        w = min(1.0, s / 0.2)
        d = memory.get("d0", HEIGHT) * (1.0 - w) + d_goal * w
    else:
        s = (phase - DUTY) / (1.0 - DUTY)
        memory["in_stance"] = False
        if (not memory.get("td", False)) and contact and s > 0.5 and t > 0.6:
            memory["td"] = True               # landed early: stop reaching, give way
        if memory.get("td", False):
            x = max(memory.get("px", x_front) - v_sweep * 0.02, x_rear)
            d = min(memory.get("pd", HEIGHT) + 0.008, HEIGHT)   # re-extend at 0.4 m/s, no sag
        else:
            x = 0.5 * (x_front + x_rear) - 0.5 * (x_front - x_rear) * math.cos(math.pi * s)
            # corner low -> ground is closer -> lift more so the swing foot does not drag
            d = HEIGHT - (LIFT + _clip(low, 0.0, 0.06)) * math.sin(math.pi * s)
    memory["px"] = x
    memory["pd"] = d

    # Roll catch: keep the leg at least world-vertical, splay further when falling left.
    gain = 1.3 if roll < 0 else 0.6
    abd = ABD_OUT + _clip(-gain * roll - 0.06 * wx, -0.15, 0.45)

    # Yaw actuator: centred lateral sweep during stance. yaw>0 -> foot moves toward +y through stance
    # (pushes the nose toward -y => negative yaw torque); yaw<0 -> the opposite. Mean splay unchanged.
    yerr = 0.4 * yaw + 0.2 * wzf
    amp = _clip(yerr, -0.14, 0.14)
    if in_st:
        abd += amp * (2.0 * s_st - 1.0)
    else:
        abd += amp * math.cos(math.pi * s) if not memory.get("td", False) else -amp

    if abs(roll) > 1.2 or abs(pitch) > 1.0:   # hopeless: hold a crouch
        x, d, abd = 0.0, HEIGHT, ABD_OUT

    d = 0.5 + ramp * (d - 0.5)
    h, k = _ik(ramp * x, d)
    # Load compensation: under weight the knee sags ~0.2 rad past its target (weak servo); push back a bit.
    if in_st and contact and t > 0.6:
        sag = obs["joint_pos"][2] - memory.get("pk", k)
        comp = memory.get("comp", 0.0)
        comp += 0.3 * (_clip(0.5 * sag, 0.0, 0.12) - comp)
    else:
        comp = 0.6 * memory.get("comp", 0.0)
    memory["comp"] = comp
    memory["pk"] = k
    k = max(k - comp, 0.05)
    return [_clip(ramp * abd, -0.6, 0.6), h, k]

"""A tiny universe: a four-limbed creature tries to walk for 10 seconds.

Each limb is driven by its own independently written controller
(limbs/<LIMB>/controller.py). Usage:

    python sim.py <iteration_number>

Writes results/iter_<N>.md (report every limb author sees) and
results/iter_<N>.json (keypoint trajectory for the replay viewer).
"""
import importlib.util
import json
import math
import os
import sys
import traceback
from pathlib import Path

import mujoco
import numpy as np

# The run directory (limbs/, results/). Another run can reuse this simulator by setting LIMB_RUN_DIR.
ROOT = Path(os.environ.get("LIMB_RUN_DIR", Path(__file__).parent))
LIMBS = ["FL", "FR", "BL", "BR"]
HIP = {"FL": (0.3, 0.15), "FR": (0.3, -0.15), "BL": (-0.3, 0.15), "BR": (-0.3, -0.15)}
L1 = L2 = 0.25
RANGES = [(-0.6, 0.6), (-1.3, 1.3), (-2.3, 2.3)]  # abd, hip, knee (rad)
DURATION = 10.0
PHYS_DT = 0.002
CTRL_EVERY = 10  # control at 50 Hz
START_Z = 0.56
# Optional challenge (set LIMB_POLE=1): a light pole stands on a ball joint on top of the torso.
# The score freezes at the moment it leans more than POLE_FALL from vertical.
POLE = os.environ.get("LIMB_POLE") == "1"
POLE_LEN = 0.40
POLE_MASS = 0.10
POLE_STIFFNESS = float(os.environ.get("LIMB_POLE_STIFFNESS", "0.5"))  # N*m/rad spring holding it upright
POLE_DAMPING = float(os.environ.get("LIMB_POLE_DAMPING", "0.03"))
# Optional challenge (set LIMB_DISH=1): a ball sits in a shallow spherical dish fixed to the top of the torso.
# A ball sliding in a spherical dish moves exactly like a pendulum hanging from the dish's centre of
# curvature, so that is how it is simulated. The score freezes when the ball passes the rim.
DISH = os.environ.get("LIMB_DISH") == "1"
DISH_R = float(os.environ.get("LIMB_DISH_R", "0.5"))        # radius of curvature, m
DISH_RIM = float(os.environ.get("LIMB_DISH_RIM", "0.09"))   # rim radius, m (horizontal distance from centre)
DISH_DAMPING = float(os.environ.get("LIMB_DISH_DAMPING", "0.002"))
BALL_MASS = 0.10
POLE_FALL = float(os.environ.get("LIMB_POLE_FALL", "0.38"))  # rad from world vertical
# Optional challenge (set LIMB_HILL=1): the ground is a slightly craggy hill instead of a flat floor.
# The creature starts on a level pad; from HILL_START the ground rises at HILL_GRADE with bumps on top.
HILL = os.environ.get("LIMB_HILL") == "1"
HILL_GRADE = float(os.environ.get("LIMB_HILL_GRADE", "0.10"))   # rise per metre forward
HILL_CRAG = float(os.environ.get("LIMB_HILL_CRAG", "1.0"))      # multiplies the bump heights
HILL_START = 0.6                                                # x where the pad ends, m
HILL_X = (-4.0, 16.0)
HILL_Y = (-6.0, 6.0)
HILL_RES = 0.04                                                 # heightfield grid spacing, m


def terrain_height(x, y):
    """Ground height at (x, y). Works on floats or numpy arrays. Fixed: the same hill every run."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    u = np.clip((x - HILL_START) / 0.8, 0.0, 1.0)
    ease = u * u * (3 - 2 * u)                                  # the pad blends into the hill over 0.8 m
    d = np.maximum(x - HILL_START, 0.0)
    slope = HILL_GRADE * d
    crag = (0.022 * (1 - np.abs(np.sin(3.1 * x + 1.9 * y + 0.4)))      # ridges running across the slope
            + 0.016 * (1 - np.abs(np.sin(2.3 * x - 4.7 * y + 1.3)))     # ridges running diagonally
            + 0.010 * np.sin(9.7 * x + 0.8) * np.cos(7.9 * y + 2.1)     # small lumps
            + 0.006 * np.sin(17.3 * x + 5.9 * y + 0.2))
    return slope + HILL_CRAG * ease * crag


def build_xml():
    legs = ""
    acts = ""
    for n in LIMBS:
        hx, hy = HIP[n]
        legs += f"""
      <body name="{n}_thigh" pos="{hx} {hy} 0">
        <joint name="{n}_abd" axis="1 0 0" range="{RANGES[0][0]} {RANGES[0][1]}"/>
        <joint name="{n}_hip" axis="0 1 0" range="{RANGES[1][0]} {RANGES[1][1]}"/>
        <geom type="capsule" fromto="0 0 0 0 0 -{L1}" size="0.035" mass="0.6" rgba=".8 .5 .2 1"/>
        <body name="{n}_shin" pos="0 0 -{L1}">
          <joint name="{n}_knee" axis="0 1 0" range="{RANGES[2][0]} {RANGES[2][1]}"/>
          <geom type="capsule" fromto="0 0 0 0 0 -{L2}" size="0.028" mass="0.3" rgba=".9 .7 .3 1"/>
          <geom name="{n}_foot" type="sphere" pos="0 0 -{L2}" size="0.04" mass="0.1" friction="1.2 0.01 0.001"/>
        </body>
      </body>"""
        for j in ("abd", "hip", "knee"):
            acts += f'<position name="{n}_{j}" joint="{n}_{j}" kp="90" forcerange="-35 35"/>\n'
    pole = ""
    if POLE:
        pole = f"""
      <body name="pole" pos="0 0 0.05">
        <joint name="pole" type="ball" stiffness="{POLE_STIFFNESS}" damping="{POLE_DAMPING}" armature="0" limited="false"/>
        <geom name="pole" type="capsule" fromto="0 0 0 0 0 {POLE_LEN}" size="0.015" mass="{POLE_MASS}"
              contype="0" conaffinity="0" rgba=".2 .5 .9 1"/>
      </body>"""
    if DISH:
        pole = f"""
      <body name="ball" pos="0 0 {0.05 + DISH_R}">
        <joint name="ball" type="ball" damping="{DISH_DAMPING}" armature="0" limited="false"/>
        <geom name="ball" type="sphere" pos="0 0 -{DISH_R}" size="0.02" mass="{BALL_MASS}"
              contype="0" conaffinity="0" rgba=".9 .3 .2 1"/>
      </body>"""
    asset, ground = "", '<geom name="floor" type="plane" size="100 100 0.1"/>'
    if HILL:
        nx = int(round((HILL_X[1] - HILL_X[0]) / HILL_RES)) + 1
        ny = int(round((HILL_Y[1] - HILL_Y[0]) / HILL_RES)) + 1
        top = HILL_GRADE * (HILL_X[1] - HILL_START) + 0.1
        asset = (f'<asset><hfield name="hill" nrow="{ny}" ncol="{nx}" '
                 f'size="{(HILL_X[1] - HILL_X[0]) / 2} {(HILL_Y[1] - HILL_Y[0]) / 2} {top} 0.2"/></asset>')
        ground = (f'<geom name="floor" type="hfield" hfield="hill" '
                  f'pos="{(HILL_X[0] + HILL_X[1]) / 2} {(HILL_Y[0] + HILL_Y[1]) / 2} 0"/>')
    return f"""
<mujoco>
  <compiler angle="radian"/>
  {asset}
  <option timestep="{PHYS_DT}" gravity="0 0 -9.81"/>
  <default>
    <joint damping="1.5" armature="0.01" limited="true"/>
    <geom friction="1.0 0.01 0.001"/>
  </default>
  <worldbody>
    {ground}
    <body name="torso" pos="0 0 {START_Z}">
      <freejoint/>
      <geom name="torso" type="box" size="0.32 0.13 0.05" mass="6"/>
      {legs}
      {pole}
    </body>
  </worldbody>
  <actuator>
{acts}  </actuator>
</mujoco>"""


def load_controller(limb):
    path = ROOT / "limbs" / limb / "controller.py"
    spec = importlib.util.spec_from_file_location(f"controller_{limb}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.control


def rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1, min(1, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def run(controllers=None, record=True):
    """controllers: dict limb -> control fn (or None to load from files)."""
    model = mujoco.MjModel.from_xml_string(build_xml())
    if HILL:
        nx, ny = model.hfield_ncol[0], model.hfield_nrow[0]
        gx, gy = np.meshgrid(np.linspace(*HILL_X, nx), np.linspace(*HILL_Y, ny))
        top = float(model.hfield_size[0][2])
        model.hfield_data[:] = (np.clip(terrain_height(gx, gy), 0, top) / top).astype(np.float32).ravel()
    data = mujoco.MjData(model)
    errors = {n: [] for n in LIMBS}
    ctrl = {}
    for n in LIMBS:
        try:
            ctrl[n] = controllers[n] if controllers else load_controller(n)
        except Exception:
            ctrl[n] = None
            errors[n].append("LOAD FAILED: " + traceback.format_exc(limit=3))
    memory = {n: {} for n in LIMBS}
    targets = {n: [0.0, 0.0, 0.0] for n in LIMBS}
    jid = {n: [model.joint(f"{n}_{j}").id for j in ("abd", "hip", "knee")] for n in LIMBS}
    qadr = {n: [model.jnt_qposadr[i] for i in jid[n]] for n in LIMBS}
    dadr = {n: [model.jnt_dofadr[i] for i in jid[n]] for n in LIMBS}
    aid = {n: [model.actuator(f"{n}_{j}").id for j in ("abd", "hip", "knee")] for n in LIMBS}
    foot = {n: model.geom(f"{n}_foot").id for n in LIMBS}
    floor = model.geom("floor").id
    torso_geom = model.geom("torso").id
    torso = model.body("torso").id
    pole_body = model.body("pole").id if POLE else None
    pole_dof = model.jnt_dofadr[model.joint("pole").id] if POLE else None
    ball_body = model.body("ball").id if DISH else None
    ball_dof = model.jnt_dofadr[model.joint("ball").id] if DISH else None
    ball_geom = model.geom("ball").id if DISH else None
    pole_fall_t, pole_fall_x, pole_max = None, None, 0.0
    plog = []

    log = {n: {"q": [], "tgt": [], "contact": [], "sat": []} for n in LIMBS}
    tlog = []  # torso samples
    frames = []
    torso_touch_steps = 0
    nsteps = int(round(DURATION / PHYS_DT))
    mujoco.mj_forward(model, data)
    for step in range(nsteps):
        if step % CTRL_EVERY == 0:
            t = step * PHYS_DT
            contact = {n: False for n in LIMBS}
            torso_touch = False
            for c in data.contact[: data.ncon]:
                pair = {c.geom1, c.geom2}
                if floor in pair:
                    for n in LIMBS:
                        if foot[n] in pair:
                            contact[n] = True
                    if torso_geom in pair:
                        torso_touch = True
            torso_touch_steps += torso_touch
            pos = data.xpos[torso].copy()
            roll, pitch, yaw = rpy(data.xquat[torso])
            up_z = data.xmat[torso].reshape(3, 3)[2, 2]
            vel = data.qvel[0:3].copy()
            ang = data.qvel[3:6].copy()
            tlog.append((t, *pos, roll, pitch, yaw, up_z, *vel))
            pole_obs = {}
            if POLE:
                axis = data.xmat[pole_body].reshape(3, 3)[:, 2]     # pole direction in the world
                lean = [math.atan2(float(axis[0]), float(axis[2])), math.atan2(float(axis[1]), float(axis[2]))]
                tilt = math.acos(max(-1.0, min(1.0, float(axis[2]))))
                wloc = data.qvel[pole_dof:pole_dof + 3]
                wworld = data.xmat[pole_body].reshape(3, 3) @ wloc  # relative to the torso, world axes
                lean_rate = [float(wworld[1]), float(-wworld[0])]
                pole_max = max(pole_max, tilt) if pole_fall_t is None else pole_max
                if pole_fall_t is None and tilt > POLE_FALL:
                    pole_fall_t, pole_fall_x = t, float(pos[0])
                plog.append((t, lean[0], lean[1], tilt))
                pole_obs = {
                    "pole_lean": lean,            # [forward, left] lean of the pole from vertical, rad, world frame
                    "pole_lean_rate": lean_rate,  # rad/s, measured at the joint (relative to the torso)
                    "pole_fallen": pole_fall_t is not None,
                }
            if DISH:
                Rt = data.xmat[torso].reshape(3, 3)
                rel = Rt.T @ (data.geom_xpos[ball_geom] - data.xpos[ball_body])   # ball from the pivot, torso frame
                bx, by = float(rel[0]), float(rel[1])
                w = Rt.T @ (data.xmat[ball_body].reshape(3, 3) @ data.qvel[ball_dof:ball_dof + 3])
                v = np.cross(w, rel)                                              # ball velocity in the dish, torso frame
                rad = math.hypot(bx, by)
                pole_max = max(pole_max, rad) if pole_fall_t is None else pole_max
                if pole_fall_t is None and (rad > DISH_RIM or rel[2] > 0):
                    pole_fall_t, pole_fall_x = t, float(pos[0])
                plog.append((t, bx, by, rad))
                pole_obs = {
                    "ball_pos": [bx, by],                       # [forward, left] from the dish centre, m, torso frame
                    "ball_vel": [float(v[0]), float(v[1])],     # m/s, torso frame
                    "ball_lost": pole_fall_t is not None,
                }
            for n in LIMBS:
                q = [float(data.qpos[a]) for a in qadr[n]]
                dq = [float(data.qvel[a]) for a in dadr[n]]
                obs = {
                    "limb": n,
                    "joint_pos": q,           # [abd, hip, knee] rad
                    "joint_vel": dq,          # rad/s
                    "foot_contact": contact[n],
                    "torso_pos": [float(v) for v in pos],       # world x, y, z
                    "torso_vel": [float(v) for v in vel],       # world vx, vy, vz
                    "torso_rpy": [roll, pitch, yaw],            # rad
                    "torso_angvel": [float(v) for v in ang],    # body frame rad/s
                    **pole_obs,
                }
                if ctrl[n] is not None:
                    try:
                        out = [float(v) for v in ctrl[n](t, obs, memory[n])]
                        if len(out) != 3 or not all(math.isfinite(v) for v in out):
                            raise ValueError(f"bad output {out}")
                        targets[n] = [min(max(v, lo), hi) for v, (lo, hi) in zip(out, RANGES)]
                    except Exception:
                        if len(errors[n]) < 3:
                            errors[n].append(f"t={t:.2f}: " + traceback.format_exc(limit=2))
                        elif len(errors[n]) == 3:
                            errors[n].append("... more errors suppressed")
                for a, v in zip(aid[n], targets[n]):
                    data.ctrl[a] = v
                log[n]["q"].append(q)
                log[n]["tgt"].append(list(targets[n]))
                log[n]["contact"].append(contact[n])
                log[n]["sat"].append([abs(data.actuator_force[a]) >= 34.9 for a in aid[n]])
            if record and step % (CTRL_EVERY * 2) == 0:  # 25 fps
                fr = {"t": round(t, 3), "p": [round(float(v), 3) for v in pos],
                      "R": [round(float(v), 3) for v in data.xmat[torso]], "legs": {}}
                for n in LIMBS:
                    hipp = data.xpos[model.body(f"{n}_thigh").id]
                    knee = data.xpos[model.body(f"{n}_shin").id]
                    ft = data.geom_xpos[foot[n]]
                    fr["legs"][n] = [[round(float(v), 3) for v in p] for p in (hipp, knee, ft)]
                    fr["legs"][n].append(bool(contact[n]))
                if POLE:
                    tip = data.xpos[pole_body] + POLE_LEN * data.xmat[pole_body].reshape(3, 3)[:, 2]
                    fr["pole"] = [[round(float(v), 3) for v in data.xpos[pole_body]], [round(float(v), 3) for v in tip],
                                  pole_fall_t is not None]
                if DISH:
                    fr["ball"] = [[round(float(v), 3) for v in data.geom_xpos[ball_geom]], pole_fall_t is not None]
                frames.append(fr)
        mujoco.mj_step(model, data)

    final = data.xpos[torso].copy()
    up_z = data.xmat[torso].reshape(3, 3)[2, 2]
    walked = float(final[0])
    return {
        "distance": pole_fall_x if pole_fall_t is not None else walked,
        "walked": walked, "hill": HILL,
        "climbed": float(terrain_height(final[0], final[1])) if HILL else 0.0, "pole": POLE, "dish": DISH, "pole_fall_t": pole_fall_t, "pole_max_tilt": pole_max, "plog": plog,
        "final": [float(v) for v in final],
        "final_rpy": list(rpy(data.xquat[torso])),
        "upside_down": bool(up_z < 0),
        "torso_on_ground_frac": torso_touch_steps / (nsteps / CTRL_EVERY),
        "tlog": tlog, "log": log, "errors": errors, "frames": frames,
    }


def report(it, res, history):
    out = [f"# Iteration {it} results", ""]
    if res.get("dish"):
        out.append(f"**SCORE (torso +x when the ball left the dish, or at {DURATION:.0f}s if it never did): {res['distance']:+.3f} m**")
        out.append("")
        if res["pole_fall_t"] is None:
            out.append(f"- BALL: stayed in the dish for the whole run. Furthest from the centre {res['pole_max_tilt']:.3f} m "
                       f"(the rim is at {DISH_RIM:.2f}).")
        else:
            out.append(f"- BALL: LEFT THE DISH at t = {res['pole_fall_t']:.2f} s (passed the rim at {DISH_RIM:.2f} m). The score froze "
                       f"there. The creature itself went on to x = {res['walked']:+.3f} m by {DURATION:.0f}s, which does not count.")
    elif res.get("pole"):
        out.append(f"**SCORE (torso +x when the pole fell, or at {DURATION:.0f}s if it never fell): {res['distance']:+.3f} m**")
        out.append("")
        if res["pole_fall_t"] is None:
            out.append(f"- POLE: stayed up for the whole run. Largest lean {res['pole_max_tilt']:.2f} rad "
                       f"(it falls at {POLE_FALL:.2f}).")
        else:
            out.append(f"- POLE: FELL at t = {res['pole_fall_t']:.2f} s (lean passed {POLE_FALL:.2f} rad). The score froze there. "
                       f"The creature itself went on to x = {res['walked']:+.3f} m by {DURATION:.0f}s, which does not count.")
    elif res.get("hill"):
        out.append(f"**SCORE (torso forward +x displacement after {DURATION:.0f}s, on the hill): {res['distance']:+.3f} m**")
        out.append("")
        out.append(f"- HILL: the ground under the torso at the end is {res['climbed']:+.3f} m above the starting pad.")
    else:
        out.append(f"**SCORE (torso forward +x displacement after {DURATION:.0f}s): {res['distance']:+.3f} m**")
        out.append("")
    fx, fy, fz = res["final"]
    r, p, y = res["final_rpy"]
    out.append(f"- final torso position: x={fx:+.3f} y={fy:+.3f} z={fz:.3f} (started at x=0, y=0, z={START_Z})")
    out.append(f"- final torso roll={r:+.2f} pitch={p:+.2f} yaw={y:+.2f} rad; upside down: {res['upside_down']}")
    out.append(f"- fraction of time torso (belly/back) was touching the ground: {res['torso_on_ground_frac']:.2f}")
    out.append("")
    out.append("## Score history (all iterations so far)" + (" -- iterations 1-10 flat ground, 11-13 a pole, 14-20 a ball in a dish, 21 on the hill" if res.get("hill") else " -- iterations 1-10 carried nothing, 11-13 a pole" if res.get("dish") else " -- iterations 1-10 had no pole" if res.get("pole") else ""))
    for i, d in history:
        out.append(f"- iter {i}: {d:+.3f} m")
    out.append("")
    out.append("## Torso trajectory (every 0.5 s)")
    out.append("```")
    out.append("   t      x      y     z   roll  pitch    yaw     vx" + ("  ground  z-ground" if res.get("hill") else ""))
    for row in res["tlog"][::25]:
        t, x, yy, z, ro, pi, ya, _, vx, _, _ = row
        extra = ""
        if res.get("hill"):
            gh = float(terrain_height(x, yy))
            extra = f"  {gh:+6.2f}    {z - gh:5.2f}"
        out.append(f"{t:4.1f} {x:+6.2f} {yy:+6.2f} {z:5.2f} {ro:+6.2f} {pi:+6.2f} {ya:+6.2f} {vx:+6.2f}{extra}")
    out.append("```")
    out.append("")
    if res.get("dish"):
        out.append(f"## Ball position in the dish (every 0.2 s; metres from the centre, torso frame; rim at {DISH_RIM:.2f})")
        out.append("```")
        out.append("   t  forward     left  distance")
        for t, a, b, c in res["plog"][::10]:
            mark = "  <-- left the dish" if res["pole_fall_t"] is not None and abs(t - res["pole_fall_t"]) < 0.1 else ""
            out.append(f"{t:4.1f}  {a:+7.3f}  {b:+7.3f}  {c:8.3f}{mark}")
        out.append("```")
        out.append("")
    elif res.get("pole"):
        out.append("## Pole lean from vertical (every 0.1 s for the first 3 s, then every 0.5 s; rad; falls at "
                   f"{POLE_FALL:.2f} total)")
        out.append("```")
        out.append("   t  forward    left   total")
        rows = res["plog"][:150:5] + res["plog"][150::25]
        for t, a, b, c in rows:
            mark = "  <-- fell" if res["pole_fall_t"] is not None and abs(t - res["pole_fall_t"]) < 0.05 else ""
            out.append(f"{t:4.1f}  {a:+6.2f}  {b:+6.2f}  {c:6.2f}{mark}")
        out.append("```")
        out.append("")
    out.append("## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)")
    out.append("```")
    out.append("t:  " + "".join(f"{s:<10d}" for s in range(10)))
    for n in LIMBS:
        c = np.array(res["log"][n]["contact"], dtype=float)
        s = "".join("#" if c[i:i + 5].mean() >= 0.5 else "." for i in range(0, len(c), 5))
        out.append(f"{n}: {s}")
    out.append("```")
    out.append("")
    out.append("## Per-limb statistics")
    for n in LIMBS:
        L = res["log"][n]
        q, tg = np.array(L["q"]), np.array(L["tgt"])
        sat = np.array(L["sat"]).mean(0)
        out.append(f"### {n}")
        out.append(f"- foot contact duty: {np.mean(L['contact']):.2f}")
        for j, name in enumerate(("abd", "hip", "knee")):
            out.append(
                f"- {name}: actual min/mean/max = {q[:, j].min():+.2f}/{q[:, j].mean():+.2f}/{q[:, j].max():+.2f}, "
                f"target min/mean/max = {tg[:, j].min():+.2f}/{tg[:, j].mean():+.2f}/{tg[:, j].max():+.2f}, "
                f"mean |tracking error| = {np.abs(q[:, j] - tg[:, j]).mean():.2f} rad, "
                f"torque-saturated {sat[j] * 100:.0f}% of the time")
        if res["errors"][n]:
            out.append("- CONTROLLER ERRORS (last good targets were held):")
            for e in res["errors"][n]:
                out.append("```\n" + e.strip() + "\n```")
        else:
            out.append("- controller errors: none")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    it = int(sys.argv[1])
    res = run()
    rd = ROOT / "results"
    rd.mkdir(exist_ok=True)
    hist_path = rd / "scores.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    history = [h for h in history if h[0] != it] + [[it, res["distance"]]]
    history.sort()
    hist_path.write_text(json.dumps(history))
    (rd / f"iter_{it}.md").write_text(report(it, res, history))
    (rd / f"iter_{it}.json").write_text(json.dumps({
        "iter": it, "distance": res["distance"], "walked": res["walked"], "pole_fall_t": res["pole_fall_t"],
        "pole_max_tilt": res["pole_max_tilt"] if res["pole"] or res["dish"] else None,
        "cargo": "dish" if res["dish"] else "pole" if res["pole"] else None,
        "hill": res["hill"], "climbed": res["climbed"], "frames": res["frames"]}))
    print(f"iter {it}: distance {res['distance']:+.3f} m, upside_down={res['upside_down']}, "
          f"errors={ {n: len(e) for n, e in res['errors'].items()} }")

// The looping show for Case Study 8: hunters and runners from successive
// generations play live rounds in a 3D tank of water.
//
// Everything that moves is simulated here, in the browser, with sim.js. The
// only recorded numbers on screen are test results from the training run
// (the curve along the bottom and the caption above it).
//
// The tank is drawn with a plain 2D canvas and a hand-written perspective
// camera, so it needs no WebGL. Depth is shown three ways: far things are
// smaller and dimmer, every bot casts a shadow on the floor, and the camera
// swings slowly from side to side.
import { useEffect, useRef, useState } from 'react';
import { axes, makeRng, makeWorld, runnersLeft, stepWorld } from './sim.js';

const MAX_ERA_SCENES = 14;
const TRAIL_STEPS = 36; // simulation steps of path drawn behind each bot
const HUNTER = [255, 77, 109];
const RUNNER = [77, 216, 255];
const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

function glowSprite(color) {
  const s = 64;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  grad.addColorStop(0, rgb(color, 0.9));
  grad.addColorStop(0.25, rgb(color, 0.35));
  grad.addColorStop(1, rgb(color, 0));
  g.fillStyle = grad;
  g.fillRect(0, 0, s, s);
  return c;
}

// The scenes of one loop: one per era, then two where the teams come from different eras.
function buildScenes(snapshots) {
  const stride = Math.max(1, Math.ceil((snapshots.length - 1) / (MAX_ERA_SCENES - 1)));
  const last = snapshots.length - 1;
  const eras = [];
  for (let i = 0; i < last; i += stride) eras.push(i);
  eras.push(last);
  // the first era after the untrained one
  const early = eras[Math.min(1, eras.length - 1)];
  return [
    ...eras.map((i) => ({ kind: 'era', hunter: i, runner: i })),
    { kind: 'mixed', hunter: last, runner: early },
    { kind: 'mixed', hunter: early, runner: last },
  ];
}

// Runners left after a round, by generation, from the training log.
function HudCurve({ history, current }) {
  const W = 1000;
  const H = 100;
  const maxGen = history[history.length - 1].generation;
  const px = (g) => (g / maxGen) * W;
  const py = (v) => H - 3 - v * (H - 8);
  const line = (rows) => rows.map((h, i) => `${i ? 'L' : 'M'}${px(h.generation).toFixed(1)},${py(h.runners_left).toFixed(1)}`).join('');
  const done = current === null ? history : history.filter((h) => h.generation <= current);
  const here = done[done.length - 1];
  const color = rgb(RUNNER);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="w-full h-full overflow-visible">
      <path d={line(history)} fill="none" stroke="rgba(255,255,255,0.22)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      {done.length > 1 && (
        <>
          <path d={`${line(done)}L${px(here.generation)},${H}L0,${H}Z`} fill={color} opacity="0.14" />
          <path d={line(done)} fill="none" stroke={color} strokeWidth="3" vectorEffect="non-scaling-stroke" />
        </>
      )}
      {current !== null && (
        <line x1={px(here.generation)} x2={px(here.generation)} y1="0" y2={H} stroke="#fff" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      )}
    </svg>
  );
}

export default function OceanShow({ data, tv = false }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const skipRef = useRef(() => {});
  const [hud, setHud] = useState(null);

  useEffect(() => {
    const cfg = data.config;
    const snapshots = data.snapshots.map((s) => ({
      ...s,
      hunter: Float32Array.from(s.hunter),
      runner: Float32Array.from(s.runner),
    }));
    const scenes = buildScenes(snapshots);
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const rng = makeRng((Date.now() ^ (Math.random() * 2 ** 32)) >>> 0);
    const sprites = [glowSprite(HUNTER), glowSprite(RUNNER)];
    const nh = cfg.N_HUNTERS;
    const roundSeconds = cfg.EPISODE_STEPS * cfg.DT;
    const [BX, BY, BZ] = cfg.BOX;
    const centre = [BX / 2, BY / 2, BZ / 2];

    // ---- camera -----------------------------------------------------------
    const CAM_DIST = 4.6;
    const CAM_ELEVATION = 0.3; // radians above the horizon
    const CAM_SWING = 0.5; // radians either side of the front view
    const cam = { pos: [0, 0, 0], right: [1, 0, 0], up: [0, 0, 1], fwd: [0, 1, 0] };
    let W = 0;
    let H = 0;
    let focal = 1;
    let cx = 0;
    let cy = 0;

    function aimCamera(azimuth) {
      const ce = Math.cos(CAM_ELEVATION);
      cam.pos = [
        centre[0] + CAM_DIST * ce * Math.sin(azimuth),
        centre[1] - CAM_DIST * ce * Math.cos(azimuth),
        centre[2] + CAM_DIST * Math.sin(CAM_ELEVATION),
      ];
      const f = [centre[0] - cam.pos[0], centre[1] - cam.pos[1], centre[2] - cam.pos[2]];
      const fl = Math.hypot(f[0], f[1], f[2]);
      cam.fwd = [f[0] / fl, f[1] / fl, f[2] / fl];
      const r = [cam.fwd[1], -cam.fwd[0], 0]; // forward x world-up
      const rl = Math.hypot(r[0], r[1]);
      cam.right = [r[0] / rl, r[1] / rl, 0];
      cam.up = [
        cam.right[1] * cam.fwd[2] - cam.right[2] * cam.fwd[1],
        cam.right[2] * cam.fwd[0] - cam.right[0] * cam.fwd[2],
        cam.right[0] * cam.fwd[1] - cam.right[1] * cam.fwd[0],
      ];
    }

    // world point -> [screen x, screen y, depth, pixels per world unit at that depth]
    const P = [0, 0, 0, 0];
    function project(x, y, z, out = P) {
      const dx = x - cam.pos[0], dy = y - cam.pos[1], dz = z - cam.pos[2];
      const depth = dx * cam.fwd[0] + dy * cam.fwd[1] + dz * cam.fwd[2];
      const k = focal / depth;
      out[0] = cx + (dx * cam.right[0] + dy * cam.right[1] + dz * cam.right[2]) * k;
      out[1] = cy - (dx * cam.up[0] + dy * cam.up[1] + dz * cam.up[2]) * k;
      out[2] = depth;
      out[3] = k;
      return out;
    }
    // far things are dimmer
    const fog = (depth) => Math.min(1, Math.max(0.35, 1 - (depth - (CAM_DIST - 1)) / 3.2));

    let scene = null;
    let sceneIndex = -1;
    let sparks = [];
    let rings = [];
    let fade = 0;
    let raf = 0;
    let last = performance.now();
    let clock = 0;
    let acc = 0;
    let hudClock = 0;
    let draws = null; // per bot: interpolated position
    let trail = null; // per bot, the last TRAIL_STEPS positions (newest last)
    const AX = new Float64Array(9);

    function resize() {
      const r = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2, 2560 / Math.max(r.width, 1));
      W = Math.max(2, Math.round(r.width * dpr));
      H = Math.max(2, Math.round(r.height * dpr));
      canvas.width = W;
      canvas.height = H;
      cx = W / 2;
      cy = H * 0.515;
      // the largest focal length that keeps the whole tank on screen at every camera angle
      focal = 1;
      let best = Infinity;
      for (const az of [-CAM_SWING, 0, CAM_SWING]) {
        aimCamera(az);
        for (let c = 0; c < 8; c++) {
          const p = project(c & 1 ? BX : 0, c & 2 ? BY : 0, c & 4 ? BZ : 0);
          best = Math.min(best, (W * 0.47) / Math.abs(p[0] - cx), (H * 0.35) / Math.abs(p[1] - cy));
        }
      }
      focal = best;
      wrap.style.setProperty('--u', `${r.width / 100}px`);
    }

    function pushHud() {
      const s = scenes[sceneIndex];
      setHud({
        kind: s.kind,
        hunterGen: snapshots[s.hunter].generation,
        runnerGen: snapshots[s.runner].generation,
        snap: snapshots[s.hunter],
        crossLeft: data.cross_play.runners_left[s.hunter][s.runner],
        left: runnersLeft(cfg, scene.world),
        total: cfg.N_RUNNERS,
        time: Math.min(scene.world.steps * cfg.DT, roundSeconds),
      });
    }

    function newScene(index) {
      sceneIndex = ((index % scenes.length) + scenes.length) % scenes.length;
      const s = scenes[sceneIndex];
      scene = { world: makeWorld(cfg, rng, snapshots[s.hunter].hunter, snapshots[s.runner].runner), endAt: null, clock: 0 };
      draws = new Float32Array(3 * scene.world.n);
      trail = Array.from({ length: scene.world.n }, () => []);
      sparks = [];
      rings = [];
      fade = 0;
      pushHud();
    }

    function stepScene() {
      const world = scene.world;
      if (world.steps >= cfg.EPISODE_STEPS || scene.endAt !== null) {
        world.ppos.set(world.pos); // the round is over: everyone holds position until the scene fades
      } else {
        for (let i = 0; i < world.n; i++) {
          if (!world.alive[i]) continue;
          trail[i].push(world.pos[3 * i], world.pos[3 * i + 1], world.pos[3 * i + 2]);
          if (trail[i].length > 3 * TRAIL_STEPS) trail[i].splice(0, 3);
        }
        for (const [i] of stepWorld(cfg, world)) {
          const x = world.pos[3 * i], y = world.pos[3 * i + 1], z = world.pos[3 * i + 2];
          rings.push({ x, y, z, age: 0 });
          for (let k = 0; k < 14; k++) {
            const sp = 0.1 + rng() * 0.4;
            const d = [rng.normal(), rng.normal(), rng.normal()];
            const dl = Math.hypot(d[0], d[1], d[2]) / sp;
            sparks.push({ x, y, z, vx: d[0] / dl, vy: d[1] / dl, vz: d[2] / dl, life: 0.5 + rng() * 0.5, age: 0 });
          }
        }
      }
      scene.clock += cfg.DT;
      if (scene.endAt === null) {
        if (runnersLeft(cfg, world) === 0) scene.endAt = scene.clock + 1.5;
        else if (world.steps >= cfg.EPISODE_STEPS) scene.endAt = scene.clock + 1.2;
      }
    }

    function quad(points) {
      ctx.beginPath();
      points.forEach((p, i) => {
        const s = project(p[0], p[1], p[2]);
        if (i) ctx.lineTo(s[0], s[1]);
        else ctx.moveTo(s[0], s[1]);
      });
      ctx.closePath();
    }
    function line(a, b) {
      let s = project(a[0], a[1], a[2]);
      ctx.moveTo(s[0], s[1]);
      s = project(b[0], b[1], b[2]);
      ctx.lineTo(s[0], s[1]);
    }

    function drawTank() {
      const bg = ctx.createLinearGradient(0, 0, 0, H);
      bg.addColorStop(0, '#071226');
      bg.addColorStop(1, '#03040b');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);
      // floor
      quad([[0, 0, 0], [BX, 0, 0], [BX, BY, 0], [0, BY, 0]]);
      ctx.fillStyle = '#070b1d';
      ctx.fill();
      ctx.strokeStyle = 'rgba(120,140,255,0.10)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 0.2; x < BX - 1e-6; x += 0.2) line([x, 0, 0], [x, BY, 0]);
      for (let y = 0.2; y < BY - 1e-6; y += 0.2) line([0, y, 0], [BX, y, 0]);
      ctx.stroke();
      // the tank's edges
      ctx.strokeStyle = 'rgba(150,175,255,0.55)';
      ctx.lineWidth = Math.max(1.5, W * 0.0012);
      ctx.beginPath();
      for (const [x, y] of [[0, 0], [BX, 0], [BX, BY], [0, BY]]) line([x, y, 0], [x, y, BZ]);
      line([0, 0, 0], [BX, 0, 0]); line([BX, 0, 0], [BX, BY, 0]); line([BX, BY, 0], [0, BY, 0]); line([0, BY, 0], [0, 0, 0]);
      ctx.stroke();
    }

    function drawSurface() {
      // the water surface: a faintly glowing sheet with slow ripples, drawn over everything below it
      quad([[0, 0, BZ], [BX, 0, BZ], [BX, BY, BZ], [0, BY, BZ]]);
      ctx.fillStyle = 'rgba(120,220,255,0.07)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(150,230,255,0.9)';
      ctx.lineWidth = Math.max(2, W * 0.0016);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(150,230,255,0.10)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let y = 0.2; y < BY - 1e-6; y += 0.2) {
        let s = project(0, y, BZ);
        ctx.moveTo(s[0], s[1]);
        for (let x = 0.1; x <= BX + 1e-6; x += 0.1) {
          s = project(x, y + 0.02 * Math.sin(3 * x + 1.3 * clock + 7 * y), BZ);
          ctx.lineTo(s[0], s[1]);
        }
      }
      ctx.stroke();
    }

    function dart(x, y, ux, uy, len) {
      ctx.beginPath();
      ctx.moveTo(x + ux * len, y + uy * len);
      ctx.lineTo(x - ux * len * 0.6 - uy * len * 0.55, y - uy * len * 0.6 + ux * len * 0.55);
      ctx.lineTo(x - ux * len * 0.6 + uy * len * 0.55, y - uy * len * 0.6 - ux * len * 0.55);
      ctx.closePath();
      ctx.fill();
    }

    function draw(alpha) {
      const world = scene.world;
      const n = world.n;
      aimCamera(CAM_SWING * Math.sin(clock * 0.16));
      for (let k = 0; k < 3 * n; k++) draws[k] = world.ppos[k] + (world.pos[k] - world.ppos[k]) * alpha;
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      drawTank();

      // shadows on the floor, and a thin line from each hunter down to its shadow
      for (let i = 0; i < n; i++) {
        if (!world.alive[i]) continue;
        const s = project(draws[3 * i], draws[3 * i + 1], 0);
        const r = (i < nh ? 0.035 : 0.02) * s[3];
        ctx.fillStyle = 'rgba(0,0,0,0.55)';
        ctx.beginPath();
        ctx.ellipse(s[0], s[1], r, r * Math.sin(CAM_ELEVATION) + 1, 0, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillStyle = rgb(i < nh ? HUNTER : RUNNER, 0.28);
        ctx.beginPath();
        ctx.ellipse(s[0], s[1], r * 0.5, r * 0.5 * Math.sin(CAM_ELEVATION) + 0.5, 0, 0, 2 * Math.PI);
        ctx.fill();
      }
      ctx.strokeStyle = rgb(HUNTER, 0.16);
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let h = 0; h < nh; h++) line([draws[3 * h], draws[3 * h + 1], draws[3 * h + 2]], [draws[3 * h], draws[3 * h + 1], 0]);
      ctx.stroke();

      // bots, far ones first
      const order = [];
      for (let i = 0; i < n; i++) {
        if (!world.alive[i]) continue;
        order.push([project(draws[3 * i], draws[3 * i + 1], draws[3 * i + 2])[2], i]);
      }
      order.sort((a, b) => b[0] - a[0]);
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineCap = 'round';
      for (const [, i] of order) {
        const hunter = i < nh;
        const color = hunter ? HUNTER : RUNNER;
        const pts = trail[i];
        const m = pts.length / 3;
        let a = project(pts[0] ?? draws[3 * i], pts[1] ?? draws[3 * i + 1], pts[2] ?? draws[3 * i + 2]);
        let ax0 = a[0], ay0 = a[1];
        for (let k = 0; k < m; k++) {
          const t = (k + 1) / m;
          const b = k + 1 < m
            ? project(pts[3 * k + 3], pts[3 * k + 4], pts[3 * k + 5])
            : project(draws[3 * i], draws[3 * i + 1], draws[3 * i + 2]);
          ctx.strokeStyle = rgb(color, (hunter ? 0.8 : 0.6) * t * t * fog(b[2]));
          ctx.lineWidth = Math.max(1, b[3] * (hunter ? 0.014 : 0.007) * (0.4 + 0.6 * t));
          ctx.beginPath();
          ctx.moveTo(ax0, ay0);
          ctx.lineTo(b[0], b[1]);
          ctx.stroke();
          ax0 = b[0];
          ay0 = b[1];
        }
        a = project(draws[3 * i], draws[3 * i + 1], draws[3 * i + 2]);
        const x = a[0], y = a[1], k = a[3], f = fog(a[2]);
        const size = k * (hunter ? 0.24 : 0.11);
        ctx.globalAlpha = f;
        ctx.drawImage(sprites[hunter ? 0 : 1], x - size / 2, y - size / 2, size, size);
        // body: a dart along the heading as it appears on screen
        axes(world.yaw[i], world.pitch[i], AX);
        const tip = project(draws[3 * i] + AX[0] * 0.05, draws[3 * i + 1] + AX[1] * 0.05, draws[3 * i + 2] + AX[2] * 0.05);
        let ux = tip[0] - x, uy = tip[1] - y;
        const ul = Math.hypot(ux, uy) || 1;
        ux /= ul;
        uy /= ul;
        ctx.globalCompositeOperation = 'source-over';
        ctx.fillStyle = hunter ? '#ffd9e0' : '#ffffff';
        dart(x, y, ux, uy, Math.max(k * (hunter ? 0.045 : 0.024) * (0.55 + 0.45 * Math.min(1, ul / (k * 0.05))), 2));
        ctx.globalCompositeOperation = 'lighter';
        ctx.globalAlpha = 1;
      }

      // where runners were tagged
      for (const r of rings) {
        const s = project(r.x, r.y, r.z);
        ctx.strokeStyle = rgb(RUNNER, Math.max(0.18, 1 - r.age / 0.8) * 0.8 * fog(s[2]));
        ctx.lineWidth = Math.max(1, s[3] * 0.004);
        ctx.beginPath();
        ctx.arc(s[0], s[1], s[3] * (0.015 + Math.min(r.age, 0.8) * 0.05), 0, 2 * Math.PI);
        ctx.stroke();
      }
      for (const p of sparks) {
        const s = project(p.x, p.y, p.z);
        const sr = Math.max(1.5, s[3] * 0.007);
        ctx.fillStyle = rgb(HUNTER, 1 - p.age / p.life);
        ctx.fillRect(s[0] - sr / 2, s[1] - sr / 2, sr, sr);
      }
      ctx.globalCompositeOperation = 'source-over';
      drawSurface();
      if (fade < 1) {
        ctx.fillStyle = `rgba(3,4,11,${1 - fade})`;
        ctx.fillRect(0, 0, W, H);
      }
    }

    function frame(now) {
      raf = requestAnimationFrame(frame);
      const frameDt = Math.min((now - last) / 1000, 0.1);
      last = now;
      clock += frameDt;
      acc += frameDt;
      while (acc >= cfg.DT) {
        acc -= cfg.DT;
        stepScene();
      }
      for (const p of sparks) {
        p.age += frameDt;
        p.x += p.vx * frameDt;
        p.y += p.vy * frameDt;
        p.z += p.vz * frameDt;
      }
      sparks = sparks.filter((p) => p.age < p.life);
      for (const r of rings) r.age += frameDt;
      const ending = scene.endAt !== null && scene.clock >= scene.endAt;
      fade = ending ? Math.max(0, fade - frameDt * 2.5) : Math.min(1, fade + frameDt * 2.5);
      draw(acc / cfg.DT);
      hudClock += frameDt;
      if (hudClock > 0.2) {
        hudClock = 0;
        pushHud();
      }
      if (ending && fade === 0) newScene(sceneIndex + 1);
    }

    skipRef.current = (delta) => newScene(sceneIndex + delta);
    const onKey = (e) => {
      if (e.key === 'ArrowRight' || e.key === ' ') { e.preventDefault(); newScene(sceneIndex + 1); }
      if (e.key === 'ArrowLeft') newScene(sceneIndex - 1);
    };
    window.addEventListener('keydown', onKey);
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);
    resize();
    newScene(0);
    raf = requestAnimationFrame(frame);

    // Keep a TV from going to sleep while the show is on.
    let wakeLock = null;
    const lock = () => {
      if (tv && navigator.wakeLock && document.visibilityState === 'visible') {
        navigator.wakeLock.request('screen').then((l) => { wakeLock = l; }).catch(() => {});
      }
    };
    lock();
    document.addEventListener('visibilitychange', lock);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('visibilitychange', lock);
      if (wakeLock) wakeLock.release().catch(() => {});
    };
  }, [data, tv]);

  const u = (n) => `calc(var(--u, 10px) * ${n})`;
  const maxGen = data.history[data.history.length - 1].generation;
  const roundSeconds = data.config.EPISODE_STEPS * data.config.DT;
  const label = { fontSize: u(1.15), letterSpacing: '0.28em', opacity: 0.6 };
  const hunterColor = rgb(HUNTER);
  const runnerColor = rgb(RUNNER);

  return (
    <div
      ref={wrapRef}
      className={`relative overflow-hidden bg-black text-white select-none ${tv ? 'w-screen h-screen cursor-none' : 'w-full aspect-video rounded-lg'}`}
      style={{ fontFamily: 'ui-sans-serif, system-ui, sans-serif', textShadow: '0 0 0.6em #04050d, 0 0 0.3em #04050d' }}
    >
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />
      {hud && (
        <>
          <div className="absolute" style={{ left: u(2.4), top: u(1.3) }}>
            {hud.kind === 'era' ? (
              <>
                <div style={label}>GENERATION</div>
                <div style={{ fontSize: u(5.2), fontWeight: 700, lineHeight: 1, fontVariantNumeric: 'tabular-nums' }}>
                  {hud.hunterGen}
                  <span style={{ fontSize: u(1.7), fontWeight: 400, opacity: 0.5 }}> / {maxGen}</span>
                </div>
              </>
            ) : (
              <>
                <div style={label}>TIME TRAVEL</div>
                <div style={{ fontSize: u(2.1), fontWeight: 700, lineHeight: 1.25 }}>
                  <div style={{ color: hunterColor }}>Hunters from generation {hud.hunterGen}</div>
                  <div style={{ color: runnerColor }}>
                    <span style={{ opacity: 0.6, fontWeight: 400, color: '#fff' }}>vs </span>
                    runners from generation {hud.runnerGen}
                  </div>
                </div>
              </>
            )}
          </div>

          <div className="absolute text-right" style={{ right: u(2.4), top: u(1.3), fontVariantNumeric: 'tabular-nums' }}>
            <div style={label}>RUNNERS LEFT</div>
            <div style={{ fontSize: u(5.2), fontWeight: 700, lineHeight: 1, color: runnerColor }}>
              {hud.left}
              <span style={{ fontSize: u(1.7), fontWeight: 400, opacity: 0.5, color: '#fff' }}> / {hud.total}</span>
            </div>
          </div>

          {/* round clock */}
          <div className="absolute" style={{ left: '50%', top: u(2.2), width: u(22), transform: 'translateX(-50%)' }}>
            <div style={{ height: u(0.35), background: 'rgba(255,255,255,0.15)', borderRadius: u(0.2) }}>
              <div style={{ height: '100%', width: `${(hud.time / roundSeconds) * 100}%`, background: '#fff', borderRadius: u(0.2) }} />
            </div>
            <div className="text-center" style={{ fontSize: u(1.05), opacity: 0.6, marginTop: u(0.4) }}>
              {Math.ceil(roundSeconds - hud.time)} s left ·{' '}
              <span style={{ color: hunterColor }}>{data.config.N_HUNTERS} hunters</span> ·{' '}
              <span style={{ color: runnerColor }}>{hud.total} runners</span>
            </div>
          </div>

          <div className="absolute" style={{ left: u(2.4), right: u(2.4), bottom: u(1.2) }}>
            <div className="flex justify-between items-end" style={{ fontSize: u(1.2), opacity: 0.8, marginBottom: u(0.4) }}>
              <span>
                {hud.kind === 'era'
                  ? `In training tests, ${(hud.snap.runners_left * hud.total).toFixed(1)} of ${hud.total} runners lasted the round at this generation`
                  : `In the test after training, ${(hud.crossLeft * hud.total).toFixed(1)} of ${hud.total} runners lasted the round in this match-up`}
              </span>
              <span style={{ opacity: 0.75, whiteSpace: 'nowrap', marginLeft: u(2) }}>runners left after a round, by generation →</span>
            </div>
            <div style={{ height: u(3.8) }}>
              <HudCurve history={data.history} current={hud.kind === 'era' ? hud.hunterGen : null} />
            </div>
          </div>

          {!tv && (
            <div className="absolute flex" style={{ left: '50%', transform: 'translateX(-50%)', bottom: u(7.2), gap: u(0.6) }}>
              <button type="button" onClick={() => skipRef.current(-1)} className="rounded bg-white/10 hover:bg-white/25" style={{ fontSize: u(1.2), padding: `${u(0.3)} ${u(0.9)}` }} aria-label="Previous scene">←</button>
              <button type="button" onClick={() => skipRef.current(1)} className="rounded bg-white/10 hover:bg-white/25" style={{ fontSize: u(1.2), padding: `${u(0.3)} ${u(0.9)}` }} aria-label="Next scene">→</button>
            </div>
          )}
        </>
      )}
    </div>
  );
}

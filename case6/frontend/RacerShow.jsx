// The looping show for Case Study 6: saved policies from successive
// generations drive live on freshly generated tracks.
//
// Everything that moves is simulated here, in the browser, with sim.js. The
// only recorded numbers on screen are the held-out test scores from the
// training run (the learning curve and the caption under the title).
import { useEffect, useRef, useState } from 'react';
import {
  buildTrack,
  makeBot,
  makeRng,
  makeScratch,
  perturb,
  randomStart,
  sampleTrack,
  stepBot,
} from './sim.js';

// Generations shown in the first act, and the ones that meet in the finale.
const ACT_GENERATIONS = [0, 5, 10, 14, 18, 20, 22, 25, 28, 32, 36, 40, 50, 63, 100, 200];
const FINALE_GENERATIONS = [10, 20, 25, 28, 32, 40, 63, 200];
const SWARM_SIZE = 60;
const FINALE_SECONDS = 30;

// Early generations are pink, the last ones cyan.
const RAMP = [
  [255, 61, 129],
  [255, 154, 61],
  [255, 225, 77],
  [93, 255, 176],
  [61, 214, 255],
];
function rampColor(t) {
  const x = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1);
  const i = Math.min(Math.floor(x), RAMP.length - 2);
  const f = x - i;
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f));
}
const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

function nearestSnapshot(snapshots, gen) {
  return snapshots.reduce((a, b) =>
    Math.abs(b.generation - gen) < Math.abs(a.generation - gen) ? b : a
  );
}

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

// The learning curve along the bottom of the screen: held-out laps per
// generation as measured during training, filled in up to `current`.
function HudCurve({ history, current, color }) {
  const W = 1000;
  const H = 100;
  const maxGen = history[history.length - 1].generation;
  const maxLaps = Math.max(...history.map((h) => h.test_laps));
  const px = (g) => (g / maxGen) * W;
  const py = (l) => H - 4 - (Math.max(l, 0) / maxLaps) * (H - 12);
  const line = (rows) => rows.map((h, i) => `${i ? 'L' : 'M'}${px(h.generation).toFixed(1)},${py(h.test_laps).toFixed(1)}`).join('');
  const done = history.filter((h) => h.generation <= current);
  const here = done[done.length - 1];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="w-full h-full overflow-visible">
      <path d={line(history)} fill="none" stroke="rgba(255,255,255,0.22)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      {done.length > 1 && (
        <>
          <path d={`${line(done)}L${px(here.generation)},${H}L0,${H}Z`} fill={color} opacity="0.16" />
          <path d={line(done)} fill="none" stroke={color} strokeWidth="3" vectorEffect="non-scaling-stroke" />
        </>
      )}
      <line x1={px(here.generation)} x2={px(here.generation)} y1="0" y2={H} stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export default function RacerShow({ data, tv = false }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const skipRef = useRef(() => {});
  const [hud, setHud] = useState(null);

  useEffect(() => {
    const cfg = data.config;
    const snapshots = data.snapshots.map((s) => ({ ...s, theta: Float32Array.from(s.theta) }));
    const maxGen = snapshots[snapshots.length - 1].generation;
    // Colour by position in the show's running order, so neighbouring scenes differ.
    const genColor = (g) => {
      const i = ACT_GENERATIONS.reduce((a, x, k) => (Math.abs(x - g) < Math.abs(ACT_GENERATIONS[a] - g) ? k : a), 0);
      return rampColor(i / (ACT_GENERATIONS.length - 1));
    };
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const staticLayer = document.createElement('canvas');
    const trailLayer = document.createElement('canvas');
    const trailCtx = trailLayer.getContext('2d');
    const rng = makeRng((Date.now() ^ (Math.random() * 2 ** 32)) >>> 0);
    const scratch = makeScratch(cfg);
    const sprites = new Map();
    const sprite = (color) => {
      const key = color.join();
      if (!sprites.has(key)) sprites.set(key, glowSprite(color));
      return sprites.get(key);
    };

    let W = 0;
    let H = 0;
    let scale = 1;
    let ox = 0;
    let oy = 0;
    const sx = (x) => ox + x * scale;
    const sy = (y) => oy - y * scale;

    let scene = null; // { kind, track, bots, t, steps, ... }
    let sceneIndex = -1;
    let sparks = [];
    let fade = 1; // 1 = fully faded in
    let raf = 0;
    let last = performance.now();
    let acc = 0;
    let hudClock = 0;

    function tracePath(g, track) {
      g.beginPath();
      for (let i = 0; i < track.cx.length; i++) {
        if (i) g.lineTo(sx(track.cx[i]), sy(track.cy[i]));
        else g.moveTo(sx(track.cx[i]), sy(track.cy[i]));
      }
      g.closePath();
    }

    function drawStatic() {
      const g = staticLayer.getContext('2d');
      const bg = g.createRadialGradient(W / 2, H / 2, 0, W / 2, H / 2, Math.max(W, H) * 0.7);
      bg.addColorStop(0, '#0d1330');
      bg.addColorStop(1, '#04050d');
      g.fillStyle = bg;
      g.fillRect(0, 0, W, H);
      // faint grid
      g.strokeStyle = 'rgba(120,140,255,0.05)';
      g.lineWidth = 1;
      const cell = scale * 0.2;
      g.beginPath();
      for (let x = ox % cell; x < W; x += cell) { g.moveTo(x, 0); g.lineTo(x, H); }
      for (let y = oy % cell; y < H; y += cell) { g.moveTo(0, y); g.lineTo(W, y); }
      g.stroke();
      if (!scene) return;
      const track = scene.track;
      const road = 2 * cfg.HALF_WIDTH * scale;
      g.lineJoin = 'round';
      g.lineCap = 'round';
      // soft halo, bright edge, then the road surface on top
      tracePath(g, track);
      g.strokeStyle = 'rgba(90,120,255,0.10)';
      g.lineWidth = road + scale * 0.07;
      g.stroke();
      g.strokeStyle = 'rgba(150,175,255,0.85)';
      g.lineWidth = road + Math.max(3, scale * 0.008);
      g.stroke();
      g.strokeStyle = '#0a0e24';
      g.lineWidth = road;
      g.stroke();
      g.setLineDash([scale * 0.02, scale * 0.035]);
      g.strokeStyle = 'rgba(150,175,255,0.16)';
      g.lineWidth = Math.max(1, scale * 0.003);
      g.stroke();
      g.setLineDash([]);
      // start line
      const s = scene.startLine;
      g.strokeStyle = 'rgba(255,255,255,0.8)';
      g.lineWidth = Math.max(2, scale * 0.008);
      g.beginPath();
      g.moveTo(sx(s.x - s.nx * cfg.HALF_WIDTH), sy(s.y - s.ny * cfg.HALF_WIDTH));
      g.lineTo(sx(s.x + s.nx * cfg.HALF_WIDTH), sy(s.y + s.ny * cfg.HALF_WIDTH));
      g.stroke();
    }

    function resize() {
      const r = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2, 2560 / Math.max(r.width, 1));
      W = Math.max(2, Math.round(r.width * dpr));
      H = Math.max(2, Math.round(r.height * dpr));
      for (const c of [canvas, staticLayer, trailLayer]) {
        c.width = W;
        c.height = H;
      }
      wrap.style.setProperty('--u', `${r.width / 100}px`);
      fitTrack();
      drawStatic();
    }

    // Zoom so this scene's track fills the space between the title and the curve.
    function fitTrack() {
      if (!scene) return;
      const { cx, cy } = scene.track;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let i = 0; i < cx.length; i++) {
        x0 = Math.min(x0, cx[i]); x1 = Math.max(x1, cx[i]);
        y0 = Math.min(y0, cy[i]); y1 = Math.max(y1, cy[i]);
      }
      const pad = cfg.HALF_WIDTH * 1.6;
      scale = Math.min((W * 0.9) / (x1 - x0 + 2 * pad), (H * 0.7) / (y1 - y0 + 2 * pad));
      ox = W / 2 - ((x0 + x1) / 2) * scale;
      oy = H * 0.495 + ((y0 + y1) / 2) * scale;
    }

    function newScene(index) {
      const n = ACT_GENERATIONS.length;
      const i = ((index % (n + 1)) + n + 1) % (n + 1);
      sceneIndex = i;
      const track = buildTrack(cfg, sampleTrack(cfg, rng));
      const start = randomStart(rng);
      const probe = makeBot(cfg, track, null, { ...start, lateral: 0, headingJitter: 0 });
      const startLine = { x: probe.x, y: probe.y, nx: -Math.sin(probe.heading), ny: Math.cos(probe.heading) };
      let bots;
      if (i < n) {
        const snap = nearestSnapshot(snapshots, ACT_GENERATIONS[i]);
        const color = genColor(snap.generation);
        bots = Array.from({ length: SWARM_SIZE }, () => {
          const b = makeBot(cfg, track, perturb(snap.theta, snap.sigma, rng), {
            t0: start.t0,
            lateral: 2 * rng() - 1,
            headingJitter: 2 * rng() - 1,
          });
          b.color = color;
          return b;
        });
        scene = {
          kind: 'generation',
          snap,
          color,
          track,
          startLine,
          bots,
          t: 0,
          idle: 0,
          maxSeconds: snap.generation === maxGen ? 20 : 12,
          endAt: null,
        };
      } else {
        const gens = FINALE_GENERATIONS.map((g) => nearestSnapshot(snapshots, g));
        bots = gens.map((snap, k) => {
          const b = makeBot(cfg, track, snap.theta, {
            t0: start.t0,
            lateral: gens.length > 1 ? (2 * k) / (gens.length - 1) - 1 : 0,
            headingJitter: 0,
          });
          b.color = genColor(snap.generation);
          b.generation = snap.generation;
          return b;
        });
        scene = { kind: 'finale', track, startLine, bots, t: 0, idle: 0, maxSeconds: FINALE_SECONDS, endAt: null, color: genColor(maxGen) };
      }
      sparks = [];
      fade = 0;
      trailCtx.clearRect(0, 0, W, H);
      fitTrack();
      drawStatic();
      pushHud();
    }

    function pushHud() {
      const alive = scene.bots.filter((b) => b.alive).length;
      const best = Math.max(...scene.bots.map((b) => b.progress)) / (2 * Math.PI);
      const base = {
        kind: scene.kind,
        color: rgb(scene.color),
        alive,
        total: scene.bots.length,
        best,
        seconds: scene.t,
      };
      if (scene.kind === 'generation') {
        setHud({ ...base, snap: scene.snap, maxGen });
      } else {
        const board = scene.bots
          .map((b) => ({ generation: b.generation, laps: b.progress / (2 * Math.PI), alive: b.alive, color: rgb(b.color) }))
          .sort((a, b) => b.laps - a.laps);
        setHud({ ...base, board, maxGen, left: Math.max(0, FINALE_SECONDS - scene.t) });
      }
    }

    function stepScene() {
      const dt = cfg.DT;
      scene.t += dt;
      let moving = false;
      for (const b of scene.bots) {
        if (stepBot(cfg, scene.track, b, scratch)) {
          b.crashedAt = scene.t;
          for (let k = 0; k < 10; k++) {
            const a = rng() * 2 * Math.PI;
            const sp = 0.1 + rng() * 0.35;
            sparks.push({ x: b.x, y: b.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, life: 0.5 + rng() * 0.4, age: 0, color: b.color });
          }
        }
        if (b.alive && b.v > 0.05) moving = true;
      }
      scene.idle = moving ? 0 : scene.idle + dt;
      if (scene.endAt === null) {
        // Move on when nobody is driving any more, or when time is up.
        if ((scene.idle > 1.5 && scene.t > 3.5) || scene.t >= scene.maxSeconds) scene.endAt = scene.t + 0.6;
      }
    }

    function draw(alpha, frameDt) {
      // trails: fade the old ones a little, then add this frame's segments
      trailCtx.globalCompositeOperation = 'destination-out';
      trailCtx.fillStyle = `rgba(0,0,0,${Math.min(1, frameDt * (scene.kind === 'finale' ? 0.9 : 1.6))})`;
      trailCtx.fillRect(0, 0, W, H);
      trailCtx.globalCompositeOperation = 'lighter';
      trailCtx.lineCap = 'round';
      trailCtx.lineWidth = Math.max(1.5, scale * (scene.kind === 'finale' ? 0.011 : 0.006));
      for (const b of scene.bots) {
        const x = b.px + (b.x - b.px) * alpha;
        const y = b.py + (b.y - b.py) * alpha;
        if (b.alive && b.lx !== undefined) {
          trailCtx.strokeStyle = rgb(b.color, scene.kind === 'finale' ? 0.8 : 0.35);
          trailCtx.beginPath();
          trailCtx.moveTo(sx(b.lx), sy(b.ly));
          trailCtx.lineTo(sx(x), sy(y));
          trailCtx.stroke();
        }
        b.lx = x;
        b.ly = y;
      }

      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      ctx.drawImage(staticLayer, 0, 0);
      ctx.globalCompositeOperation = 'lighter';
      ctx.drawImage(trailLayer, 0, 0);

      // what the leader sees
      let leader = null;
      for (const b of scene.bots) if (b.alive && (!leader || b.progress > leader.progress)) leader = b;
      if (leader && scene.kind === 'generation') {
        ctx.strokeStyle = rgb(leader.color, 0.28);
        ctx.lineWidth = Math.max(1, scale * 0.003);
        ctx.beginPath();
        // re-cast from the drawn position so the rays stay attached to the bot
        const hx = leader.lx;
        const hy = leader.ly;
        const step = cfg.RAY_RANGE / cfg.RAY_SAMPLES;
        for (let r = 0; r < cfg.RAY_ANGLES_DEG.length; r++) {
          const a = leader.heading + (cfg.RAY_ANGLES_DEG[r] * Math.PI) / 180;
          let d = cfg.RAY_RANGE;
          for (let k = 1; k <= cfg.RAY_SAMPLES; k++) {
            const qx = hx + Math.cos(a) * step * k;
            const qy = hy + Math.sin(a) * step * k;
            if (gridDistance(qx, qy) >= cfg.HALF_WIDTH) { d = step * (k - 0.5); break; }
          }
          ctx.moveTo(sx(hx), sy(hy));
          ctx.lineTo(sx(hx + Math.cos(a) * d), sy(hy + Math.sin(a) * d));
        }
        ctx.stroke();
      }

      // bots
      const big = scene.kind === 'finale';
      const size = scale * (big ? 0.16 : 0.09);
      for (const b of scene.bots) {
        const x = sx(b.lx);
        const y = sy(b.ly);
        if (b.alive) {
          ctx.globalAlpha = 1;
          ctx.drawImage(sprite(b.color), x - size / 2, y - size / 2, size, size);
        } else {
          // a crashed bot leaves a dim cross
          const k = scale * (big ? 0.016 : 0.009);
          ctx.globalAlpha = 0.55;
          ctx.strokeStyle = rgb(b.color);
          ctx.lineWidth = Math.max(1, scale * 0.004);
          ctx.beginPath();
          ctx.moveTo(x - k, y - k); ctx.lineTo(x + k, y + k);
          ctx.moveTo(x - k, y + k); ctx.lineTo(x + k, y - k);
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
      // bright cores, drawn as little darts pointing along the heading
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = '#ffffff';
      const len = scale * (big ? 0.03 : 0.018);
      for (const b of scene.bots) {
        if (!b.alive) continue;
        const h = b.pheading + (b.heading - b.pheading) * alpha;
        const c = Math.cos(h);
        const s = -Math.sin(h);
        const x = sx(b.lx);
        const y = sy(b.ly);
        ctx.beginPath();
        ctx.moveTo(x + c * len, y + s * len);
        ctx.lineTo(x - c * len * 0.6 - s * len * 0.5, y - s * len * 0.6 + c * len * 0.5);
        ctx.lineTo(x - c * len * 0.6 + s * len * 0.5, y - s * len * 0.6 - c * len * 0.5);
        ctx.closePath();
        ctx.fill();
      }
      // generation labels in the finale
      if (big) {
        ctx.font = `700 ${Math.round(scale * 0.05)}px ui-sans-serif, system-ui, sans-serif`;
        ctx.textAlign = 'center';
        for (const b of scene.bots) {
          if (!b.alive) continue;
          ctx.fillStyle = rgb(b.color);
          ctx.fillText(`${b.generation}`, sx(b.lx), sy(b.ly) - scale * 0.055);
        }
      }
      // sparks
      ctx.globalCompositeOperation = 'lighter';
      for (const p of sparks) {
        const a = 1 - p.age / p.life;
        ctx.fillStyle = rgb(p.color, a);
        const r = Math.max(1, scale * 0.005);
        ctx.fillRect(sx(p.x) - r / 2, sy(p.y) - r / 2, r, r);
      }
      ctx.globalCompositeOperation = 'source-over';
      if (fade < 1) {
        ctx.fillStyle = `rgba(4,5,13,${1 - fade})`;
        ctx.fillRect(0, 0, W, H);
      }
    }

    function gridDistance(x, y) {
      const nx = cfg.GRID_NX;
      let gx = (x - cfg.GRID_X0) / cfg.GRID_H;
      let gy = (y - cfg.GRID_Y0) / cfg.GRID_H;
      gx = Math.min(Math.max(gx, 0), nx - 1.001);
      gy = Math.min(Math.max(gy, 0), cfg.GRID_NY - 1.001);
      return scene.track.grid[Math.round(gy) * nx + Math.round(gx)];
    }

    function frame(now) {
      raf = requestAnimationFrame(frame);
      const frameDt = Math.min((now - last) / 1000, 0.1);
      last = now;
      acc += frameDt;
      while (acc >= cfg.DT) {
        acc -= cfg.DT;
        stepScene();
      }
      for (const p of sparks) {
        p.age += frameDt;
        p.x += p.vx * frameDt;
        p.y += p.vy * frameDt;
      }
      sparks = sparks.filter((p) => p.age < p.life);
      const ending = scene.endAt !== null && scene.t >= scene.endAt;
      fade = ending ? Math.max(0, fade - frameDt * 2.5) : Math.min(1, fade + frameDt * 2.5);
      draw(acc / cfg.DT, frameDt);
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
  const caption = (s) => {
    const laps = s.test_laps.toFixed(1);
    const crash = Math.round(s.test_crash_rate * 100);
    return `In training, this generation averaged ${laps} laps in 30 s on unseen tracks and crashed ${crash}% of the time`;
  };

  return (
    <div
      ref={wrapRef}
      className={`relative overflow-hidden bg-black text-white select-none ${tv ? 'w-screen h-screen cursor-none' : 'w-full aspect-video rounded-lg'}`}
      style={{ fontFamily: 'ui-sans-serif, system-ui, sans-serif', textShadow: '0 0 0.6em #04050d, 0 0 0.3em #04050d' }}
    >
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />
      {hud && (
        <>
          <div className="absolute" style={{ left: u(2.4), top: u(1.6) }}>
            <div style={{ fontSize: u(1.15), letterSpacing: '0.28em', opacity: 0.6 }}>
              {hud.kind === 'finale' ? 'EVERY ERA ON ONE TRACK' : 'GENERATION'}
            </div>
            {hud.kind === 'finale' ? (
              <div style={{ fontSize: u(4.6), fontWeight: 700, lineHeight: 1.05, color: hud.color }}>Race across time</div>
            ) : (
              <div style={{ fontSize: u(6.4), fontWeight: 700, lineHeight: 1, color: hud.color, fontVariantNumeric: 'tabular-nums' }}>
                {hud.snap.generation}
                <span style={{ fontSize: u(1.8), fontWeight: 400, opacity: 0.5, color: '#fff' }}> / {hud.maxGen}</span>
              </div>
            )}
          </div>

          <div className="absolute text-right" style={{ right: u(2.4), top: u(1.6), fontVariantNumeric: 'tabular-nums' }}>
            {hud.kind === 'finale' ? (
              <>
                <div style={{ fontSize: u(1.15), letterSpacing: '0.28em', opacity: 0.6 }}>LAPS · {Math.ceil(hud.left)} S LEFT</div>
                <div style={{ marginTop: u(0.5) }}>
                  {hud.board.map((b) => (
                    <div key={b.generation} className="flex items-center justify-end" style={{ fontSize: u(1.45), lineHeight: 1.45, gap: u(0.7), opacity: b.alive ? 1 : 0.45 }}>
                      <span>Gen {b.generation}</span>
                      <span style={{ width: u(0.9), height: u(0.9), borderRadius: '50%', background: b.color, display: 'inline-block' }} />
                      <span style={{ width: u(6.2), fontWeight: 600 }}>{b.alive ? b.laps.toFixed(2) : 'crashed'}</span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <>
                <div style={{ fontSize: u(1.15), letterSpacing: '0.28em', opacity: 0.6 }}>STILL ON TRACK</div>
                <div style={{ fontSize: u(3.6), fontWeight: 700, lineHeight: 1.1 }}>
                  {hud.alive}
                  <span style={{ fontSize: u(1.8), fontWeight: 400, opacity: 0.5 }}> / {hud.total}</span>
                </div>
                <div style={{ fontSize: u(1.3), opacity: 0.7 }}>furthest: {Math.max(hud.best, 0).toFixed(2)} laps</div>
              </>
            )}
          </div>

          <div className="absolute" style={{ left: u(2.4), right: u(2.4), bottom: u(1.4) }}>
            <div className="flex justify-between items-end" style={{ fontSize: u(1.2), opacity: 0.75, marginBottom: u(0.4) }}>
              <span>
                {hud.kind === 'finale'
                  ? 'One bot from each of eight generations, all on the same new track'
                  : caption(hud.snap)}
              </span>
              <span style={{ opacity: 0.7, whiteSpace: 'nowrap', marginLeft: u(2) }}>laps per 30 s, by generation →</span>
            </div>
            <div style={{ height: u(4.2) }}>
              <HudCurve history={data.history} current={hud.kind === 'finale' ? hud.maxGen : hud.snap.generation} color={hud.color} />
            </div>
          </div>

          {!tv && (
            <div className="absolute flex" style={{ left: '50%', transform: 'translateX(-50%)', top: u(1.4), gap: u(0.6) }}>
              <button type="button" onClick={() => skipRef.current(-1)} className="rounded bg-white/10 hover:bg-white/25" style={{ fontSize: u(1.2), padding: `${u(0.3)} ${u(0.9)}` }} aria-label="Previous scene">←</button>
              <button type="button" onClick={() => skipRef.current(1)} className="rounded bg-white/10 hover:bg-white/25" style={{ fontSize: u(1.2), padding: `${u(0.3)} ${u(0.9)}` }} aria-label="Next scene">→</button>
            </div>
          )}
        </>
      )}
    </div>
  );
}

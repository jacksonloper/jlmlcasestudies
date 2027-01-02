// The looping show for Case Study 7: hunters and runners from successive
// generations play live rounds in freshly generated arenas.
//
// Everything that moves is simulated here, in the browser, with sim.js. The
// only recorded numbers on screen are test results from the training run
// (the curve along the bottom and the caption above it).
import { useEffect, useRef, useState } from 'react';
import { makeRng, makeWorld, runnersLeft, stepWorld } from './sim.js';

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

// Saved weights in the form sim.js expects: a plain array for the local-sensing
// network, or a tagged object for the all-seeing attention network.
function asNetwork(data, weights) {
  const w = Float32Array.from(weights);
  return data.policy ? { kind: data.policy.KIND.toLowerCase(), dims: data.policy, w } : w;
}

// The scenes of one loop: one per era, then two where the teams come from different eras.
function buildScenes(snapshots, fishy) {
  const stride = Math.max(1, Math.ceil((snapshots.length - 1) / (MAX_ERA_SCENES - 1)));
  const last = snapshots.length - 1;
  const eras = [];
  for (let i = 0; i < last; i += stride) eras.push(i);
  eras.push(last);
  // the first era after the untrained one
  const early = eras[Math.min(1, eras.length - 1)];
  // against hand-written fish there is no second learner to time-travel with;
  // end on the hand-written hunters instead, for comparison
  if (fishy) return [...eras.map((i) => ({ kind: 'era', hunter: i, runner: i })), { kind: 'chase', hunter: last, runner: last }];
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

export default function TagShow({ data, tv = false }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const skipRef = useRef(() => {});
  const [hud, setHud] = useState(null);

  useEffect(() => {
    const cfg = data.config;
    const snapshots = data.snapshots.map((s) => ({
      ...s,
      hunter: asNetwork(data, s.hunter),
      runner: data.fish ? { kind: 'fish', rules: data.fish } : asNetwork(data, s.runner),
    }));
    const scenes = buildScenes(snapshots, Boolean(data.fish));
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const staticLayer = document.createElement('canvas');
    const rng = makeRng((Date.now() ^ (Math.random() * 2 ** 32)) >>> 0);
    const sprites = [glowSprite(HUNTER), glowSprite(RUNNER)];
    const nh = cfg.N_HUNTERS;
    const roundSeconds = cfg.EPISODE_STEPS * cfg.DT;

    let W = 0;
    let H = 0;
    let scale = 1;
    let ox = 0;
    let oy = 0;
    const sx = (x) => ox + x * scale;
    const sy = (y) => oy + y * scale;

    let scene = null;
    let sceneIndex = -1;
    let sparks = [];
    let rings = [];
    let fade = 0;
    let raf = 0;
    let last = performance.now();
    let acc = 0;
    let hudClock = 0;
    let lx = null; // positions as drawn this frame
    let ly = null;
    let trail = null; // per agent, the last TRAIL_STEPS positions (newest last)

    function drawStatic() {
      const g = staticLayer.getContext('2d');
      const bg = g.createRadialGradient(W / 2, H / 2, 0, W / 2, H / 2, Math.max(W, H) * 0.7);
      bg.addColorStop(0, '#0d1330');
      bg.addColorStop(1, '#04050d');
      g.fillStyle = bg;
      g.fillRect(0, 0, W, H);
      if (!scene) return;
      const x0 = sx(0);
      const y0 = sy(0);
      const w = cfg.ARENA_W * scale;
      const h = cfg.ARENA_H * scale;
      // arena floor with a faint grid
      g.fillStyle = '#080b1e';
      g.fillRect(x0, y0, w, h);
      g.save();
      g.beginPath();
      g.rect(x0, y0, w, h);
      g.clip();
      g.strokeStyle = 'rgba(120,140,255,0.06)';
      g.lineWidth = 1;
      g.beginPath();
      for (let x = 0; x <= cfg.ARENA_W + 1e-6; x += 0.2) { g.moveTo(sx(x), y0); g.lineTo(sx(x), y0 + h); }
      for (let y = 0; y <= cfg.ARENA_H + 1e-6; y += 0.2) { g.moveTo(x0, sy(y)); g.lineTo(x0 + w, sy(y)); }
      g.stroke();
      // obstacles: soft halo, dark body, bright rim
      for (const o of scene.world.obstacles) {
        const halo = g.createRadialGradient(sx(o.x), sy(o.y), o.r * scale, sx(o.x), sy(o.y), (o.r + 0.09) * scale);
        halo.addColorStop(0, 'rgba(110,130,255,0.22)');
        halo.addColorStop(1, 'rgba(110,130,255,0)');
        g.fillStyle = halo;
        g.beginPath();
        g.arc(sx(o.x), sy(o.y), (o.r + 0.09) * scale, 0, 2 * Math.PI);
        g.fill();
      }
      for (const o of scene.world.obstacles) {
        g.fillStyle = '#141a3f';
        g.beginPath();
        g.arc(sx(o.x), sy(o.y), o.r * scale, 0, 2 * Math.PI);
        g.fill();
      }
      g.strokeStyle = 'rgba(150,175,255,0.85)';
      g.lineWidth = Math.max(2, scale * 0.006);
      for (const o of scene.world.obstacles) {
        g.beginPath();
        g.arc(sx(o.x), sy(o.y), o.r * scale, 0, 2 * Math.PI);
        g.stroke();
      }
      g.restore();
      // walls
      g.strokeStyle = 'rgba(90,120,255,0.18)';
      g.lineWidth = Math.max(8, scale * 0.03);
      g.strokeRect(x0, y0, w, h);
      g.strokeStyle = 'rgba(150,175,255,0.9)';
      g.lineWidth = Math.max(2, scale * 0.006);
      g.strokeRect(x0, y0, w, h);
    }

    function resize() {
      const r = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2, 2560 / Math.max(r.width, 1));
      W = Math.max(2, Math.round(r.width * dpr));
      H = Math.max(2, Math.round(r.height * dpr));
      for (const c of [canvas, staticLayer]) {
        c.width = W;
        c.height = H;
      }
      // the arena sits between the title (top) and the curve (bottom)
      scale = Math.min((W * 0.96) / cfg.ARENA_W, (H * 0.69) / cfg.ARENA_H);
      ox = W / 2 - (cfg.ARENA_W * scale) / 2;
      oy = H * 0.515 - (cfg.ARENA_H * scale) / 2;
      wrap.style.setProperty('--u', `${r.width / 100}px`);
      drawStatic();
    }

    function pushHud() {
      const s = scenes[sceneIndex];
      setHud({
        kind: s.kind,
        hunterGen: snapshots[s.hunter].generation,
        runnerGen: snapshots[s.runner].generation,
        snap: snapshots[s.hunter],
        crossLeft: s.kind === 'chase' ? data.baseline.runners_left : data.cross_play?.runners_left[s.hunter][s.runner],
        left: runnersLeft(cfg, scene.world),
        total: cfg.N_RUNNERS,
        time: Math.min(scene.world.steps * cfg.DT, roundSeconds),
      });
    }

    function newScene(index) {
      sceneIndex = ((index % scenes.length) + scenes.length) % scenes.length;
      const s = scenes[sceneIndex];
      const hunters = s.kind === 'chase' ? { kind: 'chase', rules: data.chase } : snapshots[s.hunter].hunter;
      scene = { world: makeWorld(cfg, rng, hunters, snapshots[s.runner].runner), endAt: null };
      lx = Float32Array.from(scene.world.x);
      ly = Float32Array.from(scene.world.y);
      trail = Array.from({ length: scene.world.n }, () => []);
      sparks = [];
      rings = [];
      fade = 0;
      drawStatic();
      pushHud();
    }

    function stepScene() {
      const world = scene.world;
      if (world.steps >= cfg.EPISODE_STEPS || scene.endAt !== null) {
        // the round is over: everyone holds position until the scene fades
        world.px.set(world.x);
        world.py.set(world.y);
        world.pheading.set(world.heading);
      } else {
        for (let i = 0; i < world.n; i++) {
          if (!world.alive[i]) continue;
          trail[i].push(world.x[i], world.y[i]);
          if (trail[i].length > 2 * TRAIL_STEPS) trail[i].splice(0, 2);
        }
        for (const i of stepWorld(cfg, world)) {
          rings.push({ x: world.x[i], y: world.y[i], age: 0 });
          for (let k = 0; k < 14; k++) {
            const a = rng() * 2 * Math.PI;
            const sp = 0.1 + rng() * 0.45;
            sparks.push({ x: world.x[i], y: world.y[i], vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, life: 0.5 + rng() * 0.5, age: 0 });
          }
        }
      }
      scene.clock = (scene.clock || 0) + cfg.DT;
      if (scene.endAt === null) {
        if (runnersLeft(cfg, world) === 0) scene.endAt = scene.clock + 1.5;
        else if (world.steps >= cfg.EPISODE_STEPS) scene.endAt = scene.clock + 1.2;
      }
    }

    function dart(x, y, h, len) {
      const c = Math.cos(h);
      const s = Math.sin(h);
      ctx.beginPath();
      ctx.moveTo(x + c * len, y + s * len);
      ctx.lineTo(x - c * len * 0.6 - s * len * 0.55, y - s * len * 0.6 + c * len * 0.55);
      ctx.lineTo(x - c * len * 0.6 + s * len * 0.55, y - s * len * 0.6 - c * len * 0.55);
      ctx.closePath();
      ctx.fill();
    }

    function draw(alpha) {
      const world = scene.world;
      const n = world.n;
      for (let i = 0; i < n; i++) {
        lx[i] = world.px[i] + (world.x[i] - world.px[i]) * alpha;
        ly[i] = world.py[i] + (world.y[i] - world.py[i]) * alpha;
      }
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      ctx.drawImage(staticLayer, 0, 0);
      ctx.globalCompositeOperation = 'lighter';
      // trails: each bot's recent path, brightest at the bot
      ctx.lineCap = 'round';
      for (let i = 0; i < n; i++) {
        if (!world.alive[i]) continue;
        const hunter = i < nh;
        const pts = trail[i];
        const m = pts.length / 2;
        const width = Math.max(1.5, scale * (hunter ? 0.014 : 0.007));
        for (let k = 0; k < m; k++) {
          const t = (k + 1) / m;
          const x1 = k + 1 < m ? pts[2 * k + 2] : lx[i];
          const y1 = k + 1 < m ? pts[2 * k + 3] : ly[i];
          ctx.strokeStyle = rgb(hunter ? HUNTER : RUNNER, (hunter ? 0.8 : 0.6) * t * t);
          ctx.lineWidth = width * (0.4 + 0.6 * t);
          ctx.beginPath();
          ctx.moveTo(sx(pts[2 * k]), sy(pts[2 * k + 1]));
          ctx.lineTo(sx(x1), sy(y1));
          ctx.stroke();
        }
      }

      // a faint line from each hunter to the runner nearest to it, if within sight
      ctx.strokeStyle = rgb(HUNTER, 0.22);
      ctx.lineWidth = Math.max(1, scale * 0.003);
      ctx.beginPath();
      for (let h = 0; h < nh; h++) {
        let best = -1;
        let bd = cfg.SIGHT;
        for (let i = nh; i < n; i++) {
          if (!world.alive[i]) continue;
          const d = Math.hypot(lx[i] - lx[h], ly[i] - ly[h]);
          if (d < bd) { bd = d; best = i; }
        }
        if (best >= 0) {
          ctx.moveTo(sx(lx[h]), sy(ly[h]));
          ctx.lineTo(sx(lx[best]), sy(ly[best]));
        }
      }
      ctx.stroke();

      // where runners were tagged
      for (const r of rings) {
        const a = Math.max(0.18, 1 - r.age / 0.8);
        ctx.strokeStyle = rgb(RUNNER, a * 0.8);
        ctx.lineWidth = Math.max(1, scale * 0.004);
        ctx.beginPath();
        ctx.arc(sx(r.x), sy(r.y), scale * (0.015 + Math.min(r.age, 0.8) * 0.05), 0, 2 * Math.PI);
        ctx.stroke();
      }

      // glows
      for (let i = 0; i < n; i++) {
        if (!world.alive[i]) continue;
        const hunter = i < nh;
        const size = scale * (hunter ? 0.24 : 0.11);
        ctx.drawImage(sprites[hunter ? 0 : 1], sx(lx[i]) - size / 2, sy(ly[i]) - size / 2, size, size);
      }
      // bodies
      ctx.globalCompositeOperation = 'source-over';
      for (let i = 0; i < n; i++) {
        if (!world.alive[i]) continue;
        const hunter = i < nh;
        const h = world.pheading[i] + (world.heading[i] - world.pheading[i]) * alpha;
        ctx.fillStyle = hunter ? '#ffd9e0' : '#ffffff';
        dart(sx(lx[i]), sy(ly[i]), h, scale * (hunter ? 0.045 : 0.024));
      }
      // sparks
      ctx.globalCompositeOperation = 'lighter';
      const sr = Math.max(1.5, scale * 0.007);
      for (const p of sparks) {
        ctx.fillStyle = rgb(HUNTER, 1 - p.age / p.life);
        ctx.fillRect(sx(p.x) - sr / 2, sy(p.y) - sr / 2, sr, sr);
      }
      ctx.globalCompositeOperation = 'source-over';
      if (fade < 1) {
        ctx.fillStyle = `rgba(4,5,13,${1 - fade})`;
        ctx.fillRect(0, 0, W, H);
      }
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
  // evolution strategies counts generations; PPO counts updates to the network
  const stepWord = data.training.method === 'ppo' ? 'update' : 'generation';
  const prey = data.fish ? 'fish' : 'runners';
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
                <div style={label}>{stepWord.toUpperCase()}</div>
                <div style={{ fontSize: u(5.2), fontWeight: 700, lineHeight: 1, fontVariantNumeric: 'tabular-nums' }}>
                  {hud.hunterGen}
                  <span style={{ fontSize: u(1.7), fontWeight: 400, opacity: 0.5 }}> / {maxGen}</span>
                </div>
              </>
            ) : hud.kind === 'chase' ? (
              <>
                <div style={label}>FOR COMPARISON</div>
                <div style={{ fontSize: u(2.1), fontWeight: 700, lineHeight: 1.25 }}>
                  <div style={{ color: hunterColor }}>Hand-written hunters</div>
                  <div style={{ fontWeight: 400, opacity: 0.7 }}>each chases the nearest fish</div>
                </div>
              </>
            ) : (
              <>
                <div style={label}>TIME TRAVEL</div>
                <div style={{ fontSize: u(2.1), fontWeight: 700, lineHeight: 1.25 }}>
                  <div style={{ color: hunterColor }}>Hunters from {stepWord} {hud.hunterGen}</div>
                  <div style={{ color: runnerColor }}>
                    <span style={{ opacity: 0.6, fontWeight: 400, color: '#fff' }}>vs </span>
                    runners from {stepWord} {hud.runnerGen}
                  </div>
                </div>
              </>
            )}
          </div>

          <div className="absolute text-right" style={{ right: u(2.4), top: u(1.3), fontVariantNumeric: 'tabular-nums' }}>
            <div style={label}>{prey.toUpperCase()} LEFT</div>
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
              <span style={{ color: runnerColor }}>{hud.total} {prey}</span>
            </div>
          </div>

          <div className="absolute" style={{ left: u(2.4), right: u(2.4), bottom: u(1.2) }}>
            <div className="flex justify-between items-end" style={{ fontSize: u(1.2), opacity: 0.8, marginBottom: u(0.4) }}>
              <span>
                {hud.kind === 'era'
                  ? `In training tests, ${(hud.snap.runners_left * hud.total).toFixed(1)} of ${hud.total} ${prey} lasted the round at this ${stepWord}`
                  : `In the test after training, ${(hud.crossLeft * hud.total).toFixed(1)} of ${hud.total} ${prey} lasted the round ${hud.kind === 'chase' ? 'against these hunters' : 'in this match-up'}`}
              </span>
              <span style={{ opacity: 0.75, whiteSpace: 'nowrap', marginLeft: u(2) }}>{prey} left after a round, by {stepWord} →</span>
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

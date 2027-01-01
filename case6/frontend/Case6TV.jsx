import { useEffect, useRef, useState } from 'react';
import { DARK, drawCreature } from './creature';

// Full-screen view of the haiku run for a TV: the creature walks each round, then the four haiku
// written after that round appear in the corners nearest their limbs. Loops forever.
const CORNERS = {
  FL: { pos: { left: '5vw', top: '9vh' }, align: 'left', name: 'front left' },
  FR: { pos: { right: '5vw', top: '9vh' }, align: 'right', name: 'front right' },
  BL: { pos: { left: '5vw', bottom: '9vh' }, align: 'left', name: 'back left' },
  BR: { pos: { right: '5vw', bottom: '9vh' }, align: 'right', name: 'back right' },
};
const ORDER = ['FL', 'FR', 'BL', 'BR'];
const WALK_MS = 10000;
const STAGGER_MS = 1400; // gap between haiku appearing
const READ_MS = 15000; // time the haiku stay up
const FADE_MS = 1500;
const LAST_HOLD_MS = 5000; // after the final round, which has no haiku
const SERIF = 'Georgia, "Iowan Old Style", "Times New Roman", serif';
const signed = (x) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(2)}`;

export default function Case6TV() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [round, setRound] = useState(1);
  const [shown, setShown] = useState(0); // how many haiku are visible; -1 while fading out
  const canvasRef = useRef(null);
  const distRef = useRef(null);
  const clock = useRef({ t: 0, last: 0, paused: false });

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}case6/data/haiku.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    const key = (e) => {
      if (e.key === ' ') clock.current.paused = !clock.current.paused;
      if (e.key === 'ArrowRight') clock.current.skip = 1;
      if (e.key === 'ArrowLeft') clock.current.skip = -1;
      if (e.key === 'f') {
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen?.();
      }
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, []);

  useEffect(() => {
    if (!data) return undefined;
    const cv = canvasRef.current;
    const g = cv.getContext('2d');
    const run = data.rounds[round - 1];
    const F = run.frames;
    const n = data.rounds.length;
    const c = clock.current;
    c.t = 0;
    c.last = 0;
    c.skip = 0;
    let raf;
    let visible = 0;
    const total = run.haiku ? WALK_MS + 4 * STAGGER_MS + READ_MS + FADE_MS : WALK_MS + LAST_HOLD_MS;
    const fit = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.round(window.innerWidth * dpr);
      cv.height = Math.round(window.innerHeight * dpr);
    };
    fit();
    window.addEventListener('resize', fit);
    const tick = (ts) => {
      const dt = c.last ? Math.min(100, ts - c.last) : 0;
      c.last = ts;
      if (!c.paused) c.t += dt;
      if (c.skip) {
        setShown(0);
        setRound(((round - 1 + c.skip + n) % n) + 1);
        return;
      }
      const k = Math.min(F.length - 1, Math.floor(c.t / 40));
      drawCreature(g, cv, F, k, { theme: DARK, S: cv.height * 0.36, horizon: 0.64, reach: [12, 9], labels: false });
      if (distRef.current) distRef.current.textContent = `${signed(k === F.length - 1 ? run.distance : F[k][0][0])} m`;
      let want = 0;
      if (run.haiku && c.t > WALK_MS) {
        want = c.t > total - FADE_MS ? -1 : Math.min(4, 1 + Math.floor((c.t - WALK_MS) / STAGGER_MS));
      }
      if (want !== visible) {
        visible = want;
        setShown(want);
      }
      if (c.t >= total) {
        setShown(0);
        setRound((round % n) + 1);
        return;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', fit);
    };
  }, [data, round]);

  const run = data ? data.rounds[round - 1] : null;

  return (
    <div style={{ position: 'fixed', inset: 0, background: '#111110', color: '#efefef', overflow: 'hidden', cursor: 'none' }}>
      <canvas ref={canvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }} />
      {/* soft edges so the floor grid fades out behind the haiku */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background: 'radial-gradient(ellipse 46% 52% at 50% 58%, rgba(17,17,16,0) 55%, rgba(17,17,16,0.93) 100%)',
        }}
      />
      {error && <p style={{ position: 'absolute', left: '5vw', top: '9vh' }}>Could not load: {error}</p>}
      {run && (
        <>
          <div style={{ position: 'absolute', top: '5vh', left: 0, right: 0, textAlign: 'center', fontSize: '1.5vw', letterSpacing: '0.25em', color: '#9c9c9c' }}>
            {data.rounds.map((r) => (
              <span key={r.round} style={{ color: r.round === round ? '#efefef' : '#4a4a47', margin: '0 0.35em' }}>
                {r.round}
              </span>
            ))}
          </div>
          <div
            ref={distRef}
            style={{
              position: 'absolute',
              bottom: '5vh',
              left: 0,
              right: 0,
              textAlign: 'center',
              fontSize: '3.4vw',
              fontWeight: 300,
              fontVariantNumeric: 'tabular-nums',
            }}
          />
          {run.haiku &&
            ORDER.map((l, i) => {
              const h = run.haiku[l];
              const c = CORNERS[l];
              const on = shown > i;
              return (
                <div
                  key={`${round}${l}`}
                  style={{
                    position: 'absolute',
                    ...c.pos,
                    width: '40vw',
                    textAlign: c.align,
                    opacity: on ? 1 : 0,
                    transform: on ? 'none' : 'translateY(1vh)',
                    transition: `opacity ${FADE_MS}ms ease, transform ${FADE_MS}ms ease`,
                  }}
                >
                  <div style={{ fontSize: '1.05vw', letterSpacing: '0.22em', textTransform: 'uppercase', color: '#9c9c9c', marginBottom: '1.4vh' }}>
                    {c.name}
                    {!h.posted && ' · blocked by the censor'}
                  </div>
                  {h.text.split('\n').map((ln, j) => (
                    <div key={j} style={{ fontFamily: SERIF, fontSize: '2.2vw', height: '3.3vw', lineHeight: '3.3vw', whiteSpace: 'pre' }}>
                      {h.posted ? (
                        ln
                      ) : (
                        <span
                          style={{
                            display: 'inline-block',
                            verticalAlign: 'middle',
                            height: '1.7vw',
                            width: `${ln.length * 0.98}vw`,
                            background: '#3a3a37',
                            borderRadius: '0.3vw',
                          }}
                        />
                      )}
                    </div>
                  ))}
                </div>
              );
            })}
        </>
      )}
    </div>
  );
}

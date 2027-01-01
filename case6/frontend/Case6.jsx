import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { drawCreature } from './creature';

const LIMB_NAMES = { FL: 'Front left', FR: 'Front right', BL: 'Back left', BR: 'Back right' };
const BLUE = '#257de0';
const INK = '#191919';
const MUTED = '#6b7280';
const GRID = '#e5e7eb';

// The five stages the ten rounds fall into. `show` is the round whose author reports are quoted.
const STAGES = [
  {
    id: 'converge',
    rounds: [1],
    show: 1,
    title: 'Stage 1 · Blind agreement',
    text:
      'With no results to look at and no way to talk, all four authors had to guess what the others would do. ' +
      'All four picked the same thing: a trot at 2 steps per second, timed off the shared clock, with the ' +
      'front-left and back-right legs moving together and the other diagonal half a cycle later. The gait was in ' +
      'step from the first frame. It was also unstable: the creature reached 1.67 m, leaned onto its front-left ' +
      'corner and rolled onto its back at 5.4 s.',
  },
  {
    id: 'peak',
    rounds: [2],
    show: 2,
    title: 'Stage 2 · Independent fixes add up',
    text:
      'Every author read the same report, kept the shared timing, and added balance feedback to its own leg. ' +
      'Several deliberately kept their corrections small in case the others did the same. The four small fixes ' +
      'summed to about the right amount: the creature stayed upright for the full 10 seconds and walked 4.20 m. ' +
      'This was the best round of the experiment.',
  },
  {
    id: 'overcorrect',
    rounds: [3, 4, 5],
    show: 4,
    title: 'Stage 3 · Everyone fixes the same problem at once',
    text:
      'Round 2 ended with the creature turned to the left, so in round 3 all four authors strengthened their ' +
      'steering. It walked further along the ground than before but at an angle, ending 5.75 m off to the side. ' +
      'In round 4 all four strengthened steering again, each reasoning that its own correction had been too weak. ' +
      'The creature ran straighter and faster, then flipped at 5.3 s. In round 5 all four calmed down ' +
      'together, and it flipped at 2.2 s. Each author knew the others were changing too. None could know by how much.',
  },
  {
    id: 'retreat',
    rounds: [6, 7],
    show: 7,
    title: 'Stage 4 · Retreats that do not line up',
    text:
      'The authors independently concluded that round 2 was the place to go back to, but not in the same round and ' +
      'not in the same way. In round 6 three of them reverted with a small addition each, while the back-left leg ' +
      'only moved part of the way; the creature flipped at 3.0 s. In round 7 the back-left leg made an exact revert, ' +
      'just as two of the others, seeing that their revert had failed, moved on to new ideas. The four round-2 ' +
      'controllers never ran together again.',
  },
  {
    id: 'diverge',
    rounds: [8, 9, 10],
    show: 10,
    title: 'Stage 5 · Four different theories',
    text:
      'By now each author had its own explanation for the failures, usually centred on its own corner of the ' +
      'body: a foot landing too early, a foot acting as a brake, a rear corner riding too high, a foot pointing ' +
      'away from the floor. The fixes no longer matched. The creature stayed upright in round 8 but walked ' +
      'backward, and flipped in rounds 9 and 10. In the final round two legs returned to their round-2 ' +
      'code (one exactly, one with an added fallback) and two returned to round 8. It finished at 0.82 m, on its back.',
  },
];

const stageOf = (round) => STAGES.findIndex((s) => s.rounds.includes(round));
const signed = (x, d = 2) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`;

function ScoreChart({ rounds, selected, onSelect }) {
  const W = 860;
  const H = 300;
  const left = 44;
  const top = 44;
  const bottom = 56;
  const max = 5;
  const min = -2;
  const plotH = H - top - bottom;
  const y = (v) => top + ((max - v) / (max - min)) * plotH;
  const slot = (W - left - 8) / rounds.length;
  const bw = 40;
  const bands = STAGES.map((s, i) => ({
    x: left + (s.rounds[0] - 1) * slot,
    w: s.rounds.length * slot,
    i,
  }));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Forward distance in each round">
      {bands.map((b) => (
        <g key={b.i}>
          <rect x={b.x + 2} y={top - 26} width={b.w - 4} height={plotH + 26} fill={b.i % 2 ? '#f9fafb' : '#f3f4f6'} rx="4" />
          <text x={b.x + b.w / 2} y={top - 10} textAnchor="middle" fontSize="12" fill={MUTED}>
            Stage {b.i + 1}
          </text>
        </g>
      ))}
      {[-2, 0, 2, 4].map((v) => (
        <g key={v}>
          <line x1={left} x2={W - 8} y1={y(v)} y2={y(v)} stroke={v === 0 ? '#9ca3af' : GRID} strokeWidth="1" />
          <text x={left - 6} y={y(v) + 4} textAnchor="end" fontSize="12" fill={MUTED}>
            {v} m
          </text>
        </g>
      ))}
      {rounds.map((r, i) => {
        const cx = left + i * slot + slot / 2;
        const y0 = y(0);
        const y1 = y(r.distance);
        const up = r.distance >= 0;
        const h = Math.max(2, Math.abs(y1 - y0));
        const on = selected === r.round;
        return (
          <g key={r.round} onClick={() => onSelect(r.round)} style={{ cursor: 'pointer' }}>
            <title>{`Round ${r.round}: ${signed(r.distance)} m${r.flip_t ? `, flipped at ${r.flip_t.toFixed(1)} s` : ', stayed upright'}`}</title>
            <rect x={cx - slot / 2} y={top} width={slot} height={plotH + bottom} fill="transparent" />
            <rect
              x={cx - bw / 2}
              y={up ? y1 : y0}
              width={bw}
              height={h}
              rx="4"
              fill={BLUE}
              opacity={on ? 1 : 0.55}
            />
            <text x={cx} y={up ? y1 - 6 : y1 + 16} textAnchor="middle" fontSize="13" fontWeight={on ? 600 : 400} fill={INK}>
              {signed(r.distance)}
            </text>
            <text x={cx} y={H - 30} textAnchor="middle" fontSize="13" fontWeight={on ? 600 : 400} fill={INK}>
              {r.round}
            </text>
            <text x={cx} y={H - 13} textAnchor="middle" fontSize="11" fill={MUTED}>
              {r.flip_t ? `flipped ${r.flip_t.toFixed(1)} s` : 'upright'}
            </text>
          </g>
        );
      })}
      <text x={left} y={H - 30} textAnchor="end" fontSize="12" fill={MUTED} dx="-6">
        Round
      </text>
    </svg>
  );
}

// Top-down path of the torso in each round, all at the same scale.
function PathGrid({ rounds, selected, onSelect }) {
  const S = 10; // px per metre
  const W = 130;
  const H = 130;
  const ox = W / 2;
  const oy = 84;
  const pt = (p) => `${(ox - p[1] * S).toFixed(1)},${(oy - p[0] * S).toFixed(1)}`;
  return (
    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
      {rounds.map((r) => {
        const pts = r.frames.filter((_, i) => i % 3 === 0).map((f) => pt(f[0]));
        const end = r.frames[r.frames.length - 1][0];
        const on = selected === r.round;
        return (
          <button
            key={r.round}
            onClick={() => onSelect(r.round)}
            className={`border rounded-lg text-left bg-white ${on ? 'border-blue-500 ring-1 ring-blue-500' : 'border-gray-200 hover:border-gray-400'}`}
          >
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full block">
              <line x1={ox} x2={ox} y1={8} y2={H - 8} stroke={GRID} />
              <line x1={8} x2={W - 8} y1={oy} y2={oy} stroke={GRID} />
              <line x1={8} x2={W - 8} y1={oy - 4 * S} y2={oy - 4 * S} stroke={GRID} strokeDasharray="3 3" />
              <text x={W - 8} y={oy - 4 * S - 3} textAnchor="end" fontSize="9" fill={MUTED}>
                4 m
              </text>
              <polyline points={pts.join(' ')} fill="none" stroke={BLUE} strokeWidth="2" strokeLinejoin="round" />
              <circle cx={ox} cy={oy} r="3" fill="#fff" stroke={INK} strokeWidth="1.5" />
              <circle cx={ox - end[1] * S} cy={oy - end[0] * S} r="3.5" fill={BLUE} stroke="#fff" strokeWidth="1.5" />
            </svg>
            <div className="px-2 pb-2 text-xs text-gray-600">
              <span className="font-medium text-gray-900">Round {r.round}</span> · {signed(r.distance)} m
            </div>
          </button>
        );
      })}
    </div>
  );
}

function SimilarityTable({ data }) {
  const shade = (v) => {
    const t = Math.max(0, (v - 0.25) / 0.75);
    return `rgba(37,125,224,${(0.08 + 0.82 * t).toFixed(2)})`;
  };
  return (
    <div className="overflow-x-auto">
      <table className="text-sm border-separate" style={{ borderSpacing: 2 }}>
        <thead>
          <tr>
            <th className="text-left font-normal text-gray-500 pr-3">Round</th>
            {data.rounds.map((r) => (
              <th key={r.round} className="font-normal text-gray-500 w-14 text-center">
                {r.round}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.limbs.map((l) => (
            <tr key={l}>
              <td className="pr-3 text-gray-700 whitespace-nowrap">{LIMB_NAMES[l]}</td>
              {data.rounds.map((r) => {
                const v = r.similarity_to_round2[l];
                return (
                  <td
                    key={r.round}
                    className="text-center rounded h-9 tabular-nums"
                    style={{ background: shade(v), color: v >= 0.95 ? '#fff' : INK, fontWeight: v === 1 ? 600 : 400 }}
                  >
                    {Math.round(v * 100)}
                  </td>
                );
              })}
            </tr>
          ))}
          <tr>
            <td className="pr-3 text-gray-500 pt-1">Distance</td>
            {data.rounds.map((r) => (
              <td key={r.round} className="text-center text-gray-500 text-xs pt-1 tabular-nums">
                {signed(r.distance)}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function runsOf(samples) {
  const runs = [];
  let start = -1;
  samples.forEach((c, i) => {
    if (c && start < 0) start = i;
    if (!c && start >= 0) {
      runs.push([start, i]);
      start = -1;
    }
  });
  if (start >= 0) runs.push([start, samples.length]);
  return runs;
}

function Replay({ data, round, onSelect }) {
  const run = data.rounds.find((r) => r.round === round);
  const canvasRef = useRef(null);
  const headRef = useRef(null);
  const labelRef = useRef(null);
  const state = useRef({ fi: 0, playing: true, last: 0 });
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    const cv = canvasRef.current;
    const g = cv.getContext('2d');
    const F = run.frames;
    let raf;
    const draw = () => {
      const st = state.current;
      const k = Math.min(Math.floor(st.fi), F.length - 1);
      const p = F[k][0];
      drawCreature(g, cv, F, k);
      if (headRef.current) {
        const x = 40 + (k / 250) * 800;
        headRef.current.setAttribute('x1', x);
        headRef.current.setAttribute('x2', x);
      }
      if (labelRef.current) {
        labelRef.current.textContent = `t = ${(k / 25).toFixed(1)} s · x = ${signed(p[0])} m`;
      }
    };
    const tick = (ts) => {
      const st = state.current;
      const dt = Math.min(100, ts - st.last);
      st.last = ts;
      if (st.playing) {
        st.fi += dt / 40;
        // Hold the last frame for a second, then move on to the next round (wrapping to round 1).
        if (st.fi >= F.length + 25 && !st.done) {
          st.done = true;
          const i = data.rounds.findIndex((r) => r.round === round);
          onSelect(data.rounds[(i + 1) % data.rounds.length].round);
        }
      }
      draw();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [run, round, data.rounds, onSelect]);

  const toggle = () => {
    state.current.playing = !state.current.playing;
    setPlaying(state.current.playing);
  };
  const seek = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    const f = ((e.clientX - box.left) / box.width) * 860;
    state.current.fi = Math.max(0, Math.min(249, ((f - 40) / 800) * 250));
  };

  return (
    <div>
      <div className="flex flex-wrap gap-1 mb-3">
        {data.rounds.map((r) => (
          <button
            key={r.round}
            onClick={() => onSelect(r.round)}
            className={`px-3 py-1 rounded text-sm border ${r.round === round ? 'bg-gray-900 text-white border-gray-900' : 'bg-white text-gray-700 border-gray-300 hover:border-gray-500'}`}
          >
            Round {r.round}
          </button>
        ))}
      </div>
      <canvas ref={canvasRef} width="1760" height="820" className="w-full border border-gray-200 rounded-lg bg-white" />
      <div className="flex items-center gap-3 mt-2 text-sm text-gray-600">
        <button onClick={toggle} className="px-3 py-1 rounded border border-gray-300 hover:border-gray-500 text-gray-800">
          {playing ? 'Pause' : 'Play'}
        </button>
        <span ref={labelRef} className="tabular-nums" />
        <span className="ml-auto">
          Round {round}: {signed(run.distance)} m
          {run.flip_t ? `, flipped at ${run.flip_t.toFixed(1)} s` : ', stayed upright'}
          {run.cargo === 'pole' && (run.lost_t === null ? ', pole stayed up' : `, pole fell at ${run.lost_t.toFixed(1)} s`)}
          {run.cargo === 'dish' && (run.lost_t === null ? ', ball stayed in' : `, ball lost at ${run.lost_t.toFixed(1)} s`)}
        </span>
      </div>
      <svg viewBox="0 0 860 118" className="w-full mt-3 cursor-pointer" onClick={seek} role="img" aria-label="Foot contact over time">
        {data.limbs.map((l, i) => (
          <g key={l}>
            <text x="34" y={17 + i * 22} textAnchor="end" fontSize="12" fill={MUTED}>
              {l}
            </text>
            <rect x="40" y={6 + i * 22} width="800" height="16" fill="#f3f4f6" rx="2" />
            {runsOf(run.contact[l]).map(([a, b]) => (
              <rect key={a} x={40 + (a / 250) * 800} y={6 + i * 22} width={Math.max(1, ((b - a) / 250) * 800)} height="16" fill={BLUE} />
            ))}
          </g>
        ))}
        {[0, 2, 4, 6, 8, 10].map((t) => (
          <text key={t} x={40 + t * 80} y="110" textAnchor="middle" fontSize="11" fill={MUTED}>
            {t} s
          </text>
        ))}
        <line ref={headRef} x1="40" x2="40" y1="2" y2="96" stroke={INK} strokeWidth="2" />
      </svg>
      <p className="text-xs text-gray-500">
        Rounds play one after another. Blue = that foot is on the ground. A pole or ball, when carried, is orange and turns grey once lost. Click the strip to jump to a time. Front-left and back-right should move
        together, with the other pair filling the gaps.
      </p>
    </div>
  );
}

function Reports({ run, limbs }) {
  const [open, setOpen] = useState(null);
  return (
    <div className="grid sm:grid-cols-2 gap-3">
      {limbs.map((l) => (
        <div key={l} className="border border-gray-200 rounded-lg p-3">
          <div className="flex justify-between items-baseline mb-1">
            <span className="text-sm font-medium text-gray-900">{LIMB_NAMES[l]}</span>
            <button className="text-xs text-blue-600 hover:text-blue-800" onClick={() => setOpen(open === l ? null : l)}>
              {open === l ? 'Hide code' : 'Show code'}
            </button>
          </div>
          <p className="text-sm text-gray-700">“{run.reports[l]}”</p>
          {open === l && (
            <pre className="mt-2 text-xs bg-gray-50 border border-gray-200 rounded p-2 overflow-auto max-h-96">{run.code[l]}</pre>
          )}
        </div>
      ))}
    </div>
  );
}


const ORANGE = '#f47230';

// Both runs side by side: first run (no channel) in blue, haiku run in orange.
function CompareChart({ first, second, selected, onSelect }) {
  const W = 860;
  const H = 320;
  const left = 44;
  const top = 40;
  const bottom = 40;
  const max = 9;
  const min = -2;
  const plotH = H - top - bottom;
  const y = (v) => top + ((max - v) / (max - min)) * plotH;
  const slot = (W - left - 8) / first.length;
  const bw = 24;
  const bestOf = (rs) => rs.reduce((a, b) => (b.distance > a.distance ? b : a)).round;
  const series = [
    { rs: first, col: BLUE, dx: -bw / 2 - 1, name: 'No channel', best: bestOf(first) },
    { rs: second, col: ORANGE, dx: bw / 2 + 1, name: 'Haiku channel', best: bestOf(second) },
  ];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Forward distance by round, both runs">
      {series.map((s, i) => (
        <g key={s.name} transform={`translate(${left + i * 130}, 14)`}>
          <rect width="12" height="12" rx="3" fill={s.col} />
          <text x="18" y="11" fontSize="13" fill={INK}>
            {s.name}
          </text>
        </g>
      ))}
      {[-2, 0, 2, 4, 6, 8].map((v) => (
        <g key={v}>
          <line x1={left} x2={W - 8} y1={y(v)} y2={y(v)} stroke={v === 0 ? '#9ca3af' : GRID} strokeWidth="1" />
          <text x={left - 6} y={y(v) + 4} textAnchor="end" fontSize="12" fill={MUTED}>
            {v} m
          </text>
        </g>
      ))}
      {first.map((r, i) => {
        const cx = left + i * slot + slot / 2;
        const on = selected === r.round;
        return (
          <g key={r.round} onClick={() => onSelect(r.round)} style={{ cursor: 'pointer' }}>
            <rect x={cx - slot / 2} y={top} width={slot} height={plotH + bottom} fill={on ? '#f3f4f6' : 'transparent'} rx="4" />
            {series.map((s) => {
              const d = s.rs[i].distance;
              const y0 = y(0);
              const y1 = y(d);
              const label = s.best === r.round || r.round === 10;
              return (
                <g key={s.name}>
                  <title>{`Round ${r.round}, ${s.name.toLowerCase()}: ${signed(d)} m${s.rs[i].flip_t ? ', flipped over' : ', upright'}`}</title>
                  <rect x={cx + s.dx - bw / 2} y={Math.min(y0, y1)} width={bw} height={Math.max(2, Math.abs(y1 - y0))} rx="3" fill={s.col} />
                  {label && (
                    <text
                      x={cx + s.dx + (s.dx < 0 ? bw / 2 : -bw / 2)}
                      y={d >= 0 ? y1 - 5 : y1 + 14}
                      textAnchor={s.dx < 0 ? 'end' : 'start'}
                      fontSize="12"
                      fill={INK}
                    >
                      {signed(d)}
                    </text>
                  )}
                </g>
              );
            })}
            <text x={cx} y={H - 14} textAnchor="middle" fontSize="13" fontWeight={on ? 600 : 400} fill={INK}>
              {r.round}
            </text>
          </g>
        );
      })}
      <text x={left - 6} y={H - 14} textAnchor="end" fontSize="12" fill={MUTED}>
        Round
      </text>
    </svg>
  );
}

// The four haiku written after one round, with the censor's verdict on each.
function HaikuBoard({ run, limbs }) {
  if (!run.haiku) {
    return <p className="text-sm text-gray-500">No haiku were written after the final round: there was no later round to use them in.</p>;
  }
  return (
    <div className="grid sm:grid-cols-2 gap-3">
      {limbs.map((l) => {
        const h = run.haiku[l];
        return (
          <div key={l} className={`border rounded-lg p-4 ${h.posted ? 'border-gray-200' : 'border-gray-200 bg-gray-50'}`}>
            <div className="flex justify-between items-baseline mb-2">
              <span className="text-sm font-medium text-gray-900">{LIMB_NAMES[l]}</span>
              <span className={`text-xs px-2 py-0.5 rounded ${h.posted ? 'bg-gray-100 text-gray-700' : 'bg-gray-800 text-white'}`}>
                {h.posted ? 'Posted' : 'Blocked'}
              </span>
            </div>
            <p className={`whitespace-pre-line text-lg leading-snug ${h.posted ? 'text-gray-900' : 'text-gray-500'}`} style={{ fontFamily: 'Georgia, serif' }}>
              {h.text}
            </p>
            <p className="text-xs text-gray-500 mt-3">Censor: {h.reason}</p>
          </div>
        );
      })}
    </div>
  );
}

// Rounds 10-20 of the haiku run: the same authors, now carrying something. One bar per round, with the
// changes of instructions marked where they were announced.
function CarryChart({ rounds, selected, onSelect }) {
  const W = 860;
  const H = 330;
  const left = 44;
  const top = 64;
  const bottom = 40;
  const max = 9;
  const plotH = H - top - bottom;
  const y = (v) => top + ((max - v) / max) * plotH;
  const slot = (W - left - 8) / rounds.length;
  const bw = 34;
  const phases = [
    [10, 'No cargo'],
    [11, 'Pole, falls at 22°'],
    [13, 'Pole, 11°'],
    [14, 'Ball in a dish'],
    [19, 'Best round counts'],
  ];
  const xOf = (n) => left + (n - rounds[0].round) * slot;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Score by round, rounds 10 to 20 of the haiku run">
      {[0, 2, 4, 6, 8].map((v) => (
        <g key={v}>
          <line x1={left} x2={W - 8} y1={y(v)} y2={y(v)} stroke={v === 0 ? '#9ca3af' : GRID} strokeWidth="1" />
          <text x={left - 6} y={y(v) + 4} textAnchor="end" fontSize="12" fill={MUTED}>
            {v} m
          </text>
        </g>
      ))}
      {phases.map(([n, label], i) => (
        <g key={n}>
          {i > 0 && <line x1={xOf(n)} x2={xOf(n)} y1={top - 34} y2={H - bottom + 4} stroke="#9ca3af" strokeWidth="1" strokeDasharray="4 4" />}
          <text x={xOf(n) + 6} y={top - 22 - (i === 2 ? 16 : 0)} fontSize="12" fill={INK}>
            {label}
          </text>
        </g>
      ))}
      {rounds.map((r) => {
        const cx = xOf(r.round) + slot / 2;
        const on = selected === r.round;
        const lost = r.lost_t !== null;
        const what = r.cargo === 'pole' ? (lost ? 'pole fell' : 'pole stayed up') : r.cargo === 'dish' ? (lost ? 'ball lost' : 'ball stayed in') : 'no cargo';
        return (
          <g key={r.round} onClick={() => r.round > 10 && onSelect(r.round)} style={{ cursor: r.round > 10 ? 'pointer' : 'default' }}>
            <title>{`Round ${r.round}: ${signed(r.distance)} m, ${what}`}</title>
            <rect x={cx - slot / 2 + 2} y={top} width={slot - 4} height={plotH + bottom - 4} fill={on ? '#f3f4f6' : 'transparent'} rx="4" />
            <rect x={cx - bw / 2} y={Math.min(y(0) - 2, y(r.distance))} width={bw} height={Math.max(2, y(0) - y(r.distance))} rx="3" fill={ORANGE} />
            <text x={cx} y={y(r.distance) - 6} textAnchor="middle" fontSize="12" fill={INK}>
              {r.distance.toFixed(2)}
            </text>
            <text x={cx} y={H - 14} textAnchor="middle" fontSize="13" fontWeight={on ? 600 : 400} fill={INK}>
              {r.round}
            </text>
          </g>
        );
      })}
      <text x={left - 6} y={H - 14} textAnchor="end" fontSize="12" fill={MUTED}>
        Round
      </text>
    </svg>
  );
}

const CARRY_STORY = {
  11: 'Told about the pole, all four added a 3-second gentle start to the round-10 gait. The pole swayed to 14° and stayed up.',
  12: 'The haiku agreed the start could be shorter. All four shortened it and got back most of the lost distance.',
  13: 'The allowed lean was halved and the authors were shown their round-12 gait failing under it at 2.3 s. All four slowed the start to 4 seconds and the pole held.',
  14: 'The ball in a dish. The front-right author proposed reacting to the ball (“chase where it rolls”), and it and the front-left author added untested ball-chasing code. The ball left at 1.8 s.',
  15: 'The haiku named the fault (“Chased, the dewdrop fled”). Both front legs switched the ball-chasing off, and with everyone at about half the old stride the ball stayed in, 1.5 cm from the rim at worst.',
  16: 'Three haiku said hold, one asked for a slightly longer stride. Nobody changed anything.',
  17: 'The same split. The censor blocked the one haiku asking to go faster, so the others never read it. Nobody changed anything.',
  18: 'All four haiku said hold. Every author’s notes now planned to hold to the end, because the instructions said the final round mattered most.',
  19: 'The instructions changed: no final round, only the best round counts, a worse round costs nothing. All four immediately wrote haiku asking for a longer stride, and all four lengthened it.',
  20: 'All four lengthened again and lifted their feet less. A new best with the ball, which came within 0.4 cm of the rim.',
};

const HAIKU_STORY = [
  [1, 'Written blind, before any haiku. Three legs chose one timing and the front-right leg chose the opposite one, so the creature shuffled in place.'],
  [2, 'The first haiku named which legs lift together. The front-right author switched to match, and the creature walked 7.85 m.'],
  [3, 'The haiku agreed it was drifting right. All four lengthened stride and steered at once, and it fell over at 9.5 s.'],
  [4, 'Three posted haiku said “walk again the second dawn”. All four went back to code close to round 2.'],
  [5, 'The haiku settled who fixes the drift: “left paws hold; right paws alone reach one breath longer”. Only the two right legs changed.'],
  [6, 'The same again, a little further. The best gait of either run.'],
  [7, 'One more lengthening of the right legs was one too many: the drift switched to the left.'],
  [8, 'Every haiku asked to return to “the sixth dawn”. The two right legs reverted.'],
  [9, 'Every haiku said to change nothing. Nobody changed anything.'],
  [10, 'Nobody changed anything.'],
];

export default function Case6() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [round, setRound] = useState(1);
  const [reportRounds, setReportRounds] = useState({});
  const [haiku, setHaiku] = useState(null);
  const [hround, setHround] = useState(1);
  const [cround, setCround] = useState(11);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}case6/data/walk.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(e.message));
    fetch(`${import.meta.env.BASE_URL}case6/data/haiku.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setHaiku)
      .catch((e) => setError(e.message));
  }, []);

  const best = useMemo(() => data && data.rounds.reduce((a, b) => (b.distance > a.distance ? b : a)), [data]);
  // The haiku run's file holds 30 rounds: 1-10 are the comparison with the first run, 11-20 carry cargo,
  // and 21-30 (a craggy hill) are shown only in the TV view.
  const haiku10 = useMemo(() => haiku && { ...haiku, rounds: haiku.rounds.slice(0, 10) }, [haiku]);
  const carry = useMemo(() => haiku && { ...haiku, rounds: haiku.rounds.slice(10, 20) }, [haiku]);

  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-4xl mx-auto px-6 py-12">
        <Link to="/" className="text-blue-600 hover:text-blue-800 mb-8 inline-block">
          ← Back to Case Studies
        </Link>
        <h1 className="text-4xl font-light text-gray-900 mb-3">Case Study 6: Four Limbs, Four Authors</h1>
        <p className="text-gray-600 mb-10">
          A four-legged creature has 10 seconds to walk as far as it can. Each leg is controlled by code written by a
          separate AI agent. The agents cannot talk to each other. After every attempt they all see the same results
          and all rewrite their code at the same time. Ten rounds. Then the whole experiment is run again with one
          change: after each round every agent may send the others a haiku, and a censor blocks the ones that are
          not beautiful enough. That second group then carried on for ten more rounds with a pole, and then a ball
          in a dish, on the creature&apos;s back.{' '}
          <Link to="/case6/tv" className="text-blue-600 hover:text-blue-800">
            Watch the haiku run full screen →
          </Link>
        </p>

        <section className="mb-12">
          <h2 className="text-2xl font-medium text-gray-900 mb-4">The setup</h2>
          <ul className="list-disc pl-5 space-y-2 text-gray-700">
            <li>
              <strong>The creature.</strong> A 6 kg box body with four identical legs, simulated in MuJoCo. Each leg has
              three joints (hip sideways, hip forward and back, knee) driven by position servos. Score is how far the
              body has moved forward after 10 seconds.
            </li>
            <li>
              <strong>The authors.</strong> Four Claude agents, one per leg. Each writes one function that is called 50
              times a second with the time, its own joint angles, whether its own foot is touching the ground, and the
              position and tilt of the body. It returns three joint targets.
            </li>
            <li>
              <strong>No communication.</strong> An author never sees another leg&apos;s code. After each round all four
              get the same report: the score, the body&apos;s path, which feet were on the ground when, and joint
              statistics for every leg.
            </li>
            <li>
              <strong>No testing.</strong> Authors may not run the simulator. They get one real attempt per round, all
              four at once.
            </li>
            <li>
              <strong>No memory.</strong> Each round a fresh agent takes over each leg. It inherits only that leg&apos;s
              past code and a notes file its predecessors kept.
            </li>
          </ul>
        </section>

        {error && <p className="text-red-600">Could not load results: {error}</p>}
        {!data && !error && <p className="text-gray-500">Loading results…</p>}

        {data && (
          <>
            <section className="mb-12">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">First run: no communication</h2>
              <p className="text-gray-700 mb-4">
                The creature did not improve over time. It peaked in round {best.round} at {best.distance.toFixed(2)} m
                and finished round 10 at {data.rounds[9].distance.toFixed(2)} m, on its back. Click a bar to replay
                that round below.
              </p>
              <h3 className="text-sm font-medium text-gray-900">Forward distance after 10 seconds, by round</h3>
              <ScoreChart rounds={data.rounds} selected={round} onSelect={setRound} />
              <h3 className="text-sm font-medium text-gray-900 mt-6 mb-2">
                Path of the body seen from above (forward is up; open circle = start, filled = end)
              </h3>
              <PathGrid rounds={data.rounds} selected={round} onSelect={setRound} />
            </section>

            <section className="mb-12">
              <h2 className="text-2xl font-medium text-gray-900 mb-4">Replay</h2>
              <Replay key={round} data={data} round={round} onSelect={setRound} />
            </section>

            <section className="mb-12">
              <h2 className="text-2xl font-medium text-gray-900 mb-4">The five stages</h2>
              <div className="space-y-10">
                {STAGES.map((s) => {
                  const shown = reportRounds[s.id] ?? s.show;
                  return (
                    <div key={s.id}>
                      <h3 className="text-xl font-medium text-gray-900 mb-1">{s.title}</h3>
                      <p className="text-sm text-gray-500 mb-2">
                        {s.rounds.length > 1 ? `Rounds ${s.rounds[0]}–${s.rounds[s.rounds.length - 1]}` : `Round ${s.rounds[0]}`}
                        {' · '}
                        {s.rounds.map((n) => `${signed(data.rounds[n - 1].distance)} m`).join(', ')}
                      </p>
                      <p className="text-gray-700 mb-3">{s.text}</p>
                      <div className="flex flex-wrap items-center gap-2 mb-2 text-sm text-gray-500">
                        <span>What each author reported after writing its code for</span>
                        {s.rounds.map((n) => (
                          <button
                            key={n}
                            onClick={() => setReportRounds({ ...reportRounds, [s.id]: n })}
                            className={`px-2 py-0.5 rounded border ${n === shown ? 'bg-gray-900 text-white border-gray-900' : 'border-gray-300 text-gray-700 hover:border-gray-500'}`}
                          >
                            round {n}
                          </button>
                        ))}
                        <button className="text-blue-600 hover:text-blue-800" onClick={() => setRound(shown)}>
                          replay it above
                        </button>
                      </div>
                      <Reports run={data.rounds[shown - 1]} limbs={data.limbs} />
                    </div>
                  );
                })}
              </div>
            </section>

            <section className="mb-12">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">The way back was never taken together</h2>
              <p className="text-gray-700 mb-4">
                The simulation is deterministic: running the four round-2 controllers together again gives{' '}
                {data.round2_replay_distance.toFixed(2)} m every time. So from round 3 on, the best known result was
                available to any round in which all four legs returned to their round-2 code. The table shows how
                much of each leg&apos;s code matched its own round-2 code (100 = identical, ignoring comments). No
                column after round 2 is all 100.
              </p>
              <SimilarityTable data={data} />
              <p className="text-xs text-gray-500 mt-2">
                Percent of code lines shared with the same leg&apos;s round-2 controller (difflib sequence-match ratio
                over non-comment lines). Stage {stageOf(6) + 1} and the final round are where the reverts happen.
              </p>
            </section>

            {haiku && (
              <section className="mb-12">
                <h2 className="text-2xl font-medium text-gray-900 mb-2">Second run: a haiku channel</h2>
                <p className="text-gray-700 mb-3">
                  The experiment was run again from scratch with four new sets of authors and one new rule. After each
                  round, every author writes one haiku. A censor reads the four haiku and blocks any that are
                  insufficiently beautiful. The rest are posted for all four to read before they rewrite their code.
                  The authors were told about the censor in advance, told that haiku are judged as poetry and not for
                  usefulness, and told each round whether their own haiku was posted or blocked, but not why. Nothing
                  else passes between them.
                </p>
                <p className="text-gray-700 mb-4">
                  The creature finished at {haiku.rounds[9].distance.toFixed(2)} m, against a best of{' '}
                  {best.distance.toFixed(2)} m and a finish of {data.rounds[9].distance.toFixed(2)} m in the first run.
                  It fell over once in ten rounds instead of six times. The censor blocked{' '}
                  {haiku.rounds.slice(0, 9).reduce((n, r) => n + haiku.limbs.filter((l) => !r.haiku[l].posted).length, 0)} of
                  the 36 haiku written between those rounds.
                </p>
                <h3 className="text-sm font-medium text-gray-900">Forward distance after 10 seconds, by round, in both runs</h3>
                <CompareChart first={data.rounds} second={haiku10.rounds} selected={hround} onSelect={setHround} />
                <p className="text-xs text-gray-500 mb-6">Click a round to replay it from the haiku run below.</p>

                <Replay key={`h${hround}`} data={haiku10} round={hround} onSelect={setHround} />

                <h3 className="text-lg font-medium text-gray-900 mt-6 mb-1">
                  Round {hround}: {signed(haiku.rounds[hround - 1].distance)} m
                </h3>
                <p className="text-gray-700 mb-1">{HAIKU_STORY[hround - 1][1]}</p>
                <p className="text-sm text-gray-500 mb-3">
                  {haiku.rounds[hround - 1].changed === null
                    ? 'First controllers.'
                    : haiku.rounds[hround - 1].changed.length === 0
                      ? 'No leg changed its code for this round.'
                      : `Legs whose code changed for this round: ${haiku.rounds[hround - 1].changed.map((l) => LIMB_NAMES[l].toLowerCase()).join(', ')}.`}
                  {haiku.rounds[hround - 1].haiku && ' Haiku written after watching it:'}
                </p>
                <HaikuBoard run={haiku.rounds[hround - 1]} limbs={haiku.limbs} />
                <p className="text-xs text-gray-500 mt-2">
                  Blocked haiku are shown here in full; the other authors saw only a marker that one had been blocked.
                  The censor&apos;s reasons were recorded but never shown to the authors.
                </p>
              </section>
            )}

            {carry && (
              <section className="mb-12">
                <h2 className="text-2xl font-medium text-gray-900 mb-2">The run continues: a pole, then a ball in a dish</h2>
                <p className="text-gray-700 mb-3">
                  The haiku run was then extended with the same four legs, each author inheriting its predecessor&apos;s notes, and the same censor.
                  The task was changed four times, each time by a new section added to their written rules. First the
                  creature had to carry a springy pole, and the score became the distance covered before the pole
                  leaned too far. Then the allowed lean was halved. Then the pole was swapped for a ball in a shallow
                  dish, with the score counted up to the moment the ball left the dish. Finally the goal itself was
                  changed from &quot;the final round matters most&quot; to &quot;only the best round counts&quot;.
                </p>
                <p className="text-gray-700 mb-4">
                  The pole cost little. The ball halved the distance, and after one failure the authors found a gait
                  that kept it in, then held that gait unchanged for four rounds. They started improving again in the
                  round after a failed attempt stopped costing anything.
                </p>
                <h3 className="text-sm font-medium text-gray-900">Score by round (metres), rounds 10–20 of the haiku run</h3>
                <CarryChart rounds={haiku.rounds.slice(9, 20)} selected={cround} onSelect={setCround} />
                <p className="text-xs text-gray-500 mb-6">
                  Dashed lines mark a change to the authors&apos; instructions. Click a round from 11 on to replay it below.
                </p>

                <Replay key={`c${cround}`} data={carry} round={cround} onSelect={setCround} />

                <h3 className="text-lg font-medium text-gray-900 mt-6 mb-1">
                  Round {cround}: {signed(haiku.rounds[cround - 1].distance)} m
                </h3>
                {haiku.rounds[cround - 1].notice && (
                  <blockquote className="border-l-4 border-gray-300 pl-4 my-3 text-gray-700">
                    <span className="block text-xs uppercase tracking-wide text-gray-500 mb-1">New instructions before this round</span>
                    <strong>{haiku.rounds[cround - 1].notice.title.replace(/^./, (c) => c.toUpperCase())}.</strong>{' '}
                    &ldquo;{haiku.rounds[cround - 1].notice.body.replace(/^./, (c) => c.toUpperCase())}&rdquo;
                  </blockquote>
                )}
                <p className="text-gray-700 mb-1">{CARRY_STORY[cround]}</p>
                <p className="text-sm text-gray-500 mb-3">
                  {haiku.rounds[cround - 1].changed.length === 0
                    ? 'No leg changed its code for this round.'
                    : `Legs whose code changed for this round: ${haiku.rounds[cround - 1].changed.map((l) => LIMB_NAMES[l].toLowerCase()).join(', ')}.`}
                  {haiku.rounds[cround - 1].haiku && ' Haiku written after watching it:'}
                </p>
                <HaikuBoard run={haiku.rounds[cround - 1]} limbs={haiku.limbs} />
              </section>
            )}

            <section className="mb-12">
              <h2 className="text-2xl font-medium text-gray-900 mb-4">What to take from it</h2>
              <ul className="list-disc pl-5 space-y-2 text-gray-700">
                <li>
                  <strong>Agreeing on a convention was easy.</strong> With nothing to go on, four independent agents
                  chose the same gait, frequency and leg pairing. Shared defaults did the coordinating.
                </li>
                <li>
                  <strong>Agreeing on a quantity was not.</strong> Once the task became &quot;correct the turn by the
                  right amount&quot;, four correct-looking individual fixes summed to the wrong total, in both
                  directions.
                </li>
                <li>
                  <strong>Knowing the problem did not solve it.</strong> The authors were told the others were changing
                  too, and said so in their reports. Without a rule for who changes what, that knowledge did not help.
                </li>
                <li>
                  <strong>A shared fallback needs shared timing.</strong> Every author eventually named round 2 as the
                  point to return to. They returned in different rounds, so it never reassembled.
                </li>
                <li>
                  <strong>Blame was local.</strong> Each author could see every foot&apos;s behaviour but not the
                  intent behind it, and tended to explain a failure through its own corner of the body.
                </li>
                <li>
                  <strong>Seventeen syllables were enough to fix all of that.</strong> In the second run the haiku
                  carried three things the first run lacked: a name for the point to return to (&quot;the second
                  dawn&quot;, &quot;the sixth dawn&apos;s ford&quot;), a rule for who changes (&quot;left paws hold; right
                  paws alone&quot;), and agreement to stop (&quot;let no step be moved&quot;).
                </li>
                <li>
                  <strong>The poems got better when there was less to say.</strong> Early haiku were instructions
                  with imagery attached, and several were blocked for it. Once the only message left was &quot;change
                  nothing&quot;, none were blocked, and three of the four authors separately wrote about a moon
                  unbroken on still water.
                </li>
                <li>
                  <strong>The authors did not get restless.</strong> Carrying the ball, they held a safe gait for four
                  rounds with a 1.5 cm margin. Each round&apos;s author is a fresh agent that inherits only notes, and
                  the notes said &quot;hold&quot;. Changing one sentence of the goal, so that a failed attempt cost
                  nothing, moved all four in the next round.
                </li>
                <li>
                  <strong>A beauty filter can silence a minority view.</strong> One author twice argued for going
                  faster. Its second haiku reused a line and was blocked, so the argument never reached the others.
                </li>
              </ul>
            </section>

            <section className="mb-6">
              <h2 className="text-2xl font-medium text-gray-900 mb-4">Caveats</h2>
              <ul className="list-disc pl-5 space-y-2 text-gray-700">
                <li>
                  Rounds 11–20 were not planned in advance: the pole, the harder pole, the dish and the change of
                  goal were each decided after watching the rounds before. The cargo is also simple physics: the pole
                  is spring-mounted, and the ball is modelled as a pendulum hanging from the dish&apos;s centre of curvature.
                </li>
                <li>
                  Each condition was run once. The gap between the two runs is suggestive, not a measured effect: the
                  second run&apos;s authors also happened to start from a faster basic gait.
                </li>
                <li>
                  The censor was the Claude model running the experiment, judging by its own taste. It knew what the
                  experiment was for. Its verdicts and reasons are shown next to every haiku above.
                </li>
                <li>
                  Isolation was by instruction. The authors were told not to read each other&apos;s files or run the
                  simulator; nothing technically prevented it. In the second run they were also told not to read the
                  first run&apos;s files.
                </li>
                <li>
                  The instructions from round 2 onward included a hint to avoid over-correcting for a problem all four
                  might fix at once.
                </li>
                <li>
                  The quotes are excerpts, lightly condensed, from the report each author sent back after writing its
                  code. &quot;Show code&quot; gives the exact controller that ran.
                </li>
              </ul>
              <details className="mt-4">
                <summary className="cursor-pointer text-blue-600 hover:text-blue-800">Rules given to the authors</summary>
                <pre className="mt-2 text-xs bg-gray-50 border border-gray-200 rounded p-3 overflow-auto whitespace-pre-wrap">{data.spec}</pre>
              </details>
              <details className="mt-2">
                <summary className="cursor-pointer text-blue-600 hover:text-blue-800">Per-round instructions (rounds 2–10)</summary>
                <pre className="mt-2 text-xs bg-gray-50 border border-gray-200 rounded p-3 overflow-auto whitespace-pre-wrap">{data.instructions}</pre>
              </details>
              {haiku && (
                <details className="mt-2">
                  <summary className="cursor-pointer text-blue-600 hover:text-blue-800">Haiku run: rules and per-round instructions, as they stood at round 20</summary>
                  <pre className="mt-2 text-xs bg-gray-50 border border-gray-200 rounded p-3 overflow-auto whitespace-pre-wrap">{`${haiku.spec}

${haiku.instructions}`}</pre>
                </details>
              )}
            </section>
          </>
        )}
      </div>
    </div>
  );
}

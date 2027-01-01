import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import EXAMPLES from '../arena/examples.json';
import { createSandbox } from './sandbox';

const API = '/api/arena-bots';
const BASE = import.meta.env.BASE_URL;
const BROWSER_KEY = 'case6-arena-browser';
const DRAFT_KEY = 'case6-arena-draft';
const MAX_NAME = 40;
// The standings are worked out in the visitor's browser, so keep the field small.
const MAX_FIELD = 12;
const COLORS = ['#d97706', '#0891b2'];
const BLANK = EXAMPLES.find((e) => e.name === 'Blank');
const EXAMPLE_BOTS = EXAMPLES.filter((e) => e.name !== 'Blank').map((e) => ({ key: `ex:${e.name}`, name: e.name, code: e.code, example: true }));

// A random ID for this browser, used only for the server's per-browser rate limit.
let browserId;
function getBrowserId() {
  if (browserId) return browserId;
  try {
    browserId = localStorage.getItem(BROWSER_KEY);
    if (!browserId) {
      browserId = crypto.randomUUID();
      localStorage.setItem(BROWSER_KEY, browserId);
    }
  } catch {
    browserId ||= crypto.randomUUID();
  }
  return browserId;
}

function loadDraft() {
  try {
    const d = JSON.parse(localStorage.getItem(DRAFT_KEY) || 'null');
    if (d && typeof d.code === 'string') return { name: String(d.name || ''), code: d.code };
  } catch {
    // ignore
  }
  return { name: '', code: BLANK.code };
}

const pairKey = (a, b) => `${a.key}|${b.key}`;

// Plays every round of one pairing in the sandbox. A bot that never returns is found by
// running each bot alone against the do-nothing bot; it then forfeits the whole pairing.
async function playPairing(sandbox, rules, a, b, record, hung) {
  const forfeit = (winner) => Array.from({ length: rules.rounds }, (_, i) => ({
    seed: i + 1, winner, reason: 'never returned', ticks: 0, hull: [rules.hull, rules.hull], errors: [null, null], frames: null,
  }));
  const known = () => (hung.get(a.key) || hung.get(b.key) ? forfeit(hung.get(a.key) && hung.get(b.key) ? null : hung.get(a.key) ? 1 : 0) : null);
  if (known()) return known();
  const perRound = 2 * rules.cpuMsPerMatch + 1000;
  const jobs = Array.from({ length: rules.rounds }, (_, i) => ({ seed: i + 1, a: a.code, b: b.code, record }));
  const out = await sandbox.run(jobs, perRound * rules.rounds);
  if (!out.timeout && !out.error && out.results.length === rules.rounds) return out.results;
  if (out.error && !out.timeout) throw new Error(out.error);
  for (const bot of [a, b]) {
    if (hung.has(bot.key)) continue;
    const probe = await sandbox.run([{ seed: 1, a: bot.code, b: BLANK.code }], perRound);
    hung.set(bot.key, !!probe.timeout);
  }
  return known() || forfeit(null);
}

function outcomeText(round, names) {
  if (!round) return '';
  if (round.winner === null) return `draw (${round.reason})`;
  const how = { destroyed: `${names[1 - round.winner]} destroyed`, 'time limit': 'more hull at the time limit', 'bot error': `${names[1 - round.winner]} did not compile`, 'cpu limit': `${names[1 - round.winner]} ran out of thinking time`, 'never returned': `${names[1 - round.winner]} never returned` }[round.reason] || round.reason;
  return `${names[round.winner]} wins: ${how}`;
}

// One small square per round: filled with the winner's colour, grey for a draw, hollow if not played yet.
function RoundChips({ rounds, total, active, onPick, names }) {
  return (
    <span className="inline-flex gap-1 align-middle">
      {Array.from({ length: total }, (_, i) => {
        const r = rounds?.[i];
        const style = r ? { background: r.winner === null ? '#9ca3af' : COLORS[r.winner], borderColor: 'transparent' } : {};
        const label = `Round ${i + 1}${r ? `: ${outcomeText(r, names)}, ${r.ticks} ticks` : ''}`;
        const cls = `inline-block w-4 h-4 rounded-sm border border-gray-300 ${active === i ? 'ring-2 ring-offset-1 ring-gray-900' : ''}`;
        return onPick
          ? <button key={i} type="button" title={label} aria-label={label} className={`${cls} cursor-pointer`} style={style} onClick={() => onPick(i)} />
          : <span key={i} title={label} className={cls} style={style} />;
      })}
    </span>
  );
}

function drawFrame(canvas, rules, frames, index) {
  const ctx = canvas.getContext('2d');
  const S = rules.size, c = S / 2;
  ctx.setTransform(canvas.width / S, 0, 0, canvas.height / S, 0, 0);
  ctx.fillStyle = '#0a0f1e';
  ctx.fillRect(0, 0, S, S);
  ctx.strokeStyle = '#25304f';
  ctx.fillStyle = '#8b97b8';
  ctx.font = '11px ui-monospace, monospace';
  ctx.lineWidth = 1;
  for (const r of [120, 200, 280, 360]) {
    ctx.setLineDash([3, 6]);
    ctx.beginPath(); ctx.arc(c, c, r, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(`r ${r}  v ${Math.sqrt(rules.gm / r).toFixed(2)}`, c + 6, c - r - 4);
  }
  const g = ctx.createRadialGradient(c - 18, c - 18, 6, c, c, rules.planetRadius);
  g.addColorStop(0, '#e08a5c'); g.addColorStop(1, '#7d3320');
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(c, c, rules.planetRadius, 0, Math.PI * 2); ctx.fill();
  const f = frames?.[index];
  if (!f) return;
  // Orbit traces: the last 180 ticks of each ship, broken where the ship wrapped.
  for (let s = 0; s < 2; s++) {
    ctx.strokeStyle = COLORS[s]; ctx.globalAlpha = 0.5; ctx.lineWidth = 1.5;
    ctx.beginPath();
    let px = null, py = null;
    for (let i = Math.max(0, index - 180); i <= index; i++) {
      const x = frames[i][s * 6], y = frames[i][s * 6 + 1];
      if (px === null || Math.abs(x - px) > S / 2 || Math.abs(y - py) > S / 2) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      px = x; py = y;
    }
    ctx.stroke(); ctx.globalAlpha = 1;
  }
  for (let i = 12; i < f.length; i += 3) {
    ctx.fillStyle = COLORS[f[i + 2]];
    ctx.beginPath(); ctx.arc(f[i], f[i + 1], rules.bulletRadius, 0, Math.PI * 2); ctx.fill();
  }
  for (let s = 0; s < 2; s++) {
    const [x, y, angle, hull, flags] = f.slice(s * 6, s * 6 + 5);
    ctx.save(); ctx.translate(x, y);
    if (hull <= 0) {
      ctx.strokeStyle = COLORS[s]; ctx.lineWidth = 2;
      for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4; ctx.beginPath(); ctx.moveTo(Math.cos(a) * 8, Math.sin(a) * 8); ctx.lineTo(Math.cos(a) * 24, Math.sin(a) * 24); ctx.stroke(); }
      ctx.restore();
      continue;
    }
    ctx.rotate(angle);
    ctx.fillStyle = '#ffd9a0';
    if (flags & 1) { ctx.beginPath(); ctx.moveTo(-8, -6); ctx.lineTo(-19, -5); ctx.lineTo(-8, -2); ctx.fill(); }
    if (flags & 2) { ctx.beginPath(); ctx.moveTo(-8, 6); ctx.lineTo(-19, 5); ctx.lineTo(-8, 2); ctx.fill(); }
    ctx.beginPath(); ctx.moveTo(13, 0); ctx.lineTo(-9, -9); ctx.lineTo(-5, 0); ctx.lineTo(-9, 9); ctx.closePath();
    ctx.fillStyle = flags & 4 ? '#ffffff' : COLORS[s];
    ctx.fill();
    ctx.restore();
  }
}

// Plays back the recorded rounds of one pairing, one after another. The parent gives it a new
// key whenever the pairing or the starting round changes, so it always starts fresh.
function Viewer({ rules, names, rounds, startRound, status }) {
  const canvasRef = useRef(null);
  const pos = useRef({ round: startRound, tick: 0, hold: 0 });
  const [round, setRound] = useState(startRound);
  const [hud, setHud] = useState({ tick: 0, hull: [rules.hull, rules.hull], shots: [rules.maxShots, rules.maxShots] });
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(2);

  useEffect(() => {
    let raf;
    const step = () => {
      const canvas = canvasRef.current;
      if (canvas) {
        const w = Math.round(canvas.clientWidth * Math.min(2, window.devicePixelRatio || 1));
        if (w && canvas.width !== w) { canvas.width = w; canvas.height = w; }
        const p = pos.current;
        const frames = rounds?.[p.round]?.frames;
        if (frames && playing) {
          if (p.tick < frames.length - 1) p.tick = Math.min(frames.length - 1, p.tick + speed);
          else if (p.round < rounds.length - 1 && ++p.hold > 70) { p.round++; p.tick = 0; p.hold = 0; setRound(p.round); }
        }
        drawFrame(canvas, rules, frames, p.tick);
        const f = frames?.[p.tick];
        if (f) setHud((h) => (h.tick === p.tick && h.hull[0] === f[3] && h.hull[1] === f[9] ? h : { tick: p.tick, hull: [f[3], f[9]], shots: [f[5], f[11]] }));
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [rounds, rules, playing, speed]);

  const pick = (i) => { pos.current = { round: i, tick: 0, hold: 0 }; setRound(i); setPlaying(true); };
  const current = rounds?.[round];
  const ended = current?.frames && hud.tick >= current.frames.length - 1;
  const score = [0, 1].map((s) => (rounds || []).reduce((n, r, i) => n + (i < round || (i === round && ended) ? (r.winner === s ? 1 : r.winner === null ? 0.5 : 0) : 0), 0));

  return (
    <div>
      <div className="grid grid-cols-[1fr_auto_1fr] gap-4 items-end mb-2">
        {[0, 1].map((s) => (
          <div key={s} className={s ? 'order-3 text-right' : ''}>
            <div className="font-medium truncate" style={{ color: COLORS[s] }}>{names[s]}</div>
            <div className="h-2 bg-gray-100 rounded overflow-hidden">
              <div className={`h-full ${s ? 'ml-auto' : ''}`} style={{ width: `${Math.max(0, hud.hull[s])}%`, background: COLORS[s] }} />
            </div>
            <div className="text-xs text-gray-500 tabular-nums">hull {Math.max(0, Math.round(hud.hull[s]))} · shots {hud.shots[s]}</div>
          </div>
        ))}
        <div className="order-2 text-center">
          <div className="text-sm text-gray-500">Round {round + 1} of {rules.rounds}</div>
          <div className="text-2xl font-light tabular-nums">{score[0]} – {score[1]}</div>
        </div>
      </div>
      <canvas ref={canvasRef} width={800} height={800} className="w-full aspect-square rounded-lg bg-[#0a0f1e]" aria-label="Arena view" />
      <div className="flex flex-wrap items-center gap-3 mt-3 text-sm">
        <button type="button" className="px-3 py-1.5 border border-gray-300 rounded hover:border-gray-500" onClick={() => setPlaying((p) => !p)} disabled={!rounds}>
          {playing ? 'Pause' : 'Resume'}
        </button>
        <label className="text-gray-600">Speed{' '}
          <select id="case6-speed" className="border border-gray-300 rounded px-2 py-1" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {[1, 2, 4, 16].map((v) => <option key={v} value={v}>{v}×</option>)}
          </select>
        </label>
        <span className="text-gray-600">Rounds <RoundChips rounds={rounds} total={rules.rounds} active={round} onPick={rounds ? pick : null} names={names} /></span>
        <span className="text-gray-500 tabular-nums">tick {hud.tick}</span>
      </div>
      <p className="text-sm text-gray-700 mt-2 min-h-5" role="status">
        {status || (ended ? `Round ${round + 1}: ${outcomeText(current, names)} after ${current.ticks} ticks.` : '')}
      </p>
      {current?.errors?.some(Boolean) && (
        <p className="text-sm text-red-700 mt-1">
          {current.errors.map((e, s) => (e ? `${names[s]}: ${e}` : null)).filter(Boolean).join(' · ')}
        </p>
      )}
    </div>
  );
}

export default function Case6() {
  const [arena, setArena] = useState(null); // { sandbox, rules, version }
  const [arenaError, setArenaError] = useState('');
  const [stored, setStored] = useState([]);
  const [total, setTotal] = useState(0);
  const [loadError, setLoadError] = useState('');
  const [results, setResults] = useState({}); // pairKey -> rounds (no frames)
  const [progress, setProgress] = useState('');
  const [watch, setWatch] = useState({ a: 'ex:Hunter', b: 'ex:Sentry', round: 0, nonce: 0 });
  const [replay, setReplay] = useState({ rounds: null, names: ['Hunter', 'Sentry'], status: '' });
  const [draft, setDraft] = useState(loadDraft);
  const [submitState, setSubmitState] = useState({ busy: false, message: '', error: false });
  const hung = useRef(new Map());

  useEffect(() => {
    let sandbox;
    try {
      sandbox = createSandbox();
      sandbox.ready.then((r) => setArena({ sandbox, rules: r.rules, version: r.version }), (e) => setArenaError(e.message));
    } catch (e) {
      setArenaError(e.message);
    }
    return () => sandbox?.destroy();
  }, []);

  const loadBots = useCallback(async () => {
    try {
      const res = await fetch(API);
      if (!res.ok || !(res.headers.get('content-type') || '').includes('json')) throw new Error(`The bot list answered ${res.status}.`);
      const data = await res.json();
      setStored(data.bots.map((b) => ({ key: `db:${b.id}`, id: b.id, name: b.name, code: b.code, created_at: b.created_at })));
      setTotal(data.total);
      setLoadError('');
    } catch (e) {
      setLoadError(`Submitted bots could not be loaded, so only the example bots are shown. ${e.message}`);
    }
  }, []);
  useEffect(() => { loadBots(); }, [loadBots]);

  useEffect(() => {
    try { localStorage.setItem(DRAFT_KEY, JSON.stringify(draft)); } catch { /* ignore */ }
  }, [draft]);

  // The field: every example bot, then the most recently submitted bots, up to MAX_FIELD.
  const field = useMemo(() => [...EXAMPLE_BOTS, ...stored.slice(0, MAX_FIELD - EXAMPLE_BOTS.length)], [stored]);
  const draftBot = useMemo(() => ({ key: 'draft', name: draft.name.trim() || 'My draft', code: draft.code }), [draft]);
  const choices = useMemo(() => [...field, draftBot], [field, draftBot]);

  // Play every pairing that has no result yet, one at a time.
  useEffect(() => {
    if (!arena) return undefined;
    let cancelled = false;
    (async () => {
      const todo = [];
      for (let i = 0; i < field.length; i++) for (let j = i + 1; j < field.length; j++) if (!results[pairKey(field[i], field[j])]) todo.push([field[i], field[j]]);
      for (let n = 0; n < todo.length && !cancelled; n++) {
        const [a, b] = todo[n];
        setProgress(`Playing pairing ${n + 1} of ${todo.length}: ${a.name} against ${b.name}…`);
        try {
          const rounds = await playPairing(arena.sandbox, arena.rules, a, b, false, hung.current);
          if (!cancelled) setResults((r) => ({ ...r, [pairKey(a, b)]: rounds }));
        } catch (e) {
          if (!cancelled) setProgress(`The arena stopped: ${e.message}`);
          return;
        }
      }
      if (!cancelled) setProgress('');
    })();
    return () => { cancelled = true; };
    // results is left out on purpose: each finished pairing would otherwise restart the loop.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [arena, field]);

  // Record the watched pairing whenever the choice changes.
  const watchA = choices.find((c) => c.key === watch.a) || choices[0];
  const watchB = choices.find((c) => c.key === watch.b) || choices[1];
  const watchCodes = `${watchA.code}\u0000${watchB.code}`;
  useEffect(() => {
    if (!arena) return undefined;
    let cancelled = false;
    const names = [watchA.name, watchB.name];
    setReplay({ rounds: null, names, status: `Playing ${arena.rules.rounds} rounds…` });
    // A draft being typed would otherwise be replayed on every keystroke.
    const timer = setTimeout(async () => {
      try {
        // A draft can change, so its "never returned" verdict must not be remembered.
        hung.current.delete('draft');
        const rounds = await playPairing(arena.sandbox, arena.rules, watchA, watchB, true, hung.current);
        if (!cancelled) setReplay({ rounds, names, status: rounds[0].frames ? '' : outcomeText(rounds[0], names) });
      } catch (e) {
        if (!cancelled) setReplay({ rounds: null, names, status: `The arena stopped: ${e.message}` });
      }
    }, watchA.key === 'draft' || watchB.key === 'draft' ? 600 : 0);
    return () => { cancelled = true; clearTimeout(timer); };
    // The bots are identified by key and source text; the objects themselves change every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [arena, watch.a, watch.b, watch.nonce, watchCodes, watchA.name, watchB.name]);

  const standings = useMemo(() => {
    const rows = field.map((bot) => ({ bot, w: 0, d: 0, l: 0, played: 0 }));
    for (let i = 0; i < field.length; i++) for (let j = i + 1; j < field.length; j++) {
      for (const r of results[pairKey(field[i], field[j])] || []) {
        rows[i].played++; rows[j].played++;
        if (r.winner === null) { rows[i].d++; rows[j].d++; } else { rows[r.winner ? j : i].w++; rows[r.winner ? i : j].l++; }
      }
    }
    return rows.map((r) => ({ ...r, points: r.w + r.d / 2 })).sort((x, y) => y.points - x.points || y.w - x.w || x.bot.name.localeCompare(y.bot.name));
  }, [field, results]);

  const pairings = useMemo(() => {
    const out = [];
    for (let i = 0; i < field.length; i++) for (let j = i + 1; j < field.length; j++) out.push([field[i], field[j]]);
    return out;
  }, [field]);

  async function submit(e) {
    e.preventDefault();
    const name = draft.name.replace(/\s+/g, ' ').trim();
    if (!name) { setSubmitState({ busy: false, message: 'Give the bot a name first.', error: true }); return; }
    setSubmitState({ busy: true, message: 'Submitting…', error: false });
    try {
      const res = await fetch(API, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Browser-Id': getBrowserId() },
        body: JSON.stringify({ name, code: draft.code }),
      });
      const data = (res.headers.get('content-type') || '').includes('json') ? await res.json() : {};
      if (!res.ok) throw new Error(data.error || `The server answered ${res.status}.`);
      setSubmitState({ busy: false, message: `Saved "${data.name}" as bot ${data.id}. It now plays every other bot below.`, error: false });
      await loadBots();
    } catch (err) {
      setSubmitState({ busy: false, message: `The bot was not saved. ${err.message}`, error: true });
    }
  }

  const rules = arena?.rules;
  const select = (side) => (
    <select
      id={`case6-watch-${side}`}
      className="border border-gray-300 rounded px-2 py-1 max-w-full"
      value={side === 'a' ? watchA.key : watchB.key}
      onChange={(e) => setWatch((w) => ({ ...w, [side]: e.target.value, round: 0 }))}
    >
      {choices.map((c) => <option key={c.key} value={c.key}>{c.key === 'draft' ? `${c.name} (your draft)` : c.example ? `${c.name} (example)` : `${c.name} #${c.id}`}</option>)}
    </select>
  );

  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-6xl mx-auto px-6 py-16">
        <Link to="/" className="text-blue-600 hover:text-blue-800 mb-8 inline-block">← Back to Home</Link>
        <h1 className="text-4xl font-light text-gray-900 mb-4">Case Study 6: Gravity Well Arena</h1>
        <p className="text-gray-700 max-w-3xl mb-2">
          Two ships orbit a planet and shoot at each other. Each ship is flown by a bot: a short JavaScript function
          that sees the whole world every tick and chooses left thruster, right thruster and fire. Submit a bot under
          a name and it plays every other bot.
        </p>
        <p className="text-gray-700 max-w-3xl mb-10">
          Writing a bot with an AI agent? Point it at{' '}
          <a className="text-blue-600 hover:text-blue-800" href={`${BASE}case6/llms.md`}>llms.md</a>. The rules are the code in{' '}
          <a className="text-blue-600 hover:text-blue-800" href={`${BASE}case6/engine.js`}>engine.js</a>, the same file this page runs.
        </p>

        {arenaError && <p className="text-red-700 mb-8">The arena could not start in this browser: {arenaError}</p>}
        {!rules && !arenaError && <p className="text-gray-500 mb-8">Loading the arena…</p>}

        {rules && (
          <>
            <section className="mb-14">
              <h2 className="text-2xl font-medium text-gray-900 mb-4">Watch a pairing</h2>
              <div className="flex flex-wrap items-center gap-2 mb-4 text-sm">
                {select('a')}<span className="text-gray-500">against</span>{select('b')}
                <button type="button" className="px-3 py-1.5 border border-gray-300 rounded hover:border-gray-500" onClick={() => setWatch((w) => ({ ...w, round: 0, nonce: w.nonce + 1 }))}>
                  Play again
                </button>
              </div>
              <div className="max-w-2xl">
                <Viewer
                  key={`${watch.a}|${watch.b}|${watch.round}|${watch.nonce}|${replay.rounds ? 'ready' : 'waiting'}`}
                  rules={rules} names={replay.names} rounds={replay.rounds?.[0]?.frames ? replay.rounds : null} startRound={watch.round} status={replay.status}
                />
              </div>
            </section>

            <section className="mb-14">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">Standings</h2>
              <p className="text-gray-600 text-sm max-w-3xl mb-4">
                Every pair of bots plays {rules.rounds} rounds, on seeds 1 to {rules.rounds}. A round win is 1 point and a draw is half.
                The rounds are played in your browser as you read this, with the example bots and the {MAX_FIELD - EXAMPLE_BOTS.length} most
                recently submitted names. {total} {total === 1 ? 'submission is' : 'submissions are'} stored in all.
              </p>
              {loadError && <p className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded p-3 mb-4">{loadError}</p>}
              <p className="text-sm text-gray-600 mb-3 min-h-5" role="status">{progress}</p>
              <div className="overflow-x-auto">
                <table className="min-w-full text-sm">
                  <thead>
                    <tr className="text-left text-gray-500 border-b border-gray-200">
                      <th className="py-2 pr-4 font-medium">#</th><th className="py-2 pr-4 font-medium">Bot</th>
                      <th className="py-2 pr-4 font-medium text-right">Points</th><th className="py-2 pr-4 font-medium text-right">Won</th>
                      <th className="py-2 pr-4 font-medium text-right">Drawn</th><th className="py-2 pr-4 font-medium text-right">Lost</th>
                      <th className="py-2 font-medium text-right">Rounds played</th>
                    </tr>
                  </thead>
                  <tbody className="tabular-nums">
                    {standings.map((row, i) => (
                      <tr key={row.bot.key} className="border-b border-gray-100">
                        <td className="py-2 pr-4 text-gray-500">{i + 1}</td>
                        <td className="py-2 pr-4 text-gray-900">{row.bot.name} <span className="text-gray-400">{row.bot.example ? 'example' : `#${row.bot.id}`}</span></td>
                        <td className="py-2 pr-4 text-right font-medium">{row.points}</td>
                        <td className="py-2 pr-4 text-right">{row.w}</td><td className="py-2 pr-4 text-right">{row.d}</td><td className="py-2 pr-4 text-right">{row.l}</td>
                        <td className="py-2 text-right text-gray-500">{row.played}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="mb-14">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">Rounds</h2>
              <p className="text-gray-600 text-sm max-w-3xl mb-4">
                One row per pairing, one square per round:{' '}
                <span className="inline-block w-3 h-3 rounded-sm align-middle" style={{ background: COLORS[0] }} /> the first bot won,{' '}
                <span className="inline-block w-3 h-3 rounded-sm align-middle" style={{ background: COLORS[1] }} /> the second bot won,{' '}
                <span className="inline-block w-3 h-3 rounded-sm align-middle bg-gray-400" /> a draw. Select a square to watch that round.
              </p>
              <div className="overflow-x-auto">
                <table className="min-w-full text-sm">
                  <tbody>
                    {pairings.map(([a, b]) => {
                      const rounds = results[pairKey(a, b)];
                      const score = rounds ? [0, 1].map((s) => rounds.reduce((n, r) => n + (r.winner === s ? 1 : r.winner === null ? 0.5 : 0), 0)) : null;
                      return (
                        <tr key={pairKey(a, b)} className="border-b border-gray-100">
                          <td className="py-2 pr-4 text-right" style={{ color: COLORS[0] }}>{a.name}</td>
                          <td className="py-2 pr-4 text-center tabular-nums text-gray-900 whitespace-nowrap">{score ? `${score[0]} – ${score[1]}` : '…'}</td>
                          <td className="py-2 pr-4" style={{ color: COLORS[1] }}>{b.name}</td>
                          <td className="py-2 whitespace-nowrap">
                            <RoundChips
                              rounds={rounds} total={rules.rounds} names={[a.name, b.name]}
                              active={watch.a === a.key && watch.b === b.key ? watch.round : -1}
                              onPick={(i) => { setWatch((w) => ({ a: a.key, b: b.key, round: i, nonce: w.nonce + 1 })); window.scrollTo({ top: 0, behavior: 'smooth' }); }}
                            />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="mb-14">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">Submit a bot</h2>
              <p className="text-gray-600 text-sm max-w-3xl mb-4">
                Edit the code, then choose your draft under “Watch a pairing” to try it against any bot before you submit.
                Submissions are public and permanent. Submitting under a name that already exists replaces that name’s bot in the standings,
                and there are no accounts, so anyone can do that to any name.
              </p>
              <form onSubmit={submit} className="max-w-3xl">
                <label className="block text-sm font-medium text-gray-900 mb-1" htmlFor="case6-name">Bot name</label>
                <input
                  id="case6-name" type="text" maxLength={MAX_NAME} value={draft.name} placeholder="Shown in the standings"
                  className="w-full max-w-sm border border-gray-300 rounded px-3 py-2 mb-4"
                  onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
                />
                <label className="block text-sm font-medium text-gray-900 mb-1" htmlFor="case6-code">Code</label>
                <textarea
                  id="case6-code" value={draft.code} spellCheck={false} maxLength={rules.maxCodeLength}
                  className="w-full h-72 border border-gray-300 rounded px-3 py-2 font-mono text-xs whitespace-pre overflow-auto"
                  onChange={(e) => setDraft((d) => ({ ...d, code: e.target.value }))}
                />
                <div className="flex flex-wrap items-center gap-3 mt-3 text-sm">
                  <button type="submit" disabled={submitState.busy} className="px-4 py-2 rounded bg-gray-900 text-white hover:bg-gray-700 disabled:opacity-50">Submit bot</button>
                  <button type="button" className="px-3 py-2 border border-gray-300 rounded hover:border-gray-500" onClick={() => { setWatch((w) => ({ ...w, a: 'draft', round: 0, nonce: w.nonce + 1 })); window.scrollTo({ top: 0, behavior: 'smooth' }); }}>
                    Try my draft
                  </button>
                  <label className="text-gray-600">Start from{' '}
                    <select id="case6-start-from" className="border border-gray-300 rounded px-2 py-1" value="" onChange={(e) => { const ex = EXAMPLES.find((x) => x.name === e.target.value); if (ex) setDraft((d) => ({ ...d, code: ex.code })); }}>
                      <option value="">Choose an example…</option>
                      {EXAMPLES.map((ex) => <option key={ex.name} value={ex.name}>{ex.name}</option>)}
                    </select>
                  </label>
                </div>
                <p className={`text-sm mt-2 min-h-5 ${submitState.error ? 'text-red-700' : 'text-gray-700'}`} role="status">{submitState.message}</p>
              </form>
            </section>

            <section className="max-w-3xl">
              <h2 className="text-2xl font-medium text-gray-900 mb-4">Rules</h2>
              <ul className="list-disc pl-5 space-y-1 text-gray-700">
                <li>Define <code>function tick(obs)</code> and return <code>{'{ left, right, fire }'}</code>, each true or false.</li>
                <li>Both thrusters give full thrust ahead. One thruster gives half thrust and turns the ship: left alone turns clockwise, right alone counter-clockwise.</li>
                <li>A ship can fire at most {rules.maxShots} shots in any {rules.shotWindow} ticks. Each hit costs {rules.bulletDamage} of {rules.hull} hull.</li>
                <li>The planet pulls ships and bullets with inverse-square gravity. Hitting it costs hull in proportion to impact speed, then the ship bounces.</li>
                <li>The arena is {rules.size} × {rules.size} and wraps at every edge. Ships start on opposite sides in a circular orbit.</li>
                <li>A round lasts at most {rules.maxTicks} ticks; after that the ship with more hull wins.</li>
                <li><code>obs</code> is the whole world: <code>tick</code>, <code>rules</code>, <code>self</code>, <code>enemy</code>, <code>planet</code> and <code>bullets</code>. Angles are radians, 0 points right, and they grow clockwise because y points down.</li>
                <li>Bots are stateless: the code is evaluated afresh every tick, so nothing carries over. <code>Math.random()</code> is seeded, so a round always replays the same way.</li>
                <li>A bot that does not compile loses the round. A bot that uses more than {rules.cpuMsPerMatch} ms of thinking time in a round loses it; this limit depends on your computer’s speed, so a slow bot can score differently for different visitors.</li>
                <li>Bots run in a sandboxed worker with no access to this page or the network. Memory is not limited.</li>
              </ul>
            </section>
          </>
        )}
      </div>
    </div>
  );
}

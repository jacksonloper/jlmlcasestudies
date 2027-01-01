import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import EXAMPLES from '../arena/examples.json';
import { createSandbox } from './sandbox';

const API = '/api/arena-bots';
const BASE = import.meta.env.BASE_URL;
const BROWSER_KEY = 'case6-arena-browser';
const DRAFT_KEY = 'case6-arena-draft';
const MAX_NAME = 40;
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

// Plays every round of one pairing in the sandbox. A bot that never returns is found by
// running each bot alone against the do-nothing bot; it then forfeits the whole pairing.
async function playPairing(sandbox, rules, a, b, teamSize, record, hung) {
  const forfeit = (winner) => Array.from({ length: rules.rounds }, (_, i) => ({
    seed: i + 1, winner, reason: 'never returned', ticks: 0, teamSize, hull: [rules.hull * teamSize, rules.hull * teamSize], errors: [null, null], frames: null,
  }));
  const known = () => (hung.get(a.key) || hung.get(b.key) ? forfeit(hung.get(a.key) && hung.get(b.key) ? null : hung.get(a.key) ? 1 : 0) : null);
  if (known()) return known();
  const perRound = 2 * rules.cpuMsPerShip * teamSize + 1000;
  const jobs = Array.from({ length: rules.rounds }, (_, i) => ({ seed: i + 1, a: a.code, b: b.code, teamSize, record }));
  // Round 1 goes alone first, so a bot that never returns is caught after one round's wait.
  let out = await sandbox.run(jobs.slice(0, 1), perRound);
  if (!out.timeout && !out.error && out.results.length === 1) {
    const first = out.results;
    out = await sandbox.run(jobs.slice(1), perRound * (rules.rounds - 1));
    if (!out.timeout && !out.error && out.results.length === rules.rounds - 1) return [...first, ...out.results];
  }
  if (out.error && !out.timeout) throw new Error(out.error);
  for (const bot of [a, b]) {
    if (hung.has(bot.key)) continue;
    const probe = await sandbox.run([{ seed: 1, a: bot.code, b: BLANK.code, teamSize }], perRound);
    hung.set(bot.key, !!probe.timeout);
  }
  return known() || forfeit(null);
}

function outcomeText(round, names) {
  if (!round) return '';
  if (round.winner === null) return `draw (${round.reason})`;
  const how = { destroyed: `every ${names[1 - round.winner]} ship destroyed`, 'time limit': 'more hull left at the time limit', 'bot error': `${names[1 - round.winner]} did not compile`, 'cpu limit': `${names[1 - round.winner]} ran out of thinking time`, 'never returned': `${names[1 - round.winner]} never returned` }[round.reason] || round.reason;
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

function drawFrame(canvas, rules, teamSize, frames, index) {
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
  const ships = teamSize * 2;
  // Orbit traces: the last 120 ticks of each living ship, broken where the ship wrapped.
  for (let s = 0; s < ships; s++) {
    if (f[s * 6 + 3] <= 0) continue;
    ctx.strokeStyle = COLORS[Math.floor(s / teamSize)]; ctx.globalAlpha = 0.4; ctx.lineWidth = 1.5;
    ctx.beginPath();
    let px = null, py = null;
    for (let i = Math.max(0, index - 120); i <= index; i++) {
      const x = frames[i][s * 6], y = frames[i][s * 6 + 1];
      if (px === null || Math.abs(x - px) > S / 2 || Math.abs(y - py) > S / 2) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      px = x; py = y;
    }
    ctx.stroke(); ctx.globalAlpha = 1;
  }
  for (let i = ships * 6; i < f.length; i += 3) {
    ctx.fillStyle = COLORS[f[i + 2]];
    ctx.beginPath(); ctx.arc(f[i], f[i + 1], rules.bulletRadius, 0, Math.PI * 2); ctx.fill();
  }
  for (let s = 0; s < ships; s++) {
    const [x, y, angle, hull, flags] = f.slice(s * 6, s * 6 + 5);
    const color = COLORS[Math.floor(s / teamSize)];
    ctx.save(); ctx.translate(x, y);
    if (hull <= 0) {
      // A burst where the ship died, for a short while.
      let diedAt = index;
      while (diedAt > 0 && frames[diedAt - 1][s * 6 + 3] <= 0) diedAt--;
      if (index - diedAt < 40) {
        ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.globalAlpha = 1 - (index - diedAt) / 40;
        for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4; ctx.beginPath(); ctx.moveTo(Math.cos(a) * 8, Math.sin(a) * 8); ctx.lineTo(Math.cos(a) * 24, Math.sin(a) * 24); ctx.stroke(); }
      }
      ctx.restore();
      continue;
    }
    // The ship's id, so you can tell teammates apart.
    ctx.fillStyle = color; ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(String(s % teamSize), 14, -12);
    ctx.rotate(angle);
    ctx.fillStyle = '#ffd9a0';
    if (flags & 1) { ctx.beginPath(); ctx.moveTo(-8, -6); ctx.lineTo(-19, -5); ctx.lineTo(-8, -2); ctx.fill(); }
    if (flags & 2) { ctx.beginPath(); ctx.moveTo(-8, 6); ctx.lineTo(-19, 5); ctx.lineTo(-8, 2); ctx.fill(); }
    ctx.beginPath(); ctx.moveTo(13, 0); ctx.lineTo(-9, -9); ctx.lineTo(-5, 0); ctx.lineTo(-9, 9); ctx.closePath();
    ctx.fillStyle = flags & 4 ? '#ffffff' : color;
    ctx.fill();
    ctx.restore();
  }
}

// Plays back the recorded rounds of one pairing, one after another. The parent gives it a new
// key whenever the pairing or the starting round changes, so it always starts fresh.
function Viewer({ rules, teamSize, names, rounds, startRound, status }) {
  const canvasRef = useRef(null);
  const pos = useRef({ round: startRound, tick: 0, hold: 0 });
  const [round, setRound] = useState(startRound);
  const full = rules.hull * teamSize;
  const [hud, setHud] = useState({ tick: 0, hull: [full, full], alive: [teamSize, teamSize] });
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
        drawFrame(canvas, rules, teamSize, frames, p.tick);
        const f = frames?.[p.tick];
        if (f) {
          const hull = [0, 0], alive = [0, 0];
          for (let s = 0; s < teamSize * 2; s++) if (f[s * 6 + 3] > 0) { hull[Math.floor(s / teamSize)] += f[s * 6 + 3]; alive[Math.floor(s / teamSize)]++; }
          setHud((h) => (h.tick === p.tick && h.hull[0] === hull[0] && h.hull[1] === hull[1] ? h : { tick: p.tick, hull, alive }));
        }
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [rounds, rules, teamSize, playing, speed]);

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
              <div className={`h-full ${s ? 'ml-auto' : ''}`} style={{ width: `${Math.max(0, (hud.hull[s] / full) * 100)}%`, background: COLORS[s] }} />
            </div>
            <div className="text-xs text-gray-500 tabular-nums">{hud.alive[s]} of {teamSize} {teamSize === 1 ? 'ship' : 'ships'} · hull {Math.round(hud.hull[s])}</div>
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
  const [watch, setWatch] = useState({ a: 'ex:Hunter', b: 'ex:Sentry', round: 0, nonce: 0 });
  const [teamSize, setTeamSize] = useState(3);
  const [replay, setReplay] = useState({ rounds: null, teamSize: 3, names: ['Hunter', 'Sentry'], status: '' });
  const [draft, setDraft] = useState(loadDraft);
  const [submitState, setSubmitState] = useState({ busy: false, message: '', error: false });
  const hung = useRef(new Map());
  const hungSize = useRef(3);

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

  // Every bot that can be picked: the examples, then each submitted name's current bot.
  const bots = useMemo(() => [...EXAMPLE_BOTS, ...stored], [stored]);
  const draftBot = useMemo(() => ({ key: 'draft', name: draft.name.trim() || 'My draft', code: draft.code }), [draft]);
  const choices = useMemo(() => [...bots, draftBot], [bots, draftBot]);

  // Record the watched pairing whenever the choice changes.
  const watchA = choices.find((c) => c.key === watch.a) || choices[0];
  const watchB = choices.find((c) => c.key === watch.b) || choices[1];
  const watchCodes = `${watchA.code}\u0000${watchB.code}`;
  useEffect(() => {
    if (!arena) return undefined;
    let cancelled = false;
    const names = [watchA.name, watchB.name];
    setReplay({ rounds: null, teamSize, names, status: `Playing ${arena.rules.rounds} rounds…` });
    // A draft being typed would otherwise be replayed on every keystroke.
    const timer = setTimeout(async () => {
      try {
        // A draft can change, so its "never returned" verdict must not be remembered.
        hung.current.delete('draft');
        // A bot can be fine with few ships and too slow with many, so forget verdicts from other sizes.
        if (hungSize.current !== teamSize) { hung.current.clear(); hungSize.current = teamSize; }
        const rounds = await playPairing(arena.sandbox, arena.rules, watchA, watchB, teamSize, true, hung.current);
        if (!cancelled) setReplay({ rounds, teamSize, names, status: rounds[0].frames ? '' : outcomeText(rounds[0], names) });
      } catch (e) {
        if (!cancelled) setReplay({ rounds: null, teamSize, names, status: `The arena stopped: ${e.message}` });
      }
    }, watchA.key === 'draft' || watchB.key === 'draft' ? 600 : 0);
    return () => { cancelled = true; clearTimeout(timer); };
    // The bots are identified by key and source text; the objects themselves change every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [arena, watch.a, watch.b, watch.nonce, teamSize, watchCodes, watchA.name, watchB.name]);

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
      setSubmitState({ busy: false, message: `Saved "${data.name}" as bot ${data.id}. Pick it under “Watch a pairing”.`, error: false });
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
          Two teams of ships orbit a planet and shoot at each other. Each team is flown by a bot: a short JavaScript function
          that sees the whole world every tick and chooses left thruster, right thruster and fire. Every ship on a
          team runs the same code; each knows its own id and colour. You choose how many ships each team gets. Submit a bot under a name, then pit it against any other.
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
              <h2 className="text-2xl font-medium text-gray-900 mb-2">Watch a pairing</h2>
              <p className="text-gray-600 text-sm max-w-3xl mb-4">
                A pairing is {rules.rounds} rounds, on seeds 1 to {rules.rounds}. They are played in your browser and shown one after another;
                select a square under the arena to jump to a round.
              </p>
              <div className="flex flex-wrap items-center gap-2 mb-4 text-sm">
                {select('a')}<span className="text-gray-500">against</span>{select('b')}
                <label className="text-gray-600" htmlFor="case6-team-size">Ships per team</label>
                <select id="case6-team-size" className="border border-gray-300 rounded px-2 py-1" value={teamSize} onChange={(e) => { setTeamSize(Number(e.target.value)); setWatch((w) => ({ ...w, round: 0 })); }}>
                  {Array.from({ length: rules.maxTeamSize }, (_, i) => <option key={i + 1} value={i + 1}>{i + 1}</option>)}
                </select>
                <button type="button" className="px-3 py-1.5 border border-gray-300 rounded hover:border-gray-500" onClick={() => setWatch((w) => ({ ...w, round: 0, nonce: w.nonce + 1 }))}>
                  Play again
                </button>
              </div>
              <div className="max-w-2xl">
                <Viewer
                  key={`${watch.a}|${watch.b}|${watch.round}|${watch.nonce}|${replay.teamSize}|${replay.rounds ? 'ready' : 'waiting'}`}
                  rules={rules} teamSize={replay.teamSize} names={replay.names} rounds={replay.rounds?.[0]?.frames ? replay.rounds : null} startRound={watch.round} status={replay.status}
                />
              </div>
            </section>

            <section className="mb-14">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">Submitted bots</h2>
              <p className="text-gray-600 text-sm max-w-3xl mb-4">
                The current bot for each name. {total} {total === 1 ? 'submission is' : 'submissions are'} stored in all.
              </p>
              {loadError && <p className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded p-3 mb-4">{loadError}</p>}
              {!loadError && stored.length === 0 && <p className="text-sm text-gray-500">Nobody has submitted a bot yet.</p>}
              {stored.length > 0 && (
                <ul className="max-w-3xl divide-y divide-gray-100 text-sm">
                  {stored.map((bot) => (
                    <li key={bot.key} className="py-2 flex flex-wrap items-center gap-x-3 gap-y-1">
                      <span className="text-gray-900 break-all">{bot.name}</span>
                      <span className="text-gray-400">#{bot.id}</span>
                      <span className="text-gray-400">{new Date(bot.created_at).toLocaleDateString()}</span>
                      <button type="button" className="ml-auto text-blue-600 hover:text-blue-800" onClick={() => { setWatch((w) => ({ ...w, a: bot.key, round: 0, nonce: w.nonce + 1 })); window.scrollTo({ top: 0, behavior: 'smooth' }); }}>
                        Watch as the first team
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section className="mb-14">
              <h2 className="text-2xl font-medium text-gray-900 mb-2">Submit a bot</h2>
              <p className="text-gray-600 text-sm max-w-3xl mb-4">
                Edit the code, then choose “Try my draft” to play it against any bot before you submit.
                Submissions are public and permanent. Submitting under a name that already exists replaces that name’s current bot,
                and there are no accounts, so anyone can do that to any name.
              </p>
              <form onSubmit={submit} className="max-w-3xl">
                <label className="block text-sm font-medium text-gray-900 mb-1" htmlFor="case6-name">Bot name</label>
                <input
                  id="case6-name" type="text" maxLength={MAX_NAME} value={draft.name} placeholder="Shown to everyone"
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
                <li>A team is 1 to {rules.maxTeamSize} ships running the same code; both teams get the same number. <code>obs.self.id</code> counts from 0, <code>obs.self.color</code> is the team’s colour and <code>obs.rules.teamSize</code> is the size of this match.</li>
                <li>Both thrusters give full thrust ahead. One thruster gives half thrust and turns the ship: left alone turns clockwise, right alone counter-clockwise.</li>
                <li>A ship can fire at most {rules.maxShots} shots in any {rules.shotWindow} ticks. Each hit costs {rules.bulletDamage} of {rules.hull} hull. {rules.friendlyFire ? 'Friendly fire is on: a bullet hurts any ship except the one that fired it.' : 'Bullets pass through teammates.'}</li>
                <li>The planet pulls ships and bullets with inverse-square gravity. Hitting it costs hull in proportion to impact speed, then the ship bounces.</li>
                <li>The arena is {rules.size} × {rules.size} and wraps at every edge. Teams start on opposite sides in a circular orbit.</li>
                <li>A team loses when its last ship is destroyed. A round lasts at most {rules.maxTicks} ticks; after that the team with more total hull wins.</li>
                <li><code>obs</code> is the whole world: <code>tick</code>, <code>rules</code>, <code>self</code>, <code>allies</code>, <code>enemies</code>, <code>planet</code> and <code>bullets</code>. Angles are radians, 0 points right, and they grow clockwise because y points down.</li>
                <li>Bots are stateless: the code is evaluated afresh every tick for every ship, so nothing carries over and ships cannot talk to each other. <code>Math.random()</code> is seeded, so a round always replays the same way.</li>
                <li>A bot that does not compile loses the round. A team that uses more than {rules.cpuMsPerShip} ms of thinking time per ship in a round loses it; this limit depends on your computer’s speed.</li>
                <li>Bots run in a sandboxed worker with no access to this page or the network. Memory is not limited.</li>
              </ul>
            </section>
          </>
        )}
      </div>
    </div>
  );
}

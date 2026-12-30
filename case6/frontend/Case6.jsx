import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import Plot from '../../src/components/Plot';
import { makeGame, step, tally, N, TURNS, TEAM, RED, RED_HALF, BLUE, BLUE_HALF, ACTION_NAMES } from './engine.js';
import { BOTS } from './bots.js';
import { encodeBattle, decodeBattle, compileRobot } from './link.js';

const CELL = 13;
const SIZE = N * CELL;
const RED_FILL = '#ef4444';
const BLUE_FILL = '#3b82f6';
const SIDE_NAMES = ['Red', 'Blue'];
const SIDE_TEXT = ['text-red-600', 'text-blue-600'];

const CELL_FILL = { [RED]: '#ef4444', [RED_HALF]: '#fca5a5', [BLUE]: '#3b82f6', [BLUE_HALF]: '#93c5fd' };

const SAMPLE_CODE = `// All of your robots run this. The 5x5 window is given row by row, north first;
// index 12 is the robot's own cell, and its neighbours are N = 7, E = 13, S = 17, W = 11.
// nums[25]:  the numbers 0..5.
// cells[25]: 0 = blank, 1 = your colour, 2 = your half colour, 3 = their colour, 4 = their half colour.
// who[25]:   0 = nobody, 1 = a team-mate, 2 = one of their robots.
// r: a random integer 0..1024.
// out[9]: the numbers in the 3x3 block around you (index 4 is your cell; N = 1, E = 5, S = 7, W = 3).
// Return 0-3 to move N/E/S/W, 4-7 to lay your colour, 8-11 to erase.
// This one lays a stripe to its north as it walks east.
if (cells[7] === 0 && who[7] !== 2) return 4;       // colour the cell to the north
if (cells[13] < 3 && who[13] === 0) return 1;      // step east
if (cells[13] >= 3) return 9;                      // their colour in the way: erase it
return r % 4;                                      // a robot is in the way: step somewhere else
`;

function draw(canvas, g) {
  const ctx = canvas.getContext('2d');
  const scale = canvas.width / SIZE;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '8px ui-monospace, monospace';
  for (let i = 0; i < N * N; i++) {
    const x = (i % N) * CELL;
    const y = Math.floor(i / N) * CELL;
    const c = g.cols[i];
    ctx.fillStyle = CELL_FILL[c] || '#ffffff';
    ctx.fillRect(x, y, CELL, CELL);
    ctx.strokeStyle = '#e5e7eb';
    ctx.strokeRect(x + 0.5, y + 0.5, CELL, CELL);
    if (g.nums[i]) {
      ctx.fillStyle = c === RED || c === BLUE ? 'rgba(255,255,255,0.9)' : '#374151';
      ctx.fillText(g.nums[i], x + CELL / 2, y + CELL / 2 + 1);
    }
  }
  g.pos.forEach((robots, team) =>
    robots.forEach((p) => {
      const x = (p % N) * CELL + CELL / 2;
      const y = Math.floor(p / N) * CELL + CELL / 2;
      ctx.beginPath();
      ctx.arc(x, y, CELL / 2 - 2, 0, 2 * Math.PI);
      ctx.fillStyle = team === 0 ? '#7f1d1d' : '#1e3a8a';
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
      ctx.lineWidth = 1;
    }),
  );
}

function ScoreTrace({ history }) {
  // history: [[red, blue], ...] sampled once per round (every robot has had a turn)
  const w = 520;
  const h = 90;
  const top = N * N;
  const line = (k) =>
    history.map((s, i) => `${((i * 2 * TEAM) / TURNS) * w},${h - (s[k] / top) * (h - 4) - 2}`).join(' ');
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-[520px] border border-gray-200 rounded bg-white" role="img" aria-label="Coloured cells of each team over the game">
      <polyline points={line(0)} fill="none" stroke={RED_FILL} strokeWidth="2" />
      <polyline points={line(1)} fill="none" stroke={BLUE_FILL} strokeWidth="2" />
      <text x="4" y="12" fontSize="10" fill="#6b7280">{top} cells</text>
    </svg>
  );
}

// `start` is { redId, blueId, seed } (any of them may be missing): the arena takes these up when
// it is first shown and again whenever the object changes, which is how a link sets up a battle.
function Arena({ bots, start }) {
  const canvasRef = useRef(null);
  const [redId, setRedId] = useState(start?.redId || 'warden');
  const [blueId, setBlueId] = useState(start?.blueId || 'raider');
  const [seed, setSeed] = useState(start?.seed ?? 1);
  const [link, setLink] = useState(null);
  useEffect(() => {
    if (!start) return;
    if (start.redId) setRedId(start.redId);
    if (start.blueId) setBlueId(start.blueId);
    if (start.seed != null) setSeed(start.seed);
  }, [start]);
  const [speed, setSpeed] = useState(16);
  const [running, setRunning] = useState(false);
  const [, setTick] = useState(0);
  const gameRef = useRef(null);
  const historyRef = useRef([]);

  const find = useCallback((id) => (bots.find((b) => b.id === id) || bots[0]).bot, [bots]);

  const reset = useCallback(() => {
    gameRef.current = makeGame(seed);
    historyRef.current = [tally(gameRef.current)];
    setTick((t) => t + 1);
  }, [seed]);

  useEffect(() => {
    reset();
  }, [reset, redId, blueId]);

  const advance = useCallback(
    (n) => {
      const g = gameRef.current;
      const pair = [find(redId), find(blueId)];
      for (let i = 0; i < n && step(g, pair); i++) {
        if (g.turn % (2 * TEAM) === 0) historyRef.current.push(tally(g));
      }
      if (g.turn >= TURNS) setRunning(false);
      setTick((t) => t + 1);
    },
    [find, redId, blueId],
  );

  useEffect(() => {
    if (!running) return undefined;
    const id = setInterval(() => advance(speed), 30);
    return () => clearInterval(id);
  }, [running, speed, advance]);

  const g = gameRef.current;
  const land = g ? { score: tally(g) } : null;
  useEffect(() => {
    if (canvasRef.current && g) draw(canvasRef.current, g);
  });

  if (!g) return null;
  const done = g.turn >= TURNS;
  const makeLink = () => {
    const side = (id) => {
      const b = bots.find((x) => x.id === id) || bots[0];
      return b.code != null ? { code: b.code } : { id: b.id };
    };
    const url = `${window.location.origin}${window.location.pathname}#${encodeBattle({ red: side(redId), blue: side(blueId), seed })}`;
    setLink(url);
    navigator.clipboard?.writeText(url).catch(() => {});
  };
  const select = (value, set, label) => (
    <label className="text-sm text-gray-700">
      {label}{' '}
      <select value={value} onChange={(e) => set(e.target.value)} className="border border-gray-300 rounded px-2 py-1">
        {bots.map((b) => (
          <option key={b.id} value={b.id}>{b.name}</option>
        ))}
      </select>
    </label>
  );
  const button = 'px-3 py-1 text-sm border border-gray-300 rounded hover:border-gray-500 disabled:opacity-40';

  return (
    <div>
      <div className="flex flex-wrap items-center gap-3 mb-3">
        {select(redId, setRedId, <span className="text-red-600 font-medium">Red</span>)}
        {select(blueId, setBlueId, <span className="text-blue-600 font-medium">Blue</span>)}
        <label className="text-sm text-gray-700">
          Seed{' '}
          <input
            type="number"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value) || 0)}
            className="border border-gray-300 rounded px-2 py-1 w-20"
          />
        </label>
      </div>
      <div className="flex flex-wrap items-center gap-2 mb-3">
        <button className={button} onClick={() => setRunning(!running)} disabled={done}>
          {running ? 'Pause' : 'Play'}
        </button>
        <button className={button} onClick={() => advance(1)} disabled={running || done}>Step</button>
        <button className={button} onClick={() => advance(TURNS)} disabled={done}>Skip to end</button>
        <button className={button} onClick={() => { setRunning(false); reset(); }}>Reset</button>
        <button className={button} onClick={makeLink}>Link to this battle</button>
        <label className="text-sm text-gray-700 flex items-center gap-2">
          Speed
          <input type="range" min="1" max="160" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
        </label>
      </div>
      {link && (
        <input
          readOnly
          value={link}
          onFocus={(e) => e.target.select()}
          aria-label="Link to this battle"
          className="w-full max-w-[520px] mb-3 text-xs font-mono border border-gray-300 rounded px-2 py-1 bg-gray-50"
        />
      )}
      <canvas
        ref={canvasRef}
        width={SIZE * 2}
        height={SIZE * 2}
        className="w-full max-w-[520px] border border-gray-300 rounded"
        data-testid="arena"
      />
      <div className="mt-2 text-sm text-gray-700 flex flex-wrap gap-x-6 gap-y-1">
        <span>Turn {g.turn} / {TURNS}</span>
        <span className="text-red-600 font-medium" data-testid="red-score">Red {land.score[0]}</span>
        <span className="text-blue-600 font-medium" data-testid="blue-score">Blue {land.score[1]}</span>
        {done && (
          <span className="font-medium text-gray-900">
            {land.score[0] === land.score[1] ? 'Draw' : `${land.score[0] > land.score[1] ? 'Red' : 'Blue'} wins`}
          </span>
        )}
      </div>
      <div className="text-xs text-gray-500 h-4 mt-1">
        {g.last && (
          <span>
            Last turn: <span className={SIDE_TEXT[g.last.team]}>{SIDE_NAMES[g.last.team]} {g.last.k + 1}</span> drew {g.last.r} and chose{' '}
            {ACTION_NAMES[g.last.action] || 'no action'}
            {g.last.legal ? '' : ' (illegal, cancelled)'}
          </span>
        )}
      </div>
      <div className="mt-3">
        <ScoreTrace history={historyRef.current} />
      </div>
    </div>
  );
}

function Tournament({ data }) {
  const cell = (a, b) => data.results.find((r) => r.a === a && r.b === b);
  const ranked = data.bots
    .map((bot) => {
      const rows = data.results.filter((r) => r.a === bot.id && r.b !== bot.id);
      const games = rows.reduce((s, r) => s + r.games, 0);
      return {
        ...bot,
        winRate: rows.reduce((s, r) => s + r.wins + r.draws / 2, 0) / games,
        cells: rows.reduce((s, r) => s + r.cellsFor * r.games, 0) / games,
      };
    })
    .sort((x, y) => y.winRate - x.winRate);
  return (
    <div className="overflow-x-auto">
      <table className="text-sm border-collapse">
        <thead>
          <tr>
            <th className="p-2 text-left font-medium text-gray-500">Team (row) vs</th>
            {ranked.map((b) => (
              <th key={b.id} className="p-2 font-medium text-gray-700">{b.name}</th>
            ))}
            <th className="p-2 font-medium text-gray-700 border-l border-gray-200">Overall</th>
          </tr>
        </thead>
        <tbody>
          {ranked.map((a) => (
            <tr key={a.id} className="border-t border-gray-200">
              <td className="p-2 font-medium text-gray-900">{a.name}</td>
              {ranked.map((b) => {
                const r = cell(a.id, b.id);
                const rate = (r.wins + r.draws / 2) / r.games;
                const mirror = a.id === b.id;
                return (
                  <td
                    key={b.id}
                    className="p-2 text-center whitespace-nowrap"
                    style={{ backgroundColor: mirror ? '#f9fafb' : `rgba(34,197,94,${0.45 * rate})` }}
                    title={`${r.wins} wins, ${r.draws} draws, ${r.losses} losses`}
                  >
                    <div className="text-gray-900">{mirror ? '–' : `${Math.round(100 * rate)}%`}</div>
                    <div className="text-xs text-gray-600">{r.cellsFor.toFixed(0)} – {r.cellsAgainst.toFixed(0)}</div>
                  </td>
                );
              })}
              <td className="p-2 text-center border-l border-gray-200 whitespace-nowrap">
                <div className="text-gray-900">{Math.round(100 * a.winRate)}%</div>
                <div className="text-xs text-gray-600">{a.cells.toFixed(0)} cells</div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-xs text-gray-500 mt-2">
        Each pair played {2 * data.seeds} games of {data.turns} turns: {data.seeds} random starting layouts, each with the row team
        as red and again as blue. Top line: share of games the row team won (draws count half). Bottom line: mean coloured cells at the
        end, row team – column team. Overall excludes mirror matches.
      </p>
    </div>
  );
}

function parseCsv(text) {
  const [head, ...lines] = text.trim().split('\n');
  const names = head.split(',');
  const cols = Object.fromEntries(names.map((n) => [n, []]));
  for (const line of lines) line.split(',').forEach((v, i) => cols[names[i]].push(Number(v)));
  return cols;
}

// Opponents the Learned robot was trained against, weakest first, with the colours of their traces.
const TRACE_COLORS = { painter: '#9ca3af', raider: '#f59e0b', vandal: '#a855f7', warden: '#10b981', sapper: '#3b82f6', pair: '#ef4444' };

function Workshop({ onCompile, active }) {
  const [code, setCode] = useState(SAMPLE_CODE);
  const [message, setMessage] = useState(null);
  const compile = () => {
    try {
      onCompile(compileRobot(code), code);
      setMessage({ ok: true, text: 'Compiled. "Custom" is now in the robot menus above.' });
    } catch (e) {
      setMessage({ ok: false, text: `Error: ${e.message}` });
    }
  };
  return (
    <div>
      <textarea
        value={code}
        onChange={(e) => setCode(e.target.value)}
        spellCheck={false}
        rows={14}
        className="w-full font-mono text-xs border border-gray-300 rounded p-3 bg-gray-50"
        aria-label="Robot code"
      />
      <div className="flex items-center gap-3 mt-2">
        <button onClick={compile} className="px-4 py-2 text-sm bg-gray-900 text-white rounded hover:bg-gray-700">
          {active ? 'Recompile' : 'Compile'}
        </button>
        {message && <span className={`text-sm ${message.ok ? 'text-green-700' : 'text-red-700'}`}>{message.text}</span>}
      </div>
    </div>
  );
}

// Robot code that arrived in a link is shown, and compiled only when the visitor asks for it.
function LinkedRobots({ battle, onLoad, error }) {
  const sides = [['Red', battle.red], ['Blue', battle.blue]].filter(([, side]) => side?.code != null);
  return (
    <div className="mb-4 border border-amber-300 bg-amber-50 rounded p-4" data-testid="linked-robots">
      <p className="text-sm text-gray-800 mb-2">
        This link carries robot code for {sides.map(([name]) => name).join(' and ')}. It will run in your browser, like
        anything typed into &quot;Write your own&quot; below. Read it first if you do not trust where the link came from.
      </p>
      {sides.map(([name, side]) => (
        <details key={name} className="mb-2">
          <summary className="text-sm text-gray-700 cursor-pointer">{name} robot code ({side.code.length.toLocaleString()} characters)</summary>
          <pre className="mt-1 max-h-64 overflow-auto text-xs font-mono bg-white border border-gray-200 rounded p-2 whitespace-pre-wrap break-all">{side.code}</pre>
        </details>
      ))}
      <div className="flex items-center gap-3">
        <button onClick={onLoad} className="px-4 py-2 text-sm bg-gray-900 text-white rounded hover:bg-gray-700">
          Load the linked robots
        </button>
        {error && <span className="text-sm text-red-700">{error}</span>}
      </div>
    </div>
  );
}

const LINK_IDS = { red: 'link-red', blue: 'link-blue' };
const LINK_NAMES = { red: 'Linked robot (red)', blue: 'Linked robot (blue)' };

export default function Case6() {
  const [tournament, setTournament] = useState(null);
  const [custom, setCustom] = useState(null);
  const [training, setTraining] = useState(null);
  // A battle named in the address (see link.js). Built-in robots and the seed apply at once;
  // robot code waits for the visitor to press the button.
  const [battle] = useState(() => decodeBattle(window.location.hash));
  const [linked, setLinked] = useState([]); // compiled robots from the link, as arena entries
  const [linkError, setLinkError] = useState(null);
  const [start, setStart] = useState(() =>
    battle ? { redId: battle.red?.id, blueId: battle.blue?.id, seed: battle.seed } : null,
  );
  const pending = battle && linked.length === 0 && (battle.red?.code != null || battle.blue?.code != null);
  const loadLinked = () => {
    try {
      const made = ['red', 'blue']
        .filter((k) => battle[k]?.code != null)
        .map((k) => ({ id: LINK_IDS[k], name: LINK_NAMES[k], bot: compileRobot(battle[k].code), code: battle[k].code, side: k }));
      setLinked(made);
      setLinkError(null);
      const pick = (k) => (made.some((m) => m.side === k) ? LINK_IDS[k] : battle[k]?.id);
      setStart({ redId: pick('red'), blueId: pick('blue'), seed: battle.seed });
    } catch (e) {
      setLinkError(`Error: ${e.message}`);
    }
  };

  useEffect(() => {
    const base = `${import.meta.env.BASE_URL}case6/data/`;
    fetch(`${base}tournament.json`).then((r) => r.json()).then(setTournament).catch(() => {});
    fetch(`${base}learned_training.csv`).then((r) => r.text()).then((t) => setTraining(parseCsv(t))).catch(() => {});
  }, []);

  const bots = useMemo(
    () => [...BOTS, ...(custom ? [{ id: 'custom', name: 'Custom', ...custom }] : []), ...linked],
    [custom, linked],
  );

  const h2 = 'text-2xl font-light text-gray-900 mb-4';
  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-4xl mx-auto px-6 py-16">
        <Link to="/" className="text-blue-600 hover:text-blue-800 text-sm">← Back to case studies</Link>
        <header className="mt-6 mb-10">
          <h1 className="text-4xl font-light text-gray-900 mb-2">Case Study 6: Colour Wars</h1>
          <p className="text-gray-600">
            Two teams of {TEAM} robots share a {N}×{N} torus. A robot can walk, lay its team&apos;s colour, and wear colour
            away. Its own colour is open ground to its team and a wall to the other, and the team with more colour on
            the board at the end wins. Each robot sees only the 5×5 patch
            around it and does not know where it is; the only memory, and the only way to talk to a team-mate, is the
            numbers the robots write on the floor.
          </p>
        </header>

        <section className="mb-12">
          <h2 className={h2}>Rules</h2>
          <ul className="list-disc pl-6 space-y-2 text-gray-700">
            <li>The world is a {N}×{N} grid that wraps around at the edges. Every cell has a number from 0 to 5 and is blank, red, half-red, blue or half-blue. At the start every cell is blank and every number is 0.</li>
            <li>
              Each team has {TEAM} robots, which start on random cells. No part of the board is special, and a robot is
              told nothing about where it is.
            </li>
            <li>One robot acts per turn, the teams alternating, red first, for {TURNS} turns in total ({TURNS / (2 * TEAM)} per robot). All the robots of a team run the same program.</li>
            <li>
              On its turn a robot picks one of 12 actions: <strong>move</strong> north, south, east or west onto a cell
              that is blank or its own team&apos;s colour; <strong>lay</strong> its colour on a neighbouring cell, which raises it one
              step (blank becomes half colour, its own half colour becomes full); or <strong>erase</strong> a
              neighbouring coloured cell of either team by one step (full becomes half, half becomes blank).
            </li>
            <li>
              A half-coloured cell cannot be erased to blank while any of its four neighbours is the full colour of the
              same team. So a lone half cell falls to a single erase, and a half cell next to a full one is protected.
            </li>
            <li>
              <strong>Encouragement.</strong> A robot with a team-mate anywhere in its 5×5 window may erase the other
              team&apos;s half colour to blank even when it is protected.
            </li>
            <li>
              For free, every turn, a robot reads the numbers and colours in the 5×5 window centred on it, sees any
              robots in that window (and whose they are), and may rewrite the numbers in the 3×3 block centred on it.
            </li>
            <li>
              What it does is a deterministic function of that window and one random integer from 0 to 1024. It has no
              other memory.
            </li>
            <li>An illegal action is cancelled and the turn is lost.</li>
            <li>
              <strong>Scoring.</strong> When the game ends, a team scores one point for every cell carrying its colour.
              Half colour counts the same as full. The team with more wins.
            </li>
          </ul>
          <p className="text-sm text-gray-500 mt-4">
            Details the rules above leave open, as implemented here: two robots cannot share a cell; a robot
            cannot colour a cell one of the other team&apos;s robots is standing on; a robot may erase its own team&apos;s
            colour; half colour blocks the other team just as full colour does; numbers are written before the action,
            even if the action turns out to be illegal. In the arena, full colour is strong and half colour is pale.
          </p>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Arena</h2>
          {pending && <LinkedRobots battle={battle} onLoad={loadLinked} error={linkError} />}
          <Arena bots={bots} start={start} />
        </section>

        <section className="mb-12">
          <h2 className={h2}>The robots</h2>
          <p className="text-gray-700 mb-4">All hand-written except the last.</p>
          <dl className="space-y-3">
            {BOTS.map((b) => (
              <div key={b.id}>
                <dt className="font-medium text-gray-900">{b.name}</dt>
                <dd className="text-gray-700">{b.blurb}</dd>
              </div>
            ))}
          </dl>
          <p className="text-gray-700 mt-4">
            The hand-written ones are one routine with different switches; of those, only Herald and Legion write numbers on the floor. Scribe, a learned robot, writes them too.
          </p>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Tournament</h2>
          {tournament ? <Tournament data={tournament} /> : <p className="text-gray-500">Loading tournament results…</p>}
          <div className="text-gray-700 mt-4 space-y-3">
            <p>
              The four learned robots beat every hand-written team in 99 or 100 games of 100; see below. The hand-written teams
              form a ladder, each rung adding one idea to the one below.
            </p>
            <ul className="list-disc pl-6 space-y-1">
              <li>Raider (wipe unprotected enemy colour) beats Painter in all 100 games.</li>
              <li>Vandal (also finish your own cells) beats Raider 82 to 18.</li>
              <li>Warden (finish only as many cells as protection needs) beats Vandal 95 to 5.</li>
              <li>Sapper (attack protected colour methodically) beats Warden 75 to 24.</li>
              <li>Pair (stay with a team-mate at the front, to use encouragement) beats Sapper 65 to 35 and Warden 85 to 15.</li>
            </ul>
            <p>
              The floor numbers have not paid for themselves. Herald is level with Warden (48 to 52) and Legion is level
              with Pair (47 to 53).
            </p>
            <p>
              The steps get smaller towards the top: 100, 82, 95, 75, then 65 wins in 100. Mean scores between
              neighbouring rungs at the top are close, 769 to 732 for Pair against Sapper.
            </p>
          </div>
        </section>

        <section className="mb-12">
          <h2 className={h2}>The learned robot</h2>
          <p className="text-gray-700 mb-4">
            The Learned robot is a linear policy with 603 weights. For each direction it turns its window so that
            direction points north and adds up one weight per cell for the cell&apos;s colour and one for who is
            standing there, giving a score for moving, laying and erasing that way. Illegal actions are struck out and
            the action is drawn from the softmax of the rest. It does not read or write the floor numbers. It was
            trained from all-zero weights by an evolution strategy: each generation tries 40 pairs of opposite random
            changes, each candidate plays twelve games (two against each of Painter, Raider, Vandal, Warden, Sapper
            and Pair), and the weights move towards the changes that finished further ahead.
          </p>
          {training ? (
            <Plot
              data={Object.keys(TRACE_COLORS).map((id) => ({
                x: training.generation,
                y: training[id],
                mode: 'lines',
                name: `vs ${BOTS.find((b) => b.id === id).name}`,
                line: { color: TRACE_COLORS[id], width: 2 },
              }))}
              layout={{
                title: { text: 'Learned robot: mean margin over 20 held-out games per opponent', font: { size: 15 } },
                xaxis: { title: { text: 'Generation' } },
                yaxis: { title: { text: 'Own cells − their cells' }, zeroline: true, zerolinecolor: '#6b7280' },
                margin: { t: 50, r: 20 },
                legend: { orientation: 'h', y: -0.25 },
                autosize: true,
              }}
              useResizeHandler
              style={{ width: '100%', height: '420px' }}
              config={{ displayModeBar: false }}
            />
          ) : (
            <p className="text-gray-500">Loading training history…</p>
          )}
          <div className="text-gray-700 mt-4 space-y-3">
            <p>
              Training ran for 300 generations (288,000 games). The robot starts 1,126 cells behind on average. By
              generation 30 it is ahead of all six opponents on held-out layouts, and by the end it is ahead of Pair, the
              best hand-written team, by 861 cells.
            </p>
            <p>
              In the tournament it wins all 100 games against every hand-written team, 1,246 cells to 305 against
              Pair.
            </p>
            <p>
              It does not win in the opening. In one game against Pair that was looked at closely, the two were level
              at turn 3,000 (664 cells to 649) and the Learned robot then took ground steadily to finish 1,226 to 313.
              Over the last 10,000 turns of three such games it erased about twice as often as Pair (4,609 erases to
              2,272), moved less (6,030 moves to 8,901), and had a team-mate in sight on 59% of its turns against
              Pair&apos;s 22%.
            </p>
          </div>
        </section>

        <section className="mb-12">
          <h2 className={h2}>A learner that uses the numbers</h2>
          <div className="text-gray-700 space-y-3">
            <p>
              The Scribe robot is the same kind of policy with the floor numbers added. Each of its scores also adds
              one weight per cell for the number on that cell, and six further scores, one per number, decide what it
              writes on its own cell: it writes the number with the highest score. That is 3,159 weights. To compare
              like with like, six policies were trained from all-zero weights in exactly the same way for 600
              generations: three that see and write numbers and three that do not, with three different random seeds.
              Scribe is the first of the three that use numbers.
            </p>
            <p>
              All three learned the same habit. A robot writes one fixed number (2 in two runs, 5 in the third) on
              every cell it stands on, whatever the cell&apos;s colour, so the team leaves a trail of where it has
              been: about 1,350 of the 1,600 cells carry the mark at the end of a game against Pair. When a robot
              moves, it steps onto a marked cell about half the time, although about 70% of the cells open to it are
              marked. It prefers ground nobody on its team has stood on.
            </p>
            <p>
              The numbers matter to these robots. Shown 0 everywhere and stopped from writing, the same three
              policies lose to their own unaltered selves in 298 of 300 games, and their mean score against Pair
              falls from 1,300 cells to 986. That measures how much they lean on the marks, not what the marks are
              worth: they were never trained to play without them.
            </p>
            <p>
              What the marks are worth is the comparison with the three policies trained without them, and there the
              numbers have not paid. Against Pair the two kinds are close: 1,300 cells to 230 with numbers, 1,272 to
              259 without, every game won either way. Against each other, over 900 games (each of the three against
              each of the other three, 100 games a pairing), the policies with numbers won 279 and lost 620, 701 cells
              to 824 on average. None of them was trained against another learned policy, and the result depends a
              good deal on the seed: one of the three mute policies lost to two of the three that use numbers. In the
              tournament above, Scribe loses to the original Learned robot 33 to 67.
            </p>
          </div>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Self-play</h2>
          <div className="text-gray-700 space-y-3">
            <p>
              None of the policies above had ever played another learned policy. So each of the six was trained for
              500 more generations against itself: a copy of its weights is frozen at the start and again every 25
              generations, and each candidate plays Pair, the newest frozen copy and four copies drawn at random from
              the pool. A policy only ever meets its own kind. Learned II and Scribe II in the arena are the two that
              started from seed 0.
            </p>
            <p>
              Self-play made every one of them far stronger against learned opponents. The three without numbers
              beat the policies they started from in 296 of 300 games, and the three with numbers in all 300. Against
              the original Learned robot they win 297 and 283 of 300. Against Pair they still win every game, by a
              little less than before (1,227 cells to 327 without numbers, 1,252 to 284 with).
            </p>
            <p>
              On the question of whether numbers help, self-play moved the answer from &quot;no&quot; to
              &quot;about level&quot;. Over the same 900 games as before, the policies with numbers now win 391 and
              lose 509 (755 cells to 793), up from 279 and 620. Two of the three are level with the mute policies
              (308 wins in 600 games); the third, Scribe II, is the weak one and loses to Learned II 31 to 69 in the
              tournament. Three seeds a side cannot separate that from luck in training.
            </p>
            <p>
              The marks matter less after self-play. The robots still write one on every cell they stand on, but
              with the numbers taken away they now beat Pair 1,149 to 379, down only from 1,252 to 284, and they
              win 89 of 300 games against their own unaltered selves, where before self-play they won 2.
            </p>
          </div>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Write your own</h2>
          <p className="text-gray-700 mb-3">
            The body of a function that all of your robots run. It then appears as &quot;Custom&quot; in the arena menus.
            &quot;Link to this battle&quot; in the arena gives an address that opens the same robots and seed for someone
            else, your code included. AI agents: the rules, a test script and the link format are in{' '}
            <a href={`${import.meta.env.BASE_URL}llms.txt`} className="text-blue-600 hover:text-blue-800">llms.txt</a>.
          </p>
          <Workshop onCompile={(bot, code) => setCustom({ bot, code })} active={!!custom} />
        </section>
      </div>
    </div>
  );
}

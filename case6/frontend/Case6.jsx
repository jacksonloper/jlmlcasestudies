import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import Plot from '../../src/components/Plot';
import { makeGame, step, N, TURNS, RED, BLUE, VOID, HALF, ACTION_NAMES } from './engine.js';
import * as engine from './engine.js';
import { BOTS } from './bots.js';

const CELL = 26;
const SIZE = N * CELL;
const RED_FILL = '#ef4444';
const BLUE_FILL = '#3b82f6';
const SIDE_NAMES = ['Red', 'Blue'];
const SIDE_TEXT = ['text-red-600', 'text-blue-600'];

const SAMPLE_CODE = `// nums[25], cols[25]: the 5x5 window, row by row, north first. Index 12 is your own cell.
// cols: 0 = blank, 1 = your colour, 2 = enemy colour, 3 = the other robot, 4 = void, 5 = half-erased void.
// r: a random integer 0..1024.
// out[9]: the numbers in the 3x3 block around you (index 4 is your cell). Change them to write.
// Neighbours are at N = 7, E = 13, S = 17, W = 11 in nums/cols and 1, 5, 7, 3 in out.
// Return 0-3 to move N/E/S/W, 4-7 to paint, 8-11 to erase, 12-15 to lay void.
const ADJ = [7, 13, 17, 11];
const blank = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === 0);
const enemy = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === 2);
const own = [0, 1, 2, 3].filter((d) => cols[ADJ[d]] === 1 || cols[ADJ[d]] >= 4);
out[4] = Math.min(5, nums[12] + 1);                      // count visits to this cell
if (enemy.length) return 8 + enemy[r % enemy.length];    // erase enemy paint
if (blank.length > 1) return 4 + blank[r % blank.length]; // paint, but keep one exit
if (blank.length === 1) return blank[0];                  // leave by the last exit
return own.length ? 8 + own[r % own.length] : -1;         // boxed in: dig out
`;

function draw(canvas, g) {
  const ctx = canvas.getContext('2d');
  const scale = canvas.width / SIZE;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '11px ui-monospace, monospace';
  for (let i = 0; i < N * N; i++) {
    const x = (i % N) * CELL;
    const y = Math.floor(i / N) * CELL;
    const c = g.cols[i];
    ctx.fillStyle = c === RED ? RED_FILL : c === BLUE ? BLUE_FILL : c === VOID ? '#1f2937' : c === HALF ? '#9ca3af' : '#ffffff';
    ctx.fillRect(x, y, CELL, CELL);
    ctx.strokeStyle = '#e5e7eb';
    ctx.strokeRect(x + 0.5, y + 0.5, CELL, CELL);
    if (g.nums[i]) {
      ctx.fillStyle = c ? 'rgba(255,255,255,0.9)' : '#6b7280';
      ctx.fillText(g.nums[i], x + CELL / 2, y + CELL / 2 + 1);
    }
  }
  g.pos.forEach((p, who) => {
    const x = (p % N) * CELL + CELL / 2;
    const y = Math.floor(p / N) * CELL + CELL / 2;
    ctx.beginPath();
    ctx.arc(x, y, CELL / 2 - 3, 0, 2 * Math.PI);
    ctx.fillStyle = who === 0 ? '#7f1d1d' : '#1e3a8a';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.lineWidth = 1;
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 11px ui-sans-serif, sans-serif';
    ctx.fillText(who === 0 ? 'R' : 'B', x, y + 1);
    ctx.font = '11px ui-monospace, monospace';
  });
}

function ScoreTrace({ history }) {
  // history: [[red, blue], ...] sampled every 10 turns
  const w = 520;
  const h = 90;
  const top = Math.max(50, ...history.map((s) => Math.max(s[0], s[1])));
  const line = (k) =>
    history.map((s, i) => `${((i * 10) / TURNS) * w},${h - (s[k] / top) * (h - 4) - 2}`).join(' ');
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-[520px] border border-gray-200 rounded bg-white" role="img" aria-label="Cells held by each robot over the game">
      <polyline points={line(0)} fill="none" stroke={RED_FILL} strokeWidth="2" />
      <polyline points={line(1)} fill="none" stroke={BLUE_FILL} strokeWidth="2" />
      <text x="4" y="12" fontSize="10" fill="#6b7280">{top} cells</text>
    </svg>
  );
}

function Arena({ bots }) {
  const canvasRef = useRef(null);
  const [redId, setRedId] = useState('scribe');
  const [blueId, setBlueId] = useState(bots.some((b) => b.id === 'evolved') ? 'evolved' : 'raider');
  const [seed, setSeed] = useState(1);
  const [speed, setSpeed] = useState(4);
  const [running, setRunning] = useState(false);
  const [, setTick] = useState(0);
  const gameRef = useRef(null);
  const historyRef = useRef([]);

  const find = useCallback((id) => (bots.find((b) => b.id === id) || bots[0]).bot, [bots]);

  const reset = useCallback(() => {
    gameRef.current = makeGame(seed);
    historyRef.current = [[0, 0]];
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
        if (g.turn % 10 === 0) historyRef.current.push([g.score[0], g.score[1]]);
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
  useEffect(() => {
    if (canvasRef.current && g) draw(canvasRef.current, g);
  });

  if (!g) return null;
  const done = g.turn >= TURNS;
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
          Board{' '}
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
        <label className="text-sm text-gray-700 flex items-center gap-2">
          Speed
          <input type="range" min="1" max="40" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
        </label>
      </div>
      <canvas
        ref={canvasRef}
        width={SIZE * 2}
        height={SIZE * 2}
        className="w-full max-w-[520px] border border-gray-300 rounded"
        data-testid="arena"
      />
      <div className="mt-2 text-sm text-gray-700 flex flex-wrap gap-x-6 gap-y-1">
        <span>Turn {g.turn} / {TURNS}</span>
        <span className="text-red-600 font-medium" data-testid="red-score">Red {g.score[0]}</span>
        <span className="text-blue-600 font-medium" data-testid="blue-score">Blue {g.score[1]}</span>
        {done && (
          <span className="font-medium text-gray-900">
            {g.score[0] === g.score[1] ? 'Draw' : `${g.score[0] > g.score[1] ? 'Red' : 'Blue'} wins`}
          </span>
        )}
      </div>
      <div className="text-xs text-gray-500 h-4 mt-1">
        {g.last && (
          <span>
            Last turn: <span className={SIDE_TEXT[g.last.who]}>{SIDE_NAMES[g.last.who]}</span> drew {g.last.r} and chose{' '}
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
            <th className="p-2 text-left font-medium text-gray-500">Robot (row) vs</th>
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
        Each pair played {data.boards} random starting positions twice, swapping colours ({2 * data.boards} games of {data.turns} turns).
        Top line: share of games the row robot won (draws count half). Bottom line: mean cells held at the end, row robot –
        column robot. Overall excludes mirror matches.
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

const TRACE_COLORS = { random: '#9ca3af', vandal: '#a855f7', plough: '#f59e0b', magpie: '#10b981', raider: '#ef4444', scribe: '#3b82f6', mason: '#111827', warden: '#ec4899', jammer: '#92400e' };

function Workshop({ onCompile, active }) {
  const [code, setCode] = useState(SAMPLE_CODE);
  const [message, setMessage] = useState(null);
  const compile = () => {
    try {
      const fn = new Function('nums', 'cols', 'r', 'out', 'engine', code);
      const bot = (nums, cols, r, out) => fn(nums, cols, r, out, engine);
      bot(new Uint8Array(25), new Uint8Array(25), 0, new Uint8Array(9)); // smoke test
      onCompile(bot);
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

export default function Case6() {
  const [tournament, setTournament] = useState(null);
  const [training, setTraining] = useState(null);
  const [custom, setCustom] = useState(null);

  useEffect(() => {
    const base = `${import.meta.env.BASE_URL}case6/data/`;
    fetch(`${base}tournament.json`).then((r) => r.json()).then(setTournament).catch(() => {});
    fetch(`${base}evolved_training.csv`).then((r) => r.text()).then((t) => setTraining(parseCsv(t))).catch(() => {});
  }, []);

  const bots = useMemo(
    () => (custom ? [...BOTS, { id: 'custom', name: 'Custom', bot: custom }] : BOTS),
    [custom],
  );

  const h2 = 'text-2xl font-light text-gray-900 mb-4';
  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-4xl mx-auto px-6 py-16">
        <Link to="/" className="text-blue-600 hover:text-blue-800 text-sm">← Back to case studies</Link>
        <header className="mt-6 mb-10">
          <h1 className="text-4xl font-light text-gray-900 mb-2">Case Study 6: Paint Wars</h1>
          <p className="text-gray-600">
            Two robots, one red and one blue, compete to colour a 20×20 torus. Each sees only the 5×5 patch around
            it, and the only memory either has is the numbers it scribbles on the floor. Whoever holds more cells at the end wins.
          </p>
        </header>

        <section className="mb-12">
          <h2 className={h2}>Rules</h2>
          <ul className="list-disc pl-6 space-y-2 text-gray-700">
            <li>The world is a 20×20 grid that wraps around at the edges. Every cell has a number from 0 to 5 (all 0 at the start) and is blank, red, blue or void. Everything starts blank.</li>
            <li>Robots take turns, red first, for {TURNS} turns in total ({TURNS / 2} each).</li>
            <li>
              On its turn a robot picks one of 16 actions: <strong>move</strong> north, south, east or west;{' '}
              <strong>paint</strong> a blank neighbouring cell its own colour; <strong>erase</strong> a neighbouring cell of
              either colour back to blank; or turn a blank neighbouring cell into <strong>void</strong>.
            </li>
            <li>
              Void belongs to nobody. It takes two erases to turn void back into blank (void, then half-erased void,
              then blank), and there is no direct step between void and a colour.
            </li>
            <li>
              A half-erased void cannot be erased to blank while any of its four neighbours is full void. So a void wall
              two cells thick can never be opened from one side: the attacker can only reach the outer layer, and every
              outer cell has a full void behind it. On a torus, two such walls that wrap right round seal off a strip
              for good.
            </li>
            <li>Robots can move only onto blank cells: not onto paint (even their own), and not onto void. Paint is both score and wall.</li>
            <li>
              For free, every turn, a robot reads the numbers and colours in the 5×5 window centred on it, sees the other
              robot if it is inside that window, and may rewrite the numbers in the 3×3 block centred on it.
            </li>
            <li>
              What it does is a deterministic function of that window and one random integer from 0 to 1024. It has no
              other memory and no coordinates: anything it wants to remember, it must write on the board, where the other
              robot can read it and overwrite it.
            </li>
            <li>An illegal action is cancelled and the turn is lost. A robot can always tell from its window whether an action is legal.</li>
            <li>The goal is to have as many cells as possible in your colour when the game ends.</li>
          </ul>
          <p className="text-sm text-gray-500 mt-4">
            Details the rules above leave open, as implemented here: paint and erase act on one of the four neighbouring
            cells; a robot cannot move onto, paint or void the cell the other robot is standing on; a half-erased void stays
            half-erased until someone erases it again; numbers are written before
            the action, even if the action turns out to be illegal; the robots start on two random cells. In the arena, a
            number is drawn only where it is not 0, void is dark grey and half-erased void is light grey.
          </p>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Arena</h2>
          <Arena bots={bots} />
        </section>

        <section className="mb-12">
          <h2 className={h2}>The robots</h2>
          <dl className="space-y-3">
            {BOTS.map((b) => (
              <div key={b.id}>
                <dt className="font-medium text-gray-900">{b.name}</dt>
                <dd className="text-gray-700">{b.blurb}</dd>
              </div>
            ))}
          </dl>
          <p className="text-gray-700 mt-4">
            Magpie shows what having no memory costs. When it has walled itself in it tunnels out by erasing a cell,
            stepping in and repainting behind. Just after erasing and just after stepping, it sees the same picture
            rotated by half a turn, so a rule that ignores direction either dithers forever or never moves. Magpie&apos;s
            fix is to tunnel only north or east. Scribe instead writes its heading on the floor, which lets it tunnel
            in any direction.
          </p>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Tournament</h2>
          {tournament ? <Tournament data={tournament} /> : <p className="text-gray-500">Loading results…</p>}
          <div className="text-gray-700 mt-4 space-y-3">
            <p>
              The Evolved robot beats every hand-written robot, and by wide margins: 276 cells to 48 against Magpie and
              263 to 10 against Raider. Scribe resists best, losing 107 to 213 and taking 17% of the games.
            </p>
            <p>
              Void is how it does it. Trained under an earlier version of the rules, where void could always be cleared
              in two erases, the same kind of policy laid less than one void per game and beat Raider only 39 to 11. With
              the rule that half-erased void is locked while it touches full void, it lays 50 to 70 voids per game. (Warden was also added to its training opponents in the same run, so the
              rule change is not the only difference.) Its
              opponents&apos; territory then shrinks as the game goes on: over 50 games Magpie held 137 cells on average
              at turn 500 and 40 at the end. In the games inspected, the Evolved robot hems the other robot into a small
              pocket walled with void and repaints everything outside it.
            </p>
            <p>
              Building an enclosure by hand is much harder. Warden&apos;s plan works when nothing disturbs it, and it
              wins when the other robot ends up sealed outside its strip. But it cannot tell which side the other robot
              is on, its walls protect the enemy&apos;s paint on the far side just as well, and a robot that keeps
              repainting a cell in its path stalls it for good. It wins 29% of its games against Magpie and 4% against
              Evolved.
            </p>
            <p>
              Memory now matters. &quot;Evolved, mute&quot; is the same robot with its writing switched off. It still
              beats the hand-written robots, but the writing version beats it 59% to 41%, and against Scribe the mute
              version takes 65% where the writing one takes 83%.
            </p>
            <p>
              Among the hand-written robots the earlier pattern holds. Raider&apos;s erasing keeps Magpie, Scribe
              and Jammer to under 60 cells, and Mason&apos;s simple void rule crushes Plough (360 to 16) but loses
              narrowly to Magpie (187 to 190).
            </p>
          </div>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Training the Evolved robot</h2>
          <p className="text-gray-700 mb-4">
            The Evolved robot scores each of the 12 actions with a linear function of its window (colours, numbers and
            the other robot), masks the illegal ones, and uses the random integer to sample from the softmax. The same
            weights are reused for all four directions by rotating the window. A second linear head picks the number it
            writes on its own cell. That is 3,010 weights in all. They start at zero (a uniformly random legal action,
            always writing 0) and are trained with an evolution strategy: each generation, 80 perturbed copies each play 36
            games (four against each of the nine hand-written robots), and the weights move towards the perturbations
            that won by more.
          </p>
          {training ? (
            <Plot
              data={Object.keys(TRACE_COLORS).map((id) => ({
                x: training.generation,
                y: training[`cells_margin_vs_${id}`],
                mode: 'lines',
                name: `vs ${BOTS.find((b) => b.id === id).name}`,
                line: { color: TRACE_COLORS[id], width: 2 },
              }))}
              layout={{
                title: { text: 'Evolved robot: mean winning margin over 50 held-out games per opponent', font: { size: 15 } },
                xaxis: { title: { text: 'Generation' } },
                yaxis: { title: { text: 'Own cells − enemy cells' }, zeroline: true, zerolinecolor: '#6b7280' },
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
          <p className="text-gray-700 mt-4">
            Training ran for 500 generations (1.44 million games). The robot starts far behind most opponents (285 cells
            behind Magpie) and is ahead of all but Scribe by generation 50. The margins against the robots that erase
            keep growing for a long time: against Vandal from +81 at generation 50 to about +240 by generation 300,
            and against Raider from +123 to about +260. Scribe stays the hardest opponent, at +76 at the end. The
            curves are noisy because each point averages only 50 games per opponent.
          </p>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Write your own robot</h2>
          <p className="text-gray-700 mb-3">
            Write the body of a JavaScript function of <code>nums</code>, <code>cols</code> and <code>r</code> that returns an
            action number. It runs only in your browser. Compile it, then pick &quot;Custom&quot; in the arena.
          </p>
          <Workshop onCompile={(bot) => setCustom(() => bot)} active={!!custom} />
        </section>

        <section className="text-sm text-gray-500">
          <p>
            Code: the engine and robots are in <code>case6/frontend/engine.js</code> and <code>bots.js</code>; the
            tournament and training scripts are in <code>case6/scripts/</code>.
          </p>
        </section>
      </div>
    </div>
  );
}

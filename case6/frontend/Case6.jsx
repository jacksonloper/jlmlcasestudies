import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { makeGame, step, tally, N, TURNS, TEAM, RED, BLUE, DIR_NAMES } from './trail/engine.js';
import { BOTS } from './trail/bots.js';
import { encodeBattle, decodeBattle, compileRobot } from './link.js';

const CELL = 13;
const SIZE = N * CELL;
const RED_FILL = '#ef4444';
const BLUE_FILL = '#3b82f6';
const SIDE_NAMES = ['Red', 'Blue'];
const SIDE_TEXT = ['text-red-600', 'text-blue-600'];

// What the arena needs to know about the rules. score(g) is [red, blue]; detail(g, team) is
// extra text shown after a team's score.
const WORLD = {
  makeGame,
  step,
  score: (g) => tally(g).map((t) => t[0]),
  detail: (g, team) => {
    const [, cells, regions] = tally(g)[team];
    return ` (${cells} cells in ${regions} ${regions === 1 ? 'region' : 'regions'})`;
  },
  turns: TURNS,
  fill: { [RED]: RED_FILL, [BLUE]: BLUE_FILL },
  strong: [RED, BLUE],
  linkable: true,
};

const SAMPLE_CODE = `// All of your robots run this. The 5x5 window is given row by row, north first;
// index 12 is the robot's own cell, and its neighbours are N = 7, E = 13, S = 17, W = 11.
// nums[25]:  the numbers 0..5.
// cells[25]: 0 = blank, 1 = your colour, 2 = their colour.
// who[25]:   0 = nobody, 1 = a team-mate, 2 = one of their robots.
// r: a random integer 0..1024.
// out[0]: the number on your own cell; what you leave there is written to the floor.
// Return 0-3 to step N/E/S/W; anything else to stay. Stepping onto blank or your own
// colour paints the cell. Stepping towards their colour turns it blank and you stay put.
// This one walks east, taking whatever is in the way, and counts its steps on the floor.
out[0] = (nums[11] + 1) % 6;                       // one more than the cell to the west
if (who[13] === 0) return 1;                       // step east (or wear down their colour)
return r % 2 ? 0 : 2;                              // a robot is in the way: go round it
`;

function draw(canvas, g, world) {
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
    ctx.fillStyle = world.fill[c] || '#ffffff';
    ctx.fillRect(x, y, CELL, CELL);
    ctx.strokeStyle = '#e5e7eb';
    ctx.strokeRect(x + 0.5, y + 0.5, CELL, CELL);
    if (g.nums[i]) {
      ctx.fillStyle = world.strong.includes(c) ? 'rgba(255,255,255,0.9)' : '#374151';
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

function ScoreTrace({ history, turns }) {
  // history: [[red, blue], ...] sampled once per round (every robot has had a turn)
  const w = 520;
  const h = 90;
  const top = N * N;
  const line = (k) =>
    history.map((s, i) => `${((i * 2 * TEAM) / turns) * w},${h - (s[k] / top) * (h - 4) - 2}`).join(' ');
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
function Arena({ bots, start, world = WORLD, defaults = ['lancer', 'pusher'] }) {
  const canvasRef = useRef(null);
  const [redId, setRedId] = useState(start?.redId || defaults[0]);
  const [blueId, setBlueId] = useState(start?.blueId || defaults[1]);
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
    gameRef.current = world.makeGame(seed);
    historyRef.current = [world.score(gameRef.current)];
    setTick((t) => t + 1);
  }, [seed, world]);

  useEffect(() => {
    reset();
  }, [reset, redId, blueId]);

  const advance = useCallback(
    (n) => {
      const g = gameRef.current;
      const pair = [find(redId), find(blueId)];
      for (let i = 0; i < n && world.step(g, pair); i++) {
        if (g.turn % (2 * TEAM) === 0) historyRef.current.push(world.score(g));
      }
      if (g.turn >= world.turns) setRunning(false);
      setTick((t) => t + 1);
    },
    [find, redId, blueId, world],
  );

  useEffect(() => {
    if (!running) return undefined;
    const id = setInterval(() => advance(speed), 30);
    return () => clearInterval(id);
  }, [running, speed, advance]);

  const g = gameRef.current;
  const land = g ? { score: world.score(g) } : null;
  useEffect(() => {
    if (canvasRef.current && g) draw(canvasRef.current, g, world);
  });

  if (!g) return null;
  const done = g.turn >= world.turns;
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
        <button className={button} onClick={() => advance(world.turns)} disabled={done}>Skip to end</button>
        <button className={button} onClick={() => { setRunning(false); reset(); }}>Reset</button>
        {world.linkable && <button className={button} onClick={makeLink}>Link to this battle</button>}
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
        <span>Turn {g.turn} / {world.turns}</span>
        <span className="text-red-600 font-medium" data-testid="red-score">Red {land.score[0]}{world.detail?.(g, 0)}</span>
        <span className="text-blue-600 font-medium" data-testid="blue-score">Blue {land.score[1]}{world.detail?.(g, 1)}</span>
        {done && (
          <span className="font-medium text-gray-900">
            {land.score[0] === land.score[1] ? 'Draw' : `${land.score[0] > land.score[1] ? 'Red' : 'Blue'} wins`}
          </span>
        )}
      </div>
      <div className="text-xs text-gray-500 h-4 mt-1">
        {g.last && (
          <span>
            Last turn: <span className={SIDE_TEXT[g.last.team]}>{SIDE_NAMES[g.last.team]} {g.last.k + 1}</span> drew {g.last.r} and{' '}
            {DIR_NAMES[g.last.action] ? `stepped ${DIR_NAMES[g.last.action]} (${g.last.result})` : 'stayed'}
          </span>
        )}
      </div>
      <div className="mt-3">
        <ScoreTrace history={historyRef.current} turns={world.turns} />
      </div>
    </div>
  );
}

function Tournament({ data, what = 'coloured cells' }) {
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
        as red and again as blue. Top line: share of games the row team won (draws count half). Bottom line: mean {what} at the
        end, row team – column team. Overall excludes mirror matches.
      </p>
    </div>
  );
}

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
    fetch(`${import.meta.env.BASE_URL}case6/data/trail_tournament.json`)
      .then((r) => r.json())
      .then((d) => setTournament({ ...d, seeds: d.layouts, results: d.results.map((x) => ({ ...x, cellsFor: x.regionFor, cellsAgainst: x.regionAgainst })) }))
      .catch(() => {});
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
            Two teams of {TEAM} robots share a {N}×{N} torus. A robot paints every cell it walks on, and the team
            with the largest connected region of its colour at the end wins. Each robot sees only the 5×5 patch around
            it and does not know where it is; the only memory, and the only way to talk to a team-mate, is the number
            a robot leaves on the cell it is standing on.
          </p>
          <p className="text-gray-600 mt-3">
            A different set of rules is on trial on its own page:{' '}
            <Link to="/case6/forest" className="text-blue-600 hover:text-blue-800">Forest flags</Link>, capture the flag with
            trees, headings and floor arrows.
          </p>
        </header>

        <section className="mb-12">
          <h2 className={h2}>Rules</h2>
          <ul className="list-disc pl-6 space-y-2 text-gray-700">
            <li>
              <strong>The board</strong> is {N}×{N} and wraps round at the edges. Every cell is blank, red or blue, and holds a
              number from 0 to 5, all 0 at the start.
            </li>
            <li>
              <strong>The teams</strong> have {TEAM} robots each, on random start cells, which begin painted. One robot acts
              per turn, the teams alternating, red first, for {TURNS.toLocaleString()} turns in total. All the robots of a team
              run the same program.
            </li>
            <li>
              <strong>What a robot knows:</strong> the numbers, colours and robots in the 5×5 window centred on it, and one
              random integer from 0 to 1024. It does not know where it is and remembers nothing.
            </li>
            <li>
              <strong>What a robot does:</strong> it writes a number on the cell it is standing on, then steps north, east,
              south or west, or stays.
            </li>
            <li>
              <strong>Stepping</strong> onto a blank cell or its own colour moves the robot there and paints the cell its
              colour. Stepping towards the other team&apos;s colour turns that cell blank, number and all, and the robot
              stays where it is; so taking an enemy cell costs two turns. Two robots cannot share a cell.
            </li>
            <li>
              <strong>Scoring:</strong> at the end, each team scores the size of its largest connected region: cells of its
              colour joined north, east, south or west. Colour outside that region counts for nothing. The larger region wins.
            </li>
          </ul>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Arena</h2>
          <p className="text-gray-700 mb-3">
            The score shown is the largest region; the team&apos;s total cells and its number of separate regions follow
            in brackets.
          </p>
          {pending && <LinkedRobots battle={battle} onLoad={loadLinked} error={linkError} />}
          <Arena bots={bots} start={start} />
        </section>

        <section className="mb-12">
          <h2 className={h2}>The robots</h2>
          <dl className="space-y-3">
            {BOTS.map((b) => (
              <div key={b.id} className="flex gap-4">
                <dt className="w-28 shrink-0 font-medium text-gray-900">{b.name}</dt>
                <dd className="text-gray-700">{b.blurb}</dd>
              </div>
            ))}
          </dl>
          <p className="text-gray-700 mt-4">
            All hand-written, and all one routine with different switches. Only Beacon writes numbers on the floor.
          </p>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Tournament</h2>
          {tournament ? <Tournament data={tournament} what="largest region" /> : <p className="text-gray-500">Loading tournament results…</p>}
          <div className="text-gray-700 mt-4 space-y-3">
            <p>What the hand-written robots show so far:</p>
            <ul className="list-disc pl-6 space-y-1">
              <li>
                A team has to attack. Every robot that takes enemy cells beats every robot that only claims blank ones
                in all 50 games; Lancer beats Claimer by 1,129 cells to 195.
              </li>
              <li>
                Among the attackers, Lancer, which keeps going straight through enemy colour, beats each of the others
                in 66% to 90% of games. It wins by cutting: its opponent is left with about as much colour, in many
                pieces.
              </li>
              <li>
                Closing gaps first is worth having against most robots (Lance-mender beats Mender 43 to 7) but not
                against Lancer, which beats Lance-mender 33 to 17. No robot here beats Lancer.
              </li>
              <li>
                The floor numbers have not paid for themselves. Beacon, which marks the way to the front, wins 26 and
                loses 24 against Mender, the same robot without numbers.
              </li>
            </ul>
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

        <section className="mb-12">
          <h2 className={h2}>The earlier rules</h2>
          <div className="text-gray-700 space-y-3">
            <p>
              This page used to describe a different game on the same board: paint came in two strengths, robots
              chose between moving, laying and erasing, a team-mate in sight let a robot wipe protected colour, and
              the score was the number of coloured cells. Those rules were replaced for two reasons. The team-mate
              rule was there only to make co-operation matter, and the floor numbers never did: robots trained by
              evolution strategy learned to mark the cells they had stood on, but over 900 games the ones with numbers
              won 391 and lost 509 against the ones without.
            </p>
            <p>
              The engine, robots, trained weights and results for those rules are still in the repository
              (<code>case6/frontend/engine.js</code>, <code>bots.js</code> and <code>case6/data/</code>). No robot has
              been trained under the present rules yet.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

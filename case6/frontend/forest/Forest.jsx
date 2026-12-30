import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { makeGame, step, trees, DEFAULTS, TEAM, REL_NAMES, ARROW_DIR, ARROW_NOTCHES } from './engine.js';
import { BOTS } from './bots.js';

const CELL = 22;
const TREE = ['#b91c1c', '#1d4ed8'];
const SAPLING = ['#fca5a5', '#93c5fd'];
const ROBOT = ['#7f1d1d', '#1e3a8a'];
const SIDE = ['Red', 'Blue'];
const SIDE_TEXT = ['text-red-600', 'text-blue-600'];
const ACTIONS = ['step', 'plant', 'cut'];

function draw(canvas, g, showArrows) {
  const ctx = canvas.getContext('2d');
  const scale = canvas.width / (g.W * CELL);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, g.W * CELL, g.H * CELL);
  for (let i = 0; i < g.cells; i++) {
    const x = (i % g.W) * CELL;
    const y = Math.floor(i / g.W) * CELL;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(x, y, CELL, CELL);
    ctx.strokeStyle = '#e5e7eb';
    ctx.strokeRect(x + 0.5, y + 0.5, CELL, CELL);
    const o = g.owner[i];
    if (o) {
      if (g.grow[i] >= g.k) {
        // A tree: paler as it is cut.
        ctx.globalAlpha = 1 - 0.7 * (g.notch[i] / g.j);
        ctx.fillStyle = TREE[o - 1];
        ctx.fillRect(x + 1, y + 1, CELL - 1, CELL - 1);
        ctx.globalAlpha = 1;
      } else {
        const s = 4 + (g.grow[i] / g.k) * (CELL - 10);
        ctx.fillStyle = SAPLING[o - 1];
        ctx.fillRect(x + (CELL - s) / 2, y + (CELL - s) / 2, s, s);
      }
    }
    if (showArrows >= 0 && g.arrows[showArrows][i]) {
      const d = ARROW_DIR(g.arrows[showArrows][i]);
      const notches = ARROW_NOTCHES(g.arrows[showArrows][i]);
      ctx.save();
      ctx.translate(x + CELL / 2, y + CELL / 2);
      ctx.rotate((d * Math.PI) / 2);
      ctx.strokeStyle = o && g.grow[i] >= g.k ? 'rgba(255,255,255,0.75)' : '#9ca3af';
      ctx.beginPath();
      ctx.moveTo(0, 5);
      ctx.lineTo(0, -5);
      ctx.moveTo(-3, -2);
      ctx.lineTo(0, -5);
      ctx.lineTo(3, -2);
      for (let m = 1; m < notches; m++) {
        ctx.moveTo(-3, 5 - 3 * m);
        ctx.lineTo(3, 5 - 3 * m);
      }
      ctx.stroke();
      ctx.restore();
    }
  }
  g.flag.forEach((i, team) => {
    const x = (i % g.W) * CELL;
    const y = Math.floor(i / g.W) * CELL;
    ctx.fillStyle = '#fde047';
    ctx.fillRect(x + 1, y + 1, CELL - 1, CELL - 1);
    ctx.fillStyle = TREE[team];
    ctx.beginPath();
    ctx.moveTo(x + 7, y + 4);
    ctx.lineTo(x + 17, y + 8);
    ctx.lineTo(x + 7, y + 12);
    ctx.fill();
    ctx.fillRect(x + 6, y + 4, 1.5, 15);
  });
  g.pos.forEach((list, team) =>
    list.forEach((p, k) => {
      ctx.save();
      ctx.translate((p % g.W) * CELL + CELL / 2, Math.floor(p / g.W) * CELL + CELL / 2);
      ctx.rotate((g.heading[team][k] * Math.PI) / 2);
      ctx.beginPath();
      ctx.moveTo(0, -8);
      ctx.lineTo(7, 7);
      ctx.lineTo(-7, 7);
      ctx.closePath();
      ctx.fillStyle = ROBOT[team];
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
      ctx.restore();
    }),
  );
}

function Arena() {
  const canvasRef = useRef(null);
  const [redId, setRedId] = useState('keeper-arrows');
  const [blueId, setBlueId] = useState('guard-arrows');
  const [seed, setSeed] = useState(1);
  const [rules, setRules] = useState({ seeding: DEFAULTS.seeding, k: DEFAULTS.k, j: DEFAULTS.j, n: DEFAULTS.n });
  const [showArrows, setShowArrows] = useState(0);
  const [speed, setSpeed] = useState(4);
  const [running, setRunning] = useState(false);
  const [, setTick] = useState(0);
  const [restarts, setRestarts] = useState(0);
  const find = (id) => BOTS.find((b) => b.id === id).bot;
  // A new game whenever the seed, the rules or the teams change, or Reset is pressed. The game
  // is changed in place as it is played; `tick` makes React draw it again.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const g = useMemo(() => makeGame(seed, rules), [seed, rules, redId, blueId, restarts]);

  const advance = useCallback(
    (n) => {
      const pair = [find(redId), find(blueId)];
      for (let i = 0; i < n && step(g, pair); i++);
      if (g.turn >= g.turns) setRunning(false);
      setTick((t) => t + 1);
    },
    [g, redId, blueId],
  );
  useEffect(() => {
    if (!running) return undefined;
    const id = setInterval(() => advance(speed), 30);
    return () => clearInterval(id);
  }, [running, speed, advance]);

  useEffect(() => {
    if (canvasRef.current && g) draw(canvasRef.current, g, showArrows);
  });
  const done = g.turn >= g.turns;
  const count = trees(g);
  const button = 'px-3 py-1 text-sm border border-gray-300 rounded hover:border-gray-500 disabled:opacity-40';
  const field = 'border border-gray-300 rounded px-2 py-1';
  const pick = (value, set, label) => (
    <label className="text-sm text-gray-700">
      {label}{' '}
      <select value={value} onChange={(e) => set(e.target.value)} className={field}>
        {BOTS.map((b) => (
          <option key={b.id} value={b.id}>{b.name}</option>
        ))}
      </select>
    </label>
  );
  const number = (key, label, min) => (
    <label className="text-sm text-gray-700">
      {label}{' '}
      <input
        type="number"
        min={min}
        value={rules[key]}
        onChange={(e) => setRules({ ...rules, [key]: Math.max(min, Number(e.target.value) || min) })}
        className={`${field} w-16`}
      />
    </label>
  );
  return (
    <div>
      <div className="flex flex-wrap items-center gap-3 mb-3">
        {pick(redId, setRedId, <span className="text-red-600 font-medium">Red</span>)}
        {pick(blueId, setBlueId, <span className="text-blue-600 font-medium">Blue</span>)}
        <label className="text-sm text-gray-700">
          Seed <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} className={`${field} w-20`} />
        </label>
      </div>
      <div className="flex flex-wrap items-center gap-3 mb-3">
        <label className="text-sm text-gray-700">
          Trees seed{' '}
          <select value={rules.seeding} onChange={(e) => setRules({ ...rules, seeding: e.target.value })} className={field}>
            <option value="once">once</option>
            <option value="every">every n rounds</option>
          </select>
        </label>
        {number('k', 'Turns to plant (k)', 1)}
        {number('j', 'Cuts to fell (j)', 1)}
        {number('n', 'Rounds to seed (n)', 1)}
      </div>
      <div className="flex flex-wrap items-center gap-2 mb-3">
        <button className={button} onClick={() => setRunning(!running)} disabled={done}>{running ? 'Pause' : 'Play'}</button>
        <button className={button} onClick={() => advance(1)} disabled={running || done}>Step</button>
        <button className={button} onClick={() => advance(2 * TEAM)} disabled={running || done}>Round</button>
        <button className={button} onClick={() => advance(g.turns)} disabled={done}>Skip to end</button>
        <button className={button} onClick={() => { setRunning(false); setRestarts((n) => n + 1); }}>Reset</button>
        <label className="text-sm text-gray-700 flex items-center gap-2">
          Speed <input type="range" min="1" max="40" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
        </label>
        <label className="text-sm text-gray-700">
          Arrows{' '}
          <select value={showArrows} onChange={(e) => setShowArrows(Number(e.target.value))} className={field}>
            <option value={0}>red&apos;s</option>
            <option value={1}>blue&apos;s</option>
            <option value={-1}>hidden</option>
          </select>
        </label>
      </div>
      <canvas ref={canvasRef} width={g.W * CELL * 2} height={g.H * CELL * 2} className="w-full border border-gray-300 rounded" data-testid="forest-arena" />
      <div className="mt-2 text-sm text-gray-700 flex flex-wrap gap-x-6 gap-y-1">
        <span>Round {Math.floor(g.turn / (2 * TEAM))} / {g.rounds}</span>
        <span className="text-red-600 font-medium" data-testid="red-score">Red {g.captures[0]} captures ({count[0]} trees)</span>
        <span className="text-blue-600 font-medium" data-testid="blue-score">Blue {g.captures[1]} captures ({count[1]} trees)</span>
        {done && <span className="font-medium text-gray-900">{g.captures[0] === g.captures[1] ? 'Draw' : `${g.captures[0] > g.captures[1] ? 'Red' : 'Blue'} wins`}</span>}
      </div>
      <div className="text-xs text-gray-500 h-4 mt-1">
        {g.last && (
          <span>
            Last turn: <span className={SIDE_TEXT[g.last.team]}>{SIDE[g.last.team]} {g.last.k + 1}</span>{' '}
            {g.last.action >= 0 && g.last.action < 12 ? `chose ${ACTIONS[g.last.action >> 2]} ${REL_NAMES[g.last.action & 3]} (${g.last.result})` : 'stayed'}
          </span>
        )}
      </div>
    </div>
  );
}

function Sweep({ data }) {
  const pct = (v) => `${Math.round(100 * v)}%`;
  const wdl = (r) => `${r.wins} / ${r.draws} / ${r.losses}`;
  const name = (id) => BOTS.find((b) => b.id === id).name;
  return (
    <div className="overflow-x-auto">
      <table className="text-sm border-collapse">
        <thead>
          <tr className="text-left text-gray-600">
            <th className="p-2 font-medium">Setting</th>
            <th className="p-2 font-medium">Captures a game</th>
            <th className="p-2 font-medium">Scoreless</th>
            <th className="p-2 font-medium">Best team</th>
            <th className="p-2 font-medium">Guard: arrows v none</th>
            <th className="p-2 font-medium">Rush: arrows v none</th>
            <th className="p-2 font-medium">Turtle</th>
          </tr>
        </thead>
        <tbody>
          {data.settings.map((s) => {
            const [best, share] = Object.entries(s.winShare).sort((a, b) => b[1] - a[1])[0];
            return (
              <tr key={s.name} className="border-t border-gray-200">
                <td className="p-2 text-gray-900">{s.name}</td>
                <td className="p-2">{s.meanCapturesPerGame.toFixed(1)}</td>
                <td className="p-2">{pct(s.scoreless)}</td>
                <td className="p-2 whitespace-nowrap">{name(best)} ({pct(share)})</td>
                <td className="p-2 whitespace-nowrap">{wdl(s.arrowsVsMute.guard)}</td>
                <td className="p-2 whitespace-nowrap">{wdl(s.arrowsVsMute.rush)}</td>
                <td className="p-2">{pct(s.winShare.turtle)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="text-xs text-gray-500 mt-2">
        Eight teams (all but Sitter) played a round robin under each setting, {2 * data.layouts} games a pair. Captures a game: both
        teams together. Scoreless: games with no capture. Best team and Turtle: share of games won, draws counting half. Arrows v
        none: wins / draws / losses of the team with arrows against the same team without.
      </p>
    </div>
  );
}

export default function Forest() {
  const [sweep, setSweep] = useState(null);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}case6/data/forest_sweep.json`).then((r) => r.json()).then(setSweep).catch(() => {});
  }, []);
  const d = useMemo(() => DEFAULTS, []);
  const h2 = 'text-2xl font-light text-gray-900 mb-4';
  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-4xl mx-auto px-6 py-16">
        <Link to="/case6" className="text-blue-600 hover:text-blue-800 text-sm">← Back to Colour Wars</Link>
        <header className="mt-6 mb-10">
          <h1 className="text-4xl font-light text-gray-900 mb-2">Experiment: Forest flags</h1>
          <p className="text-gray-600">
            Capture the flag with trees. A trial set of rules for Case Study 6, played so far by hand-written robots only.
          </p>
        </header>

        <section className="mb-12">
          <h2 className={h2}>Rules</h2>
          <ul className="list-disc pl-6 space-y-2 text-gray-700">
            <li><strong>The board</strong> is {d.W}×{d.H} with edges. Each team has a flag in a fixed place and four robots, which start two cells from it, facing the other flag. One robot acts per turn, the teams alternating; a round is one turn for every robot. A game is {d.rounds} rounds.</li>
            <li><strong>A robot</strong> has a heading, the way it last stepped, and no other memory. It sees the 7×7 window around it, turned so that its heading is up, and one random integer. It acts forward, right, back or left.</li>
            <li><strong>Actions:</strong> step, plant, or cut.</li>
            <li><strong>Planting</strong> takes k turns of work on one cell; the work stays on the cell as a sapling, which anyone can walk over.</li>
            <li><strong>Trees</strong> block the other team; a team walks through its own. A tree seeds its four neighbours n rounds after it appears. If both teams seed the same cell at once it stays empty, and nothing is seeded onto a robot, a sapling or a flag.</li>
            <li><strong>Cutting</strong> a tree takes j cuts, which stay on the tree, so two robots fell it in half the time. A sapling goes in one cut.</li>
            <li><strong>Arrows:</strong> each turn a robot may write an arrow, or rub one out, on each of the nine cells around it, for free. An arrow has a direction and one, two or three notches, so there are twelve different arrows. Each team sees only its own arrows.</li>
            <li><strong>Capturing:</strong> stepping onto the other flag scores one, and the robot is put back at its start. Most captures wins.</li>
            <li><strong>No standing next to your own flag.</strong> Your trees may grow there; your robots may not stand there. Without this rule four robots standing round their flag can never be beaten: Sitter drew every game 0–0.</li>
          </ul>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Arena</h2>
          <p className="text-gray-700 mb-3">
            Triangles are robots, pointing the way they face. Solid squares are trees, paler as they are cut; small squares are
            saplings. Changing a rule restarts the game.
          </p>
          <Arena />
        </section>

        <section className="mb-12">
          <h2 className={h2}>The robots</h2>
          <dl className="space-y-3">
            {BOTS.map((b) => (
              <div key={b.id} className="flex gap-4">
                <dt className="w-36 shrink-0 font-medium text-gray-900">{b.name}</dt>
                <dd className="text-gray-700">{b.blurb}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="mb-12">
          <h2 className={h2}>What the options do</h2>
          {sweep ? <Sweep data={sweep} /> : <p className="text-gray-500">Loading results…</p>}
          <div className="text-gray-700 mt-4 space-y-3">
            <p>What these hand-written robots show, with the caution that they are crude and nothing has been trained:</p>
            <ul className="list-disc pl-6 space-y-1">
              <li><strong>Arrows pay.</strong> Rush with arrows beat Rush without in all 16 games under every setting, and Guard with arrows beat Guard without under eleven of the twelve. The reason is plain: the view turns with the robot, so a robot that turns has lost its sense of direction, and the arrows are the compass. That is a real use, but it is the use the rules were built to need.</li>
              <li><strong>Attack beats defence.</strong> The best team under almost every setting keeps one robot at home and sends three; the team that keeps all four at home wins between 4% and 28% of its games. Trees slow attackers down but do not stop them.</li>
              <li><strong>Games are full of captures,</strong> 15 to 38 a game, because a robot that captures is put back home and sets off again down the same tunnel.</li>
              <li><strong>Seeding once or again and again makes little difference</strong> for these robots, and neither do the costs of planting and cutting, within the ranges tried. Faster spread makes more scoreless games.</li>
            </ul>
          </div>
        </section>

        <section className="mb-12">
          <h2 className={h2}>Training: a first attempt</h2>
          <div className="text-gray-700 space-y-3">
            <p>
              Linear policies were trained from all-zero weights by evolution strategy against six of the hand-written teams: three
              runs without arrows and three that see their team&apos;s arrows and write one on their own cell. The trainer was
              changed part way, so there are seven runs in all, none of them long. They did not learn the game.
            </p>
            <ul className="list-disc pl-6 space-y-1">
              <li><strong>They capture only undefended flags.</strong> The runs that learned to attack beat Rush (the arrow runs won 148 of 150 games on held-out seeds) by walking straight on and planting behind them. Against every team that keeps anything at home, Sitter included, no trained policy captured once in 50 games.</li>
              <li><strong>Trained against trained, nothing happens.</strong> All 350 games between an arrow policy and a mute policy ended 0–0.</li>
              <li><strong>Two of the first three mute runs never attacked at all.</strong> They plant a forest and stand in it. Unopposed, such a forest covered 455 of the 465 cells by the end of a game.</li>
              <li><strong>The arrows they write do nothing measurable.</strong> Each arrow policy writes arrows on 6% to 10% of the board, mostly along its line of march. With its arrows switched off it does as well against Rush, and against Rush + arrows it does better in one run and worse in two.</li>
            </ul>
            <p>
              So this says nothing yet about whether arrows pay under training. What it does show is two things about the rules: a
              robot cannot be walked through, so three or four bodies near a flag stop anything that only walks straight; and a
              forest is free to keep once planted, so standing still in it is a safe way to draw.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

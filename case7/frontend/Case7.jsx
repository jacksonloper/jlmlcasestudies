import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import TagShow from './TagShow';
import useTag from './useTag';

// Runners left after a round against generation, from the training log. Hover for values.
function HistoryChart({ history, total }) {
  const [hover, setHover] = useState(null);
  const ref = useRef(null);
  const W = 640;
  const H = 240;
  const m = { l: 40, r: 12, t: 10, b: 32 };
  const maxGen = history[history.length - 1].generation;
  const px = (g) => m.l + (g / maxGen) * (W - m.l - m.r);
  const py = (v) => H - m.b - (v / total) * (H - m.t - m.b);
  const d = history.map((h, i) => `${i ? 'L' : 'M'}${px(h.generation).toFixed(1)},${py(h.runners_left * total).toFixed(1)}`).join('');
  const onMove = (e) => {
    const r = ref.current.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    const g = Math.round(((x - m.l) / (W - m.l - m.r)) * maxGen);
    setHover(history[Math.min(Math.max(g, 0), history.length - 1)]);
  };
  const title = `Runners left after a round (of ${total}), each generation's teams against each other`;
  return (
    <figure className="m-0">
      <figcaption className="text-sm font-medium text-gray-900 mb-1">{title}</figcaption>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} className="w-full" onPointerMove={onMove} onPointerLeave={() => setHover(null)} role="img" aria-label={title}>
        {[0, 4, 8, 12, 16].filter((v) => v <= total).map((v) => (
          <g key={v}>
            <line x1={m.l} x2={W - m.r} y1={py(v)} y2={py(v)} stroke="#e5e7eb" strokeWidth="1" />
            <text x={m.l - 6} y={py(v) + 4} textAnchor="end" fontSize="11" fill="#6b7280">{v}</text>
          </g>
        ))}
        {[0, 100, 200, 300, 400, 500].filter((g) => g <= maxGen).map((g) => (
          <text key={g} x={px(g)} y={H - m.b + 16} textAnchor="middle" fontSize="11" fill="#6b7280">{g}</text>
        ))}
        <text x={(m.l + W - m.r) / 2} y={H - 2} textAnchor="middle" fontSize="11" fill="#6b7280">generation</text>
        <path d={d} fill="none" stroke="#2563eb" strokeWidth="2" strokeLinejoin="round" />
        {hover && (
          <g>
            <line x1={px(hover.generation)} x2={px(hover.generation)} y1={m.t} y2={H - m.b} stroke="#9ca3af" strokeWidth="1" />
            <circle cx={px(hover.generation)} cy={py(hover.runners_left * total)} r="4" fill="#2563eb" stroke="#fff" strokeWidth="2" />
            <text
              x={px(hover.generation) + (hover.generation > maxGen * 0.6 ? -8 : 8)}
              y={m.t + 12}
              textAnchor={hover.generation > maxGen * 0.6 ? 'end' : 'start'}
              fontSize="12"
              fill="#111827"
            >
              gen {hover.generation}: {(hover.runners_left * total).toFixed(1)} left
            </text>
          </g>
        )}
      </svg>
    </figure>
  );
}

// Every saved hunter team against every saved runner team. Darker = more runners left.
function CrossPlay({ cross, total }) {
  const [hover, setHover] = useState(null);
  const gens = cross.generations;
  const n = gens.length;
  const W = 520;
  const m = { l: 56, r: 10, t: 10, b: 46 };
  const cell = (W - m.l - m.r) / n;
  const H = m.t + m.b + cell * n;
  // one hue, light to dark
  const color = (v) => {
    const t = Math.min(Math.max(v, 0), 1);
    const mix = (a, b) => Math.round(a + (b - a) * t);
    return `rgb(${mix(239, 23)},${mix(246, 37)},${mix(255, 84)})`;
  };
  const ticks = gens.map((g, i) => [g, i]).filter(([g]) => g % 100 === 0);
  const title = 'Runners left after a round, for every pairing of saved teams';
  return (
    <figure className="m-0">
      <figcaption className="text-sm font-medium text-gray-900 mb-1">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-xl" onPointerLeave={() => setHover(null)} role="img" aria-label={title}>
        {cross.runners_left.map((row, hi) =>
          row.map((v, ri) => (
            <rect
              key={`${hi}-${ri}`}
              x={m.l + ri * cell}
              y={m.t + (n - 1 - hi) * cell}
              width={cell + 0.5}
              height={cell + 0.5}
              fill={color(v)}
              onPointerEnter={() => setHover({ hi, ri, v })}
            />
          ))
        )}
        {hover && (
          <rect x={m.l + hover.ri * cell} y={m.t + (n - 1 - hover.hi) * cell} width={cell} height={cell} fill="none" stroke="#111827" strokeWidth="1.5" pointerEvents="none" />
        )}
        {ticks.map(([g, i]) => (
          <g key={g}>
            <text x={m.l + (i + 0.5) * cell} y={H - m.b + 14} textAnchor="middle" fontSize="11" fill="#6b7280">{g}</text>
            <text x={m.l - 6} y={m.t + (n - 1 - i + 0.5) * cell + 4} textAnchor="end" fontSize="11" fill="#6b7280">{g}</text>
          </g>
        ))}
        <text x={m.l + (n * cell) / 2} y={H - m.b + 32} textAnchor="middle" fontSize="11" fill="#6b7280">runners&apos; generation →</text>
        <text transform={`translate(12,${m.t + (n * cell) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11" fill="#6b7280">hunters&apos; generation →</text>
      </svg>
      <div className="flex items-center gap-2 text-xs text-gray-500 mt-1">
        <span>0 left</span>
        <span className="inline-block h-2 w-32 rounded" style={{ background: `linear-gradient(to right, ${color(0)}, ${color(1)})` }} />
        <span>all {total} left</span>
        <span className="ml-4 text-gray-900 tabular-nums">
          {hover
            ? `Hunters gen ${gens[hover.hi]} vs runners gen ${gens[hover.ri]}: ${(hover.v * total).toFixed(1)} left`
            : 'Hover a cell for its value'}
        </span>
      </div>
    </figure>
  );
}

const KIND = { local: 'local senses', omni: 'see everything' };
const cellClass = 'py-1.5 px-3 text-right tabular-nums';
const pm = (m) => `${m.tagged.toFixed(2)} ± ${m.tagged_se.toFixed(2)}`;
const share = (x) => `${Math.round(x * 100)}%`;

// The second experiment: the same game with bots that are given the whole situation.
function OmniSection({ data, omni, compare }) {
  const cfg = data.config;
  const total = cfg.N_RUNNERS;
  const p = omni.policy;
  const t = omni.training;
  const match = (h, r) => compare.matchups.find((m) => m.hunters === h && m.runners === r);
  const blind = (kind) => compare.blind.find((b) => b.kind === kind);
  const sizes = (kind) => compare.team_size.filter((r) => r.kind === kind);
  // the last generation at which the all-seeing runners still had at least a quarter of the team left
  const collapse = [...omni.history].reverse().find((h) => h.runners_left >= 0.25) || omni.history[0];
  return (
    <section>
      <h2 className="text-2xl font-light text-gray-900 mb-3">What if every bot could see everything?</h2>
      <p className="mb-3">
        The bots above sense very little: two opponents, one teammate, nothing beyond a distance of {cfg.SIGHT}. That
        could be why the hunters coordinate so little. So the whole thing was trained again, in the same arena with
        the same rules, with bots that are given the whole situation: every other live bot, with where it is, how it
        is moving and which team it is on, and every obstacle, at any distance, plus the bot&apos;s own position and
        heading. They still have no memory and cannot send each other messages.
      </p>
      <p className="mb-3">
        A list of bots has no natural order, so the network is built not to care about order. Each bot or obstacle
        is turned into {p.D} numbers by the same small layer. The deciding bot then looks over all of them with{' '}
        {p.HEADS} attention heads, each choosing what to focus on from the bot&apos;s own state, and a final layer of{' '}
        {p.HIDDEN} units turns the result into steering and throttle. That is {t.n_params.toLocaleString()} numbers
        per team, against {data.training.n_params.toLocaleString()} before. Training used the same method and settings
        ({t.generations} generations, {t.population} copies per generation) and took about{' '}
        {Math.round(t.seconds / 60)} minutes. Use the switch under the show to watch these bots.
      </p>

      <HistoryChart history={omni.history} total={total} />

      <h3 className="text-lg font-medium text-gray-900 mt-8 mb-2">Head to head</h3>
      <p className="mb-3">
        The final teams from both trainings played each other, {compare.rounds} rounds per pairing. The table shows
        how many of the {total} runners were tagged.
      </p>
      <div className="overflow-x-auto">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Runners tagged (of {total})</th>
              <th className={`${cellClass} font-medium`}>Runners with {KIND.local}</th>
              <th className={`${cellClass} font-medium`}>Runners that {KIND.omni}</th>
            </tr>
          </thead>
          <tbody>
            {['local', 'omni'].map((h) => (
              <tr key={h} className="border-b border-gray-100">
                <td className="py-1.5 px-3">Hunters {h === 'local' ? `with ${KIND.local}` : `that ${KIND.omni}`}</td>
                <td className={cellClass}>{pm(match(h, 'local'))}</td>
                <td className={cellClass}>{pm(match(h, 'omni'))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4">
        Seeing everything made both teams worse. The all-seeing hunters tag all {total} of their own runners, but
        against the runners with local senses they tag {match('omni', 'local').tagged.toFixed(1)}, where the hunters
        with local senses tag {match('local', 'local').tagged.toFixed(1)}. The all-seeing runners lose all {total} to
        either kind of hunter.
      </p>
      <p className="mt-3">
        The chart above shows how it went wrong. Up to about generation {collapse.generation} the two all-seeing
        teams traded blows. After that the runners stopped keeping up, and the number left fell to zero and stayed
        there. Once the runners were easy, nothing pushed the hunters to get better, so they ended up good at
        catching weak runners and poor at catching capable ones.
      </p>
      <p className="mt-3">
        A likely reason, which this experiment does not test: the bots with local senses are handed their nearest
        opponents directly, while an all-seeing bot has to learn to pick the one that matters out of{' '}
        {cfg.N_HUNTERS + total - 1 + cfg.N_OBSTACLES} things. Evolution strategies learns from one score per round,
        and may be too blunt a method to teach that to a network nearly four times the size.
      </p>

      <h3 className="text-lg font-medium text-gray-900 mt-8 mb-2">Do the all-seeing hunters work together more?</h3>
      <div className="overflow-x-auto">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Each kind against its own runners</th>
              <th className={`${cellClass} font-medium`}>Local senses</th>
              <th className={`${cellClass} font-medium`}>See everything</th>
            </tr>
          </thead>
          <tbody>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">Runners tagged</td>
              {['local', 'omni'].map((k) => <td key={k} className={cellClass}>{pm(blind(k).normal)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">… when hunters cannot sense each other</td>
              {['local', 'omni'].map((k) => <td key={k} className={cellClass}>{pm(blind(k).hunters_blind)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">… when runners cannot sense each other</td>
              {['local', 'omni'].map((k) => <td key={k} className={cellClass}>{pm(blind(k).runners_blind)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">Tags with a second hunter within {compare.near} of the runner</td>
              {['local', 'omni'].map((k) => <td key={k} className={cellClass}>{share(blind(k).normal.second_hunter_near)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">… and on the opposite side of the runner from the tagger</td>
              {['local', 'omni'].map((k) => <td key={k} className={cellClass}>{share(blind(k).normal.pincer)}</td>)}
            </tr>
            {sizes('local').map((row, i) => (
              <tr key={row.hunters} className="border-b border-gray-100">
                <td className="py-1.5 px-3">Tagged per hunter with {row.hunters} {row.hunters === 1 ? 'hunter' : 'hunters'}</td>
                <td className={cellClass}>{row.per_hunter.toFixed(2)}</td>
                <td className={cellClass}>{sizes('omni')[i].per_hunter.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4">
        This table cannot answer the question. Hiding the all-seeing hunters from each other costs them{' '}
        {(blind('omni').normal.tagged - blind('omni').hunters_blind.tagged).toFixed(1)} tags of {total}, but their
        runners are so weak that a single all-seeing hunter tags {sizes('omni')[0].tagged.toFixed(1)} of them on its
        own. Hunters that were never pushed to need each other show nothing about whether seeing everything makes
        teamwork possible. That needs a training run in which both all-seeing teams stay competitive.
      </p>
    </section>
  );
}

export default function Case7() {
  const { data, omni, compare, error } = useTag({ omni: true, compare: true });
  const [variant, setVariant] = useState('local');
  const boxRef = useRef(null);
  const goFullscreen = () => {
    const el = boxRef.current;
    if (el?.requestFullscreen) el.requestFullscreen().catch(() => {});
  };

  const cfg = data?.config;
  const t = data?.training;
  const total = cfg?.N_RUNNERS;
  const cross = data?.cross_play;
  const at = (hunterGen, runnerGen) => {
    const hi = cross.generations.indexOf(hunterGen);
    const ri = cross.generations.indexOf(runnerGen);
    return (cross.runners_left[hi][ri] * total).toFixed(1);
  };
  const lastGen = t?.generations;
  const low = data ? data.history.reduce((a, b) => (b.runners_left < a.runners_left ? b : a)) : null;
  const tail = data ? data.history.slice(-100) : null;
  const tailMean = tail ? (tail.reduce((a, h) => a + h.runners_left, 0) / tail.length) * total : null;

  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-5xl mx-auto px-6 py-12">
        <Link to="/" className="text-sm text-gray-500 hover:text-gray-900">← All case studies</Link>
        <header className="mt-4 mb-6">
          <h1 className="text-4xl font-light text-gray-900 mb-2">Case Study 7: Hunters and Runners</h1>
          <p className="text-gray-600">
            Two teams of bots learn against each other. Red hunters learn to tag; blue runners learn to get away. Each
            scene is one round between the teams as they were at one point in training.
          </p>
        </header>

        <div ref={boxRef} className="bg-black rounded-lg overflow-hidden [&:fullscreen]:rounded-none [&:fullscreen]:flex [&:fullscreen]:items-center">
          {error && <div className="aspect-video flex items-center justify-center text-white">Could not load the trained bots: {error.message}</div>}
          {!error && !data && <div className="aspect-video" />}
          {data && <TagShow key={variant} data={variant === 'omni' && omni ? omni : data} />}
        </div>
        <div className="flex flex-wrap items-center gap-3 mt-3 text-sm">
          <button type="button" onClick={goFullscreen} className="px-3 py-1.5 rounded bg-gray-900 text-white hover:bg-gray-700">Full screen</button>
          <Link to={variant === 'omni' ? '/case7/tv?omni' : '/case7/tv'} className="px-3 py-1.5 rounded border border-gray-300 text-gray-800 hover:border-gray-500">Open the TV page</Link>
          {omni && <span className="inline-flex rounded border border-gray-300 overflow-hidden" role="group" aria-label="Which bots to show">
            {[['local', 'Bots with local senses'], ['omni', 'Bots that see everything']].map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setVariant(key)}
                aria-pressed={variant === key}
                className={`px-3 py-1.5 ${variant === key ? 'bg-gray-900 text-white' : 'bg-white text-gray-800 hover:bg-gray-100'}`}
              >
                {label}
              </button>
            ))}
          </span>}
          <span className="text-gray-500">It loops on its own. Arrow keys skip between scenes.</span>
        </div>

        {data && (
          <div className="mt-12 space-y-10 text-gray-700 leading-relaxed">
            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">What you are watching</h2>
              <p className="mb-3">
                {cfg.N_HUNTERS} hunters and {total} runners share an arena with {cfg.N_OBSTACLES} round obstacles, placed at
                random for every round. A runner that a hunter touches is out. A round lasts{' '}
                {cfg.EPISODE_STEPS * cfg.DT} seconds. Hunters are faster in a straight line ({cfg.V_MAX[0]} against{' '}
                {cfg.V_MAX[1]}); runners turn twice as sharply.
              </p>
              <p className="mb-3">
                There are two neural networks, one per team. Every hunter runs a copy of the hunters&apos; network and every
                runner a copy of the runners&apos;. Each network is {cfg.LAYERS.join(' → ')}, which is{' '}
                {t.n_params.toLocaleString()} numbers. A bot senses {cfg.RAY_ANGLES_DEG.length} distances to walls and
                obstacles, its own speed, where its two nearest opponents are and how they are moving, and where its nearest
                teammate is. It outputs steering and throttle. The thin red lines show each hunter&apos;s nearest runner.
              </p>
              <p>
                The rounds are computed live in your browser from the saved network weights, in an arena generated for
                that scene. The last two scenes of each loop pit teams from different generations against each other.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">How they learned</h2>
              <p className="mb-3">
                Both teams learn at once by evolution strategies. Each generation, {t.population} noisy copies of the
                hunters&apos; network each play {t.episodes} rounds against the runners, and the hunters&apos; network moves
                towards the noise that left the fewest runner-seconds. The runners do the same in reverse. Half of those
                rounds are against the opponent as it is now and half against an opponent saved from an earlier
                generation, so that a team does not forget how to handle old tactics.
              </p>
              <p>
                Training ran for {t.generations} generations on one T4 GPU on Modal and took about{' '}
                {Math.round(t.seconds / 60)} minutes.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">What happened</h2>
              <p className="mb-4">
                After every generation the two current teams played {t.test_episodes} test rounds in arenas that were not
                used for training. The chart shows how many runners were left at the end.
              </p>
              <HistoryChart history={data.history} total={total} />
              <p className="mt-4">
                Untrained, about {(data.history[0].runners_left * total).toFixed(0)} of {total} runners last the round,
                because nobody is chasing anybody. The hunters learn first: by generation {low.generation} they
                tag nearly everyone ({(low.runners_left * total).toFixed(2)} runners left on average). Then the runners
                learn to get away and the number climbs back. Over the last 100 generations it averages{' '}
                {tailMean.toFixed(1)} and is no longer trending.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Who was still improving?</h2>
              <p className="mb-4">
                A flat curve could mean that nobody is improving, or that both sides are improving together. To tell which, after training each of the{' '}
                {cross.generations.length} saved hunter teams played each of the {cross.generations.length} saved runner
                teams for {t.cross_episodes} rounds.
              </p>
              <CrossPlay cross={cross} total={total} />
              <p className="mt-4">
                Read along the top row to see the runners improve: against the final hunters, the generation-40 runners
                have {at(lastGen, 40)} of {total} left, the generation-100 runners {at(lastGen, 100)}, the generation-200
                runners {at(lastGen, 200)} and the final runners {at(lastGen, lastGen)}. Read up the right-hand column to
                see the hunters: against the final runners, the generation-40 hunters leave {at(40, lastGen)} standing
                (against the runners of their own time they left {at(40, 40)}), the generation-100 hunters{' '}
                {at(100, lastGen)} and the final hunters {at(lastGen, lastGen)}. So the runners kept getting harder to
                catch for a few hundred generations, while the hunters did most of their improving in the first 100.
                These are averages over {t.cross_episodes} rounds, so differences of a runner or so are noise.
              </p>
            </section>

            {omni && compare && <OmniSection data={data} omni={omni} compare={compare} />}

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Reproduce it</h2>
              <pre className="bg-gray-50 border border-gray-200 rounded p-4 text-sm overflow-x-auto">{'modal run case7/scripts/modal_train.py\nmodal run case7/scripts/modal_train.py --omni\nnode case7/scripts/compare.mjs'}</pre>
              <p className="mt-3">
                The first command writes <code>case7/data/tag.json</code>, which holds the simulator constants, the test log, both
                networks at {data.snapshots.length} generations and the table above. The site serves that file as it is;
                it does not call Modal.
              </p>
            </section>
          </div>
        )}
      </div>
    </div>
  );
}

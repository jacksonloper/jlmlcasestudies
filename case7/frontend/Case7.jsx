import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import TagShow from './TagShow';
import useTag, { TEAM_LABELS } from './useTag';

// Runners left after a round against generation, from the training log. Hover for values.
function HistoryChart({ history, total, word = 'generation', caption, reference }) {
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
    setHover(history.reduce((a, b) => (Math.abs(b.generation - g) < Math.abs(a.generation - g) ? b : a)));
  };
  const title = caption || `Runners left after a round (of ${total}), each ${word}'s teams against each other`;
  const tick = maxGen / 5;
  return (
    <figure className="m-0">
      <figcaption className="text-sm font-medium text-gray-900 mb-1">{title}</figcaption>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} className="w-full" onPointerMove={onMove} onPointerLeave={() => setHover(null)} role="img" aria-label={title}>
        {(total <= 16 ? [0, 4, 8, 12, 16] : [0, 1, 2, 3, 4].map((i) => (i * total) / 4)).filter((v) => v <= total).map((v) => (
          <g key={v}>
            <line x1={m.l} x2={W - m.r} y1={py(v)} y2={py(v)} stroke="#e5e7eb" strokeWidth="1" />
            <text x={m.l - 6} y={py(v) + 4} textAnchor="end" fontSize="11" fill="#6b7280">{v}</text>
          </g>
        ))}
        {[0, 1, 2, 3, 4, 5].map((i) => Math.round(i * tick)).map((g) => (
          <text key={g} x={px(g)} y={H - m.b + 16} textAnchor="middle" fontSize="11" fill="#6b7280">{g}</text>
        ))}
        <text x={(m.l + W - m.r) / 2} y={H - 2} textAnchor="middle" fontSize="11" fill="#6b7280">{word}</text>
        {reference && (
          <g>
            <line x1={m.l} x2={W - m.r} y1={py(reference.value)} y2={py(reference.value)} stroke="#6b7280" strokeWidth="1.5" strokeDasharray="5 4" />
            <text x={W - m.r} y={py(reference.value) - 5} textAnchor="end" fontSize="11" fill="#4b5563">{reference.label}</text>
          </g>
        )}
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
              {word} {hover.generation}: {(hover.runners_left * total).toFixed(1)} left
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
const TEAM_NAMES = TEAM_LABELS;
const cellClass = 'py-1.5 px-3 text-right tabular-nums';
const pm = (m) => `${m.tagged.toFixed(2)} ± ${m.tagged_se.toFixed(2)}`;
const share = (x) => `${Math.round(x * 100)}%`;

// The second experiment: the same game with bots that are given the whole situation.
function OmniSection({ data, omni, compare }) {
  const cfg = data.config;
  const total = cfg.N_RUNNERS;
  const p = omni.policy;
  const t = omni.training;
  const match = (h, r) => compare.matchups.find((m) => m.hunters === `es_${h}` && m.runners === `es_${r}`);
  const blind = (kind) => compare.blind.find((b) => b.id === `es_${kind}`);
  const sizes = (kind) => compare.team_size.filter((r) => r.id === `es_${kind}`);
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
        One possible reason is the learning method: evolution strategies learns from a single score per round,
        which may be too blunt for a network nearly four times the size. The next section tests that by training
        the same network with a different method.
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

// The third experiment: both kinds of bot trained with PPO, and all four pairs of teams compared.
function PpoSection({ teams, compare }) {
  const cfg = teams.es_local.config;
  const total = cfg.N_RUNNERS;
  const ids = compare.teams.map((t) => t.id);
  const info = (id) => compare.teams.find((t) => t.id === id);
  const match = (h, r) => compare.matchups.find((m) => m.hunters === h && m.runners === r);
  const blind = (id) => compare.blind.find((b) => b.id === id);
  const size = (id, n) => compare.team_size.find((r) => r.id === id && r.hunters === n);
  const has = (id) => ids.includes(id);
  const t = teams.ppo_local.training;
  const minutes = (id) => Math.round(info(id).seconds / 60);
  const thousands = (id) => `${Math.round(info(id).rounds_played / 1000).toLocaleString()},000`;
  return (
    <section>
      <h2 className="text-2xl font-light text-gray-900 mb-3">The same game learned with PPO</h2>
      <p className="mb-3">
        Evolution strategies changes a whole network at random, plays whole rounds, and keeps what scored well. It
        gets one number per round to learn from. PPO (proximal policy optimisation) is the usual modern method. Each
        bot&apos;s action gets a little random noise, a second network estimates how well things are going, and the
        acting network is adjusted by gradient descent towards actions that turned out better than expected. It
        learns from every step of every bot.
      </p>
      <p className="mb-3">
        Both kinds of bot were trained again this way, with the same networks in the same arena. Each hunter is
        rewarded whenever any hunter makes a tag; a runner is penalised when it is tagged. As before, part of the
        time each team plays an opponent saved from earlier in training. Each run made {t.generations.toLocaleString()}{' '}
        updates, each from {t.rollout} steps in {t.n_envs.toLocaleString()} arenas at once.
      </p>
      <div className="overflow-x-auto mb-6">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Team</th>
              <th className={`${cellClass} font-medium`}>Numbers in each network</th>
              <th className={`${cellClass} font-medium`}>Rounds played in training</th>
              <th className={`${cellClass} font-medium`}>Training time (minutes)</th>
            </tr>
          </thead>
          <tbody>
            {ids.map((id) => (
              <tr key={id} className="border-b border-gray-100">
                <td className="py-1.5 px-3">{TEAM_NAMES[id]}</td>
                <td className={cellClass}>{info(id).n_params.toLocaleString()}</td>
                <td className={cellClass}>{thousands(id)}</td>
                <td className={cellClass}>{minutes(id)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="space-y-6">
        {['ppo_local', 'ppo_omni'].filter((id) => teams[id]).map((id) => (
          <HistoryChart key={id} history={teams[id].history} total={total} word="update" caption={`${TEAM_NAMES[id]}: runners left after a round (of ${total})`} />
        ))}
      </div>
      <p className="mt-4">
        With local senses, PPO reached a steady contest within a few hundred updates. With the all-seeing network
        the hunters kept gaining on the runners for the whole run, which ended with{' '}
        {(teams.ppo_omni ? teams.ppo_omni.history[teams.ppo_omni.history.length - 1].runners_left * total : 0).toFixed(1)} of{' '}
        {total} runners left.
      </p>

      <h3 className="text-lg font-medium text-gray-900 mt-8 mb-2">Every team against every other</h3>
      <p className="mb-3">
        Runners tagged out of {total}, averaged over {compare.rounds} rounds per pairing. Each row is a team of
        hunters and each column a team of runners. Along a row, lower means better runners; down a column, higher
        means better hunters. Every average is within ±{Math.max(...compare.matchups.map((m) => m.tagged_se)).toFixed(2)}.
      </p>
      <div className="overflow-x-auto">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Hunters ↓ · Runners →</th>
              {ids.map((id) => <th key={id} className={`${cellClass} font-medium`}>{TEAM_NAMES[id]}</th>)}
            </tr>
          </thead>
          <tbody>
            {ids.map((h) => (
              <tr key={h} className="border-b border-gray-100">
                <td className="py-1.5 px-3">{TEAM_NAMES[h]}</td>
                {ids.map((r) => <td key={r} className={cellClass}>{match(h, r).tagged.toFixed(1)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {has('ppo_omni') && (
        <>
          <p className="mt-4">
            <strong>The bots with local senses trained by evolution are the strongest on both sides.</strong> Their
            column has the lowest numbers, so they are the hardest runners to catch, and against every team of
            capable runners their row is the highest. PPO with local senses is close behind: its hunters tag{' '}
            {match('ppo_local', 'es_local').tagged.toFixed(1)} of evolution&apos;s runners where evolution&apos;s own
            hunters tag {match('es_local', 'es_local').tagged.toFixed(1)}, and it got there on about a fifth as many
            rounds of play.
          </p>
          <p className="mt-3">
            <strong>Seeing everything failed with PPO as well.</strong> The all-seeing PPO hunters tag{' '}
            {match('ppo_omni', 'es_local').tagged.toFixed(1)} of the original runners, and the all-seeing PPO runners
            lose {match('es_local', 'ppo_omni').tagged.toFixed(1)} of {total} to the original hunters. Two different
            learning methods ended in the same place, so the method is not the main problem.
          </p>
          <p className="mt-3">
            What the all-seeing teams do explains it. Their runners hardly run. Against the original hunters, the
            all-seeing PPO runners average a speed of {match('es_local', 'ppo_omni').runner_speed.toFixed(2)} (the
            limit is {cfg.V_MAX[1]}) and spend {share(match('es_local', 'ppo_omni').runner_at_wall)} of their time
            within {compare.wall} of a wall. The original runners average{' '}
            {match('es_local', 'es_local').runner_speed.toFixed(2)} and spend{' '}
            {share(match('es_local', 'es_local').runner_at_wall)} of their time there. The all-seeing hunters chase
            fast, but they only ever practised against runners that do not dodge, and they cannot finish
            ones that do. Each all-seeing pair of teams settled into a contest that was even between the two of them
            and weak by any outside standard. The training charts could not show this, because they only ever
            compare a team with its own opponent.
          </p>
          <p className="mt-3">
            So these runs do not show whether seeing more can help. They show that this network, trained only
            against its own opponent, does not get good at the game by either method. Two experiments would take it
            further, and neither has been run: training the all-seeing teams against the original teams as well as
            each other, and giving the small original network more to see while changing nothing else.
          </p>
        </>
      )}

      <h3 className="text-lg font-medium text-gray-900 mt-8 mb-2">Teamwork, measured the same way for every team</h3>
      <div className="overflow-x-auto">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Each team against its own runners</th>
              {ids.map((id) => <th key={id} className={`${cellClass} font-medium`}>{TEAM_NAMES[id]}</th>)}
            </tr>
          </thead>
          <tbody>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">Runners tagged</td>
              {ids.map((id) => <td key={id} className={cellClass}>{pm(blind(id).normal)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">… when hunters cannot sense each other</td>
              {ids.map((id) => <td key={id} className={cellClass}>{pm(blind(id).hunters_blind)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">… when runners cannot sense each other</td>
              {ids.map((id) => <td key={id} className={cellClass}>{pm(blind(id).runners_blind)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">Tags with a second hunter within {compare.near} of the runner</td>
              {ids.map((id) => <td key={id} className={cellClass}>{share(blind(id).normal.second_hunter_near)}</td>)}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 px-3">… and on the opposite side of the runner from the tagger</td>
              {ids.map((id) => <td key={id} className={cellClass}>{share(blind(id).normal.pincer)}</td>)}
            </tr>
            {[1, 2, 4, 8].map((n) => (
              <tr key={n} className="border-b border-gray-100">
                <td className="py-1.5 px-3">Tagged per hunter with {n} {n === 1 ? 'hunter' : 'hunters'}</td>
                {ids.map((id) => <td key={id} className={cellClass}>{size(id, n).per_hunter.toFixed(2)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {has('ppo_omni') && (
        <p className="mt-4">
          Among the two capable teams, PPO&apos;s hunters depend on each other more. Hiding them from one another
          costs {(blind('ppo_local').normal.tagged - blind('ppo_local').hunters_blind.tagged).toFixed(1)} tags a
          round, against {(blind('es_local').normal.tagged - blind('es_local').hunters_blind.tagged).toFixed(1)} for
          evolution&apos;s hunters. In both, a second hunter is close at more than half of all tags, and each hunter
          tags more in a team of four than alone. The all-seeing columns say little about teamwork, for the reason
          given earlier: a lone all-seeing hunter already tags {size('es_omni', 1).tagged.toFixed(1)} (evolution) or{' '}
          {size('ppo_omni', 1).tagged.toFixed(1)} (PPO) of its own slow runners.
        </p>
      )}
    </section>
  );
}

// The fourth experiment: only the hunters learn, against fish whose behaviour is written by hand.
function ShoalSection({ shoal, a }) {
  const cfg = shoal.config;
  const total = cfg.N_RUNNERS;
  const f = shoal.fish;
  const t = shoal.training;
  const L = a.hunters.learned;
  const K = a.hunters.chase;
  const B = a.learned_blind;
  const one = a.team_size.find((r) => r.hunters === 1);
  // the first generation from which the hunters stay ahead of the hand-written chasers
  const behind = shoal.history.filter((h) => h.runners_left >= shoal.baseline.runners_left);
  const passed = shoal.history.find((h) => h.generation > (behind.length ? behind[behind.length - 1].generation : -1)) || shoal.history[0];
  const cols = [['Learned hunters', L], ['… hidden from each other', B], ['Hand-written chasers', K]];
  const rows = [
    [`Fish caught (of ${total})`, (m) => `${m.caught.toFixed(1)} ± ${m.caught_se.toFixed(1)}`],
    [`Catches within ${a.wall} of a wall`, (m) => share(m.catch_at_wall)],
    [`Fish time spent within ${a.wall} of a wall`, (m) => share(m.fish_at_wall)],
    ['Average distance between two hunters', (m) => m.hunter_spread.toFixed(2)],
    ['Time a hunter shares its nearest fish with another hunter', (m) => share(m.same_target)],
    [`Catches with a second hunter within ${a.near}`, (m) => share(m.second_hunter_near)],
    ['… and on the opposite side of the fish', (m) => share(m.pincer)],
  ];
  return (
    <section>
      <h2 className="text-2xl font-light text-gray-900 mb-3">Hunters against hand-written fish</h2>
      <p className="mb-3">
        In everything above, both sides were learning, so a team was only ever measured against an opponent that
        was changing with it. This experiment removes that. The prey are fish whose behaviour is written by hand
        and never changes, and only the hunters learn. There are {cfg.N_HUNTERS} hunters and {total} fish in the
        same arena. The hunters see everything, through the same attention network as before
        ({t.n_params.toLocaleString()} numbers), and are trained by evolution strategies to leave as little
        fish-time alive as possible.
      </p>
      <p className="mb-3">
        Each fish follows the classic schooling rules using only what is near it. It heads towards the middle of
        the fish within {f.NEIGHBOUR_R} of it, turns to swim the way they swim, and keeps from crowding them. It
        flees any hunter within {f.FEAR_R}, and darts sideways out of the path of one within {f.DODGE_R}, which
        works because a fish turns twice as fast as a hunter. It cruises at {Math.round(f.CRUISE * 100)}% of its top
        speed and sprints when a hunter is near. A fish&apos;s top speed is {cfg.V_MAX[1]} against a
        hunter&apos;s {cfg.V_MAX[0]}.
      </p>
      <p className="mb-3">
        For a yardstick there is also a hand-written hunter: turn towards the nearest fish and go flat out. Pick
        &ldquo;Hunters and fish&rdquo; under the show to watch; its last scene is the hand-written hunters.
      </p>

      <HistoryChart
        history={shoal.history}
        total={total}
        caption={`Fish left after a round (of ${total}), by generation of hunters`}
        reference={{ value: shoal.baseline.runners_left * total, label: 'hand-written chasers' }}
      />

      <div className="overflow-x-auto mt-6">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">{a.rounds} rounds each</th>
              {cols.map(([name]) => <th key={name} className={`${cellClass} font-medium`}>{name}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, fmt]) => (
              <tr key={name} className="border-b border-gray-100">
                <td className="py-1.5 px-3">{name}</td>
                {cols.map(([col, m]) => <td key={col} className={cellClass}>{fmt(m)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4">
        <strong>The learned hunters catch almost every fish.</strong> They average {L.caught.toFixed(1)} of {total},
        where the hand-written chasers catch {K.caught.toFixed(1)}. They passed the chasers around generation{' '}
        {passed.generation} and kept improving to the end of the run.
      </p>
      <p className="mt-3">
        <strong>They use the walls.</strong> {share(L.catch_at_wall)} of their catches happen within {a.wall} of a
        wall, against {share(K.catch_at_wall)} for the chasers, and under them the fish spend{' '}
        {share(L.fish_at_wall)} of their time there instead of {share(K.fish_at_wall)}. A fleeing fish cannot dart
        sideways through a wall, so a wall takes away the one move that beats a faster hunter.
      </p>
      <p className="mt-3">
        <strong>They use each other, to a degree.</strong> When the hunters are hidden from one another they bunch
        up (an average of {B.hunter_spread.toFixed(2)} apart instead of {L.hunter_spread.toFixed(2)}), more often go
        after the same fish, and catch {B.caught.toFixed(1)}. Catches with a second hunter on the far side of the
        fish fall from {share(L.pincer)} to {share(B.pincer)}. Seeing teammates is worth{' '}
        {(L.caught - B.caught).toFixed(1)} fish a round here. That understates it, because with {total} fish the
        full team has almost nothing left to catch.
      </p>

      <h3 className="text-lg font-medium text-gray-900 mt-8 mb-2">More or fewer hunters</h3>
      <p className="mb-3">
        The same hunters, with no further training, in teams of other sizes against the same {total} fish.
      </p>
      <div className="overflow-x-auto">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Hunters</th>
              <th className={`${cellClass} font-medium`}>Learned: fish caught</th>
              <th className={`${cellClass} font-medium`}>per hunter</th>
              <th className={`${cellClass} font-medium`}>Chasers: fish caught</th>
              <th className={`${cellClass} font-medium`}>per hunter</th>
            </tr>
          </thead>
          <tbody>
            {a.team_size.map((r) => (
              <tr key={r.hunters} className="border-b border-gray-100">
                <td className="py-1.5 px-3">{r.hunters}{r.hunters === cfg.N_HUNTERS ? ' (as trained)' : ''}</td>
                <td className={cellClass}>{r.learned.toFixed(1)}</td>
                <td className={cellClass}>{r.learned_per_hunter.toFixed(2)}</td>
                <td className={cellClass}>{r.chase.toFixed(1)}</td>
                <td className={cellClass}>{r.chase_per_hunter.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4">
        Most of the improvement is one hunter&apos;s own skill: a single learned hunter catches{' '}
        {one.learned.toFixed(1)} fish where a single chaser catches {one.chase.toFixed(1)}. The learned
        hunters&apos; catches per hunter fall as the team grows, which is what a fixed supply of {total} fish would
        produce on its own, so this table does not separate teamwork from running out of fish.
      </p>
      <p className="mt-3">
        This experiment does not show that seeing everything was needed. No hunters with local senses were trained
        against the fish, so there is nothing to compare with. It does show that the all-seeing network learns the
        game well once its opponent holds still, which the two-sided experiments above could not.
      </p>
    </section>
  );
}

// The fifth experiment: the fish experiment again with thruster physics and hunters that attract each other.
function ThrustSection({ d, a, shoalA }) {
  const cfg = d.config;
  const T = cfg.THRUST;
  const total = cfg.N_RUNNERS;
  const t = d.training;
  const L = a.hunters.learned;
  const K = a.hunters.chase;
  const B = a.learned_blind;
  const one = a.team_size.find((r) => r.hunters === 1);
  const big = a.team_size[a.team_size.length - 1];
  const bestChase = a.team_size.reduce((x, y) => (y.chase > x.chase ? y : x));
  const shoalWall = shoalA ? share(shoalA.hunters.learned.catch_at_wall) : 'much higher share';
  const cols = [['Learned hunters', L], ['… hidden from each other', B], ['Hand-written chasers', K]];
  const rows = [
    [`Fish caught (of ${total})`, (m) => `${m.caught.toFixed(1)} ± ${m.caught_se.toFixed(1)}`],
    ['Average distance between two hunters', (m) => m.hunter_spread.toFixed(2)],
    [`Catches within ${a.wall} of a wall`, (m) => share(m.catch_at_wall)],
    [`Catches with a second hunter within ${a.near}`, (m) => share(m.second_hunter_near)],
  ];
  return (
    <section>
      <h2 className="text-2xl font-light text-gray-900 mb-3">Thrusters, drag and hunters that attract each other</h2>
      <p className="mb-3">
        The fish experiment again with different physics. Every bot has a left and a right thruster. Both together
        push it forward; one stronger than the other turns it. The bots move through a thick fluid that slows both
        their motion and their spin, so a bot that stops thrusting coasts to a halt and can drift sideways as it
        turns. Top speeds work out the same as before ({Number((T.PUSH[0] / T.DRAG).toFixed(2))} for hunters, {Number((T.PUSH[1] / T.DRAG).toFixed(2))} for
        fish).
      </p>
      <p className="mb-3">
        The strange part: every hunter pulls on every other hunter with a force that falls off as the square of the
        distance between them, like gravity. The fish feel nothing of the kind, and nobody chooses it. At a
        distance of 0.1 the pull from one other hunter is about{' '}
        {Math.round((100 * T.GRAVITY * 0.1) / (0.01 + T.GRAVITY_SOFTEN ** 2) ** 1.5 / T.PUSH[0])}% of a hunter&apos;s
        full thrust. The fish follow the same schooling rules, turned into thruster settings, and the hunters&apos;
        two network outputs are their two thrusters.
      </p>
      <p className="mb-3">
        Training ran for {t.generations} generations, about {Math.round(t.seconds / 60)} minutes. Pick
        &ldquo;Thrusters and gravity&rdquo; under the show to watch.
      </p>

      <HistoryChart
        history={d.history}
        total={total}
        caption={`Fish left after a round (of ${total}), by generation of hunters`}
        reference={{ value: d.baseline.runners_left * total, label: 'hand-written chasers' }}
      />

      <div className="overflow-x-auto mt-6">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">{a.rounds} rounds each</th>
              {cols.map(([name]) => <th key={name} className={`${cellClass} font-medium`}>{name}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, fmt]) => (
              <tr key={name} className="border-b border-gray-100">
                <td className="py-1.5 px-3">{name}</td>
                {cols.map(([col, m]) => <td key={col} className={cellClass}>{fmt(m)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4">
        <strong>The learned hunters handle the pull much better than the chasers.</strong> They catch{' '}
        {L.caught.toFixed(1)} of {total} fish where the hand-written chasers catch {K.caught.toFixed(1)}. The chasers
        all head for the nearest fish and get drawn together: on average two of them are{' '}
        {K.hunter_spread.toFixed(2)} apart, and {share(K.same_target)} of the time a chaser is after the same fish
        as another. The learned hunters stay {L.hunter_spread.toFixed(2)} apart and share a target{' '}
        {share(L.same_target)} of the time.
      </p>
      <p className="mt-3">
        <strong>They are not using the walls or what they see of each other.</strong> {share(L.catch_at_wall)} of
        their catches are within {a.wall} of a wall, fewer than the chasers&apos; {share(K.catch_at_wall)} and far
        below the {shoalWall} of the previous experiment. Hiding the hunters from each other changes nothing (
        {B.caught.toFixed(1)} caught, {B.hunter_spread.toFixed(2)} apart), so keeping their distance is something
        each hunter does on its own, not a response to where its teammates are.
      </p>

      <h3 className="text-lg font-medium text-gray-900 mt-8 mb-2">More hunters stops helping</h3>
      <div className="overflow-x-auto">
        <table className="text-sm border-collapse">
          <thead>
            <tr className="border-b border-gray-300 text-gray-900">
              <th className="py-1.5 px-3 text-left font-medium">Hunters</th>
              <th className={`${cellClass} font-medium`}>Learned: fish caught</th>
              <th className={`${cellClass} font-medium`}>Chasers: fish caught</th>
            </tr>
          </thead>
          <tbody>
            {a.team_size.map((r) => (
              <tr key={r.hunters} className="border-b border-gray-100">
                <td className="py-1.5 px-3">{r.hunters}{r.hunters === cfg.N_HUNTERS ? ' (as trained)' : ''}</td>
                <td className={cellClass}>{r.learned.toFixed(1)}</td>
                <td className={cellClass}>{r.chase.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-4">
        Without the pull, adding hunters always caught more fish. Here the learned hunters gain nothing beyond{' '}
        {cfg.N_HUNTERS}, and {big.hunters} of them catch {big.learned.toFixed(1)}, fewer than {cfg.N_HUNTERS} do.
        The chasers do best with {bestChase.hunters} and get worse with more. Every extra hunter adds to the pull on
        all the others. A single learned hunter, which feels no pull, catches {one.learned.toFixed(1)}. Teams of
        other sizes were not trained, so this is how the {cfg.N_HUNTERS}-hunter policy copes, not the best that a
        bigger team could learn.
      </p>
    </section>
  );
}

export default function Case7() {
  const { data, teams, compare, shoalAnalysis, thrustAnalysis, error } = useTag({ want: 'es_omni,ppo_local,ppo_omni,shoal,thrust', compare: true });
  const [variant, setVariant] = useState('es_local');
  const shown = Object.keys(TEAM_LABELS).filter((id) => teams[id]);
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
          {data && <TagShow key={variant} data={teams[variant] || data} />}
        </div>
        <div className="flex flex-wrap items-center gap-3 mt-3 text-sm">
          <button type="button" onClick={goFullscreen} className="px-3 py-1.5 rounded bg-gray-900 text-white hover:bg-gray-700">Full screen</button>
          <Link to={variant === 'es_local' ? '/case7/tv' : `/case7/tv?team=${variant}`} className="px-3 py-1.5 rounded border border-gray-300 text-gray-800 hover:border-gray-500">Open the TV page</Link>
          {shown.length > 1 && <span className="inline-flex rounded border border-gray-300 overflow-hidden" role="group" aria-label="Which bots to show">
            {shown.map((key) => [key, TEAM_LABELS[key]]).map(([key, label]) => (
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

            {teams.es_omni && compare && <OmniSection data={data} omni={teams.es_omni} compare={compare} />}

            {teams.ppo_local && compare?.teams.some((t) => t.id === 'ppo_local') && <PpoSection teams={teams} compare={compare} />}

            {teams.shoal && shoalAnalysis && <ShoalSection shoal={teams.shoal} a={shoalAnalysis} />}

            {teams.thrust && thrustAnalysis && <ThrustSection d={teams.thrust} a={thrustAnalysis} shoalA={shoalAnalysis} />}

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Reproduce it</h2>
              <pre className="bg-gray-50 border border-gray-200 rounded p-4 text-sm overflow-x-auto">{'modal run case7/scripts/modal_train.py\nmodal run case7/scripts/modal_train.py --omni\nmodal run case7/scripts/modal_train.py --ppo local\nmodal run case7/scripts/modal_train.py --ppo omni\nnode case7/scripts/compare.mjs\nmodal run case7/scripts/modal_train.py --shoal --generations 800\nnode case7/scripts/shoal_analyze.mjs\nmodal run case7/scripts/modal_train.py --thrust --generations 700\nnode case7/scripts/shoal_analyze.mjs thrust'}</pre>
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

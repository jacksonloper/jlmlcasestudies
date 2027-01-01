import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import OceanShow from './OceanShow';
import useOcean from './useOcean';

const BLUE = '#2563eb';
const ORANGE = '#c2410c';

// One or two measures against generation. Hover for values. Lines are labelled at their right-hand ends.
function LineChart({ rows, series, title, yMax, yTicks, format }) {
  const [hover, setHover] = useState(null);
  const ref = useRef(null);
  const W = 640;
  const H = 240;
  const m = { l: 44, r: series.length > 1 ? 120 : 12, t: 10, b: 32 };
  const maxGen = rows[rows.length - 1].generation;
  const px = (g) => m.l + (g / maxGen) * (W - m.l - m.r);
  const py = (v) => H - m.b - (v / yMax) * (H - m.t - m.b);
  const onMove = (e) => {
    const r = ref.current.getBoundingClientRect();
    const g = ((((e.clientX - r.left) / r.width) * W - m.l) / (W - m.l - m.r)) * maxGen;
    setHover(rows.reduce((a, b) => (Math.abs(b.generation - g) < Math.abs(a.generation - g) ? b : a)));
  };
  const lastRow = rows[rows.length - 1];
  return (
    <figure className="m-0">
      <figcaption className="text-sm font-medium text-gray-900 mb-1">{title}</figcaption>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} className="w-full" onPointerMove={onMove} onPointerLeave={() => setHover(null)} role="img" aria-label={title}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={m.l} x2={W - m.r} y1={py(v)} y2={py(v)} stroke="#e5e7eb" strokeWidth="1" />
            <text x={m.l - 6} y={py(v) + 4} textAnchor="end" fontSize="11" fill="#6b7280">{format(v)}</text>
          </g>
        ))}
        {[0, 100, 200, 300, 400, 500].filter((g) => g <= maxGen).map((g) => (
          <text key={g} x={px(g)} y={H - m.b + 16} textAnchor="middle" fontSize="11" fill="#6b7280">{g}</text>
        ))}
        <text x={(m.l + W - m.r) / 2} y={H - 2} textAnchor="middle" fontSize="11" fill="#6b7280">generation</text>
        {series.map((s) => (
          <g key={s.label}>
            <path
              d={rows.map((h, i) => `${i ? 'L' : 'M'}${px(h.generation).toFixed(1)},${py(s.get(h)).toFixed(1)}`).join('')}
              fill="none"
              stroke={s.color}
              strokeWidth="2"
              strokeLinejoin="round"
              strokeDasharray={s.dash}
            />
            {series.length > 1 && (
              <text x={W - m.r + 8} y={py(s.get(lastRow)) + 4 + (s.nudge || 0)} fontSize="11" fill="#374151">{s.label}</text>
            )}
          </g>
        ))}
        {hover && (
          <g>
            <line x1={px(hover.generation)} x2={px(hover.generation)} y1={m.t} y2={H - m.b} stroke="#9ca3af" strokeWidth="1" />
            {series.map((s) => (
              <circle key={s.label} cx={px(hover.generation)} cy={py(s.get(hover))} r="4" fill={s.color} stroke="#fff" strokeWidth="2" />
            ))}
            <text
              x={px(hover.generation) + (hover.generation > maxGen * 0.55 ? -8 : 8)}
              y={m.t + 12}
              textAnchor={hover.generation > maxGen * 0.55 ? 'end' : 'start'}
              fontSize="12"
              fill="#111827"
            >
              gen {hover.generation}: {series.map((s) => `${series.length > 1 ? `${s.label} ` : ''}${format(s.get(hover))}`).join(', ')}
            </text>
          </g>
        )}
      </svg>
    </figure>
  );
}

const pct = (x) => (x === null ? '–' : `${Math.round(x * 100)}%`);

export default function Case8() {
  const { data, analysis, error } = useOcean({ withAnalysis: true });
  const boxRef = useRef(null);
  const goFullscreen = () => {
    const el = boxRef.current;
    if (el?.requestFullscreen) el.requestFullscreen().catch(() => {});
  };

  const cfg = data?.config;
  const t = data?.training;
  const total = cfg?.N_RUNNERS;
  const a = analysis;
  const zoneRows = a && [
    ['Near the surface', 'surface'],
    ['Near the floor', 'floor'],
    ['Near a side wall', 'side'],
    ['Near any boundary', 'boundary'],
    ['Open water', 'open'],
  ];
  const cell = 'py-1.5 px-3 text-right tabular-nums';

  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-5xl mx-auto px-6 py-12">
        <Link to="/" className="text-sm text-gray-500 hover:text-gray-900">← All case studies</Link>
        <header className="mt-4 mb-6">
          <h1 className="text-4xl font-light text-gray-900 mb-2">Case Study 8: Herding in 3D</h1>
          <p className="text-gray-600">
            The hunters and runners of Case Study 7, moved into a tank of water where they can swim in any direction.
            Do the hunters learn to herd, the way dolphins drive fish against the surface?
          </p>
        </header>

        <div ref={boxRef} className="bg-black rounded-lg overflow-hidden [&:fullscreen]:rounded-none [&:fullscreen]:flex [&:fullscreen]:items-center">
          {error && <div className="aspect-video flex items-center justify-center text-white">Could not load the trained bots: {error.message}</div>}
          {!error && !data && <div className="aspect-video" />}
          {data && <OceanShow data={data} />}
        </div>
        <div className="flex flex-wrap items-center gap-3 mt-3 text-sm">
          <button type="button" onClick={goFullscreen} className="px-3 py-1.5 rounded bg-gray-900 text-white hover:bg-gray-700">Full screen</button>
          <Link to="/case8/tv" className="px-3 py-1.5 rounded border border-gray-300 text-gray-800 hover:border-gray-500">Open the TV page</Link>
          <span className="text-gray-500">It loops on its own. Arrow keys skip between scenes.</span>
        </div>

        {data && a && (
          <div className="mt-12 space-y-10 text-gray-700 leading-relaxed">
            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">What you are watching</h2>
              <p className="mb-3">
                The tank is {cfg.BOX[0]} wide, {cfg.BOX[1]} deep front to back and {cfg.BOX[2]} tall. The bright outline on
                top is the water surface. There are no obstacles. {cfg.N_HUNTERS} red hunters start in the middle and{' '}
                {total} blue runners start around them. A runner that a hunter touches is out, and a round lasts{' '}
                {cfg.EPISODE_STEPS * cfg.DT} seconds. Hunters are faster ({cfg.V_MAX[0]} against {cfg.V_MAX[1]}); runners
                turn twice as sharply. Touching the surface, the floor or a wall costs a bot {Math.round((1 - cfg.BUMP_SLOWDOWN) * 100)}%
                of its speed on each step it is in contact, so a runner pressed against a boundary is slow.
              </p>
              <p className="mb-3">
                As in Case Study 7 there are two networks, one shared by the hunters and one by the runners. Each is{' '}
                {cfg.LAYERS.join(' → ')}, which is {t.n_params.toLocaleString()} numbers. A bot senses{' '}
                {cfg.RAYS.length} distances to the tank&apos;s boundaries, its depth, whether it is pointing up or down, its
                speed, its two nearest opponents and how they are moving, and its two nearest teammates. It outputs turn,
                pitch and throttle.
              </p>
              <p>
                To help you read depth on a flat screen, each bot casts a shadow on the floor, far bots are smaller and
                dimmer, and the camera swings slowly. The rounds are computed live in your browser from the saved
                weights.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">How they learned</h2>
              <p>
                The training is the same as in Case Study 7: both teams learn at once by evolution strategies, with{' '}
                {t.population} noisy copies of each network playing {t.episodes} rounds per generation, half against the
                current opponent and half against a saved earlier one. Nothing in the score mentions boundaries, depth or
                teammates: the hunters are scored only on how little runner-time survives. Training ran for{' '}
                {t.generations} generations on one T4 GPU on Modal and took about {Math.round(t.seconds / 60)} minutes.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">What happened</h2>
              <LineChart
                rows={data.history}
                series={[{ label: 'runners left', color: BLUE, get: (h) => h.runners_left * total }]}
                title={`Runners left after a round (of ${total}), each generation's teams against each other, in training tests`}
                yMax={total}
                yTicks={[0, 4, 8, 12, 16].filter((v) => v <= total)}
                format={(v) => v.toFixed(1).replace(/\.0$/, '')}
              />
              {/* RESULTS-PROSE-1 */}
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Is it herding?</h2>
              <p className="mb-4">
                To find out, the final teams played {a.final.rounds} rounds and every tag was logged with where it
                happened. &ldquo;Near&rdquo; a boundary means within {a.edge} of it. If hunters simply chased runners
                wherever they were, tags would be spread like the runners&apos; time. If they pin runners against a boundary,
                tags pile up there and a runner-second spent there is more dangerous than one in open water.
              </p>
              <div className="overflow-x-auto">
                <table className="text-sm border-collapse">
                  <thead>
                    <tr className="border-b border-gray-300 text-gray-900">
                      <th className="py-1.5 px-3 text-left font-medium">Zone</th>
                      <th className={`${cell} font-medium`}>Share of tank volume</th>
                      <th className={`${cell} font-medium`}>Share of runner time</th>
                      <th className={`${cell} font-medium`}>Share of tags</th>
                      <th className={`${cell} font-medium`}>Tags per runner-second there</th>
                    </tr>
                  </thead>
                  <tbody>
                    {zoneRows.map(([label, k]) => (
                      <tr key={k} className="border-b border-gray-100">
                        <td className="py-1.5 px-3">{label}</td>
                        <td className={cell}>{pct(a.volume_share[k])}</td>
                        <td className={cell}>{pct(a.final.time_share[k])}</td>
                        <td className={cell}>{pct(a.final.tag_share[k])}</td>
                        <td className={cell}>{a.final.tags_per_second[k]?.toFixed(3) ?? '–'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-sm text-gray-500 mt-2">
                The first three zones overlap at edges and corners, so their shares add up to more than &ldquo;near any
                boundary&rdquo;.
              </p>
              {/* RESULTS-PROSE-2 */}
              <div className="mt-6">
                <LineChart
                  rows={a.eras}
                  series={[
                    { label: 'share of tags', color: ORANGE, get: (e) => e.tag_share.boundary ?? 0 },
                    { label: 'share of runner time', color: BLUE, dash: '5 4', get: (e) => e.time_share.boundary, nudge: 0 },
                  ]}
                  title={`Near any boundary, by generation (${a.eras[0].rounds} rounds each)`}
                  yMax={1}
                  yTicks={[0, 0.25, 0.5, 0.75, 1]}
                  format={pct}
                />
              </div>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Do the hunters work together?</h2>
              <div className="overflow-x-auto">
                <table className="text-sm border-collapse">
                  <thead>
                    <tr className="border-b border-gray-300 text-gray-900">
                      <th className="py-1.5 px-3 text-left font-medium">Final teams, {a.final.rounds} rounds each</th>
                      <th className={`${cell} font-medium`}>Runners tagged (of {total})</th>
                      <th className={`${cell} font-medium`}>Per hunter</th>
                    </tr>
                  </thead>
                  <tbody>
                    {a.team_size.map((r) => (
                      <tr key={r.hunters} className="border-b border-gray-100">
                        <td className="py-1.5 px-3">{r.hunters} {r.hunters === 1 ? 'hunter' : 'hunters'}{r.hunters === cfg.N_HUNTERS ? ' (as trained)' : ''}</td>
                        <td className={cell}>{r.tagged.toFixed(2)} ± {r.tagged_se.toFixed(2)}</td>
                        <td className={cell}>{r.per_hunter.toFixed(2)}</td>
                      </tr>
                    ))}
                    <tr className="border-b border-gray-100">
                      <td className="py-1.5 px-3">{cfg.N_HUNTERS} hunters that cannot sense each other</td>
                      <td className={cell}>{a.hunters_blind_to_teammates.tagged.toFixed(2)} ± {a.hunters_blind_to_teammates.tagged_se.toFixed(2)}</td>
                      <td className={cell}>{(a.hunters_blind_to_teammates.tagged / cfg.N_HUNTERS).toFixed(2)}</td>
                    </tr>
                    <tr className="border-b border-gray-100">
                      <td className="py-1.5 px-3">{cfg.N_HUNTERS} hunters, runners cannot sense each other</td>
                      <td className={cell}>{a.runners_blind_to_teammates.tagged.toFixed(2)} ± {a.runners_blind_to_teammates.tagged_se.toFixed(2)}</td>
                      <td className={cell}>{(a.runners_blind_to_teammates.tagged / cfg.N_HUNTERS).toFixed(2)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              {/* RESULTS-PROSE-3 */}
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Reproduce it</h2>
              <pre className="bg-gray-50 border border-gray-200 rounded p-4 text-sm overflow-x-auto">{'modal run case8/scripts/modal_train.py\nnode case8/scripts/analyze.mjs'}</pre>
              <p className="mt-3">
                The first command trains the teams and writes <code>case8/data/ocean.json</code>. The second plays rounds
                with the same simulator this page uses and writes the measurements above to{' '}
                <code>case8/data/analysis.json</code>. The site serves those files as they are; it does not call Modal.
              </p>
            </section>
          </div>
        )}
      </div>
    </div>
  );
}

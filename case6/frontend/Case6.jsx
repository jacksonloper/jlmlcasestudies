import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import RacerShow from './RacerShow';
import useRacers from './useRacers';

// One measure against generation, from the training log. Hover for values.
function HistoryChart({ history, field, title, format, max }) {
  const [hover, setHover] = useState(null);
  const ref = useRef(null);
  const W = 420;
  const H = 210;
  const m = { l: 40, r: 12, t: 10, b: 30 };
  const maxGen = history[history.length - 1].generation;
  const yMax = max ?? Math.ceil(Math.max(...history.map((h) => h[field])));
  const px = (g) => m.l + (g / maxGen) * (W - m.l - m.r);
  const py = (v) => H - m.b - (Math.max(v, 0) / yMax) * (H - m.t - m.b);
  const d = history.map((h, i) => `${i ? 'L' : 'M'}${px(h.generation).toFixed(1)},${py(h[field]).toFixed(1)}`).join('');
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);
  const xTicks = [0, 50, 100, 150, 200].filter((g) => g <= maxGen);
  const onMove = (e) => {
    const r = ref.current.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    const g = Math.round(((x - m.l) / (W - m.l - m.r)) * maxGen);
    setHover(history[Math.min(Math.max(g, 0), history.length - 1)]);
  };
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
        {xTicks.map((g) => (
          <text key={g} x={px(g)} y={H - m.b + 16} textAnchor="middle" fontSize="11" fill="#6b7280">{g}</text>
        ))}
        <text x={(m.l + W - m.r) / 2} y={H - 2} textAnchor="middle" fontSize="11" fill="#6b7280">generation</text>
        <path d={d} fill="none" stroke="#2563eb" strokeWidth="2" strokeLinejoin="round" />
        {hover && (
          <g>
            <line x1={px(hover.generation)} x2={px(hover.generation)} y1={m.t} y2={H - m.b} stroke="#9ca3af" strokeWidth="1" />
            <circle cx={px(hover.generation)} cy={py(hover[field])} r="4" fill="#2563eb" stroke="#fff" strokeWidth="2" />
            <text
              x={px(hover.generation) + (hover.generation > maxGen * 0.6 ? -8 : 8)}
              y={m.t + 12}
              textAnchor={hover.generation > maxGen * 0.6 ? 'end' : 'start'}
              fontSize="12"
              fill="#111827"
            >
              gen {hover.generation}: {format(hover[field])}
            </text>
          </g>
        )}
      </svg>
    </figure>
  );
}

export default function Case6() {
  const { data, error } = useRacers();
  const boxRef = useRef(null);

  const goFullscreen = () => {
    const el = boxRef.current;
    if (el?.requestFullscreen) el.requestFullscreen().catch(() => {});
  };

  const t = data?.training;
  const last = data?.history[data.history.length - 1];
  const first = data?.history[0];

  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-5xl mx-auto px-6 py-12">
        <Link to="/" className="text-sm text-gray-500 hover:text-gray-900">← All case studies</Link>
        <header className="mt-4 mb-6">
          <h1 className="text-4xl font-light text-gray-900 mb-2">Case Study 6: Bots Learning to Race</h1>
          <p className="text-gray-600">
            Tiny neural networks learn to drive by trial and error. Each scene shows one generation on a track it has
            never seen; at the end, eight generations race each other.
          </p>
        </header>

        <div ref={boxRef} className="bg-black rounded-lg overflow-hidden [&:fullscreen]:rounded-none [&:fullscreen]:flex [&:fullscreen]:items-center">
          {error && <div className="aspect-video flex items-center justify-center text-white">Could not load the trained bots: {error.message}</div>}
          {!error && !data && <div className="aspect-video" />}
          {data && <RacerShow data={data} />}
        </div>
        <div className="flex flex-wrap items-center gap-3 mt-3 text-sm">
          <button type="button" onClick={goFullscreen} className="px-3 py-1.5 rounded bg-gray-900 text-white hover:bg-gray-700">Full screen</button>
          <Link to="/case6/tv" className="px-3 py-1.5 rounded border border-gray-300 text-gray-800 hover:border-gray-500">Open the TV page</Link>
          <span className="text-gray-500">It loops on its own. Arrow keys skip between scenes.</span>
        </div>

        {data && (
          <div className="mt-12 space-y-10 text-gray-700 leading-relaxed">
            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">What you are watching</h2>
              <p className="mb-3">
                Each dot is a bot with a {data.config.LAYERS.join(' → ')} neural network ({t.n_params} numbers in all). It sees{' '}
                {data.config.RAY_ANGLES_DEG.length} distance readings to the track edge (the faint lines on the leading bot) and its
                own speed, and it outputs steering and throttle. The faster a bot goes, the wider it turns, so it has to brake
                for corners. Touching the edge ends its run.
              </p>
              <p className="mb-3">
                In the generation scenes, the 60 bots are that generation&apos;s population: the generation&apos;s policy plus
                random noise, which is how the training algorithm explores. In the finale, each bot is the un-noised policy
                of one generation, and the number above it is that generation.
              </p>
              <p>
                The driving is computed live in your browser from the saved network weights, on a track generated at random
                for each scene. The tracks in training were also random, so the bots have not seen these ones before.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">How they learned</h2>
              <p className="mb-3">
                The method is evolution strategies. Each generation, {t.population} noisy copies of the current policy each
                drive {t.tracks_per_generation * t.starts_per_track} runs of 30 simulated seconds on {t.tracks_per_generation} new
                random tracks. A copy&apos;s score is how far round the track it gets. The policy then moves towards the noise
                that scored well. Nobody shows the bots how to drive, and there is no reward for anything except distance.
              </p>
              <p>
                Training ran for {t.generations} generations on one T4 GPU on Modal and took {Math.round(t.seconds)} seconds.
                The simulator is written in JAX for training and again in JavaScript for this page.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">The learning curve</h2>
              <p className="mb-4">
                After every generation, the policy drove {t.test_tracks * t.test_starts} runs on {t.test_tracks} held-out tracks
                that were never used for training. It went from {first.test_laps.toFixed(2)} laps per run at the start
                to {last.test_laps.toFixed(2)} at the end, with {Math.round(last.test_crash_rate * 100)}% of the final runs
                crashing.
              </p>
              <div className="grid md:grid-cols-2 gap-8">
                <HistoryChart history={data.history} field="test_laps" title="Laps in 30 s on held-out tracks" format={(v) => v.toFixed(1)} />
                <HistoryChart history={data.history} field="test_crash_rate" title="Share of held-out runs that crashed" format={(v) => `${Math.round(v * 100)}%`} max={1} />
              </div>
              <p className="mt-4">
                You can see each stage of the curve in the show. The untrained bots barely move. By generation 10 they
                have found the throttle, and every one of them crashes at the first bend. At generations 18 and 19 the
                policy almost stops: it creeps along at about 2% of top speed and hardly ever crashes, but it gets nowhere.
                Then it speeds up and crashes again, and by generation 25 it is braking and steering, with crashes down
                from every run to about 3%. From there on the bots stay on the track and get faster.
              </p>
            </section>

            <section>
              <h2 className="text-2xl font-light text-gray-900 mb-3">Reproduce it</h2>
              <pre className="bg-gray-50 border border-gray-200 rounded p-4 text-sm overflow-x-auto">modal run case6/scripts/modal_train.py</pre>
              <p className="mt-3">
                This writes <code>case6/data/racers.json</code>, which holds the simulator constants, the training log and the
                policy at {data.snapshots.length} generations. The site serves that file as it is; it does not call Modal.
              </p>
            </section>
          </div>
        )}
      </div>
    </div>
  );
}

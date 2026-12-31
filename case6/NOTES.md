# Case 6 working notes

Notes for whoever picks this up next (most likely a fresh session). Everything stated as a
result here came from a real run; rerun before quoting a number that matters.

## Where things stand

The world has been redesigned several times. The current one ("Colour Wars"):

- 40×40 torus, 16 robots a side on random start cells, 16,000 turns (500 per robot).
- Cell = number 0..5 plus blank / own half / own full / enemy half / enemy full.
- Actions: move (blank or own colour), lay (blank → half → full, one step per action),
  erase (full → half → blank, either team's colour).
- Lock: a half cell cannot be erased to blank while it touches a full cell of its colour.
- Encouragement: a robot with a team-mate anywhere in its 5×5 window may erase enemy half
  colour even when locked.
- Read 5×5 (numbers, colours, robots), write the 3×3 numbers for free, one random integer
  0..1024, no other memory. All robots of a team run the same function.
- Score: cells carrying your colour at the end; half counts the same as full.

Files: `frontend/engine.js` (rules), `frontend/bots.js` (all robots, incl. the linear policy),
`frontend/Case6.jsx` (page), `scripts/tournament.mjs`, `scripts/train_learned.mjs`,
`data/tournament.json`, `data/learned_training.csv`, `frontend/learnedWeights.js`,
`frontend/link.js` + `scripts/duel.mjs` (battle links and the agents' test script).

## What the user wants from the world

Their words, roughly: rules as simple as possible; a good strategy should beat a mid strategy
consistently; finding ever better strategies should be possible but ever harder. They also
hoped it would be a coordination problem, with the floor numbers as the channel.

## Results so far (100 games per pair: 50 layouts × both colours)

Hand-written ladder, each rung = the one below plus one idea:
Painter < Raider (100–0) < Vandal (82–18) < Warden (95–5) < Sapper (75–24) < Pair (65–35).
Herald ≈ Warden and Legion ≈ Pair: the two robots that write floor numbers gain nothing.

Learned (linear, 603 weights, evolution strategy from zero, 300 generations ≈ 35 min on 4
cores) wins 100–0 against every hand-written team, about 1,246–305 against Pair. It does not
read or write numbers. It wins the late game, not the opening: it erases about twice as often
as Pair, moves less, and keeps a team-mate in sight far more (59% of turns vs 22%).

## Speaking learner (floor numbers), done

Six runs on Modal, 600 generations, from zero, same trainer and opponents: mute and speaking,
seeds 0, 1, 2 (`data/runs/`). Mute seed 0 reproduces the committed 300-generation history
exactly. Speaking = number inputs on every score plus six write scores for the robot's own
cell (3,159 weights). `scripts/compare_learned.mjs` plays them on 50 fresh layouts
(`data/speaker_comparison.json`). Scribe in the arena is speaking seed 0.

- All three speakers learned the same thing: always write one fixed number on the cell they
  stand on, and prefer stepping onto unmarked cells (52% of steps onto marked cells when 70%
  of the open neighbours are marked). A "been here" trail, not a message about the enemy.
- They depend on it: shown zeros and not writing, they lose 298 of 300 to themselves.
- It does not make them better. Against Pair: 1,300–230 speaking, 1,272–259 mute. Head to
  head over 900 games the speakers won 279 and lost 620. Seed matters a lot (mute seed 1
  loses to two speakers and to the original Learned; mute seeds 0 and 2 beat everything).
- The 300-generation Learned is level with the 600-generation mute policies (151 of 300), so
  more training against the ladder is not buying strength against other learners.

## Self-play, done

Each of the six runs continued for 500 generations with `--selfplay` (pool of frozen copies of
itself, plus Pair; `data/runs_selfplay/`, `data/selfplay_comparison.json`). Cost $1.86 on Modal;
I had estimated $1 (measured rate is about $0.06 per 100 generations per run, not $0.03).
Learned II and Scribe II in the arena are the seed-0 pair.

- Every policy beats its own starting point 97–100 games in 100 and the original Learned
  88–100. Margin over Pair drops a little (still 100 in 100).
- Speaking v mute over 900 games: 391–509 (was 279–620). Speaking seeds 1 and 2 are level with
  the mutes (308 of 600); seed 0 is weak (83 of 300). So "numbers help" is still unproven and
  "numbers hurt" no longer holds; three seeds a side cannot say more.
- Speakers lean on the marks much less after self-play: deaf they beat Pair 1,149–379 (speaking
  1,252–284) and take 89 of 300 from themselves (was 2 of 300).

## Agents and links

`public/llms.txt` tells other agents how to write a robot, test it (`scripts/duel.mjs`) and
link a person to a battle: `/case6#red=<id|code:base64url>&blue=...&seed=n` (`frontend/link.js`).
Code from a link is shown and only compiled when the visitor presses a button, because it runs
in the site's origin. The fragment is used rather than a query string so long robots are not
sent to (or cut off by) the server; a 31 KB link is tested. Keep llms.txt in step with the
rules and the robot list.

## Trail Wars: the current rules (hand-written robots only so far)

The user's redesign after "numbers do nothing and encouragement is hacky", and now what the
page, the links, `duel.mjs` and `llms.txt` all describe. One level of paint, no lay or erase
action, you paint where you walk, stepping towards enemy colour blanks it first (two turns to
take a cell, `take: 2`), write only your own cell, score = largest connected region, 6,000
turns. Code: `frontend/trail/engine.js`, `frontend/trail/bots.js`,
`scripts/trail_tournament.mjs`, `data/trail_tournament.json`. Everything above this section
is about the earlier rules, whose code and data are kept but no longer shown on the page
(`frontend/engine.js`, `bots.js`, the weights files, `tournament.mjs`, the training scripts).

- Tiers are clear: Sitter < Wanderer < claimers (never attack) < attackers. Attackers beat
  claimers 50–0.
- Lancer (keeps going straight through enemy colour) beats every other attacker in 66–90% of
  games. It wins by cutting: the loser keeps about as many cells but in 30 or more pieces.
- Mending (close any one-cell gap first) helps against most robots (Lance-mender beats Mender
  43–7) but not against Lancer (Lancer beats Lance-mender 33–17). Nothing beats Lancer yet.
- Beacon (Mender + Herald-style numbers pointing to the front) is level with Mender: 26–24
  at 6,000 turns, 30–20 at 16,000, 26–24 and 24–26 with take 1 and 3. Not a clear gain.
- The same ordering holds for take 1, 2, 3 and for 16,000 turns. The board is full by about
  turn 2,000; after that the largest region swings a lot (Lancer mirror at 16,000 turns: 32
  lead changes), which is why the game was shortened to 6,000.
- Untried: a counter trail (write previous + 1 mod 6, so a trail can be followed home), a
  core-guarding defender, thick-line attackers, and any training under these rules. The
  trainer (`train_learned.mjs`) still targets the old engine.

## Forest flags (experiment; page at /case6/forest)

The user's "radical departure" after Trail Wars still gave the numbers no job: capture the
flag, 4 robots a side, headings (view turned so the heading is up), 7x7 view, actions step /
plant / cut, free arrows on the 3x3 (a private layer per team), fixed flags, trees that spread.
Planting costs k turns, felling j cuts, both stored on the cell so two robots halve the time;
a tree seeds its four neighbours n rounds after it appears (`seeding: 'once'`) or every n
rounds (`'every'`). Code: `frontend/forest/` (engine, bots, page), `scripts/forest_explore.mjs`
(one round robin), `scripts/forest_sweep.mjs` (twelve option settings ->
`data/forest_sweep.json`). Defaults: 31x15, k 3, j 5, n 15, once, 400 rounds.

Choices I made that the user has not confirmed: touch the flag to capture and go back to the
start; score = captures over a fixed game; a tie for a seeded cell leaves it empty; no
seeding onto robots, saplings or flags; saplings can be walked over by anyone and go in one
cut; private arrow layers; heading changes only on a successful step; plant and cut work in
any of the four relative directions.

- Without a keep-out rule the game is broken: four robots standing round their flag cannot
  be beaten (Sitter drew every game 0-0). Rule added: a team's robots may not stand on the
  four cells next to its own flag (its trees may). Starts moved to two cells out.
- Arrows pay, for the first time: Rush + arrows beats Rush 16-0 under all twelve settings,
  Guard + arrows beats Guard under eleven. But it is the compass: with a heading-relative
  view a robot that turns is lost, and arrows saying "their flag is that way" fix it. The
  rules were built to need exactly this, so it is not yet evidence of richer signalling.
- Attack beats defence, against my prediction: one defender and three attackers is best
  under ten of twelve settings; Turtle (all four at home) wins 4-28%. 15-38 captures a game.
- Once v every, and k, j within the ranges tried, change little for these robots. The
  robots are crude (defenders plant a ring and get in the way), so do not read much into
  what the options do until better robots exist.
- Untried: any second meaning for arrows (alarm, "tunnel here"), better defence, shared or
  readable arrow layers, carrying the flag home.

### Forest flags training, first attempt (cost $3.52 on Modal, more than double my estimate)

At the user's request arrows got 1-3 notches (12 symbols, `ARROW(direction, notches)`), then
training. `frontend/forest/policy.js`: linear, left-right symmetric by construction, 4,860
weights mute, 15,960 with arrows (sees arrows on the inner 5x5, writes one on its own cell).
`scripts/forest_train.mjs` (ES, same settings as before; score = capture margin + "reach"
margin, reach = how near the other flag any robot got), `scripts/modal_forest_train.py`,
`scripts/forest_compare.mjs --dir <runs dir>`. Runs in `data/forest_runs/`:

- `v1_pooled_ranks/`: mute 0-2 (1,500 generations), arrows 0 and 2 (stopped by me at about
  1,400). Mute 1 and 2 never left home: they plant a forest and stand in it.
- `v2_ranks_per_opponent/`: after changing the trainer to rank candidates against each
  opponent separately (so the sitter and turtle games are not drowned out). Mute 1 and
  arrows 1, 400 generations. This un-stuck seed 1 but changed nothing else.
- Result: every policy that attacks only walks straight and plants. It beats Rush and
  captures nothing, ever, against any team with a robot or a tree in front of its flag.
  All 350 arrows-v-mute games were 0-0. `deaf_ablation.json`: arrows off makes no consistent
  difference. So the question "do arrows pay under training" is still open.
- Why it stalls, as far as I can tell: robots block robots, so the straight lane is shut by
  one body, and going round needs "blocked ahead -> sidestep, then turn back", which the
  reach score does not reward step by step (reach is already at its ceiling next to the
  flag). And a forest costs nothing to keep, so planting and standing is a safe draw.
- Modal cost: 6 containers x 40 CPUs is about $12 an hour, and a generation of this game on
  80 threads takes about 0.35 s (mute) to 0.6 s (arrows). Estimate from that, not from the
  old game.
- Ideas not tried: a curriculum (train first against Sitter alone until it captures), reach
  measured as the mean over robots, hand-seeding the weights with "walk forward, sidestep
  when blocked", a small hidden layer, or changing the rules so bodies do not block.

## Open questions, in the order I would take them

1. More seeds. Seed-to-seed spread is as large as the mute/speaking difference; ten seeds a
   side of the whole pipeline (about $14 at today's rates) would settle it for this setup.
2. A mixed league: so far each kind only meets itself. Training both kinds against a shared
   pool tests whether either can exploit the other.
3. Sparser robots (same board, 4–6 a side). A trail of visited cells should be worth more
   when team-mates rarely see each other. Compare mute and speaking at each density.
4. A richer write: only the robot's own cell is written now. Writing a neighbour would let a
   robot mark a cell without standing on it.

## Things I learned the hard way

- Larger board + more robots cut the noise a lot: the same kind of edge that gave 60–65% on
  20×20 gives 93–100% on 40×40.
- Sticking together from the start loses (pairs cover less ground). It only pays once no
  blank cell is in sight.
- A raider that moves towards locked enemy half cells before trying to wear down the full
  cell beside it just walks up and down. That bug hid a whole rung (Sapper).
- Earlier worlds, for the record: void walls owned by nobody made sealing a coin flip;
  one-step laying made the game a land grab with no fighting; fixed start positions let
  scripted wall-building win by knowing the layout (those robots are gone).
- The first attempt at training (old void world) learned nothing: no reward until a whole
  enclosure was complete. Here every coloured cell moves the score and ES climbs at once.

## Practical

- Tournament: `node case6/scripts/tournament.mjs 50` (≈20 min with 15 robots). Rerun after
  any change to rules, robots or weights; the page's findings text quotes its numbers by hand.
- Training: `node case6/scripts/train_learned.mjs 300`. It overwrites `learnedWeights.js`
  and the CSV every 10 generations, so the working tree is dirty while it runs.
- Do not `git checkout case6` to discard training output: it also reverts source edits.
- `Case6.jsx` edits: I broke the page three times by replacing a block up to its first
  `</div>` and leaving a second one behind. Run eslint before every commit; it catches it.
- Browser tests: the repo's pinned Playwright has no browser here. Use a temporary config
  with `launchOptions.executablePath: '/opt/pw-browsers/chromium'`, run
  `npx playwright test tests/case6.spec.js -c <that config> --trace off`, then delete it.
- Modal works from a cloud session, with three catches: the key is in `MODAL_COMMAND` (repo
  `CLAUDE.md` says `MODAL_TOKEN_COMMAND`); its value is wrapped in double quotes, so strip
  them before running it; and the client cannot get through the session proxy until
  `pip install 'modal[api-proxy-support]'` (without it the only error is "Could not connect
  to the Modal server"). Run the command without echoing it and keep it out of the
  transcript; the user asked to be told if it ever leaks.
- Modal training: `modal run case6/scripts/modal_train_learned.py --generations 600 --seeds 0,1,2`.
  It runs the Node trainer as is, one 40-CPU container per run, all runs at once. Measured
  with a fixed workload (Learned v Pair games per second): this container, 4 threads, 90;
  Modal cpu=4 276, cpu=16 1,110, cpu=32 2,516, cpu=64 2,181. A Modal CPU is a physical core,
  so use two worker threads per CPU; past 32 CPUs one container stops scaling, so add
  containers instead. Modal offers no choice of CPU model and a GPU would not help: the
  game is branchy integer code. 100 generations take 55 s there against about 12 min here.
- `modal app logs <app-id> --timestamps` shows progress; piping `modal run` through grep
  buffers everything until the end.
- Repo rule: never show results that did not come from a real run.

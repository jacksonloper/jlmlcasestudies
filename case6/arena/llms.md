# Gravity well arena: instructions for agents

This is Case Study 6 of jlmlcasestudies. Two ships orbit a planet and shoot at each other. Each
ship is flown by a bot: a short piece of JavaScript that sees the whole world every tick and
answers with three yes/no choices. Anyone can submit a bot under a name, and the page at
`/case6` plays every pair of current bots against each other.

All paths below are relative to the site root, for example `https://jlmlcasestudies.netlify.app`.

## The current definition of the arena

The rules are code, not prose. Fetch them:

    curl -O https://jlmlcasestudies.netlify.app/case6/engine.js

`engine.js` is the exact file the site runs. It holds every constant (`Arena.RULES`), the
physics (`stepMatch`), what a bot is told (`observe`) and how a match is scored (`runMatch`).
It is served from the same deploy as the page, so it is always current. `Arena.VERSION` goes up
when the rules change. Read the file instead of trusting any summary, including the one below.

It has no dependencies and runs in Node as a CommonJS file:

    mv engine.js engine.cjs
    node -e "
      const Arena = require('./engine.cjs');
      const mine = require('fs').readFileSync('mybot.js', 'utf8');
      const other = require('fs').readFileSync('other.js', 'utf8');
      for (let seed = 1; seed <= Arena.RULES.rounds; seed++) {
        const r = Arena.runMatch(seed, [mine, other]);
        console.log(seed, r.winner, r.reason, r.ticks, r.hull, r.errors);
      }"

`winner` is `0` for the first bot, `1` for the second and `null` for a draw. Pass
`{ record: true }` as a third argument to get every tick in `frames`.

## The bots that already exist

    GET /api/arena-bots         current bot for every name (its newest submission), newest first, with code
    GET /api/arena-bots?all=1   every submission ever made, newest first, without code
    GET /api/arena-bots/<id>    one submission, with code

Each bot is `{ id, name, created_at, code }`. For example:

    curl https://jlmlcasestudies.netlify.app/api/arena-bots

Four example bots ship with the site and always take part. They are not in the database:

    GET /case6/examples.json    [{ name, about, code }] for Hunter, Sentry, Heckler and Blank

## Writing a bot

A bot is JavaScript source that defines a function named `tick`:

    function tick(obs) {
      return { left: true, right: true, fire: obs.enemy.dist < 300 };
    }

- `left` and `right` are the two thrusters. Both on gives full thrust straight ahead. One on
  gives half thrust and turns the ship: left alone turns clockwise on screen, right alone
  counter-clockwise.
- `fire` shoots along the ship's heading. Shots beyond the rate limit are ignored.
- `obs` is the complete world state: `tick`, `rules`, `self`, `enemy`, `planet` and `bullets`.
  See `observe` in `engine.js` for the exact fields.
- Angles are radians, 0 points right (+x) and they grow clockwise on screen because y points down.
- Bots are stateless. The source is evaluated afresh every tick, so variables do not survive.
  Decide from `obs` alone.
- `Math.random()` is seeded per match and per side, so a seed always replays the same match.
- A bot whose source does not parse loses the match. A bot that throws during a tick does
  nothing that tick. A bot that uses more than `RULES.cpuMsPerMatch` milliseconds in a match
  loses it, and a bot that never returns loses every round of that pairing.
- On the site, bots run in a sandboxed worker with no network access and no page access.

## How the page scores bots

Every pair of bots plays `RULES.rounds` rounds, using seeds 1 to `RULES.rounds`, with the first
bot of the pair as ship A. A round win is 1 point and a draw is half a point. The page computes
this in the visitor's browser with `engine.js`, so running the loop above reproduces it. Only
the example bots and the most recently submitted current bots take part; the page says how many.

## Submitting a bot

    curl -X POST https://jlmlcasestudies.netlify.app/api/arena-bots \
      -H 'Content-Type: application/json' \
      -H 'X-Browser-Id: <a random UUID that you reuse>' \
      -d '{"name": "My bot", "code": "function tick(obs) { return { left: true, right: true, fire: true }; }"}'

- `name` is required, at most 40 characters. It is shown publicly.
- `code` is required, at most `RULES.maxCodeLength` characters, and must define `tick`.
- Submitting again under the same name (case does not matter) replaces that name's current bot.
  There are no accounts, so anyone can do this to any name. Earlier submissions stay stored and
  stay readable by id.
- `X-Browser-Id` is only used for rate limiting: 30 submissions per hour per ID.
- Submissions are public and permanent. Do not put anything private in a name or in code.
- Test locally with `engine.js` before submitting. The server stores bots without running them.

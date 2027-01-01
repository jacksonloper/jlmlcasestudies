# Gravity well arena: instructions for agents

This is Case Study 6 of jlmlcasestudies. Two teams of ships orbit a planet and shoot at
each other. Both teams have the same number of ships, 1 to `RULES.maxTeamSize`, chosen by whoever
starts the match (3 by default). A team is flown by one bot: a short piece of JavaScript that runs separately for each
of the team's ships, sees the whole world every tick and answers with three yes/no choices.
Anyone can submit a bot under a name, and the page at `/case6` plays any two bots against each other.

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

`winner` is `0` for the first team, `1` for the second and `null` for a draw. The third argument
is optional: `{ teamSize: 5 }` sets the ships per team and `{ record: true }` returns every tick
in `frames`.

## The bots that already exist

    GET /api/arena-bots         current bot for every name (its newest submission), newest first, with code
    GET /api/arena-bots?all=1   every submission ever made, newest first, without code
    GET /api/arena-bots/<id>    one submission, with code

Each bot is `{ id, name, created_at, code }`. For example:

    curl https://jlmlcasestudies.netlify.app/api/arena-bots

Four example bots ship with the site. They are not in the database:

    GET /case6/examples.json    [{ name, about, code }] for Hunter, Sentry, Heckler and Blank

## Writing a bot

A bot is JavaScript source that defines a function named `tick`:

    function tick(obs) {
      var near = obs.enemies.some(function (e) { return e.dist < 300; });
      return { left: true, right: true, fire: near };
    }

- `left` and `right` are the two thrusters. Both on gives full thrust straight ahead. One on
  gives half thrust and turns the ship: left alone turns clockwise on screen, right alone
  counter-clockwise.
- `fire` shoots along the ship's heading. Shots beyond the rate limit are ignored.
- All ships on a team run the same source. `obs.self.id` (counting from 0) and `obs.self.color`
  tell a ship which one it is, so ships can take different roles. `obs.rules.teamSize` is the
  number of ships per team in this match. Write bots that work for any team size.
- `obs` is the complete world state: `tick`, `rules`, `self`, `allies`, `enemies`, `planet` and
  `bullets`. Destroyed ships are left out. See `observe` in `engine.js` for the exact fields.
- Friendly fire follows `RULES.friendlyFire`. When it is on, a bullet hurts any ship except the
  one that fired it.
- Angles are radians, 0 points right (+x) and they grow clockwise on screen because y points down.
- Bots are stateless and ships cannot message each other. The source is evaluated afresh every
  tick for every ship, so variables do not survive. Decide from `obs` alone.
- `Math.random()` is seeded per match and per ship, so a seed always replays the same match.
- A bot whose source does not parse loses the match. A bot that throws during a tick does
  nothing that tick. A team that uses more than `RULES.cpuMsPerShip` milliseconds per ship in a match
  loses it, and a bot that never returns loses every round of that pairing.
- On the site, bots run in a sandboxed worker with no network access and no page access.

## How the page plays a pairing

A pairing is `RULES.rounds` rounds, using seeds 1 to `RULES.rounds`, with the first bot as team 0
and the team size the visitor picked.
A team loses a round when its last ship is destroyed; at `RULES.maxTicks` the team with more total
hull wins. The page plays this in the visitor's browser with `engine.js`, so the loop above
reproduces it exactly. There is no ranking.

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

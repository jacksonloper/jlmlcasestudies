// Gravity well arena: the complete definition of the game.
//
// Two ships orbit a planet. Every tick each ship's bot sees the whole world and answers
// { left, right, fire }. This file is the single source of truth for the rules: the site runs
// matches with it, and anyone can download it and run the same matches in Node.
//
//   const Arena = require('./engine.js');            // or load it with a <script> tag: window.Arena
//   const result = Arena.runMatch(1, [codeA, codeB]); // codeA/codeB are bot source strings
//
// Bots are stateless: their source is evaluated afresh every tick, so nothing carries over.
/* global module */
(function (root) {
  'use strict';

  var VERSION = 1;

  var RULES = {
    size: 800,               // the arena is size x size and wraps at every edge
    planetRadius: 60,        // the planet sits at the centre
    gm: 1000,                // gravity: acceleration toward the planet = gm / distance^2
    shipRadius: 10,
    thrust: 0.035,           // acceleration per burning thruster, per tick
    turnRate: 0.07,          // radians per tick when exactly one thruster burns
    maxSpeed: 7,
    bulletSpeed: 7,          // added to the firing ship's own velocity
    bulletLife: 80,          // ticks
    bulletDamage: 12,
    bulletRadius: 3,
    maxShots: 5,             // at most maxShots shots in any shotWindow ticks
    shotWindow: 20,
    hull: 100,
    impactFree: 0.4,         // speed into the planet that costs nothing
    impactDamagePerSpeed: 12,
    bounce: 0.5,
    startRadius: 260,        // ships start opposite each other in circular orbit
    maxTicks: 3000,          // then the ship with more hull wins
    rounds: 5,               // a pairing is played over seeds 1..rounds
    cpuMsPerMatch: 400,      // total thinking time per bot per match before it forfeits
    maxCodeLength: 20000
  };

  function makeRng(seed) {
    var s = (seed >>> 0) || 1;
    return function () { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
  }
  function wrapPos(v) { var S = RULES.size; return ((v % S) + S) % S; }
  function wrapDelta(d) { var S = RULES.size; d = ((d % S) + S) % S; return d > S / 2 ? d - S : d; }
  function now() { return typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now(); }

  // Turns bot source into a factory. Calling factory(math) evaluates the source and returns its
  // tick function. Throws if the source does not parse.
  function compile(code) {
    return new Function('Math', '"use strict";\n' + code + '\n;return (typeof tick === "function") ? tick : null;');
  }

  // makers: two factories from compile(), or null for a bot whose source failed to compile.
  function createMatch(seed, makers) {
    var rng = makeRng(seed * 2654435761 + 17), c = RULES.size / 2, a0 = rng() * Math.PI * 2;
    var v = Math.sqrt(RULES.gm / RULES.startRadius), ships = [];
    for (var i = 0; i < 2; i++) {
      var a = a0 + i * Math.PI;
      var ship = {
        x: c + Math.cos(a) * RULES.startRadius, y: c + Math.sin(a) * RULES.startRadius,
        vx: -Math.sin(a) * v, vy: Math.cos(a) * v, angle: a + Math.PI / 2,
        hull: RULES.hull, fired: [], left: false, right: false, hitFlash: 0,
        maker: makers[i], math: Object.create(Math), error: null, cpuMs: 0, forfeit: null
      };
      // Each bot gets its own seeded Math.random, so a seed always replays the same match.
      Object.defineProperty(ship.math, 'random', { value: makeRng(seed * 7919 + i * 104729 + 3) });
      ships.push(ship);
    }
    return { seed: seed, tick: 0, ships: ships, bullets: [], over: false, winner: null, reason: '' };
  }

  function shotsLeft(ship, tick) {
    var n = 0;
    for (var i = 0; i < ship.fired.length; i++) if (ship.fired[i] > tick - RULES.shotWindow) n++;
    return RULES.maxShots - n;
  }

  // Everything bot i is told: the whole world, from its own point of view.
  function observe(st, i) {
    var me = st.ships[i], en = st.ships[1 - i], c = RULES.size / 2;
    function pub(s) { return { x: s.x, y: s.y, vx: s.vx, vy: s.vy, angle: s.angle, hull: s.hull, shots: shotsLeft(s, st.tick) }; }
    var self = pub(me), enemy = pub(en);
    enemy.dx = wrapDelta(en.x - me.x); enemy.dy = wrapDelta(en.y - me.y);
    enemy.dist = Math.sqrt(enemy.dx * enemy.dx + enemy.dy * enemy.dy);
    var pdx = c - me.x, pdy = c - me.y, rules = {};
    for (var k in RULES) rules[k] = RULES[k];
    return {
      tick: st.tick, rules: rules, self: self, enemy: enemy,
      planet: { x: c, y: c, radius: RULES.planetRadius, gm: RULES.gm, dx: pdx, dy: pdy, dist: Math.sqrt(pdx * pdx + pdy * pdy) },
      bullets: st.bullets.map(function (b) { return { x: b.x, y: b.y, vx: b.vx, vy: b.vy, mine: b.owner === i }; })
    };
  }

  function gravity(o) {
    var c = RULES.size / 2, dx = c - o.x, dy = c - o.y;
    var r = Math.max(Math.sqrt(dx * dx + dy * dy), RULES.planetRadius), g = RULES.gm / (r * r);
    o.vx += g * dx / r; o.vy += g * dy / r;
  }

  function finish(st, winner, reason) { st.over = true; st.winner = winner; st.reason = reason; }

  function stepMatch(st) {
    if (st.over) return;
    var R = RULES, c = R.size / 2, i, s, acts = [];

    // 1. Ask both bots. They see the same instant, so neither moves first.
    for (i = 0; i < 2; i++) {
      s = st.ships[i]; var act = null, t0 = now();
      try {
        if (!s.maker) throw new Error(s.error || 'The bot did not compile.');
        var fn = s.maker(s.math);
        if (typeof fn !== 'function') throw new Error('No function named tick was found.');
        act = fn(observe(st, i));
      } catch (e) {
        if (!s.error) s.error = 'Tick ' + st.tick + ': ' + String((e && e.message) || e);
        if (!s.maker) s.forfeit = 'bot error';
      }
      s.cpuMs += now() - t0;
      if (s.cpuMs > R.cpuMsPerMatch) s.forfeit = 'cpu limit';
      acts.push(act || {});
    }
    var f0 = st.ships[0].forfeit, f1 = st.ships[1].forfeit;
    if (f0 || f1) { finish(st, f0 && f1 ? null : (f0 ? 1 : 0), f0 || f1); return; }

    // 2. Move the ships.
    for (i = 0; i < 2; i++) {
      s = st.ships[i]; var a = acts[i];
      s.left = !!a.left; s.right = !!a.right;
      if (s.hitFlash > 0) s.hitFlash--;
      // Left thruster alone turns the ship clockwise on screen (angle grows); right alone, the other way.
      s.angle += R.turnRate * ((s.left ? 1 : 0) - (s.right ? 1 : 0));
      if (s.angle > Math.PI) s.angle -= 2 * Math.PI; else if (s.angle < -Math.PI) s.angle += 2 * Math.PI;
      var th = R.thrust * ((s.left ? 1 : 0) + (s.right ? 1 : 0));
      s.vx += Math.cos(s.angle) * th; s.vy += Math.sin(s.angle) * th;
      gravity(s);
      var sp = Math.sqrt(s.vx * s.vx + s.vy * s.vy);
      if (sp > R.maxSpeed) { s.vx *= R.maxSpeed / sp; s.vy *= R.maxSpeed / sp; }
      s.x += s.vx; s.y += s.vy;
      // Planet impact: damage grows with the speed into the surface, then the ship bounces.
      var dx = s.x - c, dy = s.y - c, d = Math.sqrt(dx * dx + dy * dy), minD = R.planetRadius + R.shipRadius;
      if (d < minD) {
        var nx = dx / (d || 1), ny = dy / (d || 1), vn = s.vx * nx + s.vy * ny;
        if (vn < 0) {
          if (-vn > R.impactFree) { s.hull -= (-vn - R.impactFree) * R.impactDamagePerSpeed; s.hitFlash = 6; }
          s.vx -= (1 + R.bounce) * vn * nx; s.vy -= (1 + R.bounce) * vn * ny;
          s.vx *= 0.9; s.vy *= 0.9;
        }
        s.x = c + nx * minD; s.y = c + ny * minD;
      }
      s.x = wrapPos(s.x); s.y = wrapPos(s.y);
      if (a.fire && shotsLeft(s, st.tick) > 0) {
        s.fired.push(st.tick);
        if (s.fired.length > R.maxShots) s.fired.shift();
        st.bullets.push({
          x: s.x + Math.cos(s.angle) * (R.shipRadius + 2), y: s.y + Math.sin(s.angle) * (R.shipRadius + 2),
          vx: s.vx + Math.cos(s.angle) * R.bulletSpeed, vy: s.vy + Math.sin(s.angle) * R.bulletSpeed,
          life: R.bulletLife, owner: i
        });
      }
    }

    // 3. Move the bullets, in two half-steps so they cannot skip over a ship.
    var keep = [];
    for (i = 0; i < st.bullets.length; i++) {
      var b = st.bullets[i], dead = false;
      gravity(b);
      for (var k = 0; k < 2 && !dead; k++) {
        b.x = wrapPos(b.x + b.vx / 2); b.y = wrapPos(b.y + b.vy / 2);
        var px = b.x - c, py = b.y - c;
        if (px * px + py * py < R.planetRadius * R.planetRadius) { dead = true; break; }
        var t = st.ships[1 - b.owner], ex = wrapDelta(t.x - b.x), ey = wrapDelta(t.y - b.y), rr = R.shipRadius + R.bulletRadius;
        if (ex * ex + ey * ey < rr * rr) { t.hull -= R.bulletDamage; t.hitFlash = 6; dead = true; }
      }
      if (!dead && --b.life > 0) keep.push(b);
    }
    st.bullets = keep;
    st.tick++;

    // 4. Decide.
    var da = st.ships[0].hull <= 0, db = st.ships[1].hull <= 0;
    if (da || db) finish(st, da && db ? null : (da ? 1 : 0), 'destroyed');
    else if (st.tick >= R.maxTicks) {
      var h0 = st.ships[0].hull, h1 = st.ships[1].hull;
      finish(st, h0 === h1 ? null : (h0 > h1 ? 0 : 1), 'time limit');
    }
  }

  // One tick of a recording, as flat numbers:
  //   [ax, ay, aAngle, aHull, aFlags, aShots, bx, by, bAngle, bHull, bFlags, bShots, then x, y, owner per bullet]
  // flags: 1 = left thruster, 2 = right thruster, 4 = just took damage.
  function frame(st) {
    var out = [], r1 = function (v) { return Math.round(v * 10) / 10; };
    for (var i = 0; i < 2; i++) {
      var s = st.ships[i];
      out.push(r1(s.x), r1(s.y), Math.round(s.angle * 1000) / 1000, r1(s.hull),
        (s.left ? 1 : 0) | (s.right ? 2 : 0) | (s.hitFlash > 0 ? 4 : 0), shotsLeft(s, st.tick));
    }
    for (var j = 0; j < st.bullets.length; j++) out.push(r1(st.bullets[j].x), r1(st.bullets[j].y), st.bullets[j].owner);
    return out;
  }

  // Plays one whole match between two bot source strings.
  // Returns { seed, winner: 0 | 1 | null, reason, ticks, hull: [a, b], errors: [a, b], cpuMs: [a, b], frames? }.
  // reason is 'destroyed', 'time limit', 'bot error' (source did not compile) or 'cpu limit'.
  function runMatch(seed, codes, opts) {
    var makers = [null, null], compileErrors = [null, null], i;
    for (i = 0; i < 2; i++) {
      try {
        if (typeof codes[i] !== 'string' || codes[i].length > RULES.maxCodeLength) throw new Error('Bot source must be text of at most ' + RULES.maxCodeLength + ' characters.');
        makers[i] = compile(codes[i]);
      } catch (e) { compileErrors[i] = String((e && e.message) || e); }
    }
    var st = createMatch(seed, makers), frames = opts && opts.record ? [] : null;
    for (i = 0; i < 2; i++) st.ships[i].error = compileErrors[i];
    if (frames) frames.push(frame(st));
    while (!st.over) { stepMatch(st); if (frames) frames.push(frame(st)); }
    var res = {
      seed: seed, winner: st.winner, reason: st.reason, ticks: st.tick,
      hull: [st.ships[0].hull, st.ships[1].hull],
      errors: [st.ships[0].error, st.ships[1].error],
      cpuMs: [Math.round(st.ships[0].cpuMs), Math.round(st.ships[1].cpuMs)]
    };
    if (frames) res.frames = frames;
    return res;
  }

  var Arena = { VERSION: VERSION, RULES: RULES, compile: compile, createMatch: createMatch, observe: observe, stepMatch: stepMatch, runMatch: runMatch };
  root.Arena = Arena;
  if (typeof module !== 'undefined' && module.exports) module.exports = Arena;
})(typeof globalThis !== 'undefined' ? globalThis : this);

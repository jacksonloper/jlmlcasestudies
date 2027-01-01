// The bots submitted to the Case Study 6 gravity well arena.
//
// GET  /api/arena-bots        -> {total, bots}: the current bot for every name (the newest
//                                submission under that name), newest first, with source code.
// GET  /api/arena-bots?all=1  -> {total, bots}: every submission ever made, newest first,
//                                without source code.
// GET  /api/arena-bots/:id    -> one submission, with source code.
// POST /api/arena-bots        {name, code} -> {id, name}. Needs an X-Browser-Id header: any
//                                random UUID the caller keeps reusing. It is the only thing
//                                rate limits are keyed on; no IP address is stored.
//
// The server only stores bots. It never runs them: matches are played in each visitor's
// browser, inside a sandbox, with case6/arena/engine.js.
import { getDatabase } from '@netlify/database';
import { cachedHeaders, purge } from '../lib/cdn-cache.mjs';

const MAX_NAME = 40;
// Keep in step with RULES.maxCodeLength in case6/arena/engine.js.
const MAX_CODE = 20000;
const CURRENT_LIMIT = 100;
const ALL_LIMIT = 1000;
const PER_BROWSER_PER_HOUR = 30;
const GLOBAL_PER_DAY = 1000;

// One tag covers every response: a new submission changes both lists, and single bots never change.
const TAG = 'arena-bots';
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const error = (status, message) => Response.json({ error: message }, { status });
const shape = (r) => ({ ...r, id: Number(r.id) });

// Records one submission for this caller if it is under both limits; otherwise returns the
// error response to send.
async function takeSubmit(req, sql) {
  const browser = req.headers.get('x-browser-id') || '';
  if (!UUID.test(browser)) return error(400, 'Send an X-Browser-Id header holding a random UUID, and reuse it for later submissions.');
  await sql`DELETE FROM arena_submits WHERE created_at < now() - interval '1 day'`;
  const [{ mine, all }] = await sql`
    SELECT
      count(*) FILTER (WHERE browser_id = ${browser}::uuid AND created_at > now() - interval '1 hour') AS mine,
      count(*) AS all
    FROM arena_submits`;
  if (Number(mine) >= PER_BROWSER_PER_HOUR) return error(429, `You can submit ${PER_BROWSER_PER_HOUR} bots per hour. Try again later.`);
  if (Number(all) >= GLOBAL_PER_DAY) return error(429, 'The arena has reached its daily submission limit. Try again tomorrow.');
  await sql`INSERT INTO arena_submits (browser_id) VALUES (${browser}::uuid)`;
  return null;
}

async function create(req, sql) {
  let body;
  try {
    body = await req.json();
  } catch {
    return error(400, 'Send JSON with "name" and "code".');
  }
  if (typeof body?.name !== 'string' || typeof body?.code !== 'string') return error(400, 'Both "name" and "code" are required, as text.');
  // Collapse whitespace and drop control characters.
  const name = body.name.replace(/\s+/g, ' ').replace(/\p{C}/gu, '').trim();
  const code = body.code;
  if (!name) return error(400, 'Give the bot a name.');
  if (name.length > MAX_NAME) return error(400, `Keep the name under ${MAX_NAME} characters.`);
  if (!code.trim()) return error(400, 'The bot has no code.');
  if (code.length > MAX_CODE) return error(400, `Keep the code under ${MAX_CODE} characters.`);
  if (!/\btick\b/.test(code)) return error(400, 'The code must define a function named tick.');

  const limited = await takeSubmit(req, sql);
  if (limited) return limited;

  const [row] = await sql`INSERT INTO arena_bots (name, code) VALUES (${name}, ${code}) RETURNING id, name, created_at`;
  await purge(TAG);
  return Response.json(shape(row), { status: 201 });
}

async function list(all, sql) {
  // One line per database query, so the logs show how often the cache misses.
  console.log(`db-query arena-bots ${all ? 'all' : 'current'}`);
  const [{ total }] = await sql`SELECT count(*)::int AS total FROM arena_bots`;
  const rows = all
    ? await sql`SELECT id, created_at, name, length(code) AS code_length FROM arena_bots ORDER BY id DESC LIMIT ${ALL_LIMIT}`
    : await sql`
        SELECT * FROM (
          SELECT DISTINCT ON (lower(name)) id, created_at, name, code
          FROM arena_bots ORDER BY lower(name), id DESC
        ) current
        ORDER BY id DESC LIMIT ${CURRENT_LIMIT}`;
  return Response.json({ total, bots: rows.map(shape) }, { headers: cachedHeaders(TAG) });
}

async function read(id, sql) {
  if (!/^\d{1,15}$/.test(id)) return error(404, 'No such bot.');
  console.log('db-query arena-bot');
  const rows = await sql`SELECT id, created_at, name, code FROM arena_bots WHERE id = ${Number(id)}`;
  if (!rows.length) return error(404, 'No such bot.');
  return Response.json(shape(rows[0]), { headers: cachedHeaders(TAG) });
}

export default async (req) => {
  const { sql } = getDatabase();
  const url = new URL(req.url);
  // Read the id from the path itself; context.params is not filled for every route shape.
  const id = url.pathname.replace(/^\/api\/arena-bots\/?/, '').replace(/\/$/, '');
  if (req.method === 'POST' && !id) return create(req, sql);
  if (req.method === 'GET' && !id) return list(url.searchParams.get('all') === '1', sql);
  if (req.method === 'GET') return read(id, sql);
  return error(405, 'Method not allowed.');
};

export const config = { path: ['/api/arena-bots', '/api/arena-bots/:id'] };

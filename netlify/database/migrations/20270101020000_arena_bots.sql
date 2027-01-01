-- Case Study 6 gravity well arena: every bot anyone has submitted.
-- A bot is a name and a piece of JavaScript source. Nothing is ever updated or deleted:
-- submitting again under the same name adds a new row, and the newest row for a name
-- (compared without regard to case) is that name's current bot.
CREATE TABLE arena_bots (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  created_at timestamptz NOT NULL DEFAULT now(),
  name text NOT NULL,
  code text NOT NULL
);

CREATE INDEX arena_bots_name_idx ON arena_bots (lower(name), id DESC);

-- One row per submission, keyed by a random ID the submitter's browser (or agent) makes up.
-- Used only for rate limiting. It has no link to arena_bots, and rows are deleted after a day.
CREATE TABLE arena_submits (
  browser_id uuid NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX arena_submits_browser_idx ON arena_submits (browser_id, created_at);
CREATE INDEX arena_submits_created_at_idx ON arena_submits (created_at);

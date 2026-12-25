PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS storage_version (name TEXT PRIMARY KEY, version INTEGER NOT NULL);
INSERT OR IGNORE INTO storage_version VALUES('ais-events',1);

-- Append-only journal. The monotonic cursor is a consumer offset, never an event identity.
CREATE TABLE IF NOT EXISTS events(
 cursor INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
 tenant TEXT NOT NULL, graph TEXT NOT NULL, test INTEGER NOT NULL, revision INTEGER NOT NULL,
 source TEXT NOT NULL, session TEXT NOT NULL, seq INTEGER NOT NULL, pts_ms INTEGER NOT NULL, utc_ms INTEGER NOT NULL,
 binding TEXT NOT NULL, code TEXT NOT NULL, kind TEXT NOT NULL, transition TEXT NOT NULL, subject TEXT NOT NULL,
 payload TEXT NOT NULL, evidence TEXT, clip TEXT, stored_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS scoped_cursor ON events(tenant,test,cursor);
CREATE INDEX IF NOT EXISTS events_scope ON events(tenant,test,graph,cursor);
CREATE INDEX IF NOT EXISTS events_source ON events(tenant,test,graph,source,session,pts_ms);
CREATE INDEX IF NOT EXISTS events_detail ON events(tenant,test,graph,kind,subject,cursor);
CREATE TABLE IF NOT EXISTS clips(
 token TEXT PRIMARY KEY, tenant TEXT NOT NULL, graph TEXT NOT NULL, test INTEGER NOT NULL,
 path TEXT NOT NULL, duration_ms INTEGER NOT NULL, stored_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trace(
 cursor INTEGER PRIMARY KEY AUTOINCREMENT,
 tenant TEXT NOT NULL, graph TEXT NOT NULL, test INTEGER NOT NULL CHECK(test=1),
 revision INTEGER NOT NULL, source TEXT NOT NULL, session TEXT NOT NULL,
 seq INTEGER NOT NULL, pts_ms INTEGER NOT NULL, frame TEXT NOT NULL, facts TEXT NOT NULL,
 UNIQUE(tenant,graph,test,source,session,revision,seq)
);
-- Test traces are for explicit time-limited replay sessions only.
CREATE INDEX IF NOT EXISTS trace_scope ON trace(tenant,test,graph,cursor);
CREATE TABLE IF NOT EXISTS review_jobs(
 id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES events(id), status TEXT NOT NULL,
 task TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, due_ms INTEGER NOT NULL,
 lock_id TEXT, result TEXT, error TEXT, updated_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS review_attempts(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,policy TEXT NOT NULL,claimed_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS review_rates ON review_attempts(tenant,test,policy,claimed_ms);
CREATE INDEX IF NOT EXISTS review_poll ON review_jobs(status,due_ms);
CREATE TABLE IF NOT EXISTS consumer_offsets(
 tenant TEXT NOT NULL, test INTEGER NOT NULL, graph TEXT NOT NULL, consumer TEXT NOT NULL,
 cursor INTEGER NOT NULL, updated_ms INTEGER NOT NULL,
 PRIMARY KEY(tenant,test,graph,consumer)
);
CREATE TABLE IF NOT EXISTS last_reading(
 tenant TEXT NOT NULL, test INTEGER NOT NULL, graph TEXT NOT NULL, point TEXT NOT NULL,
 last_event TEXT NOT NULL REFERENCES events(id), good_event TEXT REFERENCES events(id),
 utc_ms INTEGER NOT NULL, calibration TEXT NOT NULL,
 PRIMARY KEY(tenant,test,graph,point)
);

CREATE TABLE IF NOT EXISTS review_frames(
 event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
 pts_ms INTEGER NOT NULL, path TEXT NOT NULL, PRIMARY KEY(event_id,pts_ms)
);

-- A broken GOP or source loss can end a Smart Record session without a completion callback.
CREATE TABLE IF NOT EXISTS clip_failures(
 token TEXT PRIMARY KEY, tenant TEXT NOT NULL, graph TEXT NOT NULL, test INTEGER NOT NULL,
 reason TEXT NOT NULL, stored_ms INTEGER NOT NULL
);


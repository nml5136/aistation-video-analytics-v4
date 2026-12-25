-- One immutable version per tenant, test namespace and catalog kind.
CREATE TABLE IF NOT EXISTS rollouts(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,id TEXT NOT NULL,version INTEGER NOT NULL,
 state TEXT NOT NULL,body BLOB NOT NULL,updated_ms INTEGER NOT NULL,
 PRIMARY KEY (tenant,test,id)
);
CREATE TABLE IF NOT EXISTS correlation_cursors(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,digest TEXT NOT NULL,offset INTEGER NOT NULL,
 state BLOB NOT NULL,updated_ms INTEGER NOT NULL,
 PRIMARY KEY(tenant,test,digest)
);
CREATE TABLE IF NOT EXISTS correlated(
 cursor INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT NOT NULL UNIQUE,tenant TEXT NOT NULL,test INTEGER NOT NULL,
 digest TEXT NOT NULL,body BLOB NOT NULL,utc_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS correlated_scope ON correlated(tenant,test,cursor);
CREATE TABLE IF NOT EXISTS rollout_history(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,id TEXT NOT NULL,version INTEGER NOT NULL,
 state TEXT NOT NULL,message TEXT NOT NULL,updated_ms INTEGER NOT NULL,
 PRIMARY KEY (tenant,test,id,version)
);
CREATE TABLE IF NOT EXISTS assets (
 tenant TEXT NOT NULL, test INTEGER NOT NULL, kind TEXT NOT NULL, id TEXT NOT NULL, version TEXT NOT NULL,
 digest TEXT NOT NULL, definition BLOB NOT NULL, status TEXT NOT NULL, updated_ms INTEGER NOT NULL,
 PRIMARY KEY(tenant,test,kind,id,version), UNIQUE(tenant,test,digest)
);
CREATE TABLE IF NOT EXISTS asset_links (
 tenant TEXT NOT NULL, test INTEGER NOT NULL, owner TEXT NOT NULL, dependency TEXT NOT NULL,
 PRIMARY KEY(tenant,test,owner,dependency),
 FOREIGN KEY(tenant,test,owner) REFERENCES assets(tenant,test,digest),
 FOREIGN KEY(tenant,test,dependency) REFERENCES assets(tenant,test,digest)
);
CREATE INDEX IF NOT EXISTS asset_refs ON asset_links(tenant,test,dependency);
CREATE TABLE IF NOT EXISTS asset_history (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, test INTEGER NOT NULL, digest TEXT NOT NULL,
 old TEXT, new TEXT NOT NULL, reason TEXT NOT NULL, at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS asset_changes ON asset_history(tenant,test,digest,seq);
CREATE TABLE IF NOT EXISTS engine_bindings (
 tenant TEXT NOT NULL, test INTEGER NOT NULL, artifact TEXT NOT NULL, digest TEXT NOT NULL,
 PRIMARY KEY(tenant,test,artifact), FOREIGN KEY(tenant,test,digest) REFERENCES assets(tenant,test,digest)
);
CREATE INDEX IF NOT EXISTS asset_artifact ON engine_bindings(artifact);

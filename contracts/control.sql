PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS deployments(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,graph TEXT NOT NULL,revision INTEGER NOT NULL,
 digest TEXT NOT NULL, spec BLOB NOT NULL, plan BLOB NOT NULL, created_ms INTEGER NOT NULL,
 status TEXT NOT NULL, reason TEXT, PRIMARY KEY(tenant,test,graph,revision)
);
CREATE TABLE IF NOT EXISTS desired(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,graph TEXT NOT NULL,
 revision INTEGER NOT NULL, target TEXT NOT NULL, updated_ms INTEGER NOT NULL,
 PRIMARY KEY(tenant,test,graph)
);
CREATE TABLE IF NOT EXISTS point_versions(
 tenant TEXT NOT NULL,test INTEGER NOT NULL,graph TEXT NOT NULL,point TEXT NOT NULL,version TEXT NOT NULL,
 digest TEXT NOT NULL,PRIMARY KEY(tenant,test,graph,point,version)
);

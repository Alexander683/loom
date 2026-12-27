-- The access sets of each access mirror (docs/architecture/vector-index-methods.md,
-- "Access mirrors"): one row for each distinct access list among the mirror's documents,
-- named by the set id of its access keys (server/core/set_ids.py), which the mirror's
-- rows of loom.chunk_ivf carry in their `set_id` column. A reader's sets are those
-- whose `keys` hold one of the reader's candidate keys, so a mirror search reads its
-- copy rows by those key ranges, and the per-row access check decides what is served.
-- `rows` counts the copy rows of the set as the mirror's last sync turn found them; the
-- row of set 0 (no key) counts the rows no writer stamped. The keys are access keys:
-- `e:<address>` entries name people, so a user erasure writes each set that holds the
-- user's addresses again without them, and a namespace erasure deletes the mirror's rows.
-- Old builds never read or write the table.
CREATE TABLE IF NOT EXISTS loom.vector_access_sets
(
    `org` LowCardinality(String),
    `namespace` LowCardinality(String),
    `set_id` UInt64,
    `keys` Array(String),
    `rows` UInt64 DEFAULT 0,
    `version` UInt64 DEFAULT toUInt64(toUnixTimestamp64Nano(now64(9))),
    INDEX keys_bloom keys TYPE bloom_filter GRANULARITY 1
)
ENGINE = ReplacingMergeTree(version)
ORDER BY (org, namespace, set_id)
SETTINGS index_granularity = 256, non_replicated_deduplication_window = 1000;

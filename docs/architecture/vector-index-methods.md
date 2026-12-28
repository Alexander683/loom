# Vector index methods

A vector search method is chosen per vector class and scope: the class is the kind of
vectors (`documents`, `memory`, ...), the scope a part of one namespace's vectors of that
class. This page covers the classes, the methods each serves, the state rows that hold a
choice, the status `knowledge.vector_search_status` answers, and what
`knowledge.vector_search_set` checks, weighs and writes. The code is
`server/core/vectors/index/` (classes, methods and the budget) and
`server/knowledge/app/vector_search_option.py` (the two ops). How a graph is stored, built
and searched is in [ClickHouse](clickhouse.md#vector-storage); the operator's view is
[document vector search](../features/document-vector-search.md).

## Vector classes

Every vector column belongs to one vector class, the unit a vector search method is
chosen for, or is excluded with the reason no method applies to it
(`server/core/vectors/index/classes.py`; `tests/unit/test_vector_classes.py` fails on a
float-array column of `schemas/schema.sql` the map does not name, the state of an
aggregate function included):

| Class           | Columns                                                                                                                                                                        |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `documents`     | `chunks.embedding`, `chunk_ivf.embedding` (its coded copy)                                                                                                                     |
| `memory`        | `memory_embeddings.embedding` and `.memory_key_embedding`, `memory_chunks.embedding`, `memory_ivf.embedding` and `memory_chunk_ivf.embedding` (their coded copies)             |
| `code`          | `code_chunks.embedding` (and the table of each `LOOM_CODE_VECTOR_TABLES` label), `code_chunks_prefix.embedding`, `code_summaries.embedding`, `code_answers.question_embedding` |
| `conversations` | `conversation_embeddings.embedding`, `session_summaries.summary_embedding`                                                                                                     |
| `entities`      | `entity_vectors.entity_embedding`, `entity_summaries.summary_embedding`                                                                                                        |
| `tracker`       | `qa_item_embeddings.embedding`                                                                                                                                                 |
| `other`         | `categories.embedding`, `query_nodes.embedding`                                                                                                                                |

Excluded: the graph tables `chunk_vectors`, `memory_vectors` and each class's
`<class>_hnsw`, and their staging tables (copies of a class's column), `embedding_cache`
(provider embeddings kept by text, which no search ranks), `vector_centroids.centroid`
(the means of a clustered copy's vectors, read whole into the process to route a query),
`knowledge_catalog_index.embedding` (catalogue card lines, compared whole),
`events.embedding` (the request telemetry stream, whose rows record that a call ran; no
writer fills the column and no search ranks it), and lists of scores or confidences that
are not vectors (`search_trace_log.returned_scores`, `code_search_trace.returned_scores`,
`discussion_turns.turn_confidence`, `events.scores`).

## Methods

| Method        | Reads                                                                                   | Served for           |
| ------------- | --------------------------------------------------------------------------------------- | -------------------- |
| `exact`       | every vector at full precision                                                          | every class          |
| `codes_first` | the Quantized codes of every vector, then the best candidates at full precision         | every class          |
| `hnsw`        | candidates from a graph loaded in ClickHouse memory, ranked at full precision           | every class          |
| `ivf`         | the clusters of the coded copy nearest the query, codes first, ranked at full precision | documents and memory |

A request may also name `brute_force`, the class's scan: `codes_first`, or `exact` for a
class whose tables carry no codec. A set answers the method it resolved to in `applied`
(`field` `method`, `requested` `brute_force`, `served` the scan). `default` clears a
scope's override: its row then holds the word `default`, and the scope follows the class
default, a later change of it included. A method a class does not serve is refused
(`method_unavailable`), and so is `hnsw` on an agent's conversations scope: one build
fills every agent's partition of the namespace's graph, and none fills one agent's alone,
so the graph is set on the whole namespace and an agent's scope takes a scan.

Each class has a default method, the live platform setting
`LOOM_VECTOR_METHOD_DEFAULT_<CLASS>`: `hnsw` for documents and `codes_first` for every
other class, which reads a table whose column carries no codec (`code_chunks_prefix`,
`query_nodes`, or every table of an install without the codec) exactly. A setting admits
only the methods its class serves. No build begins for a scope whose row does not name
`hnsw` or `ivf`. A document search ranks a namespace with no `method` row by the documents
default, and `hnsw` or `ivf` there by the class's scan
([a search through the index](clickhouse.md#a-search-through-the-index)). A memory
search and a write's conflict check candidate read rank a scope with no memory `method`
row by the memory default, and `hnsw` or `ivf` there by the class's scan ([vector methods
of memory scopes](memory-architecture.md#vector-methods-of-memory-scopes)); an `exact` memory
default also turns the codes-first read of a memory search's main fact leg off. A search
of another class ranks a scope with no `method` row by its class's default, and `hnsw`
there by the class's scan ([the class graph tables](clickhouse.md#the-class-graph-tables)).
Only a platform admin changes a default (`/v1/admin/settings.set`); an org admin who asks
is refused with a 403 that names the setting as a platform setting, and so is one who
asks to change the memory budget, the org share or any other deployment setting.

## Scopes and their state rows

A scope is `''`, the whole namespace, for every class but memory, `agent:<agent>`, one
agent's conversations, for `conversations`, `mirror`, the namespace's mirrored sources,
for `documents` ([access mirrors](#access-mirrors)), and `derived`, the namespace's
derived shadow, for `documents`, `memory` and `conversations`
([derived shadows](#derived-shadows)). Memory's scopes are `private` and `shared`, the
two scopes of its rows, and `chunks`, the namespace's memory chunks, which follow them
([memory scopes](#memory-scopes)). The set refuses any other scope (`invalid_scope`),
and `chunks` and `mirror` (`scope_not_settable`). A class's
slots are rows of its own state table: `chunk_vector_state` for documents (under the
Postgres authority, its Postgres table), `memory_vector_state` for memory, and
`<class>_vector_state` for each of the other classes
([the class graph tables](clickhouse.md#the-class-graph-tables)). The namespace-wide
scope of a class keeps the bare names the builds write (`method`, `build`, `reset`,
`purge`, `purge_due`, `size`). Memory keeps bare `method`, `reset`, `purge` and
`purge_due` rows, which each scope reads as [memory scopes](#memory-scopes) says; a bare
memory `build` row is one a build below migration 464 wrote, or the namespace's `ivf`
build's own, which clusters both scopes. Every other scope is `<kind>/<class>/<scope>`,
and a kind a class holds once is `<kind>/<class>`, such as the org's `upgrade/documents`
and `discovery/documents` rows under the namespace `''` ([the upgrade](#the-upgrade),
[graphs of the class default](#graphs-of-the-class-default)). A scope can hold `/` (a
branch name), so a name is looked up whole; the status, which lists a namespace's
scopes, cuts one only after its kind and class, which hold none. The `vector_class`
column (default `documents`) lets a read filter one class.

A code namespace indexes one branch of a repository, so its whole-namespace scope is that
branch's. Both ops take the branch as their `namespace`, spelled
`<repository>@<branch>` as a code op takes it
(`server/transport/namespace_resolve.py`, `BRANCH_NAMED_OPS`), and the status labels the
scope with that name (`label`), which the CLI prints in place of `whole namespace`.

`methods.method_for` resolves a scope's method from those rows: a scope with no row of
its own takes the namespace-wide row, a stored `default` is the class default with no
such fallback, a stored `brute_force` is the class's scan, and a method this release
does not serve for the class, or a word it does not know, is served as the scan. A
`method` row whose detail is `{"source": "upgrade"}` is the upgrade's, and its scope's
source is `upgrade`; every other writer's detail is `{}`, an override. `hnsw` serves
once its `build` row is `ready` (for memory's `private` and `shared` scopes, the scope's
own `build/memory/<scope>` row; for a conversation's agent scopes, the namespace-wide
`build` row: one build fills every agent's partition). A documents whole-namespace scope
whose `hnsw` is the class default has a build only once its graph is asked for
([graphs of the class default](#graphs-of-the-class-default)); until then the scan
serves, in phase `below_minimum` (reason `below_min_size`), or `queued` (reason
`backfill_pending` or `over_budget`) while the org's `discovery/documents` row lists it.
A code store gets no such graph, which the discovery leaves out whatever its size, and
reads `default_not_built`, which no search names; an access mirror reads its one method,
`codes_first`, `ready` ([access mirrors](#access-mirrors)), and a derived shadow its
scope `derived`, a scan ([derived shadows](#derived-shadows)).
An agent scope whose `hnsw` is the class default reads the namespace-wide graph once the
namespace-wide `method` row says `hnsw`, whose one build fills its partition, and any
other scope whose `hnsw` is the class default, a memory scope's and the memory `chunks`
scope's among them, is scanned with reason `default_not_built`. A documents
scope serves `ivf` as one cluster until its `generation` row names a generation. A
memory scope serves `ivf` only once its `build` row (the namespace-wide one for
`private` and `shared`, `build/memory/chunks` for the memory chunks) is the `ivf`
build's own, `ready` under the namespace's current reset (`domain.clustered_reset`), and
the scan until then: memory's coded copies hold the rows of `ivf` scopes alone, which
that build fills ([the memory coded copies](clickhouse.md#the-memory-coded-copies)). It
then reads the generation of that row's scope, as one cluster with none. An unreadable
state serves the scan. A move of the documents whole-namespace scope to `exact`,
`codes_first` or `ivf` serves the method it moves from until the index build's check of
it passes ([below](#moves-to-a-scan-or-to-clusters)). A writer of a slot of another
class or scope, or of a method other than `hnsw` and `brute_force`, waits until every
live process runs the migration that adds `vector_class` (`METHOD_SLOTS_MIGRATION`,
[rolling upgrades rule 480](rolling-upgrades.md#the-rules)).

### Memory scopes

Each of memory's `private` and `shared` scopes holds a `method` row of its own
(`method/memory/private`, `method/memory/shared`) and is a build unit of its own
(`MEMORY_INDEX.scopes`). Its index rows are its partitions of the graph table
`memory_vectors`, and its build fills, checks, moves in, turns off and drops them
alone, under its own `build/memory/<scope>` row. A scope builds and serves a graph when
its own `method` row says `hnsw`, or, with no row of its own, when the namespace-wide
memory `method` row does: a namespace-wide row written before stays the override of a
scope without one, for its search and for its build. No set writes the namespace-wide
memory rows, and no build reads the namespace-wide `build` row. A scope whose method is
not `hnsw` holds no graph, and its partitions are dropped while the other scope's graph
serves. Nor does a scope whose `hnsw` is the class default, with no row or a cleared
one: no build reads it, and the build turns off a graph its own `build` row still
names, as it turns off a document namespace's graph of the class default once no
longer asked for. A dry run prices a scope's graph by that scope's rows, and the budget weighs it
beside the graph the scope already holds; a set that builds the chunk graph again too
(below) adds the chunk graph's rows, and the chunk graph it replaces counts as its own
([setting a method](#setting-a-method)).

A scope builds again from an empty partition after the newer of its own
`reset/memory/<scope>` row, which a set of `hnsw` on it writes, and the namespace-wide
`reset`, which an audit, an erasure or a restore writes for both scopes. The
namespace's `purge` and `purge_due` rows apply to both scopes.

A build below migration 464 builds a namespace's graph whole, under the namespace-wide
`build` row, which a scope's build does not read. So 464 is the memory index's migration
and its staging gate (`SCOPE_BUILD_MIGRATION`): while a process below it is live, no
scope's build begins or moves on, and no scope is turned off or swept, since a scope's
build would take the older build's partitions for leftovers of its own and drop them;
every memory set waits for it too, a scan as a graph, since the older build would keep
serving the graph of a scope set to a scan ([rolling upgrades rule
929](rolling-upgrades.md#the-rules)). Meanwhile a write copies the rows of an `hnsw`
scope with no `build` row of its own into the graph the older build serves for it, by
the namespace-wide `build` row, and the budget counts that graph and that build. Once
none is live, each scope whose method is `hnsw` builds its own graph from an empty
partition, and its searches scan until that graph is ready. A scope does not take the
namespace-wide `build` row for its own: that row's walk cursor, counts and graph figures
cover both scopes' partitions, so it vouches for neither scope alone, and two scopes
reading it would count one graph twice in the budget. The build's hourly sweep deletes
that row, whose cursor is a copy of a source key.

The `chunks` scope is the namespace's memory chunks in `memory_chunks`. Its `configured`
is the first of `hnsw`, `ivf`, `codes_first` and `exact` that either memory scope is
configured with, and its `source` that scope's (`private`'s where both are). Its graph
is the memory chunk index's ([the memory chunk index](clickhouse.md#the-memory-chunk-index)),
which follows the two scopes (`IndexSpec.follows`): it is built while either scope's
method, its own row or with none the namespace-wide one, is `hnsw`, and built again
after the newer of the namespace-wide `reset` and its own `reset/memory/chunks`. A set
of `hnsw` on a scope writes that row beside the scope's reset when the set turns the
chunk method to `hnsw` from another, so the chunk graph holds none of the rows written
meanwhile, or when the chunk build failed (`Switch.followers`). A set that leaves the
chunk method `hnsw`, such as `hnsw` on the second scope or a retry of a scope's failed
build, leaves the chunk graph serving: it holds every chunk row. Its
`build/memory/chunks`, `reset/memory/chunks`, `purge/memory/chunks` and
`purge_due/memory/chunks` rows are its own. It serves `hnsw`
once that `build` row is `ready`, or while a build keeps the graph it replaces serving,
and its table's scan otherwise. Its `reason` is `follows_memory_scopes`, unless its
graph is configured and not serving yet, which names the build's (`not_built`,
`building`, `failed`), or its state could not be read (`state_unread`).

## The status

`knowledge.vector_search_status` (a namespace viewer) answers one block per class, in the
order of the table above, each with its `default`, `exact_tables` (the tables a
`codes_first` default reads exactly), the embedding model and width its search embeds
with, `vector_copy` (the documents class's coded copy, [the coded
copy](../features/document-vector-search.md#the-coded-copy)) and `scopes`. A class lists
its scopes only where the namespace holds its vectors (one `LIMIT 1` read per table, on
the `(org, namespace)` key prefix) or a `method` or `build` row of it; the whole-namespace
scope comes first, and memory lists `private`, `shared` and `chunks`, in that order, then
`derived` where the namespace's shadow holds memory rows. No class holds a request trace,
a table whose rows record only that a call ran, such as the latency readings on `events`:
how long a call took lists no scope (`tests/unit/test_vector_classes.py`). While the
existence read fails, every class lists its scopes. A call that names a class in
`vector_class` answers that class alone, with its scopes whatever the namespace holds.
Beside the classes it answers `can_change_defaults` (the caller is a platform admin) and,
for a namespace admin, `org_budget`: the loaded bytes of the org's graphs over its share
of the memory budget (`memory_share`, null with the budget at `0`). An `ivf` router is
not counted there, nor in the budget a change is weighed against.

A scope answers `configured` (its method, or the class default) and `source` (`default`,
`override` or `upgrade`), `serving` (what a search reads now) and `phase` (`ready`,
`queued`, `building`, `verifying`, `held`, `failed`, `backfilling`, `clustering`,
`warming` or `below_minimum`), with `progress` a whole percent where something is under
way. Where `serving` is not `configured`, `reason` is one word and `detail` one sentence,
which name methods in words (`compressed scan`, `HNSW`), never by id. Then its figures:
`recall`, `rows`, `indexed_rows`, `dead_share`, `parts`, `partitions`, `memory_bytes`
with `memory_counted_by`, `storage_bytes`, `budget_limit`, `built_at`, `verified_at`, and
for clusters `clusters`, `generation`, `fresh_rows`, `recentre_due` and the `ivf` block
(the cap on the clusters, probes, codes multiplier, strict recall, and the band of the
coded copy). `refused` holds, for an admin, the sentence each method would be refused
with now, and `warnings` the
facts worth reading in one sentence each.

A viewer's status keeps, on every scope, the method, phase, source, reason, detail,
progress, recall and warnings, and on documents' whole-namespace scope also its rows,
indexed rows, dead share, loaded and stored bytes and its clusters with their `ivf`
block, which the namespace's readers count already. Every other field is at its empty
value, the band of the coded copy included: a field added to the model is hidden from a
viewer until the redaction names it (`rules.VIEWER_FIELDS`). An agent scope reads as
`agent#1`, `agent#2`, ..., numbered in the order of a keyed hash of the agent id, so no
viewer reads an agent id or orders them. A caller whose admin check could not be
verified reads the viewer's status.

A namespace with a live access mirror lists the documents scope `mirror` last, read only
([access mirrors](#access-mirrors)): `configured` and `serving` `codes_first`, `source`
`default`, phase `ready`, reason `mirror_remedy` with its sentence, and for an admin its
live chunk rows and `refused` naming `hnsw` and `ivf`. A viewer reads it without its rows
or refusals, and no answer names the mirror itself.

A namespace whose derived shadow holds rows of documents, memory or conversations, or
that holds a `method` row of the class's scope `derived`, lists that scope: memory last,
the others after the whole namespace in the order of their scope ids. The existence read
takes the shadow's tables on the shadow's key prefix in the same statement as the
namespace's, each branch tagged with the namespace it read (`methods.classes_present`);
a call that names one class reads the shadow's tables of that class alone
(`methods.shadow_classes`). The scope reads its own method
([derived shadows](#derived-shadows)), and for an admin the shadow's vectors of the
class as `rows` and `refused` naming `hnsw` and `ivf`.
A viewer reads it without its rows or refusals, and no answer names the shadow itself.

## Setting a method

`knowledge.vector_search_set` (a namespace admin) takes `vector_class` (default
`documents`), `scope` (default `''`), `method` and `dry_run`. It refuses, in this order,
and writes nothing on a refusal:

| Status | `reason`                                | When                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------ | --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 422    | `invalid_scope`                         | the scope is not one of the class's, or it is `mirror` on a namespace with no live access mirror                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 422    | `mirror_remedy`                         | the scope is `mirror` and the method `hnsw` or `ivf`: mirrored sources take no graph or cluster index in this release                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 422    | `no_derived_scope`                      | the scope is `derived` and the class is not `documents`, `memory` or `conversations`, the classes a derived shadow holds rows of                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 422    | `label_predicate`                       | the scope is `derived` and the method `hnsw`: a graph cannot apply the per-reader label predicate a shadow's rows are read through                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 422    | `scope_not_settable`                    | the scope is memory's `chunks`, which follows the `private` and `shared` scopes, or `mirror` with any other method: it has no method to set                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 422    | `method_unavailable`                    | the class does not serve the method, or the set asks `hnsw` for an agent's conversations scope                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 409    | `not_eligible`                          | the row would name `hnsw` or `ivf` and the namespace cannot take it now: for both, the namespace is an access mirror or a code store, or the memory budget cannot be read; for `hnsw` also, a ClickHouse replica runs a release Loom does not or its release cannot be read                                                                                                                                                                                                                                                                                                                                                                                                      |
| 422    | `budget_exceeded`, `org_share_exceeded` | the change queues a graph or router whose loaded bytes pass the memory budget, or the org's share of it; one of no bytes passes a budget of `0` alone, where the sentence says indexes are switched off                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 503    | `rollout_incomplete`                    | a live process runs below the migration the slots need, or for a write that queues a graph, below its index's migration (for code, conversations, entities, tracker and other, the one that creates their tables), for memory `ivf`, below the one that creates its coded copies, for documents `ivf` on the scope `derived`, below the one from which every erasure drops a shadow's clusters (490), for memory `ivf` on the scope `derived`, below that one and the one from which every writer copies a shadow's memories and every erasure deletes their clusters (500), or for any write of a memory scope, below the one from which each scope builds apart (a write only) |

A budget sentence names the setting and the change's own need, never another org's
graphs. A dry run (`dry_run: true`) takes the same refusals and writes nothing; it
answers the status of the asked class alone and `dry_run`, what the change would cost:
the partitions and parts it adds and the parts the index table would then hold of
`vector_index_part_budget`, the loaded and stored bytes, the build, rebuild and cold-load
times, the dead-row rebuild cadence (the plane's rule: a graph is built again once a
share of its rows is dead, for documents also once a dead row is 7 days old, at the
scope's rate of rows written in the last 7 days), the search time of the nearest
benchmark row where one is published, the org's share of its allowance and, for a
platform admin alone, the deployment's share of the budget, the clusters of an `ivf`
build, and `warnings`, each with the setting that bounds it. A share past 80% of its
bound warns; a graph below `knowledge_vector_index_min_chunks` warns and is not refused.
A graph of a namespace whose chunks expire warns `index_rows_expire`: its rows expire
with their chunks, and a row still there twice `merge_with_ttl_timeout` past its expiry
starts a rebuild at the next hourly audit.

A memory graph's figures are those of the rows its scope's build copies: a value row
for each servable head of the scope, and a key row beside each whose key vector has the
build's width. A memory `ivf` build's dry run counts the same rows, which its copy
holds. So are a graph's of the classes code, conversations, entities, tracker and other:
each of the class's indexed base tables' live rows of the build's width in the
namespace, every agent's of a conversation
([the class graph tables](clickhouse.md#the-class-graph-tables)).

A write runs `methods.plan`, which reads the scope's rows now with sequential
consistency, so a row another replica wrote a moment ago is in them, then
`methods.switch`:

1. When the method changes, a failed build is asked again, or the row newly names `hnsw`
   or `ivf`, it writes the scope's `build` row `queued` with the method and what serves
   meanwhile. A build reads the `method` row as written, so this row comes first: no pass
   finds the new method beside a `ready` row an earlier build left, which vouches for
   none of the rows written while the method was another. A graph of a class's
   whole-namespace scope writes a `reset` before it: a pass that read the graph `ready`
   before the change may still write `ready` over the queued row, and that row then
   names an older reset, so the next pass builds again ([the
   stamp](clickhouse.md#vector-storage)). A move of that scope to `exact`, `codes_first`
   or `ivf` (`Switch.moves`) is stamped with its start and, away from a graph that
   serves, keeps the graph's figures (below).
2. When the stored value changes, or the row is the upgrade's, it writes the `method`
   row: the method, or `default`. Setting the method the upgrade's row holds makes it
   the admin's, with no build.

A memory scope's set writes that scope's rows alone: a queued `hnsw` writes its
`reset/memory/<scope>` row first, for the same reason as the documents scope's reset,
with the chunk graph's `reset/memory/chunks` in the same statement when the set builds
that graph again too, then its queued `build/memory/<scope>` row, and the set then
writes its `method` row ([memory scopes](#memory-scopes)). A scope with no `method`
row of its own whose build already reads `hnsw` through the namespace-wide row queues no build when it is set to
`hnsw`: the graph its build keeps vouches for those rows.

Setting the method a scope holds writes nothing and answers `changed: false`. The
process drops its cached state of the org once a write was attempted, a failed one
included, and the answer is the status after the call, read with sequential consistency.
A cleared override of another method on the documents whole-namespace scope whose class
default is `hnsw` (`methods.builds_default`) is a set of that graph, whatever the
namespace's size: it writes the `reset` and the `queued` row naming `hnsw`, is weighed
and refused as `hnsw` is, and also waits for every live process to run
`domain.DEFAULT_GRAPH_MIGRATION`, below which a process turns a graph with no `method`
override off. Over an `hnsw` override it queues nothing, and a graph that is ready keeps
serving, its build row already naming `hnsw`; it waits for that migration too
(`methods.Switch.asks_default_graph`). So does a set of another method over a graph of
the class default (`methods.Switch.default_graph_gated`): from its `method` row on,
searches and the build wait out only the beat below the index's migration for that
graph, or for the one a move keeps serving, which misses the chunks a process below the
gate wrote. A set of `default` over a namespace that already follows that default with
no graph asked for (`methods.UNASKED`) queues no build and is never refused: it writes
at most the `method` row, the build's discovery asks for the graph past the graph
minimum, below which a scan is as fast, and its dry run states the scan's costs with
the warning `default_not_built` (`methods.Switch.unbuilt_default`).
Any other cleared override is never refused and weighs nothing: no build reads the word
`default` as a graph or clusters. Where that class default is `hnsw` or `ivf`, such a
scope is read by a scan of its vectors and a graph it held is dropped, while its status
names the class default as `configured` with phase `queued`; its dry run states the
scan's costs with the warning `default_not_built`, and its status the reason of that
name and the scan as `serving`, with no `built_at`, `verified_at`, `recall`,
`generation` or `clusters` from a graph or clusters the state rows describe, which no
search reads. A memory or agent scope cleared to a class default `hnsw` while the
namespace-wide `method` row says `hnsw` reads the namespace's graph instead, whose one
build fills its partition: the clear queues nothing, and its dry run states that graph's
costs (`methods.Switch.namespace_graph`).

The graph of the documents whole-namespace scope lives in that scope's partitions of
`chunk_vectors`, which the index build drops when its graph is no longer asked for: the
method row turns to a scan, or a namespace with no override holds a build row that is
no graph's, the class default moves off `hnsw`, or a process below
`domain.DEFAULT_GRAPH_MIGRATION` is live (it writes the `build` row `off`).

## Moves to a scan or to clusters

A set of the documents whole-namespace scope to `exact`, `codes_first` or `ivf` from
another method that serves is a move (`domain.move_of`): its `queued` `build` row names
the target under `method` and what serves meanwhile under `serving`. A move away from a
graph that serves keeps the graph's figures, its warm replicas and when it was last
verified in that row (`domain.kept_graph`), but only for a graph of the namespace's
current reset that a pass vouched for in the last ten minutes, with no erasure's drop to
come; otherwise the scan serves meanwhile. `method_for` serves `serving` while the row is `queued`,
`verifying` or `failed` (reason `moving`, or `failed`), a graph only while the row keeps
its figures, and the target once it is `ready`. Every other class and scope moves at
once. Of the other scopes' `build` rows only a memory scope's is read by a build, the
memory index build's, which checks no move: it turns a scope whose method asks for no
graph `off`, whatever that row names (`methods.moves_checked`).

The document index worker checks the move each pass, before the `ivf` builds
(`server/knowledge/app/vector_method_move.py`). The check reads the row again, checks
nothing while an erasure's drop is to come or once the `method` row configures another
method, and measures recall@10 against the exact neighbours of a sample of the coded
copy, as the `ivf` build's check samples them, through the read the target's searches
take: `exact` is 1; `codes_first` reads the copy page a search reads at the default
page of ten (`vector_index_read.copy_page`: 20 candidates, codes first at the
deployment's multiplier); `ivf` under a `method` row that names it reads 160 candidates
through the clusters of the generation the `generation` row names, at that generation's
probes and multiplier, or with none the whole copy as one cluster, as the `ivf` build's
check does. A cleared override whose class default is `ivf` routes by no cluster: its
searches take the class's scan, so its check reads that scan's copy page, as for
`codes_first`, or at full precision where the scan is `exact`. At the floor
(`RECALL_FLOOR_METHOD`) it
writes the row `ready` with the target serving and audits `vector_index.method_serving`;
below it, `failed` with `recall_check_failed`, counted under the coded copy's table and
audited `vector_index.build_failed`. The budget is checked between two exact scans and
between two reads of the sample: a check it cut is written `verifying` with its sample,
the exact neighbours and the reads so far, and goes on from them in the next pass. The
check reads the row again before it writes, and writes nothing over a row that is no
longer the move it checked (another target, a later start, or another method serving),
so a set made while it read the copy stands.

While a move keeps a graph serving, the writers keep writing its rows
(`domain.indexed_namespaces`), the budget counts it (`budget.loads_graph`), and the
graph's turn vouches for it as for a build (`build.advance`) until an audit period after
the move began; a graph of another reset, model or width, a process below the migration
live since the move began or since a pass last vouched for the graph (the stamp the row
kept, which may predate the move), or every index turned off stops it serving at once. Once a
move is `ready` the index build drops the namespace's partitions of `chunk_vectors` and
writes the row `off` once every writer and search has read it (`build.end_move`); an
`ivf` build begins only from no `build` row, `off` or its own. A failed move's
partitions are dropped once its graph stopped serving, and its row stays `failed`,
stamped `dropped_at`. No `ivf` namespace then holds index rows, and an erasure's reset
after a write that raced it drops the namespace's partitions at once
(`domain.drop_to_come` is false for `ivf` once a move's partitions are dropped).

While a move away from `ivf` keeps the clusters serving, until its check passes or, once
it failed, until the next set, the writers keep filing rows into them
(`ivf_routers.serving_value`) and the clusters' upkeep keeps re-centring, counting and
splitting them (`vector_ivf_maintenance.settled`); no `ivf` build owns the namespace.

A graph turn that read the state before a set may still write its row over the move's,
up to a pass's budget later, and a set may write the move's row and fail before its
`method` row. Each pass therefore reads a documents namespace whose `method` row
configures `exact`, `codes_first` or `ivf` and whose `build` row names another method
under `method` (a graph's row names `hnsw`) as a lost move, and queues the move again from
the `method` row, with the scan serving until its check passes (`build.lost_move`,
`build.requeue_move`): no pass vouches for a graph the lost row names, and the writers
may have stopped copying rows into it. A `queued` row younger than the state cache period
and a write's time limit is left to the set whose `method` row may still be coming, and a
`brute_force` row, which no set writes, is a method turned off. Until the next pass the
target serves unchecked. The hourly sweep drops the index partitions of every namespace
whose `build` row is an `ivf` build's own and older than that period, among those that
hold rows, which the sweep's one read of the index table's namespaces finds beside the
ones with no `method` row (`build.sweep`): a build that
checks no move takes a queued move to `ivf` for its own build and leaves the graph's
rows behind ([rolling upgrades](rolling-upgrades.md), rule 912).

## Access mirrors

An access mirror (`acl-<24 hex>`) holds a namespace's mirrored sources' documents, each
with its access list, and a search admits a copy only where the reader's identity passes
that list (the per-row access check). Its one method is the compressed scan with that
check: a graph or clusters would rank rows no reader may see and leave a reader's own
rows out of its candidates. `methods.method_from` gives a mirror `codes_first`, its
default, without reading a slot, and the set refuses every method on it. A call addresses
the mirror as the documents scope `mirror` of the namespace that owns it; one that names
the mirror itself is refused by the transport like any reserved name.

An access set is one distinct access list among a mirror's documents, named by the set id
of its access keys (`server/core/set_ids.py`). Each copy row of a mirror carries its
document's set in `chunk_ivf.set_id`, the sort-key column after the model, and
`loom.vector_access_sets` holds each set's keys and copy rows
(`server/core/vectors/index/access_sets.py`). A semantic leg of a mirror search with no
filter reads, codes first, the key ranges of the sets whose keys meet the reader's
candidate keys, with set 0 (the rows no writer stamped), in rounds of more candidates up
to `vector_index_candidate_ceiling`, and hands each row to the per-row check. The ranges
only prune: the check decides what is served. Past 1,024 sets, past
`vector_access_set_fallback_share` of the mirror's granules, for a mirror with no set
row, and for any other leg, the search reads the whole mirror with the per-row check;
a leg whose ranges filled the ceiling reads the whole mirror after them, without the
rows it read.

A chunk write in a mirror adds its set's row before its copy rows. A stored list that
changed while its text did not keeps its chunks, so its copy rows move to the new set:
written there, then deleted from the old one. Each sync turn of the mirror moves up to 1,000
copy rows whose set is not their document's (a lost move, a row an earlier build left in
set 0), counts each set's rows again and deletes the sets no copy row holds once their
newest row is an hour old; a write re-adds a set it uses whose row is older than half
that. Under the Postgres authority a writer still stamps each copy row's set id, a hash of
keys, and writes no set row: the search reads the whole mirror, and neither the move nor
the upkeep runs. A user erasure writes each set that holds the user's address key again
without it and deletes every version that still holds it; a namespace erasure deletes its
sets.

## Derived shadows

A namespace's derived shadow (`<namespace>~derived`) holds the rows written from reads of
other namespaces, and a reader is served each row only where its label set admits the
reader ([labels](labels.md#storing-a-labelled-write)). Documents, memory and
conversations write to it, so each of those classes has the scope `derived` of the
target namespace; `classes.SHADOWED_CLASSES` names them from the label tables, and a set
of the scope on any other class is refused with `no_derived_scope`. A call addresses the
shadow through its target, never by its reserved name, and the scope's slots are the
target's (`method/<class>/derived`): `methods.method_from` reads a shadow's method there
(`methods.state_address`), so no slot is written under a shadow's name.

The scope takes a scan, and on documents and memory clusters trained within its label
sets ([the shadow's clusters](#the-shadows-clusters),
[the shadow's memory clusters](#the-shadows-memory-clusters)). A graph ranks a namespace's rows of
every reader and would leave out rows the label predicate admits or propose rows it
refuses, so `hnsw` is refused with `label_predicate`. Conversations serve no `ivf`, so
it is refused there with `method_unavailable`. A scope with no `method` row reads the
scan of the table a search reads its rows from (`methods.shadow_scan`): `codes_first`
for conversations, whose column carries codes, and for documents the scan of the coded
copy, `codes_first` where it is coded. It reads its scan whatever the class default and
the namespace-wide row, which can name a graph; a stored graph a newer build may write
serves that scan (`method_not_served`). A set of a scan queues no build
(`methods.Switch.builds`): the scan serves at once. A set of `ivf` queues the build of
the target's `build/documents/derived` or `build/memory/derived` row, and waits for every
live process to run migration 490 (`vector_copy.SHADOW_CLUSTERS_MIGRATION`), and on
memory 500 too (`vector_copy.MEMORY_SHADOW_MIGRATION`).

A memory search ranks a shadow's memories in the fact statement that ranks the
namespace's own. On a scan it reads the statement's scan, which reads the codes first
unless the memory default is `exact`, whatever a scope's row says, as it reads a memory
scope set to a scan
([vector methods of memory scopes](memory-architecture.md#vector-methods-of-memory-scopes)),
and with no row its status reads that scan. With `ivf` ready, the shadow's coded copy
proposes keys beside the namespace's own graph or clusters
([the shadow's memory clusters](#the-shadows-memory-clusters)).

A search reads the shadow by its own method, whatever the target's, at full precision
where the shadow's method is `exact` or the request asks for brute force, and codes
first otherwise. A document search reads a readable shadow beside whatever reads its
target, from the coded copy once the shadow's copy is filled, else by a scan of its
chunks, which keep their vectors ([the shadow's copy](#the-shadows-copy)). A
conversation search reads the shadow's turns in its target's statement, which reads at
full precision where either method is `exact` (`class_index.nearest`).

### The shadow's copy

Once every live process runs migration 479 (`vector_copy.SHADOW_COPY_MIGRATION`, a gate
with no statement; `chunk_writes.shadow_copied`), every chunk write copies a shadow's
chunks into `loom.chunk_ivf` as any other's, each copy row in its chunk's label set
(`chunk_ivf.set_id`, `vi.copy_set_id`): a mirror's row takes its document's access set,
a shadow's its label set, any other set 0. So the label sets a reader holds in a shadow
are key ranges of the copy. A search of a filled shadow ranks its copy rows within the
ranges of set 0 and of each label set the reader holds there
(`access_sets.shadow_ranges`), beside the label condition the copy rows carry, which
decides. Past 1,024 sets, and for a shadow whose sets the loader could not read whole,
it reads the shadow's copy rows whole under that condition, and it reads no shadow whose
sets the reader holds none of. The namespaces' own reads of the copy name no shadow
(`label_scope.without_shadows`), so each chunk is ranked once.

A build before the migration writes a shadow's chunks with no copy row and ranks a
shadow's copy rows beside its chunks, so no writer copies a shadow's chunks while such a
process is live, and the copy holds every chunk of a shadow only once a fill has copied
what it lacks (`shadow_copy.fill`). Its chunks keep their vectors, so a copy out of a
shadow, such as a declassified document's move to its target, takes each vector from its
chunk (`vector_copy.own_vectors_sql`). A write to a shadow while the processes' versions
cannot be read stores nothing and answers a retryable 503, since a chunk it wrote with
no copy row would be missing from a filled copy. The fill runs after the daily copy
count, for each counted shadow of an org that takes work, once no process below the
migration has beaten within the lag: its live window, the fleet read's cache, and a
write's deadline and insert limit, the longest a writer that read the fleet then takes
to commit its chunks (`shadow_copy.lag_ms`). It copies the rows the shadow's chunks
lack, `FILL_ROWS` chunk rows a statement along their key, then re-stamps: the shadow's
copy rows that no writer stamped (set 0, such as those the copy back-fill of a build
before derived shadows wrote) move into their label set, `RESTAMP_BATCH` keys a turn,
inserted again in it and then deleted from set 0 by literal key, applied on every
replica before the next read. A copy row either writes of a chunk deleted while it ran,
or of one an erasure stamped, is deleted after it. The fill runs under the query tag
`vector.shadow.fill`, the re-stamp under `vector.shadow.restamp`. Then the target's
`copy/documents/derived` row says `ready` for the serving model
(`methods.SHADOW_COPY_SLOT`). Each statement records its start on that row first
(`vi.FILL_STARTED_AT`), with the place the walk goes on from, which an erasure waits out
before it deletes copy rows, as it waits out the copy back-fill; a walk from the start
also records that start (`vi.STARTED_AT`). A pass begins no statement past the index
worker's pass budget less the clusters' upkeep's end, or past `FILL_LEAST_SECONDS` from
the fill's own start where that is later, and stops at the worker's stop. The same
shadows are filled again after `COUNT_RETRY_SECONDS`, each from its place, with no
count. A shadow whose walk began less than that lag after the newest beat of a process
below the migration, or before it, may lack a chunk written with no copy row
(`shadow_copy.stale`): a search scans its chunks, and the next fill walks it again from
the start, whose first statement writes its row unfilled with the new walk's start. A
search reads a shadow through its copy where that row says `ready` for its model and is
not stale, read with the beats first and kept `vi.STATE_CACHE_SECONDS`, and scans its
chunks otherwise. An embedding rebuild's publication marks every shadow unfilled
(`shadow_copy.unmark`), since the copy it publishes holds no shadow's rows
([rolling upgrades](rolling-upgrades.md), rule 933), and stamps its time on the row
(`shadow_copy.UNMARKED_AT`), which every later write keeps. A walk that began before
that stamp, such as one a pass under way goes on with, copied the rows behind its place
into the copy the publication replaced: its row is stale, so no search reads it, and the
next fill walks it again from the start.

### The shadow's clusters

A documents shadow whose scope `derived` is set to `ivf` is clustered within its label
sets (`server/knowledge/app/shadow_clusters.py`, `domain/shadow_clusters.py`). A label
set of the shadow's copy that holds the scan threshold of rows
(`vector_method_threshold_documents`) takes clusters of its own, as many as
`vector_ivf_target_cluster_rows` gives its rows, trained on a sample of its own rows;
set 0 and every smaller set take none, and a read takes them whole. A set's dry run
plans the same clusters over the copy's rows of each label set, and prices their router.
The sets' clusters are one generation of the target's centroids of the scope `derived`
(`vector_centroids`), each set's a run of ids above every cluster id the copy holds, in
set order, and a row moves only into a cluster of its own set's run, so no cluster holds
two sets' rows. The build's row is the target's `build/documents/derived`, the
generation a search routes by is named in its `generation/documents/derived` row with
each set's run (`sets`), the probes and each set's fresh tier at the serve, and the
clusters a delete outside the lease took rows from are recorded on its
`recentre/documents/derived` row: no state row is written under the shadow's name. The
build row keeps each set's fresh tier too, counted again at every hourly look, and a
search clamps its probes and the status reports `fresh_rows` by that count while the row
is of the serving generation.

The build runs in the index worker's pass, after the shadows' copy fill and before the
clustered copies' upkeep, once the shadow's copy is filled for the serving model. It
takes a slot of `vector_index_builds_in_flight` and
`vector_index_builds_in_flight_per_org` as a namespace's build does, and every index's
pass counts it there while it trains, moves rows or checks them
(`IndexSpec.side_builds`); with the slots taken it waits `queued`, oldest first, and a
generation the shadow serves goes on serving. It trains each set under the shadow's
clusters lease, moves each clustered set's rows into its nearest cluster of the set's
run as the documents build moves a namespace's, reading each clustered set as a key
range of its own and no row of a set read whole, moves each centroid to the mean of the
rows its id holds, and checks recall@10 of the routed read of a sample of each set's
rows (`vi.RECALL_SAMPLE_VECTORS` over the sets, at least one each, of the largest sets
when there are more) against the exact neighbours among the rows the label predicate
gives a reader of that set alone: set 0 and the set. The sampled keys and the exact
neighbours scanned so far are kept in the build row, so a check the pass's budget cuts
goes on from them in the next pass. Below the floor (`vi.RECALL_FLOOR_METHOD`) the
probes double while they widen the read of some set, short of the clamp, and only the
samples of those sets are read again; it fails once they widen none, or once it has
waited an hour for ClickHouse to apply the deletes of its rewrite, counted for
`LoomVectorBuildFailed` under the copy, and begins again a day later. The admin status
of the scope shows its clusters, probes, recall and the reason a build failed, or, with
no set to cluster, that each label set is read whole until it holds the scan threshold
(`one_cluster`). Rows move only while the `generation` row names no generation and has
named none for the search hold (`build.unread_after_ms`), so a read that routes by the
clusters served before misses no moved row; a ready shadow begins again once a set not
clustered reaches the threshold or a clustered set's fresh tier outgrows its clusters,
from the hourly look. A rebuild that leaves no set to cluster is ready as one cluster,
and every generation the shadow served is deleted once no read routes by it. A writer
puts a shadow's rows in the fresh tier (`cid` 0), which every routed read of a set
reads.

A search of a filled shadow whose method is `ivf` and whose row names a generation reads
set 0 whole and each clustered set the reader holds within the set's fresh tier, its
emptied clusters and the clusters nearest the query, clamped at the scan threshold
(`shadow_clusters.routed`), beside the label condition, which decides; a set the reader
does not hold is read in no range. Brute force, a filter, an unread state or centroids,
and a shadow with no generation read the sets whole. An erasure that reaches the
shadow's copy rows, a user erasure that finds the shadow serving or building where the
user wrote a document, a recorded delete an erasure finds, and
`loom erasure-re-verify --resume` of a shadow that holds a row the saga left drop the
shadow's clusters under its lease before its rows go
(`vector_ivf_maintenance.drop_shadow_clusters`). The build stamps its start on the build
row (`fill_started_at`) before each batch that moves copy rows and each write of
centroids, under the same lease, so no stamp is newer than the erasure's take of it: the
erasure first waits out the fill limit since the newest stamp, by which a statement that
a pass stopped or cut off left in flight has ended. Then the `generation` row names none
and every centroid of the scope is deleted, and the build trains again. A recorded
delete otherwise moves each centroid to the mean of the rows its id holds, as a new
generation with the same ids. A target whose shadow's method is set off `ivf` has its
generation named in no row and, once no read routes by it, every row of the shadow a
cluster id holds, of any model, moved back into the fresh tier; once ClickHouse applied
the deletes of their former rows, its centroids are deleted and its build row emptied,
and no row of the shadow is left under a cluster id. Nothing of it runs while a process
below migration 490 is live ([rolling upgrades](rolling-upgrades.md), the rule of
migration 490).

### The shadow's memory clusters

A memory shadow whose scope `derived` is set to `ivf` is clustered within its label sets
over its own rows of `loom.memory_ivf` (`server/memory/app/shadow_clusters.py`, with
`server/knowledge/domain/shadow_clusters.py` of the documents shadows). While the target's
`method/memory/derived` row says `ivf`, every fact write copies a shadow's memories into
the copy as a namespace's, a value row and a key row of each servable version, each in
its memory's label set (`memory_ivf.set_id`, `vi.copy_set_id`); every other namespace's
rows are in set 0. A shadow's chunks take no copy row: the chunk leg scans a readable
shadow's chunks. A set's dry run plans the clusters over the rows each label set gives
the copy, before its build copies them.

The build is a unit of its own under the target (`IndexSpec.shadow_unit`), so no state
row is written under the shadow's name: its row is the target's `build/memory/derived`,
it reads the target's `reset` row, the generation a search routes by is named in the
target's `generation/memory/derived` row with each set's run, the probes, the codes
multiplier and each set's fresh tier, and the centroids are the target's of the scope
`derived`. While the target's derived method is `ivf`, a writer that deletes a shadow's
memories requests its purge on the target's `purge/memory/derived` row, or for a
windowed request on its `purge_due/memory/derived` row, which the build answers once the
window closes: it empties the `generation` row, deletes the scope's centroids and begins
the build again. It runs in the memory plane's pass after the
namespaces' `ivf` turns, once every writer reads the `method` row
(`build.whole_after_ms`), in a slot of `vector_index_builds_in_flight` and
`vector_index_builds_in_flight_per_org` that every index's pass counts while it is under
way (`IndexSpec.side_builds`), and runs the memory build's phases
(`server/memory/app/vector_ivf_build.py`): `fill` copies the heads the copy lacks and
deletes every dead row; `train` fits each set of the scan threshold's rows
(`vector_method_threshold_memory`) on a sample of its own rows, once the `generation` row
has named none for the search hold, the sets' runs of ids one generation in set order;
`rewrite` moves each clustered set's rows into a cluster of its own run, reading each set
as a key range of its own; `verify` measures recall@10 of the clustered read of a sample
of each set's rows against the exact neighbours among the rows the label predicate gives
a reader of that set alone, set 0 and the set, doubling the codes multiplier to its cap,
then the probes while they widen some set's read short of the clamp, reading again only
the samples of the sets they widen. The sample and the
exact neighbours read so far are kept in the build row, so a check the pass's budget cuts
goes on in the next pass. Below the floor the build fails, counted for
`LoomVectorBuildFailed` under the copy, and begins again a day later. A shadow with no
set to cluster is ready as one cluster, each label set read whole. A ready build looks
again hourly: it copies the heads a write left out, deletes the dead rows past their
share, and begins again once a set not clustered reaches the threshold, a clustered set's
fresh tier outgrows its clusters or the store lost the serving generation. A target whose
derived method moves off `ivf` names no generation, then, once no write and no read takes
the row it replaced, has the shadow's copy rows and every centroid of the scope deleted
and its build row emptied. The admin status of the scope shows its clusters, probes,
recall and fresh tier, the reason a build failed or waits, and, with no set to cluster,
that each label set is read whole (`one_cluster`).

A memory search reads a readable shadow's clusters beside its namespace's own graph or
clusters: where the request's scope is served by its graph or its copy and the shadow
serves its clusters, its build `ready` under the target's current reset, the shadow's
copy rows of the scope propose keys beside the namespace's. They are read within set 0
and the label sets the reader holds there (`access_sets.shadow_ranges`), each clustered
set within its fresh tier, its emptied clusters and the clusters nearest the query
(`shadow_clusters.routed`), codes first at the multiplier its check settled on, and the
fact statement ranks every key's rows of both namespaces under its label condition,
which decides. The shadow's counts and read start once the namespace's plan waits on a
statement, so they add no round trip, and stop when that plan turns to the scan: a plan
that scans on the state the process holds sends none of them. Each side's filter share
is its own: the namespace's counts read its own heads, and the shadow's read asks for
the candidates the share of its readable heads the request's filters keep calls for,
below `vector_filter_postfilter_min_share` the scan.
Otherwise the statement's scan serves (`filtered`): beside a namespace scanned, a shadow
on a scan or building, a reader whose label sets of the shadow the loader could not
read whole or who holds more than 1,024 of them, or a process below migration 500. A
copy row carries no label column, so the copy cannot read such a reader's sets alone,
and a read of every set would rank the nearest rows of sets the reader may not read. A
failed read of the shadow is answered by the scan (`failed`). An erasure that reaches a
shadow's memories resets its target, waits out the target's builds, the shadow's among
them, and deletes the copy rows of the target and its shadow with every memory centroid
of the target and the target's `build/memory/derived` row, whose fill cursor and recall
reference hold keys of the shadow's memories. A turn of the build writes those keys back
only once it read that the target's reset is still its build's, and a stamp of its start
writes neither, so a turn the erasure outlived does not write them into the deleted row.
The fill writes its cursor after each stamp of a batch it copies, so a pass that ends
early goes on from the last batch it copied.
Nothing of it runs, and no set of `ivf` on the scope is accepted, while a process below
migration 500 is live ([rolling upgrades](rolling-upgrades.md), rule 1002).

## The upgrade

A document namespace with no `method` row follows the class default, `hnsw`, while one
that held chunks before the staging tables' migration
(`DOCUMENT_INDEX.staging_migration`) was searched by a scan. Each pass of the index
worker first runs `vector_index_upgrade`, which waits until every live process runs that
migration (`machines.fleet_at`) and the migration ledger holds its row. The cutoff is the
ledger's first `applied_at` of the file. For each org that holds a chunk and no
`upgrade/documents` row, and takes work, it reads the namespaces with a chunk written
before the cutoff, mirrors, code stores and derived shadows left out, and writes each one
that holds no `method` row a `codes_first` row with the detail `{"source": "upgrade"}`
(`state.write_unset_methods`: the statement reads the held rows itself, with sequential
consistency, so a set that landed first is kept). It queues no build: the index build
turns the namespace off once, as for any scan, with its index partitions dropped and an
`off` build row. Last it writes the org's
`upgrade/documents` row with `kept`, the namespaces kept, and `past_min`, those of them
holding at least `knowledge_vector_index_min_chunks` live chunks, and for an org that
kept any, the audit row `vector_index.upgrade_kept` with those counts. A turn that
stopped before the marker runs again and counts the rows it wrote. No memory row is
written.

A pass works through the orgs for 25 seconds and leaves the rest to the next. Once no
org lacks the marker, the process reads them again an audit period later, so an org
created since gets its marker with `kept` `0`. The status warns `kept_by_upgrade` on a
namespace the upgrade kept that holds the minimum's chunks, while the class default is
`hnsw` or `ivf` ([the feature page](../features/document-vector-search.md#namespaces-the-upgrade-kept-on-their-scan)).

## Graphs of the class default

While the documents class default is `hnsw`, each pass of the document index worker runs
`vector_index_discovery` after the upgrade and before the build. For each org whose
`upgrade/documents` marker is written and whose `discovery/documents` row is missing or
an hour old, and that takes work, it queues the graph of each namespace that follows the
class default with no graph asked for, holds at least
`knowledge_vector_index_min_chunks` live chunks of the serving model, whose active
document sources have each recorded their first full listing (`first_full_at`), and
whose graph fits the memory budget and the org's share of it: a `reset` with the reason
`auto`, then a `queued` build row naming `hnsw`
([graphs of the class default](clickhouse.md#graphs-of-the-class-default) has the
statements). The budget is weighed as for a set of `hnsw` (`budget.weigh`), each graph
at the loaded bytes of its live chunks beside every graph a search may load, the org's
graphs of every index that load nothing yet and that their builds can still load (one
queued in an earlier hour, building or held, never a failed one), each priced as a set
of it is, and those queued before it in the turn, the largest namespace first, so
discovery queues no graph that the org's own graphs would leave waiting `held` with a
filled staging copy. Another org's graphs count once they load, so a build of that org
can still take the room first; the build's admission decides. It writes the org's row
last, its detail listing the namespaces past the minimum it did not queue: those still
waiting for a source (`waiting`) and those whose graph does not fit (`over_budget`),
which the cached state reads into the status. It waits for every live process to run
`domain.DEFAULT_GRAPH_MIGRATION` (`461_vector_default_graph_gate.sql`), and does
nothing while every index is turned off. A pass begins due orgs' turns for 20 seconds,
the oldest row first and an org with no row before any other; the last turn's chunk
count may run to its 30-second limit past that, within the 50 seconds the build's pass
plans for the work before it (`build.BEFORE_BUILD_SECONDS`). Only that count is bounded:
the turn's other reads and writes run under the store's timeouts, so a large org's turn
can run longer. An org whose turn failed waits five minutes, then takes its turn after
the others. Once none is due, the process reads them again when the next org's row is an
hour old.

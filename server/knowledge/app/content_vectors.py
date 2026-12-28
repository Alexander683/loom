"""A content writer's vectors (docs/architecture/content-shards.md#vectors-of-record): the
chunks of a new version whose embedding inputs the document's live version already
embedded keep those vectors, so an edited document keeps vector search for its unchanged
chunks and only the others are queued. The writer's batch calls `reuse` with the version's
document keys it unwrapped.

Each `vectors` row a batch inserts gets its `vector_codes` row in the same batch, and so
does each stored vector of a version the batch codes again (a narrowing, a widening, a
restore), under the index the batch's bucket gives its version's group (`to_code`). Each
code row joins its nearest list of its model's newest complete generation on the shard,
read just before the batch sends its code rows (`code_rows`), so a batch that codes into
one generation alone was sent before the next one's centres were visible
(docs/architecture/content-shards.md#code-rows). A restore's replay of a batch log, which
carries no code rows, codes its batches with the same two calls.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from server.core import ch
from server.knowledge.domain import vector_lists
from server.knowledge.domain.content_batch import StoredHead
from server.knowledge.domain.content_seal import DocumentKey, input_digest
from server.knowledge.domain.content_vectors import match, sign_code
from server.knowledge.domain.vector_lists import Centres, Generation
from server.knowledge.store import content_vectors as store
from server.knowledge.store import vector_codes as code_store


@dataclass(frozen=True)
class NewChunk:
    """A chunk of the new version: its number, its embedding input and its hidden flag and
    passage."""

    chunk: int
    embed_input: str
    hidden: bool = False
    hidden_passage: int = 0


@dataclass(frozen=True)
class Version:
    """A version of a document under the namespace's model, with its document key."""

    content_version: int
    key: DocumentKey


async def reuse(
    client: ch.ContentShardClient,
    org_id: int,
    ns_id: int,
    doc_key: bytes,
    model: str,
    *,
    live: Version | None,
    new: Version,
    chunks: Sequence[NewChunk],
) -> list[dict[str, Any] | None]:
    """For each of `chunks`, the `vectors` row of the new version that reuses the `live`
    version's vector embedded from the same input, its digest taken under the new
    version's key, or None for a chunk to embed. One read of the live version's vectors,
    by its key prefix, and none for a document with no live version: no other document's
    or version's vector is read."""
    if live is None or not chunks:
        return [None] * len(chunks)
    stored = await store.of_version(client, org_id, ns_id, doc_key, live.content_version, model)
    found = match(stored, [input_digest(live.key, c.embed_input) for c in chunks])
    return [
        None
        if s is None
        else store.vector_row(
            org_id,
            ns_id,
            doc_key,
            new.content_version,
            c.chunk,
            model,
            s.vector.values.tolist(),
            s.vector.scale,
            input_digest(new.key, c.embed_input),
            hidden=c.hidden,
            hidden_passage=c.hidden_passage,
        )
        for c, s in zip(chunks, found, strict=True)
    ]


@dataclass(frozen=True)
class ToCode:
    """A chunk version under a model that a batch inserts a code row for: its int8 values
    and its version's access-group index in the batch's bucket."""

    doc_key: bytes
    content_version: int
    chunk: int
    model: str
    values: np.ndarray  # int8
    group_index: int


async def to_code(
    client: ch.ContentShardClient,
    org_id: int,
    ns_id: int,
    models: Sequence[str],
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    before: Sequence[StoredHead],
) -> list[ToCode]:
    """What a batch whose rows are `rows` codes: each `vectors` row it inserts, and each
    stored vector under `models` of a version it codes again
    (`vector_lists.recoded` of its heads against `before`, the heads it read), one keyed
    read for them all. Each takes the index the batch's `access_groups` rows give its
    version's group once the batch lands; a version whose group the batch does not intern,
    one the shard does not hold and which admits nobody, gets no code row."""
    heads = rows.get("heads", ())
    groups = vector_lists.group_of(heads, before)
    index = {bytes(r["access_group"]): int(r["group_index"]) for r in rows.get("access_groups", ())}
    again = vector_lists.recoded(heads, before)
    found: dict[tuple[bytes, int, int, str], np.ndarray] = {}
    if again:
        for s in await code_store.vectors_of(client, org_id, ns_id, again, models):
            found[(s.doc_key, s.content_version, s.chunk, s.model)] = s.values
    for r in rows.get("vectors", ()):
        key = (bytes(r["doc_key"]), int(r["content_version"]), int(r["chunk"]), str(r["model"]))
        found[key] = np.asarray(r["vector"], dtype=np.int8)
    out = []
    for (doc_key, cv, chunk, model), values in found.items():
        group = groups.get((doc_key, cv))
        if group is not None and group in index:
            out.append(ToCode(doc_key, cv, chunk, model, values, index[group]))
    return out


@dataclass
class SliceLists:
    """A writer bucket's slice centres: under each model, the newest complete generation it
    loaded and its centres, loaded again once that generation or its newest `ins_time`
    changes, so a centre the compaction pass recomputed replaces the one held."""

    loaded: dict[str, tuple[Generation, Centres]] = field(default_factory=dict)

    async def current(
        self, client: ch.ContentShardClient, org_id: int, ns_id: int, models: Sequence[str]
    ) -> dict[str, Centres | None]:
        """Each of `models`' centres as the shard holds them now, None for a space with no
        complete generation: one read of the generations, and a read of a generation's
        centres only when they changed."""
        found = await code_store.generations(client, org_id, ns_id)
        out: dict[str, Centres | None] = {}
        for model in models:
            newest = vector_lists.newest_complete(found, model)
            held = self.loaded.get(model)
            if newest is None:
                self.loaded.pop(model, None)
            elif held is None or held[0] != newest:
                read = await code_store.centres(client, org_id, ns_id, model, newest.generation)
                self.loaded[model] = held = (newest, read)
            out[model] = None if newest is None or held is None else held[1]
        return out


async def code_rows(
    lists: SliceLists,
    client: ch.ContentShardClient,
    org_id: int,
    ns_id: int,
    chunks: Sequence[ToCode],
) -> list[dict[str, Any]]:
    """The code rows of `chunks`: each one's sign code, in its nearest list of its model's
    newest complete generation on the shard as `lists` reads it now, or the one list of a
    space with no complete generation."""
    if not chunks:
        return []
    models = sorted({c.model for c in chunks})
    centres = await lists.current(client, org_id, ns_id, models)
    out = []
    for model in models:
        mine = [c for c in chunks if c.model == model]
        listed = vector_lists.assign(centres[model], np.stack([c.values for c in mine]))
        out += [
            code_store.code_row(
                org_id,
                ns_id,
                model,
                list_,
                c.doc_key,
                c.content_version,
                c.chunk,
                sign_code(c.values),
                c.group_index,
            )
            for c, list_ in zip(mine, listed, strict=True)
        ]
    return out


__all__ = ["NewChunk", "SliceLists", "ToCode", "Version", "code_rows", "reuse", "to_code"]

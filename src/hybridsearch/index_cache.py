"""Disposable acceleration data. The active Milvus generation owns search results."""

import hashlib
import json
import sqlite3
from array import array
from contextlib import closing, contextmanager
from pathlib import Path

from .project import IndexMetadata


@contextmanager
def open_cache(root: Path, metadata: IndexMetadata | None):
    path = root / "index-cache.sqlite3"
    if metadata is None or path.is_symlink():
        yield None
        return
    try:
        db = sqlite3.connect(path)
    except sqlite3.Error:
        yield None
        return
    with closing(db):
        try:
            db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value BLOB)")
        except sqlite3.Error:
            yield None
            return
        yield IndexCache(db, metadata)


class IndexCache:
    def __init__(self, db, metadata):
        self.db = db
        self.dimension = metadata.dimension
        self.model = json.dumps([metadata.model_id, metadata.model_digest, self.dimension])
        self.layout = json.dumps(metadata.indexing, sort_keys=True)

    def get(self, key):
        try:
            row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        if row and isinstance(row[0], bytes):
            data = row[0]
            if hashlib.sha256(key.encode() + data[32:]).digest() == data[:32]:
                return data[32:]
        return None

    def save(self, values):
        try:
            with self.db:
                self.db.executemany(
                    "INSERT OR REPLACE INTO cache VALUES (?,?)",
                    ((k, hashlib.sha256(k.encode() + v).digest() + v) for k, v in values),
                )
                self.db.execute("DELETE FROM cache WHERE rowid <= (SELECT max(rowid) FROM cache)-100000")
        except sqlite3.Error:
            return

    def vector_key(self, text):
        return hashlib.sha256((self.model + text).encode()).hexdigest()

    def vector(self, key):
        data = self.get(key)
        if data and len(data) == 4 * self.dimension:
            return array("f", data).tolist()
        return None

    def file_key(self, path, digest, ids):
        return (
            "file-"
            + hashlib.sha256(json.dumps([self.model, self.layout, str(path), digest, sorted(ids)]).encode()).hexdigest()
        )


async def prepare_vectors(cache, provider, texts, force):
    vectors = {}
    pending = {}
    for text in dict.fromkeys(texts):
        key = cache.vector_key(text)
        vector = None if force else cache.vector(key)
        if vector is None:
            pending[text] = key
        else:
            vectors[text] = vector
    if pending:
        provider = provider()
        ordered = sorted(pending, key=len, reverse=True)
        start = 0
        while start < len(ordered):
            # Limit padding even when the entire window fits in one model call.
            end = start + 1
            while (
                end < min(start + provider.batch_size, len(ordered))
                and len(ordered[end]) * 5 >= len(ordered[start]) * 4
            ):
                end += 1
            batch = ordered[start:end]
            start = end
            try:
                results = await provider.embed(batch)
                pairs = list(zip(batch, results, strict=True))
                if any(len(v) != cache.dimension for _, v in pairs):
                    raise ValueError("Invalid vector dimension")
            except Exception:
                # The caller retries failed inputs per file to isolate bad sources.
                continue
            vectors.update(pairs)
            cache.save((pending[t], array("f", v).tobytes()) for t, v in pairs)
    return vectors

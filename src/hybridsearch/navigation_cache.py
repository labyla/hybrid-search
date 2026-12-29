"""Disposable, versioned navigation data. Never load executable serialized objects."""

import json
import sqlite3
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict
from hashlib import sha256

from .graph import Module, resolve


@contextmanager
def navigation_cache(settings, enabled):
    path = settings.index_path / "navigation-v1.sqlite"
    if not enabled or not path.parent.is_dir() or path.is_symlink():
        yield None
        return
    try:
        db = sqlite3.connect(path, timeout=0.1)
    except sqlite3.Error:
        yield None
        return
    with closing(db):
        try:
            db.execute("CREATE TABLE IF NOT EXISTS nodes (source TEXT PRIMARY KEY, digest TEXT, data TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS links (source TEXT PRIMARY KEY, digest TEXT, data TEXT)")
        except sqlite3.Error:
            yield None
            return
        yield NavigationCache(db, settings.tree_sitter)
        with suppress(sqlite3.Error):
            db.commit()


class NavigationCache:
    def __init__(self, db, structural):
        self.db = db
        self.prefix = str(structural)
        self.hits = self.reused = self.written = 0

    def _read(self, table, source, digest):
        try:
            row = self.db.execute(
                f"SELECT data FROM {table} WHERE source=? AND digest=?", (source, self.prefix + digest)
            ).fetchone()
            if row:
                return json.loads(row[0])
        except (sqlite3.Error, ValueError, TypeError):
            return None

    def _put(self, table, source, digest, value):
        with suppress(sqlite3.Error):
            self.db.execute(
                f"INSERT OR REPLACE INTO {table} VALUES (?,?,?)", (source, self.prefix + digest, json.dumps(value))
            )

    def get(self, source, digest, graph):
        row = self._read("nodes", source, digest)
        if row and len(row) == 6 and (not graph or row[0]):
            self.hits += 1
            return (*row[1:5], Module(**row[5]) if row[5] else None)

    def put(self, source, digest, graph, defs, calls, imports, spans, module):
        self.written += 1
        self._put(
            "nodes",
            source,
            digest,
            [
                graph,
                defs,
                calls,
                imports,
                spans,
                asdict(Module(dict(module.definitions), module.exports, module.calls)) if module else None,
            ],
        )

    def prune(self, sources):
        for table in ("nodes", "links"):
            try:
                stale = [r for r in self.db.execute(f"SELECT source FROM {table}") if r[0] not in sources]
                self.db.executemany(f"DELETE FROM {table} WHERE source=?", stale)
            except sqlite3.Error:  # noqa: PERF203
                pass

    def resolve(self, modules, hashes):
        # A new ambiguous path or a changed re-export can invalidate distant callers.
        interfaces = [(s, m.definitions, m.exports) for s, m in modules.items()]
        stamp = sha256(json.dumps(interfaces, sort_keys=True).encode()).hexdigest()
        rows = {}
        missing = set()
        for source in modules:
            edges = self._read("links", source, stamp + hashes[source])
            if edges is None:
                missing.add(source)
                edges = []
            else:
                self.reused += 1
            rows[source] = edges
        if missing:
            for edge in resolve(modules, missing):
                rows[edge[0]].append(edge)
            for source in missing:
                self._put("links", source, stamp + hashes[source], rows[source])
        for edges in rows.values():
            yield from edges

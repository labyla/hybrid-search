"""One local, serialized search session per index. No result cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from collections import deque
from math import ceil
from pathlib import Path

from filelock import FileLock

from .core import _agent_query, _validate_search
from .events import SourceEvents
from .symbols import CodeIndex


def endpoint(engine):
    root = Path("/tmp") / f"hybridsearch-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    st = root.lstat()
    if root.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("Unsafe daemon directory")
    return root / (hashlib.sha256(os.fsencode(engine.settings.index_path)).hexdigest()[:32] + ".sock")


def request(engine, action, **params):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(300)
        sock.connect(str(endpoint(engine)))
        sock.sendall(
            json.dumps(dict(action=action, project=str(engine.settings.project_dir), **params)).encode() + b"\n"
        )
        with sock.makefile("rb") as stream:
            response = json.loads(stream.readline())
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["data"]


def status(engine):
    try:
        return request(engine, "status")
    except (ConnectionRefusedError, FileNotFoundError):
        return {"running": False}


def start(engine, idle, watch, profile, batch_size=1):
    current = status(engine)
    if current["running"]:
        if (current["watch"], current["idle_timeout"], current["profile"], current.get("batch_size", 1)) != (
            watch,
            idle,
            profile,
            batch_size,
        ):
            raise ValueError("Daemon options differ. Stop it before changing options.")
        return current
    cfg = engine.settings
    args = [
        sys.executable,
        "-m",
        "hybridsearch",
        "--project",
        str(cfg.project_dir),
        "--index-path",
        str(cfg.index_path),
    ]
    if cfg.model_dir:
        args += ["--model-dir", str(cfg.model_dir)]
    args += ["daemon", "serve", "--idle-timeout", str(idle), "--batch-size", str(batch_size)]
    if watch:
        args.append("--watch")
    if not profile:
        args.append("--no-profile")
    child = subprocess.Popen(
        args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )
    for _ in range(600):
        if child.poll() is not None:
            raise RuntimeError("Daemon failed. Run daemon serve in foreground for diagnostics.")
        result = status(engine)
        if result["running"]:
            return result
        time.sleep(0.1)
    child.terminate()
    raise RuntimeError("Daemon startup timed out")


def diagnostics(engine, session=None):
    if session:
        metadata = session._metadata
        chunks = session._store.count() if session._store else None
    else:
        metadata = engine._index.require()
        with engine._open_store(metadata) as store:
            chunks = store.count()
    hashes = engine._index.source_hashes(metadata)
    nav = (session and session._graph) or CodeIndex(engine.settings, hashes, graph=True)
    root = engine.settings.index_path
    manifest = engine._index.source_file(metadata)
    return {
        "files": len(hashes),
        "chunks": chunks,
        "symbols": sum(map(len, nav.defs.values())),
        "edges": sum(map(len, nav.edges.values())),
        "index_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink()),
        "manifest_mtime": manifest.stat().st_mtime if manifest.is_file() else None,
        "navigation_reused": nav.reused_files,
        "links_reused": nav.reused_links,
    }


class Service:
    def __init__(self, engine, idle, watch, profile, batch_size=1):
        self.engine = engine
        self.idle = idle
        self.watch = watch
        self.profile = profile
        self.batch_size = batch_size
        self.pending = deque()
        self.batches = 0
        self.batched_queries = 0
        self.stop = asyncio.Event()
        self.lock = asyncio.Lock()
        self.times = deque(maxlen=1000)
        self.last = time.monotonic()
        self.refresh_ms = None
        self.requests = self.hits = self.loads = self.refreshes = 0
        self.session = None
        self.snapshot = None
        self.events = SourceEvents()
        self.reused_store = 0
        self.scans = 0
        self.retry_refresh = False

    async def close(self):
        self.events.close()
        if self.session:
            self.session = None
            await self.context.__aexit__(None, None, None)

    async def prepare(self, force=False):
        e = self.engine
        force = force or self.retry_refresh
        if self.watch and e._rules_changed():
            raise ValueError("Index settings changed. Restart daemon.")
        if self.session and not force and (not self.watch or self.events.clean()):
            return
        start = time.perf_counter()
        state = None
        selection = e.settings.roots
        if self.watch:
            self.scans += 1
            state = e._scan(e.settings.roots)
            # Keep the old queue alive while subscribing to the replacement.
            old_events = self.events
            self.events = SourceEvents()
            try:
                self.events.arm(state, e.settings)
                if old_events.queue and not old_events.clean(audit=False):
                    self.events.deadline = 0
            finally:
                old_events.close()
            if (
                self.session
                and not force
                and self.snapshot
                and not state.failed_files
                and not state.cleanup_skipped_roots
            ):
                if state == self.snapshot:
                    return
                old = {f.path: f for f in self.snapshot.files}
                if old.keys() == {f.path for f in state.files}:
                    selection = tuple(f.path for f in state.files if f != old[f.path]) or selection
        refresh = force or self.watch
        try:
            if self.session and getattr(self.session, "_store", None) is not None:
                await self.session._refresh_open(selection)
                self.reused_store += 1
            else:
                if self.session:
                    await self.close()
                    if self.watch:
                        self.events.arm(state, e.settings)
                self.context = e.search_session(refresh=refresh)
                self.session = await self.context.__aenter__()
        except BaseException:
            await self.close()
            self.snapshot = None
            self.retry_refresh = refresh
            raise
        self.retry_refresh = False
        self.snapshot = state
        if refresh:
            self.refreshes += 1
            self.refresh_ms = (time.perf_counter() - start) * 1000

    def info(self):
        try:
            rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024
        except (OSError, ValueError, subprocess.SubprocessError):
            rss = None
        return {
            "running": True,
            "pid": os.getpid(),
            "rss_bytes": rss,
            "cpu_seconds": time.process_time(),
            "model_loaded": self.engine._embedder is not None,
            "watch": self.watch,
            "watch_backend": ("kqueue" if self.events.queue else "scan") if self.watch else "off",
            "watch_descriptors": self.events.count,
            "scans": self.scans,
            "store_reuses": self.reused_store,
            "idle_timeout": self.idle,
            "profile": self.profile,
            "batch_size": self.batch_size,
            "batches": self.batches,
            "batched_queries": self.batched_queries,
            "requests": self.requests,
            "model_loads": self.loads,
            "model_hit_pct": 100 * self.hits / (self.hits + self.loads) if self.loads + self.hits else None,
            "median_ms": statistics.median(self.times) if self.times else None,
            "p95_ms": sorted(self.times)[ceil(len(self.times) * 0.95) - 1] if self.times else None,
            "refreshes": self.refreshes,
            "last_refresh_ms": self.refresh_ms,
        }

    async def dispatch(self, action, project, **params):
        if project != str(self.engine.settings.project_dir):
            raise ValueError("Project mismatch")
        if action == "stop":
            self.stop.set()
            return {"stopping": True}
        if action == "status":
            return self.info()
        if action == "stats":
            await self.prepare()
            if self.session._store is None:
                self.session._store = self.session._resources.enter_context(
                    self.engine._open_store(self.session._metadata)
                )
            return {**self.info(), **diagnostics(self.engine, self.session)}
        if action != "search":
            raise ValueError("Unknown action")
        start = time.perf_counter()
        previous = self.engine._embedder
        await self.prepare(params.pop("refresh", False))
        result = await self.session.search(**params)
        self.record(start, previous, params.get("mode"))
        return result

    def record(self, start, previous, mode):
        if mode != "bm25":
            loaded = previous is not None and previous is self.engine._embedder
            self.hits += int(loaded)
            self.loads += int(not loaded)
        self.requests += 1
        self.last = time.monotonic()
        if self.profile:
            self.times.append((time.perf_counter() - start) * 1000)

    async def grouped(self, project, query, english_query=None, refresh=False, mode="hybrid", top_k=10, **options):
        if project != str(self.engine.settings.project_dir):
            raise ValueError("Project mismatch")
        query = _agent_query(query, english_query)
        _validate_search(query, mode, top_k, **options)
        future = asyncio.get_running_loop().create_future()
        self.pending.append((future, dict(query=query, mode=mode, top_k=top_k, **options)))
        async with self.lock:
            if not future.done():
                if len(self.pending) < self.batch_size:
                    await asyncio.sleep(0.001)
                group = [self.pending.popleft() for _ in range(min(self.batch_size, len(self.pending)))]
                if len(group) == 1:
                    return await self.dispatch("search", project, **group[0][1])
                await self.run_group(group)
        return await future

    async def run_group(self, group):
        start = time.perf_counter()
        previous = self.engine._embedder
        try:
            await self.prepare()
            model, digest = self.engine._model()
            self.engine._check_model(self.session._metadata, model, digest)
            vectors = await model.embed_queries([params["query"] for _, params in group])
            if len(vectors) != len(group):
                raise ValueError("Incomplete embedding batch")
        except Exception as exc:
            for future, _ in group:
                if not future.done():
                    future.set_exception(exc)
            return
        self.batches += 1
        self.batched_queries += len(group)
        for (future, params), vector in zip(group, vectors, strict=True):
            if future.done():
                continue
            try:
                result = await self.session._search(**params, embedding=vector)
                self.record(start, previous, params["mode"])
                previous = model
                future.set_result(result)
            except Exception as exc:
                future.set_exception(exc)

    async def handle(self, action, **params):
        if self.batch_size > 1 and action == "search" and not params.get("refresh") and params.get("mode") != "bm25":
            return await self.grouped(**params)
        async with self.lock:
            return await self.dispatch(action, **params)

    async def client(self, reader, writer):
        try:
            try:
                data = json.loads(await asyncio.wait_for(reader.readline(), 10))
                result = {"data": await self.handle(**data)}
            except Exception as exc:
                result = {"error": str(exc)}
            writer.write(json.dumps(result).encode() + b"\n")
            await writer.drain()
        finally:
            writer.close()

    async def run(self):
        path = endpoint(self.engine)
        with FileLock(str(path) + ".lock", timeout=0):
            path.unlink(missing_ok=True)
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, self.stop.set)
            try:
                if not self.watch:
                    await self.prepare()
                async with await asyncio.start_unix_server(self.client, path=str(path), limit=262144):
                    await self.wait_idle()
            finally:
                async with self.lock:
                    await self.close()
                path.unlink(missing_ok=True)

    async def wait_idle(self):
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), min(1, self.idle))
            except asyncio.TimeoutError:  # noqa: PERF203
                if not self.lock.locked() and time.monotonic() - self.last >= self.idle:
                    break

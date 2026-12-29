"""Use an isolated Git repo, real index deltas and a test storage adapter."""

import asyncio
import json
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

from offline import HybridSearch, Memory, SearchSession

from hybridsearch.daemon import Service


class Rows:
    def __init__(self):
        self.records = {}

    def hashes_by_source(self, source):
        return {k for k, r in self.records.items() if r["source"] == source}

    def indexed_sources(self):
        return {r["source"] for r in self.records.values()}

    def upsert(self, rows):
        self.records.update({r["chunk_hash"]: r for r in rows})
        return len(rows)

    def delete_by_hashes(self, keys):
        for key in keys:
            del self.records[key]

    def delete_by_source(self, source):
        self.delete_by_hashes(self.hashes_by_source(source))


async def run(model, tmp):
    root = Path(tempfile.mkdtemp(dir=tmp))

    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Benchmark",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=root,
            check=True,
        )

    git("init", "-q", "-b", "main")
    (root / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n')
    a = root / "a.py"
    a.write_text("def initial(): return 1")
    git("add", "a.py")
    git("commit", "-qm", "initial")
    git("checkout", "-qb", "feature")
    with HybridSearch(root, model_dir=model) as e, ExitStack() as stack:
        e.settings.index_path.mkdir(parents=True)
        m, d = e._model()
        md = e._index.new_metadata(d, m.dimension)
        rows = Rows()

        @asynccontextmanager
        async def session(refresh):
            assert refresh
            report = await e._index_paths(rows, None, e.settings.roots, metadata=md)
            assert not report.failed_files
            s = SearchSession(e, md, stack)
            s._store = Memory([r.copy() for r in rows.records.values()])
            yield s

        e.search_session = session
        service = Service(e, 60, True, True)

        async def test(label, name):
            start = time.perf_counter()
            hits = await service.dispatch(
                "search", str(root), query=name, graph=True, symbols=True, adaptive=True, top_k=5
            )
            elapsed = 1000 * (time.perf_counter() - start)
            assert hits and name in hits[0]["content"]
            assert {r["source"]: r["content"].strip() for r in rows.records.values()} == {
                str(p): p.read_text().strip() for p in root.glob("*.py")
            }
            sys.stdout.write(
                json.dumps(
                    {
                        "event": label,
                        "ms": elapsed,
                        "refresh_ms": service.refresh_ms,
                        "files": len(rows.records),
                        "rss": resource.getrusage(0).ru_maxrss,
                    }
                )
                + "\n"
            )

        await test("initial", "initial")
        b = root / "b.py"
        b.write_text("def created(): return 2")
        await test("create", "created")
        b.write_text("def changed(): return 3")
        await test("edit", "changed")
        b = b.rename(root / "c.py")
        await test("rename", "changed")
        b.unlink()
        await test("delete", "initial")
        a.write_text("def feature(): return 4")
        git("commit", "-qam", "feature")
        await test("edit-branch", "feature")
        git("checkout", "-q", "main")
        await test("checkout", "initial")
        for n in (1, 10, 100):
            for j in range(n):
                (root / f"x{j}.py").write_text(f"def item{j}(): return {n}")
            await test(str(n), "item0")
        await service.close()


asyncio.run(run(*map(Path, sys.argv[1:])))

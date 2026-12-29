"""Verify actual daemon CLI, Git changes, Milvus refreshes and socket cleanup."""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from lifecycle import released

from hybridsearch import HybridSearch
from hybridsearch.daemon import endpoint, request


def run(model, tmp):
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

    def cli(*args):
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "hybridsearch",
                    "--project",
                    str(root),
                    "--model-dir",
                    str(model),
                    *args,
                    "--json",
                ]
            )
        )["data"]

    git("init", "-q", "-b", "main")
    (root / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n')
    a = root / "a.py"
    a.write_text("def initial(): return 1")
    git("add", "a.py")
    git("commit", "-qm", "initial")
    git("checkout", "-qb", "feature")
    with HybridSearch(root, model_dir=model) as e:

        def test(label, name):
            start = time.perf_counter()
            hits = request(e, "search", query=name, graph=True, symbols=True, adaptive=True, top_k=5)
            elapsed = 1000 * (time.perf_counter() - start)
            assert hits and name in hits[0]["content"], (label, hits[:1])
            stats = request(e, "stats")
            files = {str(p): p.read_text().strip() for p in root.glob("*.py")}
            assert stats["files"] == stats["chunks"] == len(files), stats
            assert all(files[r["source"]] == r["content"].strip() for r in hits)
            if len(files) <= 2:
                assert {r["source"]: r["content"].strip() for r in request(e, "search", query=name, top_k=5)} == files
            sys.stdout.write(json.dumps({"event": label, "ms": elapsed, "stats": stats}) + "\n")
            sys.stdout.flush()

        assert cli("daemon", "start", "--watch")["running"]
        try:
            pid = cli("daemon", "status")["pid"]
            assert endpoint(e).is_socket()
            test("initial", "initial")
            assert "initial" in cli("search", "initial", "--daemon")["hits"][0]["content"]
            b = root / "b.py"
            b.write_text("def created(): return 2")
            test("create", "created")
            b.write_text("def changed(): return 3")
            test("edit", "changed")
            b = b.rename(root / "c.py")
            test("rename", "changed")
            b.unlink()
            test("delete", "initial")
            a.write_text("def feature(): return 4")
            git("commit", "-qam", "feature")
            test("edit-branch", "feature")
            git("checkout", "-q", "main")
            test("checkout", "initial")
            for n in (1, 10, 100):
                for j in range(n):
                    (root / f"x{j}.py").write_text(f"def item{j}(): return {n}")
                test(str(n), "item0")
        finally:
            cli("daemon", "stop")
            sys.stdout.write(json.dumps({"event": "stop", **released(e, pid)}) + "\n")
        assert e.status().state == "fresh"
        md = e._index.require()
        with e._open_store(md) as store:
            assert {r["source"]: r["content"].strip() for r in store.query()} == {
                str(p): p.read_text().strip() for p in root.glob("*.py")
            }


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

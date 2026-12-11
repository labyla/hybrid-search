"""Exercise the installed runtime and verify that Milvus Lite exits."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from hybridsearch import HybridSearch


def require_offline() -> None:
    with socket.socket() as test:
        if test.connect_ex(("127.0.0.1", 9)) not in (errno.EPERM, errno.EACCES):
            raise RuntimeError("Run the smoke test with IP networking denied")


async def sessions(project: Path, model: Path, dimension: int) -> None:
    with HybridSearch(project_dir=project, model_dir=model) as engine:
        assert engine.stats().dimension == dimension
        async with engine.search_session() as session:
            assert await session.search("statement_timeout", mode="bm25")
            server = session._store._server
            worker = server._p
            unix_socket = Path(server._uds_path)
        assert worker.returncode is not None and not unix_socket.exists()
        try:
            os.kill(worker.pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError("Milvus Lite worker still exists after session exit")


def main(executable: Path, model: Path, manifest: Path) -> None:
    require_offline()
    with tempfile.TemporaryDirectory(prefix="hs-cli-", dir="/private/tmp") as tmp:
        project = Path(tmp)
        (project / "database.md").write_text(
            "# Database\n\nUse statement_timeout to prevent slow queries.\n\nТаймаут подключения к базе.\n",  # noqa: RUF001
            encoding="utf-8",
        )

        def invoke(*args: str, query_input: str | None = None, assets: Path = model) -> dict:
            call = subprocess.run(
                [executable, "--project", project, "--model-dir", assets, *args, "--json"],
                check=True,
                capture_output=True,
                text=True,
                input=query_input,
                timeout=60,
            )
            result = json.loads(call.stdout)
            assert result["schema_version"] == 1
            return result["data"]

        assert invoke("index")["indexed_chunks"] == 1
        queries = ["statement_timeout", "таймаут подключения"]
        for mode in ("hybrid", "dense", "bm25"):
            assets = project / "missing-model" if mode == "bm25" else model
            single = [invoke("search", query, "--mode", mode, assets=assets)["hits"] for query in queries]
            batch = invoke(
                "search-batch", "--input", "-", "--mode", mode, query_input=json.dumps(queries), assets=assets
            )
            assert batch["results"] == [
                {"query": query, "hits": hits} for query, hits in zip(queries, single, strict=True)
            ]
            assert single[0] and "statement_timeout" in single[0][0]["content"]
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        dimension = metadata.get("model", metadata)["dimension"]
        asyncio.run(sessions(project, model, dimension))
    print("Index, all search modes, batch, model-free BM25 and child cleanup passed.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

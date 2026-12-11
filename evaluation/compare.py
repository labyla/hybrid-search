"""Compare HybridSearch against the recorded upstream baseline."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from upstream_baseline import (
    FIXTURES,
    MODEL,
    MODEL_FILES,
    TOP_K,
    as_fixture_record,
    check_upstream,
    quality,
    require_ip_block,
    result_hits,
    sha256,
    verify,
)

from hybridsearch import HybridSearch
from hybridsearch.chunker import compute_chunk_id


async def compare(model_dir: Path, index_path: Path, reference: dict, *, search_session: bool = False) -> dict:
    queries = json.loads((FIXTURES / "queries.json").read_text())
    for name, digest in MODEL_FILES.items():
        if sha256(model_dir / name) != digest:
            raise ValueError(f"{name} differs from the baseline asset.")
    project = index_path.parent
    (project / ".hybridsearch.toml").write_text(f"[embedding]\nmodel_id = {json.dumps(MODEL)}\n", encoding="utf-8")
    with HybridSearch(project, roots=[FIXTURES], index_path=index_path, model_dir=model_dir) as engine:
        report = await engine.index()
        if report.failed_files or not report.indexed_chunks:
            raise RuntimeError(f"Candidate indexing failed: {report}")
        assert engine.settings.model_id == MODEL
        with engine._index.locked(), engine._open_store(engine._index.require()) as store:
            chunks = store.query()
        records = [as_fixture_record(row, compute_chunk_id) for row in chunks]
        ids = {row["chunk_hash"]: record["id"] for row, record in zip(chunks, records, strict=True)}

        async def collect(searcher):
            rankings = {str(k): {} for k in TOP_K}
            for query in queries:
                for k in TOP_K:
                    rankings[str(k)][query["id"]] = {
                        mode: result_hits(await searcher.search(query["text"], mode=mode, top_k=k), ids)
                        for mode in ("dense", "bm25", "hybrid")
                    }
            return rankings

        if search_session:
            async with engine.search_session() as session:
                rankings = await collect(session)
        else:
            rankings = await collect(engine)
    candidate = {
        **reference,
        "chunks": sorted(records, key=lambda row: (row["source"], row["start_line"], row["id"])),
        "rankings": rankings,
        "metrics": quality(records, queries, rankings),
    }
    verify(reference, candidate)
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--search-session", action="store_true", help="Test the public search session API.")
    args = parser.parse_args()
    require_ip_block()
    upstream = args.upstream.resolve(strict=True)
    check_upstream(upstream)
    sys.path.insert(0, str(upstream / "src"))
    reference = json.loads(args.baseline.read_text())
    with tempfile.TemporaryDirectory(prefix="hs-diff-", dir="/private/tmp") as tmp:
        result = asyncio.run(
            compare(args.model_dir, Path(tmp) / "candidate", reference, search_session=args.search_session)
        )
    print(  # noqa: T201
        f"Matched {len(result['chunks'])} chunks and "
        f"{sum(len(queries) for queries in result['rankings'].values()) * 3} rankings"
    )


if __name__ == "__main__":
    main()

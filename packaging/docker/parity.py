"""Compare the installed image with the pinned upstream on the same Linux CPU."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket
import tempfile
from pathlib import Path

from compare import compare
from upstream_baseline import capture, seed_cache, verify


def require_no_route() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 443))
        except OSError as exc:
            if exc.errno not in {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES, errno.EPERM}:
                raise
        else:
            raise RuntimeError("The test container has an external IP route")


async def main() -> None:
    require_no_route()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        cache = root / "hub"
        seed_cache(cache, Path("/model"))
        os.environ.update(HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        reference = await capture(Path("/upstream"), cache, root, measure_cli_performance=False)
        frozen = json.loads(Path("/evaluation/baseline/upstream-9cc2d70-macos-arm64.json").read_text())
        # Preserve the frozen corpus, model, configuration and source metadata checks.
        # Rankings are independently captured from upstream on the current CPU.
        verify({**frozen, "rankings": reference["rankings"]}, reference)
        if reference["environment"]["dependencies"] != frozen["environment"]["dependencies"]:
            raise ValueError("The installed search dependencies differ from the pinned baseline")
        (root / "candidate").mkdir()
        candidate = await compare(Path("/model"), root / "candidate/index", reference, search_session=True)
        comparisons = sum(len(queries) for queries in candidate["rankings"].values()) * 3
        print(f"Matched {len(candidate['chunks'])} chunks and {comparisons} rankings against same-runner upstream")


if __name__ == "__main__":
    asyncio.run(main())

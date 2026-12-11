"""Hold an index until SIGINT, then verify that the native child was reaped."""

import asyncio
import os
from pathlib import Path

from hybridsearch import HybridSearch


async def main() -> None:
    with HybridSearch("/worktrees/audit") as engine:
        process = None
        try:
            async with engine.search_session() as session:
                assert await session.search("redis", mode="bm25")
                worker = session._store._server
                process = worker._p
                socket = Path(worker._uds_path)
                print("locked", flush=True)
                await asyncio.Future()
        finally:
            assert process is not None
            assert process.returncode is not None and not socket.exists()
            try:
                os.kill(process.pid, 0)
            except ProcessLookupError:
                print("reaped", flush=True)
            else:
                raise RuntimeError("Native child still present")


try:
    asyncio.run(main())
except KeyboardInterrupt:
    raise SystemExit(130) from None

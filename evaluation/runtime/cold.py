"""Fresh Python + BGE model and first embedding, without a database."""

import asyncio
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

if len(sys.argv) == 2:
    for _ in range(30):
        begin = time.perf_counter()
        row = json.loads(subprocess.check_output([sys.executable, __file__, sys.argv[1], "child"]))
        row["process_ms"] = 1000 * (time.perf_counter() - begin)
        sys.stdout.write(json.dumps(row) + "\n")
        sys.stdout.flush()
else:
    from hybridsearch import HybridSearch

    with HybridSearch(model_dir=Path(sys.argv[1])) as e:
        begin = time.perf_counter()
        m, _ = e._model()
        q = "Find definition of copyfile in shutil"
        asyncio.run(m.embed_query(q))
        first = 1000 * (time.perf_counter() - begin)
        begin = time.perf_counter()
        asyncio.run(e._model()[0].embed_query(q))
        sys.stdout.write(
            json.dumps(
                {
                    "first_ms": first,
                    "reuse_ms": 1000 * (time.perf_counter() - begin),
                    "rss": resource.getrusage(0).ru_maxrss,
                    "cpu": time.process_time(),
                }
            )
        )

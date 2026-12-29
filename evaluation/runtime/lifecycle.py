"""Measure asynchronous shutdown independently from socket removal."""

import subprocess
import time

from hybridsearch.daemon import endpoint
from hybridsearch.project import IndexBusyError


def released(engine, pid):
    start = time.perf_counter()
    gone = unlocked = None
    while time.perf_counter() - start < 15:
        if not endpoint(engine).exists():
            if gone is None:
                gone = time.perf_counter()
            try:
                with engine._index.locked():
                    if unlocked is None:
                        unlocked = time.perf_counter()
            except IndexBusyError:
                time.sleep(0.02)
                continue
            process = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
            if process.returncode == 1 or process.stdout.strip().startswith("Z"):
                return {
                    "socket_ms": 1000 * (gone - start),
                    "unlock_ms": 1000 * (unlocked - start),
                    "exit_ms": 1000 * (time.perf_counter() - start),
                }
        time.sleep(0.02)
    raise TimeoutError("Daemon or lock still active")

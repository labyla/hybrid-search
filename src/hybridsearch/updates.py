"""Explicit network operations for dedicated wheel installations."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

from filelock import FileLock

from . import daemon

REPO = "https://github.com/labyla/hybrid-search"


def stable(value):
    if not re.fullmatch(r"v?[0-9]+\.[0-9]+\.[0-9]+", value):
        raise ValueError(f"Expected a stable version, received {value!r}")
    return value.removeprefix("v")


def fetch(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def latest():
    data = json.loads(fetch("https://api.github.com/repos/labyla/hybrid-search/releases/latest"))
    return stable(data["tag_name"])


def wheel(root, version):
    version = stable(version)
    base = f"{REPO}/releases/download/v{version}/"
    path = root / f"hybridsearch-{version}-py3-none-any.whl"
    sums = fetch(base + "SHA256SUMS").decode().splitlines()
    (digest,) = [line.split()[0] for line in sums if line.split()[1:] in ([path.name], ["./" + path.name])]
    data = fetch(base + path.name)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    path.write_bytes(data)
    return path


def restart(engine, status):
    if status["running"]:
        daemon.start(engine, status["idle_timeout"], status["watch"], status["profile"], status["batch_size"])


def install(path):
    command = [sys.executable, "-I", "-m"]
    subprocess.run([*command, "pip", "install", "--no-index", "--no-deps", "--force-reinstall", str(path)], check=True)
    subprocess.run([*command, "pip", "check"], check=True)
    actual = subprocess.check_output([*command, "hybridsearch", "version"], text=True).strip()
    if actual != path.name.split("-")[1]:
        raise RuntimeError("Unexpected installed version")


def switch(engine, requested=None, rollback=False):
    dist = metadata.distribution("hybridsearch")
    current = stable(dist.version)
    prefix = Path(sys.prefix)
    if (
        sys.prefix == sys.base_prefix
        or not Path(dist.locate_file("")).resolve().is_relative_to(prefix.resolve())
        or json.loads(dist.read_text("direct_url.json") or "{}").get("dir_info", {}).get("editable")
    ):
        raise ValueError("Use a dedicated non-editable virtual environment with pip, or update your source checkout.")
    root = prefix / ".hybridsearch-releases"
    root.mkdir(exist_ok=True, mode=0o700)
    with FileLock(str(root / "update.lock"), timeout=0):
        previous = root / "previous"
        if rollback and not previous.exists():
            raise ValueError("No previous wheel recorded")
        target = stable(previous.read_text() if rollback else requested or latest())
        if target == current or (
            not requested and not rollback and tuple(map(int, target.split("."))) < tuple(map(int, current.split(".")))
        ):
            return current
        old = wheel(root, current)
        new = wheel(root, target)
        subprocess.run([sys.executable, "-I", "-m", "pip", "--version"], check=True)
        status = daemon.status(engine)
        if status["running"]:
            daemon.request(engine, "stop")
            for _ in range(300):
                if not daemon.endpoint(engine).exists():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Timed out stopping daemon")
        try:
            install(new)
            restart(engine, status)
        except Exception:
            install(old)
            restart(engine, status)
            raise
        tmp = root / "previous.tmp"
        tmp.write_text(current)
        tmp.replace(previous)
        return target

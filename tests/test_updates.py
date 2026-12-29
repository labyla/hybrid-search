import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from hybridsearch import updates
from hybridsearch.cli import cli


@pytest.mark.parametrize("value", ["latest", "1.2.3/../v1", "v2.0.0-rc", "vv1.2.3", "1.2"])
def test_invalid_version(value):
    with pytest.raises(ValueError):
        updates.stable(value)


def test_check(monkeypatch):
    monkeypatch.setattr(updates, "fetch", lambda url: b'{"tag_name":"v1.2.3"}')
    result = CliRunner().invoke(cli, ["update", "--check"])
    assert result.exit_code == 0 and "latest 1.2.3" in result.output
    assert CliRunner().invoke(cli, ["version"]).output.strip() == updates.metadata.version("hybridsearch")


def test_verify_before_write(tmp_path, monkeypatch):
    data = b"fixture"
    sums = f"{hashlib.sha256(data).hexdigest()}  ./hybridsearch-1.0.0-py3-none-any.whl\n".encode()
    monkeypatch.setattr(updates, "fetch", lambda url: sums if url.endswith("SUMS") else data)
    path = updates.wheel(tmp_path, "v1.0.0")
    data = b"damaged"
    with pytest.raises(ValueError, match="SHA-256"):
        updates.wheel(tmp_path, "1.0.0")
    assert path.read_bytes() == b"fixture"


@pytest.mark.parametrize("fail", [False, True])
def test_switch(tmp_path, monkeypatch, fail):
    dist = SimpleNamespace(version="0.2.0", locate_file=lambda _: tmp_path, read_text=lambda _: None)
    monkeypatch.setattr(updates.metadata, "distribution", lambda _: dist)
    monkeypatch.setattr(updates, "sys", SimpleNamespace(prefix=str(tmp_path), base_prefix="/", executable="python"))
    monkeypatch.setattr(updates, "wheel", lambda root, version: Path(version))
    calls = []

    def install(path):
        calls.append(str(path))
        if fail and str(path) == "0.2.1":
            raise RuntimeError("unhealthy")
        dist.version = str(path)

    monkeypatch.setattr(updates, "install", install)
    monkeypatch.setattr(updates.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(
        updates.daemon,
        "status",
        lambda _: {"running": True, "idle_timeout": 60, "watch": True, "profile": False, "batch_size": 2},
    )
    monkeypatch.setattr(updates.daemon, "endpoint", lambda _: tmp_path / "gone")
    monkeypatch.setattr(updates.daemon, "request", lambda _, action: calls.append(action))
    monkeypatch.setattr(updates.daemon, "start", lambda _, *options: calls.append(options))
    if fail:
        with pytest.raises(RuntimeError, match="unhealthy"):
            updates.switch(None, "0.2.1")
        assert calls == ["stop", "0.2.1", "0.2.0", (60, True, False, 2)]
    else:
        assert updates.switch(None, "0.2.1") == "0.2.1"
        assert updates.switch(None, rollback=True) == "0.2.0"
        assert calls == ["stop", "0.2.1", (60, True, False, 2), "stop", "0.2.0", (60, True, False, 2)]

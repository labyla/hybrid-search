"""Check the real runtime filesystem and shared libraries from inside the image."""

import hashlib
import os
from pathlib import Path
from subprocess import check_output

from hybridsearch import __file__ as installed_package

packages = Path("/opt/hybridsearch")
assert Path(installed_package).is_relative_to(packages)
license_dir = Path("/usr/share/licenses/hybridsearch")
assert hashlib.sha256((license_dir / "LICENSE").read_bytes()).hexdigest() == os.environ["HS_LICENSE_SHA256"]
assert (license_dir / "native/milvus-lite.txt").is_file()
assert (license_dir / "CPython.txt").is_file()
assert (license_dir / "copied-debian-libraries.json").is_file()
for tool in ("pip", "uv", "pytest", "ruff", "hatchling", "wheel"):
    assert not (packages / tool).exists(), tool
for stage in ("/build", "/wheel", "/packages", "/usr/local/include/python3.13"):
    assert not Path(stage).exists(), stage
assert not any(packages.rglob("*.onnx"))
assert not any(path.is_dir() for path in packages.rglob("tests"))
lite = packages / "milvus_lite/lib"
checks = [lite / "milvus"]
assert os.geteuid() == 10001 and os.getegid() == 10001
machine = {"x86_64": 62, "aarch64": 183}[os.uname().machine]
for prefix in (packages, Path("/usr/local/lib/python3.13/lib-dynload"), Path("/usr/local/lib")):
    for path in prefix.glob("*.so*") if prefix == Path("/usr/local/lib") else prefix.rglob("*.so*"):
        if path.is_file():
            with path.open("rb") as stream:
                if stream.read(4) == b"\x7fELF":
                    checks.append(path)
for path in checks:
    with path.open("rb") as stream:
        header = stream.read(20)
    assert header[:6] == b"\x7fELF\x02\x01" and int.from_bytes(header[18:20], "little") == machine, path
    env = {"LD_LIBRARY_PATH": str(lite)} if path.is_relative_to(lite) else None
    report = check_output(["ldd", path], env=env, text=True)
    assert "not found" not in report, (path, report)
print(f"Runtime inventory and {len(checks)} ELF dependency checks passed.")

"""Select the files that are copied into the Debian runtime stage."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/runtime")
PYTHON = Path("/usr/local")
PACKAGES = Path("/packages")
NOTICES = ROOT / "usr/share/licenses/hybridsearch"

EXCLUDED_NAMES = {
    "__pycache__",
    "tests",
    "test",
    "benchmarks",
    "include",
    "ensurepip",
    "idlelib",
    "tkinter",
    "turtledemo",
    "venv",
    "direct_url.json",
    "INSTALLER",
    "REQUESTED",
}
EXCLUDED_PREFIXES = {
    "numpy/distutils",
    "numpy/f2py",
    "onnxruntime/backend",
    "onnxruntime/datasets",
    "onnxruntime/quantization",
    "onnxruntime/tools",
    "onnxruntime/training",
    "onnxruntime/transformers",
}
EXCLUDED_SUFFIXES = {".a", ".c", ".h", ".pyc", ".pyo", ".pyi", ".ipynb", ".onnx"}
EXTERNAL_LIBRARIES = (
    "libbz2.so.1.0",
    "libcrypto.so.3",
    "libdb-5.3.so",
    "libffi.so.8",
    "libgdbm.so.6",
    "libncursesw.so.6",
    "libpanelw.so.6",
    "libreadline.so.8",
    "libsqlite3.so.0",
    "libssl.so.3",
    "libtinfo.so.6",
)
WHEEL_NOTICES = {
    "flatbuffers": "flatbuffers.txt",
    "milvus_lite": "milvus-lite.txt",
    "tokenizers": "tokenizers.txt",
    "tqdm": "tqdm.txt",
}


def copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(source, destination)


def selected(path: Path) -> bool:
    return (
        not EXCLUDED_NAMES.intersection(path.parts)
        and path.suffix not in EXCLUDED_SUFFIXES
        and not any(path.is_relative_to(prefix) for prefix in EXCLUDED_PREFIXES)
    )


def main() -> None:
    library = Path("usr/local/lib/python3.13")
    for item in ("bin/python3.13", "lib/libpython3.13.so.1.0"):
        copy(PYTHON / item, ROOT / "usr/local" / item)
    stdlib = Path("/") / library
    for path in stdlib.rglob("*"):
        relative = path.relative_to(stdlib)
        if (
            path.is_file()
            and relative.parts[0] != "site-packages"
            and not path.name.startswith(("_test", "_ctypes_test", "_tkinter"))
            and selected(relative)
        ):
            copy(path, ROOT / library / relative)
    copy(stdlib / "LICENSE.txt", NOTICES / "CPython.txt")

    for path in PACKAGES.rglob("*"):
        relative = path.relative_to(PACKAGES)
        if path.is_file() and relative.parts[0] not in {"bin", "share", "isympy.py"} and selected(relative):
            copy(path, ROOT / "opt/hybridsearch" / relative)
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        copy(Path("/notices") / name, NOTICES / name)
    shutil.copytree("/notices/linux", NOTICES / "native")
    for name in ("milvus-lite", "knowhere", "gflags", "glog", "double-conversion", "onetbb"):
        copy(Path("/notices/supplemental") / f"{name}.txt", NOTICES / "native" / f"{name}.txt")

    for info in PACKAGES.glob("*.dist-info"):
        name = info.name.split("-")[0]
        dest = NOTICES / "wheels" / name
        with (info / "RECORD").open(newline="", encoding="utf-8") as record:
            for row in csv.reader(record):
                source = PACKAGES / row[0]
                if (
                    source.is_file()
                    and source.resolve().is_relative_to(PACKAGES)
                    and re.search(r"licen[cs]e|notice|copying", source.name, re.I)
                ):
                    copy(source, dest / source.relative_to(PACKAGES))
        if not dest.exists():
            copy(Path("/notices/supplemental") / WHEEL_NOTICES[name], dest / "LICENSE.txt")

    receipts = {}
    for filename in EXTERNAL_LIBRARIES:
        (source,) = Path("/lib").glob(f"*-linux-gnu/{filename}")
        copy(source, ROOT / "usr/local/lib" / filename)
        alternate = Path("/usr") / source.relative_to("/")
        owners = subprocess.check_output(["dpkg-query", "-S", "*/" + filename], text=True)
        owners = next(line for line in owners.splitlines() if line.endswith((str(source), str(alternate))))
        owner = owners.partition(": ")[0]
        version = subprocess.check_output(["dpkg-query", "-W", "-f=${Version}", owner], text=True)
        name = owner.split(":")[0]
        copy(Path(f"/usr/share/doc/{name}/copyright"), NOTICES / "debian" / f"{name}.txt")
        receipts[filename] = {"deb": name, "version": version}
    (NOTICES / "copied-debian-libraries.json").write_text(json.dumps(receipts, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

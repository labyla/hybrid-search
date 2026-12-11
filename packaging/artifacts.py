"""Build and independently verify release archives. Run with Python 3.13."""

from __future__ import annotations

import argparse
import email
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import tomllib

PACKAGING = Path(__file__).resolve().parent
REPO = PACKAGING.parent
NOTICE = PACKAGING / "notices"
UPSTREAM_SHA = "9cc2d70ad467692cc32102b240724ada4e969969"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


MODEL = read_json(PACKAGING / "model-manifest.json")
BASELINE_MODEL = read_json(REPO / "evaluation/baseline/upstream-9cc2d70-macos-arm64.json")["model"]
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
MODEL_BUNDLE = f"bge-m3-int8-{MODEL['revision']}"
WHEEL = f"hybridsearch-{VERSION}-py3-none-any.whl"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as stream:
        shutil.copyfileobj(response, stream)


def model_assets(destination: Path, source: Path | None, manifest: dict) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["files"].items():
        target = destination / name
        if target.is_file() and fingerprint(target) == expected:
            continue
        with tempfile.TemporaryDirectory(dir=destination) as tmp:
            incoming = Path(tmp) / name
            if source is None:
                download(f"https://huggingface.co/{manifest['id']}/resolve/{manifest['revision']}/{name}", incoming)
            else:
                shutil.copyfile(source / name, incoming)
            if fingerprint(incoming) != expected:
                raise ValueError(f"Model asset failed integrity check: {name}")
            incoming.replace(target)


def model_tag() -> str:
    return f"model-bge-m3-int8-{MODEL['revision']}"


def release_notes(tag: str) -> str:
    if tag != f"v{VERSION}" or not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError(f"Tag {tag!r} does not match package version {VERSION}")
    sections = re.split(r"^## ", (REPO / "CHANGELOG.md").read_text(encoding="utf-8"), flags=re.M)
    for section in sections[1:]:
        title, _, body = section.partition("\n")
        if title.split()[0] == VERSION and body.strip():
            return body.strip()
    raise ValueError(f"Missing CHANGELOG entry for {VERSION}")


def inventory(root: Path) -> dict:
    return {
        path.relative_to(root).as_posix(): {**fingerprint(path), "executable": bool(path.stat().st_mode & 0o111)}
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def pack(root: Path, output: Path) -> None:
    with (
        output.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlink is not allowed in the archive: {path}")
            if not path.is_file():
                continue
            info = archive.gettarinfo(str(path), f"{root.name}/{path.relative_to(root).as_posix()}")
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as content:
                archive.addfile(info, content)


def unpack(archive: Path, destination: Path, name: str) -> Path:
    with tarfile.open(archive, "r:gz") as tar:
        seen = set()
        for member in tar:
            path = PurePosixPath(member.name)
            if path.parts[:1] != (name,) or ".." in path.parts or path in seen or not member.isfile():
                raise ValueError(f"Invalid archive member: {member.name}")
            seen.add(path)
        tar.extractall(destination, filter="data")  # All members above are unique regular files.
    return destination / name


def verify_wheel(wheel: Path) -> None:
    info = f"hybridsearch-{VERSION}.dist-info"
    support = {"METADATA", "WHEEL", "entry_points.txt", "RECORD", "licenses/LICENSE"}
    sources = {path.relative_to(REPO / "src").as_posix() for path in (REPO / "src/hybridsearch").rglob("*.py")}
    with zipfile.ZipFile(wheel) as archive:
        if set(archive.namelist()) != sources | {f"{info}/{name}" for name in support} or archive.testzip():
            raise ValueError("Unexpected wheel contents or corrupt archive")
        metadata = email.message_from_bytes(archive.read(f"{info}/METADATA"))
        if not (
            metadata["Name"] == "hybridsearch"
            and metadata["Version"] == VERSION
            and metadata["License-Expression"] == "MIT"
            and archive.read(f"{info}/licenses/LICENSE") == (REPO / "LICENSE").read_bytes()
        ):
            raise ValueError("Wheel metadata or license mismatch")
        if any(archive.read(name) != (REPO / "src" / name).read_bytes() for name in sources):
            raise ValueError("Wheel source does not match checkout")


def build_model(work: Path, output: Path, source: Path | None) -> None:
    root = work / MODEL_BUNDLE
    model_assets(root / "model", source, MODEL)
    write_json(root / "manifest.json", MODEL)
    shutil.copyfile(NOTICE / "bge-m3.txt", root / "LICENSE")
    (root / "NOTICE").write_text(
        f"BGE-M3 by BAAI, ONNX INT8 export by gpahal.\n"
        f"https://huggingface.co/{MODEL['base_model']}\n"
        f"https://huggingface.co/{MODEL['id']}/tree/{MODEL['revision']}\n\n"
        "Point HYBRIDSEARCH_MODEL_DIR at the model/ directory.\n",
        encoding="utf-8",
    )
    pack(root, output / f"{MODEL_BUNDLE}.tar.gz")


def verify_model(root: Path) -> None:
    files = inventory(root)
    expected = {"LICENSE", "NOTICE", "manifest.json", *(f"model/{name}" for name in MODEL["files"])}
    if set(files) != expected or read_json(root / "manifest.json") != MODEL:
        raise ValueError("Unexpected model archive contents or manifest")
    if (root / "LICENSE").read_bytes() != (NOTICE / "bge-m3.txt").read_bytes():
        raise ValueError("Model license mismatch")
    for name, attributes in MODEL["files"].items():
        if fingerprint(root / "model" / name) != attributes:
            raise ValueError(f"Model archive failed integrity check: {name}")


def model_checksums(output: Path, *, verify: bool = False) -> None:
    name = f"{MODEL_BUNDLE}.tar.gz"
    manifest = output / "SHA256SUMS"
    if {path.name for path in output.iterdir()} - {"SHA256SUMS"} != {name}:
        raise ValueError("Unexpected files in model release output directory")
    content = f"{digest(output / name)}  {name}\n"
    if verify:
        if manifest.read_text(encoding="utf-8") != content:
            raise ValueError("Model SHA256SUMS mismatch")
    else:
        manifest.write_text(content, encoding="utf-8")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=(
            "names",
            "assets",
            "baseline-assets",
            "model",
            "verify-wheel",
            "verify-model",
            "check-tag",
        ),
    )
    cli.add_argument("--out", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--tag")
    args = cli.parse_args()
    action = args.action
    if action == "names":
        print(WHEEL, MODEL_BUNDLE, model_tag(), UPSTREAM_SHA)
        return
    if action == "check-tag":
        if args.tag == model_tag():
            print(args.tag)
        else:
            print(release_notes(args.tag))
        return
    if args.out is None:
        cli.error("--out is required")
    output = args.out.resolve()
    if action == "verify-wheel":
        verify_wheel(output)
        print("Wheel contents, version and license verified.")
        return
    if action in {"assets", "baseline-assets"}:
        model_assets(output, args.source, BASELINE_MODEL if action == "baseline-assets" else MODEL)
        return
    with tempfile.TemporaryDirectory(prefix="hs-artifact-", dir="/private/tmp") as tmp:
        work = Path(tmp)
        if action == "model":
            if args.tag != model_tag():
                raise ValueError(f"Expected immutable revision tag {model_tag()}")
            output.mkdir(parents=True, exist_ok=True)
            build_model(work, output, args.source)
            model_checksums(output)
        else:
            model_checksums(output, verify=True)
            root = unpack(output / f"{MODEL_BUNDLE}.tar.gz", work, MODEL_BUNDLE)
            verify_model(root)
            print("Model archive, manifest, license and checksums verified.")


if __name__ == "__main__":
    main()

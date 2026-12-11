"""Build and independently verify release archives. Run with Python 3.13."""

from __future__ import annotations

import argparse
import csv
import email
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import tomllib
from native import audit

PACKAGING = Path(__file__).resolve().parent
REPO = PACKAGING.parent
NOTICE = PACKAGING / "notices"
UPSTREAM_SHA = "9cc2d70ad467692cc32102b240724ada4e969969"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


POLICY = read_json(PACKAGING / "runtime-allowlist.json")
CPYTHON = read_json(PACKAGING / "cpython.json")
MODEL = read_json(PACKAGING / "model-manifest.json")
BASELINE_MODEL = read_json(REPO / "evaluation/baseline/upstream-9cc2d70-macos-arm64.json")["model"]
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
SITE = Path("runtime/lib/python3.13/site-packages")
STDLIB = SITE.parent
STANDALONE = f"hybridsearch-{VERSION}-macos-arm64"
MODEL_BUNDLE = f"bge-m3-int8-{MODEL['revision']}"
WHEEL = f"hybridsearch-{VERSION}-py3-none-any.whl"
DIST_INFOS = {f"{name}-{v.format(version=VERSION)}.dist-info": name for name, v in POLICY["site_distributions"].items()}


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


def allowed_runtime(relative: Path) -> bool:
    if any(part in POLICY["excluded_directories"] for part in relative.parts):
        return False
    if relative.suffix in POLICY["excluded_suffixes"]:
        return False
    if relative in (Path("runtime/bin/python3.13"), Path("runtime/lib/libpython3.13.dylib")):
        return True
    if relative.is_relative_to(SITE):
        site_path = relative.relative_to(SITE)
        top = site_path.parts[0]
        if any(site_path.is_relative_to(excluded) for excluded in POLICY["site_excluded_subtrees"]):
            return False
        if relative.name in {"direct_url.json", "INSTALLER", "REQUESTED"}:
            return False
        return top in POLICY["site_roots"] or top in DIST_INFOS
    if relative.is_relative_to(STDLIB):
        parts = relative.relative_to(STDLIB).parts
        if len(parts) == 1:
            return (relative.suffix == ".py" and relative.name not in POLICY["stdlib_module_exclusions"]) or (
                relative.name == "LICENSE.txt"
            )
        if parts[0] == "lib-dynload" and relative.name.startswith(("_test", "_ctypes_test", "_tkinter", "xx")):
            return False
        return parts[0] in POLICY["stdlib_packages"]
    return False


def copy_allowed(source: Path, destination: Path, prefix: Path) -> None:
    for path in sorted(source.rglob("*")):
        relative = prefix / path.relative_to(source)
        if path.is_file() and allowed_runtime(relative):
            if path.is_symlink() and not path.resolve().is_relative_to(source):
                raise ValueError(f"External link in runtime inputs: {path}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            target.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)


def inventory(root: Path) -> dict:
    return {
        path.relative_to(root).as_posix(): {**fingerprint(path), "executable": bool(path.stat().st_mode & 0o111)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != root / "MANIFEST.json"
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


def licenses(root: Path, wheels: Path, python_licenses: Path) -> None:
    shutil.copytree(python_licenses, root / "licenses/cpython")
    native_licenses = root / "licenses/native"
    native_licenses.mkdir()
    for name in POLICY["native_notices"]:
        shutil.copyfile(NOTICE / name, native_licenses / name)
    for info, component in DIST_INFOS.items():
        dest = root / "licenses/wheels" / component
        dest.mkdir(parents=True)
        record = wheels / info / "RECORD"
        if not record.is_file():
            raise ValueError(f"Missing wheel metadata for {component}")
        with record.open(newline="", encoding="utf-8") as stream:
            for row in csv.reader(stream):
                relative = Path(row[0])
                if not re.search(r"licen[cs]e|notice|copying", relative.name, re.I):
                    continue
                source = wheels / relative
                if source.is_file() and source.resolve().is_relative_to(wheels):
                    target = dest / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
        if not any(path.is_file() for path in dest.rglob("*")):
            fallback = POLICY["notice_fallbacks"].get(component)
            if fallback is None:
                raise ValueError(f"No license notice for {component}")
            shutil.copyfile(NOTICE / fallback, dest / "LICENSE.txt")


def build_standalone(work: Path, python_archive: Path, wheels: Path, output: Path) -> None:
    if digest(python_archive) != CPYTHON["sha256"]:
        raise ValueError("CPython archive failed integrity check")
    source = work / "python-source"
    source.mkdir()
    subprocess.run(
        ["/usr/bin/tar", "-xf", python_archive, "-C", source, "python/install", "python/licenses"],
        check=True,
    )
    root = work / STANDALONE
    root.mkdir()
    copy_allowed(source / "python/install", root, Path("runtime"))
    copy_allowed(wheels, root, SITE)
    shutil.copyfile(PACKAGING / "launcher.sh", root / "hybridsearch")
    (root / "hybridsearch").chmod(0o755)
    shutil.copyfile(PACKAGING / "standalone-readme.txt", root / "README.txt")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(REPO / name, root / name)
    licenses(root, wheels, source / "python/licenses")
    audit(root, repair=True)
    write_json(root / "MANIFEST.json", {"files": inventory(root), "native": audit(root), "version": VERSION})
    pack(root, output / f"{STANDALONE}.tar.gz")
    write_json(output / f"{STANDALONE}.cdx.json", standalone_sbom(root))


def component(metadata: email.message.Message) -> dict:
    result = {"type": "library", "name": metadata["Name"], "version": metadata["Version"]}
    expression = metadata["License-Expression"]
    if expression:
        result["licenses"] = [{"expression": expression}]
    return result


def sbom(name: str, components: list[dict]) -> dict:
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "metadata": {"component": {"type": "application", "name": name, "version": VERSION}},
        "components": components,
    }


def standalone_sbom(root: Path) -> dict:
    components = [
        {
            "type": "application",
            "name": "CPython",
            "version": CPYTHON["version"],
            "hashes": [{"alg": "SHA-256", "content": CPYTHON["sha256"]}],
            "externalReferences": [{"type": "distribution", "url": CPYTHON["url"]}],
        }
    ]
    components.extend(
        component(email.message_from_bytes((root / SITE / name / "METADATA").read_bytes()))
        for name in sorted(DIST_INFOS)
    )
    native = read_json(root / "MANIFEST.json")["native"]
    components.extend(
        {"type": "file", "name": Path(path).name, "hashes": [{"alg": "SHA-256", "content": digest(root / path)}]}
        for path in native
        if "milvus_lite/lib/" in path
    )
    return sbom(STANDALONE, components)


def verify_standalone(root: Path, bom: Path) -> None:
    metadata = read_json(root / "MANIFEST.json")
    files = inventory(root)
    if metadata["version"] != VERSION or metadata["files"] != files:
        raise ValueError("Standalone file inventory mismatch")
    if {SITE / item for item in DIST_INFOS} != {path.relative_to(root) for path in (root / SITE).glob("*.dist-info")}:
        raise ValueError("Standalone runtime distribution set mismatch")
    for name in files:
        path = Path(name)
        if path.parts[0] == "runtime":
            if not allowed_runtime(path):
                raise ValueError(f"Unexpected runtime file: {name}")
        elif path.parts[0] == "licenses":
            if len(path.parts) < 3 or path.parts[1] not in {"cpython", "native", "wheels"}:
                raise ValueError(f"Unexpected license path: {name}")
        elif name not in {"hybridsearch", "README.txt", "LICENSE", "THIRD_PARTY_NOTICES.md"}:
            raise ValueError(f"Unexpected archive file: {name}")
    required = ("hybridsearch", "README.txt", "LICENSE", "THIRD_PARTY_NOTICES.md", "runtime/bin/python3.13")
    for name in required:
        if name not in files:
            raise ValueError(f"Missing standalone file: {name}")
    if (root / "LICENSE").read_bytes() != (REPO / "LICENSE").read_bytes():
        raise ValueError("Standalone license mismatch")
    for folder in ("cpython", "native", *[f"wheels/{name}" for name in DIST_INFOS.values()]):
        if not any(path.is_file() for path in (root / "licenses" / folder).rglob("*")):
            raise ValueError(f"Missing notices for {folder}")
    if audit(root) != metadata["native"] or read_json(bom) != standalone_sbom(root):
        raise ValueError("Standalone native inventory or SBOM mismatch")


def wheel_sbom(wheel: Path) -> dict:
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
    return sbom("hybridsearch-wheel", [component(metadata)])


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


def checksums(output: Path, *, model_only: bool, verify: bool = False) -> None:
    names = (
        [f"{MODEL_BUNDLE}.tar.gz"]
        if model_only
        else [WHEEL, f"{WHEEL}.cdx.json", f"{STANDALONE}.tar.gz", f"{STANDALONE}.cdx.json", "RELEASE_NOTES.md"]
    )
    manifest = output / "SHA256SUMS"
    if {path.name for path in output.iterdir()} - {"SHA256SUMS"} != set(names):
        raise ValueError("Unexpected files in release output directory")
    content = "".join(f"{digest(output / name)}  {name}\n" for name in sorted(names))
    if verify:
        if manifest.read_text(encoding="utf-8") != content:
            raise ValueError("Release SHA256SUMS mismatch")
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
            "cpython",
            "app",
            "model",
            "verify-wheel",
            "verify-app",
            "verify-model",
            "check-tag",
        ),
    )
    cli.add_argument("--out", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--wheels", type=Path)
    cli.add_argument("--python-archive", type=Path)
    cli.add_argument("--tag")
    args = cli.parse_args()
    action = args.action
    if action == "names":
        print(VERSION, WHEEL, STANDALONE, MODEL_BUNDLE, model_tag(), CPYTHON["version"], UPSTREAM_SHA)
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
        wheel_sbom(output)
        print("Wheel contents, version and license verified.")
        return
    if action in {"assets", "baseline-assets"}:
        model_assets(output, args.source, BASELINE_MODEL if action == "baseline-assets" else MODEL)
        return
    if action == "cpython":
        if not output.is_file():
            download(CPYTHON["url"], output)
        if digest(output) != CPYTHON["sha256"]:
            raise ValueError("CPython archive failed integrity check")
        return
    with tempfile.TemporaryDirectory(prefix="hs-artifact-", dir="/private/tmp") as tmp:
        work = Path(tmp)
        if action == "app":
            notes = release_notes(args.tag)
            (output / "RELEASE_NOTES.md").write_text(notes + "\n", encoding="utf-8")
            write_json(output / f"{WHEEL}.cdx.json", wheel_sbom(output / WHEEL))
            build_standalone(work, args.python_archive, args.wheels.resolve(), output)
            checksums(output, model_only=False)
        elif action == "model":
            if args.tag != model_tag():
                raise ValueError(f"Expected immutable revision tag {model_tag()}")
            output.mkdir(parents=True, exist_ok=True)
            build_model(work, output, args.source)
            checksums(output, model_only=True)
        elif action == "verify-app":
            checksums(output, model_only=False, verify=True)
            if read_json(output / f"{WHEEL}.cdx.json") != wheel_sbom(output / WHEEL):
                raise ValueError("Wheel SBOM mismatch")
            if (output / "RELEASE_NOTES.md").read_text(encoding="utf-8").strip() != release_notes(f"v{VERSION}"):
                raise ValueError("Release notes do not match CHANGELOG")
            root = unpack(output / f"{STANDALONE}.tar.gz", work, STANDALONE)
            verify_standalone(root, output / f"{STANDALONE}.cdx.json")
            print("Wheel, standalone archive, licenses, SBOMs and checksums verified.")
        elif action == "verify-model":
            checksums(output, model_only=True, verify=True)
            root = unpack(output / f"{MODEL_BUNDLE}.tar.gz", work, MODEL_BUNDLE)
            verify_model(root)
            print("Model archive, manifest, license and checksums verified.")


if __name__ == "__main__":
    main()

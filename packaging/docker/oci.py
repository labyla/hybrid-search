"""Verify Buildx OCI exports and combine the tested platform manifests."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
ARCHITECTURES = ("amd64", "arm64")
PROVENANCE_TYPES = {"https://slsa.dev/provenance/v0.2", "https://slsa.dev/provenance/v1"}


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def blob_path(descriptor: dict) -> Path:
    digest = descriptor["digest"]
    if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
        raise ValueError(f"Invalid digest: {digest}")
    return Path("blobs/sha256") / digest.split(":")[1]


def verify_blob(layout: Path, descriptor: dict) -> Path:
    blob = layout / blob_path(descriptor)
    if blob.stat().st_size != descriptor["size"] or digest_file(blob) != descriptor["digest"]:
        raise ValueError(f"OCI blob does not match descriptor: {blob.name}")
    return blob


def extract(archive: Path, layout: Path) -> None:
    with tarfile.open(archive, "r:*") as stream:
        names = set()
        for member in stream.getmembers():
            path = Path(member.name)
            if path in names or path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise ValueError(f"Invalid archive entry: {member.name}")
            names.add(path)
        stream.extractall(layout, filter="data")


def inspect(layout: Path, arch: str) -> tuple[dict, list[dict], int, int]:
    (top,) = json.loads((layout / "index.json").read_bytes())["manifests"]
    if top["mediaType"] != INDEX:
        raise ValueError("Buildx export has no attributed index")
    children = json.loads(verify_blob(layout, top).read_bytes())["manifests"]
    images = [item for item in children if item.get("platform", {}).get("architecture") == arch]
    (image,) = images
    if image["platform"]["os"] != "linux" or image["mediaType"] != MANIFEST:
        raise ValueError(f"Unexpected platform descriptor: {image}")
    metadata = json.loads(verify_blob(layout, image).read_bytes())
    config = json.loads(verify_blob(layout, metadata["config"]).read_bytes())
    if (config["os"], config["architecture"], config["config"]["User"]) != ("linux", arch, "10001:10001"):
        raise ValueError("Unexpected OCI config platform or user")
    compressed_bytes = uncompressed_bytes = 0
    for layer in metadata["layers"]:
        blob = verify_blob(layout, layer)
        if layer["mediaType"] != "application/vnd.oci.image.layer.v1.tar+gzip":
            raise ValueError(f"Expected a gzip-compressed release layer: {layer['mediaType']}")
        with gzip.open(blob, "rb") as stream:
            uncompressed_bytes += sum(map(len, iter(lambda: stream.read(1024 * 1024), b"")))
        compressed_bytes += layer["size"]
    predicates = set()
    for item in children:
        if item == image:
            continue
        if item.get("annotations", {}).get("vnd.docker.reference.digest") != image["digest"]:
            raise ValueError("Attestation targets a different image")
        attestation = json.loads(verify_blob(layout, item).read_bytes())
        verify_blob(layout, attestation["config"])
        for layer in attestation["layers"]:
            statement = json.loads(verify_blob(layout, layer).read_bytes())
            subjects = {subject["digest"].get("sha256") for subject in statement["subject"]}
            if image["digest"].split(":")[1] not in subjects:
                raise ValueError("In-toto statement does not identify the tested image")
            kind = statement["predicateType"]
            if kind == "https://spdx.dev/Document":
                packages = {package["name"] for package in statement["predicate"]["packages"]}
                if not {"hybridsearch", "milvus-lite", "onnxruntime", "pymilvus", "tokenizers"}.issubset(packages):
                    raise ValueError("OCI SBOM is missing search runtime packages")
            predicates.add(kind)
    if "https://spdx.dev/Document" not in predicates or predicates.isdisjoint(PROVENANCE_TYPES):
        raise ValueError(f"Missing OCI SBOM or provenance: {predicates}")
    return top, children, compressed_bytes, uncompressed_bytes


def receipt(archive: Path, arch: str, loaded: str, execution: str) -> dict:
    with tempfile.TemporaryDirectory() as work:
        layout = Path(work)
        extract(archive, layout)
        top, _, compressed_bytes, uncompressed_bytes = inspect(layout, arch)
    if top["digest"] != loaded:
        raise ValueError("Docker did not load the same OCI index digest")
    return {
        "architecture": arch,
        "execution": execution,
        "archive_sha256": digest_file(archive),
        "index_digest": loaded,
        "compressed_layer_bytes": compressed_bytes,
        "uncompressed_layer_bytes": uncompressed_bytes,
    }


def combine(inputs: Path, output: Path, *, allow_emulation: bool = False) -> str:
    output.mkdir(parents=True, exist_ok=False)
    (output / "blobs/sha256").mkdir(parents=True)
    children = []
    for arch in ARCHITECTURES:
        folder = inputs / arch
        archive = folder / "image.oci.tar"
        report = json.loads((folder / "receipt.json").read_bytes())
        accepted_runs = {"native", "emulated"} if allow_emulation else {"native"}
        if report["architecture"] != arch or report["execution"] not in accepted_runs:
            raise ValueError(f"Missing native test receipt for {arch}")
        if report["archive_sha256"] != digest_file(archive):
            raise ValueError(f"{arch} archive changed after testing")
        with tempfile.TemporaryDirectory() as work:
            layout = Path(work)
            extract(archive, layout)
            top, descriptors, _, _ = inspect(layout, arch)
            if report["index_digest"] != top["digest"]:
                raise ValueError(f"{arch} index changed after testing")
            children.extend(descriptors)
            for blob in (layout / "blobs/sha256").iterdir():
                if not (output / "blobs/sha256" / blob.name).exists():
                    shutil.copyfile(blob, output / "blobs/sha256" / blob.name)
    combined = json_bytes({"schemaVersion": 2, "mediaType": INDEX, "manifests": children})
    value = hashlib.sha256(combined).hexdigest()
    (output / "blobs/sha256" / value).write_bytes(combined)
    (output / "oci-layout").write_bytes(json_bytes({"imageLayoutVersion": "1.0.0"}))
    descriptor = {
        "mediaType": INDEX,
        "digest": "sha256:" + value,
        "size": len(combined),
        "annotations": {"org.opencontainers.image.ref.name": "verified"},
    }
    (output / "index.json").write_bytes(json_bytes({"schemaVersion": 2, "manifests": [descriptor]}))
    return descriptor["digest"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("receipt")
    record.add_argument("archive", type=Path)
    record.add_argument("arch", choices=ARCHITECTURES)
    record.add_argument("loaded")
    record.add_argument("execution", choices=("native", "emulated"))
    merge = commands.add_parser("combine")
    merge.add_argument("inputs", type=Path)
    merge.add_argument("output", type=Path)
    merge.add_argument("--allow-emulation", action="store_true", help="Local dry runs only")
    args = parser.parse_args()
    if args.command == "receipt":
        print(json.dumps(receipt(args.archive, args.arch, args.loaded, args.execution), indent=2))
    else:
        print(combine(args.inputs, args.output, allow_emulation=args.allow_emulation))

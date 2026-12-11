"""Audit and make the staging tree's Mach-O loader paths self-contained."""

from __future__ import annotations

import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

MACH_MAGIC = {
    bytes.fromhex(value) for value in ("cffaedfe", "feedfacf", "cafebabe", "bebafeca", "cafebabf", "bfbafeca")
}
SYSTEM = ("/usr/lib/", "/System/Library/")


def run(*args: str | Path) -> str:
    return subprocess.check_output(args, text=True)


def native_files(root: Path) -> list[Path]:
    binaries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                if stream.read(4) in MACH_MAGIC:
                    binaries.append(path)
    return binaries


def load_commands(binary: Path) -> list[tuple[str, str]]:
    return re.findall(
        r"^\s*cmd (LC_[A-Z_]+DYLIB|LC_RPATH)\n\s*cmdsize \d+\n\s*(?:name|path) (.*?) \(offset \d+\)",
        run("/usr/bin/otool", "-arch", "arm64", "-l", binary),
        re.MULTILINE,
    )


def audit(root: Path, *, repair: bool = False) -> dict:
    binaries = native_files(root)
    if not binaries:
        raise ValueError(f"No Mach-O files in {root}")
    by_name = defaultdict(list)
    for binary in binaries:
        by_name[binary.name].append(binary)
    report = {}
    for binary in binaries:
        arch = run("/usr/bin/lipo", "-archs", binary).split()
        if "arm64" not in arch:
            raise ValueError(f"Missing arm64 slice: {binary}")
        changed = False
        if repair and arch != ["arm64"]:
            thin = binary.with_name(binary.name + ".arm64")
            run("/usr/bin/lipo", binary, "-thin", "arm64", "-output", thin)
            thin.chmod(binary.stat().st_mode & 0o777)
            thin.replace(binary)
            changed = True
        edits = []
        dependencies = []
        for command, name in load_commands(binary):
            if command == "LC_RPATH":
                if repair:
                    edits.extend(("-delete_rpath", name))
                elif not name.startswith(SYSTEM):
                    raise ValueError(f"Unexpected runpath {name} in {binary}")
                continue
            if command == "LC_ID_DYLIB":
                target = f"@loader_path/{binary.name}"
                if name != target:
                    if not repair:
                        raise ValueError(f"Unexpected library ID {name} in {binary}")
                    edits.extend(("-id", target))
                continue
            if name.startswith(SYSTEM):
                dependencies.append(name)
                continue
            if name.startswith("@loader_path/"):
                resolved = (binary.parent / name.removeprefix("@loader_path/")).resolve()
                if resolved.is_relative_to(root) and resolved in binaries:
                    dependencies.append(name)
                    continue
            if not repair:
                raise ValueError(f"External native dependency {name} in {binary}")
            sibling = binary.with_name(Path(name).name)
            candidates = by_name[Path(name).name]
            if sibling in candidates:
                target_path = sibling
            elif len(candidates) == 1:
                target_path = candidates[0]
            else:
                raise ValueError(f"Cannot uniquely resolve {name} for {binary}: {candidates}")
            target = f"@loader_path/{os.path.relpath(target_path, binary.parent)}"
            edits.extend(("-change", name, target))
            dependencies.append(target)
        if edits:
            run("/usr/bin/install_name_tool", *edits, binary)
        if repair and (changed or edits):
            run("/usr/bin/codesign", "--force", "--sign", "-", binary)
        if not repair:
            run("/usr/bin/codesign", "--verify", "--strict", binary)
        report[binary.relative_to(root).as_posix()] = {
            "architecture": arch if not repair else ["arm64"],
            "dependencies": dependencies,
        }
    if not repair:
        for name, metadata in report.items():
            if metadata["architecture"] != ["arm64"]:
                raise ValueError(f"Unexpected architectures in {name}")
    return report

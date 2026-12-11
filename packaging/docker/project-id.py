"""Print the stable Docker project and volume identifier for a worktree."""

import argparse
import hashlib
import os
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    path = parser.parse_args().worktree.expanduser().resolve(strict=True)
    if not path.is_dir():
        parser.error("worktree must be a directory")
    name = re.sub(r"[^a-z0-9]+", "-", path.name.lower()).strip("-")[:32].rstrip("-") or "project"
    digest = hashlib.sha256(os.fsencode(os.path.normcase(path))).hexdigest()[:16]
    print(f"{name}-{digest}")


if __name__ == "__main__":
    main()

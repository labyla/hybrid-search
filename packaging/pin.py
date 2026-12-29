"""Generate the Bash installer for a verified multi-platform image."""

import re
import sys
from pathlib import Path


def pin(source, tag, digest):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag) or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise ValueError("Invalid tag or image digest")
    version = tag[1:]
    result = re.sub(r"default: [0-9]+\.[0-9]+\.[0-9]+\)", f"default: {version})", source)
    result = re.sub(r"^    version=[0-9.]+$", f"    version={version}", result, flags=re.M)
    line = f"        {version}) digest={digest} ;;"
    marker = '        *) fail "No pinned image'
    if f"        {version}) digest=" in result:
        if line not in result.splitlines():
            raise ValueError("Refusing to replace an existing pin")
        return result
    if result.count(marker) != 1:
        raise ValueError("Missing version table")
    return result.replace(marker, line + "\n" + marker)


if __name__ == "__main__":
    path, tag, digest_file = sys.argv[1:]
    print(pin(Path(path).read_text(), tag, Path(digest_file).read_text().strip()), end="")

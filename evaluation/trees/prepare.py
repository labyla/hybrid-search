"""Download and verify the ten public source snapshots. No project code is executed."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

here = Path(__file__).parent
manifest = here / "sources.json"
assert (
    hashlib.sha256(manifest.read_bytes()).hexdigest()
    == "fdb6ff52241ebcf7389ac82400802ea92689b50f813ff4bdfb8fd79a425bfba4"
)
root = Path(sys.argv[1])
config = '[indexing]\nextensions=["go","java","rs","c","cpp","cs","php","kt","ts","js"]\n'
for folder, extra in [("tree", ""), ("full", "[chunking]\ntree_sitter=true\n")]:
    (root / folder).mkdir()
    (root / folder / ".hybridsearch.toml").write_text(config + extra)
for name, (url, digest) in json.loads(manifest.read_text()).items():
    with urllib.request.urlopen("https://raw.githubusercontent.com/" + url, timeout=30) as response:
        data = response.read()
    assert hashlib.sha256(data).hexdigest() == digest, name
    for folder in ("tree", "full"):
        (root / folder / name).write_bytes(data)

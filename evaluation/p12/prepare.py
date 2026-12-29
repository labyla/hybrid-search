"""Independent CPython 3.13.13 library snapshot for query expansion and reranking."""

import sys
import sysconfig
from pathlib import Path

root = Path(sysconfig.get_paths()["stdlib"])
out = Path(sys.argv[1])
out.mkdir()
for name in [
    "json/decoder",
    "json/encoder",
    "json/scanner",
    "json/__init__",
    "configparser",
    "argparse",
    "calendar",
    "difflib",
    "gzip",
    "bz2",
    "lzma",
    "_compression",
]:
    path = Path(name + ".py")
    (out / path).parent.mkdir(exist_ok=True)
    (out / path).write_bytes((root / path).read_bytes())
(out / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n[chunking]\npython_ast=true\n')

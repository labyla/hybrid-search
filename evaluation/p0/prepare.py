"""Copy only the public sources used by the frozen evaluation."""

import hashlib
import sys
import sysconfig
from pathlib import Path

src = Path(sysconfig.get_paths()["purelib"])
out = Path(sys.argv[1])
out.mkdir()
files = [p for name in ("dotenv", "requests", "pluggy") for p in (src / name).glob("*.py")]
files.extend(src / "sympy/utilities" / p for p in ("iterables.py", "tests/test_iterables.py"))
(out / ".hybridsearch.toml").write_text('[indexing]\nextensions = ["py"]\n')
digest = hashlib.sha256()
for p in sorted(files):
    path = p.relative_to(src)
    data = p.read_bytes()
    (out / path).parent.mkdir(exist_ok=True, parents=True)
    (out / path).write_bytes(data)
    digest.update(str(path).encode() + b"\0" + data + b"\0")
sys.stdout.write(f"{len(files)} {digest.hexdigest()}\n")

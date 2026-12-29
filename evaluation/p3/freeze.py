"""Generate once on CPython 3.13.13 before running any search."""

import ast
import hashlib
import random
import shutil
import sys
import sysconfig
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
(out / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n[chunking]\npython_ast=true\n')
groups = [[] for _ in range(4)]
for f in [
    "copy.py",
    "heapq.py",
    "bisect.py",
    "colorsys.py",
    "shlex.py",
    "posixpath.py",
    "ntpath.py",
    "genericpath.py",
    "stringprep.py",
    "pprint.py",
    "html/__init__.py",
    "urllib/robotparser.py",
]:
    p = out / f
    p.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(Path(sysconfig.get_path("stdlib")) / f, p)
    sys.stderr.write(f"{f} {hashlib.sha256(p.read_bytes()).hexdigest()}\n")
    tree = ast.parse(p.read_text())
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name, n in defs.items():
        loc = f"{f}:{n.lineno}"
        groups[0].append((f"Find definition of {name} in {p.parent.name if p.name.startswith('__') else p.stem}", loc))
        doc = ast.get_docstring(n)
        if doc and len(doc.splitlines()[0]) > 24:
            groups[3].append((doc.splitlines()[0], loc))
        for c in ast.walk(n):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in defs and c.func.id != name:
                for i in [1, 2]:
                    groups[i].append(
                        (
                            f"Where does {name} call {c.func.id}" + (" and where is it defined?" if i == 2 else "?"),
                            f"{f}:{c.lineno}" + (f" {f}:{defs[c.func.id].lineno}" if i == 2 else ""),
                        )
                    )
rng = random.Random(3097)
for _kind, group in zip(["definition", "call", "pair", "behavior"], groups, strict=False):
    for _q in rng.sample(sorted(dict(group)), 25):
        sys.stdout.write("\t".join([_kind, _q, dict(group)[_q]]) + "\n")

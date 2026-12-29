"""CPython 3.13.13, deterministic program-derived call and failure questions."""

import ast
import hashlib
import random
import re
import shutil
import sys
import sysconfig
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
(out / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n[chunking]\npython_ast=true\n')
groups = {"pair": {}, "behavior": {}}
for f in [
    "inspect.py",
    "dataclasses.py",
    "functools.py",
    "pathlib/_local.py",
    "traceback.py",
    "enum.py",
    "typing.py",
    "pickle.py",
    "subprocess.py",
    "tokenize.py",
    "ast.py",
    "dis.py",
    "struct.py",
    "uuid.py",
    "platform.py",
]:
    p = out / f
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(sysconfig.get_path("stdlib")) / f, p)
    sys.stderr.write(f"{f} {hashlib.sha256(p.read_bytes()).hexdigest()}\n")
    tree = ast.parse(p.read_text())
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for n in ast.walk(tree):
        if not isinstance(n, ast.FunctionDef):
            continue
        for node in ast.walk(n):
            owner = parents.get(node)
            while owner and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parents.get(owner)
            if owner is not n:
                continue
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in defs
                and node.func.id != n.name
            ):
                target = defs[node.func.id]
                q = f"In {p.stem}, trace {n.name} to the {' '.join(target.name.strip('_').split('_'))} helper and show both call and implementation"
                groups["pair"].setdefault(q, f"{f}:{node.lineno} {f}:{target.lineno}")
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                text = " ".join(
                    s.value
                    for s in ast.walk(node.exc.args[0])
                    if isinstance(s, ast.Constant) and isinstance(s.value, str)
                )
                words = re.findall(r"[a-zA-Z]{3,}", text)
                if len(words) >= 4:
                    q = f"When does {p.stem} reject input related to {' '.join(words[:8])}?"
                    groups["behavior"].setdefault(q, f"{f}:{node.lineno}")
rng = random.Random(441)
for k, group in groups.items():
    for q in rng.sample(sorted(group), 100):
        sys.stdout.write(f"{k}\t{q}\t{group[q]}\n")

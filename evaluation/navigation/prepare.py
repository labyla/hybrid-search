"""Prepare the held-out CPython 3.13.13 packages in a new directory."""

import sys
import sysconfig
from pathlib import Path

assert sys.version_info[:3] == (3, 13, 13)
dest = Path(sys.argv[1])
dest.mkdir()
src = Path(sysconfig.get_paths()["stdlib"])
for pkg, names in {
    "email": "__init__ parser feedparser message errors utils _parseaddr _encoded_words encoders base64mime quoprimime charset header generator contentmanager",
    "asyncio": "threads runners tasks events futures base_futures base_tasks format_helpers timeouts exceptions taskgroups queues locks mixins coroutines",
    "tomllib": "__init__ _parser _re _types",
}.items():
    (dest / pkg).mkdir()
    for name in names.split():
        path = Path(pkg) / (name + ".py")
        (dest / path).write_bytes((src / path).read_bytes())
(dest / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n[chunking]\npython_ast=true\n')

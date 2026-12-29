import sys
import sysconfig
from pathlib import Path

src = Path(sysconfig.get_paths()["stdlib"])
out = Path(sys.argv[1])
out.mkdir()
for name in [
    "urllib/parse",
    "textwrap",
    "shutil",
    "tempfile",
    "fnmatch",
    "glob",
    "statistics",
    "base64",
    "csv",
    "ipaddress",
]:
    path = Path(name + ".py")
    (out / path).parent.mkdir(exist_ok=True)
    (out / path).write_bytes((src / path).read_bytes())
(out / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n')

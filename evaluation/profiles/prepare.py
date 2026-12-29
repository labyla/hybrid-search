"""Usage: prepare.py TEMP_ROOT BGE_DIR JINA_DIR E5_DIR"""

import json
import shutil
import sys
from pathlib import Path

from build import MODELS, SETS, root_for

root = Path(sys.argv[1])
for model, weights in zip(MODELS, sys.argv[2:], strict=True):
    for corpus in SETS:
        folder = root_for(root, model, corpus)
        shutil.copytree(root / corpus, folder)
        config = '[indexing]\nextensions=["py"]\n[chunking]\npython_ast=true\n'
        if corpus == "trees":
            config = (folder / ".hybridsearch.toml").read_text().split("[embedding]")[0]
        (folder / ".hybridsearch.toml").write_text(
            config + f'\n[embedding]\nprofile="{model}"\nmodel_dir={json.dumps(str(Path(weights).resolve()))}\n'
        )

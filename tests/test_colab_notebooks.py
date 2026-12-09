"""Rebuild the Colab notebooks offline from their checked-in inputs."""

import ast
import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_generator_reproduces_both_notebooks(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "scripts/build_colab_notebook.py"
    script.parent.mkdir()
    shutil.copyfile(root / "scripts" / script.name, script)
    notebooks = root / "notebooks"
    standard = notebooks / "independence_engineering_colab.ipynb"
    embedded = notebooks / "independence_engineering_colab_allinone.ipynb"

    # Use the distributed payload so a fresh checkout needs no local model or run logs.
    cells = json.loads(embedded.read_bytes())["cells"]
    loader = next("".join(c["source"]) for c in cells if "_PAYLOAD_GZ_B64 = (\n" in c["source"])
    assignment = next(
        node
        for node in ast.parse(loader).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_PAYLOAD_GZ_B64"
    )
    payload = tmp_path / "payload.json.gz"
    payload.write_bytes(base64.b64decode(ast.literal_eval(assignment.value), validate=True))

    for notebook, args in ((standard, []), (embedded, ["--embed-payload", str(payload)])):
        subprocess.run([sys.executable, str(script), *args], cwd=tmp_path, check=True)
        assert (tmp_path / "notebooks" / notebook.name).read_bytes() == notebook.read_bytes()

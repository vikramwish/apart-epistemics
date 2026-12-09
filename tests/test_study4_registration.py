"""Check the frozen Study 4 inventory against the files in this checkout."""

import hashlib
import json
from pathlib import Path


def test_registered_files_match_recorded_hashes():
    root = Path(__file__).resolve().parents[1]
    registration = json.loads((root / "configs/study4_registration.json").read_bytes())
    for path, expected in registration["artifact_sha256"].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path

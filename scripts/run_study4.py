"""Run the fixed Study 4 grid only after verifying the committed artifact manifest."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import signal
import subprocess
import sys
import threading
from pathlib import Path

from apart_epistemics.study4.runner import run

REGISTRATION = Path("configs/study4_registration.json")


def verify_registration(commit=None):
    raw = REGISTRATION.read_bytes()
    registration = json.loads(raw)
    if commit:
        subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
        if subprocess.check_output(["git", "show", f"{commit}:{REGISTRATION}"]) != raw:
            raise ValueError("Registration manifest differs from preregistration commit")
    for path, expected in registration["artifact_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Registered artifact changed: {path}")
        if (
            commit
            and hashlib.sha256(
                subprocess.check_output(["git", "show", f"{commit}:{path}"])
            ).hexdigest()
            != expected
        ):
            raise ValueError(f"Artifact not frozen in registration commit: {path}")
    environment = json.loads(Path("configs/study4_environment.json").read_text())
    if platform.python_version() != environment["python"] or any(
        importlib.metadata.version(package) != version
        for package, version in environment["packages"].items()
    ):
        raise ValueError("Runtime differs from registered environment")
    return hashlib.sha256(raw).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--prereg-commit")
    args = parser.parse_args()
    if not args.synthetic and not args.prereg_commit:
        parser.error("Live collection requires --prereg-commit")
    sha = verify_registration(args.prereg_commit)
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    result = run(
        Path("configs/study4_claims.json"),
        args.output,
        synthetic=args.synthetic,
        prereg_hash=args.prereg_commit,
        registration_sha256=sha,
        stop=stopped,
    )
    print(json.dumps(result), flush=True)
    if result["complete"]:
        subprocess.run(
            [
                sys.executable,
                "scripts/analyze_study4.py",
                str(args.output / "run.jsonl"),
                "--output",
                str(args.output / "preregistered_analysis.json"),
            ],
            check=True,
        )
        subprocess.run([sys.executable, "scripts/report_study4.py", str(args.output)], check=True)

#!/usr/bin/env python3
"""One-command reproduction of the independent Study 4 audit.

Usage:
    python audit/study4/run_audit.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent


def run_step(script_name: str) -> None:
    path = AUDIT_DIR / script_name
    print(f"==> Running {script_name} ...")
    subprocess.run([sys.executable, str(path)], check=True)


def main() -> None:
    run_step("extract_stream.py")
    run_step("verify_ground_truth.py")
    run_step("analyze_audit.py")
    run_step("make_figures.py")
    print("Audit reproduction complete.")


if __name__ == "__main__":
    main()

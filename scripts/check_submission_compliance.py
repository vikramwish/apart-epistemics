"""Automated conference submission compliance preflight (fonts, pages, metadata, anonymity).

Checks a compiled submission PDF and optional LaTeX/code directory for common
NeurIPS / ICML / ICLR / ARR desk-rejection hazards:
  1. Embedded fonts & zero Type 3 fonts (via Poppler `pdffonts`).
  2. Total / declared main-content page count vs. venue limit.
  3. PDF metadata leaks (`Author`, `Title`, etc. via `pdfinfo`).
  4. Anonymity & secret-pattern grep across source files (names, usernames, local paths, tokens).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    ("author_name", r"\bVikram\s+Viswanath\b"),
    ("collaborator_name", r"\bKevin\s+O['\u2019]Shaughnessy\b"),
    ("github_handle", r"\bvikramwish\b"),
    ("affiliation_usyd", r"\bUniversity\s+of\s+Sydney\b"),
    ("local_mac_path", r"/Users/[A-Za-z0-9._-]+"),
    ("secret_token", r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})\b"),
)
SCAN_EXTENSIONS = frozenset({".tex", ".bib", ".md", ".py", ".yaml", ".yml", ".json", ".txt"})


def parse_pdffonts_output(stdout: str) -> dict[str, Any]:
    """Parse `pdffonts` tabular output for non-embedded or Type 3 fonts."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    rows = lines[2:] if len(lines) >= 2 and lines[1].startswith("---") else lines
    fonts = []
    type3 = []
    unembedded = []
    for row in rows:
        # Format: name  type  encoding  emb sub uni object ID
        m = re.match(
            r"^(?P<name>\S+)\s+(?P<ftype>.+?)\s+(?P<enc>\S+)\s+"
            r"(?P<emb>yes|no)\s+(?P<sub>yes|no)\s+(?P<uni>yes|no)\s+\d+\s+\d+$",
            row.strip(),
        )
        if not m:
            continue
        info = {k: v.strip() for k, v in m.groupdict().items()}
        fonts.append(info)
        if info["ftype"].lower() == "type 3":
            type3.append(info["name"])
        if info["emb"].lower() != "yes":
            unembedded.append(info["name"])
    return {
        "n_fonts": len(fonts),
        "type3_fonts": type3,
        "unembedded_fonts": unembedded,
        "ok": len(type3) == 0 and len(unembedded) == 0,
    }


def parse_pdfinfo_output(stdout: str) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def scan_text_for_patterns(
    text: str,
    patterns: tuple[tuple[str, str], ...] = DEFAULT_FORBIDDEN_PATTERNS,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pat in patterns:
            if re.search(pat, line, flags=re.IGNORECASE):
                hits.append({"label": label, "line": line_no, "snippet": line.strip()[:120]})
    return hits


def run_compliance_check(
    pdf_path: Path,
    *,
    source_dir: Path | None = None,
    max_content_pages: int = 9,
    declared_content_pages: int | None = None,
    require_anonymous: bool = True,
    extra_patterns: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Run all automated submission compliance checks and return a structured report."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    patterns = DEFAULT_FORBIDDEN_PATTERNS + extra_patterns
    failures: list[str] = []
    warnings: list[str] = []

    # 1. Fonts via pdffonts
    pf_proc = subprocess.run(
        ["pdffonts", str(pdf_path)], capture_output=True, text=True, check=False
    )
    font_res = (
        parse_pdffonts_output(pf_proc.stdout)
        if pf_proc.returncode == 0
        else {"ok": False, "error": pf_proc.stderr.strip()}
    )
    if not font_res.get("ok"):
        failures.append(
            f"Font check failed: type3={len(font_res.get('type3_fonts', []))}, "
            f"unembedded={len(font_res.get('unembedded_fonts', []))}"
        )

    # 2. Metadata & total page count via pdfinfo
    pi_proc = subprocess.run(
        ["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=False
    )
    meta = parse_pdfinfo_output(pi_proc.stdout) if pi_proc.returncode == 0 else {}
    total_pages = int(meta["Pages"]) if meta.get("Pages", "").isdigit() else None
    author_field = meta.get("Author", "")
    if (
        require_anonymous
        and author_field
        and author_field.lower() not in ("anonymous", "anonymous author(s)", "")
    ):
        failures.append(f"PDF metadata Author field is non-anonymous: {author_field!r}")

    if declared_content_pages is not None and declared_content_pages > max_content_pages:
        failures.append(
            f"Declared main content pages ({declared_content_pages}) > limit ({max_content_pages})"
        )
    elif declared_content_pages is None:
        warnings.append(
            "Pass --content-pages <N> after manually counting main content pages before References."
        )

    # 3. Source directory anonymity & secret scan
    source_hits: dict[str, list[dict[str, Any]]] = {}
    if require_anonymous and source_dir is not None and source_dir.exists():
        for p in sorted(source_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in SCAN_EXTENSIONS:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            hits = scan_text_for_patterns(content, patterns)
            if hits:
                source_hits[str(p.relative_to(source_dir))] = hits
        if source_hits:
            total_h = sum(len(v) for v in source_hits.values())
            failures.append(
                f"Anonymity/secret scan found {total_h} hit(s) across {len(source_hits)} file(s)"
            )

    return {
        "pdf": str(pdf_path),
        "total_pages": total_pages,
        "declared_content_pages": declared_content_pages,
        "max_content_pages": max_content_pages,
        "page_size": meta.get("Page size"),
        "pdf_author": author_field,
        "require_anonymous": require_anonymous,
        "fonts": font_res,
        "source_hits": source_hits,
        "warnings": warnings,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--max-content-pages", type=int, default=9)
    parser.add_argument("--content-pages", type=int)
    parser.add_argument("--allow-non-anonymous", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    report = run_compliance_check(
        args.pdf,
        source_dir=args.source_dir,
        max_content_pages=args.max_content_pages,
        declared_content_pages=args.content_pages,
        require_anonymous=not args.allow_non_anonymous,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

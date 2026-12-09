"""Build and verify clean release artifacts for Paper C (Mad in Herds).

Produces inside `reports/manuscript/release/`:
  - `mad-in-herds-preprint.pdf`       : verified XeLaTeX preprint PDF (arXiv / Apart Research)
  - `mad-in-herds-arxiv.tar.gz`       : self-contained arXiv source bundle with `00README.json`
  - `mad-in-herds-workshop-anon.pdf`  : full double-blind anonymized PDF for workshop submission
  - `mad-in-herds-workshop-anon.tar.gz`: anonymized LaTeX source bundle
  - `compliance_preprint.json`        : automated font/page/metadata preflight report
  - `compliance_workshop_anon.json`   : strict double-blind anonymity + font/secret report
  - `SHA256SUMS.txt`                  : cryptographic checksums for every release artifact

Verifies `mad-in-herds-arxiv.tar.gz` by extracting into an isolated temporary directory
and compiling cleanly from scratch with `xelatex` (checking zero warnings / box issues).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = HERE / "release"
ANON_DIR = HERE / "workshop_anon"

ARXIV_FILES = [
    "main.tex",
    "sensitivity_table.tex",
    "recovery_summary.tex",
    "study2_tasks_table.tex",
    "fig0.pdf",
    "fig1.pdf",
    "fig2.pdf",
    "fig3.pdf",
    "fig4.pdf",
    "fig5.pdf",
    "fonts/OldStandard-Regular.otf",
    "fonts/OldStandard-Italic.otf",
    "fonts/OldStandard-Bold.otf",
    "fonts/OldStandard-BoldItalic.otf",
    "fonts/OldStandard-Math.otf",
    "fonts/NOTICES.txt",
    "fonts/README",
    "fonts/AUTHORS.md",
]

README_JSON = {
    "process": {
        "compiler": "xelatex",
    },
    "sources": [
        {
            "filename": "main.tex",
            "usage": "toplevel",
        }
    ],
}

LOG_ISSUE_RE = re.compile(
    r"(Warning|Error|Overfull|Underfull|Missing character|undefined)",
    flags=re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_deterministic_tarball(stage_dir: Path, out_tar: Path) -> None:
    """Create a clean, portable gzip tarball without macOS extended attributes."""
    with tarfile.open(out_tar, "w:gz", format=tarfile.USTAR_FORMAT) as tf:
        for p in sorted(stage_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(stage_dir).as_posix()
            info = tf.gettarinfo(str(p), arcname=rel)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 1765238400  # 2026-12-09 00:00:00 UTC
            with p.open("rb") as fh:
                tf.addfile(info, fh)


def verify_isolated_compile(tar_path: Path, toplevel: str = "main.tex") -> dict[str, object]:
    """Extract tarball into a clean temp dir and compile twice with xelatex."""
    with tempfile.TemporaryDirectory(prefix="arxiv_verify_") as td:
        tmp = Path(td)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp, filter="data")
        for run_idx in (1, 2, 3):
            proc = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", toplevel],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                tail = "\n".join(proc.stdout.splitlines()[-40:])
                raise RuntimeError(
                    f"Isolated xelatex run {run_idx} failed for {tar_path.name}:\n{tail}"
                )
        log_text = (tmp / toplevel.replace(".tex", ".log")).read_text(errors="ignore")
        issues = [
            ln
            for ln in log_text.splitlines()
            if (
                LOG_ISSUE_RE.search(ln)
                and "rerunfilecheck" not in ln.lower()
                and "error_context" not in ln.lower()
                and "package" not in ln.lower()
            )
            or (
                "LaTeX Warning:" in ln
                or "Overfull \\" in ln
                or "Underfull \\" in ln
                or "Missing character:" in ln
            )
        ]
        # Filter benign file paths printed by TeX containing words like "error"
        real_issues = [
            ln
            for ln in issues
            if any(
                tok in ln
                for tok in (
                    "Warning:",
                    "Overfull \\",
                    "Underfull \\",
                    "Missing character:",
                    "! ",
                    "Undefined control sequence",
                    "multiply-defined",
                )
            )
        ]
        pdf_out = tmp / toplevel.replace(".tex", ".pdf")
        pi = subprocess.check_output(["pdfinfo", str(pdf_out)], text=True)
        pf = subprocess.check_output(["pdffonts", str(pdf_out)], text=True)
        pages_m = re.search(r"^Pages:\s+(\d+)", pi, flags=re.M)
        pages = int(pages_m.group(1)) if pages_m else -1
        font_rows = pf.splitlines()[2:]
        type3 = sum("Type 3" in r for r in font_rows)
        unemb = sum(" no " in r for r in font_rows)
        if real_issues or type3 or unemb:
            raise RuntimeError(
                f"Isolated build quality check failed for {tar_path.name}: "
                f"issues={real_issues[:10]}, type3={type3}, unembedded={unemb}"
            )
        return {
            "tarball": tar_path.name,
            "size_bytes": tar_path.stat().st_size,
            "pages": pages,
            "fonts_embedded": len(font_rows),
            "type3_fonts": type3,
            "unembedded_fonts": unemb,
            "warnings": 0,
        }


def anonymize_tex(tex: str) -> str:
    """Produce a strict double-blind workshop version of `main.tex`."""
    replacements = [
        (
            r"\fancyhead[R]{\small\color{gray}{\addfontfeature{LetterSpace=5}"
            r"\textsc{Preprint \textperiodcentered{} Apart Research}}}",
            r"\fancyhead[R]{\small\color{gray}{\addfontfeature{LetterSpace=5}"
            r"\textsc{Anonymous Submission}}}",
        ),
        (
            r"pdfauthor={Vikram Viswanath},pdfsubject={Preprint, December 2026}",
            r"pdfauthor={Anonymous},pdfsubject={Anonymous Workshop Submission}",
        ),
        (
            r"\author{\large Vikram Viswanath\\[1pt] \normalsize University of Sydney\\[2pt] "
            r"\normalsize With Apart Research\thanks{Experiments conducted during the "
            r"AI$\times$Epistemics Research Sprint (13--16 November 2026); offline mathematical, "
            r"statistical and bibliographic verification completed December 2026 with no "
            r"additional model calls.}}",
            r"\author{\large Anonymous Author(s)\\[1pt] "
            r"\normalsize Affiliation withheld for double-blind review}",
        ),
        (
            r"\date{\vspace{-0.7em}\small\color{gray} "
            r"Preprint \textperiodcentered{} Revised December 2026\vspace{-2.5em}}",
            r"\date{\vspace{-0.7em}\small\color{gray} Under double-blind review\vspace{-2.5em}}",
        ),
        (
            r"at \url{https://github.com/vikramwish/apart-epistemics} (Appendix~\ref{app:code})",
            r"in the anonymised supplementary archive (Appendix~\ref{app:code})",
        ),
        (
            r"at \url{https://github.com/vikramwish/apart-epistemics} "
            r"(remote branch \texttt{numeric-question-bank})",
            r"in the anonymised code and data supplement "
            r"(original branch identifiers withheld for review)",
        ),
        (
            r"\section*{Author Contributions}"
            "\n"
            r"V.V.\ designed the study, built the harness and diagnostics, ran all experiments "
            r"and audits, and wrote the paper."
            "\n\n"
            r"\section*{Acknowledgments}"
            "\n"
            r"Kevin O'Shaughnessy contributed harness code during the sprint: numeric parsing, "
            r"provider backends and retries, concurrency and budget handling, command-line run "
            r"options, and the H4 slope computation.",
            r"\section*{Author Contributions}"
            "\n"
            r"Withheld for double-blind review; will be restored in the camera-ready version.",
        ),
        (
            r"during the AI$\times$Epistemics Research Sprint (13--16 November 2026)",
            r"in November 2026",
        ),
        (
            r"(\path{propaganda-eval/}) is archived outside",
            r"(outside the scope of this study) is archived outside",
        ),
        (
            r"The author remains responsible",
            r"The authors remain responsible",
        ),
    ]
    out = tex
    for old, new in replacements:
        if old not in out:
            raise ValueError(f"Anonymization target not found:\n{old}")
        out = out.replace(old, new)
    # Short git identifiers point at the public repository. Leave 64-character digests.
    for commit in ("9ccd457", "3a6294c", "5ad9f34", "3d41492", "d09862d", "b5b91ce"):
        token = r"\texttt{" + commit + "}"
        if token not in out:
            raise ValueError(f"Anonymous redaction target not found: {commit}")
        out = out.replace(token, r"\texttt{withheld}")
    if "replication-2025" not in out:
        raise ValueError("Anonymous branch target not found: replication-2025")
    out = out.replace("numeric-question-bank", "withheld-branch")
    out = out.replace("replication-2025", "withheld-branch")
    for commit in ("9ccd457", "3a6294c", "5ad9f34", "3d41492", "d09862d", "b5b91ce"):
        if r"\texttt{" + commit + "}" in out:
            raise ValueError(f"Commit identifier survived anonymization: {commit}")
    # Remove any residual short commit hashes referencing the author's named branches if desired?
    # Leave SHA-256 data digests intact (non-identifying content hashes).
    return out


def main() -> None:
    RELEASE.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy verified preprint PDF
    preprint_src = HERE / "main.pdf"
    preprint_dst = RELEASE / "mad-in-herds-preprint.pdf"
    shutil.copy2(preprint_src, preprint_dst)

    # 2. Build arXiv source tarball (no build artifacts, no PDF inside)
    arxiv_tar = RELEASE / "mad-in-herds-arxiv.tar.gz"
    with tempfile.TemporaryDirectory(prefix="arxiv_stage_") as td:
        stage = Path(td)
        for rel in ARXIV_FILES:
            src = HERE / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing required arXiv file: {src}")
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (stage / "00README.json").write_text(
            json.dumps(README_JSON, indent=2) + "\n", encoding="utf-8"
        )
        make_deterministic_tarball(stage, arxiv_tar)

    arxiv_check = verify_isolated_compile(arxiv_tar, "main.tex")

    # 3. Build double-blind anonymous workshop source + PDF + tarball
    anon_tex = anonymize_tex((HERE / "main.tex").read_text(encoding="utf-8"))
    (ANON_DIR / "main_anon.tex").write_text(anon_tex, encoding="utf-8")

    anon_tar = RELEASE / "mad-in-herds-workshop-anon.tar.gz"
    with tempfile.TemporaryDirectory(prefix="anon_stage_") as td:
        stage = Path(td)
        for rel in ARXIV_FILES:
            if rel == "main.tex":
                continue
            src = HERE / rel
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (stage / "main.tex").write_text(anon_tex, encoding="utf-8")
        (stage / "00README.json").write_text(
            json.dumps(README_JSON, indent=2) + "\n", encoding="utf-8"
        )
        make_deterministic_tarball(stage, anon_tar)

        # Compile anonymous PDF cleanly inside staging dir
        for _ in (1, 2, 3):
            subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=stage,
                capture_output=True,
                text=True,
                check=True,
            )
        shutil.copy2(stage / "main.pdf", RELEASE / "mad-in-herds-workshop-anon.pdf")

    anon_check = verify_isolated_compile(anon_tar, "main.tex")

    # 4. Run check_submission_compliance.py on both PDFs
    py = sys.executable
    checker = ROOT / "scripts/check_submission_compliance.py"
    subprocess.run(
        [
            py,
            str(checker),
            "--pdf",
            str(preprint_dst),
            "--allow-non-anonymous",
            "--max-content-pages",
            "10",
            "--content-pages",
            "10",
            "--json-out",
            str(RELEASE / "compliance_preprint.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            py,
            str(checker),
            "--pdf",
            str(RELEASE / "mad-in-herds-workshop-anon.pdf"),
            "--source-dir",
            str(ANON_DIR),
            "--max-content-pages",
            "10",
            "--content-pages",
            "10",
            "--json-out",
            str(RELEASE / "compliance_workshop_anon.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # Extra double-blind check: scan extracted text of anonymous PDF for Apart / author / GitHub
    anon_txt = subprocess.check_output(
        ["pdftotext", str(RELEASE / "mad-in-herds-workshop-anon.pdf"), "-"], text=True
    )
    leak_pats = [
        r"\bVikram\b",
        r"\bViswanath\b",
        r"\bShaughnessy\b",
        r"\bvikramwish\b",
        r"University\s+of\s+Sydney",
        r"Apart\s+Research",
        r"github\.com/vikramwish",
        r"/Users/",
    ]
    leaks = [p for p in leak_pats if re.search(p, anon_txt, flags=re.I)]
    if leaks:
        raise RuntimeError(f"Anonymous PDF text leak detected: {leaks}")

    # 5. Write SHA256SUMS.txt
    sum_files = [
        "mad-in-herds-preprint.pdf",
        "mad-in-herds-arxiv.tar.gz",
        "mad-in-herds-workshop-anon.pdf",
        "mad-in-herds-workshop-anon.tar.gz",
        "compliance_preprint.json",
        "compliance_workshop_anon.json",
    ]
    sums = [f"{sha256_file(RELEASE / name)}  {name}" for name in sum_files]
    (RELEASE / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    summary = {
        "arxiv_isolated_compile": arxiv_check,
        "workshop_anon_isolated_compile": anon_check,
        "anon_pdf_text_leaks": leaks,
        "sha256": {name: sha256_file(RELEASE / name) for name in sum_files},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

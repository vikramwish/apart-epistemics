"""Tests for scripts/check_submission_compliance.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_submission_compliance", Path("scripts/check_submission_compliance.py")
)
assert spec is not None
assert spec.loader is not None
csc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(csc)


def test_parse_pdffonts_detects_type3_and_unembedded():
    clean = (
        "name type encoding emb sub uni object ID\n"
        "------------------------------------\n"
        "ABC+DejaVuSerif CID TrueType Identity-H yes yes yes 10 0\n"
        "DEF+OldStandard-Regular CID Type 0C Identity-H yes yes yes 11 0\n"
    )
    res_clean = csc.parse_pdffonts_output(clean)
    assert res_clean["ok"] is True
    assert res_clean["n_fonts"] == 2

    dirty = (
        "name type encoding emb sub uni object ID\n"
        "------------------------------------\n"
        "ABC+OldStandard Type 3 Custom yes yes yes 12 0\n"
        "DEF+Helvetica Type 1 Standard no no no 13 0\n"
    )
    res_dirty = csc.parse_pdffonts_output(dirty)
    assert res_dirty["ok"] is False
    assert res_dirty["type3_fonts"] == ["ABC+OldStandard"]
    assert res_dirty["unembedded_fonts"] == ["DEF+Helvetica"]


def test_scan_text_for_anonymity_and_secret_leaks():
    text = (
        "Anonymous Author(s)\n"
        "Code: https://github.com/vikramwish/apart-epistemics\n"
        "Path: /Users/exampleuser/repo\n"
    )
    hits = csc.scan_text_for_patterns(text)
    labels = {h["label"] for h in hits}
    assert labels == {"github_handle", "local_mac_path"}

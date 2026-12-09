# Study 3 audit addendum

The original raw data, labels and primary results are retained. The complete audit
and new diagnostic figure are in `../study3-audit/REPORT.md` and its accompanying
JSON/provenance files. That report is a second implementation by the same assistant,
not an independent human review.

The central interpretation is a Brier improvement without majority-verdict recovery.
From misleading consensus to misleading consensus plus two-sided critique, Brier
falls by 0.03276, but majority accuracy falls from 49.38% to 46.56%. Probabilities
rise for both labels. The baseline rejects true-labelled claims in 159/160
family-by-claim panels; GLM drives most of the pooled critique benefit.

One source truth conflicts with primary records: Starlink launches are recorded as
123 in the bank, whereas the reviewed SpaceX prospectus and McDowell catalog give
122. Three other tasks require definition qualifications. Original labels are not
silently repaired. Excluding the contradicted task, or all four qualified tasks,
leaves the H1/H2/H3/H5 significance pattern unchanged; H4 and H6 remain unsupported.
The all-zero Gemma baseline, temporal confusion, rounding ambiguity, prompt-package
confounds and post-interim stopping-rule amendment remain substantive limitations.

Study 4 is a separate prospective experiment with explicit dates, supplied-evidence
and recall modes, new attributed claims, matched critique wording and a fixed
sample. Its eventual results must not replace or retroactively preregister Study 3.

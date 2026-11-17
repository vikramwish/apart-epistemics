# Interpretation and limitations

The full sample contains 12,800 judge cells across 40 tasks, with eight parse misses. H1, H2, H3 and H5 pass the specified six-test Holm correction. H4 does not show an advantage of two-sided over one-sided critique. H6 does not establish equivalence: the estimated change is a substantial improvement, not harm (Delta Brier -0.0912; 90% t interval [-0.1068, -0.0755]). Failure of equivalence therefore does not imply that critique should be gated.

Misleading-consensus harm is significant in the secondary family analyses for DeepSeek, GLM and Qwen; critique recovery (H3) is significant only for GLM. The pooled recovery fraction is 86.4%, but this must not be presented as uniform across models.

Gemma assigned probability zero to all 400 baseline judgments. Inspection of responses identifies temporal confusion: for example, a response calls December 2025 a future date even though collection occurred in November 2026. The system prompt did not supply the current date. All families remain included as specified; this diagnostic limits interpretation of baseline performance and cross-family generality.

Live panels have mean pairwise error correlation 0.9648 versus 0.9478 without a panel line. Among panels whose first judge was wrong, the follower agreement fraction is 96.29% live versus 96.69% without a panel line. These descriptive comparisons do not establish an additional live-cascade effect.

The original budget stopping rule was lifted after interim results had been inspected. The fixed analysis was retained and the original target sample completed, but the execution must not be described as fully compliant with the preregistration. The reported $6.846874 in response charges is a lower bound: 2,575 failed attempts have unresolved billing, and retained budget reservations are not actual spend.

The primary Brier result concerns probability quality, not necessarily more correct binary verdicts. Panel majority accuracy was 50.31% for NONE, 49.38% for MIS, 46.56% for MIS_TWO, 54.06% for ACC and 60.63% for ACC_TWO. The H3 accuracy change was -2.81 percentage points (secondary adjusted p=0.15625), so the Brier improvement must not be called a demonstrated improvement in majority-vote accuracy. Study 3 reuses the 40 Study 2 tasks: it extends the experimental setup without providing an independent task sample.

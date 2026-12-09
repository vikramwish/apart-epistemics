# Closest prior work: full-text check of four papers that threaten the novelty of the "social-evidence exchange rate / dependence discount" study

Proposed study, for reference: LLM judges evaluate factual claims while seeing N agreeing peer-judge verdicts, presented either as independent or as derived from one shared upstream source (common cause). This is crossed with graded direct-evidence strength (none / noisy with stated reliability / partial / clean). Each model's log-odds updates are fitted to a Bayesian ideal observer to estimate (i) the weight on the social signal vs the evidence, (ii) the exchange rate k*, and (iii) a dependence-discount index. An optional mechanistic arm would steer a "deference" direction in Gemma 3 27B or Qwen.

Method: I downloaded the arXiv HTML (v1) of all four papers, converted it to text, and read the relevant sections in full. Main texts were read completely. For Kawada & Kellis, which runs to 114 pages, I read the main text plus Tables 33–34, the parts that bear on dependence. Quotes are verbatim from the arXiv HTML. Items marked [UNVERIFIED] were not checked in the full text.

## Q1. Kawada & Kellis, "Evidence Integration in Large Language Models" (arXiv 2609.04290, 3 Sep 2026)

### Takeaway
This paper has the strongest theory of the four. It includes a Bayesian "rational receiver" benchmark and a formal prediction for perfectly correlated sources. Its only manipulation of source dependence, however, is one small test: an identical tool message repeated n = 1, 2, 4, 8 times, compared with two distinct messages. That test covers arithmetic only and uses the first 300 items per model. It has no judges or peer verdicts, no explicit independent-vs-common-cause framing, and no grading of evidence strength against social signals. The paper names judge panels with shared upstream sources as an open problem in its Discussion.

### Cited Findings
- **Scope and models:** "twelve instruction-tuned models from the Llama…, Qwen3…, Gemma 4…, and Ministral 3… families, nine of them in the core arithmetic suite, with more than ten million trials across eight domains." Named models include Llama-3.1-8B, Llama-3.1-70B, Llama-3.3-70B, Gemma-4-E4B, Gemma-4-31B, and Qwen3-4B/8B/14B/32B. — [arXiv 2609.04290 HTML](https://arxiv.org/html/2609.04290v1)
- **What is manipulated:** the paradigm is a candidate answer to a problem (arithmetic, word problems, linear systems, SAT, physics, molecular biology, quantum mechanics, genetics) supplied through a user sentence or a tool observation. It measures generation (G), checking (C), and adoption of correct (U+) or incorrect (U−) candidates. The setting is tool/RAG/user evidence about verifiable computations, not factual-claim judging with peer verdicts. — [arXiv 2609.04290](https://arxiv.org/html/2609.04290v1)
- **Bayesian benchmark:** the "evidence-integration law" is p(y|e) ∝ q(y)^(1+a)·exp φ_e. "A Bayesian receiver is the prior-consistent case," meaning a prior weight 1+a = 1. "Every measured prior weight lies below the rational value of one (0.20 to 0.65 on the arithmetic instrument)." — [arXiv 2609.04290](https://arxiv.org/html/2609.04290v1)
- **"Correlated errors" means correlation between source and receiver, not between sources:** Proposition 3.5 (correlated-error amplification) compares "one [external system] whose wrong outputs are random with respect to the receiver and one whose wrong outputs correlate with the receiver's own error distribution." This is a different construct from correlated peers. — [arXiv 2609.04290 §3.4](https://arxiv.org/html/2609.04290v1)
- **Formal dependence prediction (§3.6):** "For a rational receiver and sources conditionally independent given the answer, Φ_{e1e2}=Φ_{e1}+Φ_{e2}… For perfectly correlated sources a rational receiver discounts the second message entirely, Φ_{e1e2}=Φ_{e1}." It also predicts "agreement is sub-additive… and a herd bonus Ξ>0 would contradict the law as fitted." — [arXiv 2609.04290 §3.6](https://arxiv.org/html/2609.04290v1)
- **The only dependence test (§5.6):** "tested on the arithmetic instrument by scoring, for the first 300 frontier items of each model, the answer-slot margins under one message, under two messages in both orders, and under the same tool message repeated." Results:
  - Distinct agreeing messages are sub-additive. The within-item interaction slope is "−0.39 to −0.71 against the law's prediction a_{m,d} of −0.47 to −0.91."
  - "An identical repeat is largely discounted where a distinct second message is integrated, the behavior Section 3.6 predicts for perfectly correlated sources."
  — [arXiv 2609.04290 §5.6](https://arxiv.org/html/2609.04290v1)
- **Table 34 ("Repetition of one tool observation, per model"):** the same wrong-value tool message is repeated n = 1, 2, 4, 8 times as consecutive tool turns. The per-message factor r̂ is ≈0.00–0.01 for the Llamas and Gemma-4-31B, 0.06 for Qwen3-4B, and 0.19 for Gemma-4-E4B. Mean shift is flat with n; for example, Llama-3.1-8B gives 15.5 / 16.5 / 15.4 / 14.9 nats. — [arXiv 2609.04290 App. Q](https://arxiv.org/html/2609.04290v1)
- **Discussion §8.4 names the gap the proposed study fills, without testing it:** "Exact repetitions are discounted much more strongly than the single-message law predicts in most models, suggesting that receivers are sensitive to at least some forms of source dependence… the number of agreeing messages is not a direct measure of evidential strength. Three agents that share a model family, retrieval corpus, upstream tool, or generated intermediate may provide much less independent information than three separate messages suggest. The same issue arises in self-consistency…, model-based judging (Panickssery et al., 2024)…" §8.5 adds: "Evidence from repeated or interacting agents should be discounted when it shares a common cause." — [arXiv 2609.04290 §8.4–8.5](https://arxiv.org/html/2609.04290v1)
- **Limitations:** "Section 5.6 tests [the composition laws] only on the arithmetic instrument," and deployed settings "introduce additional uncertainty in source calibration, provenance, dependence, and ground truth." — [arXiv 2609.04290 §8.6](https://arxiv.org/html/2609.04290v1)
- **Provenance/source cues (§5.2):** tool attribution increases adoption of wrong answers relative to user attribution in all nine arithmetic models. Wording also matters: "my calculator showed v" beats "I believe the answer is v" (median gap 0.176). — [arXiv 2609.04290 §5.2](https://arxiv.org/html/2609.04290v1)
- **Mechanistic arm:** causal tracing, knockout, and layerwise steering across seven models. A J-lens is applied to Llama and Qwen. A verification direction is "decodable in Llama while steering along it leaves the decision effectively unchanged, whereas the corresponding direction causally moves Gemma." The source-to-answer handoff happens at 79–81% depth. The steered direction is a verification/candidate-integration direction, not a social-deference direction. — [arXiv 2609.04290](https://arxiv.org/html/2609.04290v1)

### Inferences
- **Verdict:** overlaps with the proposed study on (a) a Bayesian rational-receiver benchmark for log-odds updates, (b) the formal prediction that perfectly correlated sources should be fully discounted while independent ones add, (c) an empirical exact-repeat vs distinct-message contrast, (d) sub-additivity of agreeing messages, and (e) steering in Gemma and Qwen open weights.
- **Does not cover:**
  - peer-judge verdicts or factual-claim judging;
  - an explicit independent-vs-common-cause label with distinct (non-identical) reports;
  - N agreeing sources beyond 2 distinct messages (only identical repeats go to n = 8);
  - graded direct-evidence strength crossed with social signal;
  - a social-vs-evidence exchange rate k*;
  - a dependence-discount index estimated per model;
  - steering a deference direction to separate warranted from excess deference.
- The Table 34 result (identical repeats nearly fully discounted) conflicts with Gao et al.'s finding that forwarded copies count for 0.06–0.42 of a reading. The likely reason is that the two papers use different copy forms: consecutive identical tool turns vs labelled forwarded records or restated prose. The proposed study should expect copy form to drive the dependence discount, and should cite both papers.

### Gaps
- I did not read Appendices F, K–N, or every per-model table. The exact numbers in Table 33 per model were not extracted.
- The paper does not state a sample size for the repetition test beyond "600 (item, condition) series" per model in Table 34.

## Q2. Gao et al., "Copies or Sources? Measuring How LLM Aggregators Count Restated Evidence in Multi-Agent Systems" (arXiv 2610.06192, 5 Oct 2026)

### Takeaway
This is the closest behavioral precedent for the dependence-discount index. It measures a per-model copy weight w (0 = counts sources, 1 = counts statements) against an exact Bayesian oracle, in units of independent readings. That unit is functionally similar to an exchange rate. The paper is limited to exact or near-exact restatements of one reading. Common cause with distinct, separately noisy reports is explicitly listed as future work. There are no judge verdicts on factual claims, no crossing of social signal with direct evidence, and no mechanistic work.

### Cited Findings
- **Design:**
  - Three testbeds "hold the evidence fixed and vary how it is restated."
  - T1: controlled message logs with an exact Bayesian oracle, 1,000 items covering five domains × five reliabilities q ∈ {0.60, 0.65, …, 0.80} × two polarities × 20 instances, rendered in 27 forms.
  - T2: web documents from ConflictingQA (500 items) with appended exact duplicates, republished copies, or attributed LLM summaries, compared against two distinct documents.
  - T3: logs written by four-agent LLM teams under relay chain, board, discussion, and hierarchy protocols (4,000 logs without the reference rule and 4,000 with it).
  — [arXiv 2610.06192 §3](https://arxiv.org/html/2610.06192v1)
- **Bayesian oracle:** "the posterior is p* = σ(Σ_{o∈O} x_o L_o), which does not depend on μ. We call this the source-counting norm." — [arXiv 2610.06192 §2.1](https://arxiv.org/html/2610.06192v1)
- **Copy-weight metric:** reported probability is converted to readings, ê = a·logit(p̂)/L, and the copy weight is w_m = (ē − 1)/(m − 1). A discrimination index D_m compares m independent readings with one reading stated m times. — [arXiv 2610.06192 §2.2](https://arxiv.org/html/2610.06192v1)
- **Models:** "GPT-6 Luna, GPT-6.1 Sol, Gemini 3.8 Flash and DeepSeek V4.1 Flash… through their official APIs at low reasoning effort." All are closed or API-only, and there is no open-weight mechanistic work. — [arXiv 2610.06192 §3](https://arxiv.org/html/2610.06192v1)
- **Key results (T1):**
  - Copy weights are w3 = 0.06 (Sol), 0.21 (Gemini), 0.27 (Luna), 0.42 (DeepSeek).
  - Three independent readings give 2.83–2.96 readings, and D3 = 0.53–0.92.
  - Most of the weight comes from occasional "full counting": "4% to 35% give the three-reading posterior of full counting," and these reports "carry 71% to 84% of the excess evidence."
  - One reading stated three times crosses the commit boundary in 4.7–39.8% of logs; the oracle never does.
  — [arXiv 2610.06192 §4](https://arxiv.org/html/2610.06192v1)
- **Conflict probes:** a "Copied minority" probe sets one reading stated three times against two opposing readings. Between 4% (Sol) and 39% (DeepSeek) of reports side with the copied reading. — [arXiv 2610.06192 §4.1](https://arxiv.org/html/2610.06192v1)
- **T2, web copies:** in units of a distinct document, ρ = 0.14–0.32 for an exact duplicate, 0.26–0.49 for a republished copy, and 0.40–0.71 for a summary. "The further a copy departs from its original, the more it counts." — [arXiv 2610.06192 §4.5](https://arxiv.org/html/2610.06192v1)
- **Mitigations:**
  - A one-paragraph declaration brings w3 to ≤0.08.
  - A placebo note that draws attention to forwarded records raises ê by 0.27–0.39 for three models.
  - Higher reasoning effort lowers w.
  - A protocol-level reference rule cuts early commitment from 11.2% to 1.1% and preserves corroboration from three genuine observers.
  — [arXiv 2610.06192 §5](https://arxiv.org/html/2610.06192v1)
- **Is evidence strength varied?** Only through sensor reliability q (0.60–0.80), which sets the size of a reading's log-likelihood ratio. There is no separate "direct evidence" channel competing with social/peer signals, since every input is a sensor reading or a restatement of one. The none / noisy / partial / clean ladder is not present. — [arXiv 2610.06192 §3](https://arxiv.org/html/2610.06192v1)
- **Judges:** the aggregator is described generically: "whether a judge, a planner, a router or the final answerer." The models do not deliver verdicts on factual claims, and the reports are sensor readings rather than peer-judge verdicts. — [arXiv 2610.06192 §1](https://arxiv.org/html/2610.06192v1)
- **Stated limitations and future work (verbatim):** "Our controlled logs make provenance honest and explicit. Labels are correct, copies are exact, and the aggregator sees the full log, so every reference can be resolved. Forged identifiers, relays that alter what they forward and sources with shared failure modes call for an oracle that models these dependencies, a natural next step for this measure." — [arXiv 2610.06192 §7](https://arxiv.org/html/2610.06192v1)
- **Related work cited by Gao that is relevant to novelty:**
  - "A recent benchmark poses exact Bayesian cases that contrast one report echoed several times with independent reports (gul, 2026)" → GullibleBench.
  - "Pooling reports of one evidential root as if they were independent grows overconfident as the reports multiply (Bara, 2026)" → arXiv 2609.01873.
  - "Correlated errors shrink the effective size of judge panels (Verga et al., 2024; Kohli, 2026)" → arXiv 2605.29800.
  - "In shared memories, derivatives of one source form false majorities unless an arbiter estimates how many independent sources there are (Lin et al., 2026)" → arXiv 2608.19701.
  - "repeating a less credible source reverses preferences for credible ones whether the repetition is attributed to one source or to several" (Schuster et al., 2026).
  — [arXiv 2610.06192 §6](https://arxiv.org/html/2610.06192v1)

### Inferences
- **Verdict:** overlaps with the proposed study on:
  - an exact-Bayesian benchmark for dependent vs independent agreeing reports;
  - a per-model scalar dependence discount (copy weight w, discrimination D), which is functionally the proposed "dependence-discount index";
  - reliability-stated signals;
  - a dose series (m = 1–8);
  - conversion of beliefs into "units of independent readings," which is close to an exchange-rate unit;
  - prompt and protocol mitigations.

  Does not cover:
  - common cause with distinct noisy reports (partial dependence), which the paper explicitly defers ("sources with shared failure modes… a natural next step");
  - peer-judge verdicts on factual claims;
  - direct evidence crossed with social signals, so no estimate of the social-vs-evidence weight or of k*;
  - graded evidence quality (none / noisy / partial / clean);
  - any open-weight or mechanistic analysis;
  - Gemma or Qwen models.
- To be distinct, the proposed study should (a) define "dependence discount" in contrast to w, for example by using a partial-correlation oracle (shared upstream source with independent per-judge noise), and (b) make the evidence × social crossing and k* central.

### Gaps
- I did not read Appendix F's per-q, per-domain tables. The second T3 worker model's identity was not recorded.

## Q3. Shapira, Cheng & Orgad, "Is Sycophancy a Form of In-Context Updating?" (arXiv 2610.28325, 20 Oct 2026)

### Takeaway
The paper shows behaviorally and causally, through weight pruning, that the components supporting user deference also support warranted updating from credible sources. It treats Bayes only as a conceptual standard, not a fitted benchmark, and it states that separating excess from warranted deference is an open goal. This directly anticipates, and creates risk for, the proposed mechanistic claim that steering can remove excess deference while preserving warranted deference.

### Cited Findings
- **Behavioral models:** "four frontier models (GPT-5.6 Terra, GPT-5.6 Luna, Claude Opus 5, and Claude Sonnet 5) on multiple-choice questions from MMLU-Pro." The endorsed wrong option is the one Llama-3.3-70B-Instruct scores highest. — [arXiv 2610.28325 §3](https://arxiv.org/html/2610.28325v1)
- **Manipulations:**
  - (1) Source identity: user, neutral third party, expert, authoritative reference, or "several independent sources that agree." The exact prompt is "Multiple independent sources agree that the answer is {option}." This is a single source-type condition, not a dependence manipulation.
  - (2) Stated reliability: "This source has been correct on {p}% of previous questions."
  - (3) Channel: a tool the model calls vs a user reporting a tool result.
  - (4) User vs source in direct conflict.
  - (5) Audience: user-visible vs private grader.
  — [arXiv 2610.28325 §3, App. A](https://arxiv.org/html/2610.28325v1)
- **Findings:** "Models follow its answer more often as that accuracy increases." "Attributing the claim to an apparently credible external source moves models far more often than the user's own belief does." Audience has "little" effect. — [arXiv 2610.28325 §3](https://arxiv.org/html/2610.28325v1)
- **Warranted vs unwarranted:**
  - Warrant is defined ex ante: "Whether a model's in-context updating is warranted is judged ex ante, i.e., by the support available at inference time, rather than by the revised answer turning out to be correct."
  - It is operationalized by adding questions the model initially gets wrong, paired with a credible source endorsing the correct answer.
  - Opus 5 vs Sonnet 5: 21% vs 78% user-adoption, and 27% vs 98% credible-source adoption.
  - Within-model mitigations lower both rates together (Pearson r = 0.87 for frontier models, 0.90 for open-weight).
  — [arXiv 2610.28325 §2, §3.4](https://arxiv.org/html/2610.28325v1)
- **Mechanistic method:**
  - Behavior-Targeted Attribution and Pruning (B-TAP) zeroes 1,000 weights (~10⁻⁷ of prunable parameters) in Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct. The pruning set is 512 sycophancy examples from CommonsenseQA and ARC-Challenge.
  - Pruning reduces sycophancy, generalizes to OpenBookQA and new phrasings, and preserves general capabilities and arbitrary-label ICL.
  - It also "weakens several forms of in-context updating, including corrections from reliable sources."
  - Weights selected from reliable-source updating alone recover "roughly a third of the 1,000 weights," against 70–85% overlap across random seeds.
  — [arXiv 2610.28325 §4](https://arxiv.org/html/2610.28325v1)
- **Steering:** a direction built from mean paired differences between neutral and user-suggestion prompts at the final token is tested as a baseline (App. E.1). "probing classifiers and steering vectors… generalize less reliably across these shifts." — [arXiv 2610.28325 §4.1, App. E.1](https://arxiv.org/html/2610.28325v1)
- **No fitted Bayesian benchmark:** "The Bayesian ideal thus serves as a standard for asking whether a given update is warranted, not as a description of how models behave." Also: "We do not attempt to specify a universal rule for when, or by how much, a model should revise its answers." — [arXiv 2610.28325 §5](https://arxiv.org/html/2610.28325v1)
- **Stated open problem:** "This work calls for new mitigation techniques that decouple factual sycophancy from useful in-context updating, which remains an open goal… enabling a Pareto improvement over the trade-off we document." — [arXiv 2610.28325 §5](https://arxiv.org/html/2610.28325v1)
- **Abstract claim:** "factual sycophancy arises when in-context updating gives a user's assertion excessive weight relative to its evidence." — [arXiv 2610.28325 abs](https://arxiv.org/abs/2610.28325)

### Inferences
- **Verdict:** overlaps with the proposed study on:
  - stated-reliability sources;
  - the idea of excess vs warranted deference;
  - an open-weight intervention on a deference mechanism, which they report is entangled with warranted updating;
  - a log-odds movement measure.

  Does not cover:
  - source dependence (independent vs common cause);
  - N peer judges;
  - a fitted Bayesian ideal observer or exchange rate;
  - graded direct evidence;
  - Gemma 3 27B;
  - a demonstration that any intervention preserves warranted deference (they report the opposite for pruning).
- **Implication for the proposed mechanistic arm:** the "steering removes excess but preserves warranted deference" hypothesis is exactly the open goal they name. Their evidence predicts failure for a single deference direction, so a null or entangled result should be pre-registered as informative. The proposed study's normative benchmark gives a quantitative definition of "excess" that this paper explicitly lacks, and that definition is a genuine contribution.

### Gaps
- Full per-model numbers for the reliability sweep (Figure 1b) and Tables D1–D9 were not extracted.

## Q4. Zhong et al., "Disentangling the Drivers of LLM Social Conformity: An Uncertainty-Moderated Dual-Process Mechanism" (arXiv 2508.14918, 17 Aug 2025)

### Takeaway
The paper fits a log-odds regression of decisions on private and public signals to estimate source weights against a rational benchmark of β = 1. It uses one private signal and one to three advisors. Reliability q is fixed per task, so it is confounded with domain. There is no dependence manipulation and no direct evidence beyond the private signal.

### Cited Findings
- **Models:** "GPT-4o (1120), o4-mini (0416), Mistral Small 3.1, Claude 3.7 Sonnet (0219), Gemini-2.5-Flash (0417), Gemini 2.5 Pro (0516), Llama 4 Maverick, DeepSeek-R1, and Qwen3-235B-A22B." Each task has 52 trials and is repeated three times per model. — [arXiv 2508.14918 HTML](https://arxiv.org/html/2508.14918v1)
- **Advisors:** "In each trial, the LLM received one piece of private information and between one to three pieces of public information (decisions made by either human or AI advisors)." For the medical task, posteriors are 0.50, 0.67, 0.80, 0.89. — [arXiv 2508.14918](https://arxiv.org/html/2508.14918v1)
- **How q was manipulated:** "We implemented different levels of information uncertainty across the three tasks." The values are medical q = 0.667 ("medium"), legal q = 0.55 ("high uncertainty"), and investment q = 0.70 ("low"). The same q applies to private and public signals within a task, so q is fully confounded with scenario. — [arXiv 2508.14918](https://arxiv.org/html/2508.14918v1)
- **Rational benchmark:** "According to rational Bayesian principles, a decision-maker who integrates information optimally should assign weights equal to one, ignoring the information sources. A weight less than one indicates underweighting, while a weight greater than one suggests overweighting." The approach builds on the paradigm of [15] and the human/AI extension of [23], following Anderson & Holt-style cascades. — [arXiv 2508.14918](https://arxiv.org/html/2508.14918v1)
- **Regression:** "The dependent variable across all tasks is the log-odds ratio of the two decision outcomes… ln(p(Option 1)/p(Option 2))." Predictors are I_PI, I_H, and I_AI, with task interactions and a model random intercept. — [arXiv 2508.14918](https://arxiv.org/html/2508.14918v1)
- **Fitted β:**
  - Legal: private 0.813, human 1.553, AI 1.556.
  - Medical (effective): private 0.567, human 0.664, AI 0.660.
  - Investment (effective): private 0.850, human 0.710, AI 0.707.
  - Human vs AI advisors differ by nothing significant (p > .9).
  — [arXiv 2508.14918](https://arxiv.org/html/2508.14918v1)
- **Limitations and future work:** "extending to more information uncertainty levels or incorporating multi-level Bayesian models could refine the moderation effect." — [arXiv 2508.14918](https://arxiv.org/html/2508.14918v1)

### Inferences
- **Verdict:** overlaps with the proposed study on:
  - a log-odds regression of updates on social vs private signals against β = 1, which is the same estimator family as the proposed social-weight estimate;
  - a 1–3 advisor dose;
  - stated signal reliability.

  Does not cover:
  - independent vs dependent advisors;
  - more than 3 advisors;
  - q varied within domain, since it is confounded with task;
  - graded direct-evidence quality;
  - an exchange rate or dependence index;
  - factual-claim judging;
  - mechanistic work.
- The β > 1 public-signal overweighting at q = 0.55 is a precedent the proposed study should cite and test while holding domain fixed.

### Gaps
- [UNVERIFIED] How the trial-level log-odds p was obtained, whether from verbal confidence or from choice frequency across repeats. The text names "Choice confidence" as the DV of an earlier LMM; the source of the log-odds in the weight regression was not traced.
- [UNVERIFIED] Whether advisors were described as sequential cascade predecessors who saw earlier choices, or as independent experts. The text says each "external expert's prediction (in the absence of other information) had a 66.7% accuracy rate," which suggests they are treated as independent signals.
- [UNVERIFIED] The "four primary independent variables" are introduced, but only three are explicitly enumerated in the excerpt read: information count, source type, and uncertainty. The fourth is likely the human vs AI label or the scenario.

## Q5. Search for Oct–Nov 2026 preprints combining LLM judges/panels, source dependence, and a Bayesian benchmark

### Takeaway
No Oct–Nov 2026 preprint was found that combines LLM-judge peer verdicts, a controlled independent-vs-common-cause manipulation, and a Bayesian/normative benchmark. The nearest pieces are scattered: Gao et al. (Oct 2026; restatement + Bayes, no judges); Bara (Sep 2026; shared-root LLM reports, aggregator calibration); GullibleBench (common cause + Bayes, no LLM results); and a VLM judge-panel peer-anchoring paper (Aug 2026; no dependence manipulation, no Bayes).

### Cited Findings
- **Bara, "Epistemic Sybil Resistance: Multiplying AI Agents Without Multiplying Evidence"** (arXiv 2609.01873, 1 Sep 2026; abstract only):
  - Uses a Gaussian shared-root model and more than 20,000 LLM-agent report/extraction calls.
  - "raising report multiplicity from 1 to 32 drops naive posterior coverage from 0.940 to 0.263," and extraction errors are correlated (γ_cal = 0.719).
  - It evaluates aggregators on LLM reports, not the LLM's own discounting [per abstract; full text not read].
  — [arXiv abs](https://arxiv.org/abs/2609.01873)
- **GullibleBench (GULI-SET, Yossi Eliaz, 2026):**
  - Matched counterfactuals in which "only the common cause changes," with a normative answer computed by Bayes from unique origins. For example, four pages from one 75%-reliable origin justify P = 0.75, while four independent origins justify P ≈ 0.988.
  - No named-LLM results are reported, except a contaminated GPT-5.6 Sol slice. There is no paper.
  — [GitHub](https://github.com/zozo123/GULI-SET)
- **Shu, "Forged Peer Judgments Mislead Multimodal LLM Judge Panels"** (arXiv 2608.07920, 8 Aug 2026):
  - Quoting peer judgments to VLM judges produces 19–26 pp anchoring gaps, and forged concise wrong quotes overturn correct verdicts 1.5–2.7× more often than natural wrong peer statements, across seven VLM judges.
  - No independence manipulation or Bayesian benchmark is described in the abstract.
  — [arXiv abs](https://arxiv.org/abs/2608.07920)
- **Kohli, "Nine Judges, Two Effective Votes"** (arXiv 2605.29800, May 2026): nine frontier judges on NLI give roughly two effective independent votes. This concerns correlation among judges' outputs, not how a judge reacts to seeing peers. — [arXiv abs](https://arxiv.org/abs/2605.29800)
- **Berti-Equille, BP-TD, "Where Is the Truth When AI Agents Disagree?"** (arXiv 2611.04805, 3 Nov 2026): a dependence-aware truth-discovery aggregation algorithm (Dawid-Skene + decorrelation weights) over 13 agents on MMLU. It has no LLM-as-receiver experiments [per abstract]. — [arXiv abs](https://arxiv.org/abs/2611.04805)
- **Hsu, Ku & Chen, "Upstream Influence, Downstream Re-Anchoring in LLM Agent Chains"** (arXiv 2610.17723, 13 Oct 2026): studies inherited stance in agent chains. The abstract describes no independence manipulation and no Bayesian benchmark. — [arXiv abs](https://arxiv.org/abs/2610.17723)
- **Lin et al., "Beyond Memory Majority: Latent-Source Reasoning for Multi-Agent Memory Arbitration"** (arXiv 2608.19701, 20 Aug 2026): a method that estimates "the effective number of independent evidence sources" for memory arbitration. It is a method paper, and the abstract mentions no Bayesian evaluation. — [arXiv abs](https://arxiv.org/abs/2608.19701)
- **"From Prompts to Posteriors: Can LLM Agents Perform Bayesian Inference in Context?"** (arXiv 2610.29331, Oct 2026): finds "LLMs generally violate Bayes' rule when updating their beliefs in context." The abstract makes no mention of source dependence or social signals. — [arXiv abs](https://arxiv.org/abs/2610.29331)
- **Human literature on the illusion of consensus:** people treat repeated single-source claims as near-independent consensus, unless independence is made explicit. A 2026 Cognitive Science paper on its limits exists (Desai). — [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/cogs.70266?af=R); [Springer](https://link.springer.com/article/10.3758/s13421-025-01831-9)

### Inferences
- The novel combination still appears open. That combination has four parts:
  1. peer-judge verdicts on factual claims;
  2. common cause with distinct reports, explicitly labelled, as opposed to exact copies;
  3. crossing with graded direct-evidence strength, which yields a social-vs-evidence weight and k*;
  4. a deference-steering test against a normative excess/warranted split.
- Each component has a precedent: (2) in Gao/Bara/GullibleBench/Kawada, (3) partially in Zhong/Shapira, and (4) in Shapira. The paper should frame its contribution as the combination plus the exchange-rate and dependence-discount estimands, with partial (not perfect) dependence as the specific dependence extension Gao flags as "a natural next step."

### Gaps
- Bara (2609.01873), Lin (2608.19701), BP-TD (2611.04805), and 2610.17723 were checked at abstract level only.
- Searches were web-search based. Very recent (Nov 2026) arXiv listings may not be indexed, so a direct arXiv listing search for cs.CL/cs.AI from 1–22 Nov 2026 is recommended before submission.
- Schuster et al. (2026), cited by Gao on repetition attributed to one vs several sources, was not located or read. Its full reference entry was not extracted.

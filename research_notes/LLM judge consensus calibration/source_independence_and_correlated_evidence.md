# LLM Sensitivity to Source Independence vs. Correlated / Redundant Evidence

Scope note: research conducted 22 Nov 2026. Most of the directly relevant work is 2026 preprints (not yet peer reviewed unless noted). Items marked "[not re-verified this session]" are well-known papers cited from prior knowledge with links. Their quantitative details were not re-checked here. Every other entry was checked against the arXiv abstract or HTML page. Measured findings and author speculation are kept apart.

**Bottom line for novelty:** The closest prior work is **Gao et al., "Copies or Sources?" (arXiv:2610.06192, Oct 2026)**. It measures how much LLM aggregators over-count *restated or forwarded copies* of one reading, against an exact Bayesian oracle, with provenance stated explicitly. It finds partial and model-dependent discounting. It does **not** test *common-cause* dependence, where several agents each reason independently from one shared source. It does not use LLM-judge verdicts as the evidence, and it does not vary "stated independent" against "stated shared source" for N agreeing judges. Schuster et al. (2601.03746) and Naphade (2601.06189) show repetition and paraphrase effects in RAG. Kohli (2605.29800), Hossain et al. (2609.22512), Kim et al. (2506.07962) and Goel et al. (2502.04313) measure correlated errors *statistically* across judges. None of them tests whether a judge *itself* discounts correlated consensus. The proposed experiment therefore looks novel in its specific form: a common-cause framing, judge-panel consensus as the evidence, and a Bayesian normative benchmark. It should be positioned explicitly against Gao et al. 2026.

---

## 1. Duplicated or redundant evidence in RAG and context: does repetition raise belief, and are copies discounted?

### Takeaway
Repetition reliably increases LLM endorsement of a claim. Repeating one source, or paraphrasing one document, can move models as much as or more than distinct sources. The only study with explicit provenance and a Bayesian oracle (Gao et al. 2026) finds that models partially discount labelled copies. The amount varies widely by model: copy weight runs from 0.06 to 0.42, where 0 means "counts sources" and 1 means "counts statements". Explicit declarations that copies are not independent nearly remove the over-counting.

### Cited Findings
- **Gao, Li, Yu, Ren, Chen, Wang, "Copies or Sources? Measuring How LLM Aggregators Count Restated Evidence in Multi-Agent Systems", arXiv:2610.06192 (5 Oct 2026)** — [arXiv](https://arxiv.org/html/2610.06192v1)
  - Models: GPT-6 Luna, GPT-6.1 Sol, Gemini 3.8 Flash, DeepSeek V4.1 Flash (low reasoning effort by default).
  - Manipulation, T1: 1,000 controlled message logs with an exact Bayesian oracle. Conditions are a single report, forwarded copies (provenance stated via a `forwarded_from` field), pointers, length-matched padding, packed repeats, "claims of agreement", 3 independent sensors, and conflict probes.
  - Manipulation, T2: 500 ConflictingQA web items, with duplicate, republished and LLM-summary copies attributed to the same outlet.
  - Manipulation, T3: 500 LLM agent-team configurations (relay, board, discussion, hierarchy).
  - Metric: "copy weight" w, which converts reported probability into "independent readings". w=0 means the model counts sources; w=1 means it counts every statement.
  - Results (T1): w₃ = 0.06 (Sol), 0.21 (Gemini), 0.27 (Luna), 0.42 (DeepSeek). Two forwarded copies of one reading were worth 1.12–1.84 readings, against 1.00 for a single report and 2.83–2.96 for three truly independent readings.
  - Behaviour was mostly "all or nothing": 47–91% of reports matched the one-reading posterior, while 4–35% fully counted copies.
  - Decisions: one reading stated three times caused premature commitment in 4.7% (Sol) to 39.8% (DeepSeek) of logs. Single reports, pointers and padding did so in at most 0.3%.
  - Conflict probe "Copied minority": 4–39% of reports sided with a reading stated three times against two *independent* opposing readings.
  - T2 web copies, weight ρ relative to a distinct document: exact duplicate 0.14–0.32, republished 0.26–0.49, LLM summary 0.40–0.71.
  - T3 agent logs: 71% of agent messages restated a reading.
  - Interventions: a system-prompt declaration naming the copies brought w₃ to at most 0.08. A generic "field guide" explaining `forwarded_from` was weak, giving w 0.04–0.37 against 0.08–0.40 without it. "Extract-first" processing gave 0.95–0.99 readings.
  - Reasoning effort: higher effort lowered w (Sol 0.01, DeepSeek 0.20).
  - Stated gap: there is no condition telling models that multiple sources derive from one common origin. The limitations say provenance is honest and exact, and that "shared failure modes are not modelled".
- **Schuster, Gautam, Markert, "Whose Facts Win? LLM Source Preferences under Knowledge Conflicts", arXiv:2601.03746 (7 Jan 2026)** — [arXiv](https://arxiv.org/html/2601.03746v1)
  - Models: 13 open-weight models (Qwen2.5 7–72B, OLMo-2 7–32B, Llama-3.1/3.2, Gemma-3).
  - Data: 7,440 synthetic, equally plausible conflict pairs built on NeoQA fictional entities.
  - Results, "2-Table Majority" (two identical tables from two different social-media sources vs. one government table): all models prefer the low-credibility majority, with an average source-preference gap of 33.90.
  - Results, "1-Table Majority" (the same two sources merged into one table header): models keep the government preference, with a gap of 6.17.
  - Results, "Repetition" (two identical tables from the *same* social-media source): all models except Llama-3.1-70B prefer the repeated information, with an average gap of 30.04. Repetition from one source therefore works almost as well as two nominally distinct sources.
  - Repeating *unattributed* information also flips preferences, most strongly when no source is given.
  - Mitigation: a credibility-assessment prompt helps but is "insufficient in most cases". LoRA distillation with a KL consistency loss (Gemma-3-4B) cut repetition bias from 30.8 to 4.0 (−86.9%).
- **Naphade, "Rational Synthesizers or Heuristic Followers? Analyzing LLMs in RAG-based Question-Answering", arXiv:2601.06189 (8 Jan 2026)** — [arXiv](https://arxiv.org/html/2601.06189v1)
  - Data: GroupQA, 1,635 controversial yes/no questions and 15,058 documents.
  - Models: DeepSeek-R1-8B, Gemini-2.5-Flash, Llama-3.1-70B, Qwen3-32B.
  - Manipulation: adding distinct supporting documents vs. paraphrases of one document.
  - Flip rate, distinct → paraphrased: DeepSeek 67.6→76.5%, Gemini 63.7→75.6%, Llama 62.9→69.8%, Qwen 67.3→73.7%. Paraphrased repetition of one document flipped answers *more often* than independent documents.
  - The authors interpret this as LLMs "conflat[ing] repetition with consensus".
  - Larger models were less plastic.
  - Chain-of-thought changed belief probabilities by less than 0.5 pp on average.
  - The model's self-reported most influential document matched leave-one-out influence on only 26% of 200 questions.
  - Caveats: single author, and the paper has internal inconsistencies (paraphrase generator, document-count range).
- **Ge, Wu, Chin, Lee, Cao, "Resolving Conflicting Evidence in Automated Fact-Checking: A Study on Retrieval-Augmented LLMs", arXiv:2505.17762 (May 2025)** — [arXiv](https://arxiv.org/html/2505.17762)
  - Dataset: CONFACT, 3,180 claims, of which 611 (17.8%) have conflicting retrieved sources.
  - Models: Llama-3.1-8B, Qwen-2, Mistral-v0.3-7B, GPT-4o-mini.
  - The authors say majority voting fails when misleading sources outnumber reliable ones.
  - Injecting source-credibility background at generation gave about +10 F1 for Llama-3.1 on ModC.
- **Bouleimen, Pagan, Hannák, "Illusory Truth or Mere Exposure? Model-Dependent Repetition Effects in LLM-Based Social Media Simulations", arXiv:2609.36278 (28 Sep 2026; COLM 2026)** — [arXiv](https://arxiv.org/abs/2609.36278)
  - Models: Gemma-3-4b-it, Qwen2.5-7B, Llama-3.1-8B, GPT-5-nano.
  - Design: within-context exposure in a simulated news feed, 100 statements, 336,000 ratings.
  - Gemma-3 shows a genuine illusory-truth effect. Qwen2.5 shows only mere exposure. GPT-5-nano shows no truth effect and mild skepticism toward repeated content. Llama-3.1 shows a small truth boost.
  - The abstract gives qualitative patterns only.
- **Related RAG retrieval-side work:**
  - "Finding the Right Balance: Relevance and Diversity in LLM Retrieval" (arXiv:2610.09412) treats near-duplicate chunks as a retrieval problem and notes that prior studies disagree on whether diversification helps — [arXiv](https://arxiv.org/html/2610.09412v1)
  - "One Fact, Many Places" (arXiv:2610.26401) finds redundant copies of facts in about 18–24% of questions on long visual documents — [arXiv](https://arxiv.org/pdf/2610.26401)
  - These were seen in search snippets only.
- **Earlier knowledge-conflict work [not re-verified this session]:**
  - Xie et al., "Adaptive Chameleon or Stubborn Sloth" (arXiv:2305.13300, ICLR 2024) report that LLMs are receptive to coherent counter-memory but show confirmation bias, and are sensitive to the quantity and popularity of supporting evidence — [arXiv](https://arxiv.org/abs/2305.13300)
  - Jin et al., "Tug-of-War Between Knowledge" (arXiv:2402.14409, LREC-COLING 2024) report that models tend to follow the majority of conflicting evidence pieces — [arXiv](https://arxiv.org/abs/2402.14409)

### Inferences
- Measured across several labs: repetition from one source, or paraphrase of one document, substitutes for independent corroboration to a large degree. Schuster et al.'s same-source gap (30.04) is close to their two-source gap (33.90).
- Gao et al. show the over-counting is *provenance-conditional and steerable*. With explicit labels some frontier models discount well (Sol w≈0.06), but a plain documentation-style statement of provenance is weak. A "stated shared source" manipulation in a judge-panel experiment may therefore produce weak discounting unless the dependence is made salient. That result would be informative either way.
- Schuster's 1-table vs. 2-table result suggests models respond to the *number of attributed source headers* more than to content. The way the N judges are presented (separate blocks vs. one summary line) is likely a major confound to control.

### Gaps
- No study found measures discounting of **common-cause** dependence. In that structure, N agents each independently read one shared document and reach the same verdict, so they are conditionally dependent but not literal copies. Gao et al. explicitly model only exact copies and forwarding.
- No RAG study found varies stated provenance ("these 5 articles all derive from one wire report") against a Bayesian benchmark on web-style text, apart from Gao's T2 declaration condition.
- Exact effect sizes for Xie et al. and Jin et al. were not re-verified.

---

## 2. Illusory truth and repetition-driven belief in LLMs

### Takeaway
There is limited but direct evidence, and the effect is model-dependent. Some models (Gemma-3) show a human-like illusory-truth effect, while others (GPT-5-nano) show none or are skeptical of repeated content. In RAG settings, repetition-driven belief is robust (see Section 1).

### Cited Findings
- Bouleimen et al. 2026 (arXiv:2609.36278, COLM 2026): model-dependent illusory-truth vs. mere-exposure effects. Temperature had no effect, and rating behaviour was "highly context-sensitive" — [arXiv](https://arxiv.org/abs/2609.36278)
- Griffin et al., "Susceptibility to Influence of Large Language Models" (arXiv:2303.06074, 2023) simulated an illusory-truth study, comparing 1,000 human participants with 1,000 LLM-simulated participants — [arXiv](https://arxiv.org/pdf/2303.06074). Details beyond the snippet were not verified.
- Naphade 2026 attributes repetition sensitivity to heuristic, token-frequency-driven aggregation — [arXiv](https://arxiv.org/html/2601.06189v1)
- Schuster et al. 2026 show that repeating *unattributed* information also flips preferences — [arXiv](https://arxiv.org/html/2601.03746v1)

### Inferences
- "Illusory truth" in the human sense (fluency across time) is only weakly established for LLMs. The in-context repetition / majority effect is much better established, and it is the one relevant to the proposed judge-panel experiment.

### Gaps
- No numerical effect sizes from Bouleimen et al. were available from the abstract.
- I found no study separating repetition effects from *correlation-awareness* in the illusory-truth literature.

---

## 3. Explicit reasoning about correlated sources, common-cause testimony and Bayesian networks

### Takeaway
Only Gao et al. 2026 benchmarks LLM aggregation of dependent reports against an exact Bayesian posterior. General Bayesian-network benchmarks (QUITE, BNqMark, collider studies) test explaining-away and evidential reasoning, which models often fail, but not testimony independence specifically. A 2026 MIT paper derives theory predicting that rational receivers should discount a perfectly correlated second source; whether LLMs do so was not readable from the accessible text. Human cognitive science has a formal Bayesian model of source independence that can serve as a normative template.

### Cited Findings
- **Gao et al. 2026 (arXiv:2610.06192):** see Section 1. It is the closest existing Bayesian-oracle test. The aggregator is told that records are forwarded copies, and the copy weight measures the deviation from Bayes — [arXiv](https://arxiv.org/html/2610.06192v1)
- **Kawada & Kellis, "Evidence Integration in Large Language Models", arXiv:2609.04290 (3 Sep 2026, MIT)** — [arXiv](https://arxiv.org/html/2609.04290)
  - Models: 12 open models (Llama, Qwen3, Gemma 4, Ministral 3), more than 10M trials.
  - Every measured prior weight was below the rational value of 1, at 0.20–0.65 on the arithmetic instrument.
  - "Attractor premium": models over-accept external candidates matching their own modal wrong answer. Gemma-4-31B accepts its modal wrong answer at 0.654 vs. 0.064 for matched controls.
  - Theory: a rational receiver fully discounts a perfectly correlated second source. Their fitted law predicts "no discount unless the tilt conditions on the first message", and they predict sub-additive agreement with no "herd bonus".
  - The two-message test results (Sec. 5.6) were not in the portion I could read. Whether LLMs discount correlated second messages in this paper is **unverified**.
- **Schrader et al., QUITE (arXiv:2410.10449, EMNLP 2024):** a Bayesian-network QA benchmark. All tested LLMs fail on evidential and explaining-away questions in zero-shot and CoT — [arXiv](https://arxiv.org/html/2410.10449v1)
- **BNqMark (Rodriguez & Mihaljević, PGM 2026, PMLR v343):** 78 binary networks and 434 queries. Graph and query complexity predict LLM failure — [PMLR](https://proceedings.mlr.press/v343/rodriguez26a.html)
- **Collider causal-judgment study (arXiv:2602.02983, 2026):** 20+ LLMs on 11 collider tasks. Most LLMs do not mirror human biases of weak explaining-away and Markov violations — [arXiv](https://arxiv.org/html/2602.02983v1)
- **Human normative template:** Young, Madsen, de-Wit, "Belief polarization can be caused by disagreements over source independence", *Cognition* (2025). It gives a Bayesian network for conflicting testimony from source groups. Bayesians should update toward the group judged more independent, and a pre-registered human experiment (N=351) found polarization under these conditions — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0010027725000666)
- **Behavioural-economics analogue:** Enke & Zimmermann (2019), "Correlation Neglect in Belief Formation", is cited by Gao et al. as the human correlation-neglect baseline — cited in [Gao et al. 2026](https://arxiv.org/html/2610.06192v1)

### Inferences
- The proposed experiment's Bayesian benchmark (N agreeing judges, stated independent vs. sharing one source) maps cleanly onto the Young et al. Bayesian network and the correlation-neglect paradigm (Enke & Zimmermann). These give a ready-made human comparison.
- The common-cause case is normatively subtler than copying. If judges share a source but reason independently with noise, the posterior should be intermediate, not "one reading". The experiment should specify the generative model so that a precise Bayesian target exists. Gao et al. sidestep this by using only exact copies.

### Gaps
- No paper found tests LLMs on the classic "two witnesses who both heard it from the same person" common-cause testimony structure with a quantitative Bayesian target.
- Kawada & Kellis Sec. 5.6 results on correlated second messages could not be read; a follow-up fetch at a later offset is needed.

---

## 4. Correlated errors among LLM judges and ensembles: consequences for majority vote and juries

### Takeaway
Strong, converging measured evidence shows that LLM judge errors are highly correlated: about 2–3.5 effective independent votes from 6–10 judges. The correlation grows with capability and holds across providers. Majority voting and Dawid-Skene-style aggregation therefore fall well short of Condorcet predictions. All of this work measures correlation *statistically from outside*. None tests whether a judge discounts its peers' correlated consensus.

### Cited Findings
- **Kim, Garg, Peng, Garg, "Correlated Errors in Large Language Models", arXiv:2506.07962, ICML 2025 (PMLR 267)** — [arXiv](https://arxiv.org/abs/2506.07962v1); [PMLR](https://proceedings.mlr.press/v267/kim25e.html)
  - Scope: more than 350 LLMs on two leaderboards plus a resume-screening task.
  - On one leaderboard dataset, models agree 60% of the time when both err.
  - Larger and more accurate models have more correlated errors, even across distinct architectures and providers. Shared provider and architecture predict correlation.
  - The paper examines downstream effects on LLM-as-judge evaluation and on hiring ("algorithmic monoculture").
- **Goel et al., "Great Models Think Alike and this Undermines AI Oversight", arXiv:2502.04313 (Feb 2025; v2 Jun 2025)** — [arXiv](https://arxiv.org/abs/2502.04313)
  - Introduces the CAPA error-similarity metric.
  - LLM judges favour models similar to themselves, generalizing self-preference.
  - "Model mistakes are becoming more similar with increasing capabilities."
- **Kohli, "Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels", arXiv:2605.29800 (28 May 2026)** — [arXiv](https://arxiv.org/abs/2605.29800)
  - Panel: 9 frontier judges from 7 families, on 3 NLI datasets with 100 human labels per item, plus RewardBench.
  - The panel carries about 2 independent votes (Kish n_eff), so about 75% of nominal independence is lost.
  - Panel accuracy falls 8–22 pp short of a Condorcet-independent null.
  - The best single judge matches or beats the panel.
  - Aggregation methods close at most 11% of the gap, even with gold answers.
  - Robust to prompts, temperature and CoT.
- **Hossain, Yousefi, Lim, "Agreement Overstates Evidence: Error Dependence in LLM Judge Consensus", arXiv:2609.22512 (18 Sep 2026)** — [arXiv](https://arxiv.org/abs/2609.22512)
  - Mean pairwise error correlation is 0.21, and 10 judges are worth about 3.5 independent ones.
  - Dependence is stronger among high-accuracy frontier judges across providers.
  - In up to 28% of system comparisons, a significant difference disappears once shared errors are accounted for.
- **Amir, "Surface Form or Shared Belief? A Behavioral Test of Whether LLM Judge Agreement Is Diversifiable" (alphaXiv listing, 29 Sep 2026, listed under NeurIPS 2026; the arXiv number was not visible, so this needs verification)** — [alphaXiv](https://www.alphaxiv.org/abs/2611.surface-form-or-shared-belief)
  - Panel: 6 judges from 2 families. Baseline Kish n_eff was 1.706 (ChaosNLI) and 2.051 (RewardBench).
  - Giving each judge a different paraphrase changed n_eff by +0.122 (CI −0.015 to 0.257) and −0.015, missing the preregistered +0.5 target.
  - None of 47 unanimous errors became unanimously correct.
  - The author concludes that agreement reflects shared belief, not surface form.
- **Berti-Equille, "Where Is the Truth When AI Agents Disagree? Dependence-Aware Belief Propagation for Unsupervised Truth Discovery", arXiv:2611.04805 (3 Nov 2026)** — [arXiv](https://arxiv.org/abs/2611.04805)
  - Agents sharing a base model count as about one vote.
  - BP-TD beat majority vote at 0.716 vs. 0.624 (160 Qs) and 0.707 vs. 0.674 (10k Qs, MMLU, 13 agents).
  - Decorrelation hurts when the largest correlated bloc is the strongest, and no label-free statistic distinguishes the two cases.
  - It is an external aggregator and does not test LLM behaviour.
- **"Consensus is Not Verification: Why Crowd Wisdom Strategies Fail for LLM Truthfulness" (arXiv:2603.06612, 2026)** — [arXiv](https://arxiv.org/html/2603.06612)
  - Per the search snippet, model pairs agree above chance even on random strings, which points to shared inductive biases.
  - Aggregating correlated models raises consensus without raising accuracy.
  - Not fully read.
- **Batra et al., "Who Convinced Whom? Tracing How LLMs Change Their Minds in Multi-Agent Systems", arXiv:2610.35930 (18 Oct 2026)** — [arXiv](https://arxiv.org/abs/2610.35930)
  - Debate vs. independent-reflection control: debate increased unanimous wrong answers by 3.1–7.4 pp.
  - Longer debates increased correlation of correctness across agents.
  - A stated *track record* shifted deference more than professional-status cues.
- **Shu, "Forged Peer Judgments Mislead Multimodal LLM Judge Panels", arXiv:2608.07920 (8 Aug 2026)** — [arXiv](https://arxiv.org/html/2608.07920v1)
  - Panel: 7 VLM judges.
  - Quoting one peer's verdict creates anchoring gaps of 18.9 pp (peer) and 26.4 pp (self-quote).
  - Relabeling one's own statement as a peer's changed the broken rate by only −0.17 pp. The author calls judges "source-blind".
  - Fabricated wrong peer quotes overturn correct verdicts at 33–35%.
  - Panel-consensus verification blocked 84.9% of attacks.
  - Only one peer is shown, and independence is not varied.
- **"Blind to the Pivotal Vote" (arXiv:2608.06940, 2026)** argues that aggregate independence metrics (e.g. Kohli's n_eff) miss value concentrated in a minority of queries — [arXiv](https://arxiv.org/html/2608.06940). Seen in a search snippet only.
- **Conformity to agreeing peers:** BenchForm (Weng et al., arXiv:2501.13381, ICLR 2025): with 7 agents (1 subject plus 6), larger majority size increases conformity more than longer interaction, and a single dissenter reduces conformity — [arXiv](https://arxiv.org/html/2501.13381v2)
- **Further conformity results (snippet level):**
  - Modal adoption of majority answers up to 85.5% in unguided debate — [arXiv:2605.00914](https://arxiv.org/html/2605.00914)
  - Lone dissenters are the most likely to switch (S=0.72) — [arXiv:2405.03862](https://arxiv.org/pdf/2405.03862)
- **Panels/juries [not re-verified this session]:**
  - Verga et al., "Replacing Judges with Juries" (PoLL, arXiv:2404.18796, 2024) argue that a panel of diverse smaller models reduces intra-model bias vs. a single GPT-4 judge — [arXiv](https://arxiv.org/abs/2404.18796)
  - Schoenegger et al., "Wisdom of the Silicon Crowd" (arXiv:2402.19379, 2024) found that a 12-LLM ensemble's forecasts rivalled a human crowd — [arXiv](https://arxiv.org/abs/2402.19379)

### Inferences
- The "effective votes ≈ 2–3.5 out of 6–10" findings give the experiment a strong motivation. The *normatively correct* response of an LLM judge shown "9 judges agree" is far less updating than a Condorcet-independent reading implies, even when the judges are described as independent.
- BenchForm and the debate-conformity results show that LLMs update *more* as majority size grows. Combined with Shu's finding that judges are source-blind, the prediction is weak sensitivity to the independent vs. shared-source framing. That would make a useful, quantifiable "correlation-neglect" finding.

### Gaps
- No study found has a judge see N agreeing peer verdicts with stated independence vs. a stated shared source and compare its update to a Bayesian benchmark. This is the proposed experiment's niche.
- Model identities in Kohli and in Hossain et al. were not visible in the abstracts.

---

## 5. Source reliability and credibility weighting by LLMs

### Takeaway
LLMs do discriminate source types in a consistent, roughly human-like hierarchy: government > newspaper > individual/social media. They prefer more popular sources and weight a stated track record. Repetition and majority signals readily override these credibility preferences. Credibility prompting helps only partly.

### Cited Findings
- Schuster et al. 2026, 13 models:
  - Inter-type preferences are strictly transitive, with mean Kendall's W = 0.74. 11 of 13 models prefer institutional over individual sources.
  - All models prefer more popular sources (circulation or follower counts).
  - Sociodemographic effects are weak.
  - Prompted credibility judgments matched behaviour in 139 of 195 cases but flipped in 38.
  - Source: [arXiv](https://arxiv.org/html/2601.03746v1)
- Batra et al. 2026: stated track record moved agents more than professional status — [arXiv](https://arxiv.org/abs/2610.35930)
- Ge et al. 2025: injecting source-credibility backgrounds at generation improved fact-checking F1 by about 10 points (Llama-3.1). Filtering at retrieval sometimes hurt — [arXiv](https://arxiv.org/html/2505.17762)
- Shu 2026: the peer vs. self label had no effect on anchoring (−0.17 pp) — [arXiv](https://arxiv.org/html/2608.07920v1)

### Inferences
- LLMs encode source *type* credibility but treat count and repetition as a strong, partly independent cue. This mirrors the human "correlation neglect" finding. The tension between a credibility cue and a count cue is exactly what the independent vs. shared-source manipulation probes.

### Gaps
- I found no study testing whether LLMs adjust credibility weights by *dependence structure*, as opposed to source type or popularity.

---

## 6. Explicit gap statements: is independence-aware aggregation by LLMs untested?

### Takeaway
Several 2026 papers explicitly flag the gap. Gao et al. say they do not model shared failure modes or common-origin dependence and call for an oracle that does. Amir calls for genuinely diverse private-information checks. Statistical judge-correlation papers model dependence only externally. One adjacent question remains untested: whether an LLM judge, given stated dependence information, discounts correlated consensus as a Bayesian would.

### Cited Findings
- Gao et al. 2026, stated limitation: provenance is honest and exact, and "forged identifiers, relays that alter content, and shared failure modes are not modelled". The authors call for an oracle that models these. They run no general "common origin" condition. Their closest condition, a web declaration that copies "are not independent sources", lowered duplicate weight to 0.07–0.18 — [arXiv](https://arxiv.org/html/2610.06192v1)
- Amir 2026: genuinely diverse checks require "a private information source, such as tool execution, distinct retrieval sources, or human review, which this study does not test" — [alphaXiv](https://www.alphaxiv.org/abs/2611.surface-form-or-shared-belief)
- Naphade 2026 does not measure source independence or credibility, and URL and date metadata were deliberately withheld — [arXiv](https://arxiv.org/html/2601.06189v1)
- Berti-Equille 2026 handles dependence algorithmically and finds no label-free statistic that tells when decorrelation helps — [arXiv](https://arxiv.org/abs/2611.04805)
- Shu 2026 shows one peer only, with independence asserted but not varied, and leaves panel-size sensitivity untested — [arXiv](https://arxiv.org/html/2608.07920v1)

### Inferences
- **Novelty assessment:** the general phenomenon is now partially covered, namely that LLMs over-count restated or copied evidence and that explicit labels reduce it (Gao et al., Oct 2026; Schuster et al., Jan 2026). The proposed experiment remains distinct on four counts:
  1. Its evidence is LLM *judge verdicts / consensus* rather than sensor readings or documents.
  2. It manipulates *common-cause* dependence ("all relied on one shared source") rather than literal forwarding or copying.
  3. It sweeps N agreeing judges with a Bayesian benchmark for each.
  4. It sits in the LLM-as-judge oversight setting, where Kohli and Hossain show real panels are about 2–3.5 effective votes.
- Recommended positioning:
  - Cite Gao et al. as the closest precedent, for copies vs. sources with an exact oracle.
  - Cite Schuster et al. for same-source repetition.
  - Cite Kohli, Hossain, Kim and Goel for real-world correlated judges.
  - Cite BenchForm for majority-size conformity.
  - Cite Young et al. (*Cognition* 2025) and Enke & Zimmermann (2019) for the human Bayesian and correlation-neglect baselines.
- Design implications drawn from prior results:
  - (a) Control for presentation format (separate blocks vs. merged header), given Schuster's 1-table vs. 2-table effect.
  - (b) Include an explicit-declaration arm vs. a subtle-provenance arm, given Gao's finding that a field guide is weak and a declaration is strong.
  - (c) Vary reasoning effort, since higher effort lowered copy weight in Gao et al.
  - (d) Specify the common-cause generative model so the Bayesian target is intermediate rather than "count as one".

### Gaps
- Kurfalı & Östling (2025), cited by Gao et al. as LLM repetition/source-preference work, was not located or verified.
- 2026 preprints are recent and mostly unreviewed. Several (Gao et al., Kohli, Shu, Amir, Naphade) are single-lab or single-author.
- The arXiv ID for Amir 2026 could not be confirmed. The alphaXiv slug is not a standard arXiv ID.

# Knowledge Conflicts in LLMs and Benchmarks of LLM Belief Updating Against Bayesian / Ideal-Observer Models

Scope note: written 22 Nov 2026 for a proposed experiment that crosses direct-evidence strength (none/recall, noisy, partial, clean) with displayed consensus and fits each model to a Bayesian ideal observer to estimate a "social-evidence exchange rate". Items marked **[abstract-level]** were checked only against the arXiv abstract page this session. Items marked **[from prior knowledge, not re-fetched]** come from my training knowledge (cutoff June 2026) and were not re-opened this session. Verify both kinds before citing numbers in a manuscript.

## Q1. Knowledge-conflict papers: how does evidence strength or plausibility change reliance on context?

### Takeaway
Across the literature, context reliance is graded rather than all-or-none. Models adopt conflicting context more when (a) the context is coherent and plausible, (b) the context's answer deviates less from the truth, (c) the model's prior confidence or "memory strength" is lower, and (d) more documents, or more paraphrases, back the context answer (majority rule). Stronger and larger models resist context more. No knowledge-conflict paper I found fits a normative ideal-observer model with estimated weights. They report adoption rates and correlations.

### Cited Findings
- **Adaptive Chameleon or Stubborn Sloth** (Xie, Zhang, Chen, Lou, Su; arXiv 2305.13300, May 2023; ICLR 2024 Spotlight). LLMs "can be highly receptive to external evidence even when that conflicts with their parametric memory, given that the external evidence is coherent and convincing." When external evidence mixes memory-consistent and conflicting information, models show "a strong confirmation bias." The authors elicit each model's parametric memory first, then construct counter-memory evidence to match it. The abstract gives no numbers. **[abstract-level]** — [arXiv 2305.13300](https://arxiv.org/abs/2305.13300)
- **ClashEval** (Wu, Wu, Zou; arXiv 2404.10198, Apr 2024, v3 Feb 2025). The benchmark has more than 1,200 questions in six domains (drug dosages, Olympic records, locations, etc.). Answers in the retrieved content are perturbed "from subtle to blatant errors," and six top LLMs are tested, including GPT-4o. Models adopt incorrect retrieved content, overriding correct priors, "over 60% of the time." Models are less likely to adopt content that deviates further from the truth. A model is more likely to adopt context when its token-probability confidence in its own initial answer is lower. This is the closest existing design to a graded evidence-plausibility manipulation. **[abstract-level]** — [arXiv 2404.10198](https://arxiv.org/abs/2404.10198)
- **Tug-of-War Between Knowledge** (Jin et al.; arXiv 2402.14409, Feb 2024; LREC-COLING 2024). When context documents conflict with each other, models follow a **majority rule**, trusting the answer that appears more often. They show **confirmation bias** toward memory-consistent evidence and an availability bias toward common knowledge. Stronger models show a "Dunning-Kruger"-like pattern, "persistently favoring their faulty internal memory even when correct evidence is provided." The paper proposes CD2 contrastive decoding as a fix. **[abstract-level]** — [arXiv 2402.14409](https://arxiv.org/abs/2402.14409)
- **Memory strength × evidence style** (Li, Zhou, Qiao, Nguyen, Wang, Li; arXiv 2409.10955, v2 Jul 2025). The authors measure memory strength as the negative entropy of answer clusters across 7 paraphrases of each question, on a scale from −2 to 0 that they bin into four levels. Across ChatGPT, GPT-4, LLaMA2-7B/70B, LLaMA3.2-3B and Claude 3.5 (popQA, NQ), the share of answers taken from memory rises monotonically with memory strength. GPT-4 answers almost 50% of high-memory-strength NQ questions from memory despite counter-evidence. Replacing 3 sentences of repeated direct evidence with direct evidence plus paraphrases more than halves memory-reliance on popQA (GPT-4 2.57% → 1.29%; LLaMA3.2-3B 2.56% → 1.07%) and on NQ (ChatGPT 22.06% → 9.55%). Simple repetition helps little for some models. Putting the counter-memory option first raises memory reliance for all six models. — [arXiv 2409.10955v2](https://arxiv.org/html/2409.10955v2)
- **GroupQA** (Naphade; arXiv 2601.06189, Jan 2026, submitted to ACL ARR). The dataset has 1,635 contested questions and 15,058 stance- and strength-annotated documents. Paraphrasing an argument can persuade models more than "distinct, independent support." Models favour evidence presented first. Larger models are "increasingly resistant to adapt to presented evidence." LLM explanations of group-based answers are unfaithful. The abstract gives no effect sizes. **[abstract-level]** — [arXiv 2601.06189](https://arxiv.org/abs/2601.06189)
- **Task dependence** (Sun, Bai, Dredze; arXiv 2506.06485; ACL 2026 Findings). Context–memory conflict has minimal impact on tasks needing little knowledge, but it significantly impairs knowledge-intensive tasks. **[search-snippet level]** — [arXiv 2506.06485](https://arxiv.org/html/2506.06485v3)
- Other relevant papers, **[from prior knowledge, not re-fetched]**:
  - Longpre et al. 2021, "Entity-Based Knowledge Conflicts in QA": the origin of the entity-substitution paradigm; models over-rely on parametric memory and hallucinate — [arXiv 2109.05052](https://arxiv.org/abs/2109.05052)
  - Chen et al. 2022, "Rich Knowledge Sources Bring Complex Knowledge Conflicts" — [arXiv 2210.13701](https://arxiv.org/abs/2210.13701)
  - Wan, Wallace, Klein 2024, "What Evidence Do Language Models Find Convincing?" (ConflictingQA): models weight a document's relevance to the query heavily and largely ignore stylistic credibility cues such as references or neutral tone — [arXiv 2402.11782](https://arxiv.org/abs/2402.11782)
  - Du et al. 2024, "Context versus Prior Knowledge in Language Models": information-theoretic "persuasion" and "susceptibility" scores per entity — [arXiv 2404.04633](https://arxiv.org/abs/2404.04633)
  - Xu et al. 2024 survey of knowledge conflicts, covering context–memory, inter-context and intra-memory conflict — [arXiv 2403.08319](https://arxiv.org/abs/2403.08319)

### Inferences
- The knowledge-conflict literature already shows the ingredients of a "count" effect on the context side. These are majority rule across documents (Jin et al.) and the effect of the number of paraphrases (Li et al.). In those designs, though, "how many sources agree" is confounded with the amount and redundancy of text. GroupQA's finding that paraphrase beats independent support shows that models do not discount correlated sources the way an ideal observer would. That bears directly on whether "N agreeing judges" is treated as N independent signals.
- ClashEval's two moderators (perturbation size and prior token probability) are effectively a likelihood term and a prior term. They could be refit in log-odds form, but the paper reports them descriptively.
- The memory-strength operationalisation in arXiv 2409.10955 (answer entropy across paraphrases) is a cheap, model-specific prior-strength covariate that could be adopted directly for the "none/recall" arm.

### Gaps
- I found no knowledge-conflict paper that estimates separate weights for evidence and for parametric prior in log-odds space against a normative benchmark.
- Per-level adoption curves for ClashEval and quantitative majority-rule curves for Tug-of-War were not retrieved; only the abstracts were read. The full PDFs are needed for numbers.

## Q2. LLMs as Bayesian belief updaters: which studies fit ideal-observer models with weights on prior vs likelihood?

### Takeaway
A small but growing set of papers (2025–2026) benchmarks LLM updates against Bayes in log-odds form. The common pattern is **under-updating or conservatism** in base or pre-trained models: slopes on the log likelihood ratio are below 1 and grow with scale. Social and advice settings are the exception, where models **over-weight contradictory or social input**. The closest existing method to the proposed design regresses the log-odds of the choice on indicators or log likelihood ratios for private and public signals (arXiv 2508.14918). The "Cognitive biases as Bayesian probability weighting" framework from human research gives the standard γ-weighted parameterisation that separates conservatism from base-rate neglect.

### Cited Findings
- **"Are LLM Belief Updates Consistent with Bayes' Theorem?"** (Imran et al.; arXiv 2507.17951, Jul 2025).
  - The authors define the **Bayesian Coherence Coefficient (BCC)**: the correlation between the expected update (the log likelihood ratio) and the observed update (log-odds change from prior to posterior).
  - Credences are read from cumulative token log-probabilities, and prior, likelihood and posterior each come from separate model instances.
  - The dataset has 6,460 tuples generated by GPT-4o across 10 categories. Only pre-trained models up to about 14B parameters are tested (Falcon 3, Llama 3, Qwen 2.5, GPT-2, Pythia).
  - BCC is above 0 for every model and correlates with log parameter count (r = 0.906). Qwen 2.5 14.77B reaches 0.743 and Pythia 12B 0.681, versus about 0.48–0.52 for the smallest models.
  - The update gradient (observed vs expected update) is **below 1 for all models**, meaning under-updating or conservatism, with larger models closer to 1.
  - BCC correlates with BBH, GPQA, MMLU-Pro and MATH scores.
  - — [arXiv 2507.17951](https://arxiv.org/html/2507.17951v1)
- **Bayesian Teaching** (Qiu, Sha, Allen, Kim, Linzen, van Steenkiste; arXiv 2503.17523, Mar 2025). Published in *Nature Communications* 17:1238 on 7 Jan 2026, doi 10.1038/s41467-025-67998-6.
  - Off-the-shelf LLMs fall far short of a Bayesian assistant on a multi-round flight-recommendation task. Performance "often plateaus after a single interaction."
  - Fine-tuning LLMs to imitate the Bayesian model's predictions ("Bayesian teaching") improves updating and transfers to hotel recommendation and web shopping.
  - The Bayesian model's "educated guesses" are a better training signal than the correct answers.
  - The benchmark is normative, but there is no per-model weight fit.
  - — [arXiv 2503.17523](https://arxiv.org/abs/2503.17523); [PMC12864730](https://pmc.ncbi.nlm.nih.gov/articles/PMC12864730)
- **BayesBench / "Emergent Bayesian Behaviour and Optimal Cue Combination in LLMs"** (Ma, Wang, Fountas; arXiv 2512.02719, Dec 2025). The paper applies psychophysics-style magnitude estimation (length, location, distance, duration) over text and image, with ablations of noise and context, to 9 LLMs plus human data. It introduces a **Bayesian Consistency Score**, which "detects Bayes-consistent behavioural shifts even when accuracy saturates." GPT-5 Mini reached perfect text accuracy but did not integrate visual cues efficiently. This is the closest existing analogue to reliability-weighted cue combination (inverse-variance weighting). The abstract does not describe the fitting details. **[abstract-level]** — [arXiv 2512.02719](https://arxiv.org/abs/2512.02719)
- **Human-side parameterisation to borrow.** "Cognitive biases as Bayesian probability weighting in context" writes Bayes in log-odds form (posterior log odds = log prior odds + LLR) and adds a weight γ on the prior-versus-evidence balance. Higher γ means conservatism and lower γ means base-rate neglect. The paper applies it to urn and cab tasks. — [PMC12366471](https://pmc.ncbi.nlm.nih.gov/articles/PMC12366471/)
- **Agent-setting miscalibration.** "Miscalibrated Belief Updates in LLM Agents under Strategic Uncertainty" (OpenReview) reports base-rate neglect, and updates only weakly correlated with, and inflated relative to, the Bayesian signal. **[search-snippet level; not opened]** — [OpenReview 7cRVi47XT0](https://openreview.net/forum?id=7cRVi47XT0)
- **BASIL** ("Bayesian Assessment of Sycophancy in LLMs"; arXiv 2508.16846) frames sycophancy as deviation from Bayesian updating. A snippet says prior work found LLM updates deviate from Bayes more than human updates do. **[search-snippet level; not opened]** — [arXiv 2508.16846](https://arxiv.org/pdf/2508.16846)
- Other relevant papers, **[from prior knowledge, not re-fetched]**:
  - Falck et al., "Is In-Context Learning in LLMs Bayesian? A Martingale Perspective" (ICML 2024): ICL violates the martingale property — [arXiv 2406.00793](https://arxiv.org/abs/2406.00793)
  - Zhu & Griffiths 2024, "Incoherent Probability Judgments in LLMs": LLM probability judgments show human-like incoherence consistent with a Bayesian-sampler account — [arXiv 2401.16646](https://arxiv.org/abs/2401.16646)
  - Arora et al. 2024, "Bayesian Scaling Laws for In-Context Learning" — [arXiv 2410.16531](https://arxiv.org/abs/2410.16531)
  - Xie et al. 2021, "An Explanation of In-context Learning as Implicit Bayesian Inference" — [arXiv 2111.02080](https://arxiv.org/abs/2111.02080)
  - Binz & Schulz 2023 (PNAS), cognitive-psychology vignettes including base-rate problems for GPT-3 — [arXiv 2206.14576](https://arxiv.org/abs/2206.14576)

### Inferences
- The standard estimable model for the proposed experiment is a logistic or log-odds regression: logit P(answer = A) = β0 + w_prior·(log prior odds) + w_ev·LLR_evidence + w_soc·Σ_j LLR_judge_j. Ideal-observer weights are all 1 when the LLRs are computed from the stated or true reliabilities.
  - w_ev < 1 indicates conservatism toward evidence. w_prior < 1 indicates base-rate neglect, and w_prior > 1 indicates over-reliance on memory.
  - The **social-evidence exchange rate** is (w_ev·LLR_ev)/(w_soc·LLR_judge): the number of agreeing judges whose weighted LLR equals one piece of evidence. Its normative counterpart is LLR_ev/LLR_judge.
- Because the pre-trained models in 2507.17951 under-update evidence, while the social-advice papers (Q3) show over-weighting of social input, the exchange rate may be biased toward consensus relative to normative. This is a testable prediction, not a finding.
- The Bayesian Consistency Score idea in 2512.02719 directly addresses the user's ceiling problem. It tests whether behaviour shifts in the Bayes-predicted direction even when accuracy saturates.

### Gaps
- I could not find a paper that fits the γ-weighted log-odds model with **separate** prior and likelihood weights to frontier instruction-tuned LLMs on factual QA. 2507.17951 covers base models of 14B parameters or fewer and reports one slope.
- Fitting details for BayesBench were not retrieved.

## Q3. LLM combination of testimony + evidence (advice-taking, judge-advisor, conformity), and has anyone done an ideal-observer analysis of social information vs evidence?

### Takeaway
**Yes, partially.** Two papers do something close to the proposed analysis.
- Zhong et al. 2025 (arXiv 2508.14918) adapt an **information-cascade** paradigm. They regress choice log-odds on private-signal and public-signal (advisor) indicators across 9 frontier LLMs, with a rational benchmark of β = 1. At high uncertainty, public signals are over-weighted (β ≈ 1.55) relative to private evidence (β ≈ 0.81).
- Kumaran et al. 2025/2026 (Google DeepMind; arXiv 2507.03120; *Nature Machine Intelligence* 2026) compare LLM confidence updates after advice to normative Bayesian updating. They find **over-weighting of contradictory advice** plus a choice-supportive bias.

Neither study varies direct-evidence strength in graded steps against consensus size in factual QA, and neither reports an "exchange rate". That combination appears to be novel.

### Cited Findings
- **Zhong et al., "Disentangling the Drivers of LLM Social Conformity: An Uncertainty-Moderated Dual-Process Mechanism"** (arXiv 2508.14918, 17 Aug 2025).
  - **Models:** nine, namely GPT-4o, o4-mini, Mistral Small 3.1, Claude 3.7 Sonnet, Gemini 2.5 Flash, Gemini 2.5 Pro, Llama 4 Maverick, DeepSeek-R1 and Qwen3-235B. There are 52 trials per task, with 3 runs per model.
  - **Design:** one private cue, plus 1–3 advisor decisions labelled human or AI, each correct with probability q. Medical uses q = 0.667, legal q = 0.55 (high uncertainty) and investment q = 0.70.
  - **Model:** a linear mixed-effects regression of choice log-odds on private, human-public and AI-public indicators.
  - **Results, legal (high uncertainty):** private β = 0.813, human-public β = 1.553, AI-public β = 1.556.
  - **Results, medical:** private ≈ 0.567, human ≈ 0.664, AI ≈ 0.660.
  - **Results, investment:** private ≈ 0.850, human ≈ 0.710, AI ≈ 0.707.
  - **Other:** human and AI advisors are weighted identically. The model-level random effect had zero variance.
  - **Elicitation:** confidence is verbalised on a 50–100 scale after chain-of-thought.
  - **Limitation (noted by the fetch):** q is confounded with scenario. The study is a vignette decision task, not factual QA.
  - — [arXiv 2508.14918 (HTML)](https://arxiv.org/html/2508.14918); [abstract](https://arxiv.org/abs/2508.14918)
- **Kumaran, Fleming, Markeeva, … De Martino, Veličković, Pătrăucean, "How Overconfidence in Initial Choices and Underconfidence Under Criticism Modulate Change of Mind in LLMs"** (arXiv 2507.03120, 3 Jul 2025). Published as "Competing Biases underlie Overconfidence and Underconfidence in LLMs" in *Nature Machine Intelligence* (2026).
  - **Models:** Gemma 3, GPT-4o and o1-preview.
  - **Paradigm:** elicits confidence "without creating memory of their initial judgments" by toggling whether the initial answer is visible.
  - **Finding 1:** a pronounced **choice-supportive bias**, in which seeing its own answer boosts confidence.
  - **Finding 2:** models "markedly overweight inconsistent compared to consistent advice," which "deviates qualitatively from normative Bayesian updating."
  - **Contrast with humans:** this is the opposite of human egocentric discounting.
  - **[abstract-level; Nature page paywalled/redirected]** — [arXiv 2507.03120](https://arxiv.org/abs/2507.03120); [Nature MI](https://www.nature.com/articles/s42256-026-01217-9)
- **BenchForm, "Do as We Do, Not as You Think: the Conformity of LLMs"** (Weng et al.; arXiv 2501.13381; ICLR 2025 Oral).
  - **Setup:** Asch-style, with one subject agent and 6 others.
  - **Majority size:** conformity rises with majority size. For Llama3-70B the conformity rate falls from 69.9% to 32.6% when the majority shrinks from 6 to 3. Cutting interaction rounds from 5 to 1 only drops it to 62.7%.
  - **Unanimity:** there is a jump between majorities of 5 and 6 (no dissenter), which mirrors the human unanimity effect.
  - **Not universal:** Qwen2-72B did not follow the trend on one metric.
  - **[search-snippet level]** — [arXiv 2501.13381](https://arxiv.org/html/2501.13381v2)
- **"Conformity and Social Impact on AI Agents"** (arXiv 2601.05384, Jan 2026). For multimodal agents, some models show conformity rising monotonically up to N = 10, while others saturate at N ≈ 3–4 (Asch-like). **[search-snippet level]** — [arXiv 2601.05384](https://arxiv.org/html/2601.05384)
- **MUSE, "It's Not Always Sycophancy: Measuring LLM Conformity as a Function of Epistemic Uncertainty"** (Guo, …, Malin; arXiv 2605.27288, 26 May 2026). This two-stage framework maps per-query epistemic uncertainty against yielding to user pushback. It separates "sycophantic conformity," which occurs even under certainty, from "uncertainty-driven conformity." Both grow with the user's perceived expertise and the plausibility of the suggestion. No Bayesian fit appears in the abstract. **[abstract-level]** — [arXiv 2605.27288](https://arxiv.org/abs/2605.27288)
- **Group conformity in multi-agent debate** (arXiv 2506.01332): agents align with numerically dominant groups or with more capable agents. **[search-snippet level]** — [arXiv 2506.01332](https://arxiv.org/html/2506.01332v1)
- **Human baseline for weight of advice.** A meta-analysis (k = 346) reports a pooled weight of advice of 0.39, indicating egocentric discounting. WOA = (final − initial)/(advice − initial). — [meta-analysis PDF](https://d-nb.info/1271324393/34)
- **LLM as judge over human vs AI advisors** (arXiv 2504.13871). The authors compute an implicit advisor weight from the distance between the final prediction and each advisor's prediction. The focus is identity bias, not normative fitting. **[search-snippet level]** — [arXiv 2504.13871](https://arxiv.org/pdf/2504.13871)
- **Theoretical baseline.** In Bayesian social learning, a neighbour's decision carries roughly the information of that neighbour's private evidence, so an ideal observer counts it as evidence with LLR = log(q/(1−q)) **if independent**. — [arXiv 1810.05909](https://arxiv.org/pdf/1810.05909)

### Inferences
- **What remains open.** The direction of the social bias is inconsistent across studies.
  - Zhong et al. find over-weighting of public signals only at high uncertainty, and under-weighting of everything at low or medium uncertainty.
  - Kumaran et al. find over-weighting of contradictory advice.
  - The proposed experiment can adjudicate, because it manipulates evidence strength within-item rather than through scenario confounds.
- **Methods to borrow:**
  1. From Zhong et al.: regression of log-odds on per-source indicators, with a mixed-effects intercept per model and β = 1 as the rational benchmark. This should be upgraded to LLR-scaled regressors so that weights are comparable across evidence levels.
  2. From Kumaran et al.: the visible vs hidden initial-answer manipulation, to separate the choice-supportive bias from social weighting. This matters if the model answers before seeing the consensus.
  3. From BenchForm: majority size 1–6 and a unanimity vs one-dissenter contrast, to test whether weight scales linearly with N, as the ideal observer predicts, or saturates.
- **Normative caveat.** If displayed judges are LLMs sharing training data, their errors are correlated, so the ideal-observer LLR per judge is less than log(q/(1−q)). The "normative exchange rate" should therefore be computed under both independence and an estimated error-correlation. GroupQA's paraphrase result suggests models do not discount redundancy.

### Gaps
- Full numbers from Kumaran et al. (the magnitude of over-weighting, and whether logits or verbal confidence were used) were not retrieved, because the Nature page redirected to login and the arXiv abstract has no numbers.
- No study found that estimates a "how many judges equal one piece of evidence" rate.
- No study found that crosses graded evidence quality with consensus size in factual QA.

## Q4. Evidence-strength manipulations for factual tasks that avoid ceiling effects (cf. Study 4, where clean evidence led to about 100% accuracy)

### Takeaway
Ceiling effects arise when evidence is *deterministic*: if the evidence is always right and readable, the ideal posterior is 1 and there is no room for consensus to matter. Designs that yield graded difficulty make the evidence **fallible by construction**, with a known, stated or empirically calibrated reliability. Alternatively, they degrade the evidence's diagnosticity, its plausibility or the model's ability to read it, or they stratify items by the model's prior memory strength.

### Cited Findings
- **Stated-reliability signals** (information-cascade style). Each source, private evidence included, is "correct with probability q." This sets the normative posterior below 1 by design and gives a known LLR per source. q values of 0.55–0.70 produced graded accuracy and confidence ("accuracy and confidence both rise with stronger evidence"). — [arXiv 2508.14918](https://arxiv.org/html/2508.14918)
- **Graded perturbation magnitude** (subtle to blatant). Adoption of the context answer falls as the context deviates further from the truth. — [ClashEval, arXiv 2404.10198](https://arxiv.org/abs/2404.10198)
- **Evidence style and quantity.** Responsiveness can be graded with the evidence format: single direct, repeated, paraphrased or indirect with details, and option order. — [arXiv 2409.10955](https://arxiv.org/html/2409.10955v2)
- **Prior or memory strength stratification.** Items can be binned by answer entropy across 7 paraphrases. High-memory items resist evidence. — [arXiv 2409.10955](https://arxiv.org/html/2409.10955v2)
- **Annotated evidence strength in document groups.** GroupQA documents carry stance plus qualitative strength labels, and the paper shows order and paraphrase effects. — [arXiv 2601.06189](https://arxiv.org/abs/2601.06189)
- **Psychophysics-style noise ablations** with a Bayes-consistency metric that works even at saturated accuracy. — [arXiv 2512.02719](https://arxiv.org/abs/2512.02719)

### Inferences
These are design suggestions derived from the findings above, not tested results.
- **Noisy arm.** Present evidence that is explicitly or implicitly fallible: an "OCR'd snippet", a "source that is correct 70% of the time", or a retrieved passage drawn from a pool in which a known fraction is perturbed (ClashEval-style). The ideal posterior then depends on q_evidence, and consensus can matter.
- **Partial arm.** Give evidence that eliminates some answer options but not all. Examples are a clue consistent with 2 of 4 MCQ options, or a redacted passage with the key entity masked but category information retained. The LLR is then computable as log(k_total/k_remaining) under a uniform prior.
- **Calibrate empirically.** For each evidence level, measure each model's no-consensus accuracy and use it to compute an *effective* LLR per model. Then fit w_soc against that. This avoids assuming the model reads the evidence perfectly.
- **Fictional or counterfactual entities.** Use these, or questions with closed-book accuracy near chance, for the "none/recall" baseline so that prior log-odds are near 0 and measurable. Otherwise use memory-strength bins as a covariate.
- **Within-item factorial design.** Cross evidence level with consensus size (0–N agreeing, plus direction congruent or incongruent with the evidence), and include conflict trials where the consensus opposes the evidence. Only the conflict trials identify the exchange rate. Congruent trials at ceiling carry no information about weights.
- **Check plausibility confounds.** Wan et al. 2024 and ClashEval show that plausibility and relevance drive adoption independently of stated reliability.

### Gaps
- I found no paper that explicitly addresses the "clean evidence leads to ceiling, which leads to a null consensus effect" problem in LLM consensus studies. The suggestions above are extrapolations.
- No validated dataset was found that offers graded "partial evidence" for factual QA with known LLRs. GroupQA's strength labels are qualitative.

## Q5. Best practices for eliciting probabilities from LLMs for model fitting

### Takeaway
There is no single best method. Verbalised-vs-token calibration comparisons are **protocol-sensitive**: the conditioning context, answer provenance and token readout can flip the sign of the calibration gap. For fitting log-odds models, the safer practice is to collect both token log-probabilities (where available) and a verbalised numeric probability, then check robustness of the fitted weights across both. Verbal confidence after chain-of-thought (as in Zhong et al.) is the de facto choice for closed API models.

### Cited Findings
- **Protocol sensitivity.** "Asking Is Not Enough" (Kim & Kang; arXiv 2605.27752, May 2026) reports that conditioning context changes the sign or magnitude of the verbalised-vs-token ECE gap. Token readout causes smaller but still sign-moving changes. Under default settings, instruct models are near parity. **[search-snippet level]** — [arXiv 2605.27752](https://arxiv.org/abs/2605.27752)
- **Verbalised can beat logprobs for RLHF models.** Tian et al. 2023, "Just Ask for Calibration", found verbalised confidence better calibrated than token probabilities for RLHF'd models such as gpt-3.5-turbo, and found raw probabilities over-confident. — [arXiv 2305.14975](https://arxiv.org/pdf/2305.14975)
- **Rescaling verbalised probabilities.** "Calibrating Verbalized Probabilities for LLMs" warns that re-softmaxing verbalised probabilities is problematic for temperature scaling. It proposes inverting them to logits, which is directly useful for log-odds regression. — [arXiv 2410.06707](https://arxiv.org/pdf/2410.06707)
- **Training verbal confidence.** ConfTuner trains verbalised confidence with a proper scoring rule. — [arXiv 2508.18847](https://arxiv.org/html/2508.18847v1)
- **Reasoning models.** A paper on the pitfalls of verbalised confidence priors for large reasoning models exists, but it was not opened. **[search-snippet level]** — [arXiv 2609.32470](https://arxiv.org/pdf/2609.32470)
- **Logprob credences in practice.** Imran et al. used cumulative token log-probs, with separate model instances for prior and posterior to avoid contamination. — [arXiv 2507.17951](https://arxiv.org/html/2507.17951v1)
- **Separate the initial answer from later updates.** Kumaran et al. separated confidence elicitation from memory of the initial answer, because seeing one's own answer inflates confidence (choice-supportive bias). — [arXiv 2507.03120](https://arxiv.org/abs/2507.03120)
- Other relevant papers, **[from prior knowledge, not re-fetched]**:
  - Xiong et al. 2023, "Can LLMs Express Their Uncertainty?": verbalised confidence is typically over-confident, often clustered at 80–100% in multiples of 5. Sampling-consistency plus verbal hybrids improve calibration — [arXiv 2306.13063](https://arxiv.org/abs/2306.13063)
  - Wang et al. 2024, "My Answer is C": first-token MCQ probabilities frequently mismatch the generated text answer, especially in instruction-tuned models — [arXiv 2402.14499](https://arxiv.org/abs/2402.14499)
  - Kadavath et al. 2022, "Language Models (Mostly) Know What They Know" — [arXiv 2207.05221](https://arxiv.org/abs/2207.05221)

### Inferences
- **Make the binary choice the primary dependent variable.** Fit choice probability with a logistic model, using repeated samples at temperature > 0 to estimate P(choice). Treat verbal probabilities as a secondary DV, transformed to logits and clipped (for example to [0.01, 0.99]). Verbal outputs cluster at round numbers, so the fitted weights will be noisier on that DV.
- **Elicit the prior separately.** Use a fresh context (as in Imran et al., and to avoid the Kumaran choice-supportive bias) so that w_prior is not contaminated by the model's own visible answer.
- **Treat reasoning effort as a factor.** For reasoning models, chain-of-thought can change effective weights, so the reasoning setting should be held fixed or manipulated deliberately.

### Gaps
- No source found directly compares *fitted Bayesian weights*, as opposed to calibration error, between logprob-based and verbalised elicitation. Whether the exchange-rate estimate is robust to elicitation method is an open empirical question.

# Human (and ideal-agent) weighting of consensus, number of sources, source independence and direct evidence: paradigms, normative models, benchmarks, and LLM replications

Notes compiled 22 Nov 2026. Each claim carries a source. "[Verified in full text]" means I read the relevant passage of the primary PDF in this session. "[Abstract/secondary only]" means I saw only an abstract, a search snippet or a citing paper. Formulas marked "[derivation]" are standard math that I wrote out myself. They are not quotations.

---

## Q1. Human sensitivity to source independence, the "illusion of consensus" and false consensus from repeated sources

### Takeaway
People reliably weight the *number* of agreeing sources. Their sensitivity to whether those sources are *independent* is weak and depends on context. In text and news formats where the dependency has to be inferred (Yousif et al. 2019), true and false consensus produce almost identical confidence. Sensitivity appears in three situations: when independence is made salient or causally explicit (Connor Desai et al. 2022), when the dependency is shown in a concrete urn/ball structure (Whalen et al. 2018), and when exposures are many (Connor Desai et al. 2025). Even then, people over-credit dependent sources compared with the Bayesian benchmark.

### Cited Findings

**Yousif, Aboody & Keil (2019), "The Illusion of Consensus: A Failure to Distinguish Between True and False Consensus," *Psychological Science*, doi:10.1177/0956797619856844** [Verified in full text] — [Psychological Science page](https://www.psychologicalscience.org/journals/psychological-science/0956797619856844/); [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)
- **Paradigm (Exp 1):** 240 US adults, 80 per condition, read fake news articles about the Japanese economy. Four articles were positive and one was negative. In the **true-consensus** condition the four positive articles each cited a different primary source. In the **false-consensus** condition all four cited the *same* primary source. The **no-consensus** baseline showed one positive and one negative article. The DV was agreement on a 0–100 scale. A source-recognition d′ test came afterwards to check that participants had noticed the sources. — [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)
- **Exp 1 results:** True consensus raised confidence above no consensus (t(158)=4.71, d=0.74). True and false consensus differed by only **~2 points on a 100-point scale** (t(158)=0.69, p>.50, d=0.12). False consensus raised confidence above no consensus by about a **23% increase** (t(158)=4.02, d=0.61). Participants did notice the sources: source-recognition d′ was 1.16 to 2.20 across conditions. — [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)
- **Exp 2** used student essays to minimise expertise inferences. True and false consensus again did not differ (t(158)=0.33, d=0.06). False consensus still beat no consensus (t(158)=3.34, d=0.50). — [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)
- **Exp 3** probed sources *before* the confidence judgement. True and false consensus were 3 points apart (t(158)=0.99, d=0.17). False consensus was 11 points (about 19%) above no consensus (d=0.51). — [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)
- **Exp 4** found that participants *explicitly* rated true consensus as more believable, yet still failed to discount false consensus in their judgements. The abstract says the illusion occurred "even immediately after participants explicitly stated that a true consensus was more believable." — [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)
- **Exp 5 ("bear sighting", a more knowable claim)** is the condition where people **did** discriminate. True consensus beat false consensus by 19 points (t(158)=4.82, d=0.77). False consensus did not differ from no consensus (4 points, d=0.17). The authors conclude the illusion "seems most robust for relatively unknowable information" and is "not merely the product of a simple source-counting heuristic." — [PDF](https://humintell.com/wp-content/uploads/2019/07/0956797619856844.pdf)

**Connor Desai, Xie & Hayes (2022), "Getting to the source of the illusion of consensus," *Cognition*, doi:10.1016/j.cognition.2022.105023** [Abstract/secondary only]
- Four experiments tested whether the illusion arises because people are unsure whether the *primary* sources are independent. The illusion appeared when the independence relationship was ambiguous and was **reduced** when independence between data sources was highlighted. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0010027722000117); [Bohrium summary](https://www.bohrium.com/paper-details/getting-to-the-source-of-the-illusion-of-consensus/813028760042340353-7415); [UNSW press release](https://www.eurekalert.org/news-releases/943498)
- A later paper describes the 2022 design as four agreeing tweets about a candidate's election win. The tweets cited either the same polling company or four different ones. Participants were more persuaded by independent consensus *only when source independence was strongly emphasized*. — [Connor Desai et al. 2025 CogSci, "Limits of repetition in the illusion of consensus"](https://escholarship.org/uc/item/0th217zh)

**Connor Desai et al. (2025, CogSci proceedings), "Limits of repetition in the illusion of consensus"** [Abstract/secondary only] — [eScholarship](https://escholarship.org/uc/item/0th217zh)
- The paper argues that earlier studies used only 3–4 informants. This study used social-media posts with up to **10 repeated exposures**. Dependent and independent consensus were weighted about the same when there were few claims. Independent consensus gained more influence as exposures increased, regardless of claim valence. This is directly relevant to an N-sweep design.

**"Explaining away the illusion of consensus" (2025), *Memory & Cognition*, doi:10.3758/s13421-025-01831-9** [Abstract/secondary only] — [Springer](https://link.springer.com/article/10.3758/s13421-025-01831-9)
- Four experiments. The illusion could be weakened or strengthened depending on whether participants received or generated a positive or negative reason for why information was repeated.

**Alister et al. (2024)** [secondary only]: people were insensitive to source independence unless it was clear that the primary source had influenced the re-poster's opinion. — summary via [search of Connor Desai et al. literature](https://escholarship.org/content/qt0th217zh/qt0th217zh.pdf)

**Whalen, Griffiths & Buchsbaum (2018), "Sensitivity to Shared Information in Social Learning," *Cognitive Science* 42:168–187, doi:10.1111/cogs.12485** [Verified in full text] — [PDF](https://sites.brown.edu/cocodevlab/files/2023/03/Sensitivity-to-Shared-Information-in-Social-Learning.pdf); [Princeton page](https://collaborate.princeton.edu/en/publications/sensitivity-to-shared-information-in-social-learning/)
- **Paradigm (adapted from Anderson & Holt 1997):** there are two urns. The red urn has 5/6 red balls; the blue urn has the proportions reversed. Three informants say which urn they think filled the bag. The participant privately draws one ball that *contradicts* them (blue), then rates or chooses which urn was used. Three dependency conditions:
  - (a) *independent testimony*: each informant draws their own ball;
  - (b) *sequential testimony*: each informant hears the earlier testimony, which is shared *social* information;
  - (c) *shared private data*: all informants see the same single ball, which is shared *asocial* information.
- The model has **zero free parameters**. Two variants were compared: informants who maximise and informants who probability-match.
- **Exp 1** (N=123 MTurk; n=37/41/45): condition had a significant effect on rating of the majority (F(2,120)=7.75, p<.001). Shared-private-data was weighted lower than independent and lower than sequential (t(84)=2.66, d=0.55). Sequential vs independent was **not** significant (t(76)=0.96, d=0.22). People were therefore sensitive to shared *asocial* data but not to shared *social* information. The probability-matching model fit well (Pearson r=.83).
- **Exp 2** (N=450; translucent jars; 90/10 urns; number of balls and number of informants manipulated): both number of balls (F(1,398)=73.13) and number of informants (F(1,398)=24.16) were significant predictors. The matching model again fit better than the maximizing model (maximizing r=.63).
- **Exp 3** (N=124; adds a low-probability diagnostic ball to enlarge predicted differences): F(2,121)=5.56. Sequential (d=0.65) and shared-private-data (d=0.66) differed from independent as predicted, so people were also sensitive to shared social information.
- The model rests on Bayes' rule with explicit testimony likelihoods (formulas in Q2).
- Mercier & Morin (2019) note that in Whalen et al., endorsement of the dependent (shared-evidence) informants was "higher than it should normatively be." — [Mercier & Morin 2019](https://www.cambridge.org/core/journals/evolutionary-human-sciences/article/majority-rules-how-good-are-we-at-aggregating-convergent-opinions/4EF8411F0637FFA1C0ADEFFB631A4874)

**Mercier & Morin (2019), "Majority rules: how good are we at aggregating convergent opinions?" *Evolutionary Human Sciences* 1:e6, doi:10.1017/ehs.2019.6** [Verified in full text] — [Cambridge](https://www.cambridge.org/core/journals/evolutionary-human-sciences/article/majority-rules-how-good-are-we-at-aggregating-convergent-opinions/4EF8411F0637FFA1C0ADEFFB631A4874)
- Five normative factors under a Condorcet framing: (a) relative size of the majority, (b) absolute size of the majority, (c) competence, (d) benevolence, (e) informational dependency. Only (e) is specific to majority rules.
- **Correlation presented statistically**, for example through previous correlated opinions (Maines 1996; Budescu & Yu 2007; Andersson et al. 2014; Yaniv et al. 2009): "participants robustly fail to take correlations between the informants' opinions into account."
- **Contact or common-source cues that are presented naturally** are often used:
  - Bloomfield & Hales (2009): informants who had seen each other's opinions got less weight.
  - Keshk (2012): a second informant who had seen the first got less weight, but only when participants were motivated to discount.
  - Wilder (1977): four informants were more persuasive as four individuals than as two groups of two, which was more persuasive than one group of four.
  - Harkins & Petty (1987): a three-student *committee* persuaded no more than one student, while three independent students persuaded more.
  - Conway & Schaller (2005): a choice ordered by the boss was discounted.
  - Mercier & Miton (2019): shared motivation and shared hearsay or perception were discounted.
  - Einav (2017): a developmental shift. Younger children favoured the interdependent group; older children and adults favoured the independent group.
- **Absolute and relative majority size** are used appropriately when individual informants are visible. Majority rules are *not* systematically followed when the information is a written number, for example "75% of people say."
- **Interpretation (authors' theory, not a measured finding):** "evolutionarily valid cues" such as seeing informants and specific contact cues are used by default. Abstract or statistical cues are ignored unless people are motivated or trained.

**Pilditch, Hahn, Fenton & Lagnado (2020), "Dependencies in evidential reports: the case for informational advantages," *Cognition* 204:104343** [Abstract/secondary only] — [UCL PDF](https://discovery.ucl.ac.uk/id/eprint/10108145/1/Dependencies%20in%20evidence%20reports%20-%20Pilditch,%20Hahn,%20Fenton,%20Lagnado.pdf); [Birkbeck](https://eprints.bbk.ac.uk/id/eprint/40763)
- The paper proves that some dependencies give an informational *advantage* over independence. This happens when observations are partial or contradictory, not when reports simply corroborate. Lay reasoners still wrongly avoid dependencies in those cases.
- A follow-up is Pilditch, Hahn & Lagnado (2025), "The problem of dependency," *Synthese*. — [ORA Oxford](https://ora.ox.ac.uk/objects/uuid:88c2a9ec-fbe8-49dd-82a5-0d40baf33f0b/files/r8k71nj66h)

### Inferences
- **Benchmark for an LLM independence manipulation.** Yousif-style text vignettes give a human "illusion index", defined as (False − None)/(True − None), of about 0.8–1.0 in Exps 1–3:
  - Exp 1: True−None ≈ 13 points and False−True ≈ −2, so the ratio is about 0.85.
  - The exact True−None gap in Exp 1 is inferred from the reported 23% and 2-point differences. Treat it as approximate.
  - For a knowable or perceptual claim (Exp 5), the index is about 0.2.

  An LLM study could report the same index across conditions.
- Whalen et al.'s urn task is the most directly "importable" paradigm for an ideal-observer study. It gives exact likelihoods, a parameter-free Bayesian prediction, three dependency structures, and private direct evidence (the participant's own ball) that conflicts with the majority. It already crosses number of informants × strength of direct evidence (number of balls). This maps onto the proposed factors (a) × (b) × (c).
- Human sensitivity depends on format: cues that are causal, visual or contact-based work, and statistical-correlation cues do not. LLM prompts that state "all four cite the same report" are closer to the Connor Desai or Yousif text format than to Whalen's concrete format. Running both would separate format effects from competence.
- Speculation: humans may treat secondary-source endorsement (different newspapers) as carrying extra weight beyond the primary source (Estlund 1994, as noted in Mercier & Morin). An LLM "illusion" might therefore be partly rational if the relays add vetting. The design should make relays pure copies.

### Gaps
- I did not obtain the full text of Connor Desai, Xie & Hayes (2022) or of the 2025 Memory & Cognition paper, so per-experiment effect sizes are missing.
- I did not verify the full citation for Alister et al. (2024). There is also Alister, Perfors, Ransom et al. on "source independence affects argument persuasiveness when the relevance is clear"; I saw it only as a secondary mention.
- No meta-analytic pooled estimate of the true-vs-false consensus gap was found.

---

## Q2. Normative models for combining testimony

### Takeaway
For conditionally independent sources, the ideal observer adds log-likelihood ratios: each agreeing source adds a fixed amount of log-odds. Shared-source dependence collapses N reports toward the evidential value of the single primary source. Sequential (cascade) dependence makes later reports progressively uninformative. Condorcet's theorem gives the majority-accuracy limit, and correlation caps the effective N. Bovens & Hartmann and Whalen et al. give explicit testimony likelihoods. Pilditch et al. show dependence is not *always* worse.

### Cited Findings

**General Bayesian testimony model (Whalen, Griffiths & Buchsbaum 2018)** [Verified in full text] — [PDF](https://sites.brown.edu/cocodevlab/files/2023/03/Sensitivity-to-Shared-Information-in-Social-Learning.pdf)
- Posterior given direct data d and testimonies t₁…tₙ:
  `p(h | d, t₁…tₙ) ∝ p(t₁…tₙ | d, h) · p(d | h) · p(h)`  (Eq. 1)
- Independent testimony:
  `p(t₁…tₙ | h) = ∏ᵢ p(tᵢ | h)`, with `p(tᵢ | h) = Σ_{dᵢ} p(dᵢ | h) p(tᵢ | dᵢ)`  (Eqs. 2–3)
  - Maximizing informant: `p(tᵢ = h* | dᵢ) = 1` for `h* = argmax_h p(dᵢ|h)p(h)`.
  - Probability-matching informant: `p(tᵢ = hᵢ | dᵢ) ∝ p(dᵢ|hᵢ)p(hᵢ)`.
- Sequential (shared social) testimony:
  `p(t₁…tₙ | h) = p(t₁|h) ∏_{i≥2} p(tᵢ | t₁…t_{i−1}, h)`, computed recursively  (Eqs. 4–5)
- Shared private data d′:
  `p(t₁…tₙ | h) = Σ_{d′} p(d′|h) ∏ᵢ p(tᵢ | d′, h)`  (Eq. 6)
  Once d′ is fixed, extra testimonies add no information. Under maximizing, N agreeing informants equal one informant.
- Worked example: with 5/6 urns, three independent informants saying "red" outweigh one private blue ball, so the observer should join the majority. Under shared data or (maximizing) sequential testimony, the observer should follow their own ball.

**Log-odds form of the ideal observer** [derivation]
- For binary H with symmetric source reliability r (P(say H | H) = r = P(say ¬H | ¬H)) and conditionally independent sources:
  `logit P(H | k agree, m disagree, e) = logit P(H) + (k − m)·log(r/(1−r)) + LLR(e)`
- With asymmetric hit rate hᵢ and false-alarm rate fᵢ, source i contributes `log(hᵢ/fᵢ)`.
- If all k sources merely relay one primary source of reliability r₀ (perfect copying), the contribution is `log(r₀/(1−r₀))` regardless of k.
- The ideal "N-to-evidence exchange rate" is the number of independent agreeing sources needed to offset direct evidence with likelihood ratio Λ: `k* = log Λ / log(r/(1−r))`. For dependent sources, k* → ∞ once the primary source's LLR is below log Λ.

**Bovens & Hartmann (2003), *Bayesian Epistemology* (OUP), partially-reliable-witness model** [from background knowledge; not re-verified in this session]
- Each witness is either *reliable* (prob ρ) and reports the truth, or a *randomizer* who reports "H" with prob a whatever the truth.
- Single-report likelihood ratio: `LR = [ρ + (1−ρ)a] / [(1−ρ)a]`.
- For n independent witnesses with independent reliability, LRs multiply.
- For witnesses whose reliability is a common latent variable, or who share a source, the joint likelihood must be marginalised over the shared variable. Coherent agreement then confirms less than the product. The book's results on when "more coherent" reports raise confidence follow from this setup.
- This model is useful when the LLM study wants to treat "source reliability" as unknown and jointly inferred.

**Condorcet Jury Theorem and correlated voters (Ladha 1992)** [formula = derivation; correlated-voter result from background knowledge]
- With n (odd) independent voters each correct with probability p > 1/2:
  `P_maj = Σ_{k=(n+1)/2}^{n} C(n,k) pᵏ (1−p)^{n−k}`, which tends to 1 as n → ∞.
- Mercier & Morin trace the normative rationale for following majorities to Condorcet (1785). They note that extensions hold "providing some conditions are met", independence among them. — [Mercier & Morin 2019](https://www.cambridge.org/core/journals/evolutionary-human-sciences/article/majority-rules-how-good-are-we-at-aggregating-convergent-opinions/4EF8411F0637FFA1C0ADEFFB631A4874)
- Ladha (1992, *American Journal of Political Science* 36:617–634) showed the theorem can survive positive correlation between votes if average competence is high enough relative to average pairwise correlation. High correlation destroys the convergence to 1.
- A useful approximation for equicorrelated (ρ) Gaussian-like signals [derivation]: the mean of n signals has variance `σ²(1+(n−1)ρ)/n`. The effective sample size is therefore `n_eff = n / (1 + (n−1)ρ)`, which tends to 1/ρ as n → ∞. ρ = 1 corresponds to a perfect shared source; ρ = 0 to full independence.

**Information cascades (Bikhchandani, Hirshleifer & Welch 1992, *JPE*; Banerjee 1992, *QJE*)** [model from background knowledge; citation confirmed via [Hashemi et al. 2026 reference list](https://arxiv.org/html/2610.30769)]
- Binary state, private signals of precision q > 1/2, sequential public actions.
- A rational agent's posterior log-odds = (number of *inferable* signals for A − for B) · log(q/(1−q)) + own signal.
- Once the inferred public signal difference reaches 2, private signals cannot overturn it. Agents then herd and their actions carry **zero** information for successors. This is the cleanest normative case of "N agreeing sources = O(1) evidence."

**Anderson & Holt (1997), "Information Cascades in the Laboratory," *American Economic Review* 87(5):847–862** [Abstract/secondary only] — [EconPapers](https://econpapers.repec.org/RePEc:aea:aecrev:v:87:y:1997:i:5:p:847-62)
- Subjects draw private balls from an unobserved urn (2/3 vs 1/3 composition), predict in sequence, and are paid for correct urn guesses. "Rational cascades formed in most periods in which such an imbalance occurred."
- Hung & Plott (2001) replicated the result and extended it to majority-rule and conformity-rewarding institutions. — [IDEAS](https://ideas.repec.org/a/aea/aecrev/v87y1997i5p847-62.html)
- Whalen et al. built their dependency paradigm on this design. — [Whalen et al. PDF](https://sites.brown.edu/cocodevlab/files/2023/03/Sensitivity-to-Shared-Information-in-Social-Learning.pdf)

**Dependence is not always bad: Pilditch et al. (2020)** [Abstract/secondary only] — [UCL PDF](https://discovery.ucl.ac.uk/id/eprint/10108145/1/Dependencies%20in%20evidence%20reports%20-%20Pilditch,%20Hahn,%20Fenton,%20Lagnado.pdf)
- Some dependency structures give an informational advantage over independence when reports are partial or contradictory. Corroborating dependent reports are still redundant.
- **Implication for normative modelling:** the ideal observer must model *how* reports are generated (Bayes-net structure), not just apply a discount.

### Inferences
- For the proposed LLM study, three normative regimes give sharply different predictions for the same k agreeing reports:
  - **independent:** slope log(r/(1−r)) per source;
  - **perfect shared source:** zero slope after the first report;
  - **cascade:** zero slope after the cascade threshold.
- A design that crosses k ∈ {1…10} with these structures and with direct-evidence Λ gives a clean fingerprint. In practice the "dependence discount" can be estimated as the ratio of the fitted per-source log-odds slope under shared vs independent conditions. The ideal value is 0 for pure copying and 1 for no discounting.
- The maximizing vs probability-matching informant assumption changes the predicted value of dependent testimony. Whalen found the matching model fits humans better. An LLM study should state which informant model the ideal observer assumes, and possibly fit both.

### Gaps
- I did not re-verify the exact Ladha (1992) sufficient condition or the Bovens & Hartmann formulas against primary text in this session. They are reproduced from background knowledge and should be checked before publication.
- The Hahn and colleagues "Bayesian argumentation" / source-reliability network papers (e.g., Hahn, Merdes & von Sydow on communication networks) were not retrieved.

---

## Q3. Measures (weight on advice, log-odds update weights, N-to-evidence trade-off, conservatism) and how they are estimated

### Takeaway
There are two standard toolkits:
- **Judge–advisor systems** for continuous estimates. Weight of advice (WOA) is about 0.3 on average, against a normative ~0.5 for an equally competent advisor ("egocentric discounting").
- **Grether-style log-odds regressions** for binary belief updating. Signal weight c < 1 ("underinference" or conservatism) is the dominant finding. Underinference gets worse with larger sample size N and higher diagnosticity, and is present even at N = 1.

Both port directly to LLMs and to an ideal-observer fit.

### Cited Findings

**Weight of advice (judge–advisor system)**
- `WOA = (final − initial) / (advice − initial)`. 0 means advice ignored; 1 means advice fully adopted. — [Schultze et al. / Psych. topics summary via Springer 2022](https://link.springer.com/article/10.1007/s12144-022-03573-2); [CHI 2025 "To Rely or Not to Rely?"](https://arxiv.org/html/2412.15584)
- The mean adjustment toward advice is typically around **30%** (Soll & Larrick 2009). Taking 50% of an equally good advisor's estimate is the rational benchmark (Larrick & Soll 2006). — [Springer 2022 paper](https://link.springer.com/article/10.1007/s12144-022-03573-2)
- Egocentric discounting is under-weighting of advice relative to the normative weight. An informational-asymmetry account attributes it to better access to one's own reasons. — [Yaniv 2004 / Yaniv & Kleinberger, HUJI record](https://cris.huji.ac.il/en/publications/advice-taking-in-decision-making-egocentric-discounting-and-reput/); [Springer 2022](https://link.springer.com/article/10.1007/s12144-022-03573-2)
- With **several** advisors, people give the other opinions about the same weight in total. Per-advisor weight therefore falls with N, which raises accuracy costs. — [Springer 2022](https://link.springer.com/article/10.1007/s12144-022-03573-2)
- Human benchmark with LLM advice ("Taking Advice from ChatGPT", 2023): participants significantly under-weighted ChatGPT's advice, at 36.7% actual vs 61.0% optimal. — [arXiv 2305.11888](https://arxiv.org/html/2305.11888)

**Grether (1980) / Benjamin (2019) belief-updating model** [Verified in full text] — [Benjamin, "Errors in Probabilistic Reasoning and Judgment Biases," *Handbook of Behavioral Economics* 2019; NBER w25200](https://www.nber.org/papers/w25200.pdf)
- Reduced-form model: `π(A|S)/π(B|S) = [p(S|A)/p(S|B)]^c · [p(A)/p(B)]^d`. Bayes is c = d = 1. c < 1 is "underinference" (often called conservatism). d < 1 is base-rate neglect.
- The empirical form is the log-odds regression `ln[π(A|S)/π(B|S)] = c·ln LR + d·ln prior-odds (+ constant + error)`. With equal priors, d drops out and bias in posteriors is driven entirely by c.
- **Meta-analysis (16 papers, two-state bookbag-and-poker-chip problems):**
  - **Stylized fact: underinference is the predominant direction, and ĉ falls as sample size N grows.** Every paper that manipulated N found smaller ĉ at larger N.
  - At **N = 1**: mean ĉ = 0.70 (SE 0.057); incentivized studies only: 0.86 (SE 0.078).
  - N = 2–6: mean ĉ = 0.73, 0.98, 0.52, 1.06, 0.67.
  - ĉ falls with diagnosticity θ (slope −0.97, SE 0.27). The coefficient on ln(ln(θ/(1−θ))) is 0.39 (SE 0.082), or 0.52 (SE 0.097) in incentivized studies, against a Bayesian value of 1.
- **Griffin & Tversky (1992) strength vs weight**, as replicated by Benjamin: regressing log posterior-odds on log sample proportion (strength) and log N (weight) gives a strength coefficient of 0.85 (SE 0.071) and a sample-size coefficient of 0.41 (SE 0.049) in the meta-analysis data. People are much less sensitive to *how many* observations than to their *proportion*. This is "non-belief in the law of large numbers" (NBLLN). — [Benjamin 2019](https://www.nber.org/papers/w25200.pdf); [Benjamin, Rabin & Raymond on NBLLN, PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4833119)
- Framing matters. Small-world urn problems amplify conservatism, while large-world (taxi-cab-style) problems produce base-rate neglect. — [Frontiers in Psychology 2025](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2025.1572168/full); [Howe et al., JDM 2022](https://www.cambridge.org/core/journals/judgment-and-decision-making/article/base-rate-neglect-and-conservatism-in-probabilistic-reasoning-insights-from-eliciting-full-distributions/57619E3572DB3A6035101546DB147F7E)
- Under-updating is strongest when priors are near 50-50. — [arXiv 2412.10662](https://arxiv.org/pdf/2412.10662)

**Majority-rating / joining-the-majority measures (Whalen et al.)**
- DV: rated probability of joining the majority, or binary choice, against own private ball. Compared condition-wise with parameter-free model predictions using Pearson r (.83 matching model, Exp 1). — [Whalen et al. PDF](https://sites.brown.edu/cocodevlab/files/2023/03/Sensitivity-to-Shared-Information-in-Social-Learning.pdf)

### Inferences
- For the proposed design, a natural single estimating equation is:
  `logit(π) = d·logit(prior) + c_E·LLR(evidence) + β_ind·k_ind·LLR_src + β_dep·k_dep·LLR_src + ε`
  - Ideal: c_E = 1, β_ind = 1, β_dep ≈ 0 (pure copying).
  - **Human anchors:** c_E ≈ 0.7–0.86 at N = 1 (Benjamin). Per-source weight should shrink with k: the Griffin & Tversky log-N coefficient of ~0.41 and the WOA result that total weight on multiple advisors does not grow suggest this. β_dep/β_ind ≈ 0.8–1.0 in text-vignette illusion-of-consensus tasks (Yousif Exps 1–3) and lower in concrete urn tasks (Whalen).
  - These mappings from heterogeneous paradigms are approximate and are my inference.
- The **N-to-evidence exchange rate** can be estimated empirically as the k at which P(join majority) = 0.5 against a private signal of fixed Λ, then compared with `k* = log Λ / log(r/(1−r))`.

### Gaps
- I did not retrieve Edwards (1968) or Phillips & Edwards (1966) originals. Benjamin's chapter is used as the authoritative synthesis.
- No published human study I found directly estimates a log-odds *per-source* weight separately for independent vs dependent sources in one regression. Whalen et al. report condition means and model correlations instead. This is an opening the LLM study could fill.
- I found no verified Bonaccio & Dalal (2006) review numbers in this session beyond the ~30% WOA summary.

---

## Q4. Have these human paradigms been applied to LLMs?

### Takeaway
Yes, but unevenly:
- **Cascades/herding:** a Music Lab replication (Oct 2026), multi-agent herd studies (2025), and conformity benchmarks (ICLR/ACL 2025).
- **Repetition / false consensus:** RAG source-preference work (2026) shows LLMs are strongly swayed by *repetition* even from a single source. A 2026 paper shows that most LLM "conformity" arises from the repeated answer alone, with no speaker.
- **Weight on advice:** a small preregistered SSRN study and a GPT algorithm-aversion study.

I found **no** published LLM replication of the Yousif/Connor Desai true-vs-false consensus design, of Whalen et al.'s urn dependency task, or of Anderson & Holt with a Bayesian ideal-observer fit. That is a clear gap.

### Cited Findings
- **Hashemi, Ji, Chen & Macy (arXiv 2610.30769, 22 Oct 2026), "LLM Multi-Agent Systems Are Vulnerable to Herding and Runaway Cascades"** [read in full via HTML]. — [arXiv](https://arxiv.org/html/2610.30769)
  - *Design:* replicates Salganik, Dodds & Watts (2006) Music Lab with 13 LLMs, about 12,960 persona agents each. It has independent, weak-influence and strong-influence worlds.
  - *Herding:* LLMs herd far more than humans. Mean KL divergence from independent shares was about 9× the human value (weak influence) and about 4× (strong). Non-reasoning models diverged 2.4–3.2× more than reasoning models. GPT-5 approached the human level; Gemma 3 4B was more than 8× human.
  - *Capability:* model intelligence index correlated with less herding (Spearman ρ = −0.85 strong influence, −0.55 weak).
  - *Self-correction:* human cascades self-corrected in 15/16 worlds; LLM cascades on average did not.
  - The paper cites no weight-on-advice or illusion-of-consensus work.
- **Cho, Guntuku & Ungar (arXiv 2505.21588, May 2025), "Herd Behavior: Investigating Peer Influence in LLM-based Multi-Agent Systems"** [Abstract/secondary only]: the gap between an agent's self-confidence and the confidence it perceives in peers significantly predicts following peers, and the format of peer information matters. — [PDF](https://sharathg.cis.upenn.edu/assets/pdf/76_hrfUAAAAJ_Dip1O2bNi0gC.pdf)
- **Conformity benchmarks** [titles/venues from Hashemi et al. reference list; not read]: Weng et al. (2025), "Do as we do, not as you think: The conformity of large language models," ICLR (BenchForm); Zhu et al. (2025), "Conformity in large language models," ACL; Sharma et al. (2024), sycophancy, ICLR; Bellina et al. (2026), arXiv 2601.05384; Qu et al. (2026), "Easier to mislead than to correct," arXiv 2606.01637; Han et al. (2026), conformity and self-social weighting, arXiv 2601.05606; Jain & Krishnamurthy (2025), "Interacting LLM agents: Bayesian social learning based interpretable models," IEEE Access. — [Hashemi et al. 2026 references](https://arxiv.org/html/2610.30769)
- **Hu & Qu (arXiv 2607.05545, Jul 2026), "Most LLM Conformity Needs No Speaker"**. — [arXiv](https://arxiv.org/abs/2607.05545)
  - Six open-weight LLMs on seven QA datasets.
  - Repeating a wrong answer with *no source at all* caused harmful revision in **66.5%** of initially-correct cases, against 10.3% under a plain re-ask.
  - Expert-panel framing raised this further; minimal person labels did not reliably raise it. Flipped models were usually confidently wrong.
  - The authors argue that source counts should not be read as independent agreement without a content control.
- **Schuster, Gautam & Markert (arXiv 2601.03746, Jan 2026; v3 Apr 2026), "Whose Facts Win? LLM Source Preferences under Knowledge Conflicts"**. — [arXiv](https://arxiv.org/abs/2601.03746); [search summary of full text](https://arxiv.org/html/2601.03746v3)
  - 13 open-weight LLMs in RAG with conflicting contexts. Models prefer institutional sources (government, newspaper) over people or social media.
  - **Repetition from less credible sources reverses these preferences.** Per the search summary of the full text, all models prefer repeated information (average gap of 30.04) even when no new source is provided. Repetition attributed to one source or to two different sources both flipped rankings. This is the closest LLM analogue to a false-consensus result, though I did not verify the exact metric in full text.
  - Their mitigation cut repetition bias by up to 79.2% while keeping at least 72.5% of the original preferences.
- **Weight on advice in LLMs:**
  - Panin (SSRN 7424179, ~Sept 2026), a preregistered judge–advisor study across five models and 400 items, varying advisor track-record attribution. The author flags the main pattern as exploratory and notes selection on the dependent variable (a P(ignore) kill criterion fired on all three frontier candidates). — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7424179)
  - "Algorithms have algorithm aversion" (IMDS, 2025): in a judge–advisor task, GPT models weighted human advice more than algorithmic advice, the reverse of the pattern the authors attribute to humans. — [Emerald](https://www.emerald.com/imds/article/doi/10.1108/IMDS-01-2025-0002/1341758/Algorithms-have-algorithm-aversion)
- **Bayesian framing of LLM belief updating:** BASIL (arXiv 2508.16846) separates sycophancy from rational Bayesian updating. It uses the human conservatism and base-rate-neglect literature as its reference frame but is not an urn replication. — [arXiv](https://arxiv.org/html/2508.16846v5)

### Inferences
- **Measured:** LLMs herd more than humans in cascade settings, and they treat sheer repetition (even sourceless) as evidence. Both are consistent with a *stronger* illusion of consensus than humans show. No study has measured a dependent-vs-independent discount ratio for LLMs against a Bayesian benchmark.
- **Speculation:** given the humans' format dependence, LLMs may show an explicit-knowledge / behaviour dissociation like Yousif Exp 4. They would *state* that independent sources are better yet not discount copies. Probing stated beliefs separately from judgements would test this.
- Hu & Qu's "speaker-free floor" implies the proposed design needs a **repetition-without-source control**. Without it, a "number of sources" effect cannot be told apart from a "number of repetitions" effect.

### Gaps
- No LLM replication found of Yousif et al. (2019), Connor Desai et al. (2022), Whalen et al. (2018) or Anderson & Holt (1997) with ideal-observer fitting. Searches may have missed very recent preprints.
- I could not confirm whether "Belief Cascades Drive Persuasion in LLM Agent Networks" (arXiv 2608.25152) or "Steering the Herd" (arXiv 2504.02648) report human comparisons; I saw only titles.
- The exact definition of the "SP gap" metric in Schuster et al. was not verified.
- Anderson & Holt's headline cascade rates (the percentage of opportunities in which rational cascades formed) were not retrieved, so a numeric human cascade benchmark for an urn replication is still missing.

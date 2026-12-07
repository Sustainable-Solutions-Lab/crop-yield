# Prior-art check: Lever 1 (real labels one scale up) and Lever 3 (BN mechanism)

Searched Consensus (about 12 queries), WebSearch and WebFetch on 2026-12-06. "Full" means I read the full text or a fetched summary of it. "Abstract only" means I saw only the abstract.

## Lever 1: train on coarse-unit means, score finer units against real labels

| Paper | Finding | Closeness |
|---|---|---|
| Paudel et al. 2023, *Environ. Res. Lett.* 18:094062, doi:10.1088/1748-9326/acf50e (full) | Weakly supervised LSTM trained only on NUTS2 (Europe) or county (US) yields, scored on real NUTS3 statistics and Deines 10 km grids. Kendall τ is computed **within each NUTS2 parent**. Weakly supervised τ was about 0.27–0.36, against about 0.53–0.58 for a model trained on fine labels. They *expected* the coarse-trend input to "suppress spatial variability" and saw near-flat sub-regions in France 2017, but they measured no SD ratio. No DA arms. | **Overlapping. Closest to our design.** |
| Zhang et al. 2025, *Int. J. Appl. Earth Obs. Geoinf.* 104981, doi:10.1016/j.jag.2025.104981 (abstract only; paywalled, 403) | Brazilian soybean: trained on state yields, predicted municipal yields. Municipal R² was 0.29 without transfer learning and 0.44 with fine-tuning from a US model. It is unclear whether this is pooled or within-state. | Overlapping. Same scale step, but transfer learning rather than DANN, and no ranking or compression metric that I could see. |
| Brus et al. 2018, *Eur. J. Agron.*, doi:10.1016/j.eja.2018.05.003 (abstract only) | Area-to-point kriging of yield from admin means. Few units and narrow covariate ranges force extrapolation. | Adjacent. |
| Arambepola et al. 2021, *Stat. Med.*, doi:10.1002/sim.9220 (abstract only) | Simulation of disaggregation regression. Fine-scale skill falls as aggregate areas grow and under misspecification. Aggregate-level CV is only a "moderately good" proxy for fine-scale skill. | Adjacent. Supports "county skill ≠ pixel skill". |
| Wu, Lindgren & Hanson 2026, arXiv:2603.04246 (abstract only) | Bayesian areal disaggregation of coarse survey indicators to districts (Kenya), checked on simulations. | Adjacent. |
| Jobanputra et al. 2026 "Puffin", arXiv:2610.11914 (abstract only) | Aggregation-aware disaggregation of census, jobs and election data (Germany, US). Studies "when disaggregation succeeds or fails". | Adjacent. Possibly overlapping; need the full text. |
| Javanmard et al. 2024, *ICLR*, arXiv:2401.11081 (abstract only) | Instance-level loss on aggregate labels is a regularized version of the bag-level loss. Bias and variance depend on bag size. | Adjacent. A possible theory hook for compression. |
| Saravanakumar et al. 2026, *PLoS ONE*, doi:10.1371/journal.pone.0344081 (abstract only) | Village to pixel yield in India. Random forest is accurate but "lacks spatial realism". Deep learning gives smoother maps with structured residuals. | Adjacent. |

Poverty and census work I found (Shao & Li 2023, doi:10.1016/j.jag.2023.103375; Hofer et al. 2025, doi:10.1111/asej.12349; Newhouse 2023 review, doi:10.1177/00080683231198591) trains on survey points or province-level data and validates at another level. None of it compares DA arms or reports within-parent ranking. I found nothing in air quality or ecological inference that matches.

## Lever 3: why shared BN plus an adversary aligns level but not within-group structure

| Paper | Finding | Closeness |
|---|---|---|
| Romijnders, Meletis & Dubbelman 2019, *WACV*, arXiv:1809.05298 (full) | Putting unlabeled target images into the same BN batch as source, **with no adversary**, cut target mIoU from 34.8 to 22.1. Their stated reason: BN "makes the output for one image dependent on another image in a batch", and target features become "less aligned" with source. Their fix normalizes both domains with *source* statistics. Note that in their table split (per-domain) BN gave the *smallest* gain. | **Overlapping** on "shared BN harms the target". Contrary on per-domain BN. |
| Roy et al. 2019, *CVPR*, doi:10.1109/cvpr.2019.00970 (abstract and excerpt) | States that BN-based alignment layers "project the source and target feature distributions to a reference distribution through feature standardization". They then use domain-specific whitening to also match covariance. | Overlapping. Per-domain BN as moment matching by construction. |
| Carlucci et al. 2017 AutoDIAL, *ICCV*, doi:10.1109/iccv.2017.542 (abstract and excerpt) | Learns how much source and target normalization statistics to mix at each layer. | Adjacent. |
| Ishii & Sugiyama 2021, arXiv:2101.10842 (abstract only) | Uses matching of BN mean and variance statistics as a stand-in for distribution alignment. | Adjacent. BN stats are only first and second moments. |
| Sun & Saenko 2016 Deep CORAL, doi:10.1007/978-3-319-49409-8_35; Zellinger et al. 2017 CMD, arXiv:1702.08811 (abstract only) | Domain alignment through second-order and higher-order moment matching. | Adjacent. Frames "moments only". |
| Wu et al. 2020, arXiv:2004.10390 (abstract only) | Exact decomposition of target risk. DANN regularizes the covariate-shift term but "misses" the conditional-label term. | Overlapping in theory. Marginal, not conditional. |
| Johansson, Sontag & Ranganath 2019, *AISTATS*, arXiv:1903.03448 (abstract and excerpt) | Invariance is often too strict. Source-only ERM can beat invariant learning, and invariance can discard label information. | Overlapping. Explains source-only tying the best DA arm. |
| Wu et al. 2019, *ICML*, arXiv:1903.01689 (abstract only) | Strict marginal alignment fails under label shift. | Adjacent; already covered by Zhao 2019. |
| Zhang C. et al. 2024, *TMLR*, arXiv:2403.19150 (abstract only) | In Dual BN, separating the affine parameters matters more than separating the statistics. | Adjacent. Suggests an ablation: per-domain statistics vs per-domain γ/β. |

## Verdict

**Lever 1.**
- **Already known:**
  - Training on coarse means and scoring finer units against real labels has been done for crop yield. Paudel 2023 goes NUTS2→NUTS3 with within-parent Kendall τ, and Zhang 2025 goes state→municipal.
  - Weak supervision loses roughly half the within-parent ranking skill of fine-label training.
  - Flattening has been noticed qualitatively.
- **What is still new:**
  - Comparing DA arms (DANN with shared vs per-domain BN, AdaBN, source-only) in that design.
  - Testing the quantitative prediction that SD ratio ≈ √(between-unit variance share) on real labels.
  - Doing it with US agricultural districts→counties.
- **Wording:** "To our knowledge, the first comparison of DA variants on within-district ranking against real county labels." Cite Paudel 2023 as the design precedent. Do not claim the coarse-to-fine evaluation design itself as new.

**Lever 3.**
- **Already known:**
  - Per-domain standardization matches the first two moments by construction (DSBN, AdaBN, Roy 2019).
  - Mixed-domain BN batches couple the domains and harm the target (Romijnders 2019).
  - Adversarial and marginal alignment ignore conditional structure (Zhao 2019, Wu 2020, Johansson 2019).
- **What I did not find:**
  - Any analysis of what the discriminator can still see after shared vs per-domain BN.
  - Any claim that the shared-BN-plus-adversary combination fixes the level but leaves *within-group* rankings damaged by spurious features.
  - Any spurious-feature positive control like ours.
- **Wording:** "We show empirically, in a regression setting, that…". Present the mechanism as a hypothesis consistent with moment-matching accounts, not as a theorem.
- **Conflict to disclose:** Romijnders found split BN gave the smallest gain, which cuts against our per-domain-BN result. Either explain the conflict or test an affine-only split.

**Caveats:** Most entries are abstract only. Puffin and Zhang 2025 need full-text checks before we claim novelty against them.

# Pre-registration: shared BatchNorm in county→pixel DA (P1-B confirmation)

**Locked 2026-12-06, before any score of this run existed**, by sha256. Ale approved the run and
was away, and agents never commit in this repo. So the lock is the hash of this file, `research/analyze_b.py`,
`src/qdann/semisynth.py`, `src/qdann/realdistrict.py` and `sherlock/semisynth.sbatch`. It is written to
`research/b_lock_manifest_2026-12-06.json` before submission, and every Sherlock task records the
same hashes in its provenance (`semisynth.LOCK`). Ale's later commit of the same bytes, which the
hashes prove, puts it in git. It inherits from the P1 prereg (`.claude/notes/aggregation_da_prereg.md`),
which governs everything not restated here: the generator (§2), regimes (§3), arm definitions (§4),
the unit, statistic and bootstrap (§5) and the exclusions (§7). Changes after locking go in §9, with a date and a reason.

Draft 1 (same day, never run) was reviewed by code-reviewer and scientific-reviewer. §8 lists
what that review changed.

## 1. Already seen (grid v1: seeds 0–2, fold seed 0; cannot confirm)

Mean within-county r, shrink 1, η 0, aggregation. T2 is κ = 25%. T6 = the shipped model as truth.

| Contrast | T1 | T2 | T3 | T6 |
|---|---|---|---|---|
| DANN-shared − DANN λ=1 (shared vs per-domain BN, with adversary) | −0.065 | −0.074 | −0.061 | −0.061 |
| BN-mix − AdaBN (shared vs per-domain BN, no adversary) | −0.032 | −0.018 | −0.074 | +0.001 |
| DANN λ=1 − MLP | −0.002 | −0.001 | −0.004 | −0.033 |

- **Shared BN alone depends on spread:** BN-mix − AdaBN is +0.01 to +0.02 at shrink 0.25, about 0
  at 0.5, and negative only at shrink 1. It is larger in the gap regime.
- **Best ranking:** ridge ranks best in every family: +0.02 to +0.09 over the MLP, and T6 0.89
  against 0.85. T1 is ridge's own generator. On T6 the MLP is the best network arm.
- **Positive control.**
  - DANN-shared's raw RMSE beats the MLP's by about 0.3 t/ha. All of that is level bias (0.0 vs
    1.0 t/ha), so a raw-RMSE gate alone would pass with no information.
  - Loss of r from the spurious columns (core minus control) is 0.02–0.04 for DANN λ=1, 0.06–0.09
    for AdaBN and 0.05–0.21 for DANN-shared.
  - DiD against the no-adversary twin is +0.04 to +0.05 per-domain and −0.03 to +0.015 shared.
- **QDANN in the control regime:** its VAE filter keeps source rows by label. The spurious columns
  are label plus noise, so "reconstructable by a pixel VAE" means "high yield". In one fit (T1,
  seed 10, fold 0) the kept rows' mean label was 12.8 t/ha and the dropped rows' 10.4.
- `data/semisynth/bnmix_check.py` (seed 0, after the fact): r barely moves when shared-BN weights
  are rescored with target statistics, but k does (T3 BN-mix 1.27 → 1.06).
- **Prior art.** Per-domain normalization beating mixed batches in DA is known: DSBN (Chang et al.,
  CVPR 2019) and TransNorm (Wang et al., NeurIPS 2019). Romijnders et al. (WACV 2019,
  arXiv 1809.05298) found that mixing target into source BN batches hurt segmentation with no
  adversary, but that a per-domain split helped least, which partly contradicts us. Any write-up
  addresses it. What is new here is the effect on within-county ranking in a regression where the
  source is averages of the target. Search notes: `research/prior_art_levers_2026-12-06.md`.
- **Shared BN is our reading, not the paper's.** Ma et al. §3.1 does not say how batches mix the
  two domains (AMBIGUITIES #6).

## 2. What runs (`semisynth.b_cells`, `--grid b`)

- **Cells:** shrink 1, η 0.
  - `b_core` (aggregation): T1, T2 (κ 25%), T3 and T6.
  - `b_control` (positive control, P1 §3's 5 spurious columns): T1–T3. P1 defines the control
    on these truths only.
  - 7 cells in all.
- **Arms** (P1 §4 unless noted):
  - MLP; ridge; AdaBN; BN-mix; DANN λ=1; DANN-shared; DANN-shared-perm (shuffled domain labels);
  - full QDANN: quantile loss, dropout 0.1, a VAE on 50k pixels. This is the repo's shipped
    recipe. P1 §4's one recipe does not apply to it; it has been in the code since a4f0207 and is
    now stated here.
  - **New: `mlp_q`.** Source-only with QDANN's recipe: quantile loss, dropout 0.1, no target.
    It is QDANN's no-DA twin.
  - **New: `<arm>@T`** for BN-mix, DANN-shared, DANN-shared-perm and QDANN. The same weights,
    scored with exact BN statistics over all target pixels, as the per-domain arms are. It costs
    no training.
- **Folds:** a fresh partition. Same 99 counties, permuted with seed 1 (v1 used 0), cut into 5.
- **Seeds:** 10–19. They are fresh for scores. The one exception: seed 10's T1 labels were looked
  at (fold partition 0, no fit scored) for §1's note on the VAE filter. Seeds redraw label noise and
  the spurious columns. Counties and pixels stay the same.
- **Compute:**
  - 7 cells × 5 folds × 10 seeds × 9 arms = 3,150 fits, plus 1,400 rescorings.
  - About 10 min per seed: v1 fit times, plus about 30 s per rescoring and the T6 truth.
  - 70 Sherlock tasks of 5 seeds each, about 50 min per task (75 min worst case, against a
    2.5 h limit), about 58 CPU-hours in all.
  - Pinned to `CPU_SKU:E5-2640v4`. Each task records its host, CPU model, and the sha256 of every
    input, including the shipped model that defines T6.

## 3. Hypotheses

The statistic and the joint county × seed bootstrap (B = 2,000, S = 10) are as in P1 §5.
Bonferroni applies inside each hypothesis: 4 families in `b_core`, 3 in `b_control`. HB2 is
the only primary test. The others are secondary and are labelled so in any write-up.

**Ranking rule**, on Δr per county-year in `b_core`, families T1, T2, T3, T6:
- **Supported:** CI upper < −0.02 in ≥ 3 of 4 families, and no family with CI lower > 0.
- **Falsified:** any family with CI lower > 0 (takes precedence), or all four CIs within ±0.02.
- Otherwise inconclusive.

**Tie rule** (equivalence), same cells: **supported** if the CI lies within ±0.02 in ≥ 3 of 4
families. Otherwise not shown.

| ID | Claim | Contrast | Rule |
|---|---|---|---|
| **HB2** (primary) | With the adversary, shared BN ranks pixels within counties worse than per-domain BN | DANN-shared − DANN λ=1 | ranking |
| HB2T | The same, after the inference statistics are equalized (the cost is in the weights) | DANN-shared@T − DANN λ=1 | ranking |
| HB1 | Shared BN alone ranks worse (v1: null on T6) | BN-mix − AdaBN | ranking |
| HB1T | The same, inference statistics equalized | BN-mix@T − AdaBN | ranking |
| HB3 | DA inside QDANN's own recipe ranks worse than that recipe without DA | QDANN − mlp_q | ranking |
| HEQ | Plain training ties the best DA arm on ranking | DANN λ=1 − MLP | tie |

**Reported with CIs, no rule:**
- DANN-shared − DANN-shared-perm: the adversary's part of HB2.
- Ridge − MLP.
- Every arm − MLP.
- Every arm's county-level skill: the bias of pixel means against `mean_truth`.

## 4. Positive-control gates (`b_control`, T1–T3)

- **G-level:** Δ raw pixel RMSE = arm − MLP. **Passed** if CI upper < 0 in ≥ 2 of 3 families.
  Run for DANN λ=1 and DANN-shared.
- **G-pattern:** DiD = (r_core − r_control)_twin − (r_core − r_control)_arm, per county-year.
  It is paired by seed, fold and county-year; the two regimes share label noise. A positive DiD
  means the adversary removed within-county damage that its no-adversary twin kept.
  **Passed** if CI lower > 0 in ≥ 2 of 3 families.
  - Pairs: DANN λ=1 against AdaBN (shows a working DANN can pass), and DANN-shared against BN-mix.
  - A within-county gate in the control regime alone would be circular, because HB2's cost sits
    inside it. Differencing against the core cells cancels that.
- **QDANN:** G-level and G-pattern (twin: `mlp_q`) are **reported only, never a gate**, because
  its VAE selects on the label in this regime (§1). Each fit records the kept rows' mean
  standardized label.

**What the gates mean for HB2 (fixed now):**

| DANN λ=1 G-pattern | DANN-shared G-pattern | Either G-level | Reading of HB2 |
|---|---|---|---|
| passed | not passed | both passed | The adversary works in our code. With shared BN it removes the level shift but not the within-county damage. HB2 is reported as a finding about shared BN, with this as its mechanism |
| passed | passed | both passed | HB2 is reported unconditionally. Its cost is not a failure to remove spurious signal |
| not passed | any | any | G-pattern is not validated. HB2 is reported "conditional on our implementation" |
| any | any | either failed | Implementation suspect. Every B result is conditional |

The rows are checked in order, bottom row first: a failed G-level overrides everything, then a
failed DANN λ=1 G-pattern. HB3 inherits DANN-shared's reading, since it uses the same adversary
and BN. HB1 has no adversary and no gate.

A rule whose family has no estimate (every fit dropped) returns **undecidable**, never a decision.
A gate with no estimate counts as not passed.

## 5. Exclusions

As P1 §7, with two refinements:
- **Pairing.** A diverged fit takes its (cell, fold, seed) out for every arm, so every contrast
  stays paired. Collapsed fits (prediction SD under 0.05× the MLP's at the same cell, fold and
  seed) are kept and flagged. Every test is rerun without them, with the same paired drop, as a
  sensitivity analysis.
- **The 10% rule is applied per (cell, arm).** An arm with more than 10% diverged fits in a
  cell is reported as failed.

Rescored arms are checked like fitted ones.

## 6. Analysis code

`research/analyze_b.py`, written before the run. It writes `data/semisynth/grid_b_analysis.json`,
and with `MODE=real`, `grid_real_analysis.json` (§R). It asserts that every task ran the same commit and the same lock hashes, and comes from the right
grid. A dirty tree is accepted only with the lock hashes. Before reading any test, the analyst
checks the recorded hashes against the manifest; a mismatch is an amendment (§9). The analysis
file also holds the separate YieldSAT branch (§Y, `MODE=yieldsat`), which locks on its own later.

Dry runs on fake grids:
- planted effects were recovered;
- null effects falsified HB2;
- a planted collapsed fit triggered the sensitivity rerun;
- an arm with every fit diverged gave "undecidable" and was flagged;
- a planted real-label dose-response was recovered.

## 7. What this cannot answer

- The truths are synthetic, on one state, one crop and one recipe. §R is the real-label check,
  at a coarser scale.
- Whether Ma et al.'s code shares BN as ours does.
- Generality beyond shrink 1 and η 0. v1 shows that shared BN alone depends on spread, so any
  write-up says "at the real pixel spread".

## R. Real labels one scale up, and the mechanism (`qdann.realdistrict`)

**Why.** The pixel truths are synthetic. Here counties play pixels and NASS county yields are real
truth. Design precedent: Paudel et al. 2023 (ERL, doi:10.1088/1748-9326/acf50e) trained on coarse
units and ranked finer ones within each parent. They compared no DA arms.

**Mechanism under test (lever 3), stated before this run.**
- Per-domain BN aligns the two domains' first and second moments by arithmetic. It divides pixel
  features by the pixels' own spread, which is the √share compression of P1 H1.
- With shared BN, the adversary has to do that alignment through the weights. It takes the
  cheapest cue, the level, first (§1: in the control it fixes level, not pattern). It also has to
  learn the spread compression, which costs within-group ranking.
- **Prediction:** the shared-BN cost (HB2's Δr) grows as the between share falls, because the
  spread gap between source rows and target rows grows.
- Already seen in v1 (15 core cells, η 0): corr(HB2 Δr, share) = 0.95. The fitted line is
  Δr = −0.102 + 0.113 · share.
- Consistent with moment-matching accounts of BN in DA (Roy et al. CVPR 2019; Wu et al. 2020,
  arXiv 2004.10390). The level-not-pattern and within-group claims were not found in prior work
  (`research/prior_art_levers_2026-12-06.md`).

**What runs.**
- **Data:** the US MPC county table (`source_mpc_maize_us_2008_2023_l7_2021.parquet`; 41 states,
  2008–2023), NASS harvested area, and the crop-reporting districts.
- **Two rungs:**
  - district → county: 233 districts, 3,183 district-years, 22,794 county-years, between share 0.82;
  - state → county: 41 states, 546 state-years, share 0.60.
- **Source and target:**
  - Source rows are group-years: the area-weighted mean of their counties' features, with
    the area-weighted mean of their NASS yields as the label. Withheld counties enter neither,
    so the label is the aggregate of the reported counties, not NASS's published district figure.
  - Group-years with fewer than 2 counties are dropped.
  - Target: every county row, unlabeled (transductive, as P1).
- **Arms, recipe, rescoring, seeds 10–19, fold seed 1:** as §2. Folds are of whole groups.
  §5's exclusions apply.
- **Score:** within held-out group-years, against NASS county yields (P1 §5 statistic).
- **Bootstrap:** over groups (all their years) and seeds. The two rungs resample their own groups
  independently and share the seed draws.
- **Compute:** 2 rungs × 5 folds × 10 seeds × 9 arms = 900 fits, in 20 tasks. The smoke test took
  19–21 min per seed on the laptop, so about 1.7 h per task, about 35 CPU-hours (4 h limit).

**Seen before locking (smoke test, laptop, 2026-12-06).** Seed 10, fold 0 of each rung was
run end to end to check the code and time it, and its scores were printed. DANN-shared − DANN
λ=1 was −0.055 at the state rung (ridge 0.53, DANN λ=1 0.52, MLP 0.44) and −0.007 at the
district rung (ridge 0.42, DANN λ=1 0.39, MLP 0.38). That is 1 of the 50 fold-seeds per rung;
it enters the locked tests like the rest.

**Locked tests.**

| ID | Claim | Contrast | Supported | Falsified |
|---|---|---|---|---|
| **R-mech** | The shared-BN cost grows as the share falls | D = Δr_state − Δr_district, Δr = DANN-shared − DANN λ=1 | 95% CI upper < 0 | 95% CI lower > 0 |
| R-HEQ | Plain training ties per-domain DANN on real labels | DANN λ=1 − MLP, per rung (Bonferroni over 2) | CI within ±0.02 at both rungs | – |

Otherwise R-mech is inconclusive, and R-HEQ "not shown".

**Reported, no rule:**
- The v1 line's point predictions (−0.009 district, −0.034 state) against the observed Δr with CIs.
  "Consistent" means the prediction lies inside the 95% CI.
- Every arm − MLP per rung, ridge included, and HB1, HB1T, HB2T and HB3 contrasts per rung.
- k against √share per arm (P1 H1's compression, on real labels).

**Limits.**
- The state rung has only 41 clusters, so its CI will be wide. R-mech may be inconclusive for
  lack of power, and that is no evidence against the mechanism.
- Counties are themselves means, and groups hold far fewer members than counties hold pixels.
- Real-label noise (NASS sampling error) sits in the truth, which lowers every arm's r alike.

## 8. Changes from draft 1 (review, 2026-12-06)

- Primary moved from HB1 to HB2. HB1 was null on T6 in v1, and HB2 was negative in every v1 cell.
- T6 added as a fourth family, and its v1 null disclosed (§1).
- G-pattern (DiD) added. The raw-RMSE gate alone was already known to pass.
- QDANN's control demoted to reported-only (VAE label selection), and `mlp_q` added as its twin.
- `@T` rescoring added, so "the loss is in the weights" is tested, not assumed.
- DANN-shared-perm, ridge, a tie test (HEQ) and a fresh fold partition added.
- Effect sizes corrected: shared BN alone costs 0.02–0.07 against per-domain BN, not 0.04–0.08
  (that range was against the MLP).
- §R added (real labels, district and state rungs, and the mechanism test). Asked for by Ale.
- Second code review: the submit line covered 60 of 70 tasks, a family with no estimate could
  pass as "supported", and divergence was pooled over arms. All three are fixed. Exclusions are
  now paired, the runtime has been re-estimated, and the gate order is written down.
- Engineering:
  - the output folder defaults to the grid's own, and a task refuses another grid's output;
  - the analysis was moved into git;
  - P1 §7 exclusions implemented;
  - CPU model and host recorded;
  - threads pinned before the VAE.

## 9. Amendments after locking

- **Amendment 1 (2026-12-06, after submission, before any score of the run existed). A row-matched
  district rung for R-mech.** Raised by a side reviewer.
  - **The confound:** the state rung trains on about 435 source rows per fold, the district rung on
    about 2,554. A larger state-rung cost could come from data size rather than the spread gap.
  - **The check:** `district_n` (`src/qdann/realdistrict_nmatch.py`). Per seed, 546 district-years
    are drawn at random, the state rung's count, with their counties. That gives about 441 training
    rows per fold. Arms: MLP, DANN λ=1, DANN-shared. Seeds, folds and recipe as §R.
  - **The test, R-mech-n:** D_n = Δr_state − Δr_district_n. It uses the same bootstrap and rule
    as R-mech (supported if 95% CI upper < 0, falsified if CI lower > 0), and the same
    `research/analyze_nmatch.py` machinery.
  - **How the two readings combine:**
    - R-mech counts as evidence for the mechanism only if R-mech-n agrees.
    - If R-mech is supported and R-mech-n is not, the state-rung gap is attributed to data size.
  - **Limits:** `district_n` also has a smaller target pool (about 3,800 counties against 23,000)
    and fewer test district-years, so its CI is wider. Share stays 0.82.
  - **Lock and cost:** the lock files on Sherlock are unchanged. This amendment, the new module,
    its sbatch and its analysis are hashed in `research/b_lock_manifest_amendment1.json` before
    submission. About 5 CPU-hours.

# Why shared BatchNorm costs within-county ranking: a working hypothesis (lever 3)

Status: a hypothesis, after the fact, on grid v1. It is tested on real labels by
`research/b_confirmation_prereg.md` §R (R-mech) and on pixels by §4's G-pattern gate. Nothing here
is confirmatory.

## The argument

1. **Source rows are averages of the target.** County rows sit inside the pixel cloud, near its
   centre, with spread smaller by √share (share = between-county variance / pixel variance).
2. **Per-domain BN aligns by arithmetic.** It standardizes each domain with its own statistics,
   so target deviations are divided by the target's SD. That is a uniform, linear shrink by about
   √share: P1's compression law (H1), which AdaBN reproduces with no adversary at all. It leaves
   the adversary only what moments miss. In the spurious-column control, that is the columns'
   joint structure, so the adversary removes them (DiD +0.04 to +0.05 against AdaBN).
3. **Shared BN leaves the alignment to the weights.** Both domains share one set of statistics, so
   the pixels' extra spread survives normalization. To fool the discriminator, one shared map has
   to pull in the outer region, where only pixels live, and leave the centre alone, where both live.
   - That map is nonlinear and uneven, so it can reorder pixels within a county.
   - The adversary's cheapest cue is the level. It removes that first. In the control, level bias
     goes from 1.0 to 0.0 t/ha, while the within-county damage stays (DiD −0.03 to +0.015).
4. **Prediction: the cost grows as share falls**, because the region only pixels occupy grows.

## Evidence so far (grid v1, after the fact)

| Check | Result |
|---|---|
| HB2 Δr against share, 15 core cells (η 0) | corr 0.95. Δr = −0.102 + 0.113·share: −0.01 at share 0.82, −0.07 at 0.27 |
| Shared BN alone (BN-mix − AdaBN) against share | corr 0.80. Positive at share > 0.8 |
| Cost by the county's distance from the year centre (shrink 1) | Edge quartile −0.077 against centre −0.068 (with adversary); −0.042 against −0.028 (without). Spearman −0.05 / −0.08. Weak, in the predicted direction |
| Rescoring shared-BN weights with target statistics (`bnmix_check`, seed 0) | r barely moves, so the cost sits in the weights, not the inference statistics |

## Fits with, and differs from, prior work

- **Moment-matching views of BN in DA** (Roy et al. CVPR 2019; AutoDIAL 2017) are step 2 in
  general form.
- **DANN aligns marginals, not conditionals** (Wu et al. 2020, arXiv 2004.10390), which fits the
  level-before-pattern behaviour in step 3.
- **Romijnders et al. (WACV 2019)** found that a per-domain split helped least in segmentation.
  Possible reason: their source is not averages of the target, so there is no √share spread gap
  for per-domain BN to remove. That is a testable difference, not yet tested.
- Not found in prior work: the within-group ranking cost, and the level-not-pattern split.

## What would refute it

- R-mech falsified: the state rung (share 0.60) costs no more than the district rung (0.82).
- R-mech supported but R-mech-n not (prereg §9, amendment 1). Then the state rung's extra cost is
  data size: it trains on about 6× fewer rows than the district rung.
- G-pattern passed by DANN-shared: the shared adversary does remove within-county damage.
- HB2T null while HB2 holds: the cost would be in the inference statistics, not the weights.

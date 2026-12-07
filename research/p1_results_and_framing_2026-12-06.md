# P1 results, and how we could frame the paper (2026-12-06)

## What we tested

QDANN learns yield from **county averages** and then predicts **30 m pixels**. Domain
adaptation (DA) is meant to make county rows and pixels "look the same" to the model. We asked:
what does DA do to the pattern *inside* a county?

Iowa has no pixel yield truth, so we made one up. We took the real Iowa pixel features, defined a
yield we know exactly, averaged it to counties, trained every method on those averages, and
scored every pixel. That gave 6,870 model fits: 99 counties, 16 years, 3 seeds, and 7 kinds of
made-up yield. The tests and pass/fail rules were written down and locked before any scores
existed.

Two numbers describe a map inside a county:

- **Ranking (ρ):** does the map put the good and bad pixels in the right order? 1 is perfect.
- **Spread (k):** is the map's within-county variation the right size? 1 is right, below 1 is too flat.

## What we found

1. **DA works when it should.** When source and target differ in a way that can be removed,
   DA cuts pixel error by 0.5–0.7 t/ha, in every family and every year. So our DA is not broken.
   *(Locked test H2: passed.)*
2. **The adversary does not scramble the ranking.** This was our main new idea, and it is wrong.
   In the per-domain version, DA's adversary slightly *improves* ranking (+0.01).
   *(Locked tests H1b, H1b-shared: failed.)*
3. **DA flattens the map, by a predictable amount.** Spread shrinks to about √(the share of yield
   variation that lies between counties). But plain per-domain normalization, with no adversary
   at all, does the same thing. *(Locked test H1: passed.)*
4. **A free fixed shrink factor does as well as DA.** Shrinking a plain model's map by a factor
   computed without labels lands within 0.05 of DA's error. *(H1c, within-county error.)*
5. **Plain training, with no DA at all, gives the best within-county maps.** With no measurement
   error (T1): ρ 0.91 for the plain model, 0.90 for per-domain DANN, 0.84 for shared-BN DANN, and
   0.82 for full QDANN. Flattening helped only when we added noise to the pixel features.
   *(Exploratory.)*
6. **QDANN's own design costs ranking.** QDANN normalizes county rows and pixels together in one
   batch ("shared BatchNorm"). With the adversary on, that costs about 0.06 in ρ against the
   per-domain version in every truth, including our shipped model used as truth. Without the
   adversary the cost is 0.02–0.07 at the real pixel spread, but zero on the shipped-model truth
   and reversed at small spreads (corrected 2026-12-06; an earlier draft said 0.04–0.08, which
   was against plain training). The loss is learned in training, not an evaluation artifact
   (one-seed check). *(Exploratory.)*

## What this cannot tell us

- The truth is made up, and smooth, so every method ranks far better here (ρ ≈ 0.9) than any
  method would on real fields. Real fine-scale truth (Corteva points, Ferguson's Mexico census) is
  the only fix.
- One training recipe, 3 seeds. Findings 5 and 6 come after the fact, not from locked tests.
- Nothing proves the adversary fully aligned the domains. Our alignment probe can't certify it.
- Exact reruns match only on the same CPU type. Comparisons inside the grid are like-for-like,
  because every method in a task ran on the same machine.
- Ferguson et al. 2026 already has the within-county R² metric and the "too flat" problem. We
  credit them and do not claim either.
- Normalizing each domain separately is known to beat mixed batches in DA (DSBN, Chang et al.,
  CVPR 2019; TransNorm, Wang et al., NeurIPS 2019). We cite them. Our new part is narrower: what
  it does to within-county pixel ranking when the model learns from county averages. Framing B
  must be worded to that, and novelty judged after this check.

## Framing options

| | Headline | Strength | Weakness | Venue |
|---|---|---|---|---|
| **A. Hidden shrinkage** | "DA in county→pixel transfer is mostly a flattening step, and a free fixed shrink factor does the same" | Clean; backed by locked tests 3–4 | Close to Ferguson's "too flat" story; modest | Workshop / arXiv |
| **B. A design warning** | "Mixing county rows and pixels in one normalization layer, as QDANN does, hurts within-county maps; train plain, or normalize per domain" | Practical, specific to a widely cited method, easy to act on | After-the-fact evidence; needs a locked rerun and more seeds first | Short letter (e.g. IEEE GRSL) after the rerun |
| **C. A pre-registered negative result** | "Does adversarial alignment scramble within-county rankings? A locked test says no" | Honest and rare in remote sensing; the locked tests carry it | Negative results are harder to place; small audience | ML-for-earth workshop |
| **D. All three, one note** | "What DA actually does when the source is averages of the target": the locked results (C) as the backbone, the mechanism (A), and the practical warning (B) | Uses everything; each part covers the others' gaps | Longer; must keep locked and after-the-fact findings clearly apart | arXiv note → workshop |
| **E. Wait for real truth** | Any of the above, tested on real field yields | Only route to RSE | Needs a data partner; months | RSE |

**My recommendation: D now, with B as the headline, and E as the expansion.** B is the finding
people can use, and it directly supports shipping our model with DA off. To make B a locked
result rather than an after-the-fact one, the cheapest step is a small pre-registered rerun:
shared vs per-domain normalization, more seeds, about 30 CPU-hours (a few hours on Sherlock).

**Gap to close first (to add to that rerun):** the locked "DA works" check (H2) passed only for
the per-domain version. QDANN's shared-normalization version never had one. In an unlocked look,
it beat plain training only by fixing the county average, and it ranked pixels within counties
*worse*. Without its own positive control, a reviewer can say our copy of QDANN is just broken.
The rerun needs a locked positive control for the shared version.

## Decisions that are Ale's

- Which framing.
- Whether to lock and run the B confirmation (about 30 CPU-hours).
- Whether to contact the Lobell lab (Corteva) or Ferguson/Sayre (Mexico) for real truth.

Files:

- Locked rules: `.claude/notes/aggregation_da_prereg.md`
- Numbers: `data/semisynth/grid_v1_analysis.json`
- BN-mix check: `data/semisynth/bnmix_check.parquet`

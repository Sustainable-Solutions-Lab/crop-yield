import numpy
import pandas

from qdann import semisynth


def pixels(n_groups: int = 6, m: int = 50) -> semisynth.Pixels:
    rng = numpy.random.default_rng(0)
    f = len(semisynth.FEATURES)
    group = numpy.repeat(numpy.arange(n_groups), m)
    z = (rng.normal(size=(n_groups, f))[group] + rng.normal(size=(n_groups * m, f))).astype(numpy.float32)
    keys = pandas.DataFrame({"fips": [f"19{i // 2:03d}" for i in range(n_groups)],
                             "year": [2010 + i % 2 for i in range(n_groups)]})
    coef = numpy.zeros(f)
    coef[semisynth.C] = 0.5
    return semisynth.Pixels(z=z, group=group, keys=keys, offset=numpy.zeros((n_groups, f), numpy.float32),
                            coef=coef, intercept=10.0, centre=numpy.zeros(f),
                            sigma_w=numpy.ones(len(semisynth.HARMONICS), numpy.float32),
                            mean=numpy.zeros(f), std=numpy.ones(f))


def test_within_scores_pattern_by_hand():
    group = numpy.array([0, 0, 0, 1, 1, 1])
    y = numpy.array([1.0, 2.0, 3.0, 5.0, 5.0, 8.0])
    pred = 7 + 0.5 * y  # same pattern, half the spread, any level
    s = semisynth.within(group, pred, y)
    assert numpy.allclose(s.r, 1) and numpy.allclose(s.k, 0.5)
    # demeaned error is -0.5 * demeaned truth
    assert numpy.allclose(s.rmse, 0.5 * s.sd_truth)
    assert numpy.allclose(s.rmse_rescaled, 0, atol=1e-6)
    assert numpy.allclose(s.bias, 7 - 0.5 * numpy.array([2.0, 6.0]))


def test_t4_reverses_or_doubles_the_within_county_canopy_slope():
    px = pixels()
    dev = px.z[:, semisynth.C] - semisynth.group_mean(px.z[:, semisynth.C], px.group, 6)[px.group]
    for level, slope in ((-2.0, -0.5), (1.0, 1.0)):
        y = semisynth.truth(px, px.z, "T4", level)
        ydev = y - semisynth.group_mean(y, px.group, 6)[px.group]
        assert numpy.isclose((ydev * dev).sum() / (dev * dev).sum(), slope, atol=1e-5)
        # the county means are T1's: county labels carry nothing of T4's term
        assert numpy.allclose(semisynth.group_mean(y, px.group, 6),
                              semisynth.group_mean(semisynth.truth(px, px.z, "T1", 0), px.group, 6))


def test_t2_adds_the_stated_share_of_t1_variance():
    px = pixels()
    base = semisynth.truth(px, px.z, "T1", 0)
    extra = semisynth.truth(px, px.z, "T2", 0.25) - base
    assert numpy.isclose(extra.var(), 0.25 * base.var())


def test_shrink_keeps_county_means_and_the_control_hides_label_in_source_only():
    px = pixels()
    full = semisynth.world(px, "T1", 0, 1.0, 0.0, "aggregation", seed=0)
    half = semisynth.world(px, "T1", 0, 0.5, 0.0, "aggregation", seed=0)
    assert numpy.allclose(full["county"], half["county"], atol=1e-5)
    assert half["share"] > full["share"]
    ctrl = semisynth.world(px, "T1", 0, 1.0, 0.0, "control", seed=0)
    spur_src, spur_tgt = ctrl["county"][:, -1], ctrl["seen"][:, -1]
    assert numpy.corrcoef(spur_src, ctrl["label"])[0, 1] > 0.3
    assert abs(spur_tgt.mean() - 2) < 0.1


def test_folds_partition_the_counties():
    px = pixels(n_groups=20)
    parts = semisynth.folds(px)
    together = numpy.concatenate(parts)
    assert len(parts) == 5 and len(together) == len(set(together)) == px.keys.fips.nunique()


def test_load_lines_up_pixels_counties_and_the_source_table_whatever_their_row_order(tmp_path):
    rng = numpy.random.default_rng(1)
    f = semisynth.FEATURES
    keys = [("19001", 2010), ("19001", 2011), ("19003", 2010), ("19005", 2010)]
    pix, table = [], []
    for i, (fips, year) in enumerate(keys):
        block = rng.normal(size=(20, len(f))) + i  # each county-year has its own mean
        if i == 0:
            block[0, 1] = 1e3  # an outlier pixel in a1, which the generator caps
        pix.append(pandas.DataFrame(block, columns=f).assign(fips=fips, year=year))
        table.append({"fips": fips, "year": year, "yield_t_ha": 10.0 + i, **dict(zip(f, block.mean(0) + 0.5))})
    pix = pandas.concat(pix).sample(frac=1, random_state=0)  # shuffled
    pix.astype({c: "float32" for c in f}).to_parquet(tmp_path / "pixels_maize.parquet")
    sizes = pandas.DataFrame({"fips": ["19001", "19001", "19003", "19005"], "year": [2011, 2010, 2010, 2010],
                              "n_crop": [100, 100, 100, 100], "n_valid": [90, 90, 10, 90]})  # 19003 under coverage
    sizes.to_parquet(tmp_path / "bags_maize.parquet")
    pandas.DataFrame(table[::-1]).to_parquet(tmp_path / "source.parquet")
    px = semisynth.load(tmp_path, tmp_path / "source.parquet")
    assert list(map(tuple, px.keys.to_numpy())) == [("19001", 2010), ("19001", 2011), ("19005", 2010)]
    assert numpy.bincount(px.group).tolist() == [20, 20, 20]
    # each group's z keeps its own county-year's ordering of means, and the table offset is
    # the same +0.5 raw units everywhere, i.e. +0.5/std in z
    means = semisynth.group_mean(px.z, px.group, 3)[:, 0]
    assert means[0] < means[1] < means[2]
    assert numpy.allclose(px.offset[:, 0], px.offset[0, 0], atol=1e-4) and px.offset[0, 0] > 0
    assert numpy.abs(px.z).max() == semisynth.Z_CAP


def test_domain_probe_separates_shifted_domains_only():
    import torch

    from qdann.model import QDANN

    torch.manual_seed(0)
    model = QDANN(n_features=5, lambda_=0.0, dropout=0.0)
    src = torch.randn(400, 5)
    same = semisynth.domain_probe_accuracy(model, src, torch.randn(400, 5), seed=0, domain_bn=False)
    shifted = semisynth.domain_probe_accuracy(model, src, torch.randn(400, 5) + 2, seed=0, domain_bn=False)
    assert same < 0.6 < 0.9 < shifted
    # per-domain BN normalizes each domain on its own, so a pure mean shift vanishes
    assert semisynth.domain_probe_accuracy(model, src, torch.randn(400, 5) + 2, seed=0, domain_bn=True) < 0.6


def test_every_grid_arm_runs_end_to_end(monkeypatch):
    monkeypatch.setattr(semisynth, "STEPS", 24)
    monkeypatch.setattr(semisynth, "BATCH", 4)
    monkeypatch.setattr(semisynth, "SUBSAMPLE", 120)
    px = pixels(n_groups=60, m=20)
    data = semisynth.world(px, "T1", 0.0, 1.0, 0.5, "aggregation", seed=0)
    arms = sorted({a for c in semisynth.cells() for a in c["arms"]})
    rows, fits = semisynth.run(px, data, fold=0, seed=0, arms=arms)
    assert set(rows.arm) == set(arms) and all(f["finite"] for f in fits)
    assert all(0 <= f["domain_probe_accuracy"] <= 1 for f in fits if "domain_probe_accuracy" in f)


def test_grid_matches_the_preregistered_fit_counts():
    fits = {}
    for c in semisynth.cells():
        fits[c["set"]] = fits.get(c["set"], 0) + sum(a != "ridge" for a in c["arms"]) * 15
    assert fits["core"] == 4410 and fits["gap"] + fits["control"] == 1080 and fits["t6"] == 105
    assert semisynth.importance_weights.__doc__  # IW arm present


def test_task_spec_keeps_v1_and_covers_the_b_grid_once():
    for i in range(semisynth.n_tasks("v1")):  # v1's mapping must not move (grid_v1 is on disk)
        assert semisynth.task_spec(i, "v1") == (semisynth.cells()[i // 5], i % 5, semisynth.SEEDS)
    seen = [(c["set"], c["family"], fold, s) for i in range(semisynth.n_tasks("b"))
            for c, fold, seeds in [semisynth.task_spec(i, "b")] for s in seeds]
    assert semisynth.n_tasks("b") == 70 and len(seen) == len(set(seen)) == 7 * 5 * 10
    assert not set(semisynth.B_SEEDS) & {*semisynth.SEEDS, *semisynth.PILOT["seeds"]}


def test_shared_bn_arms_run_in_the_positive_control(monkeypatch):
    monkeypatch.setattr(semisynth, "STEPS", 24)
    monkeypatch.setattr(semisynth, "BATCH", 4)
    monkeypatch.setattr(semisynth, "SUBSAMPLE", 120)
    px = pixels(n_groups=60, m=20)
    data = semisynth.world(px, "T1", 0.0, 1.0, 0.0, "control", seed=0)
    rows, fits = semisynth.run(px, data, fold=0, seed=0, arms=semisynth.B_ARMS, fold_seed=1,
                               rescore=semisynth.B_RESCORE)
    rescored = {f"{a}@T" for a in semisynth.B_RESCORE}
    assert set(rows.arm) == set(semisynth.B_ARMS) | rescored and all(f["finite"] for f in fits)
    assert {f["arm"] for f in fits} == set(rows.arm)  # every scored arm has a fit record (§7)
    r = rows.set_index(["arm", "group"]).r
    assert not numpy.allclose(r["bnmix"], r["bnmix@T"])  # rescoring changed the statistics


def test_b_folds_are_a_fresh_partition():
    px = pixels(n_groups=60, m=5)
    old, new = semisynth.folds(px, 0), semisynth.folds(px, semisynth.B_FOLD_SEED)
    assert sorted(numpy.concatenate(new)) == sorted(numpy.concatenate(old))
    assert any(set(a) != set(b) for a, b in zip(old, new))


def test_realdistrict_tasks_cover_rungs_folds_and_seeds_once():
    from qdann import realdistrict

    seen = [(rung, fold, s) for i in range(realdistrict.n_tasks())
            for rung, fold, seeds in [realdistrict.task_spec(i)] for s in seeds]
    assert len(seen) == len(set(seen)) == 2 * 5 * 10


def test_nmatch_subsample_keeps_whole_groups():
    from qdann import realdistrict_nmatch

    px = pixels(n_groups=60, m=4)
    data = {"seen": px.z, "y": numpy.arange(len(px.z), dtype=float), "county": numpy.zeros((60, px.z.shape[1])),
            "label": numpy.arange(60.0), "share": 0.5, "county_fips": numpy.arange(len(px.z))}
    realdistrict_nmatch.N_KEEP, keep = 20, realdistrict_nmatch.N_KEEP
    try:
        sub, out = realdistrict_nmatch.subsample(px, data, seed=10)
    finally:
        realdistrict_nmatch.N_KEEP = keep
    assert len(sub.keys) == 20 and sorted(set(sub.group)) == list(range(20))
    # each kept group holds all of its original rows, and its label travels with it
    for g in range(20):
        orig = int(out["label"][g])
        assert numpy.array_equal(out["y"][sub.group == g], data["y"][px.group == orig])

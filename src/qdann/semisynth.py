"""Semi-synthetic county->pixel benchmark on real Iowa 30 m features: the P1 pre-registration,
.claude/notes/aggregation_da_prereg.md (locked 2026-12-04). Every section number below is that
file's.

Real MPC pixel bags give the feature distribution; a known truth function gives every pixel a
yield; county labels are bag means of it plus NASS-like noise. Arms train on county rows (and,
for the DA arms, unlabeled pixels) and are scored within county-year on held-out counties'
pixels against the clean truth, which the real problem never has.

  uv run python -m qdann.semisynth --pilot data/semisynth/pilot

Research only: nothing shipped reads this.
"""

import argparse
import copy
import dataclasses
import hashlib
import json
import pathlib
import platform
import sys
import time

import numpy
import pandas
import torch

from qdann import train, tune, weather

FEATURES = [*weather.HARMONIC_COLUMNS, *weather.weather_columns("maize")]
HARMONICS = list(range(len(weather.HARMONIC_COLUMNS)))
C, A1, B1, TMMX_7 = (FEATURES.index(f) for f in ("c", "a1", "b1", "tmmx_7"))
COVERAGE = 0.5  # §2, as aggregation_shift.md
RIDGE_ALPHA = 1.0
NASS_CV = 0.04
STEPS = 6000
BATCH = 256
N_FOLDS = 5
N_SPURIOUS = 5
Z_CAP = 5.0  # generator scale: features capped at ±5 SD


@dataclasses.dataclass
class Pixels:
    """Kept pixels on the generator's global z scale (§2), grouped by county-year."""
    z: numpy.ndarray  # (N, F) float32
    group: numpy.ndarray  # (N,) county-year index into keys
    keys: pandas.DataFrame  # fips, year per group
    offset: numpy.ndarray  # (G, F): source-table row minus bag mean, z units (the gap regime)
    coef: numpy.ndarray  # T1's ridge coefficients on z
    intercept: float
    centre: numpy.ndarray  # the county rows' mean z, where T1 is centred
    sigma_w: numpy.ndarray  # median within-county-year SD of each harmonic, unshrunk
    mean: numpy.ndarray  # the global z scale: raw feature = z * std + mean (T6)
    std: numpy.ndarray


def load(bags: pathlib.Path = pathlib.Path("data/bags"),
         source: pathlib.Path = pathlib.Path("data/source_mpc_maize_2008_2023_l7_2021.parquet")) -> Pixels:
    table = weather.read(source)
    sizes = pandas.read_parquet(bags / "bags_maize.parquet")
    kept = sizes[(sizes.n_crop > 0) & (sizes.n_valid >= COVERAGE * sizes.n_crop)]
    keys = (kept[["fips", "year"]].merge(table[["fips", "year"]])
            .sort_values(["fips", "year"]).reset_index(drop=True))
    pix = pandas.read_parquet(bags / "pixels_maize.parquet", columns=["fips", "year", *FEATURES])
    pix = pix.merge(keys.reset_index(names="group")).sort_values("group", kind="stable")
    group = pix.group.to_numpy()
    z = pix[FEATURES].to_numpy(numpy.float32, copy=True)
    del pix
    mean, std = z.mean(0, dtype=numpy.float64), z.std(0, dtype=numpy.float64)
    z -= mean.astype(numpy.float32)
    z /= std.astype(numpy.float32)
    # 0.7% of pixels reach |z| 37 and set T2's κ (60% of its variance from 0.1% of pixels);
    # capped before anything is derived from z (§10, 2026-12-05)
    numpy.clip(z, -Z_CAP, Z_CAP, out=z)
    rows = keys.merge(table, how="left")
    county = (rows[FEATURES].to_numpy() - mean) / std
    offset = (county - group_mean(z, group, len(keys))).astype(numpy.float32)
    centre = county.mean(0)
    xc, y = county - centre, rows.yield_t_ha.to_numpy()
    coef = numpy.linalg.solve(xc.T @ xc + RIDGE_ALPHA * numpy.eye(len(FEATURES)), xc.T @ (y - y.mean()))
    within = numpy.sqrt(group_mean(z[:, HARMONICS] ** 2, group, len(keys))
                        - group_mean(z[:, HARMONICS], group, len(keys)) ** 2)
    return Pixels(z=z, group=group, keys=keys, offset=offset, coef=coef, intercept=float(y.mean()),
                  centre=centre, sigma_w=numpy.median(within, axis=0).astype(numpy.float32),
                  mean=mean, std=std)


def group_mean(v: numpy.ndarray, group: numpy.ndarray, n: int) -> numpy.ndarray:
    """Per-group means of v's rows (1-d or 2-d)."""
    counts = numpy.bincount(group, minlength=n)
    if v.ndim == 1:
        return numpy.bincount(group, v, minlength=n) / counts
    return numpy.stack([numpy.bincount(group, v[:, j], minlength=n) for j in range(v.shape[1])], 1) / counts[:, None]


def truth(px: Pixels, z: numpy.ndarray, family: str, level: float) -> numpy.ndarray:
    """§2's truth families, t/ha. `level`: T2's variance share, T4's beta_w / beta_c."""
    base = px.intercept + (z - px.centre) @ px.coef
    if family == "T1":
        return base
    if family == "T6":  # §2: the shipped ensemble applied to the pixels, t/ha
        return shipped(z * px.std + px.mean)
    if family == "T2":
        term = ((z[:, [C, A1, B1]].astype(numpy.float64) ** 2) - 1).sum(1)
    elif family == "T3":
        term, level = z[:, C].astype(numpy.float64) * z[:, TMMX_7], 0.25
    elif family == "T4":
        dev = z[:, C] - group_mean(z[:, C], px.group, len(px.keys))[px.group]
        return base + level * px.coef[C] * dev
    else:
        raise ValueError(family)
    return base + term * numpy.sqrt(level * base.var() / term.var())


def shipped(raw: numpy.ndarray, chunk: int = 200_000) -> numpy.ndarray:
    """The shipped model's q50 on raw feature rows in FEATURES order."""
    from qdann import predict

    model, saved = predict.load("maize")
    order = [FEATURES.index(f) for f in saved["features"]]
    x = (raw[:, order] - saved["feature_mean"]) / saved["feature_std"]
    with torch.no_grad():
        out = [model(torch.tensor(part, dtype=torch.float32))[0] for part in numpy.array_split(x, max(1, len(x) // chunk))]
    return torch.cat(out).double().numpy() * saved["label_std"] + saved["label_mean"]


def world(px: Pixels, family: str, level: float, shrink: float, eta: float, regime: str,
          seed: int) -> dict:
    """One cell's data (§2, §3). The draws (measurement error, label noise, spurious columns)
    follow `seed`, so seed spread covers the data as well as the fit."""
    rng = numpy.random.default_rng([seed, 2026])
    g, n = px.group, len(px.keys)
    zbar = group_mean(px.z, g, n).astype(numpy.float32)
    z = zbar[g] + numpy.float32(shrink) * (px.z - zbar[g])
    y = truth(px, z, family, level)
    seen = z.copy()
    seen[:, HARMONICS] += (eta * px.sigma_w * rng.standard_normal((len(z), len(HARMONICS)))).astype(numpy.float32)
    county = zbar + (px.offset if regime == "gap" else 0)
    ybar = group_mean(y, g, n)
    label = ybar + rng.normal(0, NASS_CV * ybar)
    if regime == "control":
        spur = (label - label.mean()) / label.std()
        county = numpy.hstack([county, spur[:, None] + rng.standard_normal((n, N_SPURIOUS))])
        seen = numpy.hstack([seen, 2 + rng.standard_normal((len(z), N_SPURIOUS))])
    years = px.keys.year.to_numpy()
    shares = [ybar[years == yr].var() / y[years[g] == yr].var() for yr in numpy.unique(years)]
    return {"seen": seen.astype(numpy.float32), "y": y, "county": county.astype(numpy.float32),
            "label": label, "share": float(numpy.median(shares))}


def clusters(px: Pixels) -> pandas.Series:
    """The fold unit per group: keys.cluster where given (yieldsat: farms, so a farm's fields
    are held out together), else keys.fips."""
    return px.keys["cluster"] if "cluster" in px.keys else px.keys.fips


def folds(px: Pixels, seed: int = 0) -> list[numpy.ndarray]:
    """§6: kept counties, permuted with `seed` (0 for grid v1), cut into 5 disjoint folds."""
    counties = numpy.sort(clusters(px).unique())
    return numpy.array_split(numpy.random.default_rng(seed).permutation(counties), N_FOLDS)


def discriminator_accuracy(model, source: torch.Tensor, target: torch.Tensor, seed: int,
                           domain_bn: bool) -> float:
    """G_d's own accuracy on held-out counties' rows and as many of their pixels, normalized as
    in training (per-domain arms: G_f per domain on batch statistics, on a copy). Meaningful
    only for arms that train G_d (the adversarial ones); see `domain_probe_accuracy`."""
    n = min(len(source), len(target))
    target = target[torch.randperm(len(target), generator=torch.Generator().manual_seed(seed))[:n]]
    source = source[:n]
    with torch.no_grad():
        if domain_bn:
            m = copy.deepcopy(model).train()
            logit = m.discriminator(torch.cat([m.features(source), m.features(target)])).squeeze(-1)
        else:
            logit = model.eval()(torch.cat([source, target]))[1]
    d = torch.cat([torch.ones(n), torch.zeros(n)])
    return float(((logit > 0).float() == d).float().mean())


def domain_probe_accuracy(model, source: torch.Tensor, target: torch.Tensor, seed: int,
                          domain_bn: bool) -> float:
    """How separable the two domains are in G_f's output: 5-fold accuracy of a fresh
    logistic regression on held-out counties' rows (unseen in training) and as many of their
    pixels, normalized as in training (per-domain arms: G_f per domain on batch statistics, on
    a copy so the model's target statistics stay put). 0.5 = aligned. G_d's own accuracy
    measured nothing: arms without the adversary never train G_d, and with it G_d is the
    player being fooled (§10, 2026-12-05)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = min(len(source), len(target))
    target = target[torch.randperm(len(target), generator=torch.Generator().manual_seed(seed))[:n]]
    source = source[:n]
    with torch.no_grad():
        if domain_bn:
            m = copy.deepcopy(model).train()
            f = torch.cat([m.features(source), m.features(target)])
        else:
            f = model.eval().features(torch.cat([source, target]))
    d = numpy.r_[numpy.ones(n), numpy.zeros(n)]
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(probe, f.numpy(), d, cv=5).mean())


ARMS = {  # §4: fit keyword arguments beyond the shared recipe
    "mlp": {},
    "bnmix": {"target": True},
    "adabn": {"target": True, "domain_bn": True},
    "dann_0.1": {"target": True, "domain_bn": True, "adversarial": True, "lambda_": 0.1},
    "dann_0.3": {"target": True, "domain_bn": True, "adversarial": True, "lambda_": 0.3},
    "dann_1": {"target": True, "domain_bn": True, "adversarial": True, "lambda_": 1.0},
    "dann_shared": {"target": True, "adversarial": True, "lambda_": 1.0},
    # full QDANN (§4 central cells): Eqs. 3-16 with the repo's shipped dropout and quantile loss;
    # the VAE is fit on a fixed SUBSAMPLE of target pixels (§10, 2026-12-05)
    "qdann": {"target": True, "adversarial": True, "lambda_": 1.0},
    # exploratory (scope_2026-12-05.md): DANN λ=1 whose adversary sees shuffled domain labels
    "dann_perm": {"target": True, "domain_bn": True, "adversarial": True, "lambda_": 1.0,
                  "permute_domains": True},
    "dann_shared_perm": {"target": True, "adversarial": True, "lambda_": 1.0, "permute_domains": True},
    # source rows reweighted by a density ratio, pixel-trained upper bound, Ferguson-style
    # pseudo-bags (exploratory): all source-only recipes on different rows
    "iw": {}, "pixel": {}, "pseudobag": {},
    "mlp_q": {},  # B confirmation: quantile loss, dropout 0.1, source-only
}
SUBSAMPLE = 50_000  # pixels for the VAE, the IW classifier and the pixel-trained arm
PSEUDO_K, PSEUDO_N = 5, 2  # pseudo-bags per county-year and pixels per bag (Ferguson et al. 2026: K 5, N 2)


def importance_weights(src_x: torch.Tensor, pix_x: torch.Tensor, seed: int) -> torch.Tensor:
    """p_t(x)/p_s(x) per source row from a logistic domain classifier (Shimodaira 2000),
    clipped at its 99th percentile and scaled to mean 1."""
    from sklearn.linear_model import LogisticRegression

    pick = numpy.random.default_rng(seed).choice(len(pix_x), min(SUBSAMPLE, len(pix_x)), replace=False)
    x = numpy.vstack([src_x.numpy(), pix_x[pick].numpy()])
    d = numpy.r_[numpy.ones(len(src_x)), numpy.zeros(len(pick))]
    p = LogisticRegression(max_iter=2000).fit(x, d).predict_proba(src_x.numpy())[:, 1]
    w = (1 - p) / p * len(src_x) / len(pick)
    w = numpy.minimum(w, numpy.quantile(w, 0.99))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def within(group: numpy.ndarray, pred: numpy.ndarray, y: numpy.ndarray) -> pandas.DataFrame:
    """§5's per-county-year statistics of pred against the clean truth y."""
    keys, inv = numpy.unique(group, return_inverse=True)
    n = numpy.bincount(inv)
    mean = lambda v: numpy.bincount(inv, v) / n  # noqa: E731
    a, b = pred - mean(pred)[inv], y - mean(y)[inv]
    sa, sb = numpy.sqrt(mean(a * a)), numpy.sqrt(mean(b * b))
    r = mean(a * b) / (sa * sb)
    k = sa / sb
    return pandas.DataFrame({
        "group": keys, "r": r, "k": k, "sd_pred": sa, "sd_truth": sb,
        "rmse": numpy.sqrt(mean((a - b) ** 2)),
        "rmse_rescaled": sb * numpy.sqrt(numpy.maximum(2 - 2 * r, 0)),
        "bias": mean(pred) - mean(y),
        "mean_truth": mean(y),  # with bias: county-level skill of the pixel means
    })


def run(px: Pixels, data: dict, fold: int, seed: int, arms: list[str],
        fold_seed: int = 0, rescore: frozenset = frozenset(),
        batch: int | None = None) -> tuple[pandas.DataFrame, list[dict]]:
    """Every arm on one fold and seed: per-county-year rows for the test counties, and one
    record per fit (timing, divergence, discriminator accuracy, k0 inputs). Arms in `rescore`
    are also scored as "<arm>@T": the same weights with exact target BN statistics. `batch`
    defaults to BATCH (yieldsat has fewer source rows than one batch of 256)."""
    torch.set_num_threads(1)  # train.fit pins this too, but the qdann arm's VAE runs before it
    BATCH = batch or globals()["BATCH"]  # noqa: N806  (read at call time: tests patch it)
    test_counties = folds(px, fold_seed)[fold]
    held = clusters(px).isin(test_counties).to_numpy()
    years = px.keys.year.to_numpy()
    county, label = data["county"], data["label"]
    mean, std = county[~held].mean(0), county[~held].std(0)
    scale = lambda v: torch.tensor((v - mean) / std, dtype=torch.float32)  # noqa: E731
    src_x, pix_x = scale(county[~held]), scale(data["seen"])
    ymean, ystd = label[~held].mean(), label[~held].std()
    src_y = torch.tensor((label[~held] - ymean) / ystd, dtype=torch.float32)
    pix_years = torch.tensor(years[px.group])
    src_years = torch.tensor(years[~held])
    test_pix = held[px.group]
    train_pix = ~test_pix
    epochs = STEPS // (len(src_x) // BATCH)  # full batches only (drop_last)
    pix_truth_sd = data["y"][train_pix].std()
    out, fits = [], []
    for arm in arms:
        t0 = time.time()
        if arm == "ridge":
            xc = src_x.numpy().astype(numpy.float64)
            c0 = xc.mean(0)
            coef = numpy.linalg.solve((xc - c0).T @ (xc - c0) + RIDGE_ALPHA * numpy.eye(xc.shape[1]),
                                      (xc - c0).T @ src_y.numpy())
            pred = ((pix_x.numpy() - c0) @ coef) * ystd + ymean
            model = None
        else:
            kw = dict(ARMS[arm])
            target = kw.pop("target", False)
            x, y, yrs, ep = src_x, src_y, src_years, epochs
            recipe = {"quantile": False, "dropout": 0.0}
            rng = numpy.random.default_rng([seed, 7])
            if arm == "iw":
                kw["sample_weights"] = importance_weights(src_x, pix_x, seed)
            elif arm == "pixel":  # truth-labelled training-county pixels: the upper bound
                pick = rng.choice(numpy.flatnonzero(train_pix), min(SUBSAMPLE, int(train_pix.sum())), replace=False)
                x = pix_x[pick]
                y = torch.tensor((data["y"][pick] - ymean) / ystd, dtype=torch.float32)
            elif arm == "pseudobag":  # county rows plus small bags of their pixels, county label
                counts = numpy.bincount(px.group, minlength=len(px.keys))  # pixels are sorted by group
                starts = numpy.r_[0, numpy.cumsum(counts)[:-1]][~held]
                draw = rng.random((len(starts), PSEUDO_K, PSEUDO_N)) * counts[~held][:, None, None]
                bags = (starts[:, None, None] + draw.astype(numpy.int64)).reshape(-1, PSEUDO_N)
                x = torch.cat([src_x, pix_x[torch.from_numpy(bags)].mean(1)])
                y = torch.cat([src_y, src_y.repeat_interleave(PSEUDO_K)])
            elif arm == "mlp_q":  # the shipped recipe, source-only: QDANN's no-DA twin
                recipe = {"quantile": True, "dropout": train.DROPOUT}
            elif arm == "qdann":
                recipe = {"quantile": True, "dropout": train.DROPOUT}
                pick = rng.choice(len(pix_x), min(SUBSAMPLE, len(pix_x)), replace=False)  # realdistrict: 23k rows
                # the VAE trains at its own batch (vae.fit's 256): `batch` must not shorten it
                vae_epochs = max(1, STEPS // (SUBSAMPLE // globals()["BATCH"]))
                keep, kw["sample_weights"] = train.vae_weights(x, pix_x[pick], epochs=vae_epochs,
                                                               seed=seed, crop="maize")
                x, y, yrs = x[keep], y[keep], yrs[keep]
            fit_batch = BATCH  # `batch` or the constant, as resolved above
            if arm in ("pixel", "pseudobag", "qdann"):
                # realdistrict's state rung: the VAE can leave under a batch (drop_last would
                # leave none), so the batch shrinks to the rows; never at pixel scale
                fit_batch = min(BATCH, len(x))
                ep = STEPS // (len(x) // fit_batch)
            model = train.fit(source_x=x, source_y=y, epochs=ep, seed=seed,
                              batch_size=fit_batch, drop_last=True,
                              target_x=pix_x if target else None,
                              source_years=yrs if target else None,
                              target_years=pix_years if target else None, **recipe, **kw)
            with torch.no_grad():
                pred = torch.cat([model(part)[0] for part in torch.split(pix_x, 200_000)]).numpy() * ystd + ymean
        rec = {"arm": arm, "fold": fold, "seed": seed, "seconds": round(time.time() - t0, 1),
               # §7 divergence, as amended: training counties' pixel predictions against
               # their pixel truth (county-row predictions mean nothing under target BN)
               "train_sd_over_truth_sd": float(pred[train_pix].std() / pix_truth_sd),
               "finite": bool(numpy.isfinite(pred).all())}
        if model is not None:  # source-only too: the no-alignment baseline
            args = (model, scale(county[held]), pix_x[torch.from_numpy(test_pix)], seed,
                    ARMS[arm].get("domain_bn", False))
            rec["domain_probe_accuracy"] = domain_probe_accuracy(*args)
            if ARMS[arm].get("adversarial"):  # a linear probe is near-blind after per-domain BN
                rec["discriminator_accuracy"] = discriminator_accuracy(*args)
            rec["n_train_rows"], rec["batch"] = len(x), fit_batch
            rec["train_label_mean"] = float(y.mean())  # standardized: the VAE filter's selection on y
        if arm == "mlp":  # k0 (§4 shrink-fixed): county-row vs pixel prediction variance per year
            with torch.no_grad():
                cpred = model(scale(county))[0].numpy() * ystd + ymean
            rec["k0_by_year"] = {int(yr): float(numpy.sqrt(cpred[years == yr].var() / pred[years[px.group] == yr].var()))
                                 for yr in numpy.unique(years)}
        fits.append(rec)
        stats = within(px.group[test_pix], pred[test_pix], data["y"][test_pix])
        out.append(stats.assign(arm=arm, fold=fold, seed=seed))
        if arm in rescore:  # is the shared-BN loss in the weights or in the inference statistics?
            t0 = time.time()
            m = copy.deepcopy(model)
            train.target_statistics(m, pix_x)
            with torch.no_grad():
                pred = torch.cat([m(part)[0] for part in torch.split(pix_x, 200_000)]).numpy() * ystd + ymean
            fits.append({"arm": f"{arm}@T", "fold": fold, "seed": seed, "seconds": round(time.time() - t0, 1),
                         "train_sd_over_truth_sd": float(pred[train_pix].std() / pix_truth_sd),
                         "finite": bool(numpy.isfinite(pred).all())})
            stats = within(px.group[test_pix], pred[test_pix], data["y"][test_pix])
            out.append(stats.assign(arm=f"{arm}@T", fold=fold, seed=seed))
    rows = pandas.concat(out, ignore_index=True)
    rows = rows.merge(px.keys.reset_index(names="group"), on="group")
    return rows, fits


PILOT = {"cells": [("T1", 0.0), ("T4", -2.0)], "shrink": 1.0, "eta": 0.0, "regime": "aggregation",
         "fold": 0, "seeds": [100, 101], "arms": ["mlp", "bnmix", "adabn", "dann_1", "dann_shared"]}


def pilot(out: pathlib.Path) -> None:
    """§8's pilot: timing, divergence and collapse, the generator, and the AdaBN effect's size.
    Its numbers enter no test."""
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    px = load()
    print(f"{len(px.keys)} county-years, {len(px.z)} pixels; sigma_w {numpy.round(px.sigma_w, 2)}", flush=True)
    print("county-years per year:", px.keys.year.value_counts().sort_index().to_dict(), flush=True)
    all_rows, all_fits = [], []
    for family, level in PILOT["cells"]:
        for seed in PILOT["seeds"]:
            data = world(px, family, level, PILOT["shrink"], PILOT["eta"], PILOT["regime"], seed)
            print(f"{family} {level} seed {seed}: between share {data['share']:.2f}", flush=True)
            rows, fits = run(px, data, PILOT["fold"], seed, PILOT["arms"])
            cell = {"family": family, "level": level, "share": data["share"]}
            all_rows.append(rows.assign(**cell))
            all_fits += [f | cell for f in fits]
            summary = rows.groupby("arm")[["r", "k", "rmse"]].mean().round(3)
            print(summary.to_string(), "\n", [(f["arm"], f["seconds"]) for f in fits], flush=True)
    pandas.concat(all_rows).to_parquet(out / "rows.parquet")
    (out / "fits.json").write_text(json.dumps(
        {"pilot": PILOT, "provenance": provenance(), "fits": all_fits}, indent=1, default=str))


TRUTHS = [("T1", 0.0), ("T2", 0.10), ("T2", 0.25), ("T2", 0.50), ("T3", 0.0), ("T4", -2.0), ("T4", 1.0)]
SEEDS = (0, 1, 2)  # §6
CORE_ARMS = ["ridge", "mlp", "bnmix", "adabn", "dann_0.1", "dann_0.3", "dann_1", "dann_shared"]
REGIME_ARMS = ["mlp", "bnmix", "adabn", "dann_1", "dann_shared", "iw"]


def cells() -> list[dict]:
    """§8's cells, in a fixed order: one Sherlock task per (cell, fold)."""
    out = [{"set": "core", "family": f, "level": lv, "shrink": s, "eta": e, "regime": "aggregation",
            "arms": CORE_ARMS} for f, lv in TRUTHS for s in (0.25, 0.5, 1.0) for e in (0.0, 0.5)]
    out += [{"set": "gap", "family": f, "level": lv, "shrink": 1.0, "eta": 0.0, "regime": "gap",
             "arms": REGIME_ARMS} for f, lv in TRUTHS]
    out += [{"set": "control", "family": f, "level": lv, "shrink": 1.0, "eta": 0.0, "regime": "control",
             "arms": REGIME_ARMS} for f, lv in TRUTHS if f in ("T1", "T2", "T3")]
    out += [{"set": "central", "family": f, "level": lv, "shrink": 1.0, "eta": 0.0, "regime": "aggregation",
             "arms": ["qdann", "pixel", "iw", "dann_perm", "dann_shared_perm", "pseudobag"]} for f, lv in TRUTHS]
    out += [{"set": "t6", "family": "T6", "level": 0.0, "shrink": 1.0, "eta": 0.0, "regime": "aggregation",
             "arms": CORE_ARMS}]
    return out


B_TRUTHS = [("T1", 0.0), ("T2", 0.25), ("T3", 0.0), ("T6", 0.0)]
B_SEEDS = tuple(range(10, 20))  # fresh: grid v1 used 0-2, the pilot 100-101
B_FOLD_SEED = 1  # a fresh county partition (grid v1: 0)
B_ARMS = ["mlp", "mlp_q", "ridge", "adabn", "bnmix", "dann_1", "dann_shared", "dann_shared_perm", "qdann"]
B_RESCORE = frozenset({"bnmix", "dann_shared", "dann_shared_perm", "qdann"})


def b_cells() -> list[dict]:
    """The B confirmation (research/b_confirmation_prereg.md): shrink 1, η 0; aggregation on
    T1, T2 (κ 25%), T3, T6, and the positive control on T1-T3 (P1 §3 defines it there only)."""
    return ([{"set": "b_core", "family": f, "level": lv, "shrink": 1.0, "eta": 0.0, "regime": "aggregation",
              "arms": B_ARMS} for f, lv in B_TRUTHS]
            + [{"set": "b_control", "family": f, "level": lv, "shrink": 1.0, "eta": 0.0, "regime": "control",
                "arms": B_ARMS} for f, lv in B_TRUTHS if f != "T6"])


# grid -> (cells, seed blocks per task, fold seed, arms rescored with target BN statistics)
GRIDS = {"v1": (cells, [SEEDS], 0, frozenset()), "b": (b_cells, [B_SEEDS[:5], B_SEEDS[5:]], B_FOLD_SEED, B_RESCORE)}


def task_spec(i: int, grid: str = "v1") -> tuple[dict, int, tuple]:
    """Task i -> (cell, fold, seeds): cells x folds x seed blocks, seed block fastest."""
    make, blocks = GRIDS[grid][:2]
    c, rest = divmod(i, N_FOLDS * len(blocks))
    fold, b = divmod(rest, len(blocks))
    return make()[c], fold, tuple(blocks[b])


def n_tasks(grid: str = "v1") -> int:
    make, blocks = GRIDS[grid][:2]
    return len(make()) * N_FOLDS * len(blocks)


def task(i: int, out: pathlib.Path, grid: str = "v1") -> None:
    """Task i of `task_spec`, every arm; skipped if its json exists, so a resubmitted array
    reruns only what is missing."""
    cell, fold, seeds = task_spec(i, grid)
    fold_seed, rescore = GRIDS[grid][2:]
    stem = out / f"task_{i:04d}"
    if stem.with_suffix(".json").exists():
        done = json.loads(stem.with_suffix(".json").read_text())
        if (done.get("grid", "v1"), done["cell"], done["fold"], done.get("seeds", list(SEEDS))) != (
                grid, json.loads(json.dumps(cell)), fold, list(seeds)):
            raise SystemExit(f"{stem}.json is another grid's task: wrong --out for --grid {grid}?")
        print(f"task {i} done, skipping", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    px = load()
    all_rows, all_fits = [], []
    for seed in seeds:
        data = world(px, cell["family"], cell["level"], cell["shrink"], cell["eta"], cell["regime"], seed)
        rows, fits = run(px, data, fold, seed, cell["arms"], fold_seed, rescore)
        tags = {k: cell[k] for k in ("set", "family", "level", "shrink", "eta", "regime")} | {"share": data["share"]}
        all_rows.append(rows.assign(**tags))
        all_fits += [f | tags for f in fits]
        print(f"task {i} seed {seed}: " + str([(f["arm"], f["seconds"]) for f in fits]), flush=True)
    pandas.concat(all_rows).to_parquet(stem.with_suffix(".parquet"))
    stem.with_suffix(".json").write_text(json.dumps(  # written last: the done marker
        {"task": i, "grid": grid, "cell": cell, "fold": fold, "seeds": list(seeds), "provenance": provenance(), "fits": all_fits},
        indent=1, default=str))


LOCK = [pathlib.Path(f) for f in ("research/b_confirmation_prereg.md", "research/analyze_b.py",
                                   "src/qdann/semisynth.py", "src/qdann/realdistrict.py",
                                   "sherlock/semisynth.sbatch")]


def provenance() -> dict:
    """Git state and the sha256 of every input file."""
    files = [pathlib.Path("data/bags/pixels_maize.parquet"), pathlib.Path("data/bags/bags_maize.parquet"),
             pathlib.Path("data/source_mpc_maize_2008_2023_l7_2021.parquet"),
             pathlib.Path("data/models/qdann_maize.pt")]  # T6's truth
    record = tune.provenance()
    cpu = [ln.split(":", 1)[1].strip() for ln in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
           if ln.startswith("model name")] if pathlib.Path("/proc/cpuinfo").exists() else ["unknown"]
    record["host"], record["cpu"] = platform.node(), cpu[0]  # bit-exact reruns need the same CPU type
    # the B lock (research/b_confirmation_prereg.md): the plan and the code as they ran, so a
    # later commit of the same files proves they predate the scores
    record["lock"] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in LOCK if f.exists()}
    record["inputs"] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=pathlib.Path, help="output directory for §8's pilot")
    parser.add_argument("--task", type=int, help="one (cell, fold) of the full grid; with --out")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--n-tasks", action="store_true", help="print the number of grid tasks")
    parser.add_argument("--grid", choices=sorted(GRIDS), default="v1")
    args = parser.parse_args()
    if args.n_tasks:
        print(n_tasks(args.grid))
    elif args.task is not None:
        task(args.task, args.out, args.grid)
    elif args.pilot:
        pilot(args.pilot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

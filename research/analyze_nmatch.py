"""R-mech-n (research/b_confirmation_prereg.md §9, amendment 1): the state rung against the
row-matched district rung. Written before any score existed.

uv run python research/analyze_nmatch.py   -> data/semisynth/grid_nmatch_analysis.json   (repo root)

Δr = DANN-shared − DANN λ=1 per test group-year, seeds averaged, then the mean over group-years.
Bootstrap: each rung resamples its own groups (states; districts) with all their years, and both
share the seed draws (B = 2,000). D_n = Δr_state − Δr_district_n. Supported if the 95% CI upper
< 0, falsified if the CI lower > 0, otherwise inconclusive.
"""
import json
import os
import pathlib

import numpy
import pandas

REAL = pathlib.Path(os.environ.get("REAL_DIR", "data/semisynth/grid_real"))
NMATCH = pathlib.Path(os.environ.get("NMATCH_DIR", "data/semisynth/grid_nmatch"))
B = int(os.environ.get("BOOT", 2000))
SEEDS = list(range(10, 20))


def load(grid, n_tasks, rung, arms):
    jsons = [json.loads(f.read_text()) for f in sorted(grid.glob("task_*.json"))]
    assert len(jsons) == n_tasks, f"{grid}: {len(jsons)} of {n_tasks} tasks"
    rows = pandas.concat([pandas.read_parquet(f) for f in sorted(grid.glob("task_*.parquet"))], ignore_index=True)
    rows = rows[(rows.family == rung) & rows.arm.isin(arms)]
    fits = pandas.DataFrame([x for j in jsons for x in j["fits"]])
    fits = fits[(fits.family == rung) & fits.arm.isin(arms)]
    bad = fits.loc[~fits.finite | (fits.train_sd_over_truth_sd > 5), ["fold", "seed"]].drop_duplicates()
    rows = rows.merge(bad.assign(_x=1), on=["fold", "seed"], how="left").query("_x != _x")  # paired drop (§5)
    return rows, len(bad), sorted({str(j["provenance"].get("lock")) for j in jsons})


def delta(rows, rng_w, m):
    """[B+1] mean over group-years of the seed-averaged Δr, groups resampled by rng_w."""
    g = rows.pivot_table(index=["fips", "year", "seed"], columns="arm", values="r")
    d = (g.dann_shared - g.dann_1).unstack("seed").reindex(columns=SEEDS)  # [group-year, seed]
    ok = d.notna().to_numpy()
    v = numpy.where(ok, d.to_numpy(), 0)
    sd = (v @ m.T) / numpy.where((ok @ m.T) > 0, ok @ m.T, numpy.nan)  # [group-year, B+1]
    units = d.index.get_level_values("fips")
    uid, inv = numpy.unique(units, return_inverse=True)
    w = numpy.vstack([numpy.ones(len(uid)), rng_w.multinomial(len(uid), numpy.ones(len(uid)) / len(uid), size=B)])
    wy = w[:, inv].T  # [group-year, B+1]
    return numpy.nansum(sd * wy, 0) / numpy.where(numpy.isnan(sd), 0, wy).sum(0)


rng = numpy.random.default_rng(20261208)
M = numpy.vstack([numpy.ones(len(SEEDS)), rng.multinomial(len(SEEDS), numpy.ones(len(SEEDS)) / len(SEEDS), size=B)])
state, bad_s, lock_s = load(REAL, 20, "state", ["dann_1", "dann_shared"])
dist_n, bad_n, lock_n = load(NMATCH, 10, "district_n", ["dann_1", "dann_shared"])
d_state = delta(state, numpy.random.default_rng(1), M)
d_dist = delta(dist_n, numpy.random.default_rng(2), M)
dn = d_state - d_dist
lo, hi = numpy.quantile(dn[1:], [0.025, 0.975])
q = lambda d: [float(d[0]), *map(float, numpy.quantile(d[1:], [0.025, 0.975]))]  # noqa: E731
out = {"R_mech_n": {"est": float(dn[0]), "lo": float(lo), "hi": float(hi),
                    "decision": "supported" if hi < 0 else "falsified" if lo > 0 else "inconclusive"},
       "delta_state": q(d_state), "delta_district_n": q(d_dist),
       "dropped_fold_seeds": {"state": bad_s, "district_n": bad_n}, "locks": {"real": lock_s, "nmatch": lock_n}}
(NMATCH.parent / "grid_nmatch_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["R_mech_n"]), "state", [round(x, 3) for x in out["delta_state"]],
      "district_n", [round(x, 3) for x in out["delta_district_n"]])

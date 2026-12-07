"""P1-B confirmation: the locked tests of research/b_confirmation_prereg.md §3. Written before the run.

uv run python research/analyze_b.py   -> data/semisynth/grid_b_analysis.json   (from the repo root)

Statistic (P1 §5): per test county-year, seeds averaged; cell = mean over test county-years;
family = its one cell. Contrasts per county-year. CI: joint bootstrap, 2,000 resamples of
counties (all their years) and the 10 seeds; Bonferroni inside each hypothesis (b_core: 4
families, b_control: 3). Same machinery as analyze_grid_v1.py.
"""
import json
import os
import pathlib

import numpy
import pandas

MODE = os.environ.get("MODE", "b")  # "b": the pixel-scale grid (§2-§5); "real": §R; "yieldsat": §Y
GRID = pathlib.Path(os.environ.get("GRID_DIR", "data/yieldsat/grid" if MODE == "yieldsat"
                                   else f"data/semisynth/grid_{MODE}"))  # override: dry runs
B, CHUNK, ALPHA = int(os.environ.get("BOOT", 2000)), 250, 0.05
CELL = ["set", "family", "level", "shrink", "eta", "regime"]
CORE, CTRL = ["T1", "T2", "T3", "T6"], ["T1", "T2", "T3"]
SEEDS = list(range(10, 20))
N_TASKS = {"b": 70, "real": 20, "yieldsat": 20}[MODE]
N_FITS = N_TASKS * 5 * (14 if MODE == "yieldsat" else 13)  # 5 seeds per task; 9 arms (+ pixel, §Y) + 4 rescored

rows = pandas.concat([pandas.read_parquet(f) for f in sorted(GRID.glob("task_*.parquet"))], ignore_index=True)
jsons = [json.loads(f.read_text()) for f in sorted(GRID.glob("task_*.json"))]
fits = pandas.DataFrame([x for j in jsons for x in j["fits"]])
assert len(jsons) == N_TASKS and len(fits) == N_FITS, "grid incomplete"
assert sorted(rows.seed.unique()) == SEEDS
prov = {(j["provenance"]["git_commit"], j["provenance"]["git_dirty"]) for j in jsons}
cpus = sorted({j["provenance"].get("cpu", "unrecorded") for j in jsons})
locks = {json.dumps(j["provenance"].get("lock"), sort_keys=True) for j in jsons}
assert len(prov) == 1 and len(locks) == 1, f"tasks ran different code: {prov}, {len(locks)} lock sets"
# a dirty tree is allowed only with the lock hashes (§6): they pin what ran when it was not committed
assert not next(iter(prov))[1] or json.loads(next(iter(locks))), "dirty tree and no lock hashes"
assert all(j.get("grid") == MODE for j in jsons), "a task json from another grid"

# ---- P1 §7 exclusions ----------------------------------------------------------------
key = CELL + ["arm", "fold", "seed"]
fits["diverged"] = ~fits.finite | (fits.train_sd_over_truth_sd > 5)
sdp = rows.groupby(key).sd_pred.mean().rename("sdp").reset_index()
src = sdp[sdp.arm == "mlp"].drop(columns="arm").rename(columns={"sdp": "sdp_mlp"})
sdp = sdp.merge(src, on=[k for k in key if k != "arm"], how="left")
sdp["collapsed"] = sdp.sdp < 0.05 * sdp.sdp_mlp
fits = fits.merge(sdp[key + ["collapsed"]], on=key, how="left")
assert fits.collapsed.notna().all(), "a fit with no scored rows: the collapse check cannot run"
by_arm = fits.groupby(CELL + ["arm"]).diverged.mean()
excl = {"n_fits": len(fits), "diverged": int(fits.diverged.sum()), "collapsed": int(fits.collapsed.sum()),
        "failed_cell_arms": [list(c) for c, v in by_arm.items() if v > 0.1]}  # P1 §7's 10%, per arm
# P1 §7: diverged fits dropped and counted; collapsed kept, flagged, and a sensitivity run without
# them. A dropped fit takes its (cell, fold, seed) out for every arm, so contrasts stay paired.
unit = CELL + ["fold", "seed"]
drop = lambda r, m: r.merge(fits.loc[m, unit].drop_duplicates().assign(_x=1), on=unit, how="left").query("_x != _x").drop(columns="_x")  # noqa: E731
rows = drop(rows, fits.diverged)

rows["raw_rmse"] = numpy.sqrt(rows.rmse ** 2 + rows.bias ** 2)  # demeaned MSE + bias² = raw MSE
rows["within_r2"] = 2 * rows.r * rows.k - rows.k ** 2
rows["cell"] = list(zip(*(rows[c] for c in CELL)))
counties, years = numpy.sort(rows.fips.unique()), numpy.sort(rows.year.unique())
rows["ci"] = rows.fips.map({c: i for i, c in enumerate(counties)})
rows["yi"] = rows.year.map({y: i for i, y in enumerate(years)})
rows["si"] = rows.seed.map({s: i for i, s in enumerate(SEEDS)})
C, Y, S = len(counties), len(years), len(SEEDS)

rng = numpy.random.default_rng(20261207)
if MODE == "b":
    W = numpy.vstack([numpy.ones(C), rng.multinomial(C, numpy.ones(C) / C, size=B)])  # row 0 = point
elif MODE == "yieldsat":  # §Y: each crop resamples its own farms; a field weighs as its farm's draw
    W = numpy.ones((B + 1, C))
    for fam in sorted(rows.family.unique()):
        sub = rows.loc[rows.family == fam, ["ci", "cluster"]].drop_duplicates()
        assert not sub.ci.duplicated().any(), "a field on two farms"
        farms = {f: i for i, f in enumerate(sorted(sub.cluster.unique()))}
        draw = rng.multinomial(len(farms), numpy.ones(len(farms)) / len(farms), size=B)
        W[1:, sub.ci.to_numpy()] = draw[:, sub.cluster.map(farms).to_numpy()]
else:  # §R: each rung resamples its own groups (states, districts), independently
    W = numpy.ones((B + 1, C))
    for fam in sorted(rows.family.unique()):
        idx = numpy.sort(rows.loc[rows.family == fam, "ci"].unique())
        W[1:, idx] = rng.multinomial(len(idx), numpy.ones(len(idx)) / len(idx), size=B)
M = numpy.vstack([numpy.ones(S), rng.multinomial(S, numpy.ones(S) / S, size=B)])


def cube(sel, col, cells):
    """value[cell, county, year, seed], NaN where absent."""
    v = numpy.full((len(cells), C, Y, S), numpy.nan)
    k = sel.cell.map({c: i for i, c in enumerate(cells)}).to_numpy()
    v[k, sel.ci.to_numpy(), sel.yi.to_numpy(), sel.si.to_numpy()] = sel[col].to_numpy()
    return v


def seedavg(v, m):
    ok = ~numpy.isnan(v)
    num = numpy.einsum("kcys,bs->bkcy", numpy.where(ok, v, 0), m)
    den = numpy.einsum("kcys,bs->bkcy", ok.astype(float), m)
    with numpy.errstate(invalid="ignore"):
        return num / numpy.where(den > 0, den, numpy.nan)


def cellmean(x, w):
    ok = ~numpy.isnan(x)
    return (numpy.einsum("bkcy,bc->bk", numpy.where(ok, x, 0), w)
            / numpy.einsum("bkcy,bc->bk", ok.astype(float), w))


def boot(specs, col, combine):
    """[B+1] statistic of combine(*seed-averaged cubes), one cube per (cell, arm) in specs;
    row 0 is the point. Cubes line up by county, year and seed, so contrasts are per
    county-year, across regimes too (the DiD)."""
    cubes = [cube(rows[(rows.arm == a) & rows.cell.isin([c])], col, [c]) for c, a in specs]
    out = [cellmean(combine(*[seedavg(c, M[s:s + CHUNK]) for c in cubes]), W[s:s + CHUNK])
           for s in range(0, B + 1, CHUNK)]
    return numpy.vstack(out)[:, 0]


ALL_CELLS = set(fits[CELL].drop_duplicates().itertuples(index=False, name=None))  # dropped cells stay: NaN -> undecidable


def cell_of(set_, fam):
    (c,) = {c for c in ALL_CELLS if c[0] == set_ and c[1] == fam}
    return c


def year_sign(specs, col, combine):
    g = [rows[(rows.arm == a) & rows.cell.isin([c])].groupby(["fips", "year"])[col].mean() for c, a in specs]
    d = combine(*g).dropna().groupby(level="year").mean()
    return float((numpy.sign(d) == numpy.sign(d.mean())).mean())


def family_stats(specs_by_fam, col, combine):
    level = 1 - ALPHA / len(specs_by_fam)
    res = {}
    for fam, specs in specs_by_fam.items():
        d = boot(specs, col, combine)
        lo, hi = numpy.quantile(d[1:], [(1 - level) / 2, (1 + level) / 2])
        res[fam] = {"est": float(d[0]), "lo": float(lo), "hi": float(hi), "level": level,
                    "year_sign": year_sign(specs, col, combine)}
    return res


diff = lambda x, y: x - y  # noqa: E731
did = lambda tc, tk, ac, ak: (tc - tk) - (ac - ak)  # noqa: E731  (core − control): twin minus arm


def contrast(set_, a, b, col, fams):
    return family_stats({f: [(cell_of(set_, f), a), (cell_of(set_, f), b)] for f in fams}, col, diff)


def undecidable(res):
    return any(numpy.isnan([r["est"], r["lo"], r["hi"]]).any() for r in res.values())


def ranking(res):
    if undecidable(res):
        return "undecidable (a family has no estimate)"
    if any(r["lo"] > 0 for r in res.values()):
        return "falsified (a family with Δr CI above 0)"
    if all(-0.02 <= r["lo"] and r["hi"] <= 0.02 for r in res.values()):
        return "falsified (all CIs within ±0.02)"
    return "supported" if sum(r["hi"] < -0.02 for r in res.values()) >= 3 else "inconclusive"


def tie(res):
    if undecidable(res):
        return "undecidable (a family has no estimate)"
    return "supported" if sum(-0.02 <= r["lo"] and r["hi"] <= 0.02 for r in res.values()) >= 3 else "not shown"


def fams_of(res, fams):
    return {f: res[f] for f in fams}


def tests() -> dict:
    res = {}
    for name, (a, b, rule) in {"HB2": ("dann_shared", "dann_1", ranking), "HB2T": ("dann_shared@T", "dann_1", ranking),
                               "HB1": ("bnmix", "adabn", ranking), "HB1T": ("bnmix@T", "adabn", ranking),
                               "HB3": ("qdann", "mlp_q", ranking), "HEQ": ("dann_1", "mlp", tie)}.items():
        res[name] = contrast("b_core", a, b, "r", CORE)
        res[name]["decision"] = rule(fams_of(res[name], CORE))
    # §4 gates on T1-T3; QDANN's are reported only (its VAE selects on the label here)
    for arm, twin in {"dann_1": "adabn", "dann_shared": "bnmix", "qdann": "mlp_q"}.items():
        lvl = contrast("b_control", arm, "mlp", "raw_rmse", CTRL)
        pat = family_stats({f: [(cell_of("b_core", f), twin), (cell_of("b_control", f), twin),
                                (cell_of("b_core", f), arm), (cell_of("b_control", f), arm)] for f in CTRL},
                           "r", did)
        res[f"G_{arm}"] = {
            "level": lvl | {"decision": "not passed" if undecidable(fams_of(lvl, CTRL)) else
                            "passed" if sum(r["hi"] < 0 for r in fams_of(lvl, CTRL).values()) >= 2 else "not passed"},
            "pattern": pat | {"twin": twin, "decision": "not passed" if undecidable(fams_of(pat, CTRL)) else
                              "passed" if sum(r["lo"] > 0 for r in fams_of(pat, CTRL).values()) >= 2 else "not passed"},
            "role": "reported only" if arm == "qdann" else "gate"}
    gd, gs = res["G_dann_1"], res["G_dann_shared"]
    if "not passed" in (gd["level"]["decision"], gs["level"]["decision"]):
        reading = "implementation suspect: every B result conditional"
    elif gd["pattern"]["decision"] != "passed":
        reading = "G-pattern not validated: HB2 conditional on our implementation"
    elif gs["pattern"]["decision"] == "passed":
        reading = "unconditional: the cost is not a failure to remove spurious signal"
    else:
        reading = "shared BN: the adversary removes the level shift but not within-county damage"
    res["HB2"]["gate_reading"] = res["HB3"]["gate_reading"] = reading
    res["reported"] = {
        "dann_shared_minus_perm": contrast("b_core", "dann_shared", "dann_shared_perm", "r", CORE),
        "ridge_minus_mlp": contrast("b_core", "ridge", "mlp", "r", CORE),
        "arm_minus_mlp": {a: contrast("b_core", a, "mlp", "r", CORE)
                          for a in sorted(set(rows.arm) - {"mlp"})},
    }
    return res


RUNGS = ["district", "state"]
PREDICTED = {"district": -0.009, "state": -0.034}  # §R: v1's line, Δr = −0.102 + 0.113·share


def tests_real() -> dict:
    res = {}
    d = {r: boot([(cell_of("real", r), "dann_shared"), (cell_of("real", r), "dann_1")], "r", diff) for r in RUNGS}
    mech = d["state"] - d["district"]
    lo, hi = numpy.quantile(mech[1:], [0.025, 0.975])
    res["R_mech"] = {"est": float(mech[0]), "lo": float(lo), "hi": float(hi), "level": 0.95,
                     "decision": "undecidable" if numpy.isnan([mech[0], lo, hi]).any() else
                     "supported" if hi < 0 else "falsified" if lo > 0 else "inconclusive"}
    for r in RUNGS:
        lo_r, hi_r = numpy.quantile(d[r][1:], [0.025, 0.975])
        res["R_mech"][r] = {"est": float(d[r][0]), "lo": float(lo_r), "hi": float(hi_r), "predicted": PREDICTED[r],
                            "consistent": bool(lo_r <= PREDICTED[r] <= hi_r)}
    heq = contrast("real", "dann_1", "mlp", "r", RUNGS)
    ok = not undecidable(fams_of(heq, RUNGS))
    heq["decision"] = ("supported" if ok and all(-0.02 <= heq[r]["lo"] and heq[r]["hi"] <= 0.02 for r in RUNGS)
                       else "not shown" if ok else "undecidable")
    res["R_HEQ"] = heq
    res["reported"] = {name: contrast("real", a, b, "r", RUNGS) for name, (a, b) in {
        "HB1": ("bnmix", "adabn"), "HB1T": ("bnmix@T", "adabn"), "HB2T": ("dann_shared@T", "dann_1"),
        "HB3": ("qdann", "mlp_q"), "shared_minus_perm": ("dann_shared", "dann_shared_perm")}.items()}
    res["reported"]["arm_minus_mlp"] = {a: contrast("real", a, "mlp", "r", RUNGS) for a in sorted(set(rows.arm) - {"mlp"})}
    share = rows.groupby("family").share.first()
    res["reported"]["k_vs_sqrt_share"] = {
        r: {"sqrt_share": float(numpy.sqrt(share[r])),
            **rows[rows.family == r].groupby(["arm", "fips", "year"]).k.mean().groupby("arm").mean().round(4).to_dict()}
        for r in RUNGS}
    return res


CROPS = ["maize", "soybean"]  # §Y: maize primary, soybean replication


def tests_yieldsat() -> dict:
    """§Y's locked tests: the shared-BN cost (HB2's contrast) and the tie (HEQ's) on maize,
    at the Bonferroni level over the two crops; soybean and everything else reported."""
    res = {"Y_HB2": contrast("yieldsat", "dann_shared", "dann_1", "r", CROPS),
           "Y_HEQ": contrast("yieldsat", "dann_1", "mlp", "r", CROPS)}
    m, q = res["Y_HB2"]["maize"], res["Y_HEQ"]["maize"]
    res["Y_HB2"]["decision"] = ("undecidable" if undecidable({"maize": m}) else "supported" if m["hi"] < 0
                                else "falsified" if m["lo"] > 0 else "inconclusive")
    res["Y_HEQ"]["decision"] = ("undecidable" if undecidable({"maize": q}) else
                                "supported" if -0.02 <= q["lo"] and q["hi"] <= 0.02 else "not shown")
    res["reported"] = {name: contrast("yieldsat", a, b, "r", CROPS) for name, (a, b) in {
        "HB1": ("bnmix", "adabn"), "HB1T": ("bnmix@T", "adabn"), "HB2T": ("dann_shared@T", "dann_1"),
        "HB3": ("qdann", "mlp_q"), "shared_minus_perm": ("dann_shared", "dann_shared_perm")}.items()}
    res["reported"]["arm_minus_mlp"] = {a: contrast("yieldsat", a, "mlp", "r", CROPS) for a in sorted(set(rows.arm) - {"mlp"})}
    share = rows.groupby("family").share.first()
    res["reported"]["k_vs_sqrt_share"] = {
        c: {"sqrt_share": float(numpy.sqrt(share[c])),
            **rows[rows.family == c].groupby(["arm", "fips", "year"]).k.mean().groupby("arm").mean().round(4).to_dict()}
        for c in CROPS}
    return res


run_tests = {"b": tests, "real": tests_real, "yieldsat": tests_yieldsat}[MODE]
out = {"mode": MODE, "exclusions": excl, "provenance": sorted(map(str, prov)), "cpus": cpus,
       "n_units": C, "n_years": Y, "n_seeds": S}
out |= run_tests()
if excl["collapsed"]:  # P1 §7 sensitivity: the same tests without collapsed fits
    rows_all, rows = rows, drop(rows, fits.collapsed.fillna(False).astype(bool))
    out["sensitivity_no_collapsed"] = run_tests()
    rows = rows_all

# ---- reported, no rule ---------------------------------------------------------------
per_arm = rows.groupby(["set", "family", "arm", "fips", "year"])[["r", "k", "within_r2", "bias", "raw_rmse"]].mean()
out["per_arm"] = {s: g.groupby(level=["family", "arm"]).mean().round(4).reset_index().to_dict("records")
                  for s, g in per_arm.groupby(level="set")}
cols = [c for c in ["domain_probe_accuracy", "discriminator_accuracy", "train_label_mean", "n_train_rows"] if c in fits]
acc = fits.groupby(["set", "arm"])[cols].mean().round(3)
out["fit_diagnostics"] = {f"{s}/{a}": v for (s, a), v in acc.where(acc.notna(), None).to_dict("index").items()}

(GRID.parent / f"grid_{MODE}_analysis.json").write_text(json.dumps(out, indent=1, default=float))
short = lambda r, fams: {f: tuple(round(r[f][k], 3) for k in ("est", "lo", "hi")) for f in fams}  # noqa: E731
if MODE == "yieldsat":
    for h in ["Y_HB2", "Y_HEQ"]:
        print(h, out[h]["decision"], short(out[h], CROPS))
    print("pixel - mlp (ceiling):", short(out["reported"]["arm_minus_mlp"]["pixel"], CROPS))
    print("exclusions:", excl, "provenance:", out["provenance"], "cpus:", cpus)
    raise SystemExit(0)
if MODE == "real":
    m = out["R_mech"]
    print("R_mech", m["decision"], (round(m["est"], 3), round(m["lo"], 3), round(m["hi"], 3)),
          {r: (round(m[r]["est"], 3), m[r]["predicted"], m[r]["consistent"]) for r in RUNGS})
    print("R_HEQ", out["R_HEQ"]["decision"], short(out["R_HEQ"], RUNGS))
    print("exclusions:", excl, "provenance:", out["provenance"], "cpus:", cpus)
    raise SystemExit(0)
for h in ["HB2", "HB2T", "HB1", "HB1T", "HB3", "HEQ"]:
    print(h, out[h]["decision"], short(out[h], CORE))
for g in ["G_dann_1", "G_dann_shared", "G_qdann"]:
    print(g, out[g]["role"], "level", out[g]["level"]["decision"], short(out[g]["level"], CTRL),
          "pattern", out[g]["pattern"]["decision"], short(out[g]["pattern"], CTRL))
print("HB2 reading:", out["HB2"]["gate_reading"])
print("exclusions:", excl, "provenance:", out["provenance"], "cpus:", cpus)

"""The B confirmation on real labels, one scale up (research/b_confirmation_prereg.md §R):
groups of counties play counties, counties play pixels. Two rungs: crop-reporting districts
(between share about 0.82) and states (about 0.62), so the shared-BN cost's dependence on the
share (§R's mechanism test) is checked on real labels.

Source rows are group-years (area-weighted means of their counties' features, label the
area-weighted mean of their counties' NASS yields). The target is every county row,
unlabeled. Scores are within held-out district-years, against NASS county yields: the real-truth
version of `semisynth`'s within-county pattern. `semisynth.run` fits and scores every arm, so the
arms, recipe and statistics are the B grid's own.

  uv run python -m qdann.realdistrict --task i --out data/semisynth/grid_real

The scale differs from pixels (median 6 counties per district-year, 41 per state-year; county
rows are themselves means), so this supports the pixel-scale results rather than proving them.
"""
import argparse
import hashlib
import json
import pathlib

import numpy
import pandas

from qdann import semisynth, weather

SOURCE = pathlib.Path("data/source_mpc_maize_us_2008_2023_l7_2021.parquet")
AREA = pathlib.Path("data/us/maize/nass_maize_2008_2023.parquet")
TOTALS = pathlib.Path("data/us/maize/totals")
LABEL = weather.LABEL_COLUMN
BLOCKS = [semisynth.B_SEEDS[:5], semisynth.B_SEEDS[5:]]
RUNGS = ("district", "state")


def load(rung: str = "district") -> tuple[semisynth.Pixels, dict]:
    """Counties as `semisynth.Pixels` (keys = group-years, `fips` holding the group) and the
    run's data dict."""
    table = weather.read(SOURCE)
    area = pandas.read_parquet(AREA)[["fips", "year", "area_ha"]]
    asd = (pandas.concat([pandas.read_parquet(f) for f in sorted(TOTALS.glob("nass_totals_maize_*.parquet"))])
           .dropna(subset=["fips"])[["fips", "asd"]].drop_duplicates())
    assert not asd.fips.duplicated().any(), "a county in two districts"
    n = len(table)
    t = table.merge(area, on=["fips", "year"]).merge(asd, on="fips")
    assert len(t) == n, f"{n - len(t)} county-years lost an area or district"
    t = t.dropna(subset=[*semisynth.FEATURES, LABEL, "area_ha"])
    t["unit"] = t.asd if rung == "district" else t.fips.str[:2]
    t = t[t.groupby(["unit", "year"]).fips.transform("size") >= 2]  # a pattern needs two counties
    keys = (t[["unit", "year"]].drop_duplicates().sort_values(["unit", "year"]).reset_index(drop=True)
            .rename(columns={"unit": "fips"}))  # `semisynth` folds and bootstraps on keys.fips
    t = (t.merge(keys.reset_index(names="group"), left_on=["unit", "year"], right_on=["fips", "year"],
                 suffixes=("", "_unit"))
         .sort_values(["group", "fips"], kind="stable").reset_index(drop=True))
    group, w = t.group.to_numpy(), t.area_ha.to_numpy(float)
    x = t[semisynth.FEATURES].to_numpy(numpy.float32)
    y = t[LABEL].to_numpy(float)
    wsum = numpy.bincount(group, w)
    district_x = numpy.stack([numpy.bincount(group, w * x[:, j]) for j in range(x.shape[1])], 1) / wsum[:, None]
    label = numpy.bincount(group, w * y) / wsum
    years = keys.year.to_numpy()
    shares = [label[years == yr].var() / y[years[group] == yr].var() for yr in numpy.unique(years)]
    px = semisynth.Pixels(z=x, group=group, keys=keys, offset=None, coef=None, intercept=0.0,
                          centre=None, sigma_w=None, mean=None, std=None)
    data = {"seen": x, "y": y, "county": district_x.astype(numpy.float32), "label": label,
            "share": float(numpy.median(shares)), "county_fips": t.fips.to_numpy()}
    return px, data


def n_tasks() -> int:
    return len(RUNGS) * semisynth.N_FOLDS * len(BLOCKS)


def task_spec(i: int) -> tuple[str, int, tuple]:
    """Task i -> (rung, fold, seeds), seed block fastest."""
    r, rest = divmod(i, semisynth.N_FOLDS * len(BLOCKS))
    fold, b = divmod(rest, len(BLOCKS))
    return RUNGS[r], fold, tuple(BLOCKS[b])


def task(i: int, out: pathlib.Path) -> None:
    """Task i of `task_spec`: every B arm, rescored arms included."""
    rung, fold, seeds = task_spec(i)
    stem = out / f"task_{i:04d}"
    if stem.with_suffix(".json").exists():
        done = json.loads(stem.with_suffix(".json").read_text())
        if (done.get("grid"), done["cell"]["family"], done["fold"], done["seeds"]) != ("real", rung, fold, list(seeds)):
            raise SystemExit(f"{stem}.json is another grid's task: wrong --out?")
        print(f"task {i} done, skipping", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    px, data = load(rung)
    cell = {"set": "real", "family": rung, "level": 0.0, "shrink": 1.0, "eta": 0.0, "regime": "real"}
    all_rows, all_fits = [], []
    for seed in seeds:
        rows, fits = semisynth.run(px, data, fold, seed, semisynth.B_ARMS, semisynth.B_FOLD_SEED, semisynth.B_RESCORE)
        tags = cell | {"share": data["share"]}
        all_rows.append(rows.assign(**tags))
        all_fits += [f | tags for f in fits]
        print(f"task {i} seed {seed}: " + str([(f["arm"], f["seconds"]) for f in fits]), flush=True)
    pandas.concat(all_rows).to_parquet(stem.with_suffix(".parquet"))
    prov = semisynth.provenance()
    prov["inputs"] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                      for f in [SOURCE, AREA, *sorted(TOTALS.glob("nass_totals_maize_*.parquet"))]}
    stem.with_suffix(".json").write_text(json.dumps(  # written last: the done marker
        {"task": i, "grid": "real", "cell": cell, "fold": fold, "seeds": list(seeds), "provenance": prov,
         "fits": all_fits}, indent=1, default=str))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--n-tasks", action="store_true")
    args = parser.parse_args()
    if args.n_tasks:
        print(n_tasks())
    elif args.task is not None:
        task(args.task, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""US run prep, one crop: a CONUS model trained on 2008-2023, then 30 m anchored yields at every
county 2014-2023 (jdLUC's YIELD_YEARS) with it. Laptop steps; Sherlock jobs in between.
docs/reproduce.md, Part 3, has the order.

  uv run python -m qdann.us --crop maize          # 1. NASS, weather, reads.txt, counties.txt
      -> sherlock/read.sbatch on data/us/<crop>/reads.txt, copy the reads back
  uv run python -m qdann.us --crop maize --join   # 2. the CONUS source table
      -> uv run python -m qdann.tune --crop maize --source <table> --name us_2008_2023_l7_2021
  uv run python -m qdann.us --crop maize --score-small data/models/qdann_maize_us_2008_2023_l7_2021.pt
      -> sherlock/predict_us.sbatch on data/us/<crop>/counties.txt, then its anchor step

1 pulls NASS once per state, county and state level: the training labels and the anchoring
totals come from the same county pull, and the state pull anchors counties in no county or
pooled unit (#35). The files are `predict`'s caches, copied as they are to Sherlock. Weather (Earth
Engine gridMET county means, as every source table so far) and reads.txt cover only the states
no existing table holds: for maize, Iowa and KS/MO/SD are joined from their tables if those are
on disk (a fresh clone has none, so it reads every state). Every
per-state file is reused if present, so an interrupted run resumes. counties.txt lists every
TIGER county of every state NASS publishes the crop in, 2014-2023, at any level: `predict` needs each of a
state's counties before it anchors, and one without the crop that year costs only a json.
A county with a huge box (BIG_PX) is listed once per year in both lists, so no task outruns
its time limit.
--join refuses an existing table. It holds county-years under 1,000 acres harvested out of
training (#36) in small_mpc_*.parquet; after tune, `--score-small <model>` scores them
against the state yield.
"""

import argparse
import json
import pathlib

import ee
import numpy
import pandas

from qdann import env, export, gee, mpc, nass, predict, train, weather

YEARS = export.DISTRICT_YEARS  # 2008-2023: the anchoring totals' range too
PREDICT_YEARS = range(2014, 2024)
CONUS = tuple(s for s in sorted(train.STATE_NAMES) if s not in ("02", "15"))
# tables already built from the same reader (MPC, Landsat 7 out after 2021), by crop
EXISTING = {
    "maize": (
        weather.DATA_DIR / "source_mpc_maize_2008_2023_l7_2021.parquet",  # Iowa, shipped
        weather.DATA_DIR / "source_mpc_maize_ksmosd_2008_2023_l7_2021.parquet",  # Stage 2
    ),
}
READS = weather.DATA_DIR / "mpc_l7_2021"
# a county box over this many pixels on its UTM grid (Iowa's largest is 3.3 M) gets one task
# per year in both lists. Iowa v1 reads took ~0.9 s per million box pixels per date (and
# memory ~0.07 GB per million), so a 10- or 16-year task on an 80 M-pixel western box would
# pass the time limit before mpc.shrink trims the box to its crop
BIG_PX = 20e6
# a county-year under 1,000 acres harvested is held out of training and scored apart (#36):
# NASS's small-area estimates are noisy, and where the crop is scarce a larger share of its
# CDL pixels are misclassified. They stand in for the withheld counties (plan, Stage 2)
MIN_AREA_HA = 1000 * nass.HA_PER_ACRE


def big(polygon) -> bool:
    on = mpc.grid(polygon)
    return on.width * on.height > BIG_PX


def paths(crop: str) -> dict[str, pathlib.Path]:
    here = weather.DATA_DIR / "us" / crop
    return {
        "here": here,
        "labels": here / f"nass_{crop}_2008_2023.parquet",
        "reads": here / "reads.txt",
        "counties": here / "counties.txt",
        "states": here / "states.txt",
        "out": weather.DATA_DIR / f"source_mpc_{crop}_us_2008_2023_l7_2021.parquet",
        "small": weather.DATA_DIR / f"small_mpc_{crop}_us_2008_2023_l7_2021.parquet",
        "score": here / "small_scores.json",
    }


def existing(crop: str) -> list[pathlib.Path]:
    """The EXISTING tables on disk: none in a fresh clone, which then reads every state."""
    return [p for p in EXISTING.get(crop, ()) if p.exists()]


def existing_states(crop: str) -> set[str]:
    return {f[:2] for p in existing(crop) for f in weather.read(p)["fips"]}


def ranges(years: list[int]) -> list[str]:
    """Sorted years as runs, gee.year_range's format: [2008, 2009, 2011] -> 2008-2009 2011-2011."""
    runs = []
    for year in years:
        if runs and year == runs[-1][1] + 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])
    return [f"{a}-{b}" for a, b in runs]


def pull_nass(crop: str) -> tuple[pandas.DataFrame, list[str]]:
    """Labels for every state, and the states with a county, pooled or state-level row in
    PREDICT_YEARS (the state row anchors counties in no unit, #35). The files are
    `predict`'s own caches, named as the anchor step looks for them."""
    labels, published = [], []
    totals = paths(crop)["here"] / "totals"
    totals.mkdir(parents=True, exist_ok=True)
    for state in CONUS:
        stats = predict.nass_totals(totals, crop, state)
        states = predict.nass_state_totals(totals, crop, state)
        counties = stats[stats["fips"].notna()]
        labels.append(pandas.DataFrame({
            "fips": counties["fips"], "year": counties["year"],
            "yield_t_ha": counties["production_t"] / counties["area_ha"],
            "area_ha": counties["area_ha"],
        }))
        if pandas.concat([stats["year"], states["year"]]).isin(PREDICT_YEARS).any():
            published.append(state)
    return pandas.concat(labels, ignore_index=True), published


def fetch(crop: str) -> None:
    p = paths(crop)
    labels, published = pull_nass(crop)
    # nass.to_yield_t_ha's rule on the same rows, so the labels match nass.fetch's
    labels = labels.sort_values(["fips", "year"], ignore_index=True).astype(
        {"fips": str, "year": int, "yield_t_ha": float, "area_ha": float}
    )
    # a FIPS TIGER 2018 lacks (46113, Shannon SD before 2015) would fail its read task
    tiger = {f for s in set(labels["fips"].str[:2]) for f in mpc.state_counties(s)}
    stray = sorted(set(labels["fips"]) - tiger)
    assert not stray, f"labels outside TIGER 2018's counties: {stray}"
    labels.to_parquet(p["labels"], index=False)
    print(f"{p['labels'].name}: {len(labels)} county-years, {labels['fips'].nunique()} counties")
    print(f"no county-level NASS {crop} in 2014-2023: {sorted(set(CONUS) - set(published))}")

    done = existing_states(crop)
    new = labels[~labels["fips"].str[:2].isin(done)]
    ee.Initialize(project=env.get("EE_PROJECT"))
    for state in sorted(set(new["fips"].str[:2])):
        path = p["here"] / "gridmet" / f"{state}.parquet"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            weather.fetch(crop=crop, years=YEARS, state_fips=state).to_parquet(path, index=False)

    reads = {f: sorted(int(y) for y in g["year"]) for f, g in new.groupby("fips")}
    shapes = {s: mpc.state_counties(s) for s in set(labels["fips"].str[:2]) | set(published)}
    huge = {f for s, c in shapes.items() for f, poly in c.items() if big(poly)}
    p["reads"].write_text("".join(
        "".join(f"{f} {y}-{y}\n" for y in years) if f in huge else f"{f} {' '.join(ranges(years))}\n"
        for f, years in sorted(reads.items())
    ))
    # read back the way mpc --years will, so a bad list can't silently skip a label
    back = {}
    for fips, *runs in (line.split() for line in p["reads"].read_text().splitlines()):
        back.setdefault(fips, []).extend(y for r in runs for y in gee.year_range(r))
    assert back == reads, "reads.txt does not expand back to the labelled county-years"
    print(f"{p['reads']}: {len(reads)} counties, {sum(map(len, reads.values()))} county-years"
          f" (states {sorted(done)} come from {[t.name for t in existing(crop)]})")

    counties = sorted(f for s in published for f in shapes[s])
    p["counties"].write_text("".join(
        "".join(f"{f} {y}\n" for y in PREDICT_YEARS) if f in huge else f"{f}\n" for f in counties
    ))
    p["states"].write_text("".join(f"{s}\n" for s in published))
    print(f"{p['counties']}: {len(counties)} counties in {len(published)} states,"
          f" {len(counties) * len(PREDICT_YEARS)} county-years to predict;"
          f" {len(huge & set(counties))} boxes over {BIG_PX / 1e6:.0f} M pixels, one task per year")


def join(crop: str) -> None:
    p = paths(crop)
    for path in (p["out"], p["small"]):
        if path.exists():
            raise SystemExit(f"{path} exists; delete it first to rebuild")
    every = weather.read(p["labels"])
    labels = every[~every["fips"].str[:2].isin(existing_states(crop))].drop(columns="area_ha")
    # mpc.fit fits whatever is on disk, so a county whose task failed would drop out silently
    missing = [
        f"{fips}/{year}"
        for fips, year in labels[["fips", "year"]].itertuples(index=False)
        if not mpc.year_path(READS / fips[:2] / fips, crop, year).exists()
    ]
    if missing:
        raise SystemExit(f"{len(missing)} county-years missing under {READS}: {missing[:20]}")
    states = sorted(set(labels["fips"].str[:2]))
    gcvi = pandas.concat([mpc.fit(out=READS / s, crop=crop) for s in states], ignore_index=True)
    # the state dirs may hold reads of other counties; keep the labelled ones
    gcvi = gcvi.merge(labels[["fips", "year"]])
    unfit = gcvi[gcvi[list(weather.HARMONIC_COLUMNS)].isna().any(axis=1)]
    print(f"{len(unfit)} county-years under Eq. 2's rank floor (dropped)")
    grid = pandas.concat(
        [weather.read(p["here"] / "gridmet" / f"{s}.parquet") for s in states], ignore_index=True
    )
    new = weather.join(labels=labels, gcvi=gcvi.drop(unfit.index), weather=grid, crop=crop)
    lost = labels.merge(new[["fips", "year"]], how="left", indicator=True)
    lost = lost[lost["_merge"] == "left_only"]
    print(f"{len(lost)} of {len(labels)} new labels have no row")
    old = [weather.read(t) for t in existing(crop)]
    assert all(list(t.columns) == list(new.columns) for t in old), "column mismatch"
    table = pandas.concat([*old, new], ignore_index=True).sort_values(["year", "fips"], ignore_index=True)
    assert not table.duplicated(["fips", "year"]).any()
    assert table.notna().all().all(), table.columns[table.isna().any()].tolist()
    # the existing tables' labels equal today's pull (audited 2026-12-02), so one area serves all
    area = table[["fips", "year"]].merge(every[["fips", "year", "area_ha"]], how="left")["area_ha"]
    assert area.notna().all(), "a training row has no NASS area"
    small = (area < MIN_AREA_HA).to_numpy()
    table[~small].to_parquet(p["out"], index=False)
    table[small].to_parquet(p["small"], index=False)
    print(table[~small].groupby(table["fips"].str[:2]).size().to_string())
    print(f"\n{(~small).sum()} samples -> {p['out']}")
    print(f"{small.sum()} under {MIN_AREA_HA:.0f} ha, held out -> {p['small']}")


def score_small(crop: str, model_path: pathlib.Path) -> None:
    """The held-out small county-years (#36) under the model trained without them, against
    their state's NASS yield (the fallback a withheld county would otherwise get)."""
    p = paths(crop)
    model, saved = predict.load(crop, model_path)
    small = weather.read(p["small"])
    q50 = predict.apply(model, saved, small)[0]
    states = pandas.concat(
        [predict.nass_state_totals(p["here"] / "totals", crop, s) for s in sorted(set(small["fips"].str[:2]))]
    )
    state = small.assign(state=small["fips"].str[:2])[["state", "year"]].merge(states, how="left")
    state_yield = (state["production_t"] / state["area_ha"]).to_numpy()
    y = small[weather.LABEL_COLUMN].to_numpy()

    def stats(rows: numpy.ndarray) -> dict:
        err, base = q50[rows] - y[rows], state_yield[rows] - y[rows]
        ok = numpy.isfinite(base)
        return {
            "n": int(rows.sum()), "rmse": float(numpy.sqrt(numpy.mean(err**2))),
            "bias": float(err.mean()), "r": float(numpy.corrcoef(q50[rows], y[rows])[0, 1]),
            "state_yield_rmse": float(numpy.sqrt(numpy.mean(base[ok] ** 2))), "state_yield_n": int(ok.sum()),
        }

    every = numpy.ones(len(small), bool)
    out = {"model_sha256": saved["sha256"], "all": stats(every)} | {
        s: stats((small["fips"].str[:2] == s).to_numpy())
        for s in sorted(set(small["fips"].str[:2])) if (small["fips"].str[:2] == s).sum() >= 20
    }
    p["score"].write_text(json.dumps(out, indent=2))
    print(json.dumps(out["all"], indent=2), f"\n-> {p['score']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", choices=sorted(export.CROP_TO_SPAM), required=True)
    parser.add_argument("--join", action="store_true")
    parser.add_argument("--score-small", type=pathlib.Path, metavar="MODEL",
                        help="score the held-out small county-years (#36) with a tune.save file")
    args = parser.parse_args()
    if args.score_small:
        score_small(args.crop, args.score_small)
    else:
        join(args.crop) if args.join else fetch(args.crop)

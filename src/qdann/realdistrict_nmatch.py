"""§R's row-matched district rung (research/b_confirmation_prereg.md §9, amendment 1): the state
rung trains on about 6× fewer rows than the district rung, so R-mech's state-vs-district gap
could be data size, not the spread gap. Here the district rung is cut to the state rung's size:
per seed, a random draw of 546 district-years (the state rung's count) is kept, with their
counties, and everything else is as `realdistrict`. Only the arms R-mech needs are fit.

  uv run python -m qdann.realdistrict_nmatch --task i --out data/semisynth/grid_nmatch
"""
import argparse
import hashlib
import json
import pathlib

import numpy

from qdann import realdistrict, semisynth

N_KEEP = 546  # state-years in realdistrict.load("state")
ARMS = ["mlp", "dann_1", "dann_shared"]


def subsample(px: semisynth.Pixels, data: dict, seed: int) -> tuple[semisynth.Pixels, dict]:
    """N_KEEP district-years at random (seeded), their county rows, groups renumbered."""
    keep = numpy.sort(numpy.random.default_rng([seed, 546]).choice(len(px.keys), N_KEEP, replace=False))
    new = numpy.full(len(px.keys), -1)
    new[keep] = numpy.arange(N_KEEP)
    rows = new[px.group] >= 0
    sub = semisynth.Pixels(z=px.z[rows], group=new[px.group][rows], keys=px.keys.iloc[keep].reset_index(drop=True),
                           offset=None, coef=None, intercept=0.0, centre=None, sigma_w=None, mean=None, std=None)
    out = {"seen": data["seen"][rows], "y": data["y"][rows], "county": data["county"][keep],
           "label": data["label"][keep], "share": data["share"], "county_fips": data["county_fips"][rows]}
    return sub, out


def n_tasks() -> int:
    return semisynth.N_FOLDS * len(realdistrict.BLOCKS)


def task(i: int, out: pathlib.Path) -> None:
    fold, b = divmod(i, len(realdistrict.BLOCKS))
    seeds = realdistrict.BLOCKS[b]
    stem = out / f"task_{i:04d}"
    if stem.with_suffix(".json").exists():
        print(f"task {i} done, skipping", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    px_all, data_all = realdistrict.load("district")
    cell = {"set": "nmatch", "family": "district_n", "level": 0.0, "shrink": 1.0, "eta": 0.0, "regime": "real"}
    all_rows, all_fits = [], []
    for seed in seeds:
        px, data = subsample(px_all, data_all, seed)
        rows, fits = semisynth.run(px, data, fold, seed, ARMS, semisynth.B_FOLD_SEED)
        all_rows.append(rows.assign(**cell, share=data["share"]))
        all_fits += [f | cell for f in fits]
        print(f"task {i} seed {seed}: " + str([(f["arm"], f["seconds"], f.get("n_train_rows")) for f in fits]), flush=True)
    import pandas
    pandas.concat(all_rows).to_parquet(stem.with_suffix(".parquet"))
    prov = semisynth.provenance()
    prov["nmatch_sha256"] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    stem.with_suffix(".json").write_text(json.dumps(
        {"task": i, "grid": "nmatch", "cell": cell, "fold": fold, "seeds": list(seeds), "provenance": prov,
         "fits": all_fits}, indent=1, default=str))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    task(args.task, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

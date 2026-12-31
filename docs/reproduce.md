# Reproduce the results

This guide tells how to run the pipeline on your computer. It has three parts. Most users need
only Parts 1 and 2. To use the finished maps, you need none of them: download the maps from the
[v1.1.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.1.0).

| Part | What it does | Main output |
|---|---|---|
| [1. Install and test](#part-1-install-and-test) | Installs the packages and runs the tests | None. The tests pass. |
| [2. Map one county](#part-2-map-one-county) | Downloads the released model and maps one county in one year | A 30 m yield map |
| [3. Build the US maps again](#part-3-build-the-us-maps-again) | Builds the training table, trains the model, and maps one state or all 41, 2014–2023 | The model and the 30 m maps, scaled to NASS |

The steps are the same for each state, county and year. You set these as variables at the start
of a part. The examples use maize, the only crop with a released model.

All commands start in the root folder of the repository. `data/` is not in git. The commands
make it.

## What you need

| Item | Why | Parts |
|---|---|---|
| Linux or macOS, with `uv` | `uv` installs Python 3.14 and the locked packages. | All |
| A NASS Quick Stats API key | For the labels and the NASS totals. Get it free from NASS. | 2, 3 |
| Internet access to Microsoft Planetary Computer (MPC) | For Landsat and CDL. No account is necessary. | 2, 3 |
| A Google Cloud project with Earth Engine | For the county weather only. | 3A |
| A SLURM cluster | The full US run is too large for one computer. The jobs in `sherlock/` are for Stanford's Sherlock. | 3A, 3C |

## Part 1: Install and test

1. Install the packages:

   ```bash
   uv sync
   ```

2. Copy `.env.example` to `.env`.
3. In `.env`, write your NASS key and your Earth Engine project.
4. Run the tests. They take about 70 s:

   ```bash
   uv run pytest -q
   ```

**Output:** none. All tests must pass.

## Part 2: Map one county

1. Choose a county and a year. `COUNTY` is the five-digit FIPS code. Use a county in one of the 41
   states of the release, and a year from 2008 to 2023. This example is New Castle County,
   Delaware:

   ```bash
   COUNTY=10003
   YEAR=2018
   STATE=${COUNTY:0:2}
   MODEL=data/models/qdann_maize_us_2008_2023_l7_2021.pt
   ```

2. Download the model and check it:

   ```bash
   URL=https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/download/v1.1.0
   mkdir -p data/models
   curl -L -o "$MODEL" "$URL/$(basename "$MODEL")"
   curl -L -o data/models/SHA256SUMS "$URL/SHA256SUMS"
   (cd data/models && grep "$(basename "$MODEL")" SHA256SUMS | sha256sum -c)
   ```

   On macOS, use `shasum -a 256 -c` in place of `sha256sum -c`. The check must print `OK`.
   The model file is a pickle, so do not load it if the check fails.

3. Get the NASS labels of the state. `predict` compares its result with them:

   ```bash
   uv run python -m qdann.nass --crop maize --state "$STATE" --years 2008-2023 \
       --out "data/nass_maize_$STATE.parquet"
   ```

4. Make the map:

   ```bash
   uv run python -m qdann.predict --crop maize --model "$MODEL" \
       --labels "data/nass_maize_$STATE.parquet" \
       --year "$YEAR" --county "$COUNTY" --no-frames --out "data/predict/$STATE"
   ```

   The first run for a year downloads the gridMET files of that year (about 700 MB). It then reads
   Landsat from MPC. That read took 6 minutes for this example. A large county takes longer.

**Outputs**, in `data/predict/<state>/<county>/`:

| File | Contents |
|---|---|
| `qdann_maize_<year>.tif` | **The map.** 30 m, with the bands q50, lo and hi in t/ha. NaN off the maize pixels and on pixels with fewer than 15 clear dates. |
| `predict_maize_<year>.json` | The county mean of the prediction against NASS, the predicted share, and the model sha256 |
| `features_maize_<year>.npz` | The 27 features of each pixel, so other weights can run without a new read |

This map is **not** scaled to NASS. The released maps are scaled, and they are an average of ten
years. To scale a map, you need all the counties of its state (Part 3C).

## Part 3: Build the US maps again

| Stage | What it does | Output |
|---|---|---|
| [3A. Build the training table](#part-3a-build-the-training-table) | Reads NASS, weather and Landsat for each county-year | `data/source_mpc_maize_us_2008_2023_l7_2021.parquet` |
| [3B. Train the model](#part-3b-train-the-model) | Tunes, scores and trains the 3-seed model | `data/models/qdann_maize_us_2008_2023_l7_2021.pt` |
| [3C. Make the maps](#part-3c-make-the-maps) | Predicts each county-year, scales to NASS and averages the years | One 30 m map for each county |

You can start at any stage: the training table and the model are both on the release.

> [!CAUTION]
> Part 3 writes to fixed paths in `data/`. In a copy of the repository that already has data, it
> can replace files. Use a new clone.

### Part 3A: Build the training table

**Shortcut:** to train on the exact inputs of the released model, skip this stage. Download
`source_mpc_maize_us_2008_2023_l7_2021.parquet` from the
[v1.1.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.1.0) into
`data/`, and check it against `SHA256SUMS` as in Part 2, step 2. Then go to Part 3B.

<details>
<summary><b>Show the preprocessing steps</b></summary>

&nbsp;

1. Authenticate Earth Engine one time:

   ```bash
   uv run earthengine authenticate
   ```

2. Get the NASS labels and totals and the county weather, and make the lists of counties to read:

   ```bash
   uv run python -m qdann.us --crop maize
   ```

3. Read the Landsat county series for each line of `data/us/maize/reads.txt`. Do this on a cluster
   with `sherlock/read.sbatch`: the header of the job gives the commands. Then copy the results
   into `data/mpc_l7_2021/<state>/<county>/`.

   One line of the list, on your own computer, is:

   ```bash
   uv run python -m qdann.mpc --crop maize --years 2008-2023 --county "$COUNTY" \
       --landsat7-last 2021 --out "data/mpc_l7_2021/${COUNTY:0:2}/$COUNTY"
   ```

   A read skips each year that is already on disk. If a read stops, start it again.

4. Fit Eq. 2 to the series, and join the labels, the harmonics and the weather:

   ```bash
   uv run python -m qdann.us --crop maize --join
   ```

   The command stops if a county-year is missing. Do not change the name of the table: `predict`
   uses `mpc` and `_l7_2021` in the name to find the reader and the last Landsat 7 year. The
   released table has 23,138 rows.

**Outputs:**

| File | Contents | Step |
|---|---|---|
| `data/us/maize/nass_maize_2008_2023.parquet` | NASS county yields | 2 |
| `data/us/maize/totals/` | NASS county and state totals, for the scaling in Part 3C | 2 |
| `data/us/maize/gridmet/<state>.parquet` | County weather: `pr`, `srad`, `tmmn`, `tmmx`, `vpd` for May–August | 2 |
| `data/us/maize/reads.txt`, `counties.txt`, `states.txt` | The county-years to read, the counties to map, and their states | 2 |
| `data/mpc_l7_2021/<state>/<county>/` | The Landsat green and NIR series of each county-year | 3 |
| `data/source_mpc_maize_us_2008_2023_l7_2021.parquet` | **The training table**: labels, harmonics and weather | 4 |
| `data/small_mpc_maize_us_2008_2023_l7_2021.parquet` | County-years with less than 1,000 acres of maize, kept out of the training | 4 |

</details>

### Part 3B: Train the model

```bash
uv run python -m qdann.tune --crop maize --name us_2008_2023_l7_2021 \
    --source data/source_mpc_maize_us_2008_2023_l7_2021.parquet
```

This step does many training runs. On a cluster, use `sherlock/tune.sbatch`, which asks for 32 CPUs
and 16 hours. A stopped run can continue: each finished run is in `data/tune_maize.jsonl`. If the
model file exists, `tune` stops. Use a different `--name` to keep both.

**Outputs:**

| File | Contents |
|---|---|
| `data/tune_maize.jsonl` | One line for each finished training run, for resume |
| `data/tune_maize_us_2008_2023_l7_2021.json` | The chosen settings and the scores on the held-out folds |
| `data/models/qdann_maize_us_2008_2023_l7_2021.pt` | **The 3-seed model** |
| `data/models/qdann_maize_us_2008_2023_l7_2021.json` | The model's provenance: git commit, seeds, settings, input sha256 |

### Part 3C: Make the maps

The scaling to NASS works on one state at a time and needs all its counties.

**One state, on your own computer.** Start with a small state. A large one can take days.

1. Set the variables as in Part 2, step 1, and get the labels as in Part 2, step 3. Then predict
   each county and year:

   ```bash
   for y in $(seq 2014 2023); do
       uv run python -m qdann.predict --crop maize --model "$MODEL" \
           --labels "data/nass_maize_$STATE.parquet" --year "$y" --no-frames \
           --out "data/predict/$STATE" \
           --county $(uv run python -c "from qdann import mpc; print(*sorted(mpc.state_counties('$STATE')))")
   done
   ```

   A county-year with a json is done, and a new run skips it.

2. Scale each year to NASS:

   ```bash
   for y in $(seq 2014 2023); do
       uv run python -m qdann.predict --crop maize --model "$MODEL" --year "$y" \
           --anchored-30m --out "data/predict/$STATE"
   done
   ```

   This stops if a county is missing or comes from a different model.

3. Average the years:

   ```bash
   uv run python -m qdann.predict --crop maize --year 2023 --decade 2014 --out "data/predict/$STATE"
   ```

**All 41 states, on a cluster.** Use `sherlock/predict_us.sbatch`. Its header gives the commands for
the three steps.

**Outputs**, in `<out>/<county>/`:

| File | Contents | Step |
|---|---|---|
| `qdann_maize_<year>.tif`, `predict_maize_<year>.json`, `features_maize_<year>.npz` | The same files as in Part 2 | 1 |
| `qdann-anchored_maize_<year>.tif` | 30 m map scaled to NASS: yield in t/ha, and a flag for own prediction or county fill | 2 |
| `qdann-decade_maize_2014_2023.tif` | **The released map**: average yield, quality flag and year counts. The README describes the bands. | 3 |

`<out>/anchor_maize_<year>.json` gives the scaling factor of each county.

### Set up Sherlock

Sherlock's glibc (2.17) is older than the torch, pyproj and rasterio wheels need. Thus the
environment is built and run inside a container. Do this one time, from the root folder of the
repository:

```bash
apptainer pull py.sif docker://ghcr.io/astral-sh/uv:python3.14-bookworm
apptainer exec py.sif uv sync --frozen
apptainer exec py.sif uv run --no-sync python -c "from qdann import mpc; mpc.state_counties('19')"  # caches the US county shapes
```

Then submit the jobs from the root folder. The header of each job lists its inputs and setup.
Outputs go to `$SCRATCH`, which is purged after 90 days, so copy the results somewhere durable.

## Differences from the released maps

- **NASS revisions.** NASS can change its values. The training table on the release has the values
  that we used.
- **Small numeric differences.** `train.fit` sets the seeds and uses one thread. Results on a
  different type of CPU can still differ by a small amount.

To compare your model with the released model, compare the predictions or the scores. Do not compare
the weights.

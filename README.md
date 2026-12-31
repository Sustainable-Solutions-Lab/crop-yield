# Subfield crop yield mapping using Quantile-Loss Domain Adversarial Neural Networks

Crop yield at every 30 m crop pixel, learned from county-level yields only. A model is trained
on USDA NASS county-year yields with Landsat and gridMET features, then applied to individual
CDL crop pixels.

The method builds on QDANN (Quantile-loss Domain Adversarial Neural Network) from:

> Ma, Y., Liang, S.-Z., Myers, D.B., Swatantran, A., Lobell, D.B. (2024).
> Subfield-level crop yield mapping without ground truth data: A scale transfer framework.
> *Remote Sensing of Environment* **315**, 114427. https://doi.org/10.1016/j.rse.2024.114427

Reimplemented from the paper alone (no code was released); not affiliated with the authors.
The `qdann` package implements the full model, but the shipped model departs from it (see Status).

Training uses only public-domain data (NASS, Landsat, gridMET, CDL). Ma et al.'s maps
(CC-BY-NC-SA 4.0) are used only for evaluation, so the outputs carry no non-commercial restriction.

<p align="center">
  <img src="docs/us_maize_2014_2023.png" width="560" alt="Predicted maize yield across the US, 2014–2023 average, scaled to NASS">
</p>

## Status

Two maize products are built:

| | US maize | Iowa maize v1 |
|---|---|---|
| Contents | Average yield at each 30 m CDL maize pixel, scaled to NASS, with a quality flag | The model, its training table, and county yields. Annual 5′ grids of production and harvested area were also built, but are not in the release |
| Area | 41 states, 3,023 counties | 99 counties |
| Years | 2014–2023, one average map | 2008–2023 |
| Release | [v1.1.0](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.1.0) | [v1.0.0](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0) |

### Both products

- **Domain adaptation is off.** The shipped models are QDANN's quantile yield predictor
  alone, without the domain-adversarial branch or the VAE filter. In our Iowa tests, our
  implementation of domain adaptation did not improve the within-county pattern and lost
  accuracy on unseen years. It stays in the code, behind switches, for later tests.
- **Not yet**: crops other than maize.

### US maize

- **Model**: a 3-seed ensemble trained on 23,138 county-years from 41 states, 2008–2023, with the
  same features as the Iowa model.
- **County level**: before scaling, R² = 0.84 against NASS for counties held out of training, and
  0.67 for years held out. The maps are then scaled so that each county's mean yield equals NASS
  each year. Where NASS publishes no county yield, a group of counties or the whole state is
  matched instead.
- **Within-county pattern**: this comes from the model alone and has not been checked against field
  data or another map. The check below is for the Iowa model.
- **Known limits**: irrigation is not a model input, so irrigated and dry fields may not be
  separated well. A few scaled pixels are implausibly high (up to 28.7 t/ha in a single year).
  Within-county uncertainty is not quantified.
- **Not covered**: CT, ME, MA, NV, NH, RI and VT, where NASS gives no maize grain total.

### Iowa maize v1

- **Model**: a 3-seed ensemble trained on 99 Iowa counties, 2008–2023 (Landsat harmonics via
  Microsoft Planetary Computer, plus gridMET weather). The weights are on the
  [v1.0.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0).
- **Within-county pattern**: r = 0.82 against Ma et al.'s published 30 m map (10 counties,
  2016 and 2018, county means removed). Agreement between two similar models, not accuracy:
  Iowa has no pixel-level truth.
- **County level**: the anchored layer sums to NASS production per county exactly.

## Data

The models and the data files are attached to the releases, not kept in git.

**US maize, [v1.1.0](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.1.0):**

| File | Contents |
|---|---|
| `us_maize_2014_2023_<state>.tar` | The 30 m maps of one state (two-digit FIPS code), one GeoTIFF per county: `<state>/<county FIPS>/qdann-decade_maize_2014_2023.tif`. |
| `us_maize_2014_2023.png` | The national map shown above, at full size. |
| `us_maize_anchor_factors.csv` | The NASS scaling factor of each county and year, and whether it comes from the county, a group of counties (`pool`) or the state. |
| `qdann_maize_us_2008_2023_l7_2021.pt`, `.json` | The US model and its provenance. |
| `source_mpc_maize_us_2008_2023_l7_2021.parquet` | The training table: NASS county yields and features. |
| `SHA256SUMS` | Checksums. Check with `sha256sum -c SHA256SUMS`. |

Each GeoTIFF has four bands:

| Band | Contents |
|---|---|
| 1 `yield_mean` | Yield in t/ha, averaged over the years the pixel grew maize |
| 2 `flag` | 0: good. 1: field edge, or fewer than 3 years with the pixel's own prediction. 2: no prediction of its own, so it holds the county value |
| 3 `years_crop` | Years the pixel grew maize |
| 4 `years_own` | Years with the pixel's own prediction |

**Iowa maize, [v1.0.0](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0):**

| File | Contents |
|---|---|
| `qdann_maize.pt` | The shipped model. Put it at `data/models/qdann_maize.pt`. |
| `qdann_maize.json` | The model's provenance: training commit, seeds, settings, input sha256. |
| `source_mpc_maize_2008_2023_l7_2021.parquet` | The training table: NASS county yields and features, 1,526 county-years. |
| `qdann_yields_maize_v1.parquet` | County yields in jdLUC format. Use NASS where NASS has a value. |
| `SHA256SUMS` | Checksums. Check with `sha256sum -c SHA256SUMS`. |

[`docs/reproduce.md`](docs/reproduce.md) shows how to download the Iowa model and make a map.

## Documentation

- [`docs/model.md`](docs/model.md): the data, the pipeline, how the model works, the outputs, and the next steps.
- [`docs/departures.md`](docs/departures.md): each departure from the paper, and each assumption.
- [`docs/reproduce.md`](docs/reproduce.md): how to install, run the tests, and run the pipeline on your own computer or on Sherlock.

## Layout

| Path | Contents |
|---|---|
| `src/qdann/` | The package: labels (`nass`), features (`mpc`, `gee`, `harmonics`, `weather`, `target`), model and training (`model`, `losses`, `vae`, `train`, `tune`, `baselines`, `ablation`, `synth`), outputs (`predict`, `export`) |
| `tests/` | Shapes, gradient signs, loss asymmetry, holdout leakage, and pipeline wiring |
| `sherlock/` | SLURM jobs for Stanford's Sherlock cluster: `read.sbatch` (county-mean Landsat reads) and `predict.sbatch` (30 m maps and 5′ frames). See [`docs/reproduce.md`](docs/reproduce.md#part-3a-build-the-training-table) |
| `config.toml` | Hyperparameters, each tagged `paper_specified` / `reasonable_assumption` / `implementation_choice` |

Credentials go in `.env` (copy `.env.example`): a NASS Quick Stats key and an Earth Engine project.

## License

Code: [MIT](LICENSE). Data products (30 m maps, 5′ frames, the jdLUC table):
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both are provisional until the PI
confirms. Ma et al.'s map (CC BY-NC-SA) is used only for evaluation and is not redistributed.

# Subfield crop yield mapping using a quantile-loss neural network from county level yields

Crop yield at every 30 m crop pixel, learned from county-level yields only. A model is trained
on USDA NASS county-year yields with Landsat and gridMET features, then applied to individual
CDL crop pixels.

The method starts from QDANN (Quantile-loss Domain Adversarial Neural Network), but **the released
model does not use its domain-adversarial part**: it is the quantile-loss yield network alone. QDANN
is from:

> Ma, Y., Liang, S.-Z., Myers, D.B., Swatantran, A., Lobell, D.B. (2024).
> Subfield-level crop yield mapping without ground truth data: A scale transfer framework.
> *Remote Sensing of Environment* **315**, 114427. https://doi.org/10.1016/j.rse.2024.114427

Reimplemented from the paper alone (no code was released); not affiliated with the authors.
The `qdann` package implements the full model, with the domain-adversarial part as an option that is
switched off in the released model (see Status).

Training uses only public-domain data (NASS, Landsat, gridMET, CDL). Ma et al.'s maps
(CC-BY-NC-SA 4.0) are used only for evaluation, so the outputs carry no non-commercial restriction.
gridMET is from [Abatzoglou (2013)](https://doi.org/10.1002/joc.3413), released under CC0.

<p align="center">
  <img src="docs/us_maize_2014_2023.png" width="560" alt="Predicted maize yield across the US, 2014–2023 average, scaled to NASS">
</p>

## Status

| | US maize |
|---|---|
| Contents | Average yield at each 30 m CDL maize pixel, scaled to NASS, with a quality flag |
| Area | 41 states, 3,023 counties |
| Years | 2014–2023, one average map |
| Release | [v1.1.0](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.1.0) |

- **Model**: a 3-seed ensemble trained on 23,138 county-years from 41 states, 2008–2023 (Landsat
  harmonics via Microsoft Planetary Computer, plus gridMET weather).
- **No domain adaptation, so no domain-adversarial training.** Domain adaptation means adjusting a
  model trained on one kind of data (here, county averages) to work on another (30 m pixels).
  Domain-adversarial training is the way QDANN does it, helped by a VAE filter that selects the
  training samples. Both are off in the released model. In our tests on Iowa, our implementation did
  not improve the within-county pattern and lost accuracy on unseen years. It stays in the code,
  behind switches, for later tests.
- **County level**: before scaling, R² = 0.84 against NASS for counties held out of training, and
  0.67 for years held out. The maps are then scaled so that each county's mean yield equals NASS
  each year. Where NASS publishes no county yield, a group of counties or the whole state is
  matched instead.
- **Within-county pattern**: this comes from the model alone and has not been checked against field
  data or another map.
- **Known limits**: irrigation is not a model input, so irrigated and dry fields may not be
  separated well. A few scaled pixels are implausibly high (up to 28.7 t/ha in a single year).
  Within-county uncertainty is not quantified.
- **Not covered**: CT, ME, MA, NV, NH, RI and VT, where NASS gives no maize grain total.
- **Not yet**: crops other than maize.

## Data

The model and the data files are attached to the
[v1.1.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.1.0), not kept in git.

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

## Documentation

- [`docs/model.md`](docs/model.md): the data, the pipeline, how the model works, the outputs, and the next steps.
- [`docs/departures.md`](docs/departures.md): each departure from the paper, and each assumption.
- [`docs/reproduce.md`](docs/reproduce.md): how to install, run the tests, and run the pipeline on your own computer or on Sherlock.

## Layout

| Path | Contents |
|---|---|
| `src/qdann/` | The package: labels (`nass`), features (`mpc`, `gee`, `harmonics`, `weather`, `target`), model and training (`model`, `losses`, `vae`, `train`, `tune`, `baselines`, `ablation`, `synth`), the US run (`us`), outputs (`predict`, `export`) |
| `tests/` | Shapes, gradient signs, loss asymmetry, holdout leakage, and pipeline wiring |
| `sherlock/` | SLURM jobs for Stanford's Sherlock cluster: `read.sbatch` (county-mean Landsat reads), `tune.sbatch` (training) and `predict_us.sbatch` (30 m maps). See [`docs/reproduce.md`](docs/reproduce.md#set-up-sherlock) |
| `config.toml` | Hyperparameters, each tagged `paper_specified` / `reasonable_assumption` / `implementation_choice` |

Credentials go in `.env` (copy `.env.example`): a NASS Quick Stats key and an Earth Engine project.

## License

Code: [MIT](LICENSE). Data products (maps and tables):
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ma et al.'s map (CC BY-NC-SA) is used only for evaluation and is not redistributed.

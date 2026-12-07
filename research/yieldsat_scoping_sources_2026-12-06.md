# YieldSAT scoping: data sources for Argentina and Brazil maize (2026-12-06)

**Short answer.** Every piece exists, but there are four snags:
- MPC has no weather after 2021, so weather must come from Earth Engine (GEE) or the Copernicus Climate Data Store (CDS).
- Brazil has no first-season maize mask.
- Argentina's department-level maize labels do not split early from late sowing.
- Mato Grosso is almost always cloudy for Landsat from October to March.

## 1. YieldSAT
- **Where the facts come from:** the site https://yieldsat.github.io/, the paper https://arxiv.org/abs/2604.00940 (full text at https://arxiv.org/html/2604.00940v1), and the overview notebook in https://github.com/yieldsat/yieldsat.github.io (`notebooks/yieldsat-overview-notebook.ipynb`).
- **Field counts and years:** Argentina has 185 corn, 440 soy and 126 wheat fields, 2017–2024. Brazil has 118 corn, 293 soy and 140 wheat fields, 2017–2024. The site gives years per country only, not per crop.
- **Two releases:**
  - `original-preprocessed/<Country>/<field_id>/` holds one folder per field: `metadata-<id>.json`, `s2_images/` (Sentinel-2 L2A, all 13 bands, 10 m), `scl_masks/`, `soil/`, `dem/`, `weather/<id>.csv` and `yield_masks/` (3 GeoTIFFs, for example `mean_scaled_yield_masked_regional_statistical_outlier.tif`).
  - `preprocessed-24-ts/<Country>/merge_s2-soil-dem-weather-coords.nc` is one NetCDF per country, flattened to pixel × 24 time steps.
- **Yield:** raw combine points (lat/lon, wet yield, moisture, timestamp) are averaged onto a 10 m grid aligned with Sentinel-2 and converted to standard-moisture dry yield, in t/ha. Zeros, impossible values and points beyond ±3σ are removed. Each field has a quality label.
- **What the metadata file holds** (example from the notebook): `adm_units` (adm_1 and adm_2 names), `centroid_latitude_wgs84`/`centroid_longitude_wgs84`, `projected_crs_epsg` (a UTM zone), `crop`, `seeding_date` and `harvesting_date` (dd.mm.yyyy), `seeding_date_type` (`provided_by_farmer`, or a fixed "N days before harvest"), `yield_ground_truth`, `standard_moisture`, and both areas.
  - The sowing date is either reported by the farmer or estimated from NDVI. The harvest date comes from the combine timestamp.
- **Location:**
  - Nothing is obfuscated. The datasheet says "Each data point is georeferenced" and warns of "sensitive information about the geographic locations" (arXiv appendix B).
  - The boundaries were digitized by hand, but no polygon file appears in the notebook's listing of a field folder. The yield raster footprint stands in for the polygon.
  - Because the rasters are georeferenced on a UTM grid, overlaying them on Landsat 30 m should work. I have not checked a file's transform.
- **Weather in the release:** ERA5-Land, daily min/mean/max temperature and precipitation at the field centroid. It has no solar radiation and no humidity.
- **Access:** request through a Microsoft Form (https://forms.office.com/e/VzgL85A3x8), under a custom non-commercial license.
- **Not found:** whether Brazil's corn is first-season or safrinha (second-season maize, sown after soy), and region names (regions are numbered only, one per farmer or provider). The `harvesting_date` and `adm_1` fields will answer both.
- **Risk/blocker:** with 118 Brazilian fields, possibly mixing both seasons, and few regions, field-level scores will have large error bars. The license limits sharing.
- **Note:** `src/qdann/yieldsat.py` already reads this release, but with Sentinel-2 rather than Landsat (see item 5).

## 2. Admin-level labels
- **Brazil, IBGE PAM, SIDRA table 839:** "Área plantada, área colhida, quantidade produzida e rendimento médio de milho, 1ª e 2ª safras".
  - Annual, 2003–2025, available at municipality level (N6).
  - Variable 112 is "Rendimento médio da produção" in kg/ha.
  - Classification 81 splits 114253 (1ª safra) from 114254 (2ª safra).
  - Metadata: https://servicodados.ibge.gov.br/api/v3/agregados/839/metadados
  - Table 1612 has maize total only (category 2711), 1974–2025.
- **Brazil year convention:** PAM counts harvests made January to December of the calendar year. Maize is reported by season, assigned by the semester in which most of the harvest falls (https://biblioteca.ibge.gov.br/visualizacao/periodicos/66/pam_2025_v52_br_notas_tecnicas.pdf).
- **Argentina, MAGyP "Estimaciones agrícolas":** https://datos.magyp.gob.ar/dataset/9e1e77ba-267e-4eaa-a59f-3296e86b5f36/resource/95d066e6-8a0f-4a80-b59d-6f28f88eacd5/download/estimaciones-agricolas-2026-03.csv (CC BY 4.0).
  - I checked the file directly. Columns: `cultivo, anio, campania, provincia, provincia_id, departamento, departamento_id, superficie_sembrada_ha, superficie_cosechada_ha, produccion_tm, rendimiento_kgxha`.
  - `maíz` runs from 1969/1970 to 2024/2025, with 325 departments since 2008.
  - There is no early/late split for maize (soy does have `soja 1ra` and `soja 2da`).
  - A maize-only file also exists at https://datos.magyp.gob.ar/dataset/maiz-siembra-cosecha-rendimiento-produccion. That page says the last two campaigns are provisional.
- **Argentina year convention:** `anio` is the first year of the campaign (`anio=2022` is `campania=2022/2023`). Harvest falls in anio+1, from February (early maize) to August (late maize).
- **Risk/blocker:** Argentine labels mix early and late maize, whose seasons are about 3 months apart. Divide yields by 1000 to get t/ha.

## 3. Crop masks
- **Brazil, MapBiomas Collection 11 first-crop agricultural use** (https://brasil.mapbiomas.org/iniciativas-e-produtos/cobertura-e-uso-da-terra/agricultura/uso-agricola/):
  - 30 m, 1985–2025.
  - Classes: 39 soy, 41 other temporary crops, 20 sugar cane, 40 rice, 62 cotton. There is no maize class.
  - GEE asset: `projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_coverage_v3`.
  - Platform downloads are "temporarily suspended".
- **Brazil, MapBiomas second-crop product (beta)** (https://brasil.mapbiomas.org/iniciativas-e-produtos/cobertura-e-uso-da-terra/agricultura/uso-agricola-2a-safra/):
  - Classes: 1 second-crop maize, 62 cotton, 41 other.
  - 2000–2025, covering MT, MS, GO, PR, SP, MG, BA, MA, PI and TO.
  - Built from Landsat images, mainly February to May.
  - GEE asset: `projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_agriculture_second_crop_v1`.
  - No accuracy figures are published.
- **Argentina, MapBiomas** (https://argentina.mapbiomas.org/iniciativas-y-productos/agricultura/): soy only (1 = first-crop soy, 2 = second-crop soy), 30 m, 2000–2025. Maize appears only as a false positive that gets filtered out.
- **Argentina, INTA Mapa Nacional de Cultivos** (MNC):
  - Summer map class 10 is "Maíz", separate from 11 "Soja", which does not split first from second crop.
  - 30 m GeoTIFF, built from Landsat and Sentinel-2.
  - Campaigns 2018/19 through 2024/25. Overall accuracy averages 0.91.
  - The 2023/24 release (CC BY 4.0) is at https://zenodo.org/records/13984185 and its report at https://repositorio.inta.gob.ar/xmlui/handle/20.500.12123/20042. The 2024/25 release is at https://zenodo.org/records/17652712.
  - Early vs late maize is not a class, but the report shows a start-of-season map for maize.
- **Risk/blocker:**
  - Brazil's first-season maize sits inside class 41 with other crops, so it has no clean mask.
  - Nothing exists at 10 m.
  - Argentina's MNC covers only 2018/19 onward. Training years 2008–2017 would need a soy-free proxy, such as MapBiomas class 19 minus soy.

## 4. Weather (gridMET stand-ins)

| Source | Variables | Grid / step | Coverage | Access |
|---|---|---|---|---|
| TerraClimate | `pr`, `srad`, `tmmn`, `tmmx`, `vpd`, `vap` | 4.6 km, monthly | GEE 1958-01 to 2024-12; MPC `terraclimate` ends 2021-12 | GEE `IDAHO_EPSCOR/TERRACLIMATE` |
| ERA5-Land | `temperature_2m_min/_max`, `dewpoint_temperature_2m` (for VPD), `total_precipitation_sum`, `surface_solar_radiation_downwards_sum` | 11 km, daily | 1950-01-02 to 2026-11-28, about 3 months behind | GEE `ECMWF/ERA5_LAND/DAILY_AGGR`; CDS `reanalysis-era5-land` |
| AgERA5 | 2 m temperature, precipitation flux, solar radiation flux, vapour pressure, relative humidity, VPD at maximum temperature | 0.1°, daily | 1979 to present, updated daily | CDS `sis-agrometeorological-indicators` |
| CHIRPS | `precipitation` only | 5.6 km, daily, 50°S–50°N | 1981 to 2026-09 | GEE `UCSB-CHG/CHIRPS/DAILY` |

- **Sources:** GEE catalog pages for TerraClimate, ERA5-Land and CHIRPS (https://developers.google.com/earth-engine/datasets/catalog/IDAHO_EPSCOR_TERRACLIMATE, …/ECMWF_ERA5_LAND_DAILY_AGGR, …/UCSB-CHG_CHIRPS_DAILY) and the CDS page for AgERA5 (https://cds.climate.copernicus.eu/datasets/sis-agrometeorological-indicators).
- **MPC:** I checked its catalog. `era5-pds` (0.25°, hourly) ends at 2020-12, `gridmet` ends at 2020, and `gpm-imerg-hhr` ends at 2021-05.
- **Risk/blocker:**
  - No MPC source reaches 2022–2024.
  - TerraClimate on GEE is the only one that has all five of our variables, VPD included, at about gridMET's resolution.
  - ERA5-Land would need VPD derived from dewpoint.

## 5. Landsat on MPC
- **Coverage:** `landsat-c2-l2` is global (bbox ±180/±90, 1982 onward), and searches return scenes over Mato Grosso (LC08 226/069), Paraná and Buenos Aires.
- **Clouds:** I counted Landsat 8/9 scenes on MPC, 2018–2023, with scene cloud cover under 20%. These are my own counts from the STAC catalog, not a published figure.

| Site | Oct–Mar | Apr | May–Aug |
|---|---|---|---|
| Sorriso, MT | 4–10 of ~42 per month (about 10–25%) | 16/44 | 33–42 of ~45 (about 75–100%) |
| Cascavel, PR | about 45% every month, no seasonal pattern (only ~14 scenes per month) | | |
| Pergamino, Argentina | 21–31 of ~40 in Dec–Feb (about 50–75%) | | |

- **Risk/blocker:**
  - Mato Grosso's first-season and early-safrinha months (October to March) are nearly blind for Landsat. Eq. 2 fits there will rest on few dates.
  - YieldSAT ships Sentinel-2. Using Landsat for the source counties but Sentinel-2 at YieldSAT fields would break the one-reader rule (#27).

## 6. Season windows
- **Argentina:**
  - Sowing starts in mid-August in northern Santa Fe. Early maize is sown in September and October.
  - Late maize is sown in December (for example Chaco and Santiago del Estero).
  - Harvest starts in early February for early maize. Late maize harvest begins in mid-June (MAGyP 2023/24 close-out, https://www.magyp.gob.ar/sitio/areas/estimaciones/cierre/_archivos/Resultado-Campana-Maiz-2023-24.pdf).
  - In the core region, flowering and grain fill fall in January (https://www.argentina.gob.ar/noticias/viaje-al-interior-de-la-semilla-del-maiz).
- **Brazil** (Conab calendar, https://www.gov.br/conab/pt-br/acesso-a-informacao/institucional/publicacoes/arquivos-de-paginas/calendariozplantiozezcolheitazjunz2022.pdf, pages 45, 48 and 49):
  - First season in PR and SC: sown September to December, harvested January to May. RS: sown August to November, harvested January to June.
  - Safrinha in MT: sown January to March, harvested May to August. In PR: sown January to April, harvested May to September.
- **Proposed replacements for the US May–August weather window** (my inference, not taken from any source):
  - Argentina early maize: October to January. Late maize: January to April. Because the labels mix both, one choice is November to March.
  - Brazil first season (South): October to January.
  - Safrinha: February to May in MT, February to June in PR.
- **Harmonic fit window:** the Eq. 2 fit can no longer run from 1 January. It needs a campaign-year window, for example July to June, for Argentina and Brazil's first season. Safrinha fits within one calendar year.
- **Risk/blocker:** a single window cannot cover Argentina's mixed early and late maize. Brazil needs separate first-season and safrinha models or masks.

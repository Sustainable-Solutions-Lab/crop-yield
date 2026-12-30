"""Stage 1's per-pixel features and the 5' products built from pixel yields."""

import json

import numpy
import pytest
import pandas
import pyproj
from rasterio.transform import Affine

from qdann import export, gee, harmonics, mpc, predict, target, weather


def _grid(lon: float, lat: float, n: int) -> mpc.Grid:
    crs = pyproj.CRS.from_epsg(32615)
    x, y = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    return mpc.Grid(crs=crs, transform=Affine(30, 0, x, 0, -30, y), width=n, height=n)


def _pixels(lon: float, lat: float, n: int, dates=numpy.array(["2018-06-01"])) -> mpc.Pixels:
    shape = (n * n, len(dates))
    return mpc.Pixels(
        on=_grid(lon, lat, n),
        crop=numpy.ones((n, n), dtype=bool),
        dates=dates,
        green=numpy.zeros(shape, numpy.float32),
        nir=numpy.zeros(shape, numpy.float32),
    )


def test_pixel_harmonics_recover_eq_2_and_floor_cloudy_pixels():
    dates = pandas.date_range("2018-04-01", "2018-10-31", periods=40).strftime("%Y-%m-%d")
    t = gee.normalized_time(pandas.Series(dates), crop="maize", year=2018).to_numpy()
    coefficients = numpy.array([3.0, -1.0, 0.5, 0.2, -0.1, 0.05, 0.02])
    gcvi = harmonics.design(t) @ coefficients
    pixels = _pixels(-93.62, 42.03, 2, dates=numpy.array(dates))
    pixels.green[:] = 0.1
    pixels.nir[:] = 0.1 * (gcvi + 1)
    # pixel 1 under cloud on all but 14 dates: under the pixel floor of 15 (#28)
    pixels.green[1, 14:] = numpy.nan
    # pixel 2 with a dark date gee.clean drops, still 39 dates
    pixels.green[2, 0] = 0.005
    # pixel 3 on 16 dates: under the target's 20, above the pixel floor
    pixels.green[3, 16:] = numpy.nan
    got = predict.pixel_harmonics(pixels, crop="maize", year=2018)
    assert predict.MIN_OBSERVATIONS == 15 and target.MIN_OBSERVATIONS == 20
    # float32 reflectance, and pixel 3's dates all fall early in the season
    numpy.testing.assert_allclose(got[[0, 2, 3]], numpy.tile(coefficients, (3, 1)), atol=1e-4)
    assert numpy.isnan(got[1]).all()


def test_county_inputs_fit_the_county_mean_series_without_sliver_dates():
    dates = pandas.date_range("2018-04-01", "2018-10-31", periods=30).strftime("%Y-%m-%d")
    t = gee.normalized_time(pandas.Series(dates), crop="maize", year=2018).to_numpy()
    coefficients = numpy.array([3.0, -1.0, 0.5, 0.2, -0.1, 0.05, 0.02])
    gcvi = harmonics.design(t) @ coefficients
    long = pandas.DataFrame({"fips": "19169", "year": 2018, "date": dates, "green": 0.1,
                             "nir": 0.1 * (gcvi + 1), "n_clear": 1000, "n_crop": 1000})
    # a sliver date with a wild value: dropped before the fit
    long.loc[5, ["nir", "n_clear"]] = [5.0, 10]
    got = predict.county_inputs(long, crop="maize")
    numpy.testing.assert_allclose(got.loc["19169"].to_numpy(), coefficients, atol=1e-5)


def test_a_point_takes_its_gridmet_cell():
    cells = weather.Cells(
        values={"pr_5": numpy.array([[1.0, 2.0], [3.0, 4.0]])},
        transform=Affine(0.5, 0, -94.0, 0, -0.5, 43.0),
    )
    got = cells.at(numpy.array([-93.9, -93.1, -93.6]), numpy.array([42.9, 42.1, 42.4]))
    assert got["pr_5"].tolist() == [1.0, 4.0, 3.0]


def test_anchored_keeps_nass_per_county_and_raw_scales_area_by_yield():
    ames, far = _pixels(-93.62, 42.03, 2), _pixels(-95.5, 41.5, 1)
    county = {
        # the unpredicted pixel takes the county mean, 12
        "19169": (ames, numpy.array([10.0, 12.0, numpy.nan, 14.0]), *[numpy.full(4, 11.0)] * 2),
        "19155": (far, numpy.array([9.0]), numpy.array([8.0]), numpy.array([10.0])),
    }
    stats = pandas.DataFrame(
        [["19169", "19-50", 2018, 100.0, 1000.0], ["19155", "19-70", 2018, 50.0, 400.0]],
        columns=["fips", "asd", "year", "area_ha", "production_t"],
    )
    grids = predict.frames(county, stats, {"19169": "19-50", "19155": "19-70"})
    assert all(g.shape == export.FRAME for g in grids.values())
    cell = {f: export.cell_counts(p.crop, p.on)[0] for f, (p, *_) in county.items()}
    assert all(len(c) == 1 for c in cell.values())
    p, h = grids["anchored_P"].ravel(), grids["H"].ravel()
    raw = grids["raw_P"].ravel()
    assert p[cell["19169"]] == 1000.0 and p[cell["19155"]] == 400.0
    assert h.sum() == 150.0
    numpy.testing.assert_allclose(raw[cell["19169"]], 100.0 * 12.0)
    numpy.testing.assert_allclose(raw[cell["19155"]], 50.0 * 9.0)
    numpy.testing.assert_allclose(grids["Ylo"].ravel()[cell["19155"]], 8.0)


def test_features_round_trip_with_their_grid(tmp_path):
    pixels = _pixels(-93.62, 42.03, 3)
    pixels.crop[0, 1] = False
    features = pandas.DataFrame({"a": numpy.arange(8.0), "b": numpy.nan})
    path = tmp_path / "f.npz"
    predict.save_features(features, pixels, path)
    got, crop, grid = predict.load_features(path)
    pandas.testing.assert_frame_equal(got, features.astype("float32"))
    assert (crop == pixels.crop).all()
    assert grid == pixels.on


def test_sampled_pixels_skip_the_floor_and_repeat_for_a_seed(tmp_path):
    pixels = _pixels(-93.62, 42.03, 3)
    pixels.crop[0, 1] = False
    a = numpy.arange(8.0)
    a[[2, 5]] = numpy.nan  # under the pixel floor
    path = tmp_path / "f.npz"
    predict.save_features(pandas.DataFrame({"a": a, "b": a * 2}), pixels, path)
    got, n_crop, n_valid = predict.sample_pixels(path, m=50, seed=0)
    assert (n_crop, n_valid, len(got)) == (8, 6, 50)
    assert numpy.isfinite(got.to_numpy()).all()
    assert set(got["a"]) == {0, 1, 3, 4, 6, 7}
    pandas.testing.assert_frame_equal(got, predict.sample_pixels(path, m=50, seed=0)[0])
    predict.save_features(pandas.DataFrame({"a": numpy.full(8, numpy.nan)}), pixels, path)
    got, n_crop, n_valid = predict.sample_pixels(path, m=50, seed=0)
    assert got.empty and (n_crop, n_valid) == (8, 0)


def test_landsat7_cutoff_comes_from_the_source_table_name():
    table = lambda name: {"provenance": {"inputs": [{"path": f"data/{name}", "sha256": "x"}]}}  # noqa: E731
    assert predict.landsat7_last(table("source_mpc_maize_2008_2023_l7_2021.parquet")) == 2021
    assert predict.landsat7_last(table("source_mpc_maize.parquet")) is None
    assert predict.landsat7_last({}) is None


def _write_county(out, fips, pixels, q50, fill, sha):
    import json

    predict.save_features(pandas.DataFrame({"a": q50}), pixels, out / fips / "features_maize_2018.npz")
    predict.write_cog(numpy.stack([q50, q50 - 1, q50 + 1]), pixels, out / fips / "qdann_maize_2018.tif")
    report = {"model_sha256": sha, "fill": fill, "crop_pixels": len(q50)}
    predict.county_json(out, fips, "maize", 2018).write_text(json.dumps(report))


def test_frames_from_disk_keep_pooled_counties_and_refuse_stale_or_partial_sets(tmp_path, monkeypatch):
    ames, far, pooled = _pixels(-93.62, 42.03, 2), _pixels(-95.5, 41.5, 1), _pixels(-91.5, 41.0, 1)
    _write_county(tmp_path, "19169", ames, numpy.array([10.0, 12.0, numpy.nan, 14.0]), [20.0, 19.0, 21.0], "m")
    _write_county(tmp_path, "19155", far, numpy.array([9.0]), [0.0, 0.0, 0.0], "m")
    # withheld: NASS has no row of its own, only its district's combined row (fips None)
    _write_county(tmp_path, "19087", pooled, numpy.array([11.0]), [0.0, 0.0, 0.0], "m")
    # a county with a COG and features but no json is not done, so it is left out
    stray = _pixels(-92.0, 43.0, 1)
    _write_county(tmp_path, "19001", stray, numpy.array([5.0]), [0.0, 0.0, 0.0], "m")
    predict.county_json(tmp_path, "19001", "maize", 2018).unlink()
    stats = pandas.DataFrame(
        [["19169", "19-50", 2018, 100.0, 1000.0], ["19155", "19-70", 2018, 50.0, 400.0],
         [None, "19-90", 2018, 30.0, 330.0], ["19169", "19-50", 2017, 1.0, 1.0]],
        columns=["fips", "asd", "year", "area_ha", "production_t"],
    )
    districts = {"19169": "19-50", "19155": "19-70", "19087": "19-90"}
    stats.attrs["districts"] = districts
    # the cached totals, as nass_totals writes them: attrs survive the parquet round trip
    stats.to_parquet(tmp_path / "nass_totals_maize_19.parquet")
    # every county here is in a unit, so the state row (15 t/ha) must change nothing
    pandas.DataFrame([["19", 2018, 10.0, 150.0]], columns=["state", "year", "area_ha", "production_t"]
                     ).to_parquet(tmp_path / "nass_state_totals_maize_19.parquet")
    monkeypatch.setattr(predict.nass, "fetch_rows", lambda **_: pytest.fail("refetched"))
    # no maize pixels this year: only a json, done with nothing to place
    predict.write_json(tmp_path, "19199", "maize", 2018, {"model_sha256": "m", "crop_pixels": 0})
    state = {"19169": None, "19155": None, "19087": None, "19199": None}
    monkeypatch.setattr(predict.mpc, "state_counties", lambda s: state)
    written = {}
    monkeypatch.setattr(predict.export, "write", lambda grid, path: written.update({path.name: grid}))
    predict.write_frames(tmp_path, "maize", 2018, "m")

    # the unpredicted pixel takes the json's fill (20), not the county mean
    expected = predict.frames(
        {
            "19169": (ames, numpy.array([10.0, 12.0, 20.0, 14.0]), numpy.array([9.0, 11.0, 19.0, 13.0]),
                      numpy.array([11.0, 13.0, 21.0, 15.0])),
            "19155": (far, numpy.array([9.0]), numpy.array([8.0]), numpy.array([10.0])),
            "19087": (pooled, numpy.array([11.0]), numpy.array([10.0]), numpy.array([12.0])),
        },
        stats[stats["year"] == 2018], districts,
    )
    numpy.testing.assert_allclose(written["qdann-raw_2018_P_MAIZ.tif"], expected["raw_P"])
    numpy.testing.assert_allclose(written["qdann_2018_Ylo_MAIZ.tif"], expected["Ylo"])
    # the pooled county keeps its district's area and production
    assert written["qdann_2018_H_MAIZ.tif"].sum() == 180.0
    assert written["qdann-anchored_2018_P_MAIZ.tif"].sum() == 1730.0
    assert written["qdann-raw_2018_P_MAIZ.tif"].sum() == 100.0 * 14.0 + 50.0 * 9.0 + 30.0 * 11.0

    with pytest.raises(SystemExit, match="another model"):
        predict.write_frames(tmp_path, "maize", 2018, "the model loaded now")
    state["19003"] = None
    with pytest.raises(SystemExit, match="1 counties not predicted: 19003"):
        predict.write_frames(tmp_path, "maize", 2018, "m")
    predict.write_frames(tmp_path, "maize", 2018, "m", allow_partial=True)

    # 30 m anchored: NASS yield 1000 / 100 = 10 over a filled mean of 14; band 2 marks the fill
    del state["19003"]
    # no maize record names 19087: its district comes from the census table
    del districts["19087"]
    stats.attrs["districts"] = districts
    stats.to_parquet(tmp_path / "nass_totals_maize_19.parquet")
    predict.write_anchored_30m(tmp_path, "maize", 2018, "m")
    import rasterio
    with rasterio.open(tmp_path / "19169" / "qdann-anchored_maize_2018.tif") as src:
        bands = src.read()[:, ames.crop]
        assert src.descriptions == ("yield_anchored", "predicted")
    numpy.testing.assert_allclose(bands[0], numpy.array([10.0, 12.0, 20.0, 14.0]) * 10 / 14, rtol=1e-6)
    numpy.testing.assert_array_equal(bands[1], [1.0, 1.0, 0.0, 1.0])
    assert not (tmp_path / "19199" / "qdann-anchored_maize_2018.tif").exists()
    tiers = json.loads((tmp_path / "anchor_maize_2018.json").read_text())
    assert {f: t["tier"] for f, t in tiers.items()} == {"19087": "pool", "19155": "county", "19169": "county"}
    # NASS / filled mean: 11 / 11, 8 / 9, 10 / 14
    numpy.testing.assert_allclose([tiers[f]["factor"] for f in sorted(tiers)], [1.0, 8 / 9, 10 / 14])
    # the empty county's json still has to name the loaded model
    predict.write_json(tmp_path, "19199", "maize", 2018, {"model_sha256": "old", "crop_pixels": 0})
    with pytest.raises(SystemExit, match="19199 predicted by another model"):
        predict.write_anchored_30m(tmp_path, "maize", 2018, "m")


def test_an_implausible_pixel_takes_the_county_fill_and_leaves_the_factor_alone(tmp_path, monkeypatch):
    import rasterio
    ames = _pixels(-93.62, 42.03, 2)
    # 0 and 20 are kept; -851 and 20.5 become the fill (8): mean (20 + 0 + 8 + 8) / 4 = 9
    _write_county(tmp_path, "19169", ames, numpy.array([20.0, 0.0, -851.0, 20.5]), [8.0, 7.0, 9.0], "m")
    stats = pandas.DataFrame([["19169", "19-50", 2018, 100.0, 1800.0]],
                             columns=["fips", "asd", "year", "area_ha", "production_t"])
    stats.attrs["districts"] = {"19169": "19-50"}
    stats.to_parquet(tmp_path / "nass_totals_maize_19.parquet")
    pandas.DataFrame([["19", 2018, 100.0, 1800.0]], columns=["state", "year", "area_ha", "production_t"]
                     ).to_parquet(tmp_path / "nass_state_totals_maize_19.parquet")
    monkeypatch.setattr(predict.mpc, "state_counties", lambda s: {"19169": None})
    predict.write_anchored_30m(tmp_path, "maize", 2018, "m")
    with rasterio.open(tmp_path / "19169" / "qdann-anchored_maize_2018.tif") as src:
        yields, predicted = src.read()[:, ames.crop]
    numpy.testing.assert_allclose(yields, [40.0, 0.0, 16.0, 16.0])  # NASS 18 over 9
    numpy.testing.assert_array_equal(predicted, [1.0, 1.0, 0.0, 0.0])


def test_a_county_without_the_crop_gets_only_a_json(tmp_path, monkeypatch):
    import json

    empty = mpc.Pixels(_grid(-93.62, 42.03, 2), numpy.zeros((2, 2), bool), numpy.array([]),
                       numpy.empty((0, 0), numpy.float32), numpy.empty((0, 0), numpy.float32))
    monkeypatch.setattr(predict.mpc, "state_counties", lambda s, g: {"19199": None})
    monkeypatch.setattr(predict.mpc, "county_means", lambda **_: (
        pandas.DataFrame(columns=["fips", "year", "date", "green", "nir", "n_clear", "n_crop"]),
        [], None, {"19199": empty}))
    # nothing past the empty county may run: no weather, labels or fit for it
    monkeypatch.setattr(predict.weather, "cell_means", lambda **_: pytest.fail("weather read"))
    predict.predict_counties(None, {"sha256": "m", "provenance": {}}, "maize", 2018, ["19199"], tmp_path)
    report = json.loads(predict.county_json(tmp_path, "19199", "maize", 2018).read_text())
    assert report["model_sha256"] == "m" and report["crop_pixels"] == 0
    assert sorted(p.name for p in (tmp_path / "19199").iterdir()) == ["predict_maize_2018.json"]
    assert predict.done_by(tmp_path, "19199", "maize", 2018, "m")


def test_anchoring_gives_each_nass_unit_its_yield_and_a_pool_one_shared_factor():
    county = {
        "19169": (None, numpy.array([10.0, 14.0])),   # own row: 2400 t / 200 ha = 12
        "19087": (None, numpy.array([8.0])),          # pooled with 19011 in 19-90
        "19011": (None, numpy.array([12.0, 12.0, 8.0])),
        "19001": (None, numpy.array([5.0])),          # in no published unit
    }
    stats = pandas.DataFrame(
        [["19169", "19-50", 200.0, 2400.0], [None, "19-90", 40.0, 400.0]],
        columns=["fips", "asd", "area_ha", "production_t"],
    )
    out, tiers = predict.anchor(county, stats, {"19087": "19-90", "19011": "19-90", "19001": "19-10"})
    numpy.testing.assert_allclose(out["19169"], [10.0, 14.0])
    assert {f: t["tier"] for f, t in tiers.items()} == {"19169": "county", "19087": "pool", "19011": "pool"}
    # pool mean 10 against NASS 10: one factor (1.0), so 19087 stays below 19011
    numpy.testing.assert_allclose(out["19087"], [8.0])
    numpy.testing.assert_allclose(out["19011"], [12.0, 12.0, 8.0])
    assert "19001" not in out
    stats.loc[1, "production_t"] = 500.0  # NASS 12.5: everything in the pool scales by 1.25
    out, _ = predict.anchor(county, stats, {"19087": "19-90", "19011": "19-90"})
    numpy.testing.assert_allclose(numpy.concatenate([out["19087"], out["19011"]]), [10.0, 15.0, 15.0, 10.0])
    # a pooled county with no prediction at all (NaN fill) leaves its neighbour's factor alone
    county["19087"] = (None, numpy.array([numpy.nan]))
    out, _ = predict.anchor(county, stats, {"19087": "19-90", "19011": "19-90"})
    numpy.testing.assert_allclose(out["19011"], numpy.array([12.0, 12.0, 8.0]) * 12.5 / (32 / 3))
    assert numpy.isnan(out["19087"]).all()


def test_a_county_in_no_unit_takes_the_state_factor():
    county = {
        "19169": (None, numpy.array([10.0, 14.0])),   # own row: NASS 12
        "19001": (None, numpy.array([6.0])),          # in no unit
        "19003": (None, numpy.array([numpy.nan, 6.0])),
    }
    stats = pandas.DataFrame([["19169", "19-50", 200.0, 2400.0]],
                             columns=["fips", "asd", "area_ha", "production_t"])
    # NASS state 9 t/ha over the state's mean q50 (10 + 14 + 6 + 6) / 4 = 9: factor 1, so the
    # leftover counties keep the model's level below the published county
    state = pandas.Series({"state": "19", "year": 2018, "area_ha": 300.0, "production_t": 2700.0})
    out, tiers = predict.anchor(county, stats, {}, state)
    numpy.testing.assert_allclose(out["19169"], [10.0, 14.0])
    numpy.testing.assert_allclose(out["19001"], [6.0])
    numpy.testing.assert_allclose(out["19003"], [numpy.nan, 6.0])
    assert {f: t["tier"] for f, t in tiers.items()} == {"19169": "county", "19001": "state", "19003": "state"}
    # a state with no county units at all: the state factor everywhere
    out, tiers = predict.anchor(county, stats.iloc[:0], {}, state * [1, 1, 1, 2])
    numpy.testing.assert_allclose(out["19169"], [20.0, 28.0])
    assert {t["tier"] for t in tiers.values()} == {"state"}
    assert {t["factor"] for t in tiers.values()} == {2.0}
    # no state row either: left out, as before
    assert predict.anchor(county, stats.iloc[:0], {})[0] == {}


def test_a_county_year_is_redone_when_its_json_names_another_model(tmp_path):
    pixels = _pixels(-93.62, 42.03, 1)
    _write_county(tmp_path, "19169", pixels, numpy.array([10.0]), [0.0, 0.0, 0.0], "old")
    assert predict.done_by(tmp_path, "19169", "maize", 2018, "old")
    assert not predict.done_by(tmp_path, "19169", "maize", 2018, "new")
    assert not predict.done_by(tmp_path, "19155", "maize", 2018, "old")


def test_decade_flags_edges_few_years_and_county_fill():
    nan = numpy.nan
    # 3 years of a 3 x 4 county; column 3 is crop only in year 0
    yields = numpy.full((3, 3, 4), 10.0)
    yields[1:, :, 3] = nan
    yields[2, 0, 0] = nan                       # (0,0) crop in 2 of 3 years
    predicted = numpy.ones((3, 3, 4))
    predicted[:, 2, 2] = 0                      # (2,2) always the county fill
    yields[0, 1, 1] = 13.0
    mean, flag, years, own = predict.decade(zip(yields, predicted))
    assert mean[1, 1] == pytest.approx(11.0) and years[0, 0] == 2 and own[2, 2] == 0
    assert flag[2, 2] == 2                      # never its own prediction
    assert flag[0, 0] == 1                      # 2 own years < MIN_OWN_YEARS
    # (1,1): 8 crop neighbours in years 0-1, 7 in year 2 ((0,0) off): interior, 3 own years
    assert flag[1, 1] == 0
    # (1,2) touches column 3: 8 neighbours in year 0, 5 in years 1-2: an edge in most years
    assert flag[1, 2] == 1
    interior = numpy.full((3, 5, 5), 10.0)
    _, f, _, _ = predict.decade(zip(interior, numpy.ones_like(interior)))
    assert f[2, 2] == 0 and f[0, 0] == 1 and f[0, 2] == 1   # centre good, border is edge
    off = numpy.full((3, 2, 2), nan)
    assert numpy.isnan(predict.decade(zip(off, numpy.zeros_like(off)))).all()


def test_decade_edge_needs_a_strict_majority_of_crop_years():
    # 4 years of a 3 x 3 county; the centre is interior unless a neighbour is off the crop
    yields = numpy.full((4, 3, 3), 10.0)
    yields[:2, 0, 0] = numpy.nan                # centre an edge in 2 of 4 years: a tie
    assert predict.decade(zip(yields, numpy.ones_like(yields)))[1][1, 1] == 0
    yields[2, 0, 0] = numpy.nan                 # 3 of 4: a majority
    assert predict.decade(zip(yields, numpy.ones_like(yields)))[1][1, 1] == 1


def test_decade_maps_paste_shifted_years_and_skip_only_lost_ones(tmp_path):
    import json

    import rasterio

    def year_map(fips, year, value, east=0, n=3):
        grid = _grid(-93.62, 42.03, n)
        grid = mpc.Grid(grid.crs, grid.transform * Affine.translation(east, 0), n, n)
        pixels = mpc.Pixels(grid, numpy.ones((n, n), bool), numpy.array([]),
                            numpy.empty((0, 0), numpy.float32), numpy.empty((0, 0), numpy.float32))
        predict.write_cog(numpy.stack([numpy.full(n * n, value), numpy.ones(n * n)]), pixels,
                          tmp_path / fips / f"qdann-anchored_maize_{year}.tif", ("a", "p"))

    def report(fips, year, pixels):
        predict.county_json(tmp_path, fips, "maize", year).write_text(json.dumps({"crop_pixels": pixels}))

    # 19001: grids shift by whole pixels between years (as mpc.shrink cuts them), the
    # first year not the westmost; 2017 fallow
    for k, (y, east) in enumerate(((2014, 1), (2015, 0), (2016, 2))):
        year_map("19001", y, 10.0 + k, east=east)
        report("19001", y, 9)
    report("19001", 2017, 0)
    # 19003: 2015 predicted with crop but never anchored
    for y in (2014, 2016, 2017):
        year_map("19003", y, 10.0)
    for y in (2014, 2015, 2016, 2017):
        report("19003", y, 9)
    predict.write_decade(tmp_path, "maize", 2014, 2017)
    with rasterio.open(tmp_path / "19001" / "qdann-decade_maize_2014_2017.tif") as src:
        bands, transform = src.read(), src.transform
    assert bands.shape == (4, 3, 5)             # the window holding all three years
    with rasterio.open(tmp_path / "19001" / "qdann-anchored_maize_2015.tif") as src:
        assert transform == src.transform       # anchored at the westmost year
    # column 2 is crop every year: mean of 10, 11, 12; column 0 only in 2015, 4 only in 2016
    assert bands[0, 1, 2] == pytest.approx(11.0) and bands[2, 1, 2] == 3
    assert bands[0, 1, 0] == pytest.approx(11.0) and bands[2, 1, 0] == 1
    assert bands[0, 1, 4] == pytest.approx(12.0) and bands[2, 1, 4] == 1
    assert not (tmp_path / "19003" / "qdann-decade_maize_2014_2017.tif").exists()

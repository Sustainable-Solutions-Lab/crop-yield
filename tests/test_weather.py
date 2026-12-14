"""The weather leg and the join that assembles the source table."""

import pandas
import pytest

from qdann import weather


def labels(fips: list[str], year: int = 2018) -> pandas.DataFrame:
    return pandas.DataFrame(
        {"fips": fips, "year": year, "yield_t_ha": [11.0] * len(fips)}
    )


def features(fips: list[str], crop: str = "maize", year: int = 2018) -> tuple:
    keys = {"fips": fips, "year": year}
    gcvi = pandas.DataFrame(
        keys | {"n_observations": 40} | dict.fromkeys(weather.HARMONIC_COLUMNS, 1.0)
    )
    weather_frame = pandas.DataFrame(
        keys | dict.fromkeys(weather.weather_columns(crop), 1.0)
    )
    return gcvi, weather_frame


def test_the_growing_season_is_crop_dependent():
    assert weather.weather_columns("maize")[:5] == [
        "pr_5",
        "srad_5",
        "tmmn_5",
        "tmmx_5",
        "vpd_5",
    ]
    # winter wheat is sown the previous autumn, so its season runs March to June
    assert weather.weather_columns("winter_wheat")[-1] == "vpd_6"
    for crop in weather.CROP_TO_MONTHS:
        assert len(weather.weather_columns(crop)) == 20


def test_the_joined_table_carries_exactly_the_27_features():
    gcvi, weather_frame = features(["19169", "19153"])
    joined = weather.join(
        labels=labels(["19169", "19153"]),
        gcvi=gcvi,
        weather=weather_frame,
        crop="maize",
    )
    assert len(joined) == 2
    assert len(joined.columns) == weather.N_FEATURES + 3
    # n_observations is a diagnostic of the satellite leg, not a predictor
    assert "n_observations" not in joined.columns


def test_a_county_renamed_mid_window_fails_the_join_rate():
    # NASS labels Oglala Lakota County 46102 from 2015; a features table built on a TIGER
    # vintage older than the rename still calls it Shannon County, 46113
    others = [f"461{n:02d}" for n in (1, 5, 7, 9, 11, 15, 17, 19, 21, 23)]
    gcvi, weather_frame = features([*others, "46113"])
    with pytest.raises(AssertionError, match="46102"):
        weather.join(
            labels=labels([*others, "46102"]),
            gcvi=gcvi,
            weather=weather_frame,
            crop="maize",
        )


def test_a_county_year_missing_one_leg_is_dropped_not_filled():
    # a county whose Landsat record is too cloudy to fit has no harmonics, so it is not a
    # sample at all -- carrying it with NaN features would poison the standardization
    fips = [f"191{n:02d}" for n in range(20)]
    gcvi, weather_frame = features(fips)
    joined = weather.join(
        labels=labels(fips),
        gcvi=gcvi[gcvi["fips"] != fips[0]],
        weather=weather_frame,
        crop="maize",
    )
    assert len(joined) == 19
    assert fips[0] not in set(joined["fips"])
    assert not joined.isna().to_numpy().any()


def test_cell_means_at_the_grid_edge_reads_the_containing_cell(tmp_path, monkeypatch):
    # a county against gridMET's west edge: the one-cell margin starts before column 0, and a
    # clipped read with an unclipped transform would shift every pixel east (Clallam WA)
    import numpy
    import rasterio
    from rasterio.transform import from_origin

    tif = tmp_path / "grid.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=6, height=4, count=365, dtype="int16",
                       crs="EPSG:4326", transform=from_origin(-124.8, 49.4, 0.1, 0.1)) as dst:
        dst.write(numpy.tile(numpy.arange(6, dtype="int16"), (365, 4, 1)))  # value = column
    opener = rasterio.open
    monkeypatch.setattr(weather, "gridmet_file", lambda *_: tif)
    monkeypatch.setattr(weather.rasterio, "open", lambda *_a, **_k: opener(tif))

    cells = weather.cell_means("maize", 2019, (-124.78, 49.15, -124.45, 49.38))
    got = cells.at(numpy.array([-124.75, -124.55, -124.46]), numpy.array([49.3, 49.3, 49.2]))
    assert got["pr_5"].tolist() == [0.0, 2.0, 3.0]


def test_a_pixel_off_the_weather_grid_gets_nan_not_an_error():
    # the Florida Keys lie south of gridMET: Monroe County FL failed on Sherlock with IndexError
    import numpy
    from rasterio.transform import from_origin

    cells = weather.Cells({"pr_5": numpy.arange(6.0).reshape(2, 3)}, from_origin(-81.0, 25.2, 0.1, 0.1))
    got = cells.at(numpy.array([-80.95, -80.95, -80.75]), numpy.array([25.15, 24.9, 25.05]))
    assert got["pr_5"].tolist()[0] == 0.0 and got["pr_5"].tolist()[2] == 5.0
    assert numpy.isnan(got["pr_5"].tolist()[1])

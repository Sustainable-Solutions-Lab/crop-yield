"""qdann.us: the read list, and a clone without the older tables."""

from qdann import gee, us


def test_ranges_expand_back_to_the_same_years():
    years = [2008, 2009, 2011, 2013, 2014, 2015]
    runs = us.ranges(years)
    assert runs == ["2008-2009", "2011-2011", "2013-2015"]
    assert [y for r in runs for y in gee.year_range(r)] == years


def test_tables_not_on_disk_leave_every_state_to_read(monkeypatch, tmp_path):
    monkeypatch.setitem(us.EXISTING, "maize", (tmp_path / "absent.parquet",))
    assert us.existing("maize") == [] and us.existing_states("maize") == set()

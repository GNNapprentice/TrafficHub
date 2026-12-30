import numpy as np
import pytest

from odlab.network import example
from odlab.simulation import available, schedule
from odlab.study import Study, study


def test_custom_grid(tmp_path):
    s = Study(
        network=example(),
        size=11,
        test=3,
        horizon=73,
        cadence=10,
        training_sizes=[3, 6, 11],
        input_intervals=[10, 7, 21],
    )
    assert s.clock == 1
    result = study(s, cache=tmp_path)
    assert len(result["rows"]) == 45
    with np.load(tmp_path / "0000.npz") as f:
        assert (
            result["replay"]["cases"][0]["observed"]
            == f["snapshots"][4::5].sum(1).tolist()
        )
    for row in result["rows"]:
        assert len(row["replay"]["cases"]) == 3
    for intervals in [[0, 10], [7, 21], [10, 74]]:
        with pytest.raises(ValueError):
            Study(**dict(s.model_dump(), input_intervals=intervals))
    with pytest.raises(ValueError):
        Study(**dict(s.model_dump(), input_intervals=list(range(1, 11))))
    with pytest.raises(ValueError):
        Study(**dict(s.model_dump(), training_sizes=[1, 11]))


def test_timing():
    s = Study(network=example(), horizon=100, departure_percent=60)
    y = np.array([1000])
    early = schedule(s.model_copy(update={"departure_beta": 5}), y, 12)
    late = schedule(s.model_copy(update={"departure_alpha": 5}), y, 12)
    assert np.mean([t for t, _ in early]) < 15 < 45 < np.mean([t for t, _ in late])
    assert max(t for t, _ in late) < 60


@pytest.mark.skipif(not available(), reason="SUMO required")
def test_custom_meso():
    s = Study(
        network=example(),
        engine="Meso",
        horizon=80,
        size=4,
        test=1,
        cadence=10,
        training_sizes=[4],
        input_intervals=[10],
        segment_length=60,
        free_headway=1.4,
    )
    r = study(s)
    assert len(r["rows"]) == 5 and sum(r["replay"]["cases"][0]["observed"]) > 0

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wasserstein_distance
from odlab.replay import transport, compare


def test_timing_vs_volume():
    assert transport([1, 0, 0], [0, 0, 1]) == dict(timing_w1_s=10, count_w1=0)
    assert transport([1, 0], [3, 0]) == dict(timing_w1_s=0, count_w1=1)
    assert transport([0, 0], [1, 2]) == dict(timing_w1_s=None, count_w1=1.5)
    assert transport([0], [0]) == dict(timing_w1_s=None, count_w1=0)
    result = compare(np.array([[2, 0]]), np.array([[0, 2]]))
    assert result["timing_w1_s"] == result["count_w1"] == 0 and result["mae"] == 2
    for y in ([0], [-1, 2], [1, float("nan")]):
        with pytest.raises(ValueError):
            transport([1, 2], y)


def test_full_pilot_against_scipy():
    data = json.loads(Path("results/paired-arbon.json").read_text())
    for row in data["rows"] + [data["reference"]]:
        for x, y, seconds, counts in zip(
            data["observed"], row["volumes"], row["timing"], row["counts"], strict=True
        ):
            times = np.arange(len(x)) * data["step"]
            assert seconds == pytest.approx(wasserstein_distance(times, times, x, y))
            assert counts == pytest.approx(wasserstein_distance(x, y))
            assert transport(x, y) == dict(timing_w1_s=seconds, count_w1=counts)
